"""Synthetic positive control.

Held-out negative windows receive a 2-8 Hz wavelet at lead 10 s.
Half of the groups are labeled pseudo-positive. This says nothing about real earthquakes.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.signal import butter, sosfiltfilt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ROOT = Path(r"D:\SEEPS")
RES = ROOT / "results"
OUT = RES / "components" / "SYN"
sys.path.insert(0, str(RES))
sys.path.insert(0, str(RES / "components"))
sys.path.insert(0, str(RES / "components" / "GNN"))
sys.path.insert(0, str(RES / "components" / "R"))
sys.path.insert(0, str(RES / "components" / "CL"))

import phase3b_train as p3  # noqa: E402
from phase1e_controls import TCNWithSafeAttention  # noqa: E402
from run_cl import fisher_diag, new_net, replay_buffer, snapshot, train_task  # noqa: E402
from run_gnn import fit_mode, km, predict  # noqa: E402
from run_r2 import (  # noqa: E402
    LAMBDAS,
    SEEDS,
    anchor_ewc,
    cost_of,
    fit_sequential,
    greedy,
    pack,
    policies_from_scores,
    window_counts,
)

LABEL = "synthetic positive control"
NOTE = (
    "This says nothing about real earthquakes. "
    "The 2-8 Hz wavelet is added on the 100 Hz trace, then resampled to 120 points the way M1 is trained."
)
SNRS = (0.1, 0.25, 0.5, 1.0, 2.0)
LEAD_S = 10.0
PACKET_S = 2.0


def safe_auc(y, s):
    y = np.asarray(y).astype(int)
    s = np.asarray(s, dtype=np.float64)
    if len(y) < 2 or len(np.unique(y)) < 2 or not np.isfinite(s).all():
        return np.nan
    return float(roc_auc_score(y, s))


def unit_packet():
    n = int(PACKET_S * p3.SR)
    sos = butter(4, [2.0, 8.0], btype="bandpass", fs=p3.SR, output="sos")
    sig = sosfiltfilt(sos, np.random.default_rng(1).normal(size=n))
    sig = sig / (np.sqrt(np.mean(sig * sig)) + 1e-8)
    return sig.astype(np.float32)


def load_catalog():
    meta, _, x3000, _ = p3.arrays()
    use = meta[(meta.valid == 1) & (meta.kind == "neg_segment") & (meta.split == "test")].copy()
    use["t_start"] = pd.to_datetime(use["t_start"], utc=True, format="ISO8601")
    stations = pd.read_csv(RES / "phase0_station_metadata.csv")
    loc = {(r.network, r.station): (float(r.latitude), float(r.longitude)) for r in stations.itertuples(index=False)}
    groups = []
    for (gid, t0), g in use.groupby(["group_id", "t_start"], sort=False):
        rows = g.index.to_numpy()
        sta = list(zip(g.network.to_numpy(), g.station.to_numpy()))
        n = len(rows)
        dist = np.zeros((n, n), dtype=np.float64)
        for i in range(n):
            for j in range(i + 1, n):
                if sta[i] in loc and sta[j] in loc:
                    dist[i, j] = dist[j, i] = km(loc[sta[i]], loc[sta[j]])
        groups.append({
            "group_id": gid,
            "t": t0,
            "orig_rows": rows,
            "stations": sta,
            "station_names": g.station.to_numpy(),
            "n": n,
            "dist": dist,
            "hour": int(t0.hour),
            "dow": int(t0.dayofweek),
        })
    groups.sort(key=lambda g: (g["t"], str(g["group_id"])))
    labels = np.random.default_rng(0).integers(0, 2, size=len(groups))
    if labels.sum() == 0 or labels.sum() == len(labels):
        labels[: len(labels) // 2] = 1
        labels[len(labels) // 2 :] = 0
    fit_end = int(len(groups) * 0.50)
    val_end = int(len(groups) * 0.75)
    for i, g in enumerate(groups):
        g["y"] = int(labels[i])
        g["role"] = "train" if i < fit_end else "validation" if i < val_end else "test"
        g["index"] = i
    used = np.unique(np.concatenate([g["orig_rows"] for g in groups]))
    pos = {int(r): i for i, r in enumerate(used)}
    for g in groups:
        g["rows"] = np.array([pos[int(r)] for r in g["orig_rows"]], dtype=np.int64)
    print("groups", len(groups), "windows", len(used), "positives", int(labels.sum()), flush=True)
    return groups, used, np.asarray(x3000)


def moveout(stations, loc, rng):
    xy = [loc.get(sta, None) for sta in stations]
    known = [p for p in xy if p is not None]
    if not known:
        return np.zeros(len(stations))
    lat0 = float(np.mean([p[0] for p in known]))
    lon0 = float(np.mean([p[1] for p in known]))
    east, north = [], []
    for p in xy:
        if p is None:
            east.append(0.0)
            north.append(0.0)
            continue
        north.append((p[0] - lat0) * 110.574)
        east.append((p[1] - lon0) * 111.320 * np.cos(np.radians(lat0)))
    theta = float(rng.uniform(0, 2 * np.pi))
    direction = np.array([np.sin(theta), np.cos(theta)])
    proj = np.array(east) * direction[0] + np.array(north) * direction[1]
    velocity = float(rng.uniform(3.0, 8.0))
    delay = proj / velocity
    return delay - np.median(delay)


def inject(full, groups, loc, packet, snr):
    """Put the whole packet in the window. A physical delay that would clip it is moved inside."""
    full_packets = 0
    clipped = 0
    possible = 0
    half = len(packet) // 2
    lo = half
    hi = p3.WIN - (len(packet) - half)
    center0 = int(np.clip(round((p3.WIN / p3.SR - LEAD_S) * p3.SR), lo, hi - 1))
    for g in groups:
        if g["y"] != 1:
            continue
        delay = moveout(g["stations"], loc, np.random.default_rng(g["index"]))
        block = full[g["rows"]]
        for i in range(len(block)):
            possible += 1
            desired = center0 + int(round(float(delay[i]) * p3.SR))
            center = int(np.clip(desired, lo, hi - 1))
            clipped += int(center != desired)
            start = center - half
            rms = float(np.sqrt(np.mean(block[i] * block[i])) + 1e-8)
            block[i, start:start + len(packet)] += packet * (snr * rms)
            full_packets += 1
        full[g["rows"]] = block
    return full_packets / max(possible, 1), clipped / max(possible, 1)


def to_120(full):
    out = np.empty((len(full), p3.N120), dtype=np.float32)
    for i in range(len(full)):
        out[i] = np.interp(p3.GRID120, p3.GRID3000, full[i]).astype(np.float32)
    return out


def band_and_rms(full):
    sos = butter(4, [2.0, 8.0], btype="bandpass", fs=p3.SR, output="sos")
    band = np.empty(len(full), dtype=np.float64)
    rms = np.empty(len(full), dtype=np.float64)
    for i in range(len(full)):
        wave = full[i]
        rms[i] = np.sqrt(np.mean(wave * wave)) + 1e-8
        filtered = sosfiltfilt(sos, wave)
        band[i] = np.sqrt(np.mean(filtered * filtered)) + 1e-8
    return np.log(band), np.log(rms)


def matched_filter(full, packet):
    kernel = packet.astype(np.float64)
    kernel = kernel - kernel.mean()
    scale = np.sqrt(np.dot(kernel, kernel))
    nfft = 1 << (full.shape[1] + len(kernel) - 2).bit_length()
    spec_k = np.fft.rfft(kernel[::-1], nfft)
    scores = np.empty(len(full), dtype=np.float64)
    for start in range(0, len(full), 128):
        block = full[start:start + 128].astype(np.float64)
        corr = np.fft.irfft(np.fft.rfft(block, nfft, axis=1) * spec_k, nfft, axis=1)
        valid = corr[:, len(kernel) - 1:full.shape[1]]
        rms = np.sqrt(np.mean(block * block, axis=1)) + 1e-8
        scores[start:start + len(block)] = np.max(np.abs(valid), axis=1) / (rms * scale + 1e-12)
    return scores


def boot_auc(y, score, group, rng, n=1000):
    y = np.asarray(y).astype(int)
    score = np.asarray(score, dtype=np.float64)
    ids = pd.unique(group)
    buckets = {cid: np.flatnonzero(np.asarray(group) == cid) for cid in ids}
    keys = list(buckets)
    point = safe_auc(y, score)
    draws = []
    for _ in range(n):
        idx = np.concatenate([buckets[keys[i]] for i in rng.choice(len(keys), size=len(keys), replace=True)])
        draws.append(safe_auc(y[idx], score[idx]))
    draws = np.array([d for d in draws if np.isfinite(d)])
    if len(draws) == 0:
        return point, np.nan, np.nan
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return point, float(lo), float(hi)


def window_table(groups):
    rows = []
    for g in groups:
        for local, name in zip(g["rows"], g["station_names"]):
            rows.append((int(local), g["role"], g["y"], g["index"], name, g["hour"], g["dow"], g["t"]))
    frame = pd.DataFrame(rows, columns=["local", "role", "y", "group_index", "station", "hour", "dow", "t"])
    return frame.sort_values("local").reset_index(drop=True)


def m1_scores(x120, frame):
    acc = []
    latent = None
    for seed in SEEDS:
        net = TCNWithSafeAttention()
        net.load_state_dict(torch.load(RES / "components" / "R" / "run2" / f"m1_seed{seed}.pt", map_location="cpu", weights_only=True))
        net.eval()
        h = np.empty((len(x120), 64), dtype=np.float32)
        p = np.empty(len(x120), dtype=np.float32)
        with torch.no_grad():
            for start in range(0, len(x120), 2048):
                xb = torch.from_numpy(np.ascontiguousarray(x120[start:start + 2048])).unsqueeze(1)
                z = net.block3(net.block2(net.block1(xb)))
                lat = net.attention(z).squeeze(-1)
                prob = torch.softmax(net.classifier(lat), 1)[:, 1]
                h[start:start + len(lat)] = lat.numpy()
                p[start:start + len(prob)] = prob.numpy()
        acc.append(p)
        if seed == 0:
            latent = h
        del net
    mean = np.mean(np.vstack(acc), axis=0)
    return mean, latent, acc


def control_aucs(frame, log_rms, band):
    out = []
    stations = sorted(frame.station.unique())
    eye = {st: i for i, st in enumerate(stations)}
    x = np.zeros((len(frame), len(stations) + 3), dtype=np.float64)
    for i, st in enumerate(frame.station.to_numpy()):
        x[i, eye[st]] = 1.0
    x[:, -3] = log_rms[frame.local.to_numpy()]
    x[:, -2] = frame.hour.to_numpy()
    x[:, -1] = frame.dow.to_numpy()
    tr = frame.role.to_numpy() == "train"
    te = frame.role.to_numpy() == "test"
    ytr = frame.y.to_numpy()[tr]
    yte = frame.y.to_numpy()[te]
    pieces = {
        "station_onehot": (0, len(stations)),
        "log_rms": (len(stations), len(stations) + 1),
        "hour": (len(stations) + 1, len(stations) + 2),
        "day": (len(stations) + 2, len(stations) + 3),
    }
    out.append(("bandpower_2_8hz", "window", safe_auc(yte, band[frame.local.to_numpy()][te])))
    for name, (a, b) in pieces.items():
        if len(np.unique(ytr)) < 2:
            out.append((name, "window", np.nan))
            continue
        clf = LogisticRegression(max_iter=500)
        clf.fit(x[tr, a:b], ytr)
        score = clf.predict_proba(x[te, a:b])[:, 1]
        out.append((name, "window", safe_auc(yte, score)))
    return out


def gnn_aucs(groups, x120):
    packed = {role: [g for g in groups if g["role"] == role] for role in ("train", "validation", "test")}
    rows = []
    y = np.array([g["y"] for g in packed["test"]])
    for mode in ("G0", "G1", "G3"):
        scores = []
        for seed in SEEDS:
            net, _ = fit_mode(mode, packed, x120, seed)
            scores.append(predict(net, packed["test"], x120, seed))
            del net
        rows.append((mode, "group", safe_auc(y, np.mean(np.vstack(scores), axis=0))))
    return rows


def policy_rows(frame, mean_p, latent, snr):
    roles = {}
    for role in ("train", "validation", "test"):
        mask = frame.role.to_numpy() == role
        roles[role] = mask
    y = {role: frame.y.to_numpy()[roles[role]] for role in roles}
    p = {role: mean_p[frame.local.to_numpy()][roles[role]] for role in roles}
    pred, _ = policies_from_scores(p["train"], p["validation"], p["test"], y["train"], y["validation"], y["test"])
    tr = roles["train"]
    va = roles["validation"]
    te = roles["test"]
    htr = latent[frame.local.to_numpy()][tr]
    ptr = mean_p[frame.local.to_numpy()][tr]
    mu, sd = htr.mean(0), htr.std(0)
    sd[sd < 1e-6] = 1.0
    s_tr = pack(htr, ptr, mu, sd)
    s_va = pack(latent[frame.local.to_numpy()][va], mean_p[frame.local.to_numpy()][va], mu, sd)
    s_te = pack(latent[frame.local.to_numpy()][te], p["test"], mu, sd)
    events = frame.group_index.to_numpy()
    times = pd.to_datetime(frame.t).astype("int64").to_numpy() / 1e9
    chosen = {}
    tuning = []
    for gamma in (0.5, 0.9):
        best_lam, best_cost = None, None
        late, fish, star, init = anchor_ewc(s_tr, y["train"], events[tr], times[tr], 0, gamma, passes=1)
        for lam in LAMBDAS:
            net = fit_sequential(
                s_tr[late], y["train"][late], events[tr][late], times[tr][late],
                0, gamma, float(lam), passes=1, fisher=fish, star=star, init=init,
            )
            guess = greedy(net, s_va)
            fp, fn = window_counts(y["validation"], guess)
            cost = cost_of(fp, fn, 10)
            tuning.append({"snr": snr, "gamma": gamma, "lambda": float(lam), "validation_cost_c10": cost})
            if best_cost is None or cost < best_cost:
                best_lam, best_cost = float(lam), cost
        chosen[gamma] = best_lam
        print("synthetic gamma", gamma, "lambda", best_lam, "val", best_cost, "snr", snr, flush=True)
    pd.DataFrame(tuning).to_csv(OUT / f"ddqn_tuning_snr{snr}.csv", index=False)
    learned = {}
    for gamma, lam in ((0.5, chosen[0.5]), (0.9, chosen[0.9]), (0.0, 0.0)):
        votes = []
        state = s_tr
        ev, tm, yy = events[tr], times[tr], y["train"]
        if gamma == 0.0:
            net = fit_sequential(state, yy, ev, tm, 0, gamma, 0.0, passes=3)
        else:
            late, fish, star, init = anchor_ewc(state, yy, ev, tm, 0, gamma, passes=3)
            net = fit_sequential(state[late], yy[late], ev[late], tm[late], 0, gamma, lam, passes=3, fisher=fish, star=star, init=init)
        votes.append(greedy(net, s_te))
        learned[gamma] = votes[0]
    tab = pd.DataFrame(tuning)
    val_cost = {g: float(tab.loc[tab.gamma == g, "validation_cost_c10"].min()) for g in (0.5, 0.9)}
    p4 = min(val_cost, key=val_cost.get)
    pred[("P4", 10)] = learned[p4]
    pred[("P5", 10)] = learned[0.0]
    rows = []
    yte = y["test"]
    for policy in ("P0", "P1", "P2", "P3", "P4", "P5", "always_silent", "always_alarm"):
        mask = pred[(policy, 10)]
        fp, fn = window_counts(yte, mask)
        rows.append({
            "snr": snr, "policy": policy, "c": 10, "level": "window",
            "cost": cost_of(fp, fn, 10), "fp": fp, "fn": fn,
            "label": LABEL, "note": NOTE, "p4_gamma": p4, "lambda": json.dumps({str(k): v for k, v in chosen.items()}),
        })
    return rows


def cl_rows(frame, x120, snr):
    train = frame[frame.role == "train"].sort_values("t")
    n = len(train)
    cuts = [train.iloc[: n // 3], train.iloc[n // 3: 2 * n // 3], train.iloc[2 * n // 3:]]
    names = ("A", "B", "C")
    tasks = {}
    for name, part in zip(names, cuts):
        idx = part.local.to_numpy()
        tasks[name] = (x120[idx], part.y.to_numpy().astype(np.int64), part.log_rms.to_numpy(), part.y.to_numpy())
    rows = []
    forget = {m: [] for m in ("naive", "ewc", "replay10")}
    for seed in SEEDS:
        print("synthetic cl snr", snr, "seed", seed, flush=True)
        nets = {}
        net = new_net(seed)
        train_task(net, tasks["A"][0], tasks["A"][1], seed=seed)
        after_a = safe_auc(tasks["A"][1], _prob(net, tasks["A"][0]))
        nets["naive_A"] = after_a
        train_task(net, tasks["B"][0], tasks["B"][1], seed=seed + 100)
        train_task(net, tasks["C"][0], tasks["C"][1], seed=seed + 200)
        end_a = safe_auc(tasks["A"][1], _prob(net, tasks["A"][0]))
        forget["naive"].append((after_a, end_a))
        net_e = new_net(seed)
        train_task(net_e, tasks["A"][0], tasks["A"][1], seed=seed)
        fish = fisher_diag(net_e, tasks["A"][0], tasks["A"][1], seed)
        star = snapshot(net_e)
        train_task(net_e, tasks["B"][0], tasks["B"][1], seed=seed + 100, fisher=fish, star=star, lam=100.0)
        fish_b = fisher_diag(net_e, tasks["B"][0], tasks["B"][1], seed)
        star_b = snapshot(net_e)
        fish_ab = {k: 0.5 * (fish[k] + fish_b[k]) for k in fish}
        train_task(net_e, tasks["C"][0], tasks["C"][1], seed=seed + 200, fisher=fish_ab, star=star_b, lam=100.0)
        end_e = safe_auc(tasks["A"][1], _prob(net_e, tasks["A"][0]))
        forget["ewc"].append((after_a, end_e))
        net_r = new_net(seed)
        train_task(net_r, tasks["A"][0], tasks["A"][1], seed=seed)
        buf = replay_buffer([(tasks["A"][0], tasks["A"][1])], 0.10, seed)
        train_task(net_r, tasks["B"][0], tasks["B"][1], seed=seed + 100, replay=buf)
        buf = replay_buffer([(tasks["A"][0], tasks["A"][1]), (tasks["B"][0], tasks["B"][1])], 0.10, seed)
        train_task(net_r, tasks["C"][0], tasks["C"][1], seed=seed + 200, replay=buf)
        end_r = safe_auc(tasks["A"][1], _prob(net_r, tasks["A"][0]))
        forget["replay10"].append((after_a, end_r))
    # Control is log-RMS on task A, fit and scored on task A.
    clf = LogisticRegression(max_iter=500)
    clf.fit(tasks["A"][2].reshape(-1, 1), tasks["A"][1])
    control = safe_auc(tasks["A"][1], clf.predict_proba(tasks["A"][2].reshape(-1, 1))[:, 1])
    for method, pairs in forget.items():
        after = float(np.nanmean([a for a, _ in pairs]))
        final = float(np.nanmean([b for _, b in pairs]))
        interpretable = bool(np.isfinite(after) and np.isfinite(control) and after - control >= 0.03)
        rows.append({
            "snr": snr, "method": method, "task": "A",
            "auc_after_learning": after, "auc_at_end": final, "forgetting": after - final,
            "control_auc": control, "interpretable": interpretable,
            "guard": "interpretable" if interpretable else "not interpretable: the model had not learned more than the control",
            "label": LABEL, "note": NOTE,
        })
    return rows


def _prob(net, x):
    net.eval()
    out = np.empty(len(x), dtype=np.float64)
    with torch.no_grad():
        for i in range(0, len(x), 2048):
            xb = torch.from_numpy(np.ascontiguousarray(x[i:i + 2048])).unsqueeze(1)
            out[i:i + len(xb)] = torch.softmax(net(xb), 1)[:, 1].numpy()
    return out


def plot(auc_rows):
    frame = pd.DataFrame(auc_rows)
    fig, ax = plt.subplots(figsize=(7, 4))
    for model, part in frame.groupby("model"):
        part = part.sort_values("snr")
        ax.plot(part.snr, part.auc, marker="o", label=model)
    ax.set_xlabel("SNR")
    ax.set_ylabel("AUC")
    ax.set_title("synthetic positive control")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "fig15_synthetic_auc.png", dpi=120)
    plt.close(fig)


def row(model, snr, level, auc, lo, hi):
    return {
        "model": model, "snr": snr, "level": level, "auc": auc, "auc_p2.5": lo, "auc_p97.5": hi,
        "label": LABEL, "note": NOTE,
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    (OUT / "note.txt").write_text(LABEL + "\n" + NOTE + "\n", encoding="utf-8")
    (OUT / "stability.txt").write_text(
        "G0, G1, G2 and G3 use Adam at learning rate 1e-3, gradient clipping at 1.0, 15 epochs and five seeds. "
        "The printed grad is the norm before the clip. The printed score_std is the standard deviation of the validation scores. "
        "On the interrupted synthetic run it moved from about 0.004 to about 0.36 while validation AUC stayed near 0.5. "
        "No variant was given a different learning rate or a different number of epochs.\n",
        encoding="utf-8",
    )
    groups, used, x3000 = load_catalog()
    stations = pd.read_csv(RES / "phase0_station_metadata.csv")
    loc = {(r.network, r.station): (float(r.latitude), float(r.longitude)) for r in stations.itertuples(index=False)}
    packet = unit_packet()
    base = np.array(x3000[used], dtype=np.float32)
    frame = window_table(groups)
    te = frame.role.to_numpy() == "test"
    yte = frame.y.to_numpy()[te]
    group_te = frame.group_index.to_numpy()[te]
    local_te = frame.local.to_numpy()[te]
    rng = np.random.default_rng(0)
    detect_rows = []
    for snr in SNRS:
        print("snr", snr, flush=True)
        full = base.copy()
        covered, clipped = inject(full, groups, loc, packet, snr)
        print("full packet", covered, "clipped moveout", clipped, flush=True)
        matched = matched_filter(full, packet)
        spec = np.fft.rfft(full, axis=1)
        freq = np.fft.rfftfreq(full.shape[1], d=1.0 / p3.SR)
        band = np.log(np.sqrt(np.sum(np.abs(spec[:, (freq >= 2.0) & (freq <= 8.0)]) ** 2, axis=1)) + 1e-8)
        for name, score in (("matched_filter", matched), ("bandpower_2_8hz", band)):
            point, lo, hi = boot_auc(yte, score[local_te], group_te, rng)
            detect_rows.append(row(name, snr, "window", point, lo, hi))
            print(name, snr, point, lo, hi, flush=True)
        del full
        pd.DataFrame(detect_rows).to_csv(OUT / "detectability.csv", index=False)
    gate = [r for r in detect_rows if r["snr"] == 1.0]
    if gate and all(r["auc"] < 0.7 for r in gate):
        (OUT / "injection_broken.txt").write_text(
            "At SNR 1 the matched filter and the 2-8 Hz band energy both have AUC below 0.7. The injection is defective.\n",
            encoding="utf-8",
        )
        raise SystemExit("injection defective at SNR 1")
    auc_rows = list(detect_rows)
    m1_aucs = []
    for snr in SNRS:
        full = base.copy()
        inject(full, groups, loc, packet, snr)
        x120 = to_120(full)
        log_rms = np.log(np.sqrt(np.mean(full.astype(np.float64) ** 2, axis=1)) + 1e-8)
        mean_p, _, _ = m1_scores(x120, frame)
        point, lo, hi = boot_auc(yte, mean_p[local_te], group_te, rng)
        auc_rows.append(row("M1", snr, "window", point, lo, hi))
        m1_aucs.append(point)
        print("M1", snr, point, lo, hi, flush=True)
        work = frame.copy()
        for name in ("station_onehot", "log_rms", "hour", "day"):
            point, lo, hi = boot_auc(yte, work_score(work, log_rms, name), group_te, rng)
            auc_rows.append(row(name, snr, "window", point, lo, hi))
            print(name, snr, point, lo, hi, flush=True)
        pd.DataFrame(auc_rows).to_csv(OUT / "synthetic_auc.csv", index=False)
        del full, x120
    if max(m1_aucs) < 0.7:
        (OUT / "m1_result.txt").write_text(
            "M1 لا يستغل إشارة معروفة\nThe graph models are not judged on this environment.\n",
            encoding="utf-8",
        )
        print("M1 does not exploit the known signal; GNN is not judged", flush=True)
    plot(auc_rows)
    print("done", flush=True)


def work_score(frame, log_rms, name):
    """Scores on the test rows, in test-row order, for one control."""
    stations = sorted(frame.station.unique())
    eye = {st: i for i, st in enumerate(stations)}
    x = np.zeros((len(frame), len(stations) + 3), dtype=np.float64)
    for i, st in enumerate(frame.station.to_numpy()):
        x[i, eye[st]] = 1.0
    x[:, -3] = log_rms[frame.local.to_numpy()]
    x[:, -2] = frame.hour.to_numpy()
    x[:, -1] = frame.dow.to_numpy()
    tr = frame.role.to_numpy() == "train"
    te = frame.role.to_numpy() == "test"
    pieces = {
        "station_onehot": (0, len(stations)),
        "log_rms": (len(stations), len(stations) + 1),
        "hour": (len(stations) + 1, len(stations) + 2),
        "day": (len(stations) + 2, len(stations) + 3),
    }
    a, b = pieces[name]
    clf = LogisticRegression(max_iter=500)
    clf.fit(x[tr, a:b], frame.y.to_numpy()[tr])
    return clf.predict_proba(x[te, a:b])[:, 1]


if __name__ == "__main__":
    main()
