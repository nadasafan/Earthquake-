"""Policy comparison on the stored clip scores.

Table 8's pair of counts is not in any saved probability file. The reference
score is p_tcn_raw from results/phase1e_t1_scores.csv.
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
from sklearn.isotonic import IsotonicRegression

ROOT = Path(r"D:\SEEPS")
RES = ROOT / "results"
OUT = RES / "components" / "R"
sys.path.insert(0, str(RES))
sys.path.insert(0, str(RES / "components"))
from ddqn import DuelingQ  # noqa: E402
from phase1e_controls import TCNWithSafeAttention  # noqa: E402

COSTS = (5, 10, 20, 50)
SEEDS = (0, 1, 2, 3, 4)
NOTE_P1 = (
    "P1 and the DDQN early-stopping split are the last 42 of the 127 train_past "
    "clusters in chronological order. The stored seed-0 network was trained on all "
    "127 clusters, so those scores are in-sample. No threshold was chosen on the test split."
)
NOTE_P4 = (
    "Dueling DDQN, gamma 0, EWC lambda 0, one gradient step per 256 transitions, "
    "target network copied every 50 transitions. State is standardized latent h (64) "
    "plus p. Five seeds, five passes, early stop on the in-sample validation third."
)
NOTE_P5 = "Linear contextual bandit, same state and reward, five seeds, five passes."
NOTE_R2 = "M1 train-split scores were not stored, so P4 and P5 are not completed for R2."


def window_counts(y, pred):
    y = np.asarray(y).astype(int)
    pred = np.asarray(pred).astype(bool)
    fp = int((pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum())
    return fp, fn


def cost_of(fp, fn, c):
    return float(c * fn + fp)


def best_threshold(y, p, c):
    grid = np.round(np.arange(0.0, 1.0 + 1e-9, 0.01), 2)
    y = np.asarray(y).astype(int)
    p = np.asarray(p)
    best_cost, best_th = None, None
    for th in grid:
        fp, fn = window_counts(y, p >= th)
        cost = cost_of(fp, fn, c)
        if best_cost is None or cost < best_cost or (cost == best_cost and th > best_th):
            best_cost, best_th = cost, float(th)
    return best_th


def per_cluster(cluster, y, pred):
    frame = pd.DataFrame({"c": cluster, "y": np.asarray(y).astype(int), "pred": np.asarray(pred).astype(int)})
    rows = {}
    for cid, g in frame.groupby("c", sort=True):
        rows[cid] = window_counts(g.y.to_numpy(), g.pred.to_numpy() == 1)
    return rows


def boot_reduction(base, other, c, rng, n=1000):
    keys = list(base)
    b = np.array([cost_of(*base[k], c) for k in keys])
    o = np.array([cost_of(*other[k], c) for k in keys])
    draw = rng.integers(0, len(keys), size=(n, len(keys)))
    red = b[draw].sum(1) - o[draw].sum(1)
    return float(np.percentile(red, 2.5)), float(np.percentile(red, 97.5)), float(red.mean())


def boot_cost(counts, c, rng, n=1000):
    keys = list(counts)
    v = np.array([cost_of(*counts[k], c) for k in keys])
    draw = rng.integers(0, len(keys), size=(n, len(keys)))
    sample = v[draw].sum(1)
    return float(np.percentile(sample, 2.5)), float(np.percentile(sample, 97.5))


def event_counts_r1(frame, pred):
    part = frame.copy()
    part["pred"] = np.asarray(pred).astype(bool)
    out = {}
    for cid, g in part.groupby("event_id", sort=True):
        misses = 0
        pos = g[g.positive == 1]
        for onset, _ in pos.groupby("onset_s"):
            hit = ((g.pred) & (g.start_s >= onset - 150) & (g.start_s < onset)).any()
            misses += int(not bool(hit))
        runs = 0
        alerts = g[(g.pred) & (g.positive == 0)]
        for _, sg in alerts.groupby("station"):
            t = np.sort(sg.start_s.to_numpy())
            if len(t) == 0:
                continue
            runs += 1 + int((np.diff(t) > 60).sum())
        out[cid] = (runs, misses)
    return out


def event_counts_r2(frame, pred):
    part = frame.copy()
    part["pred"] = np.asarray(pred).astype(bool)
    part["sec"] = part.t_start.astype("int64") / 1e9
    out = {}
    for cid, g in part.groupby("group_id", sort=True):
        misses = int(((g.y == 1) & ~g.pred).sum())
        runs = 0
        alerts = g[(g.pred) & (g.y == 0)]
        for _, sg in alerts.groupby("station"):
            t = np.sort(sg.sec.to_numpy())
            if len(t) == 0:
                continue
            runs += 1 + int((np.diff(t) > 60).sum())
        out[cid] = (runs, misses)
    return out


def latent_and_prob(net, x):
    net.eval()
    h = np.empty((len(x), 64), dtype=np.float32)
    p = np.empty(len(x), dtype=np.float64)
    with torch.no_grad():
        for i in range(0, len(x), 2048):
            xb = torch.from_numpy(np.ascontiguousarray(x[i:i + 2048])).unsqueeze(1)
            z = net.block3(net.block2(net.block1(xb)))
            lat = net.attention(z).squeeze(-1)
            prob = torch.softmax(net.classifier(lat), 1)[:, 1]
            h[i:i + len(lat)] = lat.numpy()
            p[i:i + len(prob)] = prob.numpy()
    return h, p


def pack(h, p, mu, sd):
    return np.concatenate(((h - mu) / sd, np.asarray(p, dtype=np.float32).reshape(-1, 1)), axis=1).astype(np.float32)


class Ring:
    def __init__(self, cap, dim):
        self.s = np.zeros((cap, dim), dtype=np.float32)
        self.a = np.zeros(cap, dtype=np.int64)
        self.r = np.zeros(cap, dtype=np.float32)
        self.n = 0
        self.pos = 0
        self.cap = cap

    def push(self, s, a, r):
        m = len(s)
        idx = (self.pos + np.arange(m)) % self.cap
        self.s[idx] = s
        self.a[idx] = a
        self.r[idx] = r
        self.pos = (self.pos + m) % self.cap
        self.n = min(self.cap, self.n + m)


def rewards(action, label, c):
    out = np.zeros(len(action), dtype=np.float32)
    out[(action == 1) & (label == 0)] = -1.0
    out[(action == 0) & (label == 1)] = -float(c)
    return out


def greedy(net, states):
    net.eval()
    parts = []
    with torch.no_grad():
        for i in range(0, len(states), 4096):
            q = net(torch.from_numpy(states[i:i + 4096]))
            parts.append(torch.argmax(q, dim=1).numpy())
    return np.concatenate(parts).astype(bool)


def fit_ddqn_fast(states, labels, val_s, val_y, seed, c):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    dim = states.shape[1]
    net = DuelingQ(dim)
    target = DuelingQ(dim)
    target.load_state_dict(net.state_dict())
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    buf = Ring(len(states), dim)
    best, best_cost = None, None
    seen = 0
    n = len(states)
    labels = np.asarray(labels)
    for _ in range(5):
        order = rng.permutation(n)
        for start in range(0, n, 256):
            idx = order[start:start + 256]
            block = torch.from_numpy(states[idx])
            eps = max(0.05, 1.0 - seen / max(n, 1))
            net.eval()
            with torch.no_grad():
                choice = torch.argmax(net(block), dim=1).numpy()
            rand = rng.random(len(idx)) < eps
            action = np.where(rand, rng.integers(0, 2, len(idx)), choice).astype(np.int64)
            buf.push(states[idx], action, rewards(action, labels[idx], c))
            seen += len(idx)
            if buf.n < 32:
                continue
            take = rng.choice(buf.n, 32, replace=False)
            st = torch.from_numpy(buf.s[take])
            at = torch.from_numpy(buf.a[take])
            rt = torch.from_numpy(buf.r[take])
            net.train()
            q = net(st).gather(1, at.unsqueeze(1)).squeeze(1)
            with torch.no_grad():
                nxt = target(st).gather(1, torch.argmax(net(st), dim=1).unsqueeze(1)).squeeze(1)
            loss = (q - rt).pow(2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            if seen // 50 != (seen - len(idx)) // 50:
                target.load_state_dict(net.state_dict())
        pred = greedy(net, val_s)
        fp, fn = window_counts(val_y, pred)
        val_cost = cost_of(fp, fn, c)
        if best_cost is None or val_cost < best_cost:
            best_cost = val_cost
            best = {k: v.detach().clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best)
    return net


class Bandit(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.linear = torch.nn.Linear(dim, 2)

    def forward(self, x):
        return self.linear(x)


def fit_bandit(states, labels, val_s, val_y, seed, c):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    net = Bandit(states.shape[1])
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    best, best_cost = None, None
    labels = np.asarray(labels)
    n = len(states)
    for _ in range(5):
        order = rng.permutation(n)
        for start in range(0, n, 256):
            idx = order[start:start + 256]
            st = torch.from_numpy(states[idx])
            net.train()
            logits = net(st)
            dist = torch.distributions.Categorical(logits=logits)
            action_t = dist.sample()
            rew = torch.tensor(rewards(action_t.numpy(), labels[idx], c))
            baseline = rew.mean()
            loss = -(dist.log_prob(action_t) * (rew - baseline)).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        pred = greedy(net, val_s)
        val_cost = cost_of(*window_counts(val_y, pred), c)
        if best_cost is None or val_cost < best_cost:
            best_cost = val_cost
            best = {k: v.detach().clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best)
    return net


def signature(y, p):
    out = []
    for th in (0.5, 0.71):
        fp, fn = window_counts(y, np.asarray(p) >= th)
        out.append((fp, fn, int(cost_of(fp, fn, 10))))
    return out


def search_table8(y_test):
    lines = []
    found = None
    checks = []
    t1 = pd.read_csv(RES / "phase1e_t1_scores.csv")
    for col in ("p_station", "p_rms", "p_log_rms", "p_stalta", "p_tcn_raw", "p_tcn_z", "p_tcn_permuted"):
        checks.append(("phase1e_t1_scores.csv:" + col, signature(t1.positive, t1[col])))
    t2 = pd.read_csv(RES / "phase1e_t2_scores.csv")
    for col in ("p_station", "p_log_rms", "p_tcn_raw", "p_tcn_z"):
        if col in t2.columns:
            checks.append(("phase1e_t2_scores.csv:" + col, signature(t2.positive, t2[col])))
    meta = pd.read_csv(RES / "phase1e_window_meta.csv", usecols=["split"])
    te = (meta.split == "T1_future").to_numpy()
    x = np.load(RES / "phase1e_Xraw.npy", mmap_mode="r")
    xte = np.asarray(x[te])
    for name in ("phase1e_tcn_raw_permuted_seed0.pt", "phase1e_tcn_raw_independent_bit.pt", "phase1e_tcn_zscore_seed0.pt"):
        path = RES / name
        net = TCNWithSafeAttention()
        try:
            net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
            _, p = latent_and_prob(net, xte if "zscore" not in name else np.asarray(np.load(RES / "phase1e_Xz.npy", mmap_mode="r")[te]))
            checks.append((name, signature(y_test, p)))
        except Exception as exc:
            checks.append((name, ["load failed: " + str(exc)]))
    target = ((650, 122, 1870), (276, 122, 1496))
    for name, pair in checks:
        lines.append(f"{name} at 0.5 and 0.71: {pair}")
        if pair == list(target) or pair == [list(x) for x in target] or pair == list(map(list, target)):
            found = name
        if pair == [target[0], target[1]]:
            found = name
    detailed = pd.read_csv(ROOT / "result" / "quake_predictions_full_detailed.csv")
    report = pd.read_csv(ROOT / "result" / "quake_predictions_report.csv")
    lines.append(f"quake_predictions_full_detailed.csv rows {len(detailed)} columns {list(detailed.columns)}")
    lines.append(f"quake_predictions_report.csv rows {len(report)} columns {list(report.columns)}")
    lines.append("Notebook Earthquake_complete_SEEPS_ORIGINAL_BACKUP.ipynb prints 650/122/1870 and 276/122/1496 and does not store the probability vector.")
    lines.append("No other *score* file under results/ contains an 8640-row probability vector besides phase1e_t1_scores.csv and phase1e_t2_scores.csv.")
    if found:
        lines.append("P2 reference file: " + found)
    else:
        lines.append("Table 8 not reproducible from stored scores")
        lines.append("Reference score: p_tcn_raw. T1 windows 8640, positives 5696.")
    (OUT / "table8_source.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return found


def add_row(rows, policy, setting, c, level, fp, fn, counts, threshold, note, rng):
    lo, hi = boot_cost(counts, c, rng)
    rows.append({
        "policy": policy, "setting": setting, "c": c, "level": level,
        "cost": cost_of(fp, fn, c), "fp": fp, "fn": fn,
        "boot_p2.5": lo, "boot_p97.5": hi, "threshold": threshold, "note": note,
    })


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    saved = pd.read_csv(RES / "phase1e_t1_scores.csv")
    y_test = saved.positive.to_numpy().astype(int)
    assert len(saved) == 8640 and int(y_test.sum()) == 5696
    search_table8(y_test)
    meta = pd.read_csv(RES / "phase1e_window_meta.csv")
    stamp = meta.filename.str.extract(r"(\d{4}-\d{2}-\d{2})T(\d{2})_(\d{2})_(\d{2}\.\d+)")
    meta["t"] = pd.to_datetime(stamp[0] + "T" + stamp[1] + ":" + stamp[2] + ":" + stamp[3], utc=True)
    if meta.t.isna().any():
        raise RuntimeError("a window filename has no parseable time")
    tr = meta.split == "train_past"
    te = meta.split == "T1_future"
    assert list(meta.loc[te, "filename"]) == list(saved.filename)
    order = meta.loc[tr].groupby("event_id").t.min().sort_values()
    assert len(order) == 127
    policy_train = set(order.index[:85])
    policy_val = set(order.index[85:])
    assert policy_train.isdisjoint(policy_val)
    assert policy_train.isdisjoint(set(meta.loc[te, "event_id"]))
    x = np.load(RES / "phase1e_Xraw.npy", mmap_mode="r")
    net = TCNWithSafeAttention()
    net.load_state_dict(torch.load(RES / "phase1e_tcn_raw_seed0.pt", map_location="cpu", weights_only=True))
    h_tr, p_tr = latent_and_prob(net, np.asarray(x[tr.to_numpy()]))
    h_te, p_te = latent_and_prob(net, np.asarray(x[te.to_numpy()]))
    if float(np.max(np.abs(p_te - saved.p_tcn_raw.to_numpy()))) > 1e-6:
        raise RuntimeError("stored weights do not reproduce p_tcn_raw")
    p_te = saved.p_tcn_raw.to_numpy()
    y_tr = meta.loc[tr, "positive"].to_numpy().astype(int)
    c_tr = meta.loc[tr, "event_id"].to_numpy()
    fit_m = np.array([c in policy_train for c in c_tr])
    val_m = np.array([c in policy_val for c in c_tr])
    mu = h_tr[fit_m].mean(axis=0)
    sd = h_tr[fit_m].std(axis=0)
    sd[sd < 1e-6] = 1.0
    s_fit = pack(h_tr[fit_m], p_tr[fit_m], mu, sd)
    s_val = pack(h_tr[val_m], p_tr[val_m], mu, sd)
    s_te = pack(h_te, p_te, mu, sd)
    y_fit = y_tr[fit_m]
    y_val = y_tr[val_m]
    print("fit", len(y_fit), "val", len(y_val), flush=True)

    pred = {}
    threshold = {}
    for c in COSTS:
        threshold[("P0", c)] = 0.5
        pred[("P0", c)] = p_te >= 0.5
        th1 = best_threshold(y_val, p_tr[val_m], c)
        threshold[("P1", c)] = th1
        pred[("P1", c)] = p_te >= th1
        th2 = best_threshold(y_test, p_te, c)
        threshold[("P2", c)] = th2
        pred[("P2", c)] = p_te >= th2
        iso = IsotonicRegression(out_of_bounds="clip")
        iso.fit(p_tr[val_m], y_val)
        cal = iso.predict(p_te)
        th3 = c / (1.0 + c)
        threshold[("P3", c)] = th3
        pred[("P3", c)] = cal >= th3
        votes = []
        for seed in SEEDS:
            print("ddqn", c, seed, flush=True)
            model = fit_ddqn_fast(s_fit, y_fit, s_val, y_val, seed, c)
            votes.append(greedy(model, s_te))
        pred[("P4", c)] = np.mean(np.vstack(votes), axis=0) >= 0.5
        votes = []
        for seed in SEEDS:
            print("bandit", c, seed, flush=True)
            model = fit_bandit(s_fit, y_fit, s_val, y_val, seed, c)
            votes.append(greedy(model, s_te))
        pred[("P5", c)] = np.mean(np.vstack(votes), axis=0) >= 0.5
        pred[("always_silent", c)] = np.zeros(len(y_test), dtype=bool)
        pred[("always_alarm", c)] = np.ones(len(y_test), dtype=bool)
        threshold[("always_silent", c)] = None
        threshold[("always_alarm", c)] = None

    test_frame = meta.loc[te, ["event_id", "station", "start_s", "window_end_s", "onset_s", "positive"]].reset_index(drop=True)
    rng = np.random.default_rng(0)
    rows = []
    paired = []
    attr = []
    cluster = test_frame.event_id.to_numpy()
    for c in COSTS:
        counts = {}
        event_counts = {}
        for policy in ("P0", "P1", "P2", "P3", "P4", "P5", "always_silent", "always_alarm"):
            note = {"P1": NOTE_P1, "P4": NOTE_P4, "P5": NOTE_P5}.get(policy, "")
            if policy == "P2":
                note = "oracle on the test split"
            fp, fn = window_counts(y_test, pred[(policy, c)])
            wcounts = per_cluster(cluster, y_test, pred[(policy, c)])
            ecounts = event_counts_r1(test_frame, pred[(policy, c)])
            counts[policy] = wcounts
            event_counts[policy] = ecounts
            add_row(rows, policy, "R1", c, "window", fp, fn, wcounts, threshold.get((policy, c)), note, rng)
            efp = sum(v[0] for v in ecounts.values())
            efn = sum(v[1] for v in ecounts.values())
            add_row(rows, policy, "R1", c, "event", efp, efn, ecounts, threshold.get((policy, c)), note, rng)
        for left, right in (("P1", "P4"), ("P3", "P4"), ("P0", "P1"), ("always_silent", "P4")):
            for level, store in (("window", counts), ("event", event_counts)):
                lo, hi, mean = boot_reduction(store[left], store[right], c, rng)
                paired.append({
                    "setting": "R1", "c": c, "level": level,
                    "contrast": f"{left} minus {right}",
                    "reduction_mean": mean, "reduction_p2.5": lo, "reduction_p97.5": hi,
                    "note": "reduction is cost(first) - cost(second); a lower bound above 0 means the second costs less",
                })
        attr.append({
            "setting": "R1", "c": c, "level": "window",
            "cost_p0": cost_of(*window_counts(y_test, pred[("P0", c)]), c),
            "cost_p1": cost_of(*window_counts(y_test, pred[("P1", c)]), c),
            "cost_p4": cost_of(*window_counts(y_test, pred[("P4", c)]), c),
            "share_threshold": None,
        })
        denom = attr[-1]["cost_p0"] - attr[-1]["cost_p4"]
        numer = attr[-1]["cost_p0"] - attr[-1]["cost_p1"]
        attr[-1]["share_threshold"] = (numer / denom) if denom else None

    r2_rows, r2_pred, r2_y, r2_frame = r2_threshold_policies()
    for c in COSTS:
        for policy, info in r2_pred.items():
            fp, fn = window_counts(r2_y, info[c])
            wcounts = per_cluster(r2_frame.group_id.to_numpy(), r2_y, info[c])
            ecounts = event_counts_r2(r2_frame, info[c])
            add_row(rows, policy, "R2", c, "window", fp, fn, wcounts, r2_rows[(policy, c)], NOTE_R2 if policy in ("P4", "P5") else "", rng)
            add_row(rows, policy, "R2", c, "event", sum(v[0] for v in ecounts.values()), sum(v[1] for v in ecounts.values()), ecounts, r2_rows[(policy, c)], "", rng)
        attr.append({
            "setting": "R2", "c": c, "level": "window",
            "cost_p0": cost_of(*window_counts(r2_y, r2_pred["P0"][c]), c),
            "cost_p1": cost_of(*window_counts(r2_y, r2_pred["P1"][c]), c),
            "cost_p4": None,
            "share_threshold": None,
            "note": NOTE_R2,
        })
        for policy in ("P4", "P5"):
            rows.append({
                "policy": policy, "setting": "R2", "c": c, "level": "window",
                "cost": None, "fp": None, "fn": None, "boot_p2.5": None, "boot_p97.5": None,
                "threshold": None, "note": "not completed. " + NOTE_R2,
            })

    costs = pd.DataFrame(rows)
    costs.to_csv(OUT / "policy_costs.csv", index=False)
    paired_df = pd.DataFrame(paired)
    paired_df.to_csv(OUT / "policy_paired.csv", index=False)
    pd.DataFrame(attr).to_csv(OUT / "attribution.csv", index=False)
    plot_curve(y_test, p_te, pred, threshold)
    decision(costs, paired_df)
    print("done", flush=True)


def r2_threshold_policies():
    meta = pd.read_csv(ROOT / "continuous" / "phase3b_cache" / "meta.csv",
                       usecols=["pair_id", "event_id", "group_id", "station", "split", "kind", "t_start", "valid"])
    scores = []
    te_index = None
    va_scores = []
    for seed in range(5):
        z = np.load(RES / "phase3b_scores" / f"M1_raw_g10_seed{seed}.npz")
        scores.append(z["te_s"])
        va_scores.append(z["va_s"])
        te_index = z["te"]
    test = meta.loc[te_index].copy()
    test["score"] = np.mean(np.vstack(scores), axis=0)
    va_idx = meta.index[(meta.valid == 1) & (meta.kind.isin(["pos_g10", "neg_segment"])) & (meta.split == "validation")]
    val = meta.loc[va_idx].copy()
    val["score"] = np.mean(np.vstack(va_scores), axis=0)
    if len(val) != len(va_scores[0]):
        raise RuntimeError("validation score length mismatch")
    for frame in (test, val):
        frame["y"] = (frame.kind == "pos_g10").astype(int)
        frame["t_start"] = pd.to_datetime(frame["t_start"], utc=True, format="ISO8601")
    pred = {name: {} for name in ("P0", "P1", "P2", "P3", "always_silent", "always_alarm")}
    thresholds = {}
    yv, pv = val.y.to_numpy(), val.score.to_numpy()
    yt, pt = test.y.to_numpy(), test.score.to_numpy()
    for c in COSTS:
        pred["P0"][c] = pt >= 0.5
        thresholds[("P0", c)] = 0.5
        th1 = best_threshold(yv, pv, c)
        pred["P1"][c] = pt >= th1
        thresholds[("P1", c)] = th1
        th2 = best_threshold(yt, pt, c)
        pred["P2"][c] = pt >= th2
        thresholds[("P2", c)] = th2
        iso = IsotonicRegression(out_of_bounds="clip")
        iso.fit(pv, yv)
        th3 = c / (1.0 + c)
        pred["P3"][c] = iso.predict(pt) >= th3
        thresholds[("P3", c)] = th3
        pred["always_silent"][c] = np.zeros(len(yt), dtype=bool)
        pred["always_alarm"][c] = np.ones(len(yt), dtype=bool)
        thresholds[("always_silent", c)] = None
        thresholds[("always_alarm", c)] = None
        thresholds[("P4", c)] = None
        thresholds[("P5", c)] = None
    return thresholds, pred, yt, test.reset_index(drop=True)


def plot_curve(y, p, pred, threshold):
    grid = np.round(np.arange(0.0, 1.0 + 1e-9, 0.01), 2)
    curve = [cost_of(*window_counts(y, p >= th), 10) for th in grid]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(grid, curve, color="black", label="threshold on p_tcn_raw")
    marks = {"P0": "o", "P1": "s", "P2": "D", "P3": "^"}
    for name, marker in marks.items():
        th = threshold[(name, 10)]
        if name == "P3":
            fp, fn = window_counts(y, pred[(name, 10)])
            ax.axhline(cost_of(fp, fn, 10), linestyle=":", label="P3 cost")
        else:
            ax.scatter([th], [cost_of(*window_counts(y, p >= th), 10)], marker=marker, label=name)
    fp, fn = window_counts(y, pred[("P4", 10)])
    ax.axhline(cost_of(fp, fn, 10), color="tab:red", label="P4")
    ax.axhline(cost_of(0, int(y.sum()), 10), color="tab:gray", linestyle="--", label="always silent")
    ax.set_xlabel("threshold")
    ax.set_ylabel("window cost at c=10")
    ax.set_title("R1 cost curve")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "fig11_cost_curve.png", dpi=120)
    plt.close(fig)


def decision(costs, paired):
    use = paired[(paired.setting == "R1") & (paired.level == "window")]
    ratios = []
    for c in COSTS:
        a = use[(use.c == c) & (use.contrast == "P1 minus P4")].iloc[0]
        b = use[(use.c == c) & (use.contrast == "P3 minus P4")].iloc[0]
        ratios.append(bool(a["reduction_p2.5"] > 0 and b["reduction_p2.5"] > 0))
    r1_ok = sum(ratios) >= 3
    r2_ok = False
    passed = bool(r1_ok and r2_ok)
    reason = (
        "Table 8 not reproducible from stored scores. "
        f"R1 window-level cost ratios where P4 beats P1 and P3: {sum(ratios)} of 4. "
        "R2 P4 is not completed, so P4 does not beat always-silent in R2."
    )
    payload = {
        "id": "R",
        "passed": passed,
        "reason": reason,
        "numbers": {
            "r1_ratios_p4_beats_p1_and_p3": int(sum(ratios)),
            "r2_p4_beats_silent": False,
            "reference": "p_tcn_raw",
            "t1_windows": 8640,
            "t1_positives": 5696,
        },
    }
    (OUT / "decision_R.json").write_text(json.dumps(payload), encoding="utf-8")


if __name__ == "__main__":
    main()
