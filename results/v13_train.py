"""Train and score the post-arrival models. Plan: results/v13_plan.md.

Test rows are not scored until the weights and the best control are fixed.
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

import phase1e_controls as p1e
import phase3b_train as p3
import v13_common as C
from v13_prepare import file_for, index_of, load_trace

warnings.filterwarnings("ignore", message="Discarding nonzero nanoseconds")

WEIGHTS = C.V13 / "weights"
SCORES = C.V13 / "scores"
OFFSETS = np.arange(-10, 61)


def cache_mm(name, width):
    path = C.CACHE3B / name
    n = path.stat().st_size // 4 // width
    return np.memmap(path, dtype=np.float32, mode="r", shape=(n, width))


def matrix_from(frame, pos_name, cache_name, width):
    pos = np.load(C.V13 / pos_name, mmap_mode="r")
    cache = cache_mm(cache_name, width)
    loc = frame["loc"].to_numpy().astype(int)
    is_pos = frame["source"].to_numpy() == "pos"
    out = np.empty((len(frame), width), np.float32)
    if np.any(is_pos):
        out[is_pos] = np.asarray(pos[loc[is_pos]])
    if np.any(~is_pos):
        out[~is_pos] = np.asarray(cache[loc[~is_pos]])
    return out


def read_table(path):
    return pd.read_csv(path, low_memory=False)


def split_idx(frame):
    sp = frame["split"].to_numpy()
    return (
        np.flatnonzero(sp == "train"),
        np.flatnonzero(sp == "validation"),
        np.flatnonzero(sp == "test"),
    )


def onehot(stations, cols):
    eye = {s: i for i, s in enumerate(cols)}
    m = np.zeros((len(stations), len(cols)), dtype=np.float64)
    for i, s in enumerate(stations):
        j = eye.get(s)
        if j is not None:
            m[i, j] = 1.0
    return m


def time_design(t_start):
    t = pd.to_datetime(t_start, utc=True, format="ISO8601")
    if isinstance(t, pd.DatetimeIndex):
        hour_frac = t.hour + t.minute / 60.0
        dow_i = t.dayofweek
    else:
        hour_frac = t.dt.hour.to_numpy() + t.dt.minute.to_numpy() / 60.0
        dow_i = t.dt.dayofweek.to_numpy()
    hour = np.column_stack([
        np.sin(2 * np.pi * hour_frac / 24.0),
        np.cos(2 * np.pi * hour_frac / 24.0),
    ])
    dow = np.eye(7, dtype=np.float64)[np.asarray(dow_i, dtype=int)]
    return hour, dow


def designs(frame, cols):
    hour, dow = time_design(frame["t_start"])
    return {
        "station_onehot": onehot(frame["station"].tolist(), cols),
        "log_rms": frame["log_rms"].to_numpy(dtype=float).reshape(-1, 1),
        "hour_of_day": hour,
        "day_of_week": dow,
    }


def fit_save_controls(frame):
    """Fit on train. Score validation only. Write the best-control choice."""
    tr, va, _te = split_idx(frame)
    y = frame["label"].to_numpy().astype(int)
    cols = sorted(frame.iloc[tr]["station"].unique())
    mats = designs(frame, cols)
    ytr, yva = y[tr], y[va]
    val_auc = {}
    store = {"station_cols": np.array(cols, dtype=object)}
    for name, mat in mats.items():
        clf = LogisticRegression(max_iter=500, random_state=0)
        clf.fit(mat[tr], ytr)
        val_auc[name] = C.roc_auc(yva, clf.decision_function(mat[va]))
        store[f"{name}_coef"] = clf.coef_.ravel().astype(np.float64)
        store[f"{name}_intercept"] = np.array([float(clf.intercept_[0])], dtype=np.float64)
    val_auc["B1"] = C.roc_auc(yva, frame["b1"].to_numpy(dtype=float)[va])
    order = ["station_onehot", "log_rms", "B1"]
    chosen, best = order[0], -1.0
    for name in order:
        auc = val_auc[name]
        if auc is not None and auc > best:
            best, chosen = auc, name
    path = C.V13 / "best_control.json"
    payload = {"chosen": chosen, "validation_auc": {k: None if v is None else float(v) for k, v in val_auc.items()}, "tau": C.PRIMARY_TAU}
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        if old.get("chosen") != chosen:
            raise SystemExit(f"best control changed from {old.get('chosen')} to {chosen}")
    else:
        C.write_json(path, payload)
    np.savez(C.V13 / "control_coef_tau3.npz", **store)
    rows = [C.row("validation", "roc_auc", "auc", val_auc[name], tau=C.PRIMARY_TAU, model=name) for name in val_auc]
    code = {"station_onehot": 0, "log_rms": 1, "B1": 2}[chosen]
    rows.append(C.row("validation", "best_control", "code", code, tau=C.PRIMARY_TAU, text=chosen))
    C.manifest_add(rows)
    C.log(f"best control {chosen} validation { {k: None if val_auc[k] is None else round(val_auc[k], 4) for k in order} }")
    return chosen


def new_net():
    return p1e.TCNWithSafeAttention()


def save_net(net, epoch, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    torch.save(net.state_dict(), dest)
    dest.with_suffix(".json").write_text(json.dumps({"epoch": int(epoch)}), encoding="utf-8")


def load_net(dest):
    net = new_net()
    state = torch.load(dest, map_location="cpu", weights_only=True)
    net.load_state_dict(state)
    net.eval()
    epoch = json.loads(dest.with_suffix(".json").read_text(encoding="utf-8"))["epoch"]
    return net, epoch


def score_matrix(net, x, zscore, batch=1024):
    net.eval()
    out = np.empty(len(x), dtype=np.float64)
    with torch.no_grad():
        for s in range(0, len(x), batch):
            xb = np.array(x[s:s + batch], dtype=np.float32)
            if zscore:
                mu = xb.mean(axis=1, keepdims=True)
                sd = xb.std(axis=1, keepdims=True)
                xb = (xb - mu) / np.maximum(sd, 1e-6)
            xt = torch.from_numpy(np.ascontiguousarray(xb)).unsqueeze(1)
            out[s:s + len(xb)] = torch.softmax(net(xt), dim=1)[:, 1].numpy()
    return out


def train_seeds(x, y, tr, va, tag, zscore, batch, monitor=False):
    WEIGHTS.mkdir(parents=True, exist_ok=True)
    for seed in C.SEEDS:
        if C.past_hard_stop():
            C.log("hard stop during training")
            return False
        dest = WEIGHTS / f"{tag}_seed{seed}.pt"
        if dest.exists():
            C.log(f"{tag} seed {seed} cached")
            continue
        C.log(f"{tag} seed {seed}")
        mon = None
        if monitor:
            pos = va[y[va] == 1]
            neg = va[y[va] == 0]
            rng = np.random.default_rng(0)
            take = rng.choice(neg, size=min(2000, len(neg)), replace=False)
            mon = np.concatenate([pos, take])
            p3.train_tcn.y_mon = y[mon]
        net, epoch = p3.train_tcn(x, tr, y[tr], va, y[va], seed, zscore, batch, mon)
        save_net(net, epoch, dest)
        del net
    return all((WEIGHTS / f"{tag}_seed{seed}.pt").exists() for seed in C.SEEDS)


def mean_score(tag, x, zscore):
    SCORES.mkdir(parents=True, exist_ok=True)
    acc = []
    epochs = []
    for seed in C.SEEDS:
        dest = WEIGHTS / f"{tag}_seed{seed}.pt"
        cached = SCORES / f"{tag}_seed{seed}.npy"
        epochs.append(int(json.loads(dest.with_suffix(".json").read_text(encoding="utf-8"))["epoch"]))
        if cached.exists():
            acc.append(np.load(cached))
            continue
        net, _ep = load_net(dest)
        s = score_matrix(net, x, zscore)
        np.save(cached, s)
        acc.append(s)
        del net
    stacked = np.vstack(acc)
    mean = stacked.mean(axis=0)
    np.save(SCORES / f"{tag}_mean.npy", mean)
    return stacked, mean, epochs


def apply_controls(frame):
    blob = np.load(C.V13 / "control_coef_tau3.npz", allow_pickle=True)
    cols = blob["station_cols"].tolist()
    mats = designs(frame, cols)
    out = {}
    for name in ("station_onehot", "log_rms", "hour_of_day", "day_of_week"):
        coef = blob[f"{name}_coef"]
        intercept = float(blob[f"{name}_intercept"][0])
        out[name] = mats[name] @ coef + intercept
    out["B1"] = frame["b1"].to_numpy(dtype=float)
    return out


def add_auc_rows(rows, y, s, groups, tau, model, stratum=""):
    point, lo, hi = C.boot_auc(y, s, groups)
    rows.append(C.row("auc", "roc_auc", "point", point, tau=tau, model=model, stratum=stratum))
    rows.append(C.row("auc", "roc_auc", "ci_low", lo, tau=tau, model=model, stratum=stratum))
    rows.append(C.row("auc", "roc_auc", "ci_high", hi, tau=tau, model=model, stratum=stratum))
    rows.append(C.row("auc", "roc_auc", "n", int(len(y)), tau=tau, model=model, stratum=stratum))
    rows.append(C.row("auc", "roc_auc", "n_pos", int(np.sum(y)), tau=tau, model=model, stratum=stratum))
    rows.append(C.row("auc", "roc_auc", "n_groups", int(pd.unique(groups).size), tau=tau, model=model, stratum=stratum))
    return point, lo, hi


def eval_frame(frame, mean, stacked, epochs, model, tau, rows, strata=False):
    _tr, _va, te = split_idx(frame)
    y = frame["label"].to_numpy().astype(int)
    groups = frame["group_id"].to_numpy()
    point, lo, hi = add_auc_rows(rows, y[te], mean[te], groups[te], tau, model)
    seed_aucs = [C.roc_auc(y[te], stacked[i, te]) for i in range(stacked.shape[0])]
    rows.append(C.row("auc", "roc_auc", "seed_mean", float(np.mean(seed_aucs)), tau=tau, model=model))
    rows.append(C.row("auc", "roc_auc", "seed_sd", float(np.std(seed_aucs, ddof=1)), tau=tau, model=model))
    rows.append(C.row("auc", "roc_auc", "epoch_mean", float(np.mean(epochs)), tau=tau, model=model))
    C.log(f"{model} tau {tau} auc {None if point is None else round(point, 4)}")
    if strata:
        sub_y = y[te]
        sub_s = mean[te]
        sub_g = groups[te]
        dist = C.dist_bin(frame["distance_km"].to_numpy()[te])
        mag = C.mag_bin(frame["mag"].to_numpy()[te])
        station = frame["station"].to_numpy()[te]
        for label, keys in (("distance", dist), ("magnitude", mag), ("station", station)):
            for key in pd.unique(keys):
                m = keys == key
                if m.sum() < 2 or len(np.unique(sub_y[m])) < 2:
                    rows.append(C.row("strata", "roc_auc", "point", float("nan"), tau=tau, model=model, stratum=f"{label}:{key}"))
                    continue
                add_auc_rows(rows, sub_y[m], sub_s[m], sub_g[m], tau, model, stratum=f"{label}:{key}")
    return point


def stage_primary():
    if C.past_hard_stop():
        C.manifest_add([C.row("status", "primary", "not_run", 1, text="hard stop")])
        return
    frame = read_table(C.V13 / "frame_tau3.csv")
    y = frame["label"].to_numpy().astype(np.int64)
    tr, va, _te = split_idx(frame)
    chosen = fit_save_controls(frame)
    C.log(f"control locked {chosen}")
    x = matrix_from(frame, "pos_x120.npy", "X120.dat", C.N120)
    ok = train_seeds(x, y, tr, va, "M3_tau3", True, 64, monitor=False)
    if not ok:
        C.manifest_add([C.row("status", "primary_M3", "not_run", 1)])
        return
    plac_path = C.V13 / "frame_placebo.csv"
    if plac_path.exists():
        plac = read_table(plac_path)
        yp = plac["label"].to_numpy().astype(np.int64)
        trp, vap, _ = split_idx(plac)
        xp = matrix_from(plac, "pos_x120.npy", "X120.dat", C.N120)
        train_seeds(xp, yp, trp, vap, "M3_tau3_placebo", True, 64, monitor=False)
    else:
        C.manifest_add([C.row("status", "placebo", "not_run", 1, tau=3)])
    for seed in C.SEEDS:
        if C.past_hard_stop():
            break
        dest = WEIGHTS / f"M3_tau3_perm_seed{seed}.pt"
        if dest.exists():
            continue
        C.log(f"permutation seed {seed}")
        ytr = p3.permute_labels(frame, tr, 1000 + seed)
        yva = p3.permute_labels(frame, va, 2000 + seed)
        net, epoch = p3.train_tcn(x, tr, ytr, va, yva, seed, True, 64, None)
        save_net(net, epoch, dest)
        del net
    final_primary(frame, x)


def final_primary(frame, x=None):
    """Test scores. Requires best_control.json and finished weights."""
    if not (C.V13 / "best_control.json").exists():
        raise SystemExit("best control was not locked")
    chosen = json.loads((C.V13 / "best_control.json").read_text(encoding="utf-8"))["chosen"]
    if x is None:
        x = matrix_from(frame, "pos_x120.npy", "X120.dat", C.N120)
    rows = []
    stacked, mean, epochs = mean_score("M3_tau3", x, True)
    point = eval_frame(frame, mean, stacked, epochs, "M3", C.PRIMARY_TAU, rows, strata=True)
    controls = apply_controls(frame)
    _tr, _va, te = split_idx(frame)
    y = frame["label"].to_numpy().astype(int)
    groups = frame["group_id"].to_numpy()
    yte, gte = y[te], groups[te]
    control_test = {}
    for name, score in controls.items():
        control_test[name] = score
        add_auc_rows(rows, yte, score[te], gte, C.PRIMARY_TAU, name)
        C.log(f"test {name} {C.roc_auc(yte, score[te])}")
    paired_targets = [("best_control", chosen), ("B1", "B1")]
    cached_diff = {}
    for tag, other in paired_targets:
        if other not in cached_diff:
            cached_diff[other] = C.boot_diff(yte, mean[te], controls[other][te], gte)
        diff, lo, hi = cached_diff[other]
        rows.append(C.row("paired", "difference", "point", diff, tau=3, model=f"M3_minus_{tag}", text=other))
        rows.append(C.row("paired", "difference", "ci_low", lo, tau=3, model=f"M3_minus_{tag}", text=other))
        rows.append(C.row("paired", "difference", "ci_high", hi, tau=3, model=f"M3_minus_{tag}", text=other))
        C.log(f"paired vs {tag} ({other}) {diff} [{lo}, {hi}]")
    c1_auc = int(point is not None and point >= 0.65)
    lo_best = [r for r in rows if r["model"] == "M3_minus_best_control" and r["statistic"] == "ci_low"][0]["value"]
    lo_b1 = [r for r in rows if r["model"] == "M3_minus_B1" and r["statistic"] == "ci_low"][0]["value"]

    def _above(bound):
        return isinstance(bound, (int, float, np.floating)) and np.isfinite(bound) and float(bound) > 0.03

    c1 = int(c1_auc == 1 and _above(lo_best) and _above(lo_b1))
    rows.append(C.row("criterion", "c1_auc", "pass", c1_auc, tau=3))
    rows.append(C.row("criterion", "c1_interval", "pass", c1, tau=3))
    # Distance-bin part of criterion 4, from the stratum rows just built.
    n_bins = 0
    for r in rows:
        if r["section"] == "auc" and str(r["stratum"]).startswith("distance:") and r["statistic"] == "point":
            if r["value"] is not None and r["value"] >= 0.60:
                n_bins += 1
    rows.append(C.row("criterion", "c4_distance_bins", "count", n_bins, tau=3))
    if all((WEIGHTS / f"M3_tau3_placebo_seed{s}.pt").exists() for s in C.SEEDS):
        plac = read_table(C.V13 / "frame_placebo.csv")
        xp = matrix_from(plac, "pos_x120.npy", "X120.dat", C.N120)
        st, mn, ep = mean_score("M3_tau3_placebo", xp, True)
        p_auc = eval_frame(plac, mn, st, ep, "M3_placebo", 3, rows)
        rows.append(C.row("criterion", "c3_placebo", "pass", int(p_auc is not None and abs(p_auc - 0.5) <= 0.02), tau=3))
    if all((WEIGHTS / f"M3_tau3_perm_seed{s}.pt").exists() for s in C.SEEDS):
        st, mn, ep = mean_score("M3_tau3_perm", x, True)
        r_auc = eval_frame(frame, mn, st, ep, "M3_permutation", 3, rows)
        rows.append(C.row("criterion", "c3_permutation", "pass", int(r_auc is not None and abs(r_auc - 0.5) <= 0.02), tau=3))
    rows.append(C.row("status", "primary", "not_run", 0, tau=3))
    C.manifest_add(rows)


def rate_threshold(scores, rate_per_hour):
    scores = np.asarray(scores, dtype=float)
    scores = scores[np.isfinite(scores)]
    hours = len(scores) * 30.0 / 3600.0
    allowed = int(np.floor(hours * rate_per_hour))
    if len(scores) == 0 or hours <= 0:
        return float("inf"), 0.0, 0
    if allowed <= 0:
        return float(np.max(scores)), hours, 0
    if allowed >= len(scores):
        return float(np.min(scores) - 1.0), hours, int(len(scores))
    ordered = np.sort(scores)
    thr = float(ordered[len(scores) - allowed - 1])
    return thr, hours, int(np.sum(scores > thr))


def first_delay(scores, thr):
    hit = np.flatnonzero(np.asarray(scores) > thr)
    if len(hit) == 0:
        return 60.0, 0
    return float(OFFSETS[hit[0]]), 1


def stage_delay():
    if C.past_hard_stop():
        C.manifest_add([C.row("status", "delay", "not_run", 1, text="hard stop")])
        return
    need = SCORES / "M3_tau3_mean.npy"
    if not need.exists():
        C.manifest_add([C.row("status", "delay", "not_run", 1, text="primary scores missing")])
        return
    frame = read_table(C.V13 / "frame_tau3.csv")
    mean = np.load(need)
    controls = apply_controls(frame)
    controls["M3"] = mean
    neg = frame["kind"].to_numpy() == "neg_segment"
    tv = neg & frame["split"].isin(["train", "validation"]).to_numpy()
    te_neg = neg & (frame["split"].to_numpy() == "test")
    thresholds = {}
    rows = []
    for name, score in controls.items():
        thr, hours, n_al = rate_threshold(score[tv], 1.0)
        thresholds[name] = thr
        rows.append(C.row("threshold", "per_hour", "score", thr, tau=3, model=name))
        rows.append(C.row("threshold", "train_val_hours", "hours", hours, tau=3, model=name))
        rows.append(C.row("threshold", "train_val_alarms", "count", n_al, tau=3, model=name))
        te_hours = float(te_neg.sum()) * 30.0 / 3600.0
        te_al = int(np.sum(score[te_neg] > thr))
        rows.append(C.row("false_alarm", "same_segment", "per_hour", te_al / te_hours if te_hours else float("nan"), tau=3, model=name))
        rows.append(C.row("false_alarm", "same_segment", "alarms", te_al, tau=3, model=name))
        rows.append(C.row("false_alarm", "same_segment", "hours", te_hours, tau=3, model=name))
    # Day-offset scores for M3 and the logistic controls. B1 is not run (see deviations).
    meta = read_table(C.CACHE3B / "meta.csv")
    kept = set(frame.loc[frame["kind"] == "positive", "pair_id"])
    day_kinds = ["neg_day_m2", "neg_day_m1", "neg_day_p1", "neg_day_p2"]
    day = meta[(meta["kind"].isin(day_kinds)) & (meta["valid"] == 1) & (meta["split"] == "test") & (meta["pair_id"].isin(kept))].copy()
    if len(day):
        cache = cache_mm("X120.dat", C.N120)
        xd = np.asarray(cache[day.index.to_numpy().astype(int)])
        nets = [load_net(WEIGHTS / f"M3_tau3_seed{s}.pt")[0] for s in C.SEEDS]
        sd = np.mean([score_matrix(net, xd, True) for net in nets], axis=0)
        del nets
        hour, dow = time_design(day["t_start"])
        blob = np.load(C.V13 / "control_coef_tau3.npz", allow_pickle=True)
        cols = blob["station_cols"].tolist()
        day_scores = {
            "M3": sd,
            "station_onehot": onehot(day["station"].tolist(), cols) @ blob["station_onehot_coef"] + float(blob["station_onehot_intercept"][0]),
            "log_rms": day["log_rms"].to_numpy(dtype=float) * float(blob["log_rms_coef"][0]) + float(blob["log_rms_intercept"][0]),
            "hour_of_day": hour @ blob["hour_of_day_coef"] + float(blob["hour_of_day_intercept"][0]),
            "day_of_week": dow @ blob["day_of_week_coef"] + float(blob["day_of_week_intercept"][0]),
        }
        d_hours = len(day) * 30.0 / 3600.0
        for name, score in day_scores.items():
            al = int(np.sum(score > thresholds[name]))
            rows.append(C.row("false_alarm", "day_offset", "per_hour", al / d_hours if d_hours else float("nan"), tau=3, model=name))
            rows.append(C.row("false_alarm", "day_offset", "alarms", al, tau=3, model=name))
            rows.append(C.row("false_alarm", "day_offset", "hours", d_hours, tau=3, model=name))
    rows.append(C.row("false_alarm", "day_offset", "per_hour", float("nan"), tau=3, model="B1", text="not_run_short_file"))
    # Sliding scan on test positives.
    nets = [load_net(WEIGHTS / f"M3_tau3_seed{s}.pt")[0] for s in C.SEEDS]
    blob = np.load(C.V13 / "control_coef_tau3.npz", allow_pickle=True)
    cols = blob["station_cols"].tolist()
    test_pos = frame[(frame["split"] == "test") & (frame["kind"] == "positive")].copy()
    records = []
    C.log(f"delay scan pairs {len(test_pos)}")
    for n_done, rec in enumerate(test_pos.itertuples(index=False), start=1):
        path = file_for(rec.network, rec.station, rec.event_id)
        tr = load_trace(path) if path.exists() else None
        cft = None
        raw = None
        if tr is not None:
            raw = np.asarray(tr.data, dtype=np.float64)
            if len(raw) >= 10000 + 500:
                from obspy.signal.trigger import classic_sta_lta
                cft = classic_sta_lta(raw, 500, 10000)
        t_p = pd.Timestamp(rec.t_p)
        if t_p.tzinfo is None:
            t_p = t_p.tz_localize("UTC")
        xw = np.zeros((len(OFFSETS), C.N120), dtype=np.float32)
        b1 = np.full(len(OFFSETS), -np.inf)
        rms = np.full(len(OFFSETS), np.nan)
        starts = []
        for k, off in enumerate(OFFSETS):
            t_end = t_p + pd.Timedelta(seconds=int(off))
            t_start = t_end - pd.Timedelta(seconds=30)
            starts.append(t_start)
            if tr is None:
                continue
            i0 = index_of(tr, t_start)
            if i0 is None:
                continue
            chunk = raw[i0:i0 + C.WIN]
            xw[k] = np.interp(np.linspace(0, 1, C.N120), np.linspace(0, 1, C.WIN), chunk).astype(np.float32)
            rms[k] = float(np.log(max(float(np.sqrt(np.mean(chunk * chunk))), 1e-12)))
            if cft is not None:
                b1[k] = float(np.max(cft[i0:i0 + C.WIN]))
        m3 = np.mean([score_matrix(net, xw, True, batch=128) for net in nets], axis=0)
        m3[~np.isfinite(rms)] = -np.inf
        hour, dow = time_design(starts)
        sta = onehot([rec.station] * len(OFFSETS), cols)
        series = {
            "M3": m3,
            "B1": b1,
            "log_rms": rms * float(blob["log_rms_coef"][0]) + float(blob["log_rms_intercept"][0]),
            "station_onehot": sta @ blob["station_onehot_coef"] + float(blob["station_onehot_intercept"][0]),
            "hour_of_day": hour @ blob["hour_of_day_coef"] + float(blob["hour_of_day_intercept"][0]),
            "day_of_week": dow @ blob["day_of_week_coef"] + float(blob["day_of_week_intercept"][0]),
        }
        for name in series:
            series[name] = np.where(np.isfinite(rms), series[name], -np.inf)
        row = {
            "pair_id": rec.pair_id, "group_id": rec.group_id, "station": rec.station,
            "distance_km": rec.distance_km, "mag": rec.mag,
        }
        for name, series_s in series.items():
            delay, alerted = first_delay(series_s, thresholds[name])
            row[f"delay_{name}"] = delay
            row[f"alerted_{name}"] = alerted
        # Curve uses the M3 and B1 scans at several rates. Stored below from these series via a side list.
        row["_m3"] = m3
        row["_b1"] = b1
        records.append(row)
        if n_done % 50 == 0:
            C.log(f"delay pairs {n_done}/{len(test_pos)}")
    del nets
    scan_m3 = np.vstack([r.pop("_m3") for r in records])
    scan_b1 = np.vstack([r.pop("_b1") for r in records])
    delays = pd.DataFrame(records)
    delays.to_csv(C.OUT / "v13_delays.csv", index=False)
    for name in ("M3", "B1", "log_rms", "station_onehot", "hour_of_day", "day_of_week"):
        d = delays[f"delay_{name}"].to_numpy()
        rows.append(C.row("delay", "alert", "median_s", float(np.median(d)), tau=3, model=name))
        rows.append(C.row("delay", "alert", "q25_s", float(np.percentile(d, 25)), tau=3, model=name))
        rows.append(C.row("delay", "alert", "q75_s", float(np.percentile(d, 75)), tau=3, model=name))
        alerted = delays[f"alerted_{name}"].to_numpy()
        for limit in (10, 30, 60):
            hit = float(np.mean((alerted == 1) & (d <= limit)))
            rows.append(C.row("delay", "hit_rate", f"within_{limit}s", hit, tau=3, model=name))
        rows.append(C.row("delay", "alert", "fraction", float(np.mean(alerted)), tau=3, model=name))
    diff = delays["delay_M3"].to_numpy() - delays["delay_B1"].to_numpy()
    med, lo, hi = C.boot_median(diff, delays["group_id"].to_numpy())
    rows.append(C.row("delay", "paired_difference", "median_s", med, tau=3, model="M3_minus_B1"))
    rows.append(C.row("delay", "paired_difference", "ci_low", lo, tau=3, model="M3_minus_B1"))
    rows.append(C.row("delay", "paired_difference", "ci_high", hi, tau=3, model="M3_minus_B1"))
    c2 = int(med < 0 and hi < 0)
    rows.append(C.row("criterion", "c2_delay", "pass", c2, tau=3))
    # False-alarm versus hit-rate curve. Thresholds come from train+validation negatives.
    tv_m3 = mean[tv]
    tv_b1 = frame["b1"].to_numpy(dtype=float)[tv]
    te_m3 = mean[te_neg]
    te_b1 = frame["b1"].to_numpy(dtype=float)[te_neg]
    te_hours = float(te_neg.sum()) * 30.0 / 3600.0
    for rate in (0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0):
        for name, tv_s, te_s, scan in (
            ("M3", tv_m3, te_m3, scan_m3),
            ("B1", tv_b1, te_b1, scan_b1),
        ):
            thr, _h, _a = rate_threshold(tv_s, rate)
            far = float(np.sum(te_s > thr) / te_hours) if te_hours else float("nan")
            alerted = np.array([first_delay(scan[i], thr)[1] for i in range(len(scan))])
            got = np.array([first_delay(scan[i], thr)[0] for i in range(len(scan))])
            hit = float(np.mean((alerted == 1) & (got <= 60)))
            rows.append(C.row("curve", "operating_point", "test_far_per_hour", far, tau=3, model=name, stratum=f"target={rate}"))
            rows.append(C.row("curve", "operating_point", "hit_within_60s", hit, tau=3, model=name, stratum=f"target={rate}"))
    rows.append(C.row("status", "delay", "not_run", 0, tau=3))
    C.manifest_add(rows)
    C.log(f"delay median difference {med} [{lo}, {hi}] pass {c2}")


def stage_loso():
    if C.past_hard_stop():
        C.manifest_add([C.row("status", "loso", "not_run", 1, text="hard stop")])
        return
    frame = read_table(C.V13 / "frame_tau3.csv")
    x = matrix_from(frame, "pos_x120.npy", "X120.dat", C.N120)
    y = frame["label"].to_numpy().astype(np.int64)
    rows = []
    n_pass = 0
    n_sta = 0
    for station in sorted(frame["station"].unique()):
        if C.past_hard_stop():
            C.manifest_add([C.row("status", "loso", "not_run", 1, text="hard stop")])
            return
        te = np.flatnonzero(frame["station"].to_numpy() == station)
        banned = set(frame.iloc[te]["group_id"])
        def allowed(split, banned=banned, station=station):
            m = (frame["split"].to_numpy() == split) & (frame["station"].to_numpy() != station) & ~frame["group_id"].isin(banned).to_numpy()
            return np.flatnonzero(m)
        tr, va = allowed("train"), allowed("validation")
        if len(tr) == 0 or len(np.unique(y[tr])) < 2 or len(te) == 0:
            rows.append(C.row("loso", "roc_auc", "point", float("nan"), tau=3, model="M3", stratum=station))
            continue
        if len(va) == 0 or len(np.unique(y[va])) < 2:
            va = tr
        tag = f"M3_tau3_loso_{station}"
        train_seeds(x, y, tr, va, tag, True, 64, monitor=False)
        if not all((WEIGHTS / f"{tag}_seed{s}.pt").exists() for s in C.SEEDS):
            rows.append(C.row("loso", "roc_auc", "point", float("nan"), tau=3, model="M3", stratum=station, text="not_run"))
            continue
        _st, mean, _ep = mean_score(tag, x[te], True)
        # mean_score scores the matrix it is given, so the saved vector matches te only.
        # Do not reuse that cache for a different matrix. The tag is station-specific, so it is safe.
        auc = C.roc_auc(y[te], mean)
        rows.append(C.row("loso", "roc_auc", "point", auc if auc is not None else float("nan"), tau=3, model="M3", stratum=station))
        rows.append(C.row("loso", "roc_auc", "n", int(len(te)), tau=3, model="M3", stratum=station))
        rows.append(C.row("loso", "roc_auc", "n_pos", int(y[te].sum()), tau=3, model="M3", stratum=station))
        n_sta += 1
        if auc is not None and auc >= 0.60:
            n_pass += 1
        C.log(f"loso {station} {auc}")
    rows.append(C.row("criterion", "c4_loso_stations", "count", n_pass, tau=3))
    rows.append(C.row("criterion", "c4_loso_ge_5", "pass", int(n_pass >= 5), tau=3))
    rows.append(C.row("status", "loso", "not_run", 0, tau=3))
    C.manifest_add(rows)


def mark_overall():
    df = C.read_manifest()
    def flag(item):
        hit = C.lookup(df, "criterion", item, "pass", tau=3)
        if hit is None or not np.isfinite(hit["value"]):
            return None
        return int(hit["value"]) == 1
    # c1 is the interval row, which already requires the AUC threshold.
    keys = ["c1_interval", "c2_delay", "c3_placebo", "c3_permutation", "c4_loso_ge_5"]
    flags = [flag(k) for k in keys]
    dist = C.lookup(df, "criterion", "c4_distance_bins", "count", tau=3)
    dist_ok = dist is not None and float(dist["value"]) >= 2
    if any(v is None for v in flags) or dist is None:
        C.manifest_add([C.row("criterion", "overall", "code", -1, tau=3, text="incomplete")])
        return
    c3 = flags[2] and flags[3]
    c4 = dist_ok and flags[4]
    overall = flags[0] and flags[1] and c3 and c4
    text = "positive" if overall else "not_established"
    C.manifest_add([
        C.row("criterion", "c3", "pass", int(c3), tau=3),
        C.row("criterion", "c4", "pass", int(c4), tau=3),
        C.row("criterion", "overall", "code", int(overall), tau=3, text=text),
    ])
    C.log(f"overall {text}")


def monitor_rows(y, va):
    pos = va[y[va] == 1]
    neg = va[y[va] == 0]
    rng = np.random.default_rng(0)
    take = rng.choice(neg, size=min(2000, len(neg)), replace=False)
    return np.concatenate([pos, take])


def stage_secondary(include_m2=True):
    """Other models and the other values of tau. Skips work that is already cached.
    The 120-sample models and the gradient-boosted model run before the 3,000-sample models.
    """
    if C.past_hard_stop():
        C.manifest_add([C.row("status", "secondary", "not_run", 1, text="hard stop")])
        return
    specs = [
        ("M1", "pos_x120.npy", "X120.dat", C.N120, False, 64, False),
        ("M3", "pos_x120.npy", "X120.dat", C.N120, True, 64, False),
    ]
    if include_m2:
        specs.extend([
            ("M2_raw", "pos_x3000.npy", "X3000.dat", C.WIN, False, 32, True),
            ("M2_z", "pos_x3000.npy", "X3000.dat", C.WIN, True, 32, True),
        ])
    rows = []
    for tau in C.TAUS:
        if C.past_hard_stop():
            break
        path = C.V13 / f"frame_tau{tau}.csv"
        if not path.exists():
            continue
        frame = read_table(path)
        y = frame["label"].to_numpy().astype(np.int64)
        tr, va, te = split_idx(frame)
        for name, pos_name, cache_name, width, zscore, batch, monitor in specs:
            if name == "M3" and tau == C.PRIMARY_TAU:
                continue
            if C.past_hard_stop():
                break
            tag = f"{name}_tau{tau}"
            C.log(f"secondary {tag}")
            x = matrix_from(frame, pos_name, cache_name, width)
            ok = train_seeds(x, y, tr, va, tag, zscore, batch, monitor=monitor)
            if not ok:
                rows.append(C.row("status", tag, "not_run", 1, tau=tau))
                continue
            stacked, mean, epochs = mean_score(tag, x, zscore)
            eval_frame(frame, mean, stacked, epochs, name, tau, rows, strata=False)
        if C.past_hard_stop():
            break
        feat = matrix_from(frame, "pos_feat.npy", "feat.dat", 8)
        gbm_ok = True
        gbm_scores = []
        for seed in C.SEEDS:
            if C.past_hard_stop():
                gbm_ok = False
                break
            dest = SCORES / f"GBM_tau{tau}_seed{seed}.npy"
            if dest.exists():
                gbm_scores.append(np.load(dest))
                continue
            rng = np.random.default_rng(seed)
            ytr = y[tr]
            local = p3.balanced_local(ytr, rng)
            rows_tr = tr[local]
            clf = GradientBoostingClassifier(n_estimators=200, learning_rate=0.1, max_depth=3, subsample=1.0, random_state=seed)
            clf.fit(np.asarray(feat[rows_tr], dtype=np.float64), ytr[local])
            best_k, best_a = 1, -1.0
            xva = np.asarray(feat[va], dtype=np.float64)
            for k, pred in enumerate(clf.staged_predict_proba(xva), start=1):
                cur = C.roc_auc(y[va], pred[:, 1])
                if cur is not None and cur > best_a + 1e-4:
                    best_a, best_k = cur, k
            acc = None
            for k, pred in enumerate(clf.staged_predict_proba(np.asarray(feat, dtype=np.float64)), start=1):
                acc = pred[:, 1]
                if k == best_k:
                    break
            np.save(dest, acc.astype(np.float32))
            gbm_scores.append(acc)
            C.log(f"GBM tau {tau} seed {seed} trees {best_k}")
        if gbm_ok and len(gbm_scores) == len(C.SEEDS):
            stacked = np.vstack(gbm_scores)
            mean = stacked.mean(axis=0)
            eval_frame(frame, mean, stacked, [0] * len(C.SEEDS), "M2_GBM", tau, rows, strata=False)
    stopped = C.past_hard_stop()
    rows.append(C.row("status", "secondary", "not_run", 1 if stopped else 0, text="hard stop" if stopped else ""))
    C.manifest_add(rows)


def gbm_mean(tau, n_rows):
    parts = []
    for seed in C.SEEDS:
        path = SCORES / f"GBM_tau{tau}_seed{seed}.npy"
        if not path.exists():
            return None
        parts.append(np.load(path))
    stacked = np.vstack(parts)
    if stacked.shape[1] != n_rows:
        return None
    return stacked.mean(axis=0)


def stage_paired():
    """Paired ROC-AUC differences on saved scores. No training and no new threshold."""
    if not (C.V13 / "best_control.json").exists():
        raise SystemExit("best control was not locked")
    chosen = json.loads((C.V13 / "best_control.json").read_text(encoding="utf-8"))["chosen"]
    if chosen != "B1":
        raise SystemExit(f"paired stage expects the locked control B1, found {chosen}")
    df = C.read_manifest()
    rows = []
    for tau in C.TAUS:
        path = C.V13 / f"frame_tau{tau}.csv"
        if not path.exists():
            continue
        frame = read_table(path)
        _tr, _va, te = split_idx(frame)
        y = frame["label"].to_numpy().astype(int)
        groups = frame["group_id"].to_numpy()
        b1 = frame["b1"].to_numpy(dtype=float)
        names = {
            "M1": SCORES / f"M1_tau{tau}_mean.npy",
            "M3": SCORES / f"M3_tau{tau}_mean.npy",
            "M2_raw": SCORES / f"M2_raw_tau{tau}_mean.npy",
            "M2_z": SCORES / f"M2_z_tau{tau}_mean.npy",
        }
        for model, score_path in names.items():
            if C.lookup(df, "paired", "difference", "point", tau=tau, model=f"{model}_minus_B1") is not None:
                C.log(f"paired {model} tau {tau} cached")
                continue
            if not score_path.exists():
                rows.append(C.row("status", f"paired_{model}", "not_run", 1, tau=tau, text="score missing"))
                continue
            mean = np.load(score_path)
            if len(mean) != len(frame):
                rows.append(C.row("status", f"paired_{model}", "not_run", 1, tau=tau, text="length mismatch"))
                continue
            diff, lo, hi = C.boot_diff(y[te], mean[te], b1[te], groups[te])
            for tag in ("best_control", "B1"):
                rows.append(C.row("paired", "difference", "point", diff, tau=tau, model=f"{model}_minus_{tag}", text=chosen))
                rows.append(C.row("paired", "difference", "ci_low", lo, tau=tau, model=f"{model}_minus_{tag}", text=chosen))
                rows.append(C.row("paired", "difference", "ci_high", hi, tau=tau, model=f"{model}_minus_{tag}", text=chosen))
            C.log(f"paired {model} tau {tau} {diff} [{lo}, {hi}]")
        model = "M2_GBM"
        if C.lookup(df, "paired", "difference", "point", tau=tau, model=f"{model}_minus_B1") is not None:
            C.log(f"paired {model} tau {tau} cached")
            continue
        mean = gbm_mean(tau, len(frame))
        if mean is None:
            rows.append(C.row("status", f"paired_{model}", "not_run", 1, tau=tau, text="score missing"))
            continue
        diff, lo, hi = C.boot_diff(y[te], mean[te], b1[te], groups[te])
        for tag in ("best_control", "B1"):
            rows.append(C.row("paired", "difference", "point", diff, tau=tau, model=f"{model}_minus_{tag}", text=chosen))
            rows.append(C.row("paired", "difference", "ci_low", lo, tau=tau, model=f"{model}_minus_{tag}", text=chosen))
            rows.append(C.row("paired", "difference", "ci_high", hi, tau=tau, model=f"{model}_minus_{tag}", text=chosen))
        C.log(f"paired {model} tau {tau} {diff} [{lo}, {hi}]")
    rows.append(C.row("status", "B2", "not_run", 1, text="seisbench not installed"))
    C.manifest_add(rows)


def main():
    stage = sys.argv[1] if len(sys.argv) > 1 else "primary"
    if stage == "primary":
        stage_primary()
    elif stage == "delay":
        stage_delay()
    elif stage == "loso":
        stage_loso()
        mark_overall()
    elif stage == "secondary":
        stage_secondary(include_m2=True)
    elif stage == "secondary-fast":
        stage_secondary(include_m2=False)
    elif stage == "paired":
        stage_paired()
    elif stage == "eval":
        final_primary(read_table(C.V13 / "frame_tau3.csv"))
    elif stage == "overall":
        mark_overall()
    else:
        raise SystemExit(f"unknown stage {stage}")


if __name__ == "__main__":
    main()
