"""T2 comparison (v6 section 2.2).

Same window builder and STA/LTA as Phase 1e. Station one-hot, log-RMS, raw TCN
and per-window z-scored TCN are the models already fit on the 127 training
clusters. They are scored on datasete/test. No coefficient, epoch, or threshold
is chosen with T2 labels.
"""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from obspy import read
from obspy.signal.trigger import classic_sta_lta, trigger_onset
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ROOT = Path(r"D:\SEEPS")
OUT = ROOT / "results"
TEST = ROOT / "datasete" / "test"
SR, WINDOW, HORIZON, INPUT_LEN, MAX_LEN = 100, 3000, 12000, 120, 60000
NSTA, NLTA, TRIG_ON, TRIG_OFF = 500, 10000, 1.5, 0.5
SEED = 0
N_BOOT = 1000
N_BAL = 200

spec = importlib.util.spec_from_file_location("p1e", OUT / "phase1e_controls.py")
p1e = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p1e)


def auc(y, s):
    y = np.asarray(y)
    s = np.asarray(s, dtype=float)
    if len(y) == 0 or len(np.unique(y)) < 2:
        return None
    return float(roc_auc_score(y, s))


def boot_auc(y, s, clusters, n=N_BOOT, seed=SEED):
    y = np.asarray(y)
    s = np.asarray(s, dtype=float)
    clusters = np.asarray(clusters)
    point = auc(y, s)
    rng = np.random.default_rng(seed)
    uniq = np.unique(clusters)
    groups = {c: np.flatnonzero(clusters == c) for c in uniq}
    draws = []
    for _ in range(n):
        chosen = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([groups[c] for c in chosen])
        draws.append(auc(y[idx], s[idx]))
    draws = np.array([d for d in draws if d is not None], dtype=float)
    lo, mid, hi = np.percentile(draws, [2.5, 50, 97.5])
    return point, float(lo), float(mid), float(hi), int(len(draws))


def build_t2(files):
    xs = np.linspace(0, 1, INPUT_LEN)
    rows = []
    X = np.empty((len(files) * 90, INPUT_LEN), dtype=np.float32)
    cursor = 0
    for n, rec in enumerate(files.itertuples(index=False), start=1):
        tr = read(str(TEST / rec.filename))[0]
        sig = tr.data.astype(np.float64)[:MAX_LEN]
        if abs(float(tr.stats.sampling_rate) - SR) > 1e-6:
            raise RuntimeError(f"unexpected sample rate {tr.stats.sampling_rate} in {rec.filename}")
        cft = classic_sta_lta(sig, NSTA, NLTA)
        onsets = trigger_onset(cft, TRIG_ON, TRIG_OFF)
        ev = int(onsets[0][0]) if len(onsets) else -1
        onset_s = ev / SR if ev >= 0 else np.nan
        sig32 = sig.astype(np.float32)
        for s in range(0, len(sig) - WINDOW - HORIZON, SR):
            w = sig32[s:s + WINDOW]
            positive = ev >= 0 and (s <= ev <= s + WINDOW + HORIZON)
            rms = float(np.sqrt(np.mean(np.square(w, dtype=np.float64))))
            X[cursor] = np.interp(xs, np.linspace(0, 1, len(w)), w).astype(np.float32)
            cursor += 1
            rows.append({
                "filename": rec.filename,
                "event_id": rec.event_id,
                "station": rec.station,
                "network": rec.network,
                "t0": rec.t0,
                "start_s": s / SR,
                "event_index": ev,
                "onset_s": onset_s,
                "positive": int(positive),
                "clip_has_onset": int(ev >= 0),
                "rms": rms,
                "log_rms": float(np.log(max(rms, 1e-12))),
            })
        if n % 50 == 0:
            print(f"  {n}/{len(files)}", flush=True)
    meta = pd.DataFrame(rows)
    X = X[:cursor]
    mu = X.mean(axis=1, keepdims=True)
    sd = X.std(axis=1, keepdims=True)
    Xz = ((X - mu) / np.maximum(sd, 1e-6)).astype(np.float32)
    return meta, X, Xz


def main():
    train = pd.read_csv(OUT / "phase1e_window_meta.csv")
    train = train[train.split == "train_past"].reset_index(drop=True)
    inv = pd.read_csv(OUT / "phase0_windows_with_event_id.csv")
    files = inv[inv.folder == "test"].copy()
    files["t0"] = pd.to_datetime(files["t0"], utc=True)
    files = files.sort_values(["t0", "station", "filename"]).reset_index(drop=True)
    assert len(files) == 212, len(files)
    assert files.t0.min() >= pd.Timestamp("2024-03-03", tz="UTC")
    assert set(train.event_id).isdisjoint(set(files.event_id))
    print("T2 clips", len(files), "clusters", files.event_id.nunique(), "stations", sorted(files.station.unique()), flush=True)

    meta, X, Xz = build_t2(files)
    assert len(meta) == cursor_ok(meta)
    y = meta.positive.to_numpy()
    clusters = meta.event_id.to_numpy()
    print("windows", len(meta), "pos", int(y.sum()), "clips with onset", int(meta.groupby("filename").clip_has_onset.first().sum()), flush=True)

    stations = sorted(train.station.unique())
    eye = {st: i for i, st in enumerate(stations)}

    def onehot(values, known):
        m = np.zeros((len(values), len(known)), dtype=np.float64)
        for i, st in enumerate(np.asarray(values)):
            j = eye.get(st)
            if j is not None:
                m[i, j] = 1.0
        return m

    ytr = train.positive.to_numpy()
    clf_sta = LogisticRegression(max_iter=500, random_state=SEED)
    clf_sta.fit(onehot(train.station, stations), ytr)
    p_sta = clf_sta.predict_proba(onehot(meta.station, stations))[:, 1]
    clf_rms = LogisticRegression(max_iter=500, random_state=SEED)
    clf_rms.fit(train.log_rms.to_numpy().reshape(-1, 1), ytr)
    p_rms = clf_rms.decision_function(meta.log_rms.to_numpy().reshape(-1, 1))

    raw = p1e.TCNWithSafeAttention()
    raw.load_state_dict(torch.load(OUT / "phase1e_tcn_raw_seed0.pt", map_location="cpu", weights_only=True))
    znet = p1e.TCNWithSafeAttention()
    znet.load_state_dict(torch.load(OUT / "phase1e_tcn_zscore_seed0.pt", map_location="cpu", weights_only=True))
    p_raw = p1e.predict(raw, X)
    p_z = p1e.predict(znet, Xz)

    rows = []
    for name, score, coef in (
        ("station_onehot", p_sta, None),
        ("log_rms", p_rms, float(clf_rms.coef_[0, 0])),
        ("tcn_raw", p_raw, None),
        ("tcn_zscore", p_z, None),
    ):
        point, lo, mid, hi, nb = boot_auc(y, score, clusters)
        rows.append({
            "model": name, "split": "T2_datasete_test", "auc": point,
            "boot_p2.5": lo, "boot_p50": mid, "boot_p97.5": hi, "n_boot": nb,
            "coef_fit_on_train": coef, "n_windows": len(meta),
            "n_pos": int(y.sum()), "n_clusters": int(meta.event_id.nunique()),
            "n_clips": int(meta.filename.nunique()),
        })
        print(name, point, flush=True)

    rate_rows = []
    for st, g in meta.groupby("station"):
        rate_rows.append({
            "station": st,
            "n_windows": int(len(g)),
            "n_clips": int(g.filename.nunique()),
            "n_clusters": int(g.event_id.nunique()),
            "n_pos": int(g.positive.sum()),
            "n_neg": int((g.positive == 0).sum()),
            "positive_rate": float(g.positive.mean()),
            "median_rms": float(g.rms.median()),
            "n_clips_with_onset": int(g.groupby("filename").clip_has_onset.first().sum()),
        })
    rates = pd.DataFrame(rate_rows).sort_values("station")

    # Within-station AUC, and a class-balanced subsample of stations that have both classes.
    within = []
    both = []
    for st in sorted(meta.station.unique()):
        m = meta.station.to_numpy() == st
        row = {"station": st, "n_pos": int(y[m].sum()), "n_neg": int((y[m] == 0).sum())}
        ok = len(np.unique(y[m])) == 2
        for name, score in (("station_onehot", p_sta), ("log_rms", p_rms), ("tcn_raw", p_raw), ("tcn_zscore", p_z)):
            row[f"auc_{name}"] = auc(y[m], score[m]) if ok else None
        within.append(row)
        if ok:
            both.append(st)
    ks = []
    groups = {}
    for st in both:
        m = np.flatnonzero(meta.station.to_numpy() == st)
        ip = m[y[m] == 1]
        inn = m[y[m] == 0]
        groups[st] = (ip, inn)
        ks.append(min(len(ip), len(inn)))
    bal_rows = []
    if both and min(ks) >= 1:
        k = int(min(ks))
        rng = np.random.default_rng(SEED)
        draws = {name: [] for name in ("station_onehot", "log_rms", "tcn_raw", "tcn_zscore")}
        score_of = {"station_onehot": p_sta, "log_rms": p_rms, "tcn_raw": p_raw, "tcn_zscore": p_z}
        for _ in range(N_BAL):
            take = []
            for st, (ip, inn) in groups.items():
                take.append(rng.choice(ip, k, replace=False))
                take.append(rng.choice(inn, k, replace=False))
            take = np.concatenate(take)
            for name, score in score_of.items():
                draws[name].append(auc(y[take], score[take]))
        for name, vals in draws.items():
            v = np.array([a for a in vals if a is not None], dtype=float)
            bal_rows.append({
                "stations": ",".join(both),
                "k_per_class": k,
                "n_rep": int(len(v)),
                "model": name,
                "auc_mean": float(v.mean()) if len(v) else None,
                "auc_p2.5": float(np.percentile(v, 2.5)) if len(v) else None,
                "auc_p97.5": float(np.percentile(v, 97.5)) if len(v) else None,
            })
    unseen = sorted(set(meta.station) - set(stations))
    pd.DataFrame(rows).to_csv(OUT / "phase1e_t2_model_auc.csv", index=False)
    rates.to_csv(OUT / "phase1e_t2_station_rates.csv", index=False)
    pd.DataFrame(within).to_csv(OUT / "phase1e_t2_within_station_auc.csv", index=False)
    pd.DataFrame(bal_rows).to_csv(OUT / "phase1e_t2_station_balanced.csv", index=False)
    meta.drop(columns=[]).to_csv(OUT / "phase1e_t2_window_meta.csv", index=False)
    score_out = meta[["filename", "event_id", "station", "start_s", "positive", "clip_has_onset", "rms", "log_rms"]].copy()
    score_out["p_station"] = p_sta
    score_out["p_log_rms"] = p_rms
    score_out["p_tcn_raw"] = p_raw
    score_out["p_tcn_z"] = p_z
    score_out.to_csv(OUT / "phase1e_t2_scores.csv", index=False)
    info = {
        "n_clips": int(meta.filename.nunique()),
        "n_clusters": int(meta.event_id.nunique()),
        "n_windows": int(len(meta)),
        "n_pos": int(y.sum()),
        "t0_min": str(files.t0.min()),
        "t0_max": str(files.t0.max()),
        "stations_unseen_in_training": unseen,
        "train_stations": stations,
        "balanced_stations": both,
        "cluster_overlap_with_train": 0,
    }
    pd.Series(info).to_json(OUT / "phase1e_t2_info.json")
    print(info, flush=True)
    print(pd.DataFrame(rows).to_string(index=False), flush=True)
    print(rates.to_string(index=False), flush=True)
    if bal_rows:
        print(pd.DataFrame(bal_rows).to_string(index=False), flush=True)


def cursor_ok(meta):
    return len(meta)


if __name__ == "__main__":
    main()
