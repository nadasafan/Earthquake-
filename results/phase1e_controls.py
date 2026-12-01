"""Phase 1e controls. Does not modify raw data or the notebook backup.

Trains two copies of the cell-93 residual TCN (15 epochs, Adam 1e-3, batch 64,
seed 0): one on the interpolated 120-point window, one on the same window after
per-window z-scoring. A third copy is trained on cluster-permuted training
labels as a null. Test labels are never used to choose a threshold, epoch, or
hyperparameter.
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from obspy import read
from obspy.geodetics import gps2dist_azimuth, kilometers2degrees
from obspy.signal.trigger import classic_sta_lta
from obspy.taup import TauPyModel
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset

ROOT = Path(r"D:\SEEPS")
DATA = ROOT / "datasete" / "train"
OUT = ROOT / "results"
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)

SEED = 0
PERM_SEED = 1
N_BOOT = 1000
N_PERM = 200
N_BAL = 200
MARGIN_S = 5.0
EPOCHS = 15
BATCH = 64
LR = 1e-3
SR, WINDOW, HORIZON, INPUT_LEN, MAX_LEN = 100, 3000, 12000, 120, 60000
NSTA, NLTA = 500, 10000
SPLIT = pd.Timestamp("2024-02-15", tz="UTC")

torch.set_num_threads(6)


def auc(y, s, w=None):
    y = np.asarray(y)
    s = np.asarray(s, dtype=float)
    if len(y) == 0 or len(np.unique(y)) < 2:
        return None
    if w is None:
        return float(roc_auc_score(y, s))
    w = np.asarray(w, dtype=float)
    if np.sum(w[y == 1]) <= 0 or np.sum(w[y == 0]) <= 0:
        return None
    return float(roc_auc_score(y, s, sample_weight=w))


def boot_auc(y, s, clusters, n=N_BOOT, seed=SEED, w=None):
    y = np.asarray(y)
    s = np.asarray(s, dtype=float)
    clusters = np.asarray(clusters)
    point = auc(y, s, w)
    rng = np.random.default_rng(seed)
    uniq = np.unique(clusters)
    groups = {c: np.flatnonzero(clusters == c) for c in uniq}
    draws = []
    for _ in range(n):
        chosen = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([groups[c] for c in chosen])
        draws.append(auc(y[idx], s[idx], None if w is None else w[idx]))
    draws = np.array([d for d in draws if d is not None], dtype=float)
    if len(draws) == 0:
        return point, None, None, None, 0
    lo, mid, hi = np.percentile(draws, [2.5, 50, 97.5])
    return point, float(lo), float(mid), float(hi), int(len(draws))


def macro_cluster_auc(y, s, clusters):
    y = np.asarray(y)
    s = np.asarray(s, dtype=float)
    clusters = np.asarray(clusters)
    vals = []
    for c in np.unique(clusters):
        m = clusters == c
        a = auc(y[m], s[m])
        if a is not None:
            vals.append(a)
    if not vals:
        return None, 0
    return float(np.mean(vals)), int(len(vals))


def match_weights(x, y, n_bins=10):
    """Reweight negatives so their histogram matches the positive histogram."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y)
    w = np.ones(len(y), dtype=float)
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    if len(pos) < n_bins or len(neg) < 2:
        return w, {"ok": False, "reason": "too few rows"}
    edges = np.quantile(x[pos], np.linspace(0, 1, n_bins + 1)).astype(float)
    for i in range(1, len(edges)):
        if edges[i] <= edges[i - 1]:
            edges[i] = np.nextafter(edges[i - 1], np.inf)
    edges[0] = -np.inf
    edges[-1] = np.inf
    if len(np.unique(edges)) < 4:
        return w, {"ok": False, "reason": "collapsed bins", "n_unique_edges": int(len(np.unique(edges)))}
    bp = np.digitize(x[pos], edges[1:-1], right=False)
    bn = np.digitize(x[neg], edges[1:-1], right=False)
    covered = 0
    for b in range(n_bins):
        ip = pos[bp == b]
        inn = neg[bn == b]
        if len(ip) == 0:
            continue
        if len(inn) == 0:
            w[ip] = 0.0
            continue
        covered += len(ip)
        w[inn] = len(ip) / len(inn)
    info = {
        "ok": True,
        "n_pos_covered": int(covered),
        "frac_pos_covered": float(covered / len(pos)),
        "n_pos_zero_weight": int(np.sum((y == 1) & (w == 0))),
    }
    return w, info


class ResidualBlock(nn.Module):
    def __init__(self, in_c, out_c, k, d):
        super().__init__()
        p = d * (k - 1) // 2
        self.c1 = nn.Conv1d(in_c, out_c, k, padding=p, dilation=d)
        self.r1 = nn.ReLU()
        self.c2 = nn.Conv1d(out_c, out_c, k, padding=p, dilation=d)
        self.r2 = nn.ReLU()
        self.down = nn.Conv1d(in_c, out_c, 1) if in_c != out_c else None

    def forward(self, x):
        o = self.r2(self.c2(self.r1(self.c1(x))))
        r = x if self.down is None else self.down(x)
        return F.relu(o + r)


class TCNWithSafeAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.block1 = ResidualBlock(1, 16, 7, 1)
        self.block2 = ResidualBlock(16, 32, 7, 2)
        self.block3 = ResidualBlock(32, 64, 7, 4)
        self.attention = nn.Sequential(nn.Conv1d(64, 64, 1), nn.ReLU(), nn.AdaptiveAvgPool1d(1))
        self.classifier = nn.Linear(64, 2)

    def forward(self, x):
        x = self.block3(self.block2(self.block1(x)))
        return self.classifier(self.attention(x).squeeze(-1))


class QuakeDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.from_numpy(np.ascontiguousarray(X)).unsqueeze(1)
        self.y = torch.from_numpy(np.ascontiguousarray(y.astype(np.int64)))

    def __len__(self):
        return int(self.y.shape[0])

    def __getitem__(self, i):
        return self.X[i], self.y[i]


def train_tcn(X, y, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    net = TCNWithSafeAttention()
    opt = torch.optim.Adam(net.parameters(), LR)
    crit = nn.CrossEntropyLoss()
    gen = torch.Generator()
    gen.manual_seed(seed)
    dl = DataLoader(QuakeDataset(X, y), batch_size=BATCH, shuffle=True, generator=gen)
    losses = []
    t0 = time.perf_counter()
    for ep in range(EPOCHS):
        net.train()
        tot = 0.0
        n = 0
        for xb, yb in dl:
            opt.zero_grad()
            loss = crit(net(xb), yb)
            loss.backward()
            opt.step()
            tot += float(loss.item()) * len(xb)
            n += len(xb)
        losses.append(tot / n)
        print(f"  epoch {ep+1:02d} loss {losses[-1]:.4f}", flush=True)
    print(f"  trained in {(time.perf_counter()-t0)/60:.1f} min", flush=True)
    return net, losses


def predict(net, X):
    net.eval()
    out = np.empty(len(X), dtype=np.float64)
    with torch.no_grad():
        for i in range(0, len(X), 2048):
            xb = torch.from_numpy(np.ascontiguousarray(X[i:i+2048])).unsqueeze(1)
            prob = torch.softmax(net(xb), 1)[:, 1].numpy()
            out[i:i+len(prob)] = prob
    return out


def derange(items, rng):
    items = np.asarray(items)
    for _ in range(10000):
        perm = rng.permutation(items)
        if len(items) > 1 and np.all(perm != items):
            return perm
    return perm


def permute_by_cluster(df, rng):
    y_perm = np.empty(len(df), dtype=np.int64)
    clips = {}
    for eid, g in df.groupby("event_id", sort=False):
        clips[eid] = []
        for _, gg in g.groupby("filename", sort=False):
            gg = gg.sort_values("start_s")
            clips[eid].append((gg.index.to_numpy(), gg.positive.to_numpy()))
    donors = derange(list(clips.keys()), rng)
    mapping = dict(zip(clips.keys(), donors))
    for eid, clip_list in clips.items():
        src = clips[mapping[eid]]
        for i, (idx, _) in enumerate(clip_list):
            src_y = src[i % len(src)][1]
            if len(src_y) != len(idx):
                raise RuntimeError(f"window count mismatch in {eid}")
            y_perm[idx] = src_y
    return y_perm


def build_cache():
    meta_path = OUT / "phase1e_window_meta.csv"
    raw_path = OUT / "phase1e_Xraw.npy"
    z_path = OUT / "phase1e_Xz.npy"
    if meta_path.exists() and raw_path.exists() and z_path.exists():
        print("loading cache", flush=True)
        meta = pd.read_csv(meta_path)
        return meta, np.load(raw_path), np.load(z_path)

    sta = pd.read_csv(OUT / "phase0_stalta_event_index.csv")
    sta["t0"] = pd.to_datetime(sta["t0"], utc=True)
    xs = np.linspace(0, 1, INPUT_LEN)
    rows = []
    Xbuf = np.empty((len(sta) * 90, INPUT_LEN), dtype=np.float32)
    cursor = 0
    print(f"reading {len(sta)} clips", flush=True)
    for n, rec in enumerate(sta.itertuples(index=False), start=1):
        sig = read(str(DATA / rec.filename))[0].data.astype(np.float32)[:MAX_LEN]
        cft = classic_sta_lta(sig.astype(np.float64), NSTA, NLTA)
        ev = int(rec.event_index)
        has = ev >= 0
        onset_s = float(ev) / SR if has else np.nan
        split = "T1_future" if rec.t0 >= SPLIT else "train_past"
        sig_len = min(len(sig), MAX_LEN)
        for s in range(0, sig_len - WINDOW - HORIZON, SR):
            w = sig[s:s + WINDOW]
            positive = has and (s <= ev <= s + WINDOW + HORIZON)
            if positive:
                kind = "pos_inside" if s <= ev < s + WINDOW else "pos_after_end"
            elif not has:
                kind = "neg_no_onset"
            elif ev < s:
                kind = "neg_coda"
            elif ev > s + WINDOW + HORIZON:
                kind = "neg_early"
            else:
                kind = "neg_other"
            rms = float(np.sqrt(np.mean(np.square(w, dtype=np.float64))))
            grid = np.linspace(0, 1, len(w))
            Xbuf[cursor] = np.interp(xs, grid, w).astype(np.float32)
            cursor += 1
            sl = cft[s:s + WINDOW]
            rows.append({
                "filename": rec.filename,
                "event_id": rec.event_id,
                "station": rec.station,
                "network": rec.network,
                "split": split,
                "start_s": s / SR,
                "window_end_s": (s + WINDOW) / SR,
                "event_index": ev,
                "onset_s": onset_s,
                "positive": int(positive),
                "kind": kind,
                "clip_has_onset": int(has),
                "rms": rms,
                "log_rms": float(np.log(max(rms, 1e-12))),
                "stalta_max": float(np.max(sl)) if len(sl) else 0.0,
                "stalta_end": float(sl[-1]) if len(sl) else 0.0,
            })
        if n % 100 == 0:
            print(f"  {n}/{len(sta)}", flush=True)
    meta = pd.DataFrame(rows)
    X = Xbuf[:cursor].astype(np.float32)
    mu = X.mean(axis=1, keepdims=True)
    sd = X.std(axis=1, keepdims=True)
    Xz = ((X - mu) / np.maximum(sd, 1e-6)).astype(np.float32)
    meta.to_csv(meta_path, index=False)
    np.save(raw_path, X)
    np.save(z_path, Xz)
    print("cache written", meta.shape, X.shape, flush=True)
    return meta, X, Xz


def first_p(model, depth_km, dist_deg):
    arr = model.get_travel_times(
        source_depth_in_km=float(depth_km),
        distance_in_degree=float(dist_deg),
        phase_list=["p", "P", "Pn", "Pg", "Pdiff"],
    )
    if not arr:
        return None, None
    best = min(arr, key=lambda a: a.time)
    return float(best.time), str(best.name)


def main():
    t_start = time.perf_counter()
    meta, X, Xz = build_cache()
    assert len(meta) == 84150, len(meta)
    assert int(meta.positive.sum()) == 54457
    assert int((meta.kind == "neg_other").sum()) == 0
    assert int((meta.kind == "neg_coda").sum()) == 0
    tr = meta.split == "train_past"
    te = meta.split == "T1_future"
    assert int(tr.sum()) == 75510
    assert int(te.sum()) == 8640
    assert int(meta.loc[te, "positive"].sum()) == 5696
    assert int((meta.kind == "neg_early").sum()) == 1793
    train_clusters = set(meta.loc[tr, "event_id"])
    test_clusters = set(meta.loc[te, "event_id"])
    assert train_clusters.isdisjoint(test_clusters)
    print("assertions passed", flush=True)

    ytr = meta.loc[tr, "positive"].to_numpy()
    yte = meta.loc[te, "positive"].to_numpy()
    ctr = meta.loc[tr, "event_id"].to_numpy()
    cte = meta.loc[te, "event_id"].to_numpy()

    # ----- 1e.1 station -----
    stations = sorted(meta.station.unique())
    rate_rows = []
    for st in stations:
        for split, mask in (("train_past", tr), ("T1_future", te), ("all", slice(None))):
            g = meta.loc[mask]
            g = g[g.station == st]
            rate_rows.append({
                "station": st,
                "split": split,
                "n_windows": int(len(g)),
                "n_clips": int(g.filename.nunique()),
                "n_pos": int(g.positive.sum()),
                "n_neg": int((g.positive == 0).sum()),
                "positive_rate": float(g.positive.mean()) if len(g) else None,
                "n_clusters": int(g.event_id.nunique()),
            })
    # one-hot logistic
    eye = {st: i for i, st in enumerate(stations)}

    def onehot(series):
        vals = np.asarray(series)
        m = np.zeros((len(vals), len(stations)), dtype=np.float64)
        for i, st in enumerate(vals):
            m[i, eye[st]] = 1.0
        return m
    clf_sta = LogisticRegression(max_iter=500, random_state=SEED)
    clf_sta.fit(onehot(meta.loc[tr, "station"]), ytr)
    p_sta = clf_sta.predict_proba(onehot(meta.loc[te, "station"]))[:, 1]
    a_sta, lo_sta, mid_sta, hi_sta, nboot_sta = boot_auc(yte, p_sta, cte)

    # per-station AUC of the station model is undefined: score is constant
    per_sta_const = []
    for st in stations:
        m = meta.loc[te, "station"].to_numpy() == st
        per_sta_const.append({
            "station": st,
            "n_pos": int(yte[m].sum()),
            "n_neg": int((yte[m] == 0).sum()),
            "score_nunique": int(len(np.unique(np.round(p_sta[m], 6)))),
            "auc": auc(yte[m], p_sta[m]),
        })

    # station-balanced subsample: each station contributes k pos and k neg
    rng_bal = np.random.default_rng(SEED)
    groups = {}
    ks = []
    for st in stations:
        m = np.flatnonzero(meta.loc[te, "station"].to_numpy() == st)
        ip = m[yte[m] == 1]
        inn = m[yte[m] == 0]
        groups[st] = (ip, inn)
        ks.append(min(len(ip), len(inn)))
    k_bal = int(min(ks))
    bal_draws = []
    for _ in range(N_BAL):
        idx = []
        for st, (ip, inn) in groups.items():
            idx.append(rng_bal.choice(ip, k_bal, replace=False))
            idx.append(rng_bal.choice(inn, k_bal, replace=False))
        idx = np.concatenate(idx)
        bal_draws.append(auc(yte[idx], p_sta[idx]))
    bal_draws = np.array([d for d in bal_draws if d is not None], dtype=float)

    # ----- amplitude logistics -----
    def fit_score(col):
        xtr = meta.loc[tr, col].to_numpy().reshape(-1, 1)
        xte = meta.loc[te, col].to_numpy().reshape(-1, 1)
        clf = LogisticRegression(max_iter=500, random_state=SEED)
        clf.fit(xtr, ytr)
        return clf.decision_function(xte), float(clf.coef_[0, 0])

    p_rms, coef_rms = fit_score("rms")
    p_lrms, coef_lrms = fit_score("log_rms")
    p_cft, coef_cft = fit_score("stalta_max")
    rows_simple = []
    for name, score, coef in (
        ("station_onehot", p_sta, None),
        ("rms", p_rms, coef_rms),
        ("log_rms", p_lrms, coef_lrms),
        ("stalta_max", p_cft, coef_cft),
    ):
        point, lo, mid, hi, nb = boot_auc(yte, score, cte)
        rows_simple.append({
            "model": name, "split": "T1_future", "auc": point,
            "boot_p2.5": lo, "boot_p50": mid, "boot_p97.5": hi, "n_boot": nb,
            "coef": coef,
        })

    # quantile weights on T1
    w_rms, info_rms = match_weights(meta.loc[te, "rms"].to_numpy(), yte)
    w_cft, info_cft = match_weights(meta.loc[te, "stalta_max"].to_numpy(), yte)
    print("rms match", info_rms, flush=True)
    print("stalta match", info_cft, flush=True)

    # ----- train TCNs -----
    Xtr, Xte = X[tr.to_numpy()], X[te.to_numpy()]
    Ztr, Zte = Xz[tr.to_numpy()], Xz[te.to_numpy()]
    print("training raw TCN", flush=True)
    net_raw, loss_raw = train_tcn(Xtr, ytr, SEED)
    s_raw = predict(net_raw, Xte)
    torch.save(net_raw.state_dict(), OUT / "phase1e_tcn_raw_seed0.pt")
    print("raw T1 AUC", auc(yte, s_raw), flush=True)

    print("training z-scored TCN", flush=True)
    net_z, loss_z = train_tcn(Ztr, ytr, SEED)
    s_z = predict(net_z, Zte)
    torch.save(net_z.state_dict(), OUT / "phase1e_tcn_zscore_seed0.pt")
    print("z T1 AUC", auc(yte, s_z), flush=True)

    print("training raw TCN on cluster-permuted labels", flush=True)
    rng_perm_model = np.random.default_rng(PERM_SEED)
    y_perm_model = permute_by_cluster(meta.loc[tr].reset_index(drop=True), rng_perm_model)
    # reset_index permutation aligned to positional order of the train mask
    assert len(y_perm_model) == len(ytr)
    net_perm, loss_perm = train_tcn(Xtr, y_perm_model, SEED)
    s_perm = predict(net_perm, Xte)
    torch.save(net_perm.state_dict(), OUT / "phase1e_tcn_raw_permuted_seed0.pt")
    perm_agree = float(np.mean(y_perm_model == ytr))
    print("permuted-label TCN T1 AUC", auc(yte, s_perm), "label agree", perm_agree, flush=True)

    for name, score in (("tcn_raw", s_raw), ("tcn_zscore", s_z), ("tcn_raw_permuted_labels", s_perm)):
        point, lo, mid, hi, nb = boot_auc(yte, score, cte)
        rows_simple.append({
            "model": name, "split": "T1_future", "auc": point,
            "boot_p2.5": lo, "boot_p50": mid, "boot_p97.5": hi, "n_boot": nb,
            "coef": None,
        })

    # weighted AUCs after quantile matching
    weight_rows = []
    for match_name, w, info in (("rms", w_rms, info_rms), ("stalta_max", w_cft, info_cft)):
        for model, score in (
            ("rms", p_rms), ("log_rms", p_lrms), ("stalta_max", p_cft),
            ("tcn_raw", s_raw), ("tcn_zscore", s_z), ("station_onehot", p_sta),
        ):
            weight_rows.append({
                "matched_on": match_name,
                "model": model,
                "auc_unweighted": auc(yte, score),
                "auc_reweighted": auc(yte, score, w),
                "match_ok": info.get("ok"),
                "frac_pos_covered": info.get("frac_pos_covered"),
                "n_pos_zero_weight": info.get("n_pos_zero_weight"),
            })

    # ----- 1e.3 same cluster, and within station -----
    # every cluster should be mixed; record the exceptions
    mix_rows = []
    for eid, g in meta.groupby("event_id"):
        n_on = int(g.loc[g.clip_has_onset == 1, "filename"].nunique())
        n_off = int(g.loc[g.clip_has_onset == 0, "filename"].nunique())
        mix_rows.append({
            "event_id": eid,
            "split": g.split.iloc[0],
            "n_stations_triggered": n_on,
            "n_stations_not_triggered": n_off,
            "mixed": int(n_on > 0 and n_off > 0),
        })
    mix = pd.DataFrame(mix_rows)
    te_mixed_ids = set(mix.loc[(mix.split == "T1_future") & (mix.mixed == 1), "event_id"])
    m_mix = meta.loc[te, "event_id"].isin(te_mixed_ids).to_numpy()

    same_rows = []
    clip_flag_te = meta.loc[te, "clip_has_onset"].to_numpy().astype(float)
    for model, score in (
        ("log_rms", p_lrms), ("rms", p_rms), ("stalta_max", p_cft),
        ("tcn_raw", s_raw), ("tcn_zscore", s_z), ("station_onehot", p_sta),
        ("clip_has_onset_DIAGNOSTIC", clip_flag_te),
    ):
        point, lo, mid, hi, nb = boot_auc(yte[m_mix], score[m_mix], cte[m_mix])
        mac, nmac = macro_cluster_auc(yte[m_mix], score[m_mix], cte[m_mix])
        same_rows.append({
            "contrast": "within_mixed_cluster_pooled",
            "model": model,
            "auc": point, "boot_p2.5": lo, "boot_p50": mid, "boot_p97.5": hi,
            "macro_auc_over_clusters": mac, "n_clusters_in_macro": nmac,
            "n_windows": int(m_mix.sum()),
        })

    # within station: triggering clips vs non-triggering clips
    within_sta_rows = []
    sta_te = meta.loc[te, "station"].to_numpy()
    for st in stations:
        m = sta_te == st
        both = len(np.unique(yte[m])) == 2
        row = {"station": st, "n_windows": int(m.sum()), "n_pos": int(yte[m].sum()), "n_neg": int((yte[m] == 0).sum())}
        for model, score in (
            ("log_rms", p_lrms), ("rms", p_rms), ("tcn_raw", s_raw),
            ("tcn_zscore", s_z), ("station_onehot", p_sta),
            ("clip_has_onset_DIAGNOSTIC", clip_flag_te),
        ):
            row[f"auc_{model}"] = auc(yte[m], score[m]) if both else None
        within_sta_rows.append(row)

    # equal-station macro of within-station AUCs
    for model in ("log_rms", "tcn_raw", "tcn_zscore"):
        vals = [r[f"auc_{model}"] for r in within_sta_rows if r[f"auc_{model}"] is not None]
        same_rows.append({
            "contrast": "within_station_macro",
            "model": model,
            "auc": float(np.mean(vals)) if vals else None,
            "boot_p2.5": None, "boot_p50": None, "boot_p97.5": None,
            "macro_auc_over_clusters": None,
            "n_clusters_in_macro": len(vals),
            "n_windows": int(te.sum()),
        })

    # ----- 1e.4 onset proximity, T1 positives vs all T1 negatives -----
    te_df = meta.loc[te].reset_index(drop=True)
    lead = te_df["onset_s"] - te_df["window_end_s"]
    bins = [
        ("lead_lt_0_onset_inside", lead < 0),
        ("lead_0_10", (lead >= 0) & (lead < 10)),
        ("lead_10_30", (lead >= 10) & (lead < 30)),
        ("lead_30_60", (lead >= 30) & (lead < 60)),
        ("lead_60_120", (lead >= 60) & (lead <= 120)),
    ]
    neg_m = te_df.positive.to_numpy() == 0
    prox_rows = []
    scores_te = {
        "log_rms": p_lrms, "rms": p_rms, "tcn_raw": s_raw, "tcn_zscore": s_z,
    }
    for bname, bmask in bins:
        bmask = bmask.to_numpy() & (te_df.positive.to_numpy() == 1)
        sel = bmask | neg_m
        yb = np.concatenate([np.ones(bmask.sum()), np.zeros(neg_m.sum())])
        cb = np.concatenate([
            te_df.event_id.to_numpy()[bmask],
            te_df.event_id.to_numpy()[neg_m],
        ])
        for model, score in scores_te.items():
            sb = np.concatenate([score[bmask], score[neg_m]])
            point, lo, mid, hi, nb = boot_auc(yb, sb, cb)
            prox_rows.append({
                "bin": bname,
                "model": model,
                "n_pos": int(bmask.sum()),
                "n_neg": int(neg_m.sum()),
                "n_pos_clusters": int(te_df.event_id.to_numpy()[bmask].__len__() and len(np.unique(te_df.event_id.to_numpy()[bmask]))),
                "mean_score_pos": float(score[bmask].mean()) if bmask.sum() else None,
                "mean_score_neg": float(score[neg_m].mean()) if neg_m.sum() else None,
                "auc": point, "boot_p2.5": lo, "boot_p50": mid, "boot_p97.5": hi,
            })

    # ----- 1e.6 within clip -----
    early = (te_df.kind == "neg_early").to_numpy()
    pos = (te_df.positive == 1).to_numpy()
    # clips that contain both
    both_clips = []
    for fn, g in te_df.groupby("filename"):
        if (g.kind == "neg_early").any() and (g.positive == 1).any():
            both_clips.append(fn)
    both_clips = set(both_clips)
    m_clip = te_df.filename.isin(both_clips).to_numpy() & (pos | early)
    y_clip = te_df.positive.to_numpy()[m_clip]
    c_clip = te_df.event_id.to_numpy()[m_clip]
    within_rows = []
    for model, score in scores_te.items():
        point, lo, mid, hi, nb = boot_auc(y_clip, score[m_clip], c_clip)
        # macro over clips
        vals = []
        for fn, g in te_df.loc[m_clip].groupby("filename"):
            a = auc(g.positive.to_numpy(), score[g.index.to_numpy()])
            if a is not None:
                vals.append(a)
        within_rows.append({
            "model": model,
            "n_windows": int(m_clip.sum()),
            "n_pos": int(y_clip.sum()),
            "n_neg": int((y_clip == 0).sum()),
            "n_clips": len(both_clips),
            "n_clusters": int(len(np.unique(c_clip))),
            "auc_pooled": point,
            "boot_p2.5": lo, "boot_p50": mid, "boot_p97.5": hi,
            "macro_auc_over_clips": float(np.mean(vals)) if vals else None,
            "n_clips_with_auc": len(vals),
        })

    # ----- 1e.5 taup -----
    matches = pd.read_csv(OUT / "phase0_catalogue_matches.csv")
    coords = pd.read_csv(OUT / "phase0_station_metadata.csv")
    coord = {r.station: (r.latitude, r.longitude) for r in coords.itertuples(index=False)}
    model = TauPyModel(model="iasp91")
    clips = sta_clip_table(meta)
    cat = matches.merge(clips, on="filename", how="right", suffixes=("_cat", ""))
    # clips is one row per file from meta
    p_rows = []
    n_fail = 0
    for rec in clips.itertuples(index=False):
        mrow = matches.loc[matches.filename == rec.filename]
        if len(mrow) != 1 or mrow.iloc[0]["status"] != "matched":
            continue
        mrow = mrow.iloc[0]
        depth = pd.to_numeric(mrow["depth_km"], errors="coerce")
        if not np.isfinite(depth) or depth < 0 or depth > 700:
            n_fail += 1
            continue
        if rec.station not in coord or not np.isfinite(mrow["eq_lat"]):
            n_fail += 1
            continue
        slat, slon = coord[rec.station]
        dist_m, _, _ = gps2dist_azimuth(float(mrow["eq_lat"]), float(mrow["eq_lon"]), slat, slon)
        dist_km = dist_m / 1000.0
        dist_deg = kilometers2degrees(dist_km)
        try:
            travel, phase = first_p(model, depth, dist_deg)
        except Exception:
            travel, phase = None, None
        if travel is None:
            n_fail += 1
            continue
        origin = pd.Timestamp(mrow["origin"])
        if origin.tzinfo is None:
            origin = origin.tz_localize("UTC")
        else:
            origin = origin.tz_convert("UTC")
        t_p = (origin - rec.t0).total_seconds() + travel
        p_rows.append({
            "filename": rec.filename,
            "event_id": rec.event_id,
            "station": rec.station,
            "split": rec.split,
            "onset_s": rec.onset_s,
            "origin": str(origin),
            "depth_km": float(depth),
            "distance_km": dist_km,
            "distance_deg": dist_deg,
            "travel_s": travel,
            "phase": phase,
            "predicted_p_s": t_p,
            "onset_minus_predicted_p_s": (rec.onset_s - t_p) if np.isfinite(rec.onset_s) else np.nan,
            "catalogue_distance_km": float(mrow["distance_km"]) if pd.notna(mrow["distance_km"]) else np.nan,
            "catalogue_travel_s": float(mrow["travel_s"]) if pd.notna(mrow["travel_s"]) else np.nan,
        })
    ptab = pd.DataFrame(p_rows)
    ptab.to_csv(OUT / "phase1e_predicted_p.csv", index=False)

    te_p = te_df.merge(
        ptab[["filename", "predicted_p_s", "phase", "onset_minus_predicted_p_s"]],
        on="filename", how="left", sort=False,
    )
    assert te_p.filename.tolist() == te_df.filename.tolist()
    matched_te = te_p["predicted_p_s"].notna().to_numpy()
    end_after = {}
    for margin in (0.0, MARGIN_S):
        flagged = matched_te & (te_p.positive.to_numpy() == 1) & (
            te_p.window_end_s.to_numpy() > te_p.predicted_p_s.to_numpy() - margin
        )
        keep = matched_te & ~flagged
        end_after[margin] = flagged
        for model, score in scores_te.items():
            point_all, lo1, mid1, hi1, nb1 = boot_auc(
                te_p.positive.to_numpy()[matched_te], score[matched_te], te_p.event_id.to_numpy()[matched_te]
            )
            point_drop, lo2, mid2, hi2, nb2 = boot_auc(
                te_p.positive.to_numpy()[keep], score[keep], te_p.event_id.to_numpy()[keep]
            )
            weight_rows.append({
                "matched_on": f"drop_windows_ending_after_P_minus_{margin:.0f}s",
                "model": model,
                "auc_unweighted": point_all,
                "auc_reweighted": point_drop,
                "match_ok": True,
                "frac_pos_covered": float(flagged.sum() / max((matched_te & (te_p.positive.to_numpy() == 1)).sum(), 1)),
                "n_pos_zero_weight": int(flagged.sum()),
                "boot_all": [lo1, mid1, hi1],
                "boot_drop": [lo2, mid2, hi2],
            })

    # arrival summary
    on_p = ptab.dropna(subset=["onset_minus_predicted_p_s"])
    arrival_summary = {
        "n_matched_clips_with_prediction": int(len(ptab)),
        "n_failed": int(n_fail),
        "phase_counts": ptab.phase.value_counts().to_dict() if len(ptab) else {},
        "onset_minus_p_p50": float(on_p.onset_minus_predicted_p_s.median()) if len(on_p) else None,
        "onset_minus_p_p25": float(on_p.onset_minus_predicted_p_s.quantile(0.25)) if len(on_p) else None,
        "onset_minus_p_p75": float(on_p.onset_minus_predicted_p_s.quantile(0.75)) if len(on_p) else None,
        "frac_onset_within_10s_after_p": float((on_p.onset_minus_predicted_p_s.between(0, 10)).mean()) if len(on_p) else None,
        "frac_predicted_p_before_clip_start": float((ptab.predicted_p_s < 0).mean()) if len(ptab) else None,
    }
    # T1 flagged fractions
    t1_pos = matched_te & (te_p.positive.to_numpy() == 1)
    arrival_summary["T1_matched_positives"] = int(t1_pos.sum())
    arrival_summary["T1_pos_ending_after_P"] = int((t1_pos & (te_p.window_end_s.to_numpy() > te_p.predicted_p_s.to_numpy())).sum())
    arrival_summary["T1_pos_ending_after_P_minus_5s"] = int((t1_pos & (te_p.window_end_s.to_numpy() > te_p.predicted_p_s.to_numpy() - 5)).sum())
    arrival_summary["T1_matched_clips"] = int(te_p.loc[matched_te, "filename"].nunique())
    arrival_summary["T1_matched_clusters"] = int(te_p.loc[matched_te, "event_id"].nunique())

    # ----- 1e.7 permutation of logistic models -----
    print("cluster label permutations", flush=True)
    train_df = meta.loc[tr].reset_index(drop=True)
    x_lrms_tr = train_df.log_rms.to_numpy().reshape(-1, 1)
    x_lrms_te = meta.loc[te, "log_rms"].to_numpy().reshape(-1, 1)
    x_sta_tr = onehot(train_df.station)
    x_sta_te = onehot(meta.loc[te, "station"])
    perm_aucs = {"log_rms": [], "station_onehot": [], "log_rms_plus_station": []}
    rng_p = np.random.default_rng(PERM_SEED)
    for i in range(N_PERM):
        yp = permute_by_cluster(train_df, rng_p)
        if len(np.unique(yp)) < 2:
            continue
        for key, xa, xb in (
            ("log_rms", x_lrms_tr, x_lrms_te),
            ("station_onehot", x_sta_tr, x_sta_te),
        ):
            clf = LogisticRegression(max_iter=400, random_state=SEED)
            clf.fit(xa, yp)
            perm_aucs[key].append(auc(yte, clf.decision_function(xb)))
        clf = LogisticRegression(max_iter=400, random_state=SEED)
        clf.fit(np.hstack([x_lrms_tr, x_sta_tr]), yp)
        perm_aucs["log_rms_plus_station"].append(auc(yte, clf.decision_function(np.hstack([x_lrms_te, x_sta_te]))))
        if (i + 1) % 50 == 0:
            print(f"  perm {i+1}", flush=True)
    perm_summary = []
    for k, vals in perm_aucs.items():
        v = np.array([a for a in vals if a is not None], dtype=float)
        perm_summary.append({
            "model": k,
            "n_perm": int(len(v)),
            "auc_mean": float(v.mean()),
            "auc_p2.5": float(np.percentile(v, 2.5)),
            "auc_p50": float(np.percentile(v, 50)),
            "auc_p97.5": float(np.percentile(v, 97.5)),
        })
    perm_summary.append({
        "model": "tcn_raw_one_permutation",
        "n_perm": 1,
        "auc_mean": auc(yte, s_perm),
        "auc_p2.5": None,
        "auc_p50": None,
        "auc_p97.5": None,
        "train_label_agreement_with_true": perm_agree,
        "losses": loss_perm,
    })

    # clip-flag diagnostic and score variance between clips
    diag = {
        "T1_auc_clip_has_onset": auc(yte, clip_flag_te),
        "train_auc_clip_has_onset": auc(ytr, meta.loc[tr, "clip_has_onset"].to_numpy()),
        "note": "uses the clip-level onset flag; not a legal test-time feature",
    }
    for model, score in (("tcn_raw", s_raw), ("tcn_zscore", s_z), ("log_rms", p_lrms)):
        means = pd.Series(score).groupby(te_df.filename.to_numpy()).transform("mean").to_numpy()
        ss_tot = float(np.sum((score - score.mean()) ** 2))
        ss_between = float(np.sum((means - score.mean()) ** 2))
        diag[f"T1_score_variance_fraction_between_clips_{model}"] = ss_between / ss_tot if ss_tot else None

    # how many stations per cluster have more than one clip
    dup = meta.groupby(["event_id", "station"]).filename.nunique()
    diag["clusters_with_a_station_repeated"] = int((dup > 1).sum())

    # stalta startup
    diag["frac_windows_stalta_max_eq_0"] = float((meta.stalta_max == 0).mean())
    diag["frac_T1_windows_stalta_max_eq_0"] = float((meta.loc[te, "stalta_max"] == 0).mean())
    diag["mixed_clusters_train"] = int(((mix.split == "train_past") & (mix.mixed == 1)).sum())
    diag["mixed_clusters_T1"] = int(len(te_mixed_ids))
    diag["clusters_train"] = int((mix.split == "train_past").sum())
    diag["clusters_T1"] = int((mix.split == "T1_future").sum())
    diag["loss_raw"] = loss_raw
    diag["loss_z"] = loss_z
    diag["station_balanced_k_per_class"] = k_bal
    diag["station_balanced_auc_mean"] = float(bal_draws.mean()) if len(bal_draws) else None
    diag["station_balanced_auc_p2.5"] = float(np.percentile(bal_draws, 2.5)) if len(bal_draws) else None
    diag["station_balanced_auc_p97.5"] = float(np.percentile(bal_draws, 97.5)) if len(bal_draws) else None
    diag["station_onehot_auc"] = a_sta
    diag["station_onehot_boot"] = [lo_sta, mid_sta, hi_sta]
    diag["per_station_constant_score"] = per_sta_const
    diag["arrival"] = arrival_summary
    diag["elapsed_min"] = (time.perf_counter() - t_start) / 60

    # save tables
    pd.DataFrame(rate_rows).to_csv(OUT / "phase1e_station_rates.csv", index=False)
    pd.DataFrame(rows_simple).to_csv(OUT / "phase1e_model_auc.csv", index=False)
    match_only = [r for r in weight_rows if not str(r["matched_on"]).startswith("drop_")]
    drop_only = []
    for r in weight_rows:
        if str(r["matched_on"]).startswith("drop_"):
            lo1, mid1, hi1 = r["boot_all"]
            lo2, mid2, hi2 = r["boot_drop"]
            drop_only.append({
                "rule": r["matched_on"],
                "model": r["model"],
                "auc_with_flagged_positives": r["auc_unweighted"],
                "auc_with_boot_p2.5": lo1,
                "auc_with_boot_p97.5": hi1,
                "auc_without_flagged_positives": r["auc_reweighted"],
                "auc_without_boot_p2.5": lo2,
                "auc_without_boot_p97.5": hi2,
                "frac_matched_positives_flagged": r["frac_pos_covered"],
                "n_flagged_positives": r["n_pos_zero_weight"],
            })
    pd.DataFrame(match_only).to_csv(OUT / "phase1e_reweighted_auc.csv", index=False)
    pd.DataFrame(drop_only).to_csv(OUT / "phase1e_early_arrival_auc.csv", index=False)
    pd.DataFrame(same_rows).to_csv(OUT / "phase1e_same_cluster_auc.csv", index=False)
    pd.DataFrame(within_sta_rows).to_csv(OUT / "phase1e_within_station_auc.csv", index=False)
    pd.DataFrame(prox_rows).to_csv(OUT / "phase1e_onset_proximity.csv", index=False)
    pd.DataFrame(within_rows).to_csv(OUT / "phase1e_within_clip_auc.csv", index=False)
    # perm summary has nested lists; flatten
    flat_perm = []
    for row in perm_summary:
        flat = {k: v for k, v in row.items() if k != "losses"}
        flat_perm.append(flat)
    pd.DataFrame(flat_perm).to_csv(OUT / "phase1e_permutation_auc.csv", index=False)
    mix.to_csv(OUT / "phase1e_cluster_mix.csv", index=False)

    scores_out = te_df[["filename", "event_id", "station", "start_s", "window_end_s", "onset_s", "positive", "kind", "clip_has_onset", "rms", "log_rms", "stalta_max"]].copy()
    scores_out["p_station"] = p_sta
    scores_out["p_rms"] = p_rms
    scores_out["p_log_rms"] = p_lrms
    scores_out["p_stalta"] = p_cft
    scores_out["p_tcn_raw"] = s_raw
    scores_out["p_tcn_z"] = s_z
    scores_out["p_tcn_permuted"] = s_perm
    scores_out.to_csv(OUT / "phase1e_t1_scores.csv", index=False)

    def conv(o):
        if isinstance(o, dict):
            return {str(k): conv(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [conv(v) for v in o]
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, float) and (np.isnan(o) or np.isinf(o)):
            return None
        return o

    (OUT / "phase1e_summary.json").write_text(json.dumps(conv({
        "simple": rows_simple,
        "weights": weight_rows,
        "same_cluster": same_rows,
        "within_station": within_sta_rows,
        "proximity": prox_rows,
        "within_clip": within_rows,
        "permutation": perm_summary,
        "diagnostic": diag,
        "rates": rate_rows,
        "match_info": {"rms": info_rms, "stalta": info_cft},
    }), indent=2), encoding="utf-8")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    prox = pd.DataFrame(prox_rows)
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    for model, style in (("tcn_raw", "o-"), ("tcn_zscore", "s-"), ("log_rms", "^-")):
        g = prox[prox.model == model]
        ax.plot(range(len(g)), g.auc, style, label=model)
    ax.set_xticks(range(len(g)))
    ax.set_xticklabels(["inside", "0–10 s", "10–30 s", "30–60 s", "60–120 s"])
    ax.set_ylabel("ROC-AUC vs all T1 negatives")
    ax.set_xlabel("Onset time minus window end")
    ax.set_ylim(0.45, 1.0)
    ax.axhline(0.5, color="0.5", lw=0.8)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "phase1e_onset_proximity.png", dpi=140)
    plt.close(fig)
    print("done", diag["elapsed_min"], flush=True)


def sta_clip_table(meta):
    g = meta.groupby("filename", sort=False).agg(
        event_id=("event_id", "first"),
        station=("station", "first"),
        network=("network", "first"),
        split=("split", "first"),
        onset_s=("onset_s", "first"),
        clip_has_onset=("clip_has_onset", "first"),
    ).reset_index()
    # t0 from the phase0 table, joined outside if needed — store from filename via phase0
    sta = pd.read_csv(OUT / "phase0_stalta_event_index.csv", usecols=["filename", "t0"])
    sta["t0"] = pd.to_datetime(sta["t0"], utc=True)
    return g.merge(sta, on="filename", how="left")


if __name__ == "__main__":
    main()
