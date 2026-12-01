"""Phase 3b-v training. Amendments A1 and A2 are already committed.

Fixed before any test score is read:
- Primary positives are pos_g10. g = 0, 30, 60 are reported and never used to pick an epoch or a threshold.
- Imbalance: each TCN epoch draws every training positive and an equal number of training negatives (1:1). The GBM uses one such draw per seed. The ratio is not searched.
- Epoch: at most 15, Adam 1e-3, batch 64 (120 samples) or 32 (3,000 samples). Keep the weights with the best validation ROC-AUC. Stop after 3 epochs without an improvement of 1e-4. The test set is not used for this choice.
- The 3,000-sample validation monitor is every validation positive plus 2,000 validation negatives drawn with seed 0. The reported test metrics use every test window.
- Threshold: Youden's J on that seed's validation scores. Reported, not used to rank models.
- Placebo windows are at least 15 minutes earlier than the g=10 positive, inside the downloaded segment, with no catalogue arrival in the negative-window exclusion interval. The segment does not extend 15 minutes past the positive.
- Label permutation reassigns each training and validation group's labels from a donor group. Test labels stay true.
- M3 z-scores each waveform window. The gradient-boosted model has no waveform to z-score.
- STA/LTA feature: 0.5 s / 5 s, because a 100 s long-term average does not fit in 30 s.
"""
import json
import os
import time
import warnings
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("MKL_NUM_THREADS", "8")

warnings.filterwarnings("ignore", message="Discarding nonzero nanoseconds")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from obspy import UTCDateTime, read
from obspy.signal.trigger import classic_sta_lta
from scipy.signal import butter, sosfiltfilt
from scipy.stats import kurtosis
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

import phase1e_controls as p1e

torch.set_num_threads(8)

ROOT = Path(r"D:\SEEPS")
OUT = ROOT / "results"
SEG = ROOT / "continuous" / "phase3b"
CACHE = ROOT / "continuous" / "phase3b_cache"
SCORES = OUT / "phase3b_scores"
CACHE.mkdir(parents=True, exist_ok=True)
SCORES.mkdir(parents=True, exist_ok=True)

SR = 100
WIN = 3000
N120 = 120
SEEDS = (0, 1, 2, 3, 4)
GS = (10, 0, 30, 60)
PRIMARY_G = 10
EPOCHS = 15
PATIENCE = 3
LR = 1e-3
MARGIN = 0.02
N_BOOT = 1000
GRID120 = np.linspace(0, 1, N120)
GRID3000 = np.linspace(0, 1, WIN)
SOS = butter(4, [1.0, 20.0], btype="bandpass", fs=SR, output="sos")
FREQS = np.fft.rfftfreq(WIN, d=1.0 / SR)
BAND = (FREQS >= 1.0) & (FREQS <= 20.0)
FEAT_NAMES = ["log_rms", "kurtosis", "spec_entropy", "dom_freq_hz", "bp_1_5", "bp_5_10", "bp_10_20", "stalta"]


def log(msg):
    print(msg, flush=True)


def as_utc(series):
    if pd.api.types.is_datetime64_any_dtype(series):
        return pd.to_datetime(series, utc=True)
    return pd.to_datetime(series, utc=True, format="ISO8601")


def zscore_rows(xb):
    mu = xb.mean(axis=1, keepdims=True)
    sd = xb.std(axis=1, keepdims=True)
    return ((xb - mu) / np.maximum(sd, 1e-6)).astype(np.float32)


def cut_window(tr, t_start):
    t = pd.Timestamp(t_start)
    if t.tzinfo is None:
        t = t.tz_localize("UTC")
    i0 = int(round((UTCDateTime(t.to_pydatetime()) - tr.stats.starttime) * SR))
    i1 = i0 + WIN
    if i0 < 0 or i1 > tr.stats.npts:
        return None
    x = np.asarray(tr.data[i0:i1], dtype=np.float64)
    if x.shape[0] != WIN or not np.isfinite(x).all():
        return None
    return x


def featurize(raw, filtered):
    rms = float(np.sqrt(np.mean(raw * raw)))
    spec = np.abs(np.fft.rfft(filtered)) ** 2
    band = spec[BAND]
    total = float(band.sum()) + 1e-12
    p = band / total
    ent = float(-np.sum(p * np.log(p + 1e-12)) / np.log(len(p)))
    dom = float(FREQS[BAND][int(np.argmax(band))])
    powers = []
    for lo, hi in ((1.0, 5.0), (5.0, 10.0), (10.0, 20.0)):
        m = (FREQS >= lo) & (FREQS < hi)
        powers.append(float(spec[m].sum()) / total)
    cft = classic_sta_lta(np.asarray(filtered, dtype=np.float64), 50, 500)
    return np.array([
        np.log(max(rms, 1e-12)),
        float(kurtosis(filtered, fisher=True, bias=False)),
        ent, dom, powers[0], powers[1], powers[2], float(cft[-1]),
    ], dtype=np.float32)


def file_for(rec):
    kind = rec["kind"]
    stem = f"{rec['network']}.{rec['station']}_{rec['event_id']}"
    if kind.startswith("neg_day_"):
        off = {"neg_day_m2": -2, "neg_day_m1": -1, "neg_day_p1": 1, "neg_day_p2": 2}[kind]
        return SEG / f"{stem}_d{off:+d}.mseed"
    return SEG / f"{stem}.mseed"


def catalogue_index():
    geo = pd.read_csv(OUT / "phase3b_all_arrivals.csv")
    geo["t_p"] = as_utc(geo["t_p"])
    out = {}
    for (net, sta), g in geo.groupby(["network", "station"]):
        out[(net, sta)] = np.sort(g.t_p.map(lambda t: int(pd.Timestamp(t).value)).to_numpy())
    return out


def arrival_hits(ns_arr, start, end):
    if ns_arr is None or len(ns_arr) == 0:
        return False
    lo = int((start - pd.Timedelta(minutes=10)).value)
    hi = int((end + pd.Timedelta(minutes=5)).value)
    i0 = int(np.searchsorted(ns_arr, lo, side="left"))
    i1 = int(np.searchsorted(ns_arr, hi, side="left"))
    return i1 > i0


def build_placebo(pos, arr, rng):
    """One earlier window per g=10 positive. Seed is the caller's rng."""
    rows = []
    missed = 0
    # Group later; here we only choose times. The trace is read during the fill.
    # Candidate times are checked against the catalogue now and against the file during the fill.
    for rec in pos.itertuples(index=False):
        t_pos = pd.Timestamp(rec.t_start)
        if t_pos.tzinfo is None:
            t_pos = t_pos.tz_localize("UTC")
        latest = t_pos - pd.Timedelta(minutes=15)
        # The segment starts 75 min before the origin. Walk back from latest in 30 s steps
        # for up to 60 minutes, which stays inside a 75 min lead.
        cands = []
        t = latest
        ns = arr.get((rec.network, rec.station))
        for _ in range(120):
            if not arrival_hits(ns, t, t + pd.Timedelta(seconds=30)):
                cands.append(t)
            t = t - pd.Timedelta(seconds=30)
        if not cands:
            missed += 1
            continue
        pick = cands[int(rng.integers(len(cands)))]
        rows.append({
            "pair_id": rec.pair_id, "event_id": rec.event_id, "group_id": rec.group_id,
            "network": rec.network, "station": rec.station, "split": rec.split,
            "mag": rec.mag, "stratum_m4": rec.stratum_m4, "distance_km": rec.distance_km,
            "kind": "placebo_g10", "label": 1, "t_start": pick.isoformat(),
        })
    log(f"placebo candidates {len(rows)} missed catalogue {missed}")
    return pd.DataFrame(rows)


def extract():
    meta_path = CACHE / "meta.csv"
    if meta_path.exists() and (CACHE / "X120.dat").exists() and (CACHE / "ready.json").exists():
        meta = pd.read_csv(meta_path)
        log(f"cache {len(meta)} valid {(meta.valid == 1).sum()}")
        return meta
    wins = pd.read_csv(OUT / "phase3b_windows.csv")
    keep_kinds = ["neg_segment", "pos_g0", "pos_g10", "pos_g30", "pos_g60",
                  "neg_day_m2", "neg_day_m1", "neg_day_p1", "neg_day_p2"]
    base = wins[wins.kind.isin(keep_kinds)].copy()
    arr = catalogue_index()
    pos = wins[(wins.kind == "pos_g10")].copy()
    placebo = build_placebo(pos, arr, np.random.default_rng(0))
    meta = pd.concat([base, placebo], ignore_index=True)
    meta["valid"] = 0
    n = len(meta)
    log(f"extract rows {n}")
    x120 = np.memmap(CACHE / "X120.dat", dtype=np.float32, mode="w+", shape=(n, N120))
    x3000 = np.memmap(CACHE / "X3000.dat", dtype=np.float32, mode="w+", shape=(n, WIN))
    feat = np.memmap(CACHE / "feat.dat", dtype=np.float32, mode="w+", shape=(n, len(FEAT_NAMES)))
    meta["_path"] = [str(file_for(r)) for r in meta.to_dict("records")]
    t0 = time.perf_counter()
    n_ok = 0
    n_file = 0
    for path, g in meta.groupby("_path", sort=False):
        n_file += 1
        p = Path(path)
        if not p.exists():
            continue
        try:
            st = read(str(p))
            st.merge(method=1, fill_value=None)
        except Exception:
            continue
        if len(st) != 1 or abs(float(st[0].stats.sampling_rate) - SR) > 0.01:
            continue
        tr = st[0]
        if np.ma.is_masked(tr.data):
            continue
        for i, rec in g.iterrows():
            raw = cut_window(tr, rec.t_start)
            if raw is None:
                continue
            try:
                filtered = sosfiltfilt(SOS, raw).astype(np.float32)
                fv = featurize(raw, filtered)
            except Exception:
                continue
            if not np.isfinite(fv).all() or not np.isfinite(filtered).all():
                continue
            x120[i] = np.interp(GRID120, GRID3000, raw).astype(np.float32)
            x3000[i] = filtered
            feat[i] = fv
            meta.at[i, "valid"] = 1
            n_ok += 1
        if n_file % 200 == 0:
            log(f"extract files {n_file} windows {n_ok} {(time.perf_counter()-t0)/60:.1f} min")
            x120.flush(); x3000.flush(); feat.flush()
    x120.flush(); x3000.flush(); feat.flush()
    del x120, x3000, feat
    meta.drop(columns=["_path"]).to_csv(meta_path, index=False)
    (CACHE / "ready.json").write_text(json.dumps({"n": n, "valid": int((meta.valid == 1).sum())}), encoding="utf-8")
    log(f"extract done valid {int((meta.valid==1).sum())} of {n} in {(time.perf_counter()-t0)/60:.1f} min")
    return meta.drop(columns=["_path"])


def arrays():
    meta = pd.read_csv(CACHE / "meta.csv")
    n = len(meta)
    x120 = np.memmap(CACHE / "X120.dat", dtype=np.float32, mode="r", shape=(n, N120))
    x3000 = np.memmap(CACHE / "X3000.dat", dtype=np.float32, mode="r", shape=(n, WIN))
    feat = np.memmap(CACHE / "feat.dat", dtype=np.float32, mode="r", shape=(n, len(FEAT_NAMES)))
    return meta, x120, x3000, feat


def take(meta, kinds, split):
    m = meta[(meta.valid == 1) & (meta.kind.isin(kinds)) & (meta.split == split)]
    return m.index.to_numpy()


def auc(y, s):
    y = np.asarray(y)
    s = np.asarray(s, dtype=float)
    if len(y) < 2 or len(np.unique(y)) < 2:
        return None
    return float(roc_auc_score(y, s))


def pr_auc(y, s):
    y = np.asarray(y)
    if len(y) < 2 or np.sum(y) == 0 or len(np.unique(y)) < 2:
        return None
    return float(average_precision_score(y, s))


def ece(y, p, n_bins=10):
    y = np.asarray(y, dtype=float)
    p = np.clip(np.asarray(p, dtype=float), 0, 1)
    edges = np.linspace(0, 1, n_bins + 1)
    err = 0.0
    for i in range(n_bins):
        hi = p <= edges[i + 1] if i == n_bins - 1 else p < edges[i + 1]
        m = (p >= edges[i]) & hi
        if not np.any(m):
            continue
        err += (m.sum() / len(y)) * abs(y[m].mean() - p[m].mean())
    return float(err)


def boot_auc(y, s, groups, seed=0, n=N_BOOT):
    y = np.asarray(y)
    s = np.asarray(s, dtype=float)
    groups = np.asarray(groups)
    point = auc(y, s)
    uniq = np.unique(groups)
    idx = {g: np.flatnonzero(groups == g) for g in uniq}
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n):
        chosen = rng.choice(uniq, size=len(uniq), replace=True)
        take_i = np.concatenate([idx[g] for g in chosen])
        draws.append(auc(y[take_i], s[take_i]))
    draws = np.array([d for d in draws if d is not None], dtype=float)
    if len(draws) == 0:
        return point, None, None
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return point, float(lo), float(hi)


def youden(y, s):
    y = np.asarray(y)
    s = np.asarray(s, dtype=float)
    best_t, best_j = 0.5, -1.0
    for t in np.quantile(s, np.linspace(0, 1, 101)):
        pred = s >= t
        tp = np.sum(pred & (y == 1))
        fn = np.sum(~pred & (y == 1))
        tn = np.sum(~pred & (y == 0))
        fp = np.sum(pred & (y == 0))
        sens = tp / max(tp + fn, 1)
        spec = tn / max(tn + fp, 1)
        j = sens + spec - 1
        if j > best_j:
            best_j, best_t = j, float(t)
    return best_t


def sens_spec(y, s, t):
    y = np.asarray(y)
    pred = np.asarray(s) >= t
    tp = np.sum(pred & (y == 1))
    fn = np.sum(~pred & (y == 1))
    tn = np.sum(~pred & (y == 0))
    fp = np.sum(pred & (y == 0))
    return float(tp / max(tp + fn, 1)), float(tn / max(tn + fp, 1))


def balanced_local(y, rng):
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    if len(pos) == 0 or len(neg) == 0:
        return np.arange(len(y))
    take_n = rng.choice(neg, size=len(pos), replace=len(neg) < len(pos))
    idx = np.concatenate([pos, take_n])
    rng.shuffle(idx)
    return idx


def predict_idx(net, X, idx, z, batch):
    net.eval()
    out = np.empty(len(idx), dtype=np.float64)
    with torch.no_grad():
        for s in range(0, len(idx), batch):
            sl = idx[s:s + batch]
            xb = np.array(X[sl], dtype=np.float32)
            if z:
                xb = zscore_rows(xb)
            xt = torch.from_numpy(np.ascontiguousarray(xb)).unsqueeze(1)
            prob = torch.softmax(net(xt), 1)[:, 1].numpy()
            out[s:s + len(prob)] = prob
    return out


def train_tcn(X, tr_ids, y_tr, va_ids, y_va, seed, z, batch, monitor_ids=None):
    """monitor_ids, when set, is the validation subset whose labels are train_tcn.y_mon."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    net = p1e.TCNWithSafeAttention()
    opt = torch.optim.Adam(net.parameters(), LR)
    crit = nn.CrossEntropyLoss()
    mon = va_ids if monitor_ids is None else monitor_ids
    y_mon = y_va if monitor_ids is None else train_tcn.y_mon
    best_auc, best_state, wait, best_ep = -1.0, None, 0, 0
    t0 = time.perf_counter()
    inf_batch = 256 if X.shape[1] == N120 else max(batch, 32)
    for ep in range(EPOCHS):
        net.train()
        local = balanced_local(y_tr, rng)
        for s in range(0, len(local), batch):
            sl = local[s:s + batch]
            xb = np.array(X[tr_ids[sl]], dtype=np.float32)
            if z:
                xb = zscore_rows(xb)
            xt = torch.from_numpy(np.ascontiguousarray(xb)).unsqueeze(1)
            yt = torch.from_numpy(y_tr[sl].astype(np.int64))
            opt.zero_grad()
            loss = crit(net(xt), yt)
            loss.backward()
            opt.step()
        score = predict_idx(net, X, mon, z, inf_batch)
        cur = auc(y_mon, score)
        if cur is not None and cur > best_auc + 1e-4:
            best_auc = cur
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            best_ep = ep + 1
            wait = 0
        else:
            wait += 1
        log(f"    epoch {ep+1:02d} val {None if cur is None else round(cur, 4)} best {best_auc:.4f}")
        if wait >= PATIENCE:
            break
    if best_state is not None:
        net.load_state_dict(best_state)
    log(f"    kept epoch {best_ep} in {(time.perf_counter()-t0)/60:.1f} min")
    return net, best_ep


def fit_predict_tcn(X, meta, tr, va, te, day, seed, z, batch, y_tr=None, y_va=None, monitor=None):
    ytr = meta.loc[tr, "label"].to_numpy().astype(np.int64) if y_tr is None else np.asarray(y_tr)
    yva = meta.loc[va, "label"].to_numpy().astype(np.int64) if y_va is None else np.asarray(y_va)
    if monitor is None:
        train_tcn.y_mon = yva
        mon_ids = None
    else:
        train_tcn.y_mon = meta.loc[monitor, "label"].to_numpy().astype(np.int64) if y_va is None else y_va_for_monitor(meta, monitor, y_va, va)
        mon_ids = monitor
    net, ep = train_tcn(X, tr, ytr, va, yva, seed, z, batch, mon_ids)
    inf_batch = 256 if X.shape[1] == N120 else 64
    te_s = predict_idx(net, X, te, z, inf_batch)
    va_s = predict_idx(net, X, va, z, inf_batch)
    day_s = predict_idx(net, X, day, z, inf_batch) if len(day) else np.array([])
    return net, ep, te_s, va_s, day_s


def y_va_for_monitor(meta, monitor, y_va, va):
    if y_va is None:
        return meta.loc[monitor, "label"].to_numpy().astype(np.int64)
    # y_va aligns with va. Map monitor rows that are a subset of va.
    pos = {int(i): k for k, i in enumerate(va)}
    return np.array([y_va[pos[int(i)]] for i in monitor], dtype=np.int64)


def monitor_subset(meta, va, seed=0):
    """All validation positives and 2,000 validation negatives, for the long waveform."""
    y = meta.loc[va, "label"].to_numpy()
    pos = va[y == 1]
    neg = va[y == 0]
    rng = np.random.default_rng(seed)
    n = min(2000, len(neg))
    neg_take = rng.choice(neg, size=n, replace=False)
    return np.concatenate([pos, neg_take])


def gbm_fit(feat, meta, tr, va, te, day, seed):
    rng = np.random.default_rng(seed)
    ytr = meta.loc[tr, "label"].to_numpy().astype(np.int64)
    local = balanced_local(ytr, rng)
    rows = tr[local]
    Xtr = np.array(feat[rows], dtype=np.float64)
    clf = GradientBoostingClassifier(
        n_estimators=200, learning_rate=0.1, max_depth=3, subsample=1.0, random_state=seed
    )
    clf.fit(Xtr, ytr[local])
    Xva = np.array(feat[va], dtype=np.float64)
    yva = meta.loc[va, "label"].to_numpy()
    best_k, best_a = 1, -1.0
    for k, pred in enumerate(clf.staged_predict_proba(Xva), start=1):
        cur = auc(yva, pred[:, 1])
        if cur is not None and cur > best_a + 1e-4:
            best_a, best_k = cur, k
    # Refit is unnecessary: staged trees are a prefix. Use the prefix probability.
    def score(idx):
        if len(idx) == 0:
            return np.array([])
        acc = None
        X = np.array(feat[idx], dtype=np.float64)
        for k, pred in enumerate(clf.staged_predict_proba(X), start=1):
            acc = pred[:, 1]
            if k == best_k:
                break
        return acc
    return best_k, score(te), score(va), score(day)


def ids_primary(meta, g, split):
    return take(meta, [f"pos_g{g}", "neg_segment"], split)


def ids_day(meta, g, split):
    return take(meta, [f"pos_g{g}", "neg_day_m2", "neg_day_m1", "neg_day_p1", "neg_day_p2"], split)


def save_seed(name, seed, te, te_s, va_s, day, day_s, epoch, thr, sens, spec):
    np.savez_compressed(
        SCORES / f"{name}_seed{seed}.npz",
        te=np.asarray(te), te_s=np.asarray(te_s, dtype=np.float32),
        va_s=np.asarray(va_s, dtype=np.float32),
        day=np.asarray(day), day_s=np.asarray(day_s, dtype=np.float32),
        epoch=epoch, thr=thr, sens=sens, spec=spec,
    )


def run_waveform(name, X, meta, g, z, batch, use_monitor):
    tr = ids_primary(meta, g, "train")
    va = ids_primary(meta, g, "validation")
    te = ids_primary(meta, g, "test")
    day = ids_day(meta, g, "test")
    mon = monitor_subset(meta, va) if use_monitor else None
    log(f"{name} train {len(tr)} val {len(va)} test {len(te)} day {len(day)} pos_tr {(meta.loc[tr,'label']==1).sum()}")
    for seed in SEEDS:
        dest = SCORES / f"{name}_seed{seed}.npz"
        if dest.exists():
            log(f"  seed {seed} cached")
            continue
        log(f"  seed {seed}")
        train_tcn.y_mon = meta.loc[va if mon is None else mon, "label"].to_numpy().astype(np.int64)
        net, ep = train_tcn(
            X, tr, meta.loc[tr, "label"].to_numpy().astype(np.int64),
            va, meta.loc[va, "label"].to_numpy().astype(np.int64),
            seed, z, batch, mon,
        )
        inf_b = 256 if X.shape[1] == N120 else 64
        te_s = predict_idx(net, X, te, z, inf_b)
        va_s = predict_idx(net, X, va, z, inf_b)
        day_s = predict_idx(net, X, day, z, inf_b)
        yva = meta.loc[va, "label"].to_numpy()
        yte = meta.loc[te, "label"].to_numpy()
        thr = youden(yva, va_s)
        sens, spec = sens_spec(yte, te_s, thr)
        save_seed(name, seed, te, te_s, va_s, day, day_s, ep, thr, sens, spec)
        log(f"  seed {seed} test auc {auc(yte, te_s):.4f} epoch {ep}")
        del net


def run_gbm(name, feat, meta, g):
    tr = ids_primary(meta, g, "train")
    va = ids_primary(meta, g, "validation")
    te = ids_primary(meta, g, "test")
    day = ids_day(meta, g, "test")
    yte = meta.loc[te, "label"].to_numpy()
    yva = meta.loc[va, "label"].to_numpy()
    for seed in SEEDS:
        dest = SCORES / f"{name}_seed{seed}.npz"
        if dest.exists():
            log(f"  {name} seed {seed} cached")
            continue
        log(f"  {name} seed {seed}")
        ep, te_s, va_s, day_s = gbm_fit(feat, meta, tr, va, te, day, seed)
        thr = youden(yva, va_s)
        sens, spec = sens_spec(yte, te_s, thr)
        save_seed(name, seed, te, te_s, va_s, day, day_s, ep, thr, sens, spec)
        log(f"  {name} seed {seed} test auc {auc(yte, te_s):.4f} trees {ep}")


def permute_labels(meta, ids, seed):
    """Donor-group label permutation. ids aligned with the returned vector."""
    rng = np.random.default_rng(seed)
    groups = meta.loc[ids, "group_id"].to_numpy()
    y = meta.loc[ids, "label"].to_numpy().astype(np.int64)
    ug = np.unique(groups)
    donor = rng.permutation(ug)
    if len(ug) > 1:
        # Break any fixed point so a group does not keep its own labels.
        for i in range(len(ug)):
            if donor[i] == ug[i]:
                j = (i + 1) % len(ug)
                donor[i], donor[j] = donor[j], donor[i]
    mapping = dict(zip(ug, donor))
    by = {g: y[groups == g] for g in ug}
    out = np.empty_like(y)
    for g in ug:
        src = by[mapping[g]]
        dst = np.flatnonzero(groups == g)
        out[dst] = rng.choice(src, size=len(dst), replace=len(src) < len(dst))
    return out


def run_placebo(X, meta):
    name = "M1_placebo_g10"
    tr = take(meta, ["placebo_g10", "neg_segment"], "train")
    va = take(meta, ["placebo_g10", "neg_segment"], "validation")
    te = take(meta, ["placebo_g10", "neg_segment"], "test")
    log(f"placebo n tr/va/te {len(tr)} {len(va)} {len(te)} pos {(meta.loc[tr,'label']==1).sum()}")
    for seed in SEEDS:
        dest = SCORES / f"{name}_seed{seed}.npz"
        if dest.exists():
            continue
        train_tcn.y_mon = meta.loc[va, "label"].to_numpy().astype(np.int64)
        net, ep = train_tcn(
            X, tr, meta.loc[tr, "label"].to_numpy().astype(np.int64),
            va, meta.loc[va, "label"].to_numpy().astype(np.int64),
            seed, False, 64, None,
        )
        te_s = predict_idx(net, X, te, False, 256)
        va_s = predict_idx(net, X, va, False, 256)
        yva = meta.loc[va, "label"].to_numpy()
        yte = meta.loc[te, "label"].to_numpy()
        thr = youden(yva, va_s)
        sens, spec = sens_spec(yte, te_s, thr)
        save_seed(name, seed, te, te_s, va_s, np.array([]), np.array([]), ep, thr, sens, spec)
        log(f"  placebo seed {seed} auc {auc(yte, te_s):.4f}")
        del net


def run_permutation(X, meta):
    name = "M1_perm_g10"
    tr = ids_primary(meta, 10, "train")
    va = ids_primary(meta, 10, "validation")
    te = ids_primary(meta, 10, "test")
    for seed in SEEDS:
        dest = SCORES / f"{name}_seed{seed}.npz"
        if dest.exists():
            continue
        ytr = permute_labels(meta, tr, 1000 + seed)
        yva = permute_labels(meta, va, 2000 + seed)
        train_tcn.y_mon = yva
        log(f"  perm seed {seed} train pos rate {ytr.mean():.3f}")
        net, ep = train_tcn(X, tr, ytr, va, yva, seed, False, 64, None)
        te_s = predict_idx(net, X, te, False, 256)
        va_s = predict_idx(net, X, va, False, 256)
        # Youden on the permuted validation labels; test metrics use true labels.
        thr = youden(yva, va_s)
        yte = meta.loc[te, "label"].to_numpy()
        sens, spec = sens_spec(yte, te_s, thr)
        save_seed(name, seed, te, te_s, va_s, np.array([]), np.array([]), ep, thr, sens, spec)
        log(f"  perm seed {seed} true-test auc {auc(yte, te_s):.4f}")
        del net


def loso_splits(meta, station):
    te_mask = (meta.valid == 1) & (meta.station == station) & (meta.kind.isin(["pos_g10", "neg_segment"]))
    te = meta.index[te_mask].to_numpy()
    banned = set(meta.loc[te, "group_id"])
    def allowed(split):
        m = (meta.valid == 1) & (meta.split == split) & (meta.kind.isin(["pos_g10", "neg_segment"]))
        m &= ~meta.group_id.isin(banned)
        m &= meta.station != station
        return meta.index[m].to_numpy()
    return allowed("train"), allowed("validation"), te


def run_loso_tcn(X, meta, name, z, batch, use_monitor):
    for station in sorted(meta.station.unique()):
        tr, va, te = loso_splits(meta, station)
        if len(tr) == 0 or len(te) == 0 or meta.loc[tr, "label"].nunique() < 2:
            log(f"loso {name} {station} skipped")
            continue
        if len(va) == 0 or meta.loc[va, "label"].nunique() < 2:
            va = tr
        mon = monitor_subset(meta, va) if use_monitor else None
        for seed in SEEDS:
            dest = SCORES / f"{name}_loso_{station}_seed{seed}.npz"
            if dest.exists():
                continue
            log(f"loso {name} {station} seed {seed} tr {len(tr)} te {len(te)}")
            src = va if mon is None else mon
            train_tcn.y_mon = meta.loc[src, "label"].to_numpy().astype(np.int64)
            net, ep = train_tcn(
                X, tr, meta.loc[tr, "label"].to_numpy().astype(np.int64),
                va, meta.loc[va, "label"].to_numpy().astype(np.int64),
                seed, z, batch, mon,
            )
            inf_b = 256 if X.shape[1] == N120 else 64
            te_s = predict_idx(net, X, te, z, inf_b)
            yte = meta.loc[te, "label"].to_numpy()
            save_seed(f"{name}_loso_{station}", seed, te, te_s, np.array([]), np.array([]), np.array([]), ep, 0.5, 0.0, 0.0)
            log(f"  loso {station} seed {seed} auc {auc(yte, te_s)}")
            del net


def run_loso_logrms(meta):
    rows = []
    pieces_y, pieces_s, pieces_g = [], [], []
    for station in sorted(meta.station.unique()):
        tr, va, te = loso_splits(meta, station)
        ytr = meta.loc[tr, "label"].to_numpy()
        yte = meta.loc[te, "label"].to_numpy()
        if len(tr) == 0 or len(np.unique(ytr)) < 2 or len(np.unique(yte)) < 2:
            rows.append({"station": station, "auc": None, "n": int(len(te)), "n_pos": int(yte.sum()) if len(te) else 0})
            continue
        clf = LogisticRegression(max_iter=500, random_state=0)
        clf.fit(meta.loc[tr, "log_rms"].to_numpy().reshape(-1, 1), ytr)
        s = clf.decision_function(meta.loc[te, "log_rms"].to_numpy().reshape(-1, 1))
        rows.append({"station": station, "auc": auc(yte, s), "n": int(len(te)), "n_pos": int(yte.sum())})
        pieces_y.append(yte)
        pieces_s.append(s)
        pieces_g.append(meta.loc[te, "group_id"].to_numpy())
    point, lo, hi = boot_auc(np.concatenate(pieces_y), np.concatenate(pieces_s), np.concatenate(pieces_g))
    pd.DataFrame(rows).to_csv(OUT / "phase3b_loso_logrms_station.csv", index=False)
    return {"auc": point, "boot_p2.5": lo, "boot_p97.5": hi, "abs_from_0.5": abs(point - 0.5), "within_margin": abs(point - 0.5) <= MARGIN}


def baselines(meta):
    rows = []
    for g in GS:
        tr = ids_primary(meta, g, "train")
        te = ids_primary(meta, g, "test")
        train = meta.loc[tr]
        test = meta.loc[te]
        ytr = train.label.to_numpy()
        yte = test.label.to_numpy()
        gte = test.group_id.to_numpy()
        cols = sorted(train.station.unique())
        def onehot(stations):
            m = np.zeros((len(stations), len(cols)))
            eye = {s: i for i, s in enumerate(cols)}
            for i, s in enumerate(stations):
                j = eye.get(s)
                if j is not None:
                    m[i, j] = 1.0
            return m
        ttr = as_utc(train.t_start)
        tte = as_utc(test.t_start)
        specs = {
            "station_onehot": (onehot(train.station), onehot(test.station)),
            "log_rms": (train.log_rms.to_numpy().reshape(-1, 1), test.log_rms.to_numpy().reshape(-1, 1)),
            "hour_of_day": (
                np.column_stack([np.sin(2 * np.pi * (ttr.dt.hour + ttr.dt.minute / 60) / 24),
                                 np.cos(2 * np.pi * (ttr.dt.hour + ttr.dt.minute / 60) / 24)]),
                np.column_stack([np.sin(2 * np.pi * (tte.dt.hour + tte.dt.minute / 60) / 24),
                                 np.cos(2 * np.pi * (tte.dt.hour + tte.dt.minute / 60) / 24)]),
            ),
            "day_of_week": (np.eye(7)[ttr.dt.dayofweek.to_numpy()], np.eye(7)[tte.dt.dayofweek.to_numpy()]),
        }
        for model, (xa, xb) in specs.items():
            clf = LogisticRegression(max_iter=500, random_state=0)
            clf.fit(xa, ytr)
            score = clf.decision_function(xb)
            point, lo, hi = boot_auc(yte, score, gte)
            rows.append({
                "g": g, "model": model, "auc": point, "boot_p2.5": lo, "boot_p97.5": hi,
                "abs_from_0.5": abs(point - 0.5), "within_margin": abs(point - 0.5) <= MARGIN,
                "n_test": int(len(test)), "n_test_pos": int(yte.sum()), "n_test_groups": int(test.group_id.nunique()),
            })
            log(f"baseline g={g} {model} {point:.4f}")
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "phase3b_baseline_by_g.csv", index=False)
    return df


def load_seeds(name):
    packs = []
    for seed in SEEDS:
        p = SCORES / f"{name}_seed{seed}.npz"
        if p.exists():
            packs.append(np.load(p, allow_pickle=False))
    return packs


def stack_scores(packs):
    if not packs:
        return None
    te0 = packs[0]["te"]
    cols = []
    for p in packs:
        if len(p["te"]) != len(te0) or not np.array_equal(p["te"], te0):
            raise RuntimeError("seed test index mismatch")
        cols.append(p["te_s"])
    return te0, np.vstack(cols)


def summarize(meta):
    names = []
    for g in GS:
        names.append((f"M1_raw_g{g}", "M1", "raw120", g))
        names.append((f"M3_z120_g{g}", "M3", "zscore120", g))
        names.append((f"M2_tcn_g{g}", "M2", "raw3000", g))
        names.append((f"M3_z3000_g{g}", "M3", "zscore3000", g))
        names.append((f"M2_gbm_g{g}", "M2", "gbm", g))
    names.append(("M1_placebo_g10", "control", "placebo", 10))
    names.append(("M1_perm_g10", "control", "permutation", 10))
    summary, stations, strata, days = [], [], [], []
    for name, family, rep, g in names:
        packs = load_seeds(name)
        if len(packs) == 0:
            log(f"summary missing {name}")
            continue
        te, S = stack_scores(packs)
        y = meta.loc[te, "label"].to_numpy()
        groups = meta.loc[te, "group_id"].to_numpy()
        mean_s = S.mean(axis=0)
        seed_aucs = [auc(y, S[i]) for i in range(S.shape[0])]
        seed_pr = [pr_auc(y, S[i]) for i in range(S.shape[0])]
        seed_ece = [ece(y, S[i]) for i in range(S.shape[0])]
        point, lo, hi = boot_auc(y, mean_s, groups)
        summary.append({
            "name": name, "family": family, "rep": rep, "g": g,
            "n_seeds": int(S.shape[0]),
            "auc_mean": float(np.mean(seed_aucs)), "auc_std": float(np.std(seed_aucs, ddof=1)) if len(seed_aucs) > 1 else 0.0,
            "auc_avg_score": point, "boot_p2.5": lo, "boot_p97.5": hi,
            "pr_mean": float(np.nanmean(seed_pr)), "pr_std": float(np.nanstd(seed_pr, ddof=1)) if len(seed_pr) > 1 else 0.0,
            "ece_mean": float(np.mean(seed_ece)),
            "sens_mean": float(np.mean([float(p["sens"]) for p in packs])),
            "spec_mean": float(np.mean([float(p["spec"]) for p in packs])),
            "epoch_mean": float(np.mean([float(p["epoch"]) for p in packs])),
            "n_test": int(len(te)), "n_pos": int(y.sum()), "n_groups": int(pd.unique(groups).size),
            "within_margin": abs(point - 0.5) <= MARGIN,
        })
        sub = meta.loc[te, ["station", "mag", "distance_km", "group_id"]].copy()
        sub["y"] = y
        sub["s"] = mean_s
        for sta, gdf in sub.groupby("station"):
            stations.append({"name": name, "g": g, "station": sta, "auc": auc(gdf.y, gdf.s),
                             "n": int(len(gdf)), "n_pos": int(gdf.y.sum())})
        sub["mag_bin"] = np.where(sub.mag >= 4, "M>=4", "3<=M<4")
        sub["dist_bin"] = np.where(sub.distance_km <= 200, "0-200km", "200-400km")
        for col in ("mag_bin", "dist_bin"):
            for key, gdf in sub.groupby(col):
                strata.append({"name": name, "g": g, "stratum": key, "auc": auc(gdf.y, gdf.s),
                               "n": int(len(gdf)), "n_pos": int(gdf.y.sum())})
        if len(packs[0]["day"]):
            day = packs[0]["day"]
            D = np.vstack([p["day_s"] for p in packs])
            yd = meta.loc[day, "label"].to_numpy()
            gd = meta.loc[day, "group_id"].to_numpy()
            ds = D.mean(axis=0)
            dp, dlo, dhi = boot_auc(yd, ds, gd)
            days.append({"name": name, "g": g, "auc": dp, "boot_p2.5": dlo, "boot_p97.5": dhi,
                         "auc_mean_seeds": float(np.mean([auc(yd, D[i]) for i in range(D.shape[0])])),
                         "n": int(len(day)), "n_pos": int(yd.sum())})
    # LOSO primary M1
    loso_rows = []
    y_all, s_all, g_all = [], [], []
    for station in sorted(meta.station.unique()):
        packs = load_seeds(f"M1_raw_g10_loso_{station}")
        if not packs:
            continue
        te, S = stack_scores(packs)
        y = meta.loc[te, "label"].to_numpy()
        mean_s = S.mean(axis=0)
        loso_rows.append({"model": "M1_raw_g10", "station": station, "auc": auc(y, mean_s),
                          "auc_std": float(np.std([auc(y, S[i]) for i in range(S.shape[0])], ddof=1)),
                          "n": int(len(te)), "n_pos": int(y.sum())})
        y_all.append(y); s_all.append(mean_s); g_all.append(meta.loc[te, "group_id"].to_numpy())
    if y_all:
        point, lo, hi = boot_auc(np.concatenate(y_all), np.concatenate(s_all), np.concatenate(g_all))
        loso_rows.append({"model": "M1_raw_g10", "station": "POOLED", "auc": point,
                          "boot_p2.5": lo, "boot_p97.5": hi, "n": int(sum(len(v) for v in y_all)),
                          "n_pos": int(sum(v.sum() for v in y_all))})
    pd.DataFrame(summary).to_csv(OUT / "phase3b_model_summary.csv", index=False)
    pd.DataFrame(stations).to_csv(OUT / "phase3b_by_station.csv", index=False)
    pd.DataFrame(strata).to_csv(OUT / "phase3b_by_stratum.csv", index=False)
    pd.DataFrame(days).to_csv(OUT / "phase3b_dayoffset_auc.csv", index=False)
    pd.DataFrame(loso_rows).to_csv(OUT / "phase3b_loso_m1.csv", index=False)
    log(f"summary rows {len(summary)}")
    return pd.DataFrame(summary)


def main():
    meta = extract()
    meta, x120, x3000, feat = arrays()
    if not (OUT / "phase3b_baseline_by_g.csv").exists():
        baselines(meta)
    else:
        log("baselines cached")
    for g in GS:
        run_waveform(f"M1_raw_g{g}", x120, meta, g, False, 64, False)
        run_waveform(f"M3_z120_g{g}", x120, meta, g, True, 64, False)
        run_gbm(f"M2_gbm_g{g}", feat, meta, g)
    run_placebo(x120, meta)
    run_permutation(x120, meta)
    run_loso_tcn(x120, meta, "M1_raw_g10", False, 64, False)
    loso_rms = run_loso_logrms(meta)
    (OUT / "phase3b_loso_logrms.json").write_text(json.dumps(loso_rms), encoding="utf-8")
    log(f"loso log-rms {loso_rms}")
    for g in GS:
        run_waveform(f"M2_tcn_g{g}", x3000, meta, g, False, 32, True)
        run_waveform(f"M3_z3000_g{g}", x3000, meta, g, True, 32, True)
    run_loso_tcn(x3000, meta, "M2_tcn_g10", False, 32, True)
    summarize(meta)
    log("TRAIN_DONE")


if __name__ == "__main__":
    main()
