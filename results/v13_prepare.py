"""Cut post-arrival windows from segments already on disk. Does not train a model.

Plan: results/v13_plan.md, commit 885a059125716aa630c4dc510bc61316dbef4da6.
"""
import gc
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from obspy import UTCDateTime, read
from obspy.signal.trigger import classic_sta_lta
from scipy.signal import butter, sosfiltfilt

import phase3b_train as p3
import v13_common as C

warnings.filterwarnings("ignore", message="Discarding nonzero nanoseconds")

READY = C.V13 / "ready.json"
EXTRACT_VERSION = 1
NSTA, NLTA = 500, 10000
SOS = butter(4, [1.0, 20.0], btype="bandpass", fs=C.SR, output="sos")
GRID120 = np.linspace(0, 1, C.N120)
GRID3000 = np.linspace(0, 1, C.WIN)


def load_trace(path):
    st = read(str(path))
    st.merge(method=1, fill_value=None)
    if len(st) != 1:
        return None
    tr = st[0]
    if abs(float(tr.stats.sampling_rate) - C.SR) > 0.01:
        return None
    if np.ma.is_masked(tr.data):
        return None
    return tr


def index_of(tr, t_start, n=C.WIN):
    t = pd.Timestamp(t_start)
    if t.tzinfo is None:
        t = t.tz_localize("UTC")
    i0 = int(round((UTCDateTime(t.to_pydatetime()) - tr.stats.starttime) * C.SR))
    i1 = i0 + n
    if i0 < 0 or i1 > tr.stats.npts:
        return None
    return i0


def arrival_index(path):
    geo = pd.read_csv(path)
    geo["t_p"] = C.as_utc(geo["t_p"])
    out = {}
    for (net, sta), g in geo.groupby(["network", "station"]):
        order = np.argsort(g.t_p.to_numpy())
        g = g.iloc[order]
        ns = g.t_p.map(lambda t: int(pd.Timestamp(t).value)).to_numpy()
        out[(net, sta)] = (ns, g.event_id.astype(str).to_numpy())
    return out


def others_inside(arr, net, sta, event_id, t0, t1):
    packed = arr.get((net, sta))
    if packed is None:
        return False
    ns, eids = packed
    lo = int(pd.Timestamp(t0).value)
    hi = int(pd.Timestamp(t1).value)
    i0 = int(np.searchsorted(ns, lo, side="left"))
    i1 = int(np.searchsorted(ns, hi, side="left"))
    if i1 <= i0:
        return False
    return bool(np.any(eids[i0:i1] != str(event_id)))


def file_for(net, sta, event_id):
    return C.SEG / f"{net}.{sta}_{event_id}.mseed"


def assert_phase3b_split(meta):
    base = meta[meta.kind.isin(["pos_g0", "neg_segment"]) & (meta.valid == 1)]
    counts = base.groupby("split").group_id.nunique().to_dict()
    expected = {"train": 430, "validation": 158, "test": 165}
    if counts != expected:
        raise SystemExit(f"Phase 3b split changed: {counts}")
    return counts


def build_candidates(meta, pairs, arr):
    pos = meta[(meta.kind == "pos_g0") & (meta.valid == 1)].copy()
    pair = pairs.set_index("pair_id")
    rows = []
    for rec in pos.itertuples(index=False):
        if rec.pair_id not in pair.index:
            continue
        src = pair.loc[rec.pair_id]
        t_p = pd.Timestamp(src.t_p)
        if t_p.tzinfo is None:
            t_p = t_p.tz_localize("UTC")
        for tau in C.TAUS:
            t_end = t_p + pd.Timedelta(seconds=int(tau))
            t_start = t_end - pd.Timedelta(seconds=30)
            hit = others_inside(arr, rec.network, rec.station, rec.event_id, t_start, t_end)
            rows.append({
                "pair_id": rec.pair_id,
                "event_id": str(rec.event_id),
                "group_id": rec.group_id,
                "network": rec.network,
                "station": rec.station,
                "split": rec.split,
                "mag": float(rec.mag),
                "distance_km": float(rec.distance_km),
                "tau": int(tau),
                "t_p": t_p.isoformat(),
                "t_start": t_start.isoformat(),
                "t_end": t_end.isoformat(),
                "overlap": int(hit),
                "origin": pd.Timestamp(src.origin).isoformat(),
            })
    return pd.DataFrame(rows)


def fill_windows(cand, meta):
    kept = cand[cand.overlap == 0].copy().reset_index(drop=True)
    n = len(kept)
    C.V13.mkdir(parents=True, exist_ok=True)
    x120 = np.lib.format.open_memmap(C.V13 / "pos_x120.npy", mode="w+", dtype=np.float32, shape=(n, C.N120))
    x3000 = np.lib.format.open_memmap(C.V13 / "pos_x3000.npy", mode="w+", dtype=np.float32, shape=(n, C.WIN))
    feat = np.lib.format.open_memmap(C.V13 / "pos_feat.npy", mode="w+", dtype=np.float32, shape=(n, 8))
    b1 = np.full(n, np.nan, dtype=np.float32)
    log_rms = np.full(n, np.nan, dtype=np.float64)
    valid = np.zeros(n, dtype=np.int8)
    neg = meta[(meta.kind == "neg_segment") & (meta.valid == 1)]
    neg_b1 = np.full(len(meta), np.nan, dtype=np.float32)
    by_pair_neg = {}
    for i, rec in neg.iterrows():
        by_pair_neg.setdefault(rec.pair_id, []).append((int(i), rec.t_start))
    t0 = time.perf_counter()
    n_file = 0
    for pair_id, g in kept.groupby("pair_id", sort=False):
        n_file += 1
        rec0 = g.iloc[0]
        path = file_for(rec0.network, rec0.station, rec0.event_id)
        tr = load_trace(path) if path.exists() else None
        if tr is None:
            if n_file % 200 == 0:
                C.log(f"files {n_file} {(time.perf_counter()-t0)/60:.1f} min")
            continue
        x = np.asarray(tr.data, dtype=np.float64)
        cft = classic_sta_lta(x, NSTA, NLTA) if len(x) >= NLTA + NSTA else None
        for row_i, rec in g.iterrows():
            i0 = index_of(tr, rec.t_start)
            if i0 is None:
                continue
            raw = np.asarray(x[i0:i0 + C.WIN], dtype=np.float64)
            if raw.shape[0] != C.WIN or not np.isfinite(raw).all():
                continue
            try:
                filtered = sosfiltfilt(SOS, raw).astype(np.float32)
                fv = p3.featurize(raw, filtered)
            except Exception:
                continue
            if not np.isfinite(fv).all() or not np.isfinite(filtered).all():
                continue
            x120[row_i] = np.interp(GRID120, GRID3000, raw).astype(np.float32)
            x3000[row_i] = filtered
            feat[row_i] = fv
            if cft is not None:
                b1[row_i] = float(np.max(cft[i0:i0 + C.WIN]))
            rms = float(np.sqrt(np.mean(raw * raw)))
            log_rms[row_i] = float(np.log(max(rms, 1e-12)))
            if cft is None or not np.isfinite(b1[row_i]):
                continue
            valid[row_i] = 1
        for meta_i, t_start in by_pair_neg.get(pair_id, []):
            i0 = index_of(tr, t_start)
            if i0 is None or cft is None:
                continue
            neg_b1[meta_i] = float(np.max(cft[i0:i0 + C.WIN]))
        if n_file % 200 == 0:
            C.log(f"files {n_file} valid {(valid == 1).sum()} {(time.perf_counter()-t0)/60:.1f} min")
    x120.flush(); x3000.flush(); feat.flush()
    np.save(C.V13 / "pos_b1.npy", b1)
    np.save(C.V13 / "pos_log_rms.npy", log_rms)
    np.save(C.V13 / "pos_valid.npy", valid)
    np.save(C.V13 / "neg_b1.npy", neg_b1)
    kept = kept.copy()
    kept["valid"] = valid
    kept["b1"] = b1
    kept["log_rms"] = log_rms
    kept["pos_loc"] = np.arange(n)
    kept.to_csv(C.V13 / "pos_table.csv", index=False)
    C.log(f"extract valid {int(valid.sum())} of {n} in {(time.perf_counter()-t0)/60:.1f} min")
    return kept


def placebo_rows(pos, arr):
    """One earlier window per primary-tau positive. Catalogue screen matches Phase 3b."""
    src = pos[(pos.tau == C.PRIMARY_TAU) & (pos.valid == 1)].copy()
    rng = np.random.default_rng(0)
    rows = []
    missed = 0
    retried = 0
    for rec in src.itertuples(index=False):
        t_pos = pd.Timestamp(rec.t_start)
        if t_pos.tzinfo is None:
            t_pos = t_pos.tz_localize("UTC")
        latest = t_pos - pd.Timedelta(minutes=15)
        cands = []
        t = latest
        for _ in range(120):
            t_end = t + pd.Timedelta(seconds=30)
            if not others_inside(arr, rec.network, rec.station, rec.event_id, t - pd.Timedelta(minutes=10), t_end + pd.Timedelta(minutes=5)):
                cands.append(t)
            t = t - pd.Timedelta(seconds=30)
        if not cands:
            missed += 1
            continue
        order = rng.permutation(len(cands))
        picked = None
        path = file_for(rec.network, rec.station, rec.event_id)
        tr = load_trace(path) if path.exists() else None
        if tr is None:
            missed += 1
            continue
        x = np.asarray(tr.data, dtype=np.float64)
        cft = classic_sta_lta(x, NSTA, NLTA) if len(x) >= NLTA + NSTA else None
        tries = 0
        for j in order:
            tries += 1
            i0 = index_of(tr, cands[j])
            if i0 is None:
                continue
            raw = np.asarray(x[i0:i0 + C.WIN], dtype=np.float64)
            if raw.shape[0] != C.WIN or not np.isfinite(raw).all():
                continue
            try:
                filtered = sosfiltfilt(SOS, raw).astype(np.float32)
                fv = p3.featurize(raw, filtered)
            except Exception:
                continue
            if not np.isfinite(fv).all():
                continue
            picked = (cands[j], raw, filtered, fv, i0, cft)
            break
        if picked is None:
            missed += 1
            continue
        if tries > 1:
            retried += 1
        t_pick, raw, filtered, fv, i0, cft = picked
        rows.append({
            "pair_id": rec.pair_id, "event_id": rec.event_id, "group_id": rec.group_id,
            "network": rec.network, "station": rec.station, "split": rec.split,
            "mag": rec.mag, "distance_km": rec.distance_km, "tau": C.PRIMARY_TAU,
            "t_p": rec.t_p, "t_start": t_pick.isoformat(),
            "t_end": (t_pick + pd.Timedelta(seconds=30)).isoformat(),
            "raw": raw, "filtered": filtered, "feat": fv,
            "b1": float(np.max(cft[i0:i0 + C.WIN])) if cft is not None else np.nan,
            "log_rms": float(np.log(max(float(np.sqrt(np.mean(raw * raw))), 1e-12))),
        })
    C.log(f"placebo kept {len(rows)} missed {missed} retried {retried}")
    return rows, missed, retried


def append_placebo(pos, placebo):
    if not placebo:
        pos.to_csv(C.V13 / "pos_table.csv", index=False)
        return pos
    n0 = len(pos)
    n1 = n0 + len(placebo)
    x120_m = np.lib.format.open_memmap(C.V13 / "pos_x120.npy", mode="r", dtype=np.float32, shape=(n0, C.N120))
    x3000_m = np.lib.format.open_memmap(C.V13 / "pos_x3000.npy", mode="r", dtype=np.float32, shape=(n0, C.WIN))
    feat_m = np.lib.format.open_memmap(C.V13 / "pos_feat.npy", mode="r", dtype=np.float32, shape=(n0, 8))
    x120_old = np.array(x120_m)
    x3000_old = np.array(x3000_m)
    feat_old = np.array(feat_m)
    del x120_m, x3000_m, feat_m
    gc.collect()
    x120 = np.lib.format.open_memmap(C.V13 / "pos_x120.npy", mode="w+", dtype=np.float32, shape=(n1, C.N120))
    x3000 = np.lib.format.open_memmap(C.V13 / "pos_x3000.npy", mode="w+", dtype=np.float32, shape=(n1, C.WIN))
    feat = np.lib.format.open_memmap(C.V13 / "pos_feat.npy", mode="w+", dtype=np.float32, shape=(n1, 8))
    x120[:n0] = x120_old
    x3000[:n0] = x3000_old
    feat[:n0] = feat_old
    extra = []
    for k, rec in enumerate(placebo):
        i = n0 + k
        x120[i] = np.interp(GRID120, GRID3000, rec["raw"]).astype(np.float32)
        x3000[i] = rec["filtered"]
        feat[i] = rec["feat"]
        extra.append({
            "pair_id": rec["pair_id"], "event_id": rec["event_id"], "group_id": rec["group_id"],
            "network": rec["network"], "station": rec["station"], "split": rec["split"],
            "mag": rec["mag"], "distance_km": rec["distance_km"], "tau": rec["tau"],
            "t_p": rec["t_p"], "t_start": rec["t_start"], "t_end": rec["t_end"],
            "overlap": 0, "origin": "", "valid": 1, "b1": rec["b1"], "log_rms": rec["log_rms"],
            "pos_loc": i, "kind": "placebo",
        })
    x120.flush(); x3000.flush(); feat.flush()
    pos = pos.copy()
    pos["kind"] = "positive"
    both = pd.concat([pos, pd.DataFrame(extra)], ignore_index=True)
    both.to_csv(C.V13 / "pos_table.csv", index=False)
    return both


def analysis_frame(pos, meta):
    neg_b1 = np.load(C.V13 / "neg_b1.npy")
    frames = []
    real = pos[(pos.kind == "positive") & (pos.valid == 1)].copy()
    for tau, g in real.groupby("tau"):
        kept_pairs = set(g.pair_id)
        neg = meta[(meta.kind == "neg_segment") & (meta.valid == 1) & (meta.pair_id.isin(kept_pairs))].copy()
        neg = neg[np.isfinite(neg_b1[neg.index.to_numpy()])]
        pos_part = g[np.isfinite(g.b1.to_numpy())].copy()
        pos_rows = pd.DataFrame({
            "source": "pos",
            "loc": pos_part.pos_loc.astype(int),
            "tau": int(tau),
            "split": pos_part.split.to_numpy(),
            "label": 1,
            "group_id": pos_part.group_id.to_numpy(),
            "station": pos_part.station.to_numpy(),
            "network": pos_part.network.to_numpy(),
            "mag": pos_part.mag.to_numpy(),
            "distance_km": pos_part.distance_km.to_numpy(),
            "t_start": pos_part.t_start.to_numpy(),
            "t_p": pos_part.t_p.to_numpy(),
            "log_rms": pos_part.log_rms.to_numpy(),
            "b1": pos_part.b1.to_numpy(),
            "pair_id": pos_part.pair_id.to_numpy(),
            "event_id": pos_part.event_id.to_numpy(),
            "kind": "positive",
        })
        neg_rows = pd.DataFrame({
            "source": "cache",
            "loc": neg.index.to_numpy().astype(int),
            "tau": int(tau),
            "split": neg.split.to_numpy(),
            "label": 0,
            "group_id": neg.group_id.to_numpy(),
            "station": neg.station.to_numpy(),
            "network": neg.network.to_numpy(),
            "mag": neg.mag.to_numpy(),
            "distance_km": neg.distance_km.to_numpy(),
            "t_start": neg.t_start.to_numpy(),
            "t_p": "",
            "log_rms": neg.log_rms.to_numpy(),
            "b1": neg_b1[neg.index.to_numpy()],
            "pair_id": neg.pair_id.to_numpy(),
            "event_id": neg.event_id.astype(str).to_numpy(),
            "kind": "neg_segment",
        })
        frame = pd.concat([pos_rows, neg_rows], ignore_index=True)
        frame.to_csv(C.V13 / f"frame_tau{int(tau)}.csv", index=False)
        frames.append(frame)
        C.log(f"frame tau {tau} rows {len(frame)} pos {(frame.label==1).sum()}")
    plac = pos[(pos.kind == "placebo") & (pos.valid == 1)].copy()
    if len(plac):
        tau = C.PRIMARY_TAU
        base = pd.read_csv(C.V13 / f"frame_tau{tau}.csv")
        neg_rows = base[base.kind == "neg_segment"].copy()
        pos_rows = pd.DataFrame({
            "source": "pos",
            "loc": plac.pos_loc.astype(int),
            "tau": tau,
            "split": plac.split.to_numpy(),
            "label": 1,
            "group_id": plac.group_id.to_numpy(),
            "station": plac.station.to_numpy(),
            "network": plac.network.to_numpy(),
            "mag": plac.mag.to_numpy(),
            "distance_km": plac.distance_km.to_numpy(),
            "t_start": plac.t_start.to_numpy(),
            "t_p": plac.t_p.to_numpy(),
            "log_rms": plac.log_rms.to_numpy(),
            "b1": plac.b1.to_numpy(),
            "pair_id": plac.pair_id.to_numpy(),
            "event_id": plac.event_id.to_numpy(),
            "kind": "placebo",
        })
        both = pd.concat([pos_rows, neg_rows], ignore_index=True)
        both.to_csv(C.V13 / "frame_placebo.csv", index=False)
        C.log(f"placebo frame {len(both)}")
    return frames


def remaining_overlap(pos, arr):
    real = pos[(pos.kind == "positive") & (pos.valid == 1)]
    n = 0
    for rec in real.itertuples(index=False):
        t0 = pd.Timestamp(rec.t_start)
        t1 = pd.Timestamp(rec.t_end)
        if others_inside(arr, rec.network, rec.station, rec.event_id, t0, t1):
            n += 1
    return n


def write_inventory(cand, pos, split_counts, placebo_missed, placebo_retried, overlap_after):
    rows = [
        C.row("plan", "commit", "hash_ok", 1, text=C.PLAN_HASH),
        C.row("split", "phase3b_groups", "count", split_counts["train"], stratum="train"),
        C.row("split", "phase3b_groups", "count", split_counts["validation"], stratum="validation"),
        C.row("split", "phase3b_groups", "count", split_counts["test"], stratum="test"),
        C.row("placebo", "missed", "count", placebo_missed, tau=C.PRIMARY_TAU),
        C.row("placebo", "retried", "count", placebo_retried, tau=C.PRIMARY_TAU),
        C.row("overlap", "after_drop", "count", overlap_after),
    ]
    real = pos[(pos.kind == "positive") & (pos.valid == 1)].copy()
    for tau, g in cand.groupby("tau"):
        rows.append(C.row("overlap", "before_drop", "count", int(g.overlap.sum()), tau=int(tau)))
        rows.append(C.row("coverage", "unreadable", "count", int(((g.overlap == 0).sum()) - ((real.tau == tau).sum())), tau=int(tau)))
    real["dist_bin"] = C.dist_bin(real.distance_km)
    real["mag_bin"] = C.mag_bin(real.mag)
    for tau, g in real.groupby("tau"):
        rows.append(C.row("inventory", "positives", "count", int(len(g)), tau=int(tau), stratum="all"))
        for split, sg in g.groupby("split"):
            rows.append(C.row("inventory", "positives", "count", int(len(sg)), tau=int(tau), stratum=f"split:{split}"))
            rows.append(C.row("inventory", "groups_with_positive", "count", int(sg.group_id.nunique()), tau=int(tau), stratum=f"split:{split}"))
        for sta, sg in g.groupby("station"):
            rows.append(C.row("inventory", "positives", "count", int(len(sg)), tau=int(tau), stratum=f"station:{sta}"))
        for key, sg in g.groupby("dist_bin"):
            rows.append(C.row("inventory", "positives", "count", int(len(sg)), tau=int(tau), stratum=f"distance:{key}"))
        for key, sg in g.groupby("mag_bin"):
            rows.append(C.row("inventory", "positives", "count", int(len(sg)), tau=int(tau), stratum=f"magnitude:{key}"))
    try:
        import seisbench
        rows.append(C.row("software", "seisbench", "installed", 1, text=getattr(seisbench, "__version__", "")))
    except Exception:
        rows.append(C.row("software", "seisbench", "installed", 0, text="not installed"))
    C.manifest_add(rows)
    if overlap_after != 0:
        raise SystemExit(f"overlap after drop is {overlap_after}")


def main():
    if C.past_hard_stop():
        raise SystemExit("hard stop reached before prepare")
    C.V13.mkdir(parents=True, exist_ok=True)
    if READY.exists():
        meta_ready = json.loads(READY.read_text(encoding="utf-8"))
        if meta_ready.get("version") == EXTRACT_VERSION and (C.V13 / "frame_tau3.csv").exists():
            C.log("prepare cache present")
            return
    C.log("prepare start")
    meta = pd.read_csv(C.CACHE3B / "meta.csv")
    split_counts = assert_phase3b_split(meta)
    pairs = pd.read_csv(C.OUT / "phase3b_pairs.csv")
    arr = arrival_index(C.OUT / "phase3b_all_arrivals.csv")
    cand = build_candidates(meta, pairs, arr)
    cand.to_csv(C.V13 / "candidates.csv", index=False)
    C.log(f"candidates {len(cand)} overlap {int(cand.overlap.sum())}")
    pos = fill_windows(cand, meta)
    pos["kind"] = "positive"
    placebo, missed, retried = placebo_rows(pos, arr)
    pos = append_placebo(pos, placebo)
    analysis_frame(pos, meta)
    overlap_after = remaining_overlap(pos, arr)
    write_inventory(cand, pos, split_counts, missed, retried, overlap_after)
    C.write_json(READY, {"version": EXTRACT_VERSION, "overlap_after": overlap_after})
    C.log("prepare done")


if __name__ == "__main__":
    main()
