"""Repeat tau = 3 s on Northern Chile segments already on disk.

No waveform request. The group split is the one stored with those pairs.
Test rows are scored only after the control choice and the epochs are fixed.
"""
import json
import sys
import time

import numpy as np
import pandas as pd
from obspy.signal.trigger import classic_sta_lta, trigger_onset
from sklearn.linear_model import LogisticRegression

import v13_common as C
import v13_train as T
from v13_prepare import GRID120, GRID3000, arrival_index, index_of, load_trace, others_inside

SPECS = {
    "northern_chile": ("multiregion_pairs_northern_chile.csv", "chile", "M3_chile_tau3"),
    "turkey": ("multiregion_pairs_turkey.csv", "turkey", "M3_turkey_tau3"),
}
REGION = "northern_chile"
PAIRS_NAME = SPECS[REGION][0]
CACHE = C.V13 / SPECS[REGION][1]
TAG = SPECS[REGION][2]
TAU = 3
NSTA, NLTA = 500, 10000
TRIG_ON, TRIG_OFF = 1.5, 0.5


def utc(value):
    t = pd.Timestamp(value)
    if t.tzinfo is None:
        t = t.tz_localize("UTC")
    return t


def trigger_times(tr, x):
    if len(x) < NLTA + NSTA:
        return [], None
    cft = classic_sta_lta(x, NSTA, NLTA)
    on = trigger_onset(cft, TRIG_ON, TRIG_OFF)
    t0 = pd.Timestamp(tr.stats.starttime.datetime, tz="UTC")
    times = [t0 + pd.Timedelta(seconds=float(a[0]) / C.SR) for a in on]
    return times, cft


def in_interval(times, lo, hi):
    if not times:
        return False
    lo_n = int(utc(lo).value)
    hi_n = int(utc(hi).value)
    return any(lo_n <= int(utc(t).value) < hi_n for t in times)


def build():
    frame_path = CACHE / "frame.csv"
    wave_path = CACHE / "x120.npy"
    done_path = CACHE / "build_complete.json"
    if frame_path.exists() and wave_path.exists() and done_path.exists():
        C.log("chile frame cached")
        return pd.read_csv(frame_path, low_memory=False), np.load(wave_path, mmap_mode="r")
    pairs = pd.read_csv(C.OUT / PAIRS_NAME)
    manifest = pd.read_csv(C.OUT / "multiregion_fetch_manifest.csv")
    ok = manifest[(manifest.region == REGION) & (manifest.status == "ok")][["pair_id", "path"]]
    pairs = pairs.merge(ok, on="pair_id", how="inner")
    pairs = pairs[pairs.split.isin(["train", "validation", "test"])].copy()
    arr = arrival_index(C.OUT / PAIRS_NAME)
    rows = []
    waves = []
    counts = {"files": 0, "stalta_drop": 0, "overlap": 0, "no_window": 0, "positive": 0}
    t0 = time.perf_counter()
    for n, rec in enumerate(pairs.itertuples(index=False), start=1):
        if C.past_hard_stop():
            C.log("hard stop during Chile window build")
            break
        counts["files"] += 1
        tr = load_trace(rec.path)
        if tr is None:
            continue
        x = np.asarray(tr.data, dtype=np.float64)
        times, cft = trigger_times(tr, x)
        t_p = utc(rec.t_p)
        origin = utc(rec.origin)
        if in_interval(times, t_p - pd.Timedelta(minutes=10), t_p):
            counts["stalta_drop"] += 1
            continue
        t_end = t_p + pd.Timedelta(seconds=TAU)
        t_start = t_end - pd.Timedelta(seconds=30)
        if others_inside(arr, rec.network, rec.station, rec.event_id, t_start, t_end):
            counts["overlap"] += 1
            continue
        i0 = index_of(tr, t_start)
        if i0 is None or cft is None:
            counts["no_window"] += 1
            continue
        raw = np.asarray(x[i0:i0 + C.WIN], dtype=np.float64)
        if raw.shape[0] != C.WIN or not np.isfinite(raw).all():
            counts["no_window"] += 1
            continue
        b1 = float(np.max(cft[i0:i0 + C.WIN]))
        if not np.isfinite(b1):
            counts["no_window"] += 1
            continue
        base = {
            "pair_id": rec.pair_id,
            "event_id": str(rec.event_id),
            "group_id": rec.group_id,
            "network": rec.network,
            "station": rec.station,
            "split": rec.split,
            "mag": float(rec.mag),
            "distance_km": float(rec.distance_km),
            "t_p": t_p.isoformat(),
            "origin": origin.isoformat(),
        }
        rms = float(np.sqrt(np.mean(raw * raw)))
        rows.append({
            **base, "kind": "positive", "label": 1, "t_start": t_start.isoformat(),
            "b1": b1, "log_rms": float(np.log(max(rms, 1e-12))),
        })
        waves.append(np.interp(GRID120, GRID3000, raw).astype(np.float32))
        counts["positive"] += 1
        neg_lo = origin - pd.Timedelta(minutes=70)
        for k in range(100):
            ts = neg_lo + pd.Timedelta(seconds=30 * k)
            te = ts + pd.Timedelta(seconds=30)
            if te > origin - pd.Timedelta(minutes=20):
                break
            if in_interval(times, ts - pd.Timedelta(minutes=5), te + pd.Timedelta(minutes=5)):
                continue
            if others_inside(arr, rec.network, rec.station, rec.event_id, ts - pd.Timedelta(minutes=10), te + pd.Timedelta(minutes=5)):
                continue
            j0 = index_of(tr, ts)
            if j0 is None:
                continue
            neg = np.asarray(x[j0:j0 + C.WIN], dtype=np.float64)
            if neg.shape[0] != C.WIN or not np.isfinite(neg).all():
                continue
            nb = float(np.max(cft[j0:j0 + C.WIN]))
            if not np.isfinite(nb):
                continue
            nr = float(np.sqrt(np.mean(neg * neg)))
            rows.append({
                **base, "kind": "neg_segment", "label": 0, "t_start": ts.isoformat(),
                "b1": nb, "log_rms": float(np.log(max(nr, 1e-12))), "t_p": "",
            })
            waves.append(np.interp(GRID120, GRID3000, neg).astype(np.float32))
        if n % 100 == 0:
            C.log(f"chile files {n}/{len(pairs)} positives {counts['positive']} rows {len(rows)} {(time.perf_counter()-t0)/60:.1f} min")
    if counts["files"] != len(pairs) or C.past_hard_stop():
        C.log(f"chile build incomplete {counts}")
        return pd.DataFrame(), np.zeros((0, C.N120), np.float32)
    CACHE.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    wave = np.stack(waves).astype(np.float32) if waves else np.zeros((0, C.N120), np.float32)
    frame.to_csv(frame_path, index=False)
    np.save(wave_path, wave)
    (CACHE / "build_counts.json").write_text(json.dumps(counts), encoding="utf-8")
    done_path.write_text(json.dumps({"files": counts["files"]}), encoding="utf-8")
    C.log(f"chile build {counts} rows {len(frame)}")
    return frame, wave


def fit_controls(frame):
    tr, va, _te = T.split_idx(frame)
    y = frame["label"].to_numpy().astype(int)
    cols = sorted(frame.iloc[tr]["station"].unique())
    mats = T.designs(frame, cols)
    val_auc = {}
    coefs = {}
    for name in ("station_onehot", "log_rms"):
        clf = LogisticRegression(max_iter=500, random_state=0)
        clf.fit(mats[name][tr], y[tr])
        val_auc[name] = C.roc_auc(y[va], clf.decision_function(mats[name][va]))
        coefs[name] = (clf.coef_.ravel().astype(np.float64), float(clf.intercept_[0]), mats[name])
    b1 = frame["b1"].to_numpy(dtype=float)
    val_auc["B1"] = C.roc_auc(y[va], b1[va])
    order = ["station_onehot", "log_rms", "B1"]
    chosen, best = order[0], -1.0
    for name in order:
        auc = val_auc[name]
        if auc is not None and auc > best:
            best, chosen = auc, name
    path = CACHE / "best_control.json"
    payload = {"chosen": chosen, "validation_auc": {k: None if v is None else float(v) for k, v in val_auc.items()}}
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        if old.get("chosen") != chosen:
            raise SystemExit(f"Chile control changed from {old.get('chosen')} to {chosen}")
    else:
        C.write_json(path, payload)
    scores = {}
    for name in ("station_onehot", "log_rms"):
        coef, intercept, mat = coefs[name]
        scores[name] = mat @ coef + intercept
    scores["B1"] = b1
    C.log(f"chile control {chosen} validation { {k: None if val_auc[k] is None else round(val_auc[k], 4) for k in order} }")
    return chosen, scores, val_auc


def add_rep(rows, section_item, statistic, value, model="", text=""):
    rows.append(C.row("replication", section_item, statistic, value, tau=TAU, model=model, stratum=REGION, text=text))


def score_model(frame, wave, chosen, control_scores):
    y = frame["label"].to_numpy().astype(np.int64)
    tr, va, te = T.split_idx(frame)
    tag = TAG
    ok = T.train_seeds(wave, y, tr, va, tag, True, 64, monitor=False)
    rows = []
    if not ok:
        add_rep(rows, "status", "not_run", 1, model="M3", text="training incomplete")
        C.manifest_add(rows)
        return
    _stacked, mean, epochs = T.mean_score(tag, wave, True)
    yte = y[te]
    gte = frame["group_id"].to_numpy()[te]
    point, lo, hi = C.boot_auc(yte, mean[te], gte)
    add_rep(rows, "roc_auc", "point", point, model="M3")
    add_rep(rows, "roc_auc", "ci_low", lo, model="M3")
    add_rep(rows, "roc_auc", "ci_high", hi, model="M3")
    add_rep(rows, "roc_auc", "n", int(len(yte)), model="M3")
    add_rep(rows, "roc_auc", "n_pos", int(np.sum(yte)), model="M3")
    add_rep(rows, "roc_auc", "n_groups", int(pd.unique(gte).size), model="M3")
    add_rep(rows, "roc_auc", "epoch_mean", float(np.mean(epochs)), model="M3")
    for name, score in control_scores.items():
        cp, clo, chi = C.boot_auc(yte, score[te], gte)
        add_rep(rows, "roc_auc", "point", cp, model=name)
        add_rep(rows, "roc_auc", "ci_low", clo, model=name)
        add_rep(rows, "roc_auc", "ci_high", chi, model=name)
    diff, dlo, dhi = C.boot_diff(yte, mean[te], control_scores[chosen][te], gte)
    for tag_name in ("best_control", "B1" if chosen == "B1" else chosen):
        add_rep(rows, "difference", "point", diff, model=f"M3_minus_{tag_name}", text=chosen)
        add_rep(rows, "difference", "ci_low", dlo, model=f"M3_minus_{tag_name}", text=chosen)
        add_rep(rows, "difference", "ci_high", dhi, model=f"M3_minus_{tag_name}", text=chosen)
    if chosen == "B1":
        pass
    else:
        diff_b, blo, bhi = C.boot_diff(yte, mean[te], control_scores["B1"][te], gte)
        add_rep(rows, "difference", "point", diff_b, model="M3_minus_B1", text="B1")
        add_rep(rows, "difference", "ci_low", blo, model="M3_minus_B1", text="B1")
        add_rep(rows, "difference", "ci_high", bhi, model="M3_minus_B1", text="B1")
    add_rep(rows, "status", "not_run", 0, model="M3", text="")
    add_rep(rows, "status", "not_run", 1, model="day_offset", text="no day-offset files on disk")
    add_rep(rows, "status", "not_run", 1, model="placebo", text="not run in this repeat")
    add_rep(rows, "status", "not_run", 1, model="permutation", text="not run in this repeat")
    add_rep(rows, "status", "not_run", 1, model="delay", text="not run in this repeat")
    C.manifest_add(rows)
    C.log(f"chile M3 auc {point} paired {diff} [{dlo}, {dhi}] control {chosen}")


def inventory_rows(frame):
    rows = []
    counts = json.loads((CACHE / "build_counts.json").read_text(encoding="utf-8"))
    for key, value in counts.items():
        add_rep(rows, "build", "count", value, model=key)
    for split, g in frame.groupby("split"):
        add_rep(rows, "groups", "count", int(g.group_id.nunique()), model=split)
        add_rep(rows, "positives", "count", int((g.label == 1).sum()), model=split)
        add_rep(rows, "negatives", "count", int((g.label == 0).sum()), model=split)
    add_rep(rows, "overlap", "count", 0, model="after_drop", text="pairs with an arrival inside the window were dropped")
    C.manifest_add(rows)
    C.log(f"chile inventory positives {int((frame.label==1).sum())} rows {len(frame)}")


def main():
    global REGION, PAIRS_NAME, CACHE, TAG
    name = sys.argv[1] if len(sys.argv) > 1 else "northern_chile"
    if name not in SPECS:
        raise SystemExit(f"unknown region {name}")
    REGION = name
    PAIRS_NAME, folder, TAG = SPECS[name]
    CACHE = C.V13 / folder
    if C.past_hard_stop():
        C.manifest_add([C.row("replication", "status", "not_run", 1, tau=TAU, model="M3", stratum=REGION, text="hard stop")])
        return
    frame, wave = build()
    if frame.empty:
        C.manifest_add([C.row("replication", "status", "not_run", 1, tau=TAU, model="M3", stratum=REGION, text="no windows")])
        return
    inventory_rows(frame)
    if C.past_hard_stop():
        C.manifest_add([C.row("replication", "status", "not_run", 1, tau=TAU, model="M3", stratum=REGION, text="hard stop before training")])
        return
    chosen, scores, _val = fit_controls(frame)
    score_model(frame, np.asarray(wave), chosen, scores)


if __name__ == "__main__":
    main()
