"""Phase 0 local audit. Reads data; writes only under results/."""
import ast
import json
import os
import re
from collections import Counter, defaultdict
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
from obspy import read
from obspy.signal.trigger import classic_sta_lta, trigger_onset

ROOT = r"D:\SEEPS"
RES = os.path.join(ROOT, "result")
OUT = os.path.join(ROOT, "results")
os.makedirs(OUT, exist_ok=True)

FNAME_RE = re.compile(
    r"^(?P<net>[A-Z0-9]+)\.(?P<sta>[A-Z0-9]+)\.(?P<loc>[^.]*)\.(?P<cha>[A-Z0-9]+)_"
    r"(?P<t0>\d{4}-\d{2}-\d{2}T\d{2}_\d{2}_\d{2}\.\d+)_"
    r"(?P<t1>\d{4}-\d{2}-\d{2}T\d{2}_\d{2}_\d{2}\.\d+)\.mseed$"
)

def parse_ts(s):
    return datetime.strptime(s, "%Y-%m-%dT%H_%M_%S.%f")

def parse_name(fn):
    m = FNAME_RE.match(fn)
    if not m:
        return None
    d = m.groupdict()
    d["t0"] = parse_ts(d["t0"])
    d["t1"] = parse_ts(d["t1"])
    d["filename"] = fn
    return d

# ---------------------------------------------------------------------------
# Mini-SEED inventory from filenames + header check on every file
# ---------------------------------------------------------------------------
records = []
for folder in ("train", "test"):
    dpath = os.path.join(ROOT, "datasete", folder)
    for fn in os.listdir(dpath):
        if not fn.endswith(".mseed"):
            continue
        meta = parse_name(fn)
        fp = os.path.join(dpath, fn)
        rec = {
            "folder": folder,
            "filename": fn,
            "path": fp,
            "bytes": os.path.getsize(fp),
            "parse_ok": meta is not None,
        }
        if meta:
            rec.update({
                "network": meta["net"],
                "station": meta["sta"],
                "location": meta["loc"],
                "channel": meta["cha"],
                "t0": meta["t0"],
                "t1": meta["t1"],
                "name_dur_s": (meta["t1"] - meta["t0"]).total_seconds(),
            })
        records.append(rec)

print(f"filename inventory {len(records)}", flush=True)

# Header-only read to confirm npts / sampling rate. These clips are small.
header_fail = 0
for i, rec in enumerate(records):
    try:
        tr = read(rec["path"], headonly=True)[0]
        rec["npts"] = int(tr.stats.npts)
        rec["sr"] = float(tr.stats.sampling_rate)
        rec["hdr_start"] = str(tr.stats.starttime)
        rec["hdr_station"] = tr.stats.station
        rec["hdr_network"] = tr.stats.network
        rec["hdr_channel"] = tr.stats.channel
        rec["ntraces"] = len(read(rec["path"], headonly=True))
    except Exception as e:
        header_fail += 1
        rec["header_error"] = str(e)
    if (i + 1) % 200 == 0:
        print(f"  headers {i+1}/{len(records)}", flush=True)
print("header fails", header_fail, flush=True)

inv = pd.DataFrame(records)
inv.to_csv(os.path.join(OUT, "phase0_mseed_inventory.csv"), index=False)

# ---------------------------------------------------------------------------
# STA/LTA event_index exactly as notebook cell 55, then window labels as cell 91
# ---------------------------------------------------------------------------
NSTA, NLTA, TRIG_ON, TRIG_OFF = 500, 10000, 1.5, 0.5
SR, WINDOW, HORIZON, MAX_LEN = 100, 3000, 12000, 60000
SPLIT = datetime(2024, 2, 15)

train = inv[inv["folder"] == "train"].copy()
print("train files", len(train), "test files", (inv.folder == "test").sum(), flush=True)

sta_rows = []
for i, rec in train.iterrows():
    try:
        tr = read(rec["path"])[0]
        sig = tr.data.astype(np.float64)
        sig_use = sig[:MAX_LEN]
        cft = classic_sta_lta(sig_use, NSTA, NLTA)
        onsets = trigger_onset(cft, TRIG_ON, TRIG_OFF)
        ev = int(onsets[0][0]) if len(onsets) else -1
        n_on = int(len(onsets))
        # window labels
        npos = nneg = 0
        sig_len = len(sig_use)
        # match notebook: range(0, len(sig)-WINDOW-HORIZON, SR)
        for s in range(0, sig_len - WINDOW - HORIZON, SR):
            lab = int(s <= ev <= s + WINDOW + HORIZON)
            if lab:
                npos += 1
            else:
                nneg += 1
        # time span of positive window-starts, and waveform coverage of those windows
        pos_starts = []
        for s in range(0, sig_len - WINDOW - HORIZON, SR):
            if s <= ev <= s + WINDOW + HORIZON:
                pos_starts.append(s)
        if pos_starts:
            pre_lo = pos_starts[0]  # first positive window start (samples)
            pre_hi = pos_starts[-1] + WINDOW  # end of last positive window
            pre_dur_s = (pre_hi - pre_lo) / float(rec.get("sr") or SR)
        else:
            pre_dur_s = 0.0
        sta_rows.append({
            "filename": rec["filename"],
            "station": rec.get("station"),
            "network": rec.get("network"),
            "t0": rec.get("t0"),
            "t1": rec.get("t1"),
            "npts": int(len(sig)),
            "sr": float(tr.stats.sampling_rate),
            "event_index": ev,
            "n_triggers": n_on,
            "n_pos_windows": npos,
            "n_neg_windows": nneg,
            "n_windows": npos + nneg,
            "pre_interval_s": pre_dur_s,
            "trigger_time_s": (ev / float(tr.stats.sampling_rate)) if ev >= 0 else np.nan,
        })
    except Exception as e:
        sta_rows.append({"filename": rec["filename"], "error": str(e)})
    if len(sta_rows) % 100 == 0:
        print(f"  stalta {len(sta_rows)}", flush=True)

sta = pd.DataFrame(sta_rows)
sta.to_csv(os.path.join(OUT, "phase0_stalta_event_index.csv"), index=False)
print("STA/LTA files", len(sta), "errors", sta["error"].notna().sum() if "error" in sta.columns else 0, flush=True)
print("windows", int(sta["n_windows"].sum()), "pos", int(sta["n_pos_windows"].sum()), "neg", int(sta["n_neg_windows"].sum()), flush=True)

# ---------------------------------------------------------------------------
# Feature / label CSVs
# ---------------------------------------------------------------------------
lab = pd.read_csv(os.path.join(RES, "labeled_features.csv"))
bal_path = os.path.join(RES, "labeled_features_balanced.csv")
bal = pd.read_csv(bal_path) if os.path.getsize(bal_path) > 2 else None
merged = pd.read_csv(os.path.join(RES, "merged_unique_features.csv"))
cleaned = pd.read_csv(os.path.join(RES, "final_cleaned_features.csv"))
feat_labeled = pd.read_csv(os.path.join(RES, "earthquake_features_labeled.csv"))
with_labels = pd.read_csv(os.path.join(RES, "Earthquake_features_with_labels.csv"))
mseed_lab = pd.read_csv(os.path.join(RES, "mseed_labels.csv"))
trig = pd.read_csv(os.path.join(RES, "train_labels_sta_lta.csv"))
pred = pd.read_csv(os.path.join(RES, "quake_predictions_full_detailed.csv"))
test_partial = pd.read_csv(os.path.join(RES, "testlabeled_test_features.csv"))

# RMS 90th percentile reproduction of the 94
rms_thr = float(lab["rms_amp"].quantile(0.90))
lab["label_rms1000"] = lab["label"].astype(int)
lab["label_rms90"] = (lab["rms_amp"] > 44392.19).astype(int)
lab["label_rms90_recomputed"] = (lab["rms_amp"] > rms_thr).astype(int)

# merge station/time onto sta table
meta_cols = ["file", "station", "channel", "starttime", "rms_amp", "label", "mean_amp", "std_amp", "max_amp"]
# labeled_features uses 'file'
lab2 = lab.rename(columns={"file": "filename"})
keep = [c for c in ["filename", "station", "channel", "starttime", "rms_amp", "label", "label_rms90", "mean_amp", "std_amp", "max_amp"] if c in lab2.columns or c in ("label_rms90",)]
# label_rms90 is on lab not lab2 if rename happened after — it's on lab, and lab2 is a rename so columns copied
sta = sta.merge(
    lab2[["filename", "station", "channel", "starttime", "rms_amp", "label", "label_rms90"]],
    on="filename", how="left", suffixes=("", "_csv"),
)

# ---------------------------------------------------------------------------
# Event clustering (multi-station): union-find on time overlap
# ---------------------------------------------------------------------------
def cluster_events(df, link_gap_s):
    """Link clips if intervals expanded by link_gap_s overlap. Returns cluster id per row."""
    rows = df.reset_index(drop=True)
    n = len(rows)
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    # sweep by start time
    order = np.argsort(rows["t0"].values)
    active = []  # (end_expanded, idx)
    gap = timedelta(seconds=link_gap_s)
    for idx in order:
        t0 = rows.at[idx, "t0"]
        t1 = rows.at[idx, "t1"]
        # drop active that ended before t0
        active = [(end, j) for end, j in active if end >= t0]
        for end, j in active:
            union(idx, j)
        active.append((t1 + gap, idx))
    roots = [find(i) for i in range(n)]
    # compact ids by first time
    root_time = {}
    for i, r in enumerate(roots):
        root_time.setdefault(r, rows.at[i, "t0"])
    ordered_roots = sorted(set(roots), key=lambda r: root_time[r])
    remap = {r: k for k, r in enumerate(ordered_roots)}
    return [f"E{remap[r]:04d}" for r in roots]

# Use train+test together so cross-folder same earthquakes are visible
both = inv[inv["parse_ok"] == True].copy()
both["t0"] = pd.to_datetime(both["t0"])
both["t1"] = pd.to_datetime(both["t1"])
for gap in (0, 30, 90, 180):
    both[f"event_id_gap{gap}"] = cluster_events(both, gap)

# primary event id: 60 s gap is a reasonable same-event arrival tolerance
# recompute 60
both["event_id"] = cluster_events(both, 60)
both.to_csv(os.path.join(OUT, "phase0_windows_with_event_id.csv"), index=False)

# attach event id to train sta rows
sta = sta.merge(both.loc[both.folder == "train", ["filename", "event_id", "event_id_gap0", "event_id_gap30", "event_id_gap90", "event_id_gap180", "folder"]],
                on="filename", how="left")
sta["split_date"] = np.where(pd.to_datetime(sta["t0"]) < SPLIT, "train_before_2024-02-15", "test_on_or_after_2024-02-15")
sta.to_csv(os.path.join(OUT, "phase0_stalta_event_index.csv"), index=False)

# ---------------------------------------------------------------------------
# Reproduce 75510 / 8640 and Task A/B bincounts under candidate file orders
# ---------------------------------------------------------------------------
def window_labels_for_files(files_in_order):
    labs = []
    file_ids = []
    sub = sta.set_index("filename")
    for fn in files_in_order:
        if fn not in sub.index:
            continue
        r = sub.loc[fn]
        # regenerate the label sequence (constant structure)
        ev = int(r["event_index"])
        npts = int(r["npts"])
        sig_len = min(npts, MAX_LEN)
        for s in range(0, sig_len - WINDOW - HORIZON, SR):
            labs.append(int(s <= ev <= s + WINDOW + HORIZON))
            file_ids.append(fn)
    return np.array(labs), file_ids

early_files = sta.loc[pd.to_datetime(sta["t0"]) < SPLIT, "filename"].tolist()
late_files = sta.loc[pd.to_datetime(sta["t0"]) >= SPLIT, "filename"].tolist()

# orders to try for the EARLY (training) list, because Task A/B is a midpoint of that list
order_candidates = {
    "csv_labeled_features_order": lab2["filename"].tolist(),
    "time_sorted": sta.sort_values("t0")["filename"].tolist(),
    "filename_sorted": sorted(sta["filename"].tolist()),
    "sta_compute_order": sta["filename"].tolist(),  # listdir order of this machine
}

# filter each to early / late by date
date_map = dict(zip(sta["filename"], pd.to_datetime(sta["t0"])))

split_match = {}
for name, order in order_candidates.items():
    early = [fn for fn in order if fn in date_map and date_map[fn] < SPLIT]
    # files in sta but not in this order
    missing = set(early_files) - set(early)
    labs, fids = window_labels_for_files(early)
    if len(labs) == 0:
        split_match[name] = {"n": 0}
        continue
    nA = len(labs) // 2
    yA, yB = labs[:nA], labs[nA:]
    # boundary file
    boundary = fids[nA - 1] if nA else None
    boundary2 = fids[nA] if nA < len(fids) else None
    split_match[name] = {
        "n_early_files": len(early),
        "missing_from_order": len(missing),
        "n_windows": int(len(labs)),
        "train_bincount": [int((labs == 0).sum()), int((labs == 1).sum())],
        "taskA_bincount": [int((yA == 0).sum()), int((yA == 1).sum())],
        "taskB_bincount": [int((yB == 0).sum()), int((yB == 1).sum())],
        "boundary_file_last_of_A": boundary,
        "boundary_file_first_of_B": boundary2,
        "same_file_cut": boundary == boundary2,
        "matches_published_train": [int((labs == 0).sum()), int((labs == 1).sum())] == [26749, 48761],
        "matches_published_tasks": (
            [int((yA == 0).sum()), int((yA == 1).sum())] == [2213, 35542]
            and [int((yB == 0).sum()), int((yB == 1).sum())] == [24536, 13219]
        ),
    }

late_labs, _ = window_labels_for_files(late_files)
all_labs, _ = window_labels_for_files(sta["filename"].tolist())

published_compare = {
    "cell57_all_files_pos_neg_published": [54457, 29693],
    "recomputed_all_pos_neg": [int((all_labs == 1).sum()), int((all_labs == 0).sum())] if len(all_labs) else None,
    "recomputed_all_n": int(len(all_labs)),
    "cell91_train_neg_pos_published": [26749, 48761],
    "cell91_test_neg_pos_published": [2944, 5696],
    "recomputed_late_n": int(len(late_labs)),
    "recomputed_late_neg_pos": [int((late_labs == 0).sum()), int((late_labs == 1).sum())] if len(late_labs) else None,
    "n_early_files": len(early_files),
    "n_late_files": len(late_files),
    "split_order_trials": split_match,
}

# ---------------------------------------------------------------------------
# Overlaps
# ---------------------------------------------------------------------------
def ids(mask):
    return set(sta.loc[mask, "event_id"].dropna())

m_early = pd.to_datetime(sta["t0"]) < SPLIT
m_late = ~m_early
m_pos94 = sta["label_rms90"] == 1
overlap_report = {
    "event_ids_total_train_clips": int(sta["event_id"].nunique()),
    "event_ids_early": int(sta.loc[m_early, "event_id"].nunique()),
    "event_ids_late": int(sta.loc[m_late, "event_id"].nunique()),
    "event_ids_in_both_date_splits": sorted(ids(m_early) & ids(m_late)),
    "n_event_ids_in_both_date_splits": len(ids(m_early) & ids(m_late)),
}

# test folder vs train folder
test_ids = set(both.loc[both.folder == "test", "event_id"])
train_ids = set(both.loc[both.folder == "train", "event_id"])
overlap_report["event_ids_train_folder"] = len(train_ids)
overlap_report["event_ids_test_folder"] = len(test_ids)
overlap_report["event_ids_in_train_and_test_folders"] = len(train_ids & test_ids)
overlap_report["shared_event_ids_train_test_folders"] = sorted(train_ids & test_ids)[:50]
overlap_report["n_shared_listed"] = min(50, len(train_ids & test_ids))

# Task A/B structural overlap: one file cut if 90 windows each and 37755 not divisible by 90
overlap_report["taskAB_note"] = (
    "37755 is not divisible by 90 (90*419=37710, remainder 45). "
    "Any file order that yields exactly 90 windows per file cuts one source file across Task A and Task B, "
    "so 30 s windows strided by 1 s from the same clip (same event_id) sit in both tasks."
)

# ---------------------------------------------------------------------------
# merged / cleaned duplicate structure
# ---------------------------------------------------------------------------
def family_of_row(row, cols_time, cols_mfcc_full, cols_mfcc, cols_wav):
    # a stacked row is non-null in exactly one family
    def alive(cols):
        return int(row[cols].notna().any()) if len(cols) else 0
    return {
        "time": alive(cols_time),
        "mfcc_full": alive(cols_mfcc_full),
        "mfcc": alive(cols_mfcc),
        "wavelet": alive(cols_wav),
    }

time_cols = [c for c in ["mean", "std", "rms", "energy"] if c in merged.columns]
mfcc_full_cols = [c for c in merged.columns if c.startswith("mfcc1_") or c.startswith("chroma")]
mfcc_cols = [c for c in merged.columns if re.fullmatch(r"mfcc_\d+", c)]
wav_cols = [c for c in merged.columns if c.startswith("wavelet_") or c.startswith("stft_")]

fam_counts = Counter()
for _, row in merged.iterrows():
    flags = (
        int(row[time_cols].notna().any()) if time_cols else 0,
        int(row[mfcc_full_cols].notna().any()) if mfcc_full_cols else 0,
        int(row[mfcc_cols].notna().any()) if mfcc_cols else 0,
        int(row[wav_cols].notna().any()) if wav_cols else 0,
    )
    fam_counts[flags] += 1

fn_counts = merged["filename"].value_counts() if "filename" in merged.columns else pd.Series(dtype=int)
cleaned_fn = cleaned["filename"].value_counts() if "filename" in cleaned.columns else pd.Series(dtype=int)

# which source files exist
source_files = {
    "earthquake_features_full.csv": os.path.exists(os.path.join(RES, "earthquake_features_full.csv")),
    "#earthquake_features_full.csv": os.path.exists(os.path.join(RES, "#earthquake_features_full.csv")),
    "earthquake_features_all.csv": os.path.exists(os.path.join(RES, "earthquake_features_all.csv")),
    "earthquake_mfcc_full_features.csv": os.path.exists(os.path.join(RES, "earthquake_mfcc_full_features.csv")),
    "mfcc_features.csv": os.path.exists(os.path.join(RES, "mfcc_features.csv")),
    "wavelet_stft_features.csv": os.path.exists(os.path.join(RES, "wavelet_stft_features.csv")),
}

merge_report = {
    "merged_shape": list(merged.shape),
    "cleaned_shape": list(cleaned.shape),
    "merged_filename_nunique": int(merged["filename"].nunique()) if "filename" in merged.columns else None,
    "merged_rows_per_filename_value_counts": {str(k): int(v) for k, v in fn_counts.value_counts().to_dict().items()},
    "cleaned_rows_per_filename_value_counts": {str(k): int(v) for k, v in cleaned_fn.value_counts().to_dict().items()} if len(cleaned_fn) else {},
    "cleaned_columns": list(cleaned.columns),
    "family_flag_counts_time_mfccfull_mfcc_wav": {str(k): int(v) for k, v in fam_counts.items()},
    "source_files_present": source_files,
    "n_cols_all_nan_in_merged": int(merged.isna().all().sum()),
    "cleaned_null_cells": int(cleaned.isna().sum().sum()),
}

# test filenames inside merged?
test_names = set(inv.loc[inv.folder == "test", "filename"])
merge_report["merged_filenames_also_in_test_folder"] = int(merged["filename"].isin(test_names).sum()) if "filename" in merged.columns else None

# ---------------------------------------------------------------------------
# Stations, classes, periods
# ---------------------------------------------------------------------------
def vc(series):
    return {str(k): int(v) for k, v in series.value_counts(dropna=False).to_dict().items()}

station_report = {
    "labeled_features_stations": vc(lab["station"]) if "station" in lab.columns else None,
    "labeled_features_channels": vc(lab["channel"]) if "channel" in lab.columns else None,
    "labeled_features_label_rms1000": vc(lab["label"]),
    "labeled_features_label_rms_gt_44392.19": vc(lab["label_rms90"]),
    "rms_90th_percentile_recomputed": rms_thr,
    "balanced_file_label": vc(bal["label"]) if bal is not None and "label" in bal.columns else None,
    "earthquake_features_labeled_STA1s_LTA10s": vc(feat_labeled["label"]),
    "Earthquake_features_with_labels": vc(with_labels["label"]),
    "train_labels_sta_lta": vc(trig["label"]),
    "mseed_labels": vc(mseed_lab["label"]),
    "mseed_labels_n_files": int(mseed_lab["filename"].nunique()),
    "mseed_labels_rows": int(len(mseed_lab)),
    "predictions": vc(pred["Prediction"]),
    "train_mseed_by_station": vc(train["station"]),
    "train_mseed_by_network_station": vc(train["network"] + "." + train["station"]),
    "test_mseed_by_station": vc(inv.loc[inv.folder == "test", "station"]),
    "test_partial_csv_stations": vc(test_partial["station"]),
    "test_partial_csv_rows": int(len(test_partial)),
    "test_partial_csv_labels": vc(test_partial["label"]),
    "channels_train": vc(train["channel"]) if "channel" in train.columns else None,
}

# days
lab_days = pd.to_datetime(lab["starttime"]).dt.date
station_report["labeled_features_n_days"] = int(lab_days.nunique())
station_report["labeled_features_day_min"] = str(lab_days.min())
station_report["labeled_features_day_max"] = str(lab_days.max())

# multi-station: events with >=2 stations in the TRAIN seed set
train_both = both[both.folder == "train"]
g = train_both.groupby("event_id")
multi_rows = []
for eid, sub in g:
    stations = sorted(sub["station"].unique())
    multi_rows.append({
        "event_id": eid,
        "n_clips": int(len(sub)),
        "n_stations": int(len(stations)),
        "stations": ",".join(stations),
        "t0_min": str(sub["t0"].min()),
        "t1_max": str(sub["t1"].max()),
        "networks": ",".join(sorted(sub["network"].unique())),
    })
multi = pd.DataFrame(multi_rows)
multi.to_csv(os.path.join(OUT, "phase0_event_clusters_train.csv"), index=False)

# 94 pre-quake windows: which event ids
pos94 = sta[sta["label_rms90"] == 1]
pos94_events = pos94.groupby("event_id").agg(
    n_windows=("filename", "count"),
    stations=("station", lambda s: ",".join(sorted(set(s)))),
    n_stations=("station", "nunique"),
    t0_min=("t0", "min"),
).reset_index()
pos94_events.to_csv(os.path.join(OUT, "phase0_rms94_events.csv"), index=False)

# class x period x split for RMS label and for "file has any positive sliding window"
def period_of(t):
    t = pd.Timestamp(t)
    if t < pd.Timestamp("2023-07-01"):
        return "2023_H1"
    if t < pd.Timestamp("2024-01-01"):
        return "2023_H2"
    if t < pd.Timestamp("2024-02-15"):
        return "2024_to_Feb14"
    return "2024_Feb15_onward"

sta["period"] = sta["t0"].apply(period_of)
sta["file_sliding_positive"] = sta["n_pos_windows"] > 0

def crosstab_counts(df, class_col):
    ct = df.groupby(["period", "split_date", class_col]).size().reset_index(name="n_clips")
    ev = df.groupby(["period", "split_date", class_col])["event_id"].nunique().reset_index(name="n_events")
    return ct.merge(ev, on=["period", "split_date", class_col])

ct_rms = crosstab_counts(sta, "label_rms90")
ct_slide = crosstab_counts(sta, "file_sliding_positive")
ct_rms.to_csv(os.path.join(OUT, "phase0_counts_rms90.csv"), index=False)
ct_slide.to_csv(os.path.join(OUT, "phase0_counts_sliding_positive_files.csv"), index=False)

# per-station RMS and sliding
by_sta = sta.groupby("station").agg(
    n_clips=("filename", "count"),
    n_events=("event_id", "nunique"),
    n_rms90=("label_rms90", "sum"),
    n_files_with_sliding_pos=("file_sliding_positive", "sum"),
    sum_pos_windows=("n_pos_windows", "sum"),
    sum_neg_windows=("n_neg_windows", "sum"),
    sum_pre_interval_s=("pre_interval_s", "sum"),
).reset_index()
by_sta.to_csv(os.path.join(OUT, "phase0_by_station.csv"), index=False)

# hours
def hours_of(df_inv):
    # per-station union of intervals, and raw sum
    total_sum_s = float((pd.to_datetime(df_inv["t1"]) - pd.to_datetime(df_inv["t0"])).dt.total_seconds().sum())
    union_s = 0.0
    for sta_name, sub in df_inv.groupby("station"):
        ivals = sorted(zip(pd.to_datetime(sub["t0"]), pd.to_datetime(sub["t1"])))
        if not ivals:
            continue
        cs, ce = ivals[0]
        acc = 0.0
        for s, e in ivals[1:]:
            if s <= ce:
                ce = max(ce, e)
            else:
                acc += (ce - cs).total_seconds()
                cs, ce = s, e
        acc += (ce - cs).total_seconds()
        union_s += acc
    # station-agnostic union (continuous calendar time covered by any station)
    ivals = sorted(zip(pd.to_datetime(df_inv["t0"]), pd.to_datetime(df_inv["t1"])))
    cs, ce = ivals[0]
    any_s = 0.0
    for s, e in ivals[1:]:
        if s <= ce:
            ce = max(ce, e)
        else:
            any_s += (ce - cs).total_seconds()
            cs, ce = s, e
    any_s += (ce - cs).total_seconds()
    return {
        "n_clips": int(len(df_inv)),
        "sum_clip_hours": total_sum_s / 3600.0,
        "per_station_union_hours": union_s / 3600.0,
        "any_station_calendar_hours": any_s / 3600.0,
    }

hours = {
    "train_folder": hours_of(inv[inv.folder == "train"]),
    "test_folder": hours_of(inv[inv.folder == "test"]),
    "all_mseed": hours_of(inv[inv.parse_ok == True]),
    "rms90_positive_clips_sum_hours": float((pos94["t1"] - pos94["t0"]).dt.total_seconds().sum() / 3600.0) if len(pos94) else 0.0,
    "sliding_pre_interval_sum_hours": float(sta["pre_interval_s"].sum() / 3600.0),
    "files_with_no_stalta_trigger": int((sta["event_index"] < 0).sum()),
    "files_with_trigger": int((sta["event_index"] >= 0).sum()),
}

# duration / npts summary
npts_vc = {str(k): int(v) for k, v in inv["npts"].value_counts(dropna=False).head(15).to_dict().items()} if "npts" in inv.columns else {}
dur_vc = {str(k): int(v) for k, v in inv["name_dur_s"].round(3).value_counts(dropna=False).head(10).to_dict().items()} if "name_dur_s" in inv.columns else {}
sr_vc = {str(k): int(v) for k, v in inv["sr"].value_counts(dropna=False).to_dict().items()} if "sr" in inv.columns else {}

# trigger comparison: train_labels_sta_lta first onset vs recomputed
def first_trig(s):
    try:
        arr = ast.literal_eval(s)
        return int(arr[0][0]) if arr else -1
    except Exception:
        return None

trig["first_index"] = trig["triggers"].apply(first_trig)
cmp = sta.merge(trig[["filename", "first_index", "triggers"]], on="filename", how="left")
hours["stalta_vs_train_labels_csv"] = {
    "n_compared": int(cmp["first_index"].notna().sum()),
    "n_equal_first_index": int((cmp["event_index"] == cmp["first_index"]).sum()),
    "n_train_labels_all_label_1": int((trig["label"] == 1).sum()),
    "median_abs_index_diff": float((cmp["event_index"] - cmp["first_index"]).abs().median()),
}

# mseed_labels intervals vs file span
mseed_lab["st"] = pd.to_datetime(mseed_lab["start_time"])
mseed_lab["et"] = pd.to_datetime(mseed_lab["end_time"])
mseed_lab["dur_s"] = (mseed_lab["et"] - mseed_lab["st"]).dt.total_seconds()
hours["mseed_labels_interval_duration_s"] = {
    "n": int(len(mseed_lab)),
    "median": float(mseed_lab["dur_s"].median()),
    "mean": float(mseed_lab["dur_s"].mean()),
    "min": float(mseed_lab["dur_s"].min()),
    "max": float(mseed_lab["dur_s"].max()),
    "n_files": int(mseed_lab["filename"].nunique()),
}

# quake prediction lead time
lead = pd.to_numeric(pred["Lead Time (sec)"], errors="coerce")
hours["prediction_lead_time_s"] = {
    "n_numeric": int(lead.notna().sum()),
    "median": None if lead.notna().sum() == 0 else float(lead.median()),
    "mean": None if lead.notna().sum() == 0 else float(lead.mean()),
}

# RMS distribution by label for the question "same gate?"
rms_by_label = lab.groupby("label_rms90")["rms_amp"].describe().to_dict()
station_by_label = pd.crosstab(lab["station"], lab["label_rms90"]).to_dict()

# time-of-day / month distribution
lab2["t0"] = lab2["filename"].map(dict(zip(sta["filename"], sta["t0"])))
# already have sta

summary = {
    "inventory": {
        "n_mseed": int(len(inv)),
        "n_train": int((inv.folder == "train").sum()),
        "n_test": int((inv.folder == "test").sum()),
        "header_fail": header_fail,
        "npts_value_counts_top": npts_vc,
        "name_duration_s_value_counts_top": dur_vc,
        "sampling_rate_value_counts": sr_vc,
        "max_name_dur_s": float(inv["name_dur_s"].max()) if "name_dur_s" in inv else None,
        "min_name_dur_s": float(inv["name_dur_s"].min()) if "name_dur_s" in inv else None,
        "networks": vc(inv["network"]) if "network" in inv else None,
        "parse_fail": int((~inv["parse_ok"]).sum()),
    },
    "published_window_compare": published_compare,
    "overlap": overlap_report,
    "merge": merge_report,
    "stations": station_report,
    "hours": hours,
    "multi_station": {
        "n_events_gap60_train": int(multi["event_id"].nunique()),
        "n_events_with_ge2_stations": int((multi["n_stations"] >= 2).sum()),
        "n_events_with_1_station": int((multi["n_stations"] == 1).sum()),
        "max_stations": int(multi["n_stations"].max()),
        "station_count_hist": {str(k): int(v) for k, v in multi["n_stations"].value_counts().sort_index().to_dict().items()},
        "clips_in_multistation_events": int(multi.loc[multi.n_stations >= 2, "n_clips"].sum()),
    },
    "rms94": {
        "n_windows": int(len(pos94)),
        "n_event_ids": int(pos94["event_id"].nunique()),
        "n_stations_involved": int(pos94["station"].nunique()),
        "stations": vc(pos94["station"]),
        "n_events_ge2_stations": int((pos94.groupby("event_id")["station"].nunique() >= 2).sum()),
        "periods": vc(pos94["period"]),
        "splits": vc(pos94["split_date"]),
    },
    "sliding_file_class": {
        "files_all_windows_negative": int((sta["n_pos_windows"] == 0).sum()),
        "files_any_positive": int((sta["n_pos_windows"] > 0).sum()),
        "median_pos_windows_per_file": float(sta["n_pos_windows"].median()),
        "median_trigger_time_s": float(sta.loc[sta.event_index >= 0, "trigger_time_s"].median()),
    },
    "gap_sensitivity_train": {},
}

for gap_col, gap in (("event_id_gap0", 0), ("event_id_gap30", 30), ("event_id", 60), ("event_id_gap90", 90), ("event_id_gap180", 180)):
    sub = both[both.folder == "train"]
    n_ev = sub[gap_col].nunique()
    n_multi = int((sub.groupby(gap_col)["station"].nunique() >= 2).sum())
    # 94
    pos_ids = set(pos94["filename"])
    sub94 = sub[sub.filename.isin(pos_ids)]
    summary["gap_sensitivity_train"][str(gap)] = {
        "n_events": int(n_ev),
        "n_multistation_events": n_multi,
        "n_events_behind_94": int(sub94[gap_col].nunique()) if len(sub94) else 0,
    }

# cross-split event leakage at gap 60 including test folder
summary["overlap"]["train_folder_vs_test_folder_multistation_note"] = (
    "event_id links clips whose time spans, expanded by 60 s, overlap, regardless of station"
)

with open(os.path.join(OUT, "phase0_local_stats.json"), "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2, default=str)

print("WROTE phase0_local_stats.json", flush=True)
print(json.dumps({
    "published_compare_late": published_compare["recomputed_late_neg_pos"],
    "published_compare_all": published_compare["recomputed_all_pos_neg"],
    "n_early": published_compare["n_early_files"],
    "n_late": published_compare["n_late_files"],
    "orders": {k: {"match_train": v.get("matches_published_train"), "match_tasks": v.get("matches_published_tasks"), "taskA": v.get("taskA_bincount"), "taskB": v.get("taskB_bincount"), "train": v.get("train_bincount")} for k, v in split_match.items()},
    "rms94_events": summary["rms94"],
    "multi": summary["multi_station"],
    "hours_train": hours["train_folder"],
    "stalta_match_csv": hours["stalta_vs_train_labels_csv"],
}, indent=2, default=str))
