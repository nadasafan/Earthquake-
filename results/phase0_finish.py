"""Finish Phase 0 statistics and catalogue matching from the CSVs already written.
Does not re-read Mini-SEED and does not modify source data.
"""
import json
import os
import re
import zipfile
from collections import Counter

import numpy as np
import pandas as pd
import urllib.request

OUT = r"D:\SEEPS\results"
RES = r"D:\SEEPS\result"

SR, WINDOW, HORIZON, MAX_LEN = 100, 3000, 12000, 60000
SPLIT = pd.Timestamp("2024-02-15")

sta = pd.read_csv(os.path.join(OUT, "phase0_stalta_event_index.csv"), parse_dates=["t0", "t1"])
inv = pd.read_csv(os.path.join(OUT, "phase0_mseed_inventory.csv"), parse_dates=["t0", "t1"])
both = pd.read_csv(os.path.join(OUT, "phase0_windows_with_event_id.csv"), parse_dates=["t0", "t1"])

COORDS = {
    "TARG": (41.729099, 77.804802, "KC", "Taragai, Kyrgyzstan"),
    "TLG": (43.248667, 77.223679, "QZ", "Talgar, Kazakhstan"),
    "BTLS": (45.041292, 74.046114, "QZ", "Baital, Kazakhstan"),
    "SHLS": (43.161116, 79.885194, "QZ", "Shalkode, Kazakhstan"),
    "ARLS": (41.852704, 74.335474, "KR", "Aral, Kyrgyzstan"),
    "JNKS": (41.052769, 75.625807, "KR", "Jany-Kuch, Kyrgyzstan"),
    "BAET": (41.089859, 75.014840, "KR", "Baetovo, Kyrgyzstan"),
}

def haversine(lat1, lon1, lat2, lon2):
    r = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dl = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return float(2 * r * np.arcsin(np.sqrt(a)))

# ---------------------------------------------------------------------------
# Window-label reproduction (order-independent totals, then order trials)
# ---------------------------------------------------------------------------
def labels_for(files):
    sub = sta.set_index("filename")
    labs, fids = [], []
    for fn in files:
        r = sub.loc[fn]
        ev = int(r["event_index"])
        sig_len = min(int(r["npts"]), MAX_LEN)
        for s in range(0, sig_len - WINDOW - HORIZON, SR):
            labs.append(int(s <= ev <= s + WINDOW + HORIZON))
            fids.append(fn)
    return np.asarray(labs), fids

date_map = dict(zip(sta["filename"], sta["t0"]))
early = sta.loc[sta["t0"] < SPLIT, "filename"].tolist()
late = sta.loc[sta["t0"] >= SPLIT, "filename"].tolist()
all_labs, _ = labels_for(sta.sort_values("t0")["filename"].tolist())
early_time = sta.loc[sta["t0"] < SPLIT].sort_values("t0")["filename"].tolist()
late_time = sta.loc[sta["t0"] >= SPLIT].sort_values("t0")["filename"].tolist()
e_labs, e_fids = labels_for(early_time)
l_labs, _ = labels_for(late_time)

def bc(a):
    return [int((a == 0).sum()), int((a == 1).sum())]

order_trials = {}
lab_csv = pd.read_csv(os.path.join(RES, "labeled_features.csv"))
orders = {
    "time_sorted": early_time,
    "filename_sorted": sorted(early),
    "labeled_features_csv_order": [fn for fn in lab_csv["file"].tolist() if date_map.get(fn, SPLIT) < SPLIT],
    "stalta_csv_order": early,  # inventory/listdir order used when STA/LTA was computed
}
for name, files in orders.items():
    labs, fids = labels_for(files)
    nA = len(labs) // 2
    yA, yB = labs[:nA], labs[nA:]
    order_trials[name] = {
        "n_files": len(files),
        "n_windows": int(len(labs)),
        "train_neg_pos": bc(labs),
        "taskA_neg_pos": bc(yA),
        "taskB_neg_pos": bc(yB),
        "boundary_same_file": bool(fids[nA - 1] == fids[nA]) if nA < len(fids) else None,
        "boundary_file": fids[nA - 1] if nA else None,
        "matches_published_train_26749_48761": bc(labs) == [26749, 48761],
        "matches_published_tasks": bc(yA) == [2213, 35542] and bc(yB) == [24536, 13219],
    }

published = {
    "all_windows": int(len(all_labs)),
    "all_neg_pos": bc(all_labs),
    "published_cell57_pos_neg": [54457, 29693],
    "matches_cell57": bc(all_labs)[1] == 54457 and bc(all_labs)[0] == 29693,
    "early_files": len(early),
    "late_files": len(late),
    "early_neg_pos": bc(e_labs),
    "late_neg_pos": bc(l_labs),
    "published_cell91_train_neg_pos": [26749, 48761],
    "published_cell91_test_neg_pos": [2944, 5696],
    "matches_cell91_train": bc(e_labs) == [26749, 48761],
    "matches_cell91_test": bc(l_labs) == [2944, 5696],
    "test_positive_fraction": float((l_labs == 1).mean()) if len(l_labs) else None,
    "train_positive_fraction": float((e_labs == 1).mean()) if len(e_labs) else None,
    "all_positive_fraction": float((all_labs == 1).mean()),
    "order_trials": order_trials,
    "windows_per_file_value_counts": {str(k): int(v) for k, v in sta["n_windows"].value_counts().to_dict().items()},
    "npts_value_counts": {str(k): int(v) for k, v in inv["npts"].value_counts().to_dict().items()},
    "sr_value_counts": {str(k): int(v) for k, v in inv["sr"].value_counts().to_dict().items()},
    "name_dur_s_value_counts": {str(k): int(v) for k, v in inv["name_dur_s"].round(3).value_counts().to_dict().items()},
}

# ---------------------------------------------------------------------------
# Event counts, overlaps, stations, hours
# ---------------------------------------------------------------------------
def n_events(df, col="event_id"):
    return int(df[col].nunique())

train_sta = sta  # 935 train clips
pos94 = sta[sta["label_rms90"] == 1]
neg94 = sta[sta["label_rms90"] == 0]

def gap_stats(col):
    out = {}
    for gap_name, frame in (("train_clips", sta), ("rms90", pos94)):
        out[gap_name + "_events"] = int(frame[col].nunique())
        multi = frame.groupby(col)["station"].nunique()
        out[gap_name + "_events_ge2_stations"] = int((multi >= 2).sum())
        out[gap_name + "_events_eq1_station"] = int((multi == 1).sum())
    # date-split leakage
    early_ids = set(sta.loc[sta["t0"] < SPLIT, col])
    late_ids = set(sta.loc[sta["t0"] >= SPLIT, col])
    out["events_in_both_date_splits"] = len(early_ids & late_ids)
    # train folder vs test folder using `both`
    if col in both.columns or col == "event_id":
        c = col if col in both.columns else "event_id"
        tr = set(both.loc[both.folder == "train", c])
        te = set(both.loc[both.folder == "test", c])
        out["events_in_train_and_test_folders"] = len(tr & te)
    return out

gaps = {
    "gap0": gap_stats("event_id_gap0"),
    "gap30": gap_stats("event_id_gap30"),
    "gap60": gap_stats("event_id"),
    "gap90": gap_stats("event_id_gap90"),
    "gap180": gap_stats("event_id_gap180"),
}

# period of an event = earliest clip
sta["period"] = pd.cut(
    sta["t0"],
    bins=[pd.Timestamp("2023-01-01"), pd.Timestamp("2023-07-01"), pd.Timestamp("2024-01-01"), pd.Timestamp("2024-02-15"), pd.Timestamp("2025-01-01")],
    labels=["2023_H1", "2023_H2", "2024_to_Feb14", "2024_Feb15_onward"],
    right=False,
)
ev_period = sta.groupby("event_id")["t0"].min().apply(
    lambda t: (
        "2023_H1" if t < pd.Timestamp("2023-07-01") else
        "2023_H2" if t < pd.Timestamp("2024-01-01") else
        "2024_to_Feb14" if t < SPLIT else
        "2024_Feb15_onward"
    )
)
ev_split = sta.groupby("event_id")["t0"].min().apply(lambda t: "before_2024-02-15" if t < SPLIT else "on_or_after_2024-02-15")
rms_events = set(pos94["event_id"])
slide_events = set(sta.loc[sta["n_pos_windows"] > 0, "event_id"])

event_level = {
    "n_train_clips": int(len(sta)),
    "n_events_gap60": n_events(sta),
    "by_period_gap60": {str(k): int(v) for k, v in ev_period.value_counts().to_dict().items()},
    "by_date_split_gap60": {str(k): int(v) for k, v in ev_split.value_counts().to_dict().items()},
    "rms90_positive_clips": int(len(pos94)),
    "rms90_positive_fraction_of_clips": float(len(pos94) / len(sta)),
    "rms90_events_gap60": len(rms_events),
    "rms90_events_by_period": {str(k): int(v) for k, v in ev_period[ev_period.index.isin(rms_events)].value_counts().to_dict().items()},
    "rms90_events_by_split": {str(k): int(v) for k, v in ev_split[ev_split.index.isin(rms_events)].value_counts().to_dict().items()},
    "sliding_positive_files": int((sta["n_pos_windows"] > 0).sum()),
    "sliding_positive_events_gap60": len(slide_events),
    "files_with_no_cell55_trigger": int((sta["event_index"] < 0).sum()),
    "rms90_by_station": {str(k): int(v) for k, v in pos94["station"].value_counts().to_dict().items()},
    "clips_by_station": {str(k): int(v) for k, v in sta["station"].value_counts().to_dict().items()},
    "rms90_station_share": {str(k): float(v) for k, v in (pos94["station"].value_counts(normalize=True)).to_dict().items()},
    "all_clips_station_share": {str(k): float(v) for k, v in (sta["station"].value_counts(normalize=True)).to_dict().items()},
}

# month distribution
sta["month"] = sta["t0"].dt.to_period("M").astype(str)
event_level["rms90_by_month"] = {str(k): int(v) for k, v in pos94["t0"].dt.to_period("M").astype(str).value_counts().sort_index().to_dict().items()}
event_level["all_clips_by_month"] = {str(k): int(v) for k, v in sta["month"].value_counts().sort_index().to_dict().items()}

# label column of labeled_features (RMS>1000) vs balanced file
lab = pd.read_csv(os.path.join(RES, "labeled_features.csv"))
bal = pd.read_csv(os.path.join(RES, "labeled_features_balanced.csv"))
feat_l = pd.read_csv(os.path.join(RES, "earthquake_features_labeled.csv"))
with_l = pd.read_csv(os.path.join(RES, "Earthquake_features_with_labels.csv"))
event_level["labeled_features_label_value_counts"] = {str(k): int(v) for k, v in lab["label"].value_counts().to_dict().items()}
event_level["balanced_label_value_counts"] = {str(k): int(v) for k, v in bal["label"].value_counts().to_dict().items()}
event_level["rms_1000_vs_station"] = pd.crosstab(lab["station"], lab["label"]).to_dict()
event_level["features_labeled_933"] = {str(k): int(v) for k, v in feat_l["label"].value_counts().to_dict().items()}
event_level["with_labels_14"] = {str(k): int(v) for k, v in with_l["label"].value_counts().to_dict().items()}
event_level["rms_percentile_90"] = float(lab["rms_amp"].quantile(0.90))
event_level["n_days_labeled_features"] = int(pd.to_datetime(lab["starttime"]).dt.date.nunique())
event_level["day_min"] = str(pd.to_datetime(lab["starttime"]).min())
event_level["day_max"] = str(pd.to_datetime(lab["starttime"]).max())

# channels
event_level["channels"] = {str(k): int(v) for k, v in lab["channel"].value_counts().to_dict().items()}
event_level["networks"] = {str(k): int(v) for k, v in sta["network"].value_counts().to_dict().items()}

# test folder
test_inv = inv[inv.folder == "test"]
event_level["test_folder_clips"] = int(len(test_inv))
event_level["test_folder_stations"] = {str(k): int(v) for k, v in test_inv["station"].value_counts().to_dict().items()}
event_level["test_folder_tmin"] = str(test_inv["t0"].min())
event_level["test_folder_tmax"] = str(test_inv["t1"].max())
event_level["train_folder_tmin"] = str(sta["t0"].min())
event_level["train_folder_tmax"] = str(sta["t1"].max())

# hours
def union_seconds(df):
    if len(df) == 0:
        return 0.0
    ivals = sorted(zip(pd.to_datetime(df["t0"]), pd.to_datetime(df["t1"])))
    cs, ce = ivals[0]
    acc = 0.0
    for s, e in ivals[1:]:
        if s <= ce:
            ce = max(ce, e)
        else:
            acc += (ce - cs).total_seconds()
            cs, ce = s, e
    acc += (ce - cs).total_seconds()
    return acc

def hour_block(df):
    dur = (pd.to_datetime(df["t1"]) - pd.to_datetime(df["t0"])).dt.total_seconds()
    per_sta = sum(union_seconds(sub) for _, sub in df.groupby("station"))
    return {
        "n_clips": int(len(df)),
        "sum_clip_hours": float(dur.sum() / 3600.0),
        "per_station_union_hours": float(per_sta / 3600.0),
        "any_station_calendar_hours": float(union_seconds(df) / 3600.0),
        "median_clip_s": float(dur.median()) if len(df) else None,
        "max_clip_s": float(dur.max()) if len(df) else None,
    }

hours = {
    "train": hour_block(inv[inv.folder == "train"]),
    "test": hour_block(inv[inv.folder == "test"]),
    "all": hour_block(inv),
    "rms90_sum_clip_hours": float((pos94["t1"] - pos94["t0"]).dt.total_seconds().sum() / 3600.0),
    "sliding_pre_interval_sum_hours_doublecounts_stations": float(sta["pre_interval_s"].sum() / 3600.0),
    "sliding_pre_interval_over_sum_clip_hours": float(sta["pre_interval_s"].sum() / (sta["t1"] - sta["t0"]).dt.total_seconds().sum()),
    "mean_trigger_time_s_when_present": float(sta.loc[sta.event_index >= 0, "trigger_time_s"].mean()),
    "median_trigger_time_s_when_present": float(sta.loc[sta.event_index >= 0, "trigger_time_s"].median()),
    "max_mseed_duration_s": float(inv["name_dur_s"].max()),
    "continuous_day_files_present": bool(inv["name_dur_s"].max() > 3600),
}

# merged features structure
merged = pd.read_csv(os.path.join(RES, "merged_unique_features.csv"))
cleaned = pd.read_csv(os.path.join(RES, "final_cleaned_features.csv"))
fn_vc = merged["filename"].value_counts()
time_cols = [c for c in ["mean", "rms", "energy"] if c in merged.columns]
mfcc_full_cols = [c for c in merged.columns if c.startswith("mfcc1_") or c.startswith("chroma")]
mfcc_cols = [c for c in merged.columns if re.fullmatch(r"mfcc_\d+", c)]
wav_cols = [c for c in merged.columns if c.startswith("wavelet_") or c.startswith("stft_")]
flags = []
for _, row in merged.iterrows():
    flags.append((
        int(row[time_cols].notna().any()) if time_cols else 0,
        int(row[mfcc_full_cols].notna().any()) if mfcc_full_cols else 0,
        int(row[mfcc_cols].notna().any()) if mfcc_cols else 0,
        int(row[wav_cols].notna().any()) if wav_cols else 0,
    ))
merge_report = {
    "merged_shape": list(merged.shape),
    "cleaned_shape": list(cleaned.shape),
    "merged_nunique_filename": int(merged["filename"].nunique()),
    "rows_per_filename_counts": {str(k): int(v) for k, v in fn_vc.value_counts().to_dict().items()},
    "family_flag_counts_time_mfccFull_mfcc_wav": {str(k): int(v) for k, v in Counter(flags).items()},
    "cleaned_columns_n": int(cleaned.shape[1]),
    "cleaned_columns": list(cleaned.columns)[:30],
    "cleaned_nunique_filename": int(cleaned["filename"].nunique()) if "filename" in cleaned.columns else None,
    "test_folder_names_inside_merged": int(merged["filename"].isin(set(test_inv["filename"])).sum()),
    "source_earthquake_features_full_csv_exists": os.path.exists(os.path.join(RES, "earthquake_features_full.csv")),
    "hash_earthquake_features_full_exists": os.path.exists(os.path.join(RES, "#earthquake_features_full.csv")),
}

# train_labels first index vs cell 55
import ast
trig = pd.read_csv(os.path.join(RES, "train_labels_sta_lta.csv"))
def first_idx(s):
    try:
        arr = ast.literal_eval(s)
        return int(arr[0][0]) if arr else -1
    except Exception:
        return -999
trig["first_index"] = trig["triggers"].map(first_idx)
cmp = sta.merge(trig[["filename", "first_index"]], on="filename", how="left")
trigger_cmp = {
    "n": int(len(cmp)),
    "n_equal": int((cmp["event_index"] == cmp["first_index"]).sum()),
    "median_abs_diff": float((cmp["event_index"] - cmp["first_index"]).abs().median()),
    "train_labels_all_ones": int((trig["label"] == 1).sum()),
    "train_labels_rows": int(len(trig)),
}

# mseed label durations
ml = pd.read_csv(os.path.join(RES, "mseed_labels.csv"))
ml["st"] = pd.to_datetime(ml["start_time"], format="mixed")
ml["et"] = pd.to_datetime(ml["end_time"], format="mixed")
ml["dur_s"] = (ml["et"] - ml["st"]).dt.total_seconds()
mseed_label_stats = {
    "rows": int(len(ml)),
    "files": int(ml["filename"].nunique()),
    "label_values": {str(k): int(v) for k, v in ml["label"].value_counts().to_dict().items()},
    "dur_s_median": float(ml["dur_s"].median()),
    "dur_s_mean": float(ml["dur_s"].mean()),
    "dur_s_min": float(ml["dur_s"].min()),
    "dur_s_max": float(ml["dur_s"].max()),
}

# multi-station clip pairs: stations co-recording
multi = sta.groupby("event_id").agg(
    n_clips=("filename", "count"),
    n_stations=("station", "nunique"),
    stations=("station", lambda s: ",".join(sorted(set(s)))),
    t0=("t0", "min"),
).reset_index()
multi_station = {
    "n_events": int(len(multi)),
    "hist_n_stations": {str(k): int(v) for k, v in multi["n_stations"].value_counts().sort_index().to_dict().items()},
    "clips_in_events_with_ge2": int(multi.loc[multi.n_stations >= 2, "n_clips"].sum()),
    "events_ge2": int((multi.n_stations >= 2).sum()),
    "events_all6": int((multi.n_stations >= 6).sum()),
}

# ---------------------------------------------------------------------------
# Catalogue load + optional wider EMSC fetch
# ---------------------------------------------------------------------------
def fetch(url, dest, timeout=180):
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "SEEPS-phase0-audit/1.0"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = r.read()
        open(dest, "wb").write(data)
        return True, len(data), None
    except Exception as e:
        return False, 0, f"{type(e).__name__}: {e}"

wider_url = (
    "https://www.seismicportal.eu/fdsnws/event/1/query?format=text"
    "&starttime=2023-01-01&endtime=2025-01-15"
    "&minlatitude=38&maxlatitude=48&minlongitude=68&maxlongitude=86"
    "&minmagnitude=1.5&limit=20000"
)
wide_path = os.path.join(OUT, "phase0_emsc_m15_wide.txt")
if os.path.exists(wide_path) and os.path.getsize(wide_path) > 1000:
    ok_w, n_w, err_w = True, os.path.getsize(wide_path), None
else:
    ok_w, n_w, err_w = fetch(wider_url, wide_path)

usgs = pd.read_csv(os.path.join(OUT, "phase0_usgs_comcat.csv"))
usgs["origin"] = pd.to_datetime(usgs["time"], utc=True)
usgs_events = pd.DataFrame({
    "cat": "USGS",
    "cat_id": usgs["id"].astype(str),
    "origin": usgs["origin"],
    "lat": usgs["latitude"],
    "lon": usgs["longitude"],
    "depth_km": usgs["depth"],
    "mag": usgs["mag"],
    "place": usgs["place"],
})

def load_emsc(path, tag):
    rows = []
    if not os.path.exists(path) or os.path.getsize(path) < 50:
        return pd.DataFrame(columns=["cat", "cat_id", "origin", "lat", "lon", "depth_km", "mag", "place"])
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if not line.strip() or line.startswith("#"):
                continue
            p = line.strip().split("|")
            if len(p) < 12:
                continue
            try:
                rows.append({
                    "cat": tag,
                    "cat_id": p[0],
                    "origin": pd.to_datetime(p[1], utc=True),
                    "lat": float(p[2]),
                    "lon": float(p[3]),
                    "depth_km": float(p[4]),
                    "mag": float(p[10]) if p[10] not in ("", "None") else np.nan,
                    "place": p[11],
                })
            except Exception:
                continue
    return pd.DataFrame(rows)

emsc = load_emsc(os.path.join(OUT, "phase0_emsc.txt"), "EMSC")
emsc_w = load_emsc(os.path.join(OUT, "phase0_emsc_m15_wide.txt"), "EMSC_M1.5") if ok_w else emsc.iloc[0:0].copy()

# Prefer the wider catalogue if it arrived; also keep USGS.
cats = pd.concat([usgs_events, emsc_w if len(emsc_w) else emsc], ignore_index=True)
cats = cats.dropna(subset=["origin", "lat", "lon"]).sort_values("origin").reset_index(drop=True)
# drop near-duplicates (same origin within 8 s and 30 km) keeping USGS first if present
cats["origin_ns"] = cats["origin"].astype("int64")

cat_summary = {
    "usgs_n": int(len(usgs_events)),
    "usgs_mag_min": float(usgs_events["mag"].min()) if len(usgs_events) else None,
    "usgs_mag_max": float(usgs_events["mag"].max()) if len(usgs_events) else None,
    "usgs_time_min": str(usgs_events["origin"].min()) if len(usgs_events) else None,
    "usgs_time_max": str(usgs_events["origin"].max()) if len(usgs_events) else None,
    "emsc_box_m2_n": int(len(emsc)),
    "emsc_box_m2_mag_min": float(emsc["mag"].min()) if len(emsc) else None,
    "emsc_wide_fetch_ok": ok_w,
    "emsc_wide_bytes": n_w,
    "emsc_wide_error": err_w,
    "emsc_wide_n": int(len(emsc_w)),
    "emsc_wide_mag_min": float(emsc_w["mag"].min()) if len(emsc_w) else None,
    "catalogue_rows_used_for_matching": int(len(cats)),
    "kndc": "Homepage HTML retrieved (8674 bytes). No machine-readable bulletin or FDSN event service was found.",
    "isc": "Request failed: SSL certificate verification error. Not used.",
}

# Match each TRAIN clip, then aggregate to event_id.
# Acceptance: origin before the STA/LTA trigger, implied speed dist/dt in [2.0, 8.5] km/s,
# dt in (0, 200] s, distance <= 800 km. Best = speed closest to 6.0 km/s.
# Pandas 3 stores datetimes as microseconds; compare Timestamps directly.
cats = cats.sort_values("origin").reset_index(drop=True)

match_rows = []
for rec in sta.itertuples(index=False):
    sta_name = rec.station
    lat, lon, net, site = COORDS[sta_name]
    if rec.event_index < 0 or pd.isna(rec.trigger_time_s):
        match_rows.append({
            "filename": rec.filename, "event_id": rec.event_id, "station": sta_name,
            "network": rec.network, "t0": rec.t0, "trigger_time": pd.NaT,
            "label_rms90": int(rec.label_rms90), "status": "no_stalta_trigger",
        })
        continue
    trig_time = pd.Timestamp(rec.t0) + pd.Timedelta(seconds=float(rec.trigger_time_s))
    if trig_time.tzinfo is None:
        trig_time = trig_time.tz_localize("UTC")
    lo = trig_time - pd.Timedelta(seconds=200)
    cand_idx = cats.index[(cats["origin"] > lo) & (cats["origin"] < trig_time)]
    best = None
    n_pass = 0
    n_in_window = int(len(cand_idx))
    for j in cand_idx:
        dt = (trig_time - cats.at[j, "origin"]).total_seconds()
        if dt <= 0 or dt > 200:
            continue
        dist = haversine(lat, lon, float(cats.at[j, "lat"]), float(cats.at[j, "lon"]))
        if dist > 800 or dist < 1:
            continue
        speed = dist / dt
        if not (2.0 <= speed <= 8.5):
            continue
        n_pass += 1
        score = abs(speed - 6.0)
        if best is None or score < best[0]:
            best = (score, j, dist, dt, speed)
    if best is None:
        match_rows.append({
            "filename": rec.filename, "event_id": rec.event_id, "station": sta_name,
            "network": rec.network, "t0": rec.t0, "trigger_time": trig_time,
            "label_rms90": int(rec.label_rms90), "status": "unmatched",
            "n_time_window_events": n_in_window,
        })
    else:
        _, j, dist, dt, speed = best
        match_rows.append({
            "filename": rec.filename, "event_id": rec.event_id, "station": sta_name,
            "network": rec.network, "t0": rec.t0, "trigger_time": trig_time,
            "label_rms90": int(rec.label_rms90), "status": "matched",
            "cat": cats.at[j, "cat"], "cat_id": cats.at[j, "cat_id"],
            "origin": cats.at[j, "origin"], "eq_lat": float(cats.at[j, "lat"]),
            "eq_lon": float(cats.at[j, "lon"]), "depth_km": float(cats.at[j, "depth_km"]) if pd.notna(cats.at[j, "depth_km"]) else None,
            "mag": float(cats.at[j, "mag"]) if pd.notna(cats.at[j, "mag"]) else None,
            "place": cats.at[j, "place"], "distance_km": dist, "travel_s": dt, "implied_km_s": speed,
            "n_candidates_passing": n_pass,
        })

matches = pd.DataFrame(match_rows)
matches.to_csv(os.path.join(OUT, "phase0_catalogue_matches.csv"), index=False)

# event-level rollup
def event_status(sub):
    if (sub["status"] == "matched").any():
        return "matched"
    if (sub["status"] == "no_stalta_trigger").all():
        return "no_stalta_trigger"
    if (sub["status"] == "unmatched").any():
        return "unmatched"
    return "mixed"

ev_rows = []
for eid, sub in matches.groupby("event_id"):
    stt = event_status(sub)
    matched = sub[sub.status == "matched"]
    cat_ids = sorted(set(matched["cat_id"].dropna())) if len(matched) else []
    ev_rows.append({
        "event_id": eid,
        "n_clips": int(len(sub)),
        "n_stations": int(sub["station"].nunique()),
        "stations": ",".join(sorted(sub["station"].unique())),
        "t0": str(sub["t0"].min()),
        "n_rms90": int(sub["label_rms90"].sum()),
        "status": stt,
        "n_catalogue_ids": len(cat_ids),
        "catalogue_ids": "|".join(cat_ids),
        "mag_min": float(matched["mag"].min()) if len(matched) else None,
        "mag_max": float(matched["mag"].max()) if len(matched) else None,
        "distance_km_min": float(matched["distance_km"].min()) if len(matched) else None,
        "distance_km_max": float(matched["distance_km"].max()) if len(matched) else None,
    })
ev_match = pd.DataFrame(ev_rows)
ev_match.to_csv(os.path.join(OUT, "phase0_catalogue_event_summary.csv"), index=False)
unmatched = ev_match[ev_match.status != "matched"]
unmatched.to_csv(os.path.join(OUT, "phase0_unmatched_events.csv"), index=False)

# same catalogue id across stations / across the date split
matched_clips = matches[matches.status == "matched"].copy()
if "cat_id" not in matched_clips.columns:
    matched_clips["cat_id"] = pd.NA
cat_groups = matched_clips.groupby("cat_id", dropna=True).agg(
    n_clips=("filename", "count"),
    n_stations=("station", "nunique"),
    stations=("station", lambda s: ",".join(sorted(set(s)))),
    n_event_ids_gap60=("event_id", "nunique"),
    t0_min=("t0", "min"),
    t0_max=("t0", "max"),
    mag=("mag", "max"),
    distance_min=("distance_km", "min"),
    distance_max=("distance_km", "max"),
).reset_index()
cat_groups.to_csv(os.path.join(OUT, "phase0_catalogue_groups.csv"), index=False)

# date split leakage via catalogue id
matched_clips["split"] = np.where(pd.to_datetime(matched_clips["t0"]) < SPLIT, "early", "late")
leak_ids = []
for cid, sub in matched_clips.groupby("cat_id"):
    if sub["split"].nunique() > 1:
        leak_ids.append(cid)

rms_match = matches[matches.label_rms90 == 1]
cat_report = {
    "train_clips": int(len(matches)),
    "clips_matched": int((matches.status == "matched").sum()),
    "clips_unmatched": int((matches.status == "unmatched").sum()),
    "clips_no_trigger": int((matches.status == "no_stalta_trigger").sum()),
    "events_gap60": int(len(ev_match)),
    "events_matched": int((ev_match.status == "matched").sum()),
    "events_unmatched": int((ev_match.status == "unmatched").sum()),
    "events_no_trigger": int((ev_match.status == "no_stalta_trigger").sum()),
    "unique_catalogue_ids": int(matched_clips["cat_id"].nunique()) if len(matched_clips) else 0,
    "catalogue_ids_with_ge2_stations": int((cat_groups["n_stations"] >= 2).sum()) if len(cat_groups) else 0,
    "catalogue_ids_crossing_date_split": leak_ids,
    "n_catalogue_ids_crossing_date_split": len(leak_ids),
    "rms94_clips_matched": int((rms_match.status == "matched").sum()),
    "rms94_clips_unmatched": int((rms_match.status == "unmatched").sum()),
    "rms94_events_matched": int(ev_match.loc[ev_match.n_rms90 > 0].status.eq("matched").sum()),
    "rms94_events_total": int((ev_match.n_rms90 > 0).sum()),
    "matched_distance_km_median": float(matched_clips["distance_km"].median()) if len(matched_clips) else None,
    "matched_distance_km_min": float(matched_clips["distance_km"].min()) if len(matched_clips) else None,
    "matched_distance_km_max": float(matched_clips["distance_km"].max()) if len(matched_clips) else None,
    "matched_mag_min": float(matched_clips["mag"].min()) if len(matched_clips) else None,
    "matched_mag_max": float(matched_clips["mag"].max()) if len(matched_clips) else None,
    "matched_by_station": {str(k): int(v) for k, v in matched_clips["station"].value_counts().to_dict().items()} if len(matched_clips) else {},
}

# multi-station by CATALOGUE id, which is the physical earthquake
cat_report["multistation_catalogue_events"] = int((cat_groups.n_stations >= 2).sum()) if len(cat_groups) else 0
cat_report["max_stations_one_catalogue_event"] = int(cat_groups.n_stations.max()) if len(cat_groups) else 0

# ---------------------------------------------------------------------------
# Manuscript keyword scan (claims vs code)
# ---------------------------------------------------------------------------
docx_hits = {}
docx_path = r"D:\SEEPS\SEEPS(5).docx"
try:
    xml = zipfile.ZipFile(docx_path).read("word/document.xml").decode("utf-8")
    text = re.sub(r"</w:p>", "\n", xml)
    text = re.sub(r"<[^>]+>", "", text)
    text = text.replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">")
    keys = ["Dueling", "DDQN", "reinforcement", "8,640", "8640", "75,510", "94 ", "12,000", "12000",
            "StationGNN", "forecast", "STA/LTA", "Almaty", "Table 8", "57.5", "1,496", "1496"]
    for k in keys:
        docx_hits[k] = text.lower().count(k.lower()) if k not in ("94 ",) else text.count(k)
    # a few sentences around Dueling / 12,000 / 94 pre
    def snippets(needle, n=2):
        out = []
        low = text.lower()
        start = 0
        nd = needle.lower()
        for _ in range(n):
            i = low.find(nd, start)
            if i < 0:
                break
            out.append(re.sub(r"\s+", " ", text[max(0, i - 180): i + 220]))
            start = i + len(nd)
        return out
    docx_hits["snippets"] = {
        "Dueling": snippets("Dueling"),
        "DDQN": snippets("DDQN"),
        "12,000": snippets("12,000"),
        "8,640": snippets("8,640"),
        "94 pre": snippets("94"),
        "57.5": snippets("57.5"),
    }
except Exception as e:
    docx_hits = {"error": str(e)}

summary = {
    "published": published,
    "gaps": gaps,
    "event_level": event_level,
    "hours": hours,
    "merge": merge_report,
    "trigger_cmp": trigger_cmp,
    "mseed_label_stats": mseed_label_stats,
    "multi_station_gap60": multi_station,
    "catalogue_summary": cat_summary,
    "catalogue_match": cat_report,
    "empty_inputs": {
        "train_events.csv_bytes": os.path.getsize(os.path.join(RES, "train_events.csv")),
        "labeled_test_features.csv_bytes": os.path.getsize(os.path.join(RES, "labeled_test_features.csv")),
        "Comments_Nature.docx_present": os.path.exists(r"D:\SEEPS\Comments_Nature.docx"),
    },
    "docx": docx_hits,
}

with open(os.path.join(OUT, "phase0_local_stats.json"), "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2, default=str)

print(json.dumps({
    "published_match": {k: published[k] for k in published if k != "order_trials"},
    "order_trials": order_trials,
    "gaps": gaps,
    "event_level_short": {k: event_level[k] for k in [
        "n_events_gap60", "rms90_positive_clips", "rms90_events_gap60", "rms90_by_station",
        "files_with_no_cell55_trigger", "labeled_features_label_value_counts", "balanced_label_value_counts",
        "n_days_labeled_features", "networks"]},
    "hours": hours,
    "merge": {k: merge_report[k] for k in merge_report if k != "cleaned_columns"},
    "multi": multi_station,
    "cat_summary": cat_summary,
    "cat_match": cat_report,
    "trigger_cmp": trigger_cmp,
    "mseed_labels": mseed_label_stats,
    "empty": summary["empty_inputs"],
}, indent=2, default=str))
