"""Export v14 supplementary tables and the multi-region text fixes.

Reads committed results in this worktree. Reads the multi-region cache
meta only if the score index does not align with multiregion_windows.csv.
Writes only under results_v14. Does not train a model.
"""
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from sklearn.metrics import roc_auc_score

ROOT = Path(r"D:\SEEPS_v14")
RES = ROOT / "results"
OUT = ROOT / "results_v14"
SCORES = RES / "multiregion_scores"
META_CANDIDATES = [
    RES / "multiregion_windows.csv",
    Path(r"D:\SEEPS\continuous\multiregion_cache\meta.csv"),
]
SEED = 0
N_BOOT = 200
USED = []


def log(msg):
    print(msg, flush=True)


def add_num(value, source, key, row=""):
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return
    if isinstance(value, (bool, np.bool_)):
        return
    try:
        num = float(value)
    except (TypeError, ValueError):
        return
    USED.append({"number": num, "source_file": source, "key": key, "row": row})


def auc(y, s):
    y = np.asarray(y)
    s = np.asarray(s, dtype=float)
    if len(y) < 2 or len(np.unique(y)) < 2 or not np.isfinite(s).all():
        return None
    return float(roc_auc_score(y, s))


def boot_delta(y, a, b, groups, n=N_BOOT, seed=SEED):
    point_a, point_b = auc(y, a), auc(y, b)
    point = None if point_a is None or point_b is None else float(point_a - point_b)
    uniq = np.unique(groups)
    idx = {g: np.flatnonzero(groups == g) for g in uniq}
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n):
        chosen = rng.choice(uniq, size=len(uniq), replace=True)
        take = np.concatenate([idx[g] for g in chosen])
        da, db = auc(y[take], a[take]), auc(y[take], b[take])
        if da is None or db is None:
            continue
        draws.append(da - db)
    draws = np.asarray(draws, dtype=float)
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return point, float(lo), float(hi), point_a, point_b


def load_mean(region, experiment, model, g):
    cols, te0 = [], None
    for path in sorted(SCORES.glob(f"{region}__{experiment}__{model}__g{g}__s*.npz")):
        blob = np.load(path)
        if te0 is None:
            te0 = blob["te"]
        elif not np.array_equal(blob["te"], te0):
            raise RuntimeError(f"index mismatch {path}")
        cols.append(np.asarray(blob["te_s"], dtype=float))
    if not cols:
        return None
    return te0, np.vstack(cols).mean(axis=0)


def score_frame():
    for path in META_CANDIDATES:
        if not path.exists():
            continue
        meta = pd.read_csv(path)
        if "region" not in meta.columns or "label" not in meta.columns:
            continue
        loaded = load_mean("northern_chile", "within", "M1", 10)
        if loaded is None:
            continue
        te, score = loaded
        if np.max(te) >= len(meta):
            continue
        y = meta.loc[te, "label"]
        if y.isna().any():
            continue
        got = auc(y.to_numpy(), score)
        if got is not None and abs(got - 0.5310545962410986) < 1e-5:
            log(f"Chile score index aligns with {path} (AUC {got})")
            return meta
        log(f"index in {path.name} gives AUC {got}, not the archived Chile M1")
    raise SystemExit("Chile score index did not align with a meta table; paired differences not recomputed")


def write_xlsx(df, path, sheet):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_excel(path, index=False, sheet_name=sheet)
    wb = load_workbook(path)
    ws = wb[sheet]
    fill = PatternFill("solid", fgColor="1F4E79")
    font = Font(color="FFFFFF", bold=True)
    for cell in ws[1]:
        cell.fill = fill
        cell.font = font
        cell.alignment = Alignment(wrap_text=True, vertical="center")
    ws.auto_filter.ref = ws.dimensions
    ws.freeze_panes = "A2"
    ws.row_dimensions[1].height = 30
    for col in ws.columns:
        letter = col[0].column_letter
        width = min(42, max(12, max(len(str(c.value)) if c.value is not None else 0 for c in col[:80]) + 2))
        ws.column_dimensions[letter].width = width
    wb.save(path)


def tokens(text):
    if pd.isna(text) or str(text).strip() == "":
        return []
    return [p for p in str(text).split("|") if p]


def build_s1():
    clusters = pd.read_csv(RES / "phase0_cluster_event_table.csv")
    spans = pd.read_csv(RES / "phase0_event_clusters_train.csv")
    windows = pd.read_csv(RES / "phase1e_window_meta.csv", usecols=["filename", "event_id", "positive", "clip_has_onset"])
    t2 = pd.read_csv(RES / "phase1e_t2_window_meta.csv", usecols=["filename", "event_id", "station", "t0", "positive", "clip_has_onset"])
    inv = pd.read_csv(RES / "phase0_mseed_inventory.csv", usecols=["folder", "filename", "t0", "t1"])

    def from_windows(df, cluster_col):
        onset = df.groupby("filename")["clip_has_onset"].max()
        files = df.groupby(cluster_col)["filename"].nunique()
        pos = df.groupby(cluster_col)["positive"].sum()
        nwin = df.groupby(cluster_col).size()
        with_onset = df.groupby(cluster_col)["filename"].apply(lambda s: int(onset.reindex(s.unique()).fillna(0).sum()))
        return files, with_onset, nwin, pos

    main_files, main_onset, main_nwin, main_pos = from_windows(windows, "event_id")
    rows = []
    span = spans.set_index("event_id")
    for rec in clusters.itertuples(index=False):
        cid = rec.cluster_id
        ids = tokens(rec.catalogue_ids)
        emsc = [i for i in ids if not i.startswith("us")]
        usgs = [i for i in ids if i.startswith("us")]
        other = [i for i in ids if i not in emsc and i not in usgs]
        if other:
            raise SystemExit(f"unclassified catalogue id in {cid}: {other}")
        t0 = span.loc[cid, "t0_min"] if cid in span.index else rec.t0
        t1 = span.loc[cid, "t1_max"] if cid in span.index else ""
        split = {"past": "train", "future": "test"}.get(rec.split, rec.split)
        rows.append({
            "cluster_id": cid,
            "set": "main",
            "split": split,
            "start_utc": t0,
            "end_utc": t1,
            "stations": rec.stations,
            "n_clips": int(main_files.get(cid, 0)),
            "n_clips_with_sta_lta_onset": int(main_onset.get(cid, 0)),
            "n_catalogue_events_touched": int(len(ids)),
            "emsc_event_ids": "|".join(emsc),
            "usgs_event_ids": "|".join(usgs),
            "min_distance_km": rec.distance_km_min,
            "max_distance_km": rec.distance_km_max,
            "n_windows": int(main_nwin.get(cid, 0)),
            "n_positive_windows": int(main_pos.get(cid, 0)),
        })
    inv_test = inv[inv.folder == "test"].drop_duplicates("filename").set_index("filename")
    sec_files, sec_onset, sec_nwin, sec_pos = from_windows(t2, "event_id")
    for cid, g in t2.groupby("event_id"):
        names = g.filename.unique()
        times0, times1 = [], []
        for name in names:
            if name in inv_test.index:
                times0.append(pd.Timestamp(inv_test.loc[name, "t0"]))
                times1.append(pd.Timestamp(inv_test.loc[name, "t1"]))
        stations = ",".join(sorted(g.station.unique()))
        rows.append({
            "cluster_id": cid,
            "set": "second",
            "split": "test",
            "start_utc": min(times0).isoformat() if times0 else "",
            "end_utc": max(times1).isoformat() if times1 else "",
            "stations": stations,
            "n_clips": int(sec_files.get(cid, 0)),
            "n_clips_with_sta_lta_onset": int(sec_onset.get(cid, 0)),
            "n_catalogue_events_touched": 0,
            "emsc_event_ids": "",
            "usgs_event_ids": "",
            "min_distance_km": np.nan,
            "max_distance_km": np.nan,
            "n_windows": int(sec_nwin.get(cid, 0)),
            "n_positive_windows": int(sec_pos.get(cid, 0)),
        })
    s1 = pd.DataFrame(rows).sort_values(["set", "cluster_id"]).reset_index(drop=True)
    main = s1[s1.set == "main"]
    second = s1[s1.set == "second"]
    checks = []

    def expect(name, got, target):
        ok = got == target
        checks.append((name, got, target, ok))
        log(f"S1 {name}: got {got} stated {target} {'PASS' if ok else 'FAIL'}")

    expect("rows", len(s1), 179)
    expect("main clusters", len(main), 144)
    expect("second clusters", len(second), 35)
    expect("main clips", int(main.n_clips.sum()), 935)
    expect("second clips", int(second.n_clips.sum()), 212)
    expect("main clusters touching an event", int((main.n_catalogue_events_touched > 0).sum()), 143)
    expect("main clusters touching exactly one", int((main.n_catalogue_events_touched == 1).sum()), 50)
    for col in ("n_clips", "n_clips_with_sta_lta_onset", "n_catalogue_events_touched", "min_distance_km", "max_distance_km", "n_windows", "n_positive_windows"):
        for i, rec in s1.iterrows():
            add_num(rec[col], "S1_clusters.csv", col, rec.cluster_id)
    return s1, checks


def build_s2():
    pairs = pd.read_csv(RES / "phase3b_pairs.csv")
    wins = pd.read_csv(RES / "phase3b_windows.csv", usecols=["pair_id", "kind", "event_id", "group_id", "split"])
    emsc = pd.read_csv(RES / "phase0_emsc_m15_wide.txt", sep="|")
    emsc = emsc.rename(columns={emsc.columns[0]: "event_id", "MagType": "magnitude_type"})
    mag_type = emsc.set_index("event_id")["magnitude_type"].to_dict()
    pos = wins[wins.kind.str.startswith("pos_g")]
    kept_ids = set(wins.loc[wins.kind == "pos_g10", "pair_id"])
    sub = pairs[pairs.pair_id.isin(kept_ids)].copy()
    counts = wins[wins.pair_id.isin(kept_ids)].groupby(["pair_id", "kind"]).size().unstack(fill_value=0)
    rows = []
    for rec in sub.itertuples(index=False):
        c = counts.loc[rec.pair_id] if rec.pair_id in counts.index else None
        def nkind(kind):
            if c is None or kind not in c.index:
                return 0
            return int(c[kind])
        per_g = {g: nkind(f"pos_g{g}") for g in (0, 10, 30, 60)}
        leads = [str(g) for g, n in per_g.items() if n > 0]
        day = sum(nkind(k) for k in ("neg_day_m2", "neg_day_m1", "neg_day_p1", "neg_day_p2"))
        rows.append({
            "event_id": rec.event_id,
            "origin_time_utc": rec.origin,
            "magnitude": rec.mag,
            "magnitude_type": mag_type.get(rec.event_id, ""),
            "depth_km": rec.depth_km,
            "latitude": rec.eq_lat,
            "longitude": rec.eq_lon,
            "station": rec.station,
            "epicentral_distance_km": rec.distance_km,
            "predicted_p_arrival_utc": rec.t_p,
            "phase_used": rec.phase,
            "group_id": rec.group_id,
            "split": rec.split,
            "window_length_s": 30,
            "lead_g_s": "|".join(leads),
            "n_positive_windows_per_g": "|".join(f"{g}:{per_g[g]}" for g in (0, 10, 30, 60)),
            "n_same_segment_negative_windows": nkind("neg_segment"),
            "n_day_offset_negative_windows": day,
            "excluded": "no",
            "exclusion_reason": "",
        })
    s2 = pd.DataFrame(rows)
    g10 = int(s2.n_positive_windows_per_g.str.extract(r"10:(\d+)")[0].astype(int).sum())
    by_split_events = s2.groupby("split").event_id.nunique().to_dict()
    by_split_groups = s2.groupby("split").group_id.nunique().to_dict()
    checks = []

    def expect(name, got, target):
        ok = got == target
        checks.append((name, got, target, ok))
        log(f"S2 {name}: got {got} stated {target} {'PASS' if ok else 'FAIL'}")

    expect("distinct events", int(s2.event_id.nunique()), 881)
    expect("positive windows at g=10", g10, 2212)
    expect("train events", int(by_split_events.get("train", 0)), 527)
    expect("validation events", int(by_split_events.get("validation", 0)), 181)
    expect("test events", int(by_split_events.get("test", 0)), 173)
    expect("train groups", int(by_split_groups.get("train", 0)), 430)
    expect("validation groups", int(by_split_groups.get("validation", 0)), 158)
    expect("test groups", int(by_split_groups.get("test", 0)), 165)
    missing_type = int((s2.magnitude_type == "").sum())
    log(f"S2 magnitude_type blank on {missing_type} rows")
    add_num(missing_type, "S2_event_station.csv", "n_blank_magnitude_type")
    for col in ("magnitude", "depth_km", "latitude", "longitude", "epicentral_distance_km", "window_length_s", "n_same_segment_negative_windows", "n_day_offset_negative_windows"):
        for rec in s2.itertuples(index=False):
            add_num(getattr(rec, col), "S2_event_station.csv", col, rec.event_id + ":" + rec.station)
    return s2, checks


def build_s3():
    pairs = pd.read_csv(RES / "phase3b_stalta_pairs.csv")
    pairs["mag_bin"] = np.where(pairs.mag >= 4, "M>=4", "M<4")
    d = pairs.distance_km.to_numpy()
    dist = np.full(len(pairs), "other", dtype=object)
    dist[d <= 400] = "200-400 km"
    dist[d <= 200] = "100-200 km"
    dist[d <= 100] = "<=100 km"
    pairs["dist_bin"] = dist
    hours_each = 50.0 / 60.0

    def summarise(df, mag_bin, dist_bin):
        hits = df[df.detected == 1]
        n = int(len(df))
        n_hits = int(len(hits))
        hours = n * hours_each
        trig = float(df.n_neg_triggers.fillna(0).sum())
        lag = hits.lag_s.dropna().to_numpy(dtype=float)
        return {
            "magnitude_bin": mag_bin,
            "distance_bin": dist_bin,
            "n_pairs_readable": n,
            "n_hits": n_hits,
            "hit_rate": n_hits / n if n else np.nan,
            "median_delay_s": float(np.median(lag)) if len(lag) else np.nan,
            "fraction_after_predicted_arrival": float(np.mean(lag > 0)) if len(lag) else np.nan,
            "false_triggers_per_hour": trig / hours if hours else np.nan,
        }

    rows = [summarise(pairs, "all", "all")]
    for mag in ("M<4", "M>=4"):
        for dist_bin in ("<=100 km", "100-200 km", "200-400 km"):
            rows.append(summarise(pairs[(pairs.mag_bin == mag) & (pairs.dist_bin == dist_bin)], mag, dist_bin))
    s3 = pd.DataFrame(rows)
    other = int((pairs.dist_bin == "other").sum())
    allrow = s3.iloc[0]
    checks = []

    def near(name, got, target, ndp):
        ok = got == target if ndp is None else round(float(got), ndp) == target
        checks.append((name, got, target, ok))
        log(f"S3 {name}: got {got} stated {target} {'PASS' if ok else 'FAIL'}")

    near("readable segments", int(allrow.n_pairs_readable), 3071, None)
    near("hits", int(allrow.n_hits), 1024, None)
    near("hit rate percent", float(allrow.hit_rate) * 100, 33.3, 1)
    near("median delay s", float(allrow.median_delay_s), 4.4, 1)
    near("false triggers per hour", float(allrow.false_triggers_per_hour), 6.13, 2)
    log(f"S3 pairs outside the three distance bins: {other}")
    add_num(other, "S3_stalta_bins.csv", "n_outside_distance_bins")
    for rec in s3.itertuples(index=False):
        label = f"{rec.magnitude_bin}|{rec.distance_bin}"
        for col in ("n_pairs_readable", "n_hits", "hit_rate", "median_delay_s", "fraction_after_predicted_arrival", "false_triggers_per_hour"):
            add_num(getattr(rec, col), "S3_stalta_bins.csv", col, label)
    return s3, checks


def chile_paired(meta):
    rows = []
    sub = meta[meta.region == "northern_chile"] if "region" in meta.columns else meta
    for g in (10, 30, 60):
        loaded = load_mean("northern_chile", "within", "M1", g)
        if loaded is None:
            raise SystemExit(f"missing Chile M1 scores at g={g}")
        te, score = loaded
        y = sub.loc[te, "label"].to_numpy()
        groups = sub.loc[te, "group_id"].to_numpy()
        for control in ("log_rms", "station_onehot"):
            ctrl = load_mean("northern_chile", "within", control, g)
            if ctrl is None or not np.array_equal(ctrl[0], te):
                raise SystemExit(f"missing or misaligned {control} at g={g}")
            delta, lo, hi, model_auc, control_auc = boot_delta(y, score, ctrl[1], groups)
            rows.append({
                "region": "northern_chile",
                "experiment": "within",
                "model": "M1",
                "g": g,
                "control": control,
                "model_auc": model_auc,
                "control_auc": control_auc,
                "delta": delta,
                "delta_p2.5": lo,
                "delta_p97.5": hi,
                "min_effect": bool(delta is not None and delta >= 0.03 and lo > 0),
                "seed": SEED,
                "n_boot": N_BOOT,
            })
            log(f"Chile M1 g={g} vs {control}: {delta:.4f} ({lo:.4f}–{hi:.4f})")
            for key in ("model_auc", "control_auc", "delta", "delta_p2.5", "delta_p97.5"):
                add_num(rows[-1][key], "chile_m1_paired.csv", key, f"g={g}|{control}")
    return pd.DataFrame(rows)


def compare_chile(fresh):
    extra = pd.read_csv(RES / "multiregion_chile_m1_extra_paired.csv")
    main = pd.read_csv(RES / "multiregion_paired.csv")
    main = main[(main.region == "northern_chile") & (main.experiment == "within") & (main.model == "M1")]
    notes = []
    for _, rec in fresh.iterrows():
        for label, src in (("extra", extra), ("paired", main)):
            hit = src[(src.g == rec.g) & (src.control == rec.control)]
            if len(hit) != 1:
                notes.append(f"g={int(rec.g)} {rec.control} missing from {label}")
                continue
            old = hit.iloc[0]
            for key in ("delta", "delta_p2.5", "delta_p97.5"):
                diff = float(rec[key] - old[key])
                if abs(diff) > 1e-9:
                    notes.append(f"g={int(rec.g)} {rec.control} {key} recomputed minus {label} = {diff:.6g}")
    if not notes:
        log("Chile recompute matches both archived tables wherever both exist PASS")
    else:
        for line in notes:
            log("Chile difference: " + line)
    return notes


def table_d(paired_override):
    transfer = pd.read_csv(RES / "multiregion_transfer.csv")
    paired = pd.read_csv(RES / "multiregion_paired.csv")
    paired["best_control"] = paired["best_control"].map(lambda v: str(v).strip() in {"True", "true", "1"})
    # Chile M1 within-region rows are not Table D. Table D is transfer.
    rows = []
    repeated = []
    for _, r in transfer.iterrows():
        add_num(r.auc, "multiregion_transfer.csv", f"{r.experiment}.{r.region}.{r.model}.auc", f"g={r.g}")
        if r.experiment == "pooled" and r.region != "all":
            rows.append({
                "Experiment": r.experiment, "Region": r.region, "Model": r.model,
                "AUC": r.auc, "AUC_lo": r["boot_p2.5"], "AUC_hi": r["boot_p97.5"],
                "Best_control": "", "Delta": np.nan, "Delta_lo": np.nan, "Delta_hi": np.nan, "Min_effect": False,
            })
            continue
        best = paired[(paired.experiment == r.experiment) & (paired.model == r.model) & (paired.g == 10) & (paired.best_control == True)]
        if r.experiment == "pooled":
            best = best[best.region == "all"]
        else:
            best = best[best.region == r.region]
        if len(best):
            b = best.iloc[0]
            rows.append({
                "Experiment": r.experiment, "Region": r.region, "Model": r.model,
                "AUC": r.auc, "AUC_lo": r["boot_p2.5"], "AUC_hi": r["boot_p97.5"],
                "Best_control": b.control, "Delta": b.delta, "Delta_lo": b["delta_p2.5"], "Delta_hi": b["delta_p97.5"],
                "Min_effect": bool(b.min_effect),
            })
        else:
            rows.append({
                "Experiment": r.experiment, "Region": r.region, "Model": r.model,
                "AUC": r.auc, "AUC_lo": r["boot_p2.5"], "AUC_hi": r["boot_p97.5"],
                "Best_control": "", "Delta": np.nan, "Delta_lo": np.nan, "Delta_hi": np.nan, "Min_effect": False,
            })
    table = pd.DataFrame(rows)
    all_deltas = {
        ("M1", round(0.0014604988269439, 6)),
        ("M2_tcn", round(-0.0060358299022893, 6)),
        ("M2_gbm", round(-0.0060150933850907, 6)),
    }
    pooled_regions = table[(table.Experiment == "pooled") & (table.Region != "all")]
    for rec in pooled_regions.itertuples(index=False):
        if pd.notna(rec.Delta):
            repeated.append(f"{rec.Region} {rec.Model} delta {rec.Delta}")
    ok = len(repeated) == 0
    log("Table D per-region pooled paired differences blank " + ("PASS" if ok else "FAIL " + "; ".join(repeated)))
    for rec in table.itertuples(index=False):
        label = f"{rec.Experiment}|{rec.Region}|{rec.Model}"
        for col in ("AUC", "AUC_lo", "AUC_hi", "Delta", "Delta_lo", "Delta_hi"):
            add_num(getattr(rec, col), "table_D_transfer.csv", col, label)
    return table, ok, all_deltas


def fmt(x, n=3):
    return f"{float(x):.{n}f}"


def fmt_ci(a, lo, hi):
    return f"{fmt(a)} ({fmt(lo)}–{fmt(hi)})"


def m2_sentence():
    refit = pd.read_json(RES / "multiregion_kz_refit_m2.json")
    bits = []
    max_diff = 0.0
    points = []
    for _, rec in refit.iterrows():
        d1 = abs(float(rec["archived_boot_p2.5"]) - float(rec["boot_p2.5"]))
        d2 = abs(float(rec["archived_boot_p97.5"]) - float(rec["boot_p97.5"]))
        max_diff = max(max_diff, d1, d2)
        points.append(round(float(rec.auc), 3))
        bits.append(
            f"{rec.model} point AUC {fmt(rec.auc)} (archived {fmt(rec.archived_auc)} "
            f"({fmt(rec['archived_boot_p2.5'])}–{fmt(rec['archived_boot_p97.5'])}); "
            f"refit interval {fmt(rec['boot_p2.5'])}–{fmt(rec['boot_p97.5'])}; "
            f"bound differences {d1:.6f} and {d2:.6f})"
        )
        for key in ("auc", "boot_p2.5", "boot_p97.5", "archived_auc", "archived_boot_p2.5", "archived_boot_p97.5"):
            add_num(rec[key], "multiregion_kz_refit_m2.json", f"{rec.model}.{key}")
    add_num(max_diff, "multiregion_kz_refit_m2.json", "max_abs_bound_difference")
    point_ok = points == [0.499, 0.504]
    bound_ok = max_diff <= 0.002 + 1e-15
    log(f"M2 point AUCs {points} stated [0.499, 0.504] {'PASS' if point_ok else 'FAIL'}")
    log(f"M2 interval bounds differ by at most 0.002: max {max_diff:.6f} {'PASS' if bound_ok else 'FAIL'}")
    sentence = (
        "The M2 point AUCs match (" + ", ".join(fmt(p) for p in points) + "). "
        + " ".join(bits) + ". "
        + (f"The largest absolute difference of an interval bound is {max_diff:.6f}. " if True else "")
    )
    if bound_ok:
        sentence += "The interval bounds differ by at most 0.002."
    else:
        sentence += "The interval bounds do not differ by at most 0.002."
    return sentence, point_ok, bound_ok


def chile_clause(fresh, gcurve):
    parts = ["Chile M1 at other leads, recomputed in one script (seed 0, 200 group-bootstrap draws):"]
    for g in (10, 30, 60):
        hit = gcurve[(gcurve.region == "northern_chile") & (gcurve.experiment == "within") & (gcurve.model == "M1") & (gcurve.g == g)]
        if len(hit) != 1:
            raise SystemExit(f"missing Chile M1 AUC at g={g}")
        r = hit.iloc[0]
        add_num(r.auc, "multiregion_g_curve.csv", f"northern_chile.M1.g{g}.auc")
        add_num(r["boot_p2.5"], "multiregion_g_curve.csv", f"northern_chile.M1.g{g}.lo")
        add_num(r["boot_p97.5"], "multiregion_g_curve.csv", f"northern_chile.M1.g{g}.hi")
        piece = f"g = {g} s AUC {fmt_ci(r.auc, r['boot_p2.5'], r['boot_p97.5'])}"
        for control in ("log_rms", "station_onehot"):
            d = fresh[(fresh.g == g) & (fresh.control == control)].iloc[0]
            role = "best control" if control == "log_rms" else "control"
            piece += (
                f"; vs {control} ({role}) {fmt_ci(d['delta'], d['delta_p2.5'], d['delta_p97.5'])}, "
                f"min_effect={bool(d['min_effect'])}"
            )
        parts.append(piece)
    return " ".join(parts) + "."


def write_section(fresh, m2_text):
    src = (RES / "paper_multiregion" / "section_multiregion.md").read_text(encoding="utf-8")
    gcurve = pd.read_csv(RES / "multiregion_g_curve.csv")
    clause = chile_clause(fresh, gcurve)
    old_start = "Chile M1 at other leads and transfer settings:"
    old_end = "zeroshot g = 10 s"
    i = src.find(old_start)
    j = src.find(old_end)
    if i < 0 or j < 0:
        raise SystemExit("Chile M1 clause not found in the section")
    src = src[:i] + clause + " " + src[j:]
    old_m2 = "The M2 point AUCs match (0.499, 0.504); interval bounds differ by at most 0.002. "
    # Drop the following two model sentences through "0.526). " so the script sentence replaces them.
    k = src.find(old_m2)
    if k < 0:
        raise SystemExit("M2 sentence not found")
    end = src.find("Leave-one-region-out", k)
    src = src[:k] + m2_text + " " + src[end:]
    if "positional baseline" in src.lower():
        src = src.replace("positional baselines", "time-of-day and day-of-week controls")
        src = src.replace("positional baseline", "time-of-day and day-of-week control")
    needed = [
        "time-of-day and day-of-week controls",
        "were not run for Chile or Anza",
        "untested hypothesis",
    ]
    for phrase in needed:
        if phrase not in src:
            raise SystemExit(f"section lost required phrase: {phrase}")
    if "positional" in src.lower():
        log("wording still contains positional FAIL")
        wording_ok = False
    else:
        log("wording: positional baselines renamed or absent; minute baselines stated as not run PASS")
        wording_ok = True
    (OUT / "section_multiregion.md").write_text(src, encoding="utf-8")
    return src, wording_ok


def write_pdf(md_text, table):
    tex_table = table.copy()
    for col in ("Delta", "Delta_lo", "Delta_hi"):
        tex_table[col] = tex_table[col].map(lambda v: "" if pd.isna(v) else f"{float(v):.4f}")
    for col in ("AUC", "AUC_lo", "AUC_hi"):
        tex_table[col] = tex_table[col].map(lambda v: f"{float(v):.4f}")
    body = []
    for line in md_text.splitlines():
        if line.startswith("# "):
            body.append("\\section*{" + latex_escape(line[2:]) + "}")
        elif line.startswith("## "):
            body.append("\\subsection*{" + latex_escape(line[3:]) + "}")
        elif line.strip() == "":
            body.append("")
        else:
            body.append(latex_escape(line))
            body.append("")
    lines = [
        "\\documentclass[11pt]{article}",
        "\\usepackage[margin=0.8in]{geometry}",
        "\\usepackage{booktabs}",
        "\\usepackage{longtable}",
        "\\begin{document}",
        *body,
        "\\subsection*{Table D}",
        tex_table.to_latex(index=False, escape=True, longtable=True),
        "\\end{document}",
    ]
    tex_path = OUT / "section_multiregion.tex"
    tex_path.write_text("\n".join(lines), encoding="utf-8")
    engine = shutil.which("pdflatex")
    if engine is None:
        log("pdflatex not on PATH; section_multiregion.tex written, pdf not compiled")
        return False
    proc = subprocess.run(
        [engine, "-interaction=nonstopmode", "-halt-on-error", tex_path.name],
        cwd=OUT, capture_output=True, text=True,
    )
    if proc.returncode != 0:
        log("pdflatex failed")
        (OUT / "section_multiregion_pdflatex.log").write_text(proc.stdout + "\n" + proc.stderr, encoding="utf-8")
        return False
    log(f"pdf written {(OUT / 'section_multiregion.pdf').exists()}")
    return True


def latex_escape(text):
    rep = {
        "\\": "\\textbackslash{}",
        "&": "\\&", "%": "\\%", "$": "\\$", "#": "\\#", "_": "\\_",
        "{": "\\{", "}": "\\}", "~": "\\textasciitilde{}", "^": "\\textasciicircum{}",
        "≥": "$\\geq$", "≤": "$\\leq$", "±": "$\\pm$",
        "–": "--", "—": "---", "−": "-",
        "“": "``", "”": "''", "’": "'", "‘": "`",
    }
    return "".join(rep.get(ch, ch) for ch in text)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    s1, c1 = build_s1()
    s2, c2 = build_s2()
    s3, c3 = build_s3()
    s1.to_csv(OUT / "S1_clusters.csv", index=False)
    s2.to_csv(OUT / "S2_event_station.csv", index=False)
    s3.to_csv(OUT / "S3_stalta_bins.csv", index=False)
    write_xlsx(s1, OUT / "S1_clusters.xlsx", "S1")
    write_xlsx(s2, OUT / "S2_event_station.xlsx", "S2")
    write_xlsx(s3, OUT / "S3_stalta_bins.xlsx", "S3")
    meta = score_frame()
    fresh = chile_paired(meta)
    fresh.to_csv(OUT / "chile_m1_paired.csv", index=False)
    notes = compare_chile(fresh)
    table, table_ok, _ = table_d(fresh)
    table.to_csv(OUT / "table_D_transfer.csv", index=False)
    m2_text, point_ok, bound_ok = m2_sentence()
    md, wording_ok = write_section(fresh, m2_text)
    pdf_ok = write_pdf(md, table)
    pd.DataFrame(USED).to_csv(OUT / "numbers_used_v14.csv", index=False)
    failed = [c for c in c1 + c2 + c3 if not c[3]]
    report = [
        f"S1/S2/S3 failed checks: {len(failed)}",
        f"Table D per-region pooled deltas blank: {table_ok}",
        f"Chile recompute notes: {len(notes)}",
        *notes,
        f"M2 points match: {point_ok}",
        f"M2 bounds within 0.002: {bound_ok}",
        f"wording: {wording_ok}",
        f"pdf: {pdf_ok}",
    ]
    (OUT / "check_report.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
    for line in report:
        log(line)
    if failed or not table_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
