"""Gating audit. Reads saved tables and local waveforms. Does not train."""
from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from obspy import read
from obspy.signal.trigger import classic_sta_lta, trigger_onset

ROOT = Path(r"D:\SEEPS")
OUT = ROOT / "results" / "components" / "G"
OUT.mkdir(parents=True, exist_ok=True)
NSTA, NLTA, ON, OFF, SR = 500, 10000, 1.5, 0.5, 100
THR_ALL = 44392.192
THR_TRAIN = 45351.846
T1 = pd.Timestamp("2024-02-15", tz="UTC")


def onsets_of(path: Path):
    st = read(str(path))
    st.merge(method=1, fill_value=None)
    if len(st) != 1:
        return []
    tr = st[0]
    x = np.asarray(tr.data, dtype=np.float64)
    if np.ma.is_masked(tr.data) or len(x) < NLTA + NSTA:
        return []
    cft = classic_sta_lta(x, NSTA, NLTA)
    hits = trigger_onset(cft, ON, OFF)
    t0 = pd.Timestamp(tr.stats.starttime.datetime, tz="UTC")
    return [t0 + pd.Timedelta(seconds=float(a[0]) / float(tr.stats.sampling_rate)) for a in hits]


def cache_onsets(items, cache_path: Path):
    done = {}
    if cache_path.exists():
        old = pd.read_csv(cache_path)
        for rec in old.itertuples(index=False):
            done[rec.key] = [] if pd.isna(rec.onsets) or rec.onsets == "" else rec.onsets.split("|")
    rows = [{"key": k, "onsets": "|".join(done[k])} for k in done]
    n_new = 0
    for key, path in items:
        if key in done:
            continue
        n_new += 1
        try:
            times = onsets_of(Path(path)) if Path(path).exists() else []
            status = "ok" if Path(path).exists() else "missing"
        except Exception:
            times, status = [], "error"
        done[key] = [t.isoformat() for t in times]
        rows.append({"key": key, "onsets": "|".join(done[key]), "status": status})
        if n_new % 100 == 0:
            pd.DataFrame(rows).to_csv(cache_path, index=False)
            print(f"onsets {n_new}", flush=True)
    pd.DataFrame(rows).to_csv(cache_path, index=False)
    return {k: [pd.Timestamp(t) for t in v] for k, v in done.items()}


def any_in(times, start, end) -> bool:
    for t in times:
        if start <= t < end:
            return True
    return False


def boot_mean(values, groups, rng, n=1000):
    """Event bootstrap of a window-level 0/1 array. Returns point, lo, hi."""
    values = np.asarray(values)
    groups = np.asarray(groups)
    point = float(values.mean()) if len(values) else np.nan
    uniq = pd.unique(groups)
    buckets = {g: values[groups == g] for g in uniq}
    draws = []
    for _ in range(n):
        take = rng.choice(uniq, size=len(uniq), replace=True)
        sample = np.concatenate([buckets[g] for g in take]) if len(take) else np.array([])
        if len(sample):
            draws.append(sample.mean())
    if not draws:
        return point, np.nan, np.nan
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return point, float(lo), float(hi)


def main():
    t0 = time.perf_counter()
    lab = pd.read_csv(ROOT / "result" / "labeled_features.csv")
    lab["starttime"] = pd.to_datetime(lab["starttime"], utc=True, format="ISO8601")
    lab["split"] = np.where(lab.starttime >= T1, "T1_future", "train_past")
    inv = pd.read_csv(ROOT / "results" / "phase0_mseed_inventory.csv", usecols=["filename", "path"])
    lab = lab.merge(inv.drop_duplicates("filename"), left_on="file", right_on="filename", how="left")
    clip_on = cache_onsets(list(zip(lab["file"], lab["path"].fillna(""))), OUT / "clip_onsets.csv")
    lab["pass_stalta"] = [len(clip_on.get(f, [])) > 0 for f in lab["file"]]
    sta = pd.read_csv(ROOT / "results" / "phase0_stalta_event_index.csv", usecols=["filename", "event_id", "station"])
    lab = lab.merge(sta.rename(columns={"filename": "file"})[["file", "event_id"]], on="file", how="left")

    wins = pd.read_csv(ROOT / "results" / "phase3b_windows.csv")
    wins["t_start"] = pd.to_datetime(wins["t_start"], utc=True, format="ISO8601")
    pairs = pd.read_csv(ROOT / "results" / "phase3b_pairs.csv", usecols=["pair_id", "network", "station", "event_id", "req_start", "req_end", "origin", "mag", "depth_km", "eq_lat", "eq_lon", "distance_km", "t_p", "split"])
    wave_items = []
    seen = set()
    for rec in wins.drop_duplicates("pair_id").itertuples(index=False):
        if rec.pair_id in seen:
            continue
        seen.add(rec.pair_id)
        wave_items.append((rec.pair_id, ROOT / "continuous" / "phase3b" / f"{rec.network}.{rec.station}_{rec.event_id}.mseed"))
    pair_on = cache_onsets(wave_items, OUT / "pair_onsets.csv")
    wins["pass_stalta"] = [
        any_in(pair_on.get(pid, []), ts, ts + pd.Timedelta(seconds=30))
        for pid, ts in zip(wins.pair_id, wins.t_start)
    ]

    counts = []
    recall_rows = []
    for name, thr in (("all_rows_q90", THR_ALL), ("train_rows_q90", THR_TRAIN)):
        lab[f"pass_rms_{name}"] = lab.rms_amp > thr
        lab[f"pass_both_{name}"] = lab[f"pass_rms_{name}"] & lab["pass_stalta"]
        for split, g in lab.groupby("split"):
            counts.append(_count_row("clip", "", split, name, thr, g.pass_stalta, g[f"pass_rms_{name}"], g[f"pass_both_{name}"]))
        counts.append(_count_row("clip", "", "all", name, thr, lab.pass_stalta, lab[f"pass_rms_{name}"], lab[f"pass_both_{name}"]))
        for lead in (0, 10, 30, 60):
            part = wins[wins.kind == f"pos_g{lead}"].copy()
            neg = wins[wins.kind == "neg_segment"][["pair_id", "split", "pass_stalta", "rms"]].copy()
            # The gate is applied to every window of this lead's positive set and the same-segment negatives.
            block = pd.concat([
                part.assign(role="positive"),
                wins[wins.kind == "neg_segment"].assign(role="negative"),
            ], ignore_index=True)
            block["pass_rms"] = block.rms > thr
            block["pass_both"] = block["pass_rms"] & block["pass_stalta"]
            for split, g in block.groupby("split"):
                counts.append(_count_row("station_matched", lead, split, name, thr, g.pass_stalta, g.pass_rms, g.pass_both))
            pos = block[(block.role == "positive")]
            for split, g in pos.groupby("split"):
                events = g.groupby("event_id").pass_both.any()
                missed = events[~events].index.tolist()
                recall_rows.append({
                    "dataset": "station_matched", "lead_s": lead, "split": split, "threshold_name": name,
                    "n_events": int(events.size), "n_events_pass": int(events.sum()),
                    "n_events_miss": int((~events).sum()), "missed_event_ids": ";".join(map(str, missed)),
                })

    gate = pd.DataFrame(counts)
    gate.to_csv(OUT / "gate_counts.csv", index=False)
    pd.DataFrame(recall_rows).to_csv(OUT / "gate_event_recall.csv", index=False)

    _original_94(lab)
    _tables(wins, pairs, lab, pair_on, clip_on)
    e2e, prev = _scores(wins, pair_on)
    e2e.to_csv(OUT / "end_to_end.csv", index=False)
    prev.to_csv(OUT / "prevalence.csv", index=False)
    _figure(gate)
    decision = {
        "id": "G",
        "passed": None,
        "reason": "descriptive",
        "numbers": {
            "clip_rows": int(len(lab)),
            "clip_pass_rms_all_rows_q90": int((lab.rms_amp > THR_ALL).sum()),
            "clip_pass_rms_train_rows_q90": int((lab.rms_amp > THR_TRAIN).sum()),
            "station_matched_pos_g10": int((wins.kind == "pos_g10").sum()),
        },
    }
    (OUT / "decision_G.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")
    print(f"done {(time.perf_counter()-t0)/60:.1f} min", flush=True)


def _count_row(dataset, lead, split, name, thr, stalta, rms, both):
    n = int(len(stalta))
    def pct(x):
        return float(x) / n if n else np.nan
    ns, nr, nb = int(stalta.sum()), int(rms.sum()), int(both.sum())
    return {
        "dataset": dataset, "lead_s": lead, "split": split, "threshold_name": name, "threshold": thr,
        "n_enter": n, "n_pass_stalta": ns, "n_pass_rms": nr, "n_pass_both": nb,
        "n_reject_stalta": n - ns, "n_reject_rms": n - nr,
        "pct_pass_stalta": pct(ns), "pct_pass_rms": pct(nr), "pct_pass_both": pct(nb),
    }


def _original_94(lab):
    pre = lab[lab.rms_amp > THR_ALL].copy()
    rows = []
    for eid, g in pre.groupby(pre.event_id.fillna("unmatched")):
        rows.append({
            "event_id": eid, "n_windows": int(len(g)), "n_stations": int(g.station.nunique()),
            "stations": ",".join(sorted(set(g.station.astype(str)))),
            "t_min": str(g.starttime.min()), "t_max": str(g.starttime.max()),
        })
    tab = pd.DataFrame(rows).sort_values("n_windows", ascending=False)
    tab.to_csv(OUT / "original_94_events.csv", index=False)
    hist = tab.n_windows.value_counts().sort_index().rename_axis("windows_per_event").reset_index(name="n_events")
    hist.to_csv(OUT / "original_94_histogram.csv", index=False)


def _precursor_duration(onset, t_start):
    """Seconds from a window start to the event onset. The onset is an STA/LTA time near the predicted P arrival when one exists, otherwise that predicted arrival."""
    return float((onset - t_start).total_seconds())


def _tables(wins, pairs, lab, pair_on=None, clip_on=None):
    pair = pairs.copy()
    pair["origin"] = pd.to_datetime(pair["origin"], utc=True, format="ISO8601")
    pair["t_p"] = pd.to_datetime(pair["t_p"], utc=True, format="ISO8601")
    use = wins.groupby(["event_id", "station"], as_index=False).agg(
        split=("split", "first"), n_windows=("kind", "size"),
        n_pass_train_q90=("rms", lambda s: int((s > THR_TRAIN).sum())),
    )
    if "pass_stalta" not in wins.columns:
        wins = wins.copy()
        wins["pass_stalta"] = [
            any_in(pair_on.get(pid, []) if pair_on else [], ts, ts + pd.Timedelta(seconds=30))
            for pid, ts in zip(wins.pair_id, wins.t_start)
        ]
    st = wins[wins.pass_stalta].groupby(["event_id", "station"], as_index=False).t_start.min()
    use = use.merge(st.rename(columns={"t_start": "stalta_onset"}), on=["event_id", "station"], how="left")
    base = pair.drop_duplicates(["event_id", "station"])[
        ["event_id", "origin", "mag", "depth_km", "eq_lat", "eq_lon", "station", "distance_km", "t_p", "split"]
    ]
    s1 = base.merge(use, on=["event_id", "station", "split"], how="inner")
    s1.insert(3, "event_type", "")
    s1.insert(7, "catalogue", "EMSC")
    g10 = wins.loc[wins.kind == "pos_g10", ["event_id", "station", "pair_id", "t_start"]].drop_duplicates(["event_id", "station"])
    dur, src = [], []
    t_p_map = pair.drop_duplicates(["event_id", "station"]).set_index(["event_id", "station"]).t_p
    for rec in g10.itertuples(index=False):
        t_p = t_p_map.loc[(rec.event_id, rec.station)]
        found = pair_on.get(rec.pair_id, []) if pair_on else []
        near = [t for t in found if t_p - pd.Timedelta(minutes=10) <= t <= t_p + pd.Timedelta(seconds=60)]
        if near:
            onset, kind = min(near), "actual_stalta"
        else:
            onset, kind = t_p, "predicted_p"
        dur.append(_precursor_duration(onset, rec.t_start))
        src.append(kind)
    g10 = g10.assign(precursor_interval_duration_s=dur, precursor_onset_source=src)
    s1 = s1.merge(g10[["event_id", "station", "precursor_interval_duration_s", "precursor_onset_source"]], on=["event_id", "station"], how="left")
    s1.to_csv(OUT / "table_s1.csv", index=False)
    pre = lab[lab.rms_amp > THR_ALL].copy()
    if clip_on is None:
        pre["precursor_interval_duration_s"] = np.nan
    else:
        vals = []
        for fname, start in zip(pre["file"], pre["starttime"]):
            found = clip_on.get(fname, [])
            vals.append(_precursor_duration(min(found), start) if found else np.nan)
        pre["precursor_interval_duration_s"] = vals
    s2 = pre.groupby(pre.event_id.fillna("unmatched")).agg(
        n_windows=("file", "size"), stations=("station", lambda s: ",".join(sorted(set(s)))),
        t_min=("starttime", "min"),
        precursor_interval_duration_s=("precursor_interval_duration_s", "median"),
    ).reset_index()
    s2.to_csv(OUT / "table_s2.csv", index=False)


def _attach_gate(frame, pair_on):
    frame = frame.copy()
    frame["t_start"] = pd.to_datetime(frame["t_start"], utc=True, format="ISO8601")
    frame["pass_stalta"] = [
        any_in(pair_on.get(pid, []), ts, ts + pd.Timedelta(seconds=30))
        for pid, ts in zip(frame.pair_id, frame.t_start)
    ]
    return frame


def _scores(wins, pair_on):
    meta = pd.read_csv(ROOT / "continuous" / "phase3b_cache" / "meta.csv")
    te_scores, va_scores, te_index = [], [], None
    for seed in range(5):
        z = np.load(ROOT / "results" / "phase3b_scores" / f"M1_raw_g10_seed{seed}.npz")
        if te_index is None:
            te_index = z["te"]
        te_scores.append(z["te_s"])
        va_scores.append(z["va_s"])
    scored = meta.loc[te_index].copy()
    scored["score"] = np.mean(np.vstack(te_scores), axis=0)
    scored = _attach_gate(scored, pair_on)
    va_idx = meta.index[(meta.valid == 1) & (meta.kind.isin(["pos_g10", "neg_segment"])) & (meta.split == "validation")]
    va = meta.loc[va_idx].copy()
    va_mat = np.vstack(va_scores)
    if va_mat.shape[1] != len(va):
        raise RuntimeError(f"validation score length {va_mat.shape[1]} != {len(va)}")
    va["score"] = va_mat.mean(axis=0)
    va = _attach_gate(va, pair_on)
    rows = []
    rng = np.random.default_rng(0)
    va_neg = va[va.kind == "neg_segment"]
    va_days = max(int((va_neg.t_start.dt.floor("D").astype(str) + "|" + va_neg.station).nunique()), 1)
    for split_name, part in (("validation", va), ("test", scored)):
        neg = part[part.kind == "neg_segment"]
        n_days = max(int((neg.t_start.dt.floor("D").astype(str) + "|" + neg.station).nunique()), 1)
        for target in (1, 5, 10):
            thr = _threshold_for_rate(va_neg.score.to_numpy(), target, va_days)
            pred = part.score.to_numpy() >= thr
            pos = (part.kind == "pos_g10").to_numpy()
            tpr = float(pred[pos].mean()) if pos.any() else np.nan
            alarms = int(((part.kind == "neg_segment").to_numpy() & pred).sum())
            gate = part.pass_stalta.to_numpy() & (part.rms.to_numpy() > THR_TRAIN)
            p_gate = float(gate[pos].mean()) if pos.any() else np.nan
            point, lo, hi = boot_mean((pred & gate)[pos].astype(float), part.loc[pos, "event_id"].to_numpy(), rng)
            rows.append({
                "split": split_name, "target_alarms_per_station_day": target, "threshold": thr,
                "alarms_on_negatives": alarms, "station_days_in_window_grid": n_days,
                "alarms_per_station_day": alarms / n_days, "tpr": tpr, "p_pass_gate_pos_g10": p_gate,
                "end_to_end_product": (None if np.isnan(p_gate) or np.isnan(tpr) else p_gate * tpr),
                "end_to_end_joint_boot": point, "boot_lo": lo, "boot_hi": hi,
                "score": "mean of M1_raw_g10 seeds 0-4",
                "threshold_split": "validation",
                "gate": "STA/LTA onset inside the 30 s window and rms above 45351.846",
            })
    e2e = pd.DataFrame(rows)
    exposure = []
    pairs = pd.read_csv(ROOT / "results" / "phase3b_pairs.csv", usecols=["pair_id", "split", "req_start", "req_end", "station", "event_id"])
    used = set(wins.pair_id)
    pairs = pairs[pairs.pair_id.isin(used)]
    pairs["req_start"] = pd.to_datetime(pairs["req_start"], utc=True, format="ISO8601")
    pairs["req_end"] = pd.to_datetime(pairs["req_end"], utc=True, format="ISO8601")
    pairs["hours"] = (pairs.req_end - pairs.req_start).dt.total_seconds() / 3600
    prev_rows = []
    for split, g in pairs.groupby("split"):
        hours = float(g.hours.sum())
        n_pos = int(((wins.split == split) & (wins.kind == "pos_g10")).sum())
        n_events = int(g.event_id.nunique())
        prev_rows.append({
            "split": split, "exposure_hours": hours, "station_days": hours / 24,
            "positive_windows_g10": n_pos, "positive_windows_per_station_hour": n_pos / hours if hours else np.nan,
            "events": n_events, "events_per_station_day": n_events / (hours / 24) if hours else np.nan,
        })
    prev_rows.append({
        "split": "clip_T1_future_share", "exposure_hours": np.nan, "station_days": np.nan,
        "positive_windows_g10": 5696, "positive_windows_per_station_hour": np.nan,
        "events": 8640, "events_per_station_day": 5696 / 8640,
        "note": "5696 positive windows out of 8640 in the clip future test",
    })
    return e2e, pd.DataFrame(prev_rows)


def _threshold_for_rate(scores, target, n_days):
    if len(scores) == 0:
        return 1.0
    order = np.sort(scores)[::-1]
    # Smallest threshold whose alarm count / station-days is still at least the target,
    # measured on validation negatives. The last score that keeps the rate >= target.
    need = target * n_days
    if need <= 0:
        return float(order[0]) if len(order) else 1.0
    k = int(min(len(order), max(need, 1)))
    return float(order[k - 1])


def _figure(gate):
    sub = gate[(gate.dataset == "station_matched") & (gate.lead_s == 10) & (gate.split == "test") & (gate.threshold_name == "train_rows_q90")]
    if sub.empty:
        return
    row = sub.iloc[0]
    labels = ["enter", "pass STA/LTA", "pass RMS", "pass both"]
    vals = [row.n_enter, row.n_pass_stalta, row.n_pass_rms, row.n_pass_both]
    fig, ax = plt.subplots(figsize=(6, 3.4))
    ax.bar(labels, vals, color="#2E5E8E")
    ax.set_ylabel("Windows")
    ax.set_title("Test, lead 10 s, train-only RMS percentile")
    fig.tight_layout()
    fig.savefig(OUT / "fig10_funnel.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
