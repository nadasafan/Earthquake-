"""v9 sections 2.1, 2.3, and 3. Exploratory except the event tables, which are inventories."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from obspy import UTCDateTime, read
from obspy.signal.trigger import classic_sta_lta, trigger_onset
from sklearn.linear_model import LogisticRegression

import phase3b_train as trn

OUT = trn.OUT
SEG = Path(r"D:\SEEPS\continuous\phase3b")
NSTA, NLTA = 500, 10000
ON, OFF = 1.5, 0.5


def boot_delta(y, s_model, s_base, groups, seed=0, n=1000):
    y = np.asarray(y)
    a = np.asarray(s_model, dtype=float)
    b = np.asarray(s_base, dtype=float)
    groups = np.asarray(groups)
    point = trn.auc(y, a) - trn.auc(y, b)
    uniq = np.unique(groups)
    idx = {g: np.flatnonzero(groups == g) for g in uniq}
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n):
        chosen = rng.choice(uniq, size=len(uniq), replace=True)
        take_i = np.concatenate([idx[g] for g in chosen])
        da = trn.auc(y[take_i], a[take_i])
        db = trn.auc(y[take_i], b[take_i])
        if da is None or db is None:
            continue
        draws.append(da - db)
    draws = np.asarray(draws, dtype=float)
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return float(point), float(lo), float(hi), int(len(draws))


def control_scores(meta, g):
    tr = trn.ids_primary(meta, g, "train")
    te = trn.ids_primary(meta, g, "test")
    train = meta.loc[tr]
    test = meta.loc[te]
    cols = sorted(train.station.unique())
    eye = {s: i for i, s in enumerate(cols)}

    def onehot(stations):
        m = np.zeros((len(stations), len(cols)))
        for i, s in enumerate(stations):
            j = eye.get(s)
            if j is not None:
                m[i, j] = 1.0
        return m

    out = {}
    for name, xa, xb in (
        ("station_onehot", onehot(train.station), onehot(test.station)),
        ("log_rms", train.log_rms.to_numpy().reshape(-1, 1), test.log_rms.to_numpy().reshape(-1, 1)),
    ):
        clf = LogisticRegression(max_iter=500, random_state=0)
        clf.fit(xa, train.label.to_numpy())
        out[name] = clf.decision_function(xb)
    y = test.label.to_numpy()
    groups = test.group_id.to_numpy()
    return te, y, groups, out


def mean_model_score(name):
    packs = trn.load_seeds(name)
    te = packs[0]["te"]
    for p in packs[1:]:
        if not np.array_equal(p["te"], te):
            raise RuntimeError(name)
    return te, np.mean([p["te_s"] for p in packs], axis=0)


def incremental(meta):
    specs = {
        10: ["M1_raw_g10"],
        0: ["M1_raw_g0", "M3_z120_g0", "M2_tcn_g0", "M3_z3000_g0", "M2_gbm_g0"],
    }
    rows = []
    for g, names in specs.items():
        te, y, groups, controls = control_scores(meta, g)
        for name in names:
            te_m, score = mean_model_score(name)
            if not np.array_equal(np.asarray(te_m), np.asarray(te)):
                raise RuntimeError(f"{name} test index does not match the primary index")
            for base, s_base in controls.items():
                point, lo, hi, n = boot_delta(y, score, s_base, groups)
                rows.append({
                    "g": g, "model": name, "baseline": base,
                    "delta_auc": point, "boot_p2.5": lo, "boot_p97.5": hi, "n_boot": n,
                    "ci_excludes_0": bool(lo > 0 or hi < 0),
                    "exploratory": True,
                })
                trn.log(f"delta g={g} {name} - {base} {point:.4f} ({lo:.4f},{hi:.4f})")
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "phase3b_incremental_auc.csv", index=False)
    return df


def triggers(data, start):
    cft = classic_sta_lta(np.asarray(data, dtype=np.float64), NSTA, NLTA)
    pairs = trigger_onset(cft, ON, OFF)
    if len(pairs) == 0:
        return []
    sr = 100.0
    return [start + float(on) / sr for on in pairs[:, 0]]


def stalta():
    pairs = pd.read_csv(OUT / "phase3b_pairs.csv")
    pairs["origin"] = trn.as_utc(pairs["origin"])
    pairs["t_p"] = trn.as_utc(pairs["t_p"])
    rows = []
    n_read = 0
    for rec in pairs.itertuples(index=False):
        path = SEG / f"{rec.network}.{rec.station}_{rec.event_id}.mseed"
        if not path.exists():
            continue
        try:
            st = read(str(path))
            st.merge(method=1, fill_value=None)
        except Exception:
            continue
        if len(st) != 1 or abs(float(st[0].stats.sampling_rate) - 100) > 0.01:
            continue
        trace = st[0]
        if np.ma.is_masked(trace.data) or int(trace.stats.npts) < NLTA:
            continue
        n_read += 1
        start = UTCDateTime(trace.stats.starttime)
        ons = triggers(trace.data, start)
        tp = UTCDateTime(pd.Timestamp(rec.t_p).to_pydatetime())
        origin = UTCDateTime(pd.Timestamp(rec.origin).to_pydatetime())
        det_lo, det_hi = tp - 10.0, tp + 60.0
        neg_lo, neg_hi = origin - 70 * 60.0, origin - 20 * 60.0
        in_det = [t for t in ons if det_lo <= t <= det_hi]
        in_neg = [t for t in ons if neg_lo <= t < neg_hi]
        lag = (in_det[0] - tp) if in_det else np.nan
        rows.append({
            "pair_id": rec.pair_id, "event_id": rec.event_id, "station": rec.station,
            "mag": rec.mag, "distance_km": rec.distance_km, "split": rec.split,
            "detected": int(len(in_det) > 0),
            "lag_s": lag,
            "n_neg_triggers": len(in_neg),
        })
        if n_read % 400 == 0:
            trn.log(f"stalta readable {n_read}")
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "phase3b_stalta_pairs.csv", index=False)
    hours = len(df) * (50.0 / 60.0)
    summary = {
        "n_readable_pairs": int(len(df)),
        "n_detected": int(df.detected.sum()),
        "fraction_detected": float(df.detected.mean()) if len(df) else None,
        "false_triggers": int(df.n_neg_triggers.sum()),
        "negative_hours": hours,
        "false_triggers_per_hour": float(df.n_neg_triggers.sum() / hours) if hours else None,
        "lag_median_s": float(df.lag_s.median()),
        "lag_p25_s": float(df.lag_s.quantile(0.25)),
        "lag_p75_s": float(df.lag_s.quantile(0.75)),
        "fraction_of_hits_after_arrival": float((df.loc[df.detected == 1, "lag_s"] > 0).mean()),
        "note": "STA/LTA trigger inside [predicted P - 10 s, predicted P + 60 s] is detection after the arrival window, not forecasting.",
    }
    bins = []
    df["mag_bin"] = np.where(df.mag >= 4, "M>=4", "3<=M<4")
    df["dist_bin"] = np.where(df.distance_km < 200, "0-200 km", "200-400 km")
    for keys, g in df.groupby(["mag_bin", "dist_bin"]):
        bins.append({
            "mag_bin": keys[0], "dist_bin": keys[1], "n": int(len(g)),
            "fraction_detected": float(g.detected.mean()),
            "false_triggers_per_hour": float(g.n_neg_triggers.sum() / (len(g) * 50 / 60)),
            "lag_median_s": float(g.lag_s.median()) if g.detected.any() else None,
        })
    summary["bins"] = bins
    (OUT / "phase3b_stalta_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    pd.DataFrame(bins).to_csv(OUT / "phase3b_stalta_bins.csv", index=False)
    trn.log(f"stalta {summary['fraction_detected']:.4f} on {summary['n_readable_pairs']}")
    return summary


def tex_escape(value):
    text = str(value)
    for a, b in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#")):
        text = text.replace(a, b)
    return text


def write_longtable(df, path, caption):
    cols = list(df.columns)
    align = "l" * len(cols)
    lines = [
        r"\begin{longtable}{" + align + "}",
        r"\caption{" + caption + r"}\\",
        " & ".join(tex_escape(c) for c in cols) + r" \\",
        r"\hline",
        r"\endfirsthead",
        " & ".join(tex_escape(c) for c in cols) + r" \\",
        r"\hline",
        r"\endhead",
    ]
    for rec in df.itertuples(index=False):
        lines.append(" & ".join(tex_escape(v) for v in rec) + r" \\")
    lines.append(r"\end{longtable}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def event_tables():
    pairs = pd.read_csv(OUT / "phase3b_pairs.csv")
    wins = pd.read_csv(OUT / "phase3b_windows.csv", usecols=["pair_id", "kind", "split"])
    pos_kinds = ["pos_g0", "pos_g10", "pos_g30", "pos_g60"]
    pos = wins[wins.kind.isin(pos_kinds)].groupby("pair_id").kind.agg(lambda s: ",".join(sorted(s.unique())))
    n_pos = wins[wins.kind.isin(pos_kinds)].groupby("pair_id").size()
    n_neg = wins[wins.kind == "neg_segment"].groupby("pair_id").size()
    tab = pairs.copy()
    tab["n_positive_windows"] = tab.pair_id.map(n_pos).fillna(0).astype(int)
    tab["positive_leads_s"] = tab.pair_id.map(pos).fillna("")
    tab["n_same_segment_negatives"] = tab.pair_id.map(n_neg).fillna(0).astype(int)
    tab["window_span"] = tab.positive_leads_s.map(
        lambda s: "none kept" if s == "" else "30 s ending at the listed leads before predicted P: " + s.replace("pos_g", "")
    )
    out = pd.DataFrame({
        "event_id": tab.event_id,
        "origin_time": tab.origin,
        "magnitude": tab.mag,
        "depth_km": tab.depth_km,
        "latitude": tab.eq_lat,
        "longitude": tab.eq_lon,
        "station": tab.network + "." + tab.station,
        "epicentral_distance_km": tab.distance_km.round(3),
        "n_positive_windows": tab.n_positive_windows,
        "window_span": tab.window_span,
        "n_same_segment_negatives": tab.n_same_segment_negatives,
        "group_id": tab.group_id,
        "split": tab.split,
    })
    out.to_csv(OUT / "phase3b_event_table.csv", index=False)
    write_longtable(
        out,
        OUT / "phase3b_event_table.tex",
        "Station-matched event-station pairs after the catalogue exclusion. "
        "Positive windows are the kept 30 s cuts. Same-segment negatives are the kept quiet windows.",
    )
    # Window-level prevalence uses the primary positive (g = 10) plus same-segment negatives.
    g10 = wins[wins.kind == "pos_g10"]
    neg = wins[wins.kind == "neg_segment"]
    summary_rows = []
    for (station, split), g in tab.groupby(["station", "split"]):
        summary_rows.append({
            "station": station, "split": split,
            "n_pairs": int(len(g)),
            "n_pairs_with_positive": int((g.n_positive_windows > 0).sum()),
            "n_events": int(g.event_id.nunique()),
            "n_groups": int(g.group_id.nunique()),
        })
    for split, g in tab.groupby("split"):
        summary_rows.append({
            "station": "ALL", "split": split,
            "n_pairs": int(len(g)),
            "n_pairs_with_positive": int((g.n_positive_windows > 0).sum()),
            "n_events": int(g.event_id.nunique()),
            "n_groups": int(g.group_id.nunique()),
        })
    prev = []
    for split in ("train", "validation", "test"):
        np_ = int((g10.split == split).sum())
        nn = int((neg.split == split).sum())
        ev = tab[(tab.split == split) & (tab.n_positive_windows > 0)]
        prev.append({
            "split": split, "n_pos_g10": np_, "n_neg_segment": nn,
            "window_prevalence": np_ / (np_ + nn),
            "n_events_with_positive": int(ev.event_id.nunique()),
            "n_groups_with_positive": int(ev.group_id.nunique()),
        })
    pd.DataFrame(summary_rows).to_csv(OUT / "phase3b_event_summary_by_station.csv", index=False)
    pd.DataFrame(prev).to_csv(OUT / "phase3b_event_prevalence.csv", index=False)
    write_longtable(
        pd.DataFrame(prev),
        OUT / "phase3b_event_prevalence.tex",
        "Window-level positive prevalence at g = 10, and the number of events and groups that kept a positive window.",
    )

    clips = pd.read_csv(OUT / "phase0_catalogue_event_summary.csv")
    t0 = pd.to_datetime(clips.t0)
    cat = clips.catalogue_ids.fillna("").astype(str)
    cat = cat.where(clips.status == "matched", "")
    orig = pd.DataFrame({
        "cluster_id": clips.event_id,
        "t0": clips.t0,
        "n_clips": clips.n_clips,
        "stations": clips.stations,
        "split": np.where(t0 >= "2024-02-15", "future", "past"),
        "catalogue_ids": cat,
        "magnitude_min": clips.mag_min.where(clips.status == "matched", ""),
        "magnitude_max": clips.mag_max.where(clips.status == "matched", ""),
        "distance_km_min": clips.distance_km_min.round(1).where(clips.status == "matched", ""),
        "distance_km_max": clips.distance_km_max.round(1).where(clips.status == "matched", ""),
    })
    orig.to_csv(OUT / "phase0_cluster_event_table.csv", index=False)
    write_longtable(
        orig,
        OUT / "phase0_cluster_event_table.tex",
        "Original 240 s clip clusters. Catalogue ids are blank when the cluster did not match.",
    )
    trn.log(f"event table {len(out)} pairs, clip clusters {len(orig)}")


def main():
    if not (OUT / "phase3b_incremental_auc.csv").exists():
        meta = pd.read_csv(trn.CACHE / "meta.csv")
        incremental(meta)
    else:
        trn.log("incremental cached")
    if not (OUT / "phase3b_event_table.csv").exists():
        event_tables()
    else:
        trn.log("event tables cached")
    stalta()
    trn.log("REST_DONE")


if __name__ == "__main__":
    main()
