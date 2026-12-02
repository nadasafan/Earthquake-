"""Post-hoc balance, control strata, and matching. Does not read or write decision_GNN.json.

Label: post hoc sensitivity analysis.
The deposited decision is tagged "passed by letter, not credited after diagnostics".
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ROOT = Path(r"D:\SEEPS")
OUT = ROOT / "results" / "components" / "GNN"
DIAG = OUT / "diag"
DECISION = OUT / "decision_GNN.json"
LOG = Path(r"C:\Users\CM\.cursor\projects\d-SEEPS\terminals\905820.txt")
TAG = "passed by letter, not credited after diagnostics"


def auc(y, s):
    y = np.asarray(y).astype(int)
    s = np.asarray(s, dtype=float)
    if len(y) < 2 or len(np.unique(y)) < 2 or len(np.unique(s)) < 2:
        return np.nan
    return float(roc_auc_score(y, s))


def decision_hash():
    return hashlib.sha256(DECISION.read_bytes()).hexdigest()


def groups_from_meta():
    meta = pd.read_csv(ROOT / "continuous" / "phase3b_cache" / "meta.csv")
    use = meta[(meta.valid == 1) & (meta.kind.isin(["pos_g10", "neg_segment"]))].copy()
    use["t"] = pd.to_datetime(use.t_start, utc=True, format="ISO8601")
    rows = []
    for (split, gid, t), g in use.groupby(["split", "group_id", "t"], sort=False):
        sta = tuple(sorted(zip(g.network, g.station)))
        rows.append({
            "split": split,
            "group_id": gid,
            "t": t,
            "kind": g.kind.iloc[0],
            "y": int(g.kind.iloc[0] == "pos_g10"),
            "n": int(len(g)),
            "hour": int(t.hour),
            "dow": int(t.dayofweek),
            "log_rms": float(g.log_rms.mean()),
            "station_set": "|".join(f"{a}.{b}" for a, b in sta),
        })
    return pd.DataFrame(rows)


def time_relation(frame):
    """Negatives share the event group. The question is whether they share the window."""
    rows = []
    for (split, gid), part in frame.groupby(["split", "group_id"], sort=False):
        pos = part[part.y == 1]
        neg = part[part.y == 0]
        if pos.empty or neg.empty:
            rows.append({
                "split": split, "group_id": gid, "both": 0,
                "pos_windows": int(len(pos)), "neg_windows": int(len(neg)),
            })
            continue
        pt = pd.to_datetime(pos.t, utc=True).astype("int64").to_numpy()
        nt = pd.to_datetime(neg.t, utc=True).astype("int64").to_numpy()
        # nearest negative, in minutes, signed negative-minus-positive
        nearest = []
        same_window = 0
        same_hour = 0
        same_set = 0
        neg_sets = set(neg.station_set)
        neg_hours = set(neg.hour)
        for t, hour, sta in zip(pt, pos.hour.to_numpy(), pos.station_set.to_numpy()):
            delta = (nt - t) / 60e9
            j = int(np.argmin(np.abs(delta)))
            nearest.append(float(delta[j]))
            if abs(delta[j]) < 0.5:
                same_window += 1
            if hour in neg_hours:
                same_hour += 1
            if sta in neg_sets:
                same_set += 1
        overlap = not (nt.max() < pt.min() or pt.max() < nt.min())
        neg_span = float((nt.max() - nt.min()) / 60e9)
        pos_sets = set(pos.station_set)
        rows.append({
            "split": split,
            "group_id": gid,
            "both": 1,
            "pos_windows": int(len(pos)),
            "neg_windows": int(len(neg)),
            "same_30s_window": int(same_window),
            "pos_with_neg_same_hour": int(same_hour),
            "pos_with_neg_same_station_set": int(same_set),
            "median_nearest_neg_minus_pos_min": float(np.median(nearest)),
            "min_abs_gap_min": float(np.min(np.abs(nearest))),
            "ranges_overlap": int(overlap),
            "neg_span_min": neg_span,
            "station_set_equal": int(pos_sets == neg_sets),
        })
    return pd.DataFrame(rows)


def hour_tables(ev):
    counts = ev.groupby(["split", "kind", "hour"]).size().rename("n_groups").reset_index()
    rate = ev.groupby(["split", "hour"]).y.agg(["mean", "size"]).reset_index()
    rate.columns = ["split", "hour", "positive_rate", "n_groups"]
    return counts, rate


def fit_controls(ev):
    """Same hour and station-set logistics as run_gnn.py, on n>=2 groups."""
    names = sorted({s for row in ev.station_set for s in row.split("|") if s})
    eye = {s: i for i, s in enumerate(names)}

    def matrix(part):
        x = np.zeros((len(part), len(names) + 3), dtype=np.float64)
        for i, (sta, rms, hour, dow) in enumerate(zip(
            part.station_set, part.log_rms, part.hour, part.dow
        )):
            for s in sta.split("|"):
                if s in eye:
                    x[i, eye[s]] = 1.0
            x[i, -3] = rms
            x[i, -2] = hour / 23.0
            x[i, -1] = dow / 6.0
        return x

    pieces = {
        "station_set": (0, len(names)),
        "log_rms": (len(names), len(names) + 1),
        "hour": (len(names) + 1, len(names) + 2),
        "day": (len(names) + 2, len(names) + 3),
    }
    train = ev[ev.split == "train"]
    xtr = matrix(train)
    ytr = train.y.to_numpy()
    models = {}
    rows = []
    for name, (a, b) in pieces.items():
        clf = LogisticRegression(max_iter=500, random_state=0)
        clf.fit(xtr[:, a:b], ytr)
        models[name] = (clf, a, b)
        for split in ("train", "validation", "test"):
            part = ev[ev.split == split]
            score = clf.predict_proba(matrix(part)[:, a:b])[:, 1]
            rows.append({
                "control": name, "split": split, "auc": auc(part.y, score),
                "n": int(len(part)), "n_pos": int(part.y.sum()),
                "label": "post hoc sensitivity analysis",
            })
    hour_clf = models["hour"][0]
    coef = {
        "hour_coefficient": float(hour_clf.coef_.ravel()[0]),
        "hour_intercept": float(hour_clf.intercept_.ravel()[0]),
        "feature": "hour/23",
        "fit_on": "train groups with n>=2",
    }
    return rows, models, matrix, coef


def stratum_auc(ev, models, matrix):
    rows = []
    for axis, col in (("station_set", "station_set"), ("hour", "hour")):
        for split in ("validation", "test"):
            part = ev[ev.split == split]
            for key, sub in part.groupby(col, sort=False):
                y = sub.y.to_numpy()
                base = {
                    "axis": axis, "stratum": str(key), "split": split,
                    "n": int(len(sub)), "n_pos": int(y.sum()), "n_neg": int((y == 0).sum()),
                    "label": "post hoc sensitivity analysis",
                }
                x = matrix(sub)
                for name, (clf, a, b) in models.items():
                    score = clf.predict_proba(x[:, a:b])[:, 1]
                    base[f"auc_{name}"] = auc(y, score)
                rows.append(base)
    detail = pd.DataFrame(rows)
    summary = []
    for axis in ("station_set", "hour"):
        for split in ("validation", "test"):
            sub = detail[(detail.axis == axis) & (detail.split == split)]
            for name in models:
                col = f"auc_{name}"
                ok = sub[np.isfinite(sub[col])]
                summary.append({
                    "axis": axis, "split": split, "score": name,
                    "weighted_mean_auc": float(np.average(ok[col], weights=ok.n)) if len(ok) else np.nan,
                    "n_strata_with_auc": int(len(ok)),
                    "n_strata": int(len(sub)),
                    "n_groups_in_auc_strata": int(ok.n.sum()) if len(ok) else 0,
                    "n_groups": int(sub.n.sum()) if len(sub) else 0,
                    "label": "post hoc sensitivity analysis",
                })
    return detail, pd.DataFrame(summary)


def matching(ev, models, matrix):
    """Exact match on group, hour, and station set. Exclusion if a class is missing."""
    rows = []
    kept_frames = []
    for split, part in ev.groupby("split"):
        both = part.groupby(["group_id", "hour", "station_set"]).y.agg(["nunique", "size", "sum"])
        both = both[both["nunique"] == 2]
        exact_keys = set(zip(both.index.get_level_values(0), both.index.get_level_values(1), both.index.get_level_values(2)))
        exact_mask = [
            (gid, hour, sta) in exact_keys
            for gid, hour, sta in zip(part.group_id, part.hour, part.station_set)
        ]
        exact = part.iloc[np.flatnonzero(np.asarray(exact_mask, dtype=bool))]
        hours_both = set(part.groupby("hour").y.nunique().loc[lambda s: s == 2].index)
        sets_both = set(part.groupby("station_set").y.nunique().loc[lambda s: s == 2].index)
        pair = part.groupby(["hour", "station_set"]).y.nunique()
        pairs_both = set(pair[pair == 2].index)
        excl_hour_set = part[part.hour.isin(hours_both) & part.station_set.isin(sets_both)]
        pair_mask = [(h, s) in pairs_both for h, s in zip(part.hour, part.station_set)]
        excl_pair = part.iloc[np.flatnonzero(np.asarray(pair_mask, dtype=bool))]
        usable_exact = int((exact.y == 1).sum() >= 20 and (exact.y == 0).sum() >= 20) if len(exact) else 0
        chosen = exact if usable_exact else excl_pair
        rule = "exact group_id+hour+station_set" if usable_exact else "exclusion: (hour, station_set) cells that contain both classes"
        chosen = chosen.copy()
        chosen["match_rule"] = rule
        kept_frames.append(chosen)
        rows.append({
            "split": split,
            "n_all": int(len(part)),
            "n_exact": int(len(exact)),
            "n_exact_pos": int(exact.y.sum()) if len(exact) else 0,
            "n_hour_and_set_exclusion": int(len(excl_hour_set)),
            "n_pair_exclusion": int(len(excl_pair)),
            "n_pair_pos": int(excl_pair.y.sum()) if len(excl_pair) else 0,
            "rule_used": rule,
        })
    kept = pd.concat(kept_frames, ignore_index=True) if kept_frames else ev.iloc[0:0]
    auc_rows = []
    for split, part in kept.groupby("split"):
        if part.empty:
            continue
        x = matrix(part)
        y = part.y.to_numpy()
        for name, (clf, a, b) in models.items():
            score = clf.predict_proba(x[:, a:b])[:, 1]
            auc_rows.append({
                "split": split, "control": name, "auc": auc(y, score),
                "n": int(len(part)), "n_pos": int(y.sum()),
                "rule": part.match_rule.iloc[0],
                "label": "post hoc sensitivity analysis",
            })
    return pd.DataFrame(rows), pd.DataFrame(auc_rows), kept


def original_epochs():
    if not LOG.exists():
        return pd.DataFrame()
    rows = []
    for line in LOG.read_text(encoding="utf-8", errors="replace").splitlines():
        if " epoch " not in line or " val " not in line:
            continue
        parts = line.split()
        # G2 seed 0 epoch 1 val 0.04 ...
        try:
            mode, _, seed, _, epoch, _, val = parts[:7]
            rows.append({"mode": mode, "seed": int(seed), "epoch": int(epoch), "val_auc": float(val),
                         "source": "training log of the deposited run"})
        except (ValueError, IndexError):
            continue
    return pd.DataFrame(rows)


def main():
    DIAG.mkdir(parents=True, exist_ok=True)
    before = decision_hash()
    (OUT / "CREDIT_TAG.txt").write_text(TAG + "\n", encoding="utf-8")
    frame = groups_from_meta()
    ev = frame[frame.n >= 2].copy()
    frame.to_csv(DIAG / "groups_all.csv", index=False)
    relation = time_relation(frame)
    relation.to_csv(DIAG / "time_relation_by_group.csv", index=False)
    rel_sum = []
    for split, part in relation.groupby("split"):
        both = part[part.both == 1]
        rel_sum.append({
            "split": split,
            "groups": int(len(part)),
            "groups_with_both_classes": int(len(both)),
            "pos_windows": int(both.pos_windows.sum()) if len(both) else 0,
            "neg_windows": int(both.neg_windows.sum()) if len(both) else 0,
            "pos_windows_sharing_exact_30s": int(both.same_30s_window.sum()) if len(both) else 0,
            "pos_windows_with_a_negative_in_the_same_hour": int(both.pos_with_neg_same_hour.sum()) if len(both) else 0,
            "median_of_group_median_gap_min": float(both.median_nearest_neg_minus_pos_min.median()) if len(both) else np.nan,
            "groups_whose_time_ranges_overlap": int(both.ranges_overlap.sum()) if len(both) else 0,
        })
    pd.DataFrame(rel_sum).to_csv(DIAG / "time_relation_summary.csv", index=False)
    counts_all, rate_all = hour_tables(frame)
    counts_all.to_csv(DIAG / "hour_counts_all.csv", index=False)
    rate_all.to_csv(DIAG / "hour_positive_rate_all.csv", index=False)
    counts, rate = hour_tables(ev)
    counts.to_csv(DIAG / "hour_counts_n2.csv", index=False)
    rate.to_csv(DIAG / "hour_positive_rate_n2.csv", index=False)
    nsta = ev.groupby(["split", "kind", "n"]).size().rename("n_groups").reset_index()
    nsta.to_csv(DIAG / "n_stations_n2.csv", index=False)
    sets = ev.groupby(["split", "kind", "station_set"]).size().rename("n_groups").reset_index()
    sets.to_csv(DIAG / "station_set_counts_n2.csv", index=False)
    control_rows, models, matrix, coef = fit_controls(ev)
    pd.DataFrame(control_rows).to_csv(DIAG / "control_auc_n2.csv", index=False)
    (DIAG / "hour_coefficient.json").write_text(json.dumps(coef, indent=2), encoding="utf-8")
    detail, summary = stratum_auc(ev, models, matrix)
    detail.to_csv(DIAG / "control_stratum_auc.csv", index=False)
    summary.to_csv(DIAG / "control_stratum_weighted.csv", index=False)
    match_counts, match_auc, kept = matching(ev, models, matrix)
    match_counts.to_csv(DIAG / "match_counts.csv", index=False)
    match_auc.to_csv(DIAG / "match_control_auc.csv", index=False)
    kept.to_csv(DIAG / "matched_groups.csv", index=False)
    epochs = original_epochs()
    if len(epochs):
        epochs.to_csv(DIAG / "deposited_run_val_auc_by_epoch.csv", index=False)
        jump = epochs.groupby(["mode", "seed"]).val_auc.agg(["min", "max"])
        jump.to_csv(DIAG / "deposited_run_val_auc_range.csv")
    after = decision_hash()
    assert before == after, "decision_GNN.json changed"
    print("decision hash unchanged", before)
    print(pd.DataFrame(rel_sum).to_string(index=False))
    print(pd.DataFrame(control_rows).to_string(index=False))
    print(coef)
    print(match_counts.to_string(index=False))
    print(match_auc.to_string(index=False))
    print("summary hour/station weighted")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
