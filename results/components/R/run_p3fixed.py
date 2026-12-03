"""Recompute policy P3 only, from the saved scores.

The deposited files use an alert when the isotonic probability is at least
c/(1+c). With a false-alarm cost of 1 and a miss cost of c, the Bayes rule
alerts when that probability is at least 1/(1+c). This script does not train,
does not load a network weight, and does not rewrite policy_costs.csv or
policy_paired.csv.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

ROOT = Path(r"D:\SEEPS")
RES = ROOT / "results"
OUT = RES / "components" / "R"
RUN2 = OUT / "run2"
sys.path.insert(0, str(OUT))
from run_r import (  # noqa: E402
    COSTS,
    best_threshold,
    boot_cost,
    boot_reduction,
    cost_of,
    event_counts_r1,
    event_counts_r2,
    per_cluster,
    window_counts,
)

SEEDS = (0, 1, 2, 3, 4)


def bayes_threshold(c: float) -> float:
    """Bayes alert threshold for a false-alarm cost of 1 and a miss cost of c.

    Alert when the calibrated probability p satisfies p >= 1/(1+c).
    """
    return 1.0 / (1.0 + float(c))


def calibrated(p_validation, y_validation, p_test):
    iso = IsotonicRegression(out_of_bounds="clip")
    iso.fit(p_validation, y_validation)
    return iso.predict(p_test)


def mean_probability(prefix):
    stacks = {name: [] for name in ("train", "validation", "test")}
    for seed in SEEDS:
        z = np.load(RUN2 / f"{prefix}_seed{seed}.npz")
        for name in stacks:
            stacks[name].append(np.asarray(z[f"p_{name}"], dtype=np.float64))
    return {name: np.mean(parts, axis=0) for name, parts in stacks.items()}


def logistic_probability(frame, y):
    stations = sorted(frame.station.unique())
    eye = {station: i for i, station in enumerate(stations)}
    x = np.zeros((len(frame), len(stations) + 1))
    for i, station in enumerate(frame.station.to_numpy()):
        x[i, eye[station]] = 1.0
    x[:, -1] = frame.log_rms.to_numpy()
    role = frame.role.to_numpy()
    train = role == "train"
    clf = LogisticRegression(max_iter=500)
    clf.fit(x[train], np.asarray(y)[train])
    return clf.predict_proba(x)[:, 1]


def masks_for(p_validation, y_validation, p_test, y_test):
    """P1 and P2 use the unchanged threshold search. P3 uses bayes_threshold."""
    cal = calibrated(p_validation, y_validation, p_test)
    out = {"P1": {}, "P2": {}, "P3": {}, "P3_old": {}}
    thresholds = {"P1": {}, "P2": {}, "P3": {}, "P3_old": {}}
    for c in COSTS:
        t1 = best_threshold(y_validation, p_validation, c)
        out["P1"][c] = p_test >= t1
        thresholds["P1"][c] = t1
        t2 = best_threshold(y_test, p_test, c)
        out["P2"][c] = p_test >= t2
        thresholds["P2"][c] = t2
        old = c / (1.0 + c)
        out["P3_old"][c] = cal >= old
        thresholds["P3_old"][c] = old
        new = bayes_threshold(c)
        out["P3"][c] = cal >= new
        thresholds["P3"][c] = new
    return out, thresholds


def check_deposited(setting, model, policy, c, level, fp, fn):
    old = pd.read_csv(RUN2 / "policy_costs.csv")
    hit = old[
        (old.setting == setting)
        & (old.note == model)
        & (old.policy == policy)
        & (old.c == c)
        & (old.level == level)
    ]
    if len(hit) != 1:
        raise RuntimeError(f"deposited row missing: {setting} {model} {policy} c={c} {level}")
    row = hit.iloc[0]
    if int(row.fp) != int(fp) or int(row.fn) != int(fn):
        raise RuntimeError(
            f"deposited {setting} {model} {policy} c={c} {level} is fp={int(row.fp)} fn={int(row.fn)}; "
            f"recomputed fp={fp} fn={fn}"
        )


def verdict(cost_p3, cost_other, lo, hi):
    if cost_p3 == cost_other:
        return "equals"
    if hi < 0:
        return "beats"
    if lo > 0:
        return "loses"
    return "not separated"


def evaluate(frame, y_all, p_all, setting, model, event_fn, cluster_column, rows_out, paired, rng, check_old):
    role = frame.role.to_numpy()
    test = frame.loc[role == "test"].reset_index(drop=True)
    y_test = np.asarray(y_all)[role == "test"]
    pred, thresholds = masks_for(
        np.asarray(p_all)[role == "validation"],
        np.asarray(y_all)[role == "validation"],
        np.asarray(p_all)[role == "test"],
        y_test,
    )
    if setting == "R2":
        test["y"] = y_test
        test["t_start"] = pd.to_datetime(test["t_start"], utc=True, format="ISO8601")
    cluster = test[cluster_column].to_numpy()
    for c in COSTS:
        if check_old:
            for policy in ("P1", "P2", "P3_old"):
                fp, fn = window_counts(y_test, pred[policy][c])
                check_deposited(setting, model, "P3" if policy == "P3_old" else policy, c, "window", fp, fn)
        stored = {}
        for level, counts_of in (
            ("window", lambda mask: per_cluster(cluster, y_test, mask)),
            ("event", lambda mask: event_fn(test, mask)),
        ):
            counts = counts_of(pred["P3"][c])
            fp = sum(v[0] for v in counts.values()) if level == "event" else window_counts(y_test, pred["P3"][c])[0]
            fn = sum(v[1] for v in counts.values()) if level == "event" else window_counts(y_test, pred["P3"][c])[1]
            if level == "window":
                fp, fn = window_counts(y_test, pred["P3"][c])
            lo, hi = boot_cost(counts, c, rng)
            rows_out.append({
                "policy": "P3",
                "setting": setting,
                "model": model,
                "c": c,
                "level": level,
                "cost": cost_of(fp, fn, c),
                "fp": fp,
                "fn": fn,
                "boot_p2.5": lo,
                "boot_p97.5": hi,
                "threshold": thresholds["P3"][c],
                "rule": "p >= 1/(1+c)",
            })
            stored[level] = {
                "P3": counts,
                "P1": counts_of(pred["P1"][c]),
                "P2": counts_of(pred["P2"][c]),
            }
        for level, store in stored.items():
            for other in ("P1", "P2"):
                lo, hi, mean = boot_reduction(store["P3"], store[other], c, rng)
                cost_p3 = cost_of(sum(v[0] for v in store["P3"].values()), sum(v[1] for v in store["P3"].values()), c)
                cost_other = cost_of(sum(v[0] for v in store[other].values()), sum(v[1] for v in store[other].values()), c)
                paired.append({
                    "setting": setting,
                    "model": model,
                    "c": c,
                    "level": level,
                    "contrast": f"P3 minus {other}",
                    "reduction_mean": mean,
                    "reduction_p2.5": lo,
                    "reduction_p97.5": hi,
                    "cost_p3": cost_p3,
                    "cost_other": cost_other,
                    "verdict": verdict(cost_p3, cost_other, lo, hi),
                    "note": "reduction is cost(P3) - cost(other) on the same cluster resamples",
                })


def point_against_deposited_p4(rows_out, paired):
    """P4 alerts were not stored and the network is not refit. Compare point costs only."""
    old = pd.read_csv(RUN2 / "policy_costs.csv")
    new = pd.DataFrame(rows_out)
    for setting, model in (("R1", "tcn"), ("R2", "m1")):
        for c in COSTS:
            for level in ("window", "event"):
                p3 = new[(new.setting == setting) & (new.model == model) & (new.c == c) & (new.level == level)].iloc[0]
                p4 = old[(old.setting == setting) & (old.note == model) & (old.policy == "P4") & (old.c == c) & (old.level == level)]
                if len(p4) != 1:
                    continue
                p4 = p4.iloc[0]
                cost_p3 = float(p3.cost)
                cost_p4 = float(p4.cost)
                if cost_p3 == cost_p4:
                    call = "equals"
                elif cost_p3 < cost_p4:
                    call = "beats"
                else:
                    call = "loses"
                paired.append({
                    "setting": setting,
                    "model": model,
                    "c": c,
                    "level": level,
                    "contrast": "P3 minus P4",
                    "reduction_mean": cost_p3 - cost_p4,
                    "reduction_p2.5": np.nan,
                    "reduction_p97.5": np.nan,
                    "cost_p3": cost_p3,
                    "cost_other": cost_p4,
                    "verdict": call,
                    "note": "point costs only; P4 per-window alerts were not stored and the DDQN was not refit, so the paired interval is not recomputed",
                })


def y_of(frame, setting):
    if setting == "R1":
        return frame.positive.to_numpy().astype(int)
    return (frame.kind == "pos_g10").to_numpy().astype(int)


def main():
    rows_out = []
    paired = []
    rng = np.random.default_rng(0)
    clip = pd.read_csv(RUN2 / "clip_rows.csv")
    clip_p = mean_probability("clip")
    y_clip = y_of(clip, "R1")
    p_clip = np.empty(len(clip), dtype=np.float64)
    for name in ("train", "validation", "test"):
        p_clip[clip.role.to_numpy() == name] = clip_p[name]
    evaluate(clip, y_clip, p_clip, "R1", "tcn", event_counts_r1, "event_id", rows_out, paired, rng, True)
    p_control = logistic_probability(clip, y_clip)
    evaluate(clip, y_clip, p_control, "R1", "control_station_logrms", event_counts_r1, "event_id", rows_out, paired, rng, True)
    m1 = pd.read_csv(RUN2 / "m1_rows.csv")
    m1_p = mean_probability("m1")
    y_m1 = y_of(m1, "R2")
    p_m1 = np.empty(len(m1), dtype=np.float64)
    for name in ("train", "validation", "test"):
        p_m1[m1.role.to_numpy() == name] = m1_p[name]
    evaluate(m1, y_m1, p_m1, "R2", "m1", event_counts_r2, "group_id", rows_out, paired, rng, True)
    p_m1_control = logistic_probability(m1, y_m1)
    evaluate(m1, y_m1, p_m1_control, "R2", "control_station_logrms", event_counts_r2, "group_id", rows_out, paired, rng, False)
    point_against_deposited_p4(rows_out, paired)
    pd.DataFrame(rows_out).to_csv(RUN2 / "policy_costs_p3fixed.csv", index=False)
    pd.DataFrame(paired).to_csv(RUN2 / "policy_paired_p3fixed.csv", index=False)
    print("wrote", len(rows_out), "cost rows and", len(paired), "contrasts", flush=True)


if __name__ == "__main__":
    main()
