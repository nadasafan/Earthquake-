"""Twelve synthetic cells at l1=0.01. Writes decision_SC_v2.json and does not touch decision_SC.json."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(r"D:\SEEPS\results\components\SC")
sys.path.insert(0, str(OUT.parent))
sys.path.insert(0, str(OUT))
from run_sc import (  # noqa: E402
    CELLS,
    correlation_graph,
    edge_f1,
    orientation_accuracy,
    partial_graph,
    sample_dag,
    shd,
    simulate,
)
from scm import acyclicity, fit_linear_scm  # noqa: E402

OLD = OUT / "decision_SC.json"
RECOVERY = OUT / "recovery_l1_0.01.csv"


def cell_rows(d, n, noise):
    rows = []
    for rep in range(50):
        rng = np.random.default_rng(1000 * d + n + int(noise * 1000) + rep)
        true = sample_dag(rng, d)
        kind = "gaussian" if rep < 25 else "exponential"
        x = simulate(true, n, noise, rng, kind)
        est = fit_linear_scm(x)
        corr = correlation_graph(x, rng)
        part = partial_graph(x, rng)
        for method, graph in (
            ("scm", est),
            ("correlation_random_orientation", corr),
            ("partial_correlation_random_orientation", part),
        ):
            rows.append({
                "d": d, "n": n, "noise": noise, "distribution": kind, "rep": rep,
                "method": method, "shd": shd(true, graph),
                "orientation_accuracy": orientation_accuracy(true, graph),
                "edge_f1": edge_f1(true, graph),
                "acyclicity": acyclicity(graph) if method == "scm" else np.nan,
                "l1": 0.01,
            })
    return rows


def decide(frame):
    wins = 0
    details = []
    for (d, n, noise), g in frame.groupby(["d", "n", "noise"]):
        scm = g[g.method == "scm"].sort_values("rep")
        corr = g[g.method == "correlation_random_orientation"].sort_values("rep")
        diff = scm.orientation_accuracy.to_numpy() - corr.orientation_accuracy.to_numpy()
        lo = float(np.nanpercentile(diff, 2.5))
        won = bool(lo > 0)
        wins += int(won)
        details.append({
            "d": int(d), "n": int(n), "noise": float(noise),
            "mean_scm": float(scm.orientation_accuracy.mean()),
            "mean_correlation": float(corr.orientation_accuracy.mean()),
            "difference_p2.5": lo, "beats_correlation": won,
        })
    # The full credit rule also requires stability, a counterfactual, and a permutation rate.
    # Those three were not recomputed here, so this file cannot pass that rule.
    reason = (
        f"l1=0.01 synthetic cells: orientation beats correlation in {wins} of 12 cells. "
        "Stability, the counterfactual, and the permutation false-edge rate were not recomputed. "
        "decision_SC.json is unchanged. "
        "These cells are a synthetic positive control, not evidence about earthquakes."
    )
    payload = {
        "id": "SC",
        "version": 2,
        "l1": 0.01,
        "passed": False,
        "reason": reason,
        "numbers": {"cells_won": wins, "cells": details},
    }
    (OUT / "decision_SC_v2.json").write_text(json.dumps(payload), encoding="utf-8")
    return payload


def main():
    before = hashlib.sha256(OLD.read_bytes()).hexdigest()
    done = set()
    rows = []
    if RECOVERY.exists():
        prev = pd.read_csv(RECOVERY)
        rows = prev.to_dict("records")
        done = set(zip(prev.d.astype(int), prev.n.astype(int), prev.noise.astype(float)))
    for d, n, noise in CELLS:
        if (d, n, float(noise)) in done:
            print("skip", d, n, noise, flush=True)
            continue
        rows.extend(cell_rows(d, n, noise))
        pd.DataFrame(rows).to_csv(RECOVERY, index=False)
        print("cell", d, n, noise, flush=True)
    frame = pd.DataFrame(rows)
    frame["note"] = "synthetic positive control at l1=0.01; not evidence about earthquakes"
    frame.to_csv(RECOVERY, index=False)
    payload = decide(frame)
    after = hashlib.sha256(OLD.read_bytes()).hexdigest()
    if before != after:
        raise SystemExit("decision_SC.json changed")
    print(payload["reason"], flush=True)


if __name__ == "__main__":
    main()
