"""Easy cell: d=8, n=10000, exponential noise, equal noise variance.

This file checks the amended estimator. It is not evidence about earthquakes.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(r"D:\SEEPS\results\components")))
sys.path.insert(0, str(Path(r"D:\SEEPS\results\components\SC")))
from run_sc import correlation_graph, orientation_accuracy, sample_dag, simulate
from scm import fit_linear_scm

OUT = Path(r"D:\SEEPS\results\components\SC\easy_cell_check.csv")
rows = []
for rep in range(20):
    rng = np.random.default_rng(1000 + rep)
    true = sample_dag(rng, 8)
    x = simulate(true, 10000, 0.2, rng, "exponential")
    est = fit_linear_scm(x)
    corr = correlation_graph(x, rng)
    rows.append({
        "rep": rep,
        "scm_orientation": orientation_accuracy(true, est),
        "correlation_orientation": orientation_accuracy(true, corr),
        "scm_edges": int((np.abs(est) > 0.1).sum()),
        "true_edges": int((np.abs(true) > 0).sum()),
    })
    print(rows[-1], flush=True)
frame = pd.DataFrame(rows)
frame["difference"] = frame.scm_orientation - frame.correlation_orientation
frame.to_csv(OUT, index=False)
print("mean scm", float(frame.scm_orientation.mean()), "mean corr", float(frame.correlation_orientation.mean()), "mean diff", float(frame.difference.mean()), flush=True)
