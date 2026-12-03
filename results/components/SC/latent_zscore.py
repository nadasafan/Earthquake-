"""Scale fix: z-score the 16 real latents before the SCM fit.

The weight is not chosen from either grid. decision_SC.json is not written.
Before: latent_l1_grid.csv (unstandardised, already deposited).
After: latent_l1_grid_zscore.csv.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"D:\SEEPS")
OUT = ROOT / "results" / "components" / "SC"
sys.path.insert(0, str(OUT))
from scm import acyclicity, fit_linear_scm  # noqa: E402

WEIGHTS = (0.1, 0.03, 0.01, 0.003)
THRESHOLDS = (0.1, 0.05, 0.03, 0.01, 0.003)
NOTE = (
    "scale fix: each latent column is z-scored before the fit; "
    "fixed grid; weight not chosen from real latents"
)


def rows_for(z, scale):
    rows = []
    for l1 in WEIGHTS:
        w = fit_linear_scm(z, l1=l1)
        rec = {
            "scale": scale,
            "l1": l1,
            "acyclicity": acyclicity(w),
            "max_abs": float(np.max(np.abs(w))),
            "selected_on_real_latents": False,
            "note": NOTE if scale == "zscore" else "unstandardised; deposited grid, not refit",
        }
        for thr in THRESHOLDS:
            rec[f"edges_abs_gt_{thr}"] = int(np.sum(np.abs(w) > thr))
        rows.append(rec)
        print(rec, flush=True)
    return rows


def main():
    z = np.load(OUT / "latent_pca16.npz")["z"].astype(float)
    scale = z.std(axis=0)
    scale[scale < 1e-8] = 1.0
    zstd = (z - z.mean(axis=0)) / scale
    pd.DataFrame({
        "component": np.arange(z.shape[1]),
        "mean": z.mean(axis=0),
        "std": z.std(axis=0),
    }).to_csv(OUT / "latent_column_scale.csv", index=False)
    before = pd.read_csv(OUT / "latent_l1_grid.csv")
    before.insert(0, "scale", "raw")
    after = pd.DataFrame(rows_for(zstd, "zscore"))
    after.to_csv(OUT / "latent_l1_grid_zscore.csv", index=False)
    both = pd.concat([before, after], ignore_index=True)
    both.to_csv(OUT / "latent_l1_grid_before_after.csv", index=False)
    print("done", flush=True)


if __name__ == "__main__":
    main()
