"""Real-latent SCM fits on a fixed penalty grid.

The weight is not chosen from these fits. The 0.1 to 0.01 change was checked on synthetic cells only.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"D:\SEEPS")
OUT = ROOT / "results" / "components" / "SC"
sys.path.insert(0, str(OUT))
from run_sc import latent_matrix  # noqa: E402
from scm import acyclicity, fit_linear_scm  # noqa: E402

WEIGHTS = (0.1, 0.03, 0.01, 0.003)
THRESHOLDS = (0.1, 0.05, 0.03, 0.01, 0.003)


def main():
    cache = OUT / "latent_pca16.npz"
    if cache.exists():
        z = np.load(cache)["z"]
    else:
        _, z = latent_matrix()
        np.savez_compressed(cache, z=z)
    rows = []
    for l1 in WEIGHTS:
        w = fit_linear_scm(z, l1=l1)
        rec = {
            "l1": l1,
            "acyclicity": acyclicity(w),
            "max_abs": float(np.max(np.abs(w))),
            "selected_on_real_latents": False,
            "note": "fixed grid; weight not chosen from real latents; penalty change checked on synthetic cells only",
        }
        for thr in THRESHOLDS:
            rec[f"edges_abs_gt_{thr}"] = int(np.sum(np.abs(w) > thr))
        rows.append(rec)
        print(rec, flush=True)
        pd.DataFrame(rows).to_csv(OUT / "latent_l1_grid.csv", index=False)
    print("done", flush=True)


if __name__ == "__main__":
    main()
