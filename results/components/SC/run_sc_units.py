"""Unrotated attention units, then the twelve synthetic cells at l1=0.01.

The PCA grid in latent_l1_grid.csv is not rewritten. It is tagged
"orthogonal by construction". decision_SC.json is not written.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(r"D:\SEEPS")
OUT = ROOT / "results" / "components" / "SC"
sys.path.insert(0, str(ROOT / "results"))
sys.path.insert(0, str(ROOT / "results" / "components"))
sys.path.insert(0, str(OUT))
from phase1e_controls import TCNWithSafeAttention  # noqa: E402
from scm import acyclicity, fit_linear_scm  # noqa: E402
import run_sc_v2  # noqa: E402

WEIGHTS = (0.1, 0.03, 0.01, 0.003)
THRESHOLDS = (0.1, 0.05, 0.03, 0.01, 0.003)
RES = ROOT / "results"


def attention_matrix():
    cache = OUT / "attention64.npz"
    if cache.exists():
        return np.load(cache)["h"]
    meta = pd.read_csv(RES / "phase1e_window_meta.csv", usecols=["split"])
    tr = (meta.split == "train_past").to_numpy()
    x = np.load(RES / "phase1e_Xraw.npy", mmap_mode="r")
    net = TCNWithSafeAttention()
    net.load_state_dict(torch.load(RES / "phase1e_tcn_raw_seed0.pt", map_location="cpu", weights_only=True))
    net.eval()
    h = np.empty((int(tr.sum()), 64), dtype=np.float32)
    idx = np.flatnonzero(tr)
    with torch.no_grad():
        for start in range(0, len(idx), 2048):
            take = idx[start:start + 2048]
            xb = torch.from_numpy(np.ascontiguousarray(x[take])).unsqueeze(1)
            z = net.block3(net.block2(net.block1(xb)))
            h[start:start + len(take)] = net.attention(z).squeeze(-1).numpy()
            print("attention", start + len(take), "/", len(idx), flush=True)
    np.savez_compressed(cache, h=h)
    return h


def main():
    (OUT / "PCA_TAG.txt").write_text("orthogonal by construction\n", encoding="utf-8")
    h = attention_matrix().astype(float)
    var = h.var(axis=0)
    chosen = np.argsort(var)[-16:]
    chosen.sort()
    raw = h[:, chosen]
    scale = raw.std(axis=0)
    scale[scale < 1e-8] = 1.0
    z = (raw - raw.mean(axis=0)) / scale
    pd.DataFrame({
        "unit": chosen.astype(int),
        "variance": var[chosen],
        "raw_mean": raw.mean(axis=0),
        "raw_std": raw.std(axis=0),
    }).to_csv(OUT / "attention_units.csv", index=False)
    np.savez_compressed(OUT / "attention_units16.npz", z=z, units=chosen)
    rows = []
    for l1 in WEIGHTS:
        w = fit_linear_scm(z, l1=l1)
        rec = {
            "representation": "16 unrotated attention units, highest variance, z-scored",
            "l1": l1,
            "acyclicity": acyclicity(w),
            "max_abs": float(np.max(np.abs(w))),
            "selected_on_real_latents": False,
            "note": "Amendment 4. Weight not chosen from real latents. PCA grid is unchanged and tagged orthogonal by construction.",
        }
        for thr in THRESHOLDS:
            rec[f"edges_abs_gt_{thr}"] = int(np.sum(np.abs(w) > thr))
        rows.append(rec)
        print(rec, flush=True)
        pd.DataFrame(rows).to_csv(OUT / "latent_l1_grid_units.csv", index=False)
    run_sc_v2.main()


if __name__ == "__main__":
    main()
