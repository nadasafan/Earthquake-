"""Constants implied by the code (architecture, sampling, power model), written to
results/paper_derived_quantities.json so that numbers quoted in Methods are traceable."""
from __future__ import annotations

import json
import sys
from math import sqrt
from pathlib import Path

import numpy as np
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "results"))

import phase1e_controls as p1e  # noqa: E402
import phase3b_train as p3b  # noqa: E402


def receptive_field(kernel: int, dilations: list[int], convs_per_block: int) -> int:
    return 1 + convs_per_block * (kernel - 1) * sum(dilations)


def main() -> None:
    net = p1e.TCNWithSafeAttention()
    n_params = int(sum(p.numel() for p in net.parameters()))
    kernel, dilations = 7, [1, 2, 4]
    rf = receptive_field(kernel, dilations, 2)
    fs = p3b.SR
    window_s = p3b.WIN / fs
    step_120 = window_s / (p3b.N120 - 1)
    delta_055 = sqrt(2) * float(norm.ppf(0.55))
    out = {
        "tcn_trainable_parameters": n_params,
        "tcn_kernel": kernel,
        "tcn_dilations": dilations,
        "tcn_receptive_field_samples": rf,
        "input120_sample_spacing_s": step_120,
        "input120_receptive_field_s": (rf - 1) * step_120,
        "input3000_receptive_field_s": (rf - 1) / fs,
        "window_s": window_s,
        "stalta_short_s": 500 / fs,
        "stalta_long_s": 10000 / fs,
        "clip_label_interval_after_start_s": 150,
        "power_binormal_shift_auc055": delta_055,
        "power_binormal_auc_check": float(norm.cdf(delta_055 / sqrt(2))),
        "spectral_band_bins_1_20hz": int(np.sum(p3b.BAND)),
        "spectral_resolution_hz": float(p3b.FREQS[1] - p3b.FREQS[0]),
    }
    path = ROOT / "results" / "paper_derived_quantities.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
