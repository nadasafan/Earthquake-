"""Detectable paired ROC-AUC difference at tau = 3 s. No model is trained.

Plan section 4. Independent Gaussian scores. Control centred at 0.5.
Model centred at 0.5 + D. 200 simulations, 1,000-draw group bootstrap.
One grid point per process. The draws are the same procedure as a single process.
"""
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.stats import norm

import v13_common as C

N_SIM = 200
GRID = (0.03, 0.04, 0.05, 0.06, 0.08, 0.10, 0.12, 0.15, 0.18, 0.20, 0.25, 0.30, 0.35)


def fast_auc(y, s):
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(s, kind="quicksort")
    y_ord = y[order]
    # Continuous scores: ties have probability zero under the Gaussian draw.
    sum_ranks = np.flatnonzero(y_ord == 1).sum() + n_pos
    return (sum_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def power_at(y, idx, delta, seed):
    rng = np.random.default_rng(seed)
    n_g = len(idx)
    hit = 0
    used = 0
    for _ in range(N_SIM):
        s_c = rng.normal(size=len(y))
        s_m = rng.normal(size=len(y))
        s_m[y == 1] += delta
        diffs = np.empty(C.N_BOOT, dtype=np.float64)
        k = 0
        for _b in range(C.N_BOOT):
            sl = np.concatenate([idx[j] for j in rng.integers(0, n_g, size=n_g)])
            aa = fast_auc(y[sl], s_m[sl])
            bb = fast_auc(y[sl], s_c[sl])
            if aa is None or bb is None:
                continue
            diffs[k] = aa - bb
            k += 1
        if k < 20:
            continue
        used += 1
        if float(np.percentile(diffs[:k], 2.5)) > 0.03:
            hit += 1
    return hit, used


def _job(payload):
    D, seed, y, idx = payload
    delta = float(np.sqrt(2) * norm.ppf(0.5 + D))
    hit, used = power_at(y, idx, delta, seed)
    return D, hit, used


def main():
    if C.past_hard_stop():
        raise SystemExit("hard stop")
    frame_path = C.V13 / "frame_tau3.csv"
    if not frame_path.exists():
        raise SystemExit("tau 3 frame missing; run v13_prepare.py")
    import pandas as pd
    frame = pd.read_csv(frame_path)
    test = frame[frame.split == "test"]
    y = test.label.to_numpy().astype(np.int8)
    groups = test.group_id.to_numpy()
    uniq = pd.unique(groups)
    idx = [np.flatnonzero(groups == g) for g in uniq]
    C.log(f"power design windows {len(test)} pos {int(y.sum())} groups {len(uniq)}")
    t0 = time.perf_counter()
    rows = []
    rows.append(C.row("power", "n_test_windows", "count", int(len(test)), tau=3))
    rows.append(C.row("power", "n_test_positives", "count", int(y.sum()), tau=3))
    rows.append(C.row("power", "n_test_groups", "count", int(len(uniq)), tau=3))
    rows.append(C.row("power", "n_simulations", "count", N_SIM, tau=3))
    rows.append(C.row("power", "n_bootstrap", "count", C.N_BOOT, tau=3))
    powers = []
    jobs = [(D, 1000 + i, y, idx) for i, D in enumerate(GRID)]
    with ProcessPoolExecutor(max_workers=min(8, len(jobs))) as pool:
        for D, hit, used in pool.map(_job, jobs):
            frac = hit / used if used else float("nan")
            powers.append((D, frac, used))
            C.log(f"D {D:.2f} power {frac:.3f} used {used} elapsed {(time.perf_counter()-t0)/60:.1f} min")
    powers.sort()
    for D, frac, used in powers:
        rows.append(C.row("power", "grid", "power", frac, tau=3, stratum=f"D={D}"))
        rows.append(C.row("power", "grid", "n_sim_used", used, tau=3, stratum=f"D={D}"))
    def smallest(level):
        for D, frac, used in powers:
            if used and frac >= level:
                return D
        return None
    for level, name in ((0.80, "power_0.80"), (0.95, "power_0.95")):
        D = smallest(level)
        if D is None:
            rows.append(C.row("power", "detectable_difference", name, float("nan"), tau=3, text="above grid"))
        else:
            rows.append(C.row("power", "detectable_difference", name, D, tau=3))
    C.manifest_add(rows)
    C.log("power done")


if __name__ == "__main__":
    main()
