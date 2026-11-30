"""Recompute Chile M1 paired diffs at g=10,30,60 vs log_rms and station_onehot.

One script, one seed, used everywhere in the paper section.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

OUT = Path(r"D:\SEEPS\results")
SCORES = OUT / "multiregion_scores"
CACHE = Path(r"D:\SEEPS\continuous\multiregion_cache")
REGION = "northern_chile"
SEED = 0
N_BOOT = 200
CONTROLS = ("log_rms", "station_onehot")


def auc(y, s):
    y = np.asarray(y)
    s = np.asarray(s, dtype=float)
    if len(y) < 2 or len(np.unique(y)) < 2:
        return None
    return float(roc_auc_score(y, s))


def boot_delta(y, a, b, groups, seed=SEED, n=N_BOOT):
    y, a, b, groups = map(np.asarray, (y, a, b, groups))
    a = a.astype(float)
    b = b.astype(float)
    point = auc(y, a) - auc(y, b)
    uniq = np.unique(groups)
    idx = {g: np.flatnonzero(groups == g) for g in uniq}
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n):
        chosen = rng.choice(uniq, size=len(uniq), replace=True)
        take = np.concatenate([idx[g] for g in chosen])
        da, db = auc(y[take], a[take]), auc(y[take], b[take])
        if da is None or db is None:
            continue
        draws.append(da - db)
    lo, hi = np.percentile(np.asarray(draws, float), [2.5, 97.5])
    return float(point), float(lo), float(hi)


def load_mean(experiment, model, g):
    cols, te0 = [], None
    paths = sorted(SCORES.glob(f"{REGION}__{experiment}__{model}__g{g}__s*.npz"))
    if not paths:
        paths = sorted(SCORES.glob(f"{REGION}__{experiment}__{model}__g{g}*.npz"))
    for path in paths:
        blob = np.load(path)
        if te0 is None:
            te0 = blob["te"]
        cols.append(blob["te_s"])
    if not cols:
        return None
    return te0, np.vstack(cols)


def main():
    meta = pd.read_csv(CACHE / "meta.csv")
    sub = meta[meta.region == REGION]
    rows = []
    for g in (10, 30, 60):
        loaded = load_mean("within", "M1", g)
        if loaded is None:
            raise SystemExit(f"missing M1 scores g={g}")
        te, S = loaded
        mean_s = S.mean(0)
        y = sub.loc[te, "label"].to_numpy()
        groups = sub.loc[te, "group_id"].to_numpy()
        model_auc = auc(y, mean_s)
        best_name, best_auc, best_d = None, -1.0, None
        for cname in CONTROLS:
            ctrl = load_mean("within", cname, g)
            if ctrl is None or not np.array_equal(ctrl[0], te):
                raise SystemExit(f"missing/mismatch {cname} g={g}")
            cmean = ctrl[1].mean(0)
            ca = auc(y, cmean)
            d = boot_delta(y, mean_s, cmean, groups)
            rows.append({
                "region": REGION,
                "experiment": "within",
                "model": "M1",
                "g": g,
                "control": cname,
                "model_auc": model_auc,
                "control_auc": ca,
                "delta": d[0],
                "delta_p2.5": d[1],
                "delta_p97.5": d[2],
                "min_effect": bool(d[0] >= 0.03 and d[1] > 0),
                "best_control": False,
                "seed": SEED,
                "n_boot": N_BOOT,
            })
            if ca is not None and ca > best_auc:
                best_auc, best_name, best_d = ca, cname, d
        for r in rows:
            if r["g"] == g and r["control"] == best_name:
                r["best_control"] = True
    df = pd.DataFrame(rows)
    path = OUT / "multiregion_chile_m1_extra_paired.csv"
    df.to_csv(path, index=False)
    print(df.to_string(index=False))
    print("WROTE", path)


if __name__ == "__main__":
    main()
