"""Edge stability and the counterfactual check on the standardised attention units.

Twenty event-bootstrap refits at each penalty. The counterfactual check is the
one in run_sc.counterfactual: a one-standard-deviation intervention, Spearman
correlation with the change in a logistic head, against a shuffled graph.
Outputs are new files. stability.csv, counterfactual.csv, decision_SC.json and
the latent grids are not rewritten.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

ROOT = Path(r"D:\SEEPS")
OUT = ROOT / "results" / "components" / "SC"
sys.path.insert(0, str(ROOT / "results" / "components"))
from scm import fit_linear_scm  # noqa: E402

EDGE = 0.1
PENALTIES = (0.1, 0.03, 0.01, 0.003)
N_BOOT = 20
N_CF = 200


def skeleton(w):
    present = np.abs(w) > EDGE
    np.fill_diagonal(present, False)
    return present


def spearman(a, b):
    if np.std(a) == 0 or np.std(b) == 0:
        return np.nan
    return float(pd.Series(a).corr(pd.Series(b), method="spearman"))


def intervene(w, j, delta):
    w_do = w.copy()
    w_do[:, j] = 0.0
    u = delta * w_do[j].copy()
    u[j] = delta
    return u @ np.linalg.inv(np.eye(w.shape[0]) - w_do)


def main():
    z = np.load(OUT / "attention_units16.npz")["z"].astype(np.float64)
    meta = pd.read_csv(ROOT / "results" / "phase1e_window_meta.csv", usecols=["split", "event_id", "positive"])
    meta = meta.loc[meta.split == "train_past"].reset_index(drop=True)
    if len(meta) != len(z):
        raise RuntimeError(f"latent rows {len(z)} != train_past windows {len(meta)}")
    ids = meta.event_id.to_numpy()
    groups = {cid: np.flatnonzero(ids == cid) for cid in pd.unique(ids)}
    keys = list(groups)
    y = meta.positive.to_numpy().astype(int)
    rng = np.random.default_rng(0)
    stable_rows = []
    cf_rows = []
    for l1 in PENALTIES:
        full = fit_linear_scm(z, l1=l1)
        present = skeleton(full)
        counts = np.zeros_like(present, dtype=float)
        for b in range(N_BOOT):
            chosen = rng.choice(len(keys), size=len(keys), replace=True)
            idx = np.concatenate([groups[keys[i]] for i in chosen])
            counts += skeleton(fit_linear_scm(z[idx], l1=l1))
            print("stability", l1, b + 1, flush=True)
        freq = counts / N_BOOT
        edges = np.argwhere(present)
        n_edges = int(len(edges))
        n_stable = int(sum(freq[i, j] >= 0.8 for i, j in edges))
        stable_rows.append({
            "representation": "16 unrotated attention units, highest variance, z-scored",
            "l1": l1,
            "bootstrap_fits": N_BOOT,
            "edge_threshold": EDGE,
            "n_edges_full_sample": n_edges,
            "n_stable_at_80": n_stable,
            "share_stable": (n_stable / n_edges) if n_edges else np.nan,
            "note": "Share of full-sample edges that reappear in at least 80% of the event bootstraps. Not a cause of an earthquake.",
        })
        pd.DataFrame(stable_rows).to_csv(OUT / "stability_units.csv", index=False)
        cf_rows.append(counterfactual(z, y, ids, full, l1))
        pd.DataFrame(cf_rows).to_csv(OUT / "counterfactual_units.csv", index=False)
        print("l1", l1, "share", stable_rows[-1]["share_stable"], flush=True)


def counterfactual(z, y, ids, w, l1):
    clf = LogisticRegression(max_iter=500, random_state=0)
    clf.fit(z, y)
    base = clf.predict_proba(z)[:, 1]
    sd = z.std(axis=0)
    rng = np.random.default_rng(1)
    shuffled = w.copy()
    off = ~np.eye(w.shape[0], dtype=bool)
    shuffled[off] = rng.permutation(w[off])
    actual, predicted, pred_s = [], [], []
    for j in range(z.shape[1]):
        changed = z.copy()
        changed[:, j] += sd[j]
        actual.append(float((clf.predict_proba(changed)[:, 1] - base).mean()))
        predicted.append(float((clf.predict_proba(z + intervene(w, j, sd[j]))[:, 1] - base).mean()))
        pred_s.append(float((clf.predict_proba(z + intervene(shuffled, j, sd[j]))[:, 1] - base).mean()))
    actual, predicted, pred_s = map(np.array, (actual, predicted, pred_s))
    point = spearman(predicted, actual)
    point_s = spearman(pred_s, actual)
    groups = {cid: np.flatnonzero(ids == cid) for cid in pd.unique(ids)}
    keys = list(groups)
    draws, draws_s = [], []
    for _ in range(N_CF):
        idx = np.concatenate([groups[keys[i]] for i in rng.choice(len(keys), size=len(keys), replace=True)])
        base_b = clf.predict_proba(z[idx])[:, 1]
        a_b, p_b, s_b = [], [], []
        for j in range(z.shape[1]):
            changed = z[idx].copy()
            changed[:, j] += sd[j]
            a_b.append((clf.predict_proba(changed)[:, 1] - base_b).mean())
            p_b.append((clf.predict_proba(z[idx] + intervene(w, j, sd[j]))[:, 1] - base_b).mean())
            s_b.append((clf.predict_proba(z[idx] + intervene(shuffled, j, sd[j]))[:, 1] - base_b).mean())
        draws.append(spearman(np.array(p_b), np.array(a_b)))
        draws_s.append(spearman(np.array(s_b), np.array(a_b)))
    draws = np.array(draws, dtype=float)
    draws_s = np.array(draws_s, dtype=float)
    red = draws - draws_s
    return {
        "representation": "16 unrotated attention units, highest variance, z-scored",
        "l1": l1,
        "spearman_scm": point,
        "spearman_scm_p2.5": float(np.nanpercentile(draws, 2.5)),
        "spearman_scm_p97.5": float(np.nanpercentile(draws, 97.5)),
        "spearman_shuffled": point_s,
        "reduction_p2.5": float(np.nanpercentile(red, 2.5)),
        "reduction_p97.5": float(np.nanpercentile(red, 97.5)),
        "head": "logistic regression on the 16 standardised attention units, fit on train_past",
        "note": "model-internal dependence, not a cause of an earthquake",
    }


if __name__ == "__main__":
    main()
