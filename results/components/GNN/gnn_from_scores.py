"""Stratum and matched AUCs from saved G0-G3 scores. Post hoc. Does not touch decision_GNN.json."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

DIAG = Path(r"D:\SEEPS\results\components\GNN\diag")
MODES = ("G0", "G1", "G2", "G3")
LABEL = "post hoc sensitivity analysis"


def auc(y, s):
    y = np.asarray(y).astype(int)
    s = np.asarray(s, dtype=float)
    if len(y) < 2 or len(np.unique(y)) < 2:
        return np.nan
    return float(roc_auc_score(y, s))


def load():
    index = pd.read_csv(DIAG / "score_index.csv")
    blocks = {}
    for mode in MODES:
        for seed in range(5):
            path = DIAG / f"scores_{mode}_seed{seed}.npz"
            if not path.exists():
                raise SystemExit(f"missing {path.name}")
            z = np.load(path)
            for key in ("validation_best", "validation_epoch15", "test_best", "test_epoch15"):
                blocks.setdefault((mode, key), []).append(z[key])
    frames = {}
    for split in ("validation", "test"):
        part = index[index.split == split].reset_index(drop=True)
        for mode in MODES:
            for which in ("best", "epoch15"):
                stacked = np.vstack(blocks[(mode, f"{split}_{which}")])
                part[f"{mode}_{which}"] = stacked.mean(axis=0)
        frames[split] = part
    return frames


def overall(frames):
    rows = []
    for split, part in frames.items():
        y = part.y.to_numpy()
        for mode in MODES:
            for which in ("best", "epoch15"):
                rows.append({
                    "split": split, "model": mode, "checkpoint": which,
                    "auc": auc(y, part[f"{mode}_{which}"]),
                    "n": int(len(part)), "n_pos": int(y.sum()),
                    "label": LABEL,
                })
    return pd.DataFrame(rows)


def strata(frames):
    rows = []
    summaries = []
    for split, part in frames.items():
        for axis in ("station_set", "hour"):
            for key, sub in part.groupby(axis, sort=False):
                y = sub.y.to_numpy()
                rec = {
                    "split": split, "axis": axis, "stratum": str(key),
                    "n": int(len(sub)), "n_pos": int(y.sum()), "n_neg": int((y == 0).sum()),
                    "label": LABEL,
                }
                for mode in MODES:
                    for which in ("best", "epoch15"):
                        rec[f"auc_{mode}_{which}"] = auc(y, sub[f"{mode}_{which}"])
                rows.append(rec)
            detail = pd.DataFrame(rows)
            sub = detail[(detail.split == split) & (detail.axis == axis)]
            for col in [c for c in sub.columns if c.startswith("auc_")]:
                ok = sub[np.isfinite(sub[col])]
                summaries.append({
                    "split": split, "axis": axis, "score": col,
                    "weighted_mean_auc": float(np.average(ok[col], weights=ok.n)) if len(ok) else np.nan,
                    "n_strata_with_auc": int(len(ok)),
                    "n_strata": int(len(sub)),
                    "n_groups_in_auc_strata": int(ok.n.sum()) if len(ok) else 0,
                    "n_groups": int(sub.n.sum()),
                    "label": LABEL,
                })
    return pd.DataFrame(rows), pd.DataFrame(summaries)


def matched(frames):
    kept = pd.read_csv(DIAG / "matched_groups.csv")
    rows = []
    for split, part in frames.items():
        rule = kept[kept.split == split]
        if rule.empty:
            continue
        keys = set(zip(rule.group_id.astype(str), rule.hour.astype(int), rule.station_set.astype(str)))
        mask = [
            (str(gid), int(hour), sta) in keys
            for gid, hour, sta in zip(part.group_id, part.hour, part.station_set)
        ]
        sub = part.iloc[np.flatnonzero(np.asarray(mask, dtype=bool))]
        y = sub.y.to_numpy()
        for mode in MODES:
            for which in ("best", "epoch15"):
                rows.append({
                    "split": split, "model": mode, "checkpoint": which,
                    "auc": auc(y, sub[f"{mode}_{which}"]) if len(sub) else np.nan,
                    "n": int(len(sub)), "n_pos": int(y.sum()) if len(sub) else 0,
                    "rule": str(rule.match_rule.iloc[0]),
                    "label": LABEL,
                })
    return pd.DataFrame(rows)


def main():
    frames = load()
    overall(frames).to_csv(DIAG / "model_auc_best_and_epoch15.csv", index=False)
    detail, summary = strata(frames)
    detail.to_csv(DIAG / "model_stratum_auc.csv", index=False)
    summary.to_csv(DIAG / "model_stratum_weighted.csv", index=False)
    matched(frames).to_csv(DIAG / "model_matched_auc.csv", index=False)
    print(overall(frames).to_string(index=False))
    print("matched")
    print(pd.read_csv(DIAG / "model_matched_auc.csv").to_string(index=False))
    print("weighted")
    print(pd.read_csv(DIAG / "model_stratum_weighted.csv").to_string(index=False))


if __name__ == "__main__":
    main()
