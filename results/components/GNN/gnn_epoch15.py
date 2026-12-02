"""Retest G0-G3 at the selected checkpoint and at epoch 15 with no selection.

Does not read or write decision_GNN.json.
Same budget as the deposited run: Adam 1e-3, gradient clip 1.0, 15 epochs, seeds 0-4.
Label: post hoc sensitivity analysis.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(r"D:\SEEPS\results\components\GNN")))
import run_gnn as g

OUT = g.OUT / "diag"
MODES = ("G0", "G1", "G2", "G3")


def fit_both(mode, groups, xmem, seed):
    torch.manual_seed(seed)
    net = g.GraphNet(mode)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    generator = torch.Generator()
    generator.manual_seed(seed)
    best = {k: v.detach().clone() for k, v in net.state_dict().items()}
    best_auc = -1.0
    best_epoch = 0
    train = list(groups["train"])
    val = [item for item in groups["validation"] if item["n"] >= 2]
    curve = []
    for epoch in range(g.EPOCHS):
        g.run_epoch(net, train, xmem, opt, generator, train=True)
        scores, val_auc = g.run_epoch(net, val, xmem, opt, generator, train=False)
        curve.append(float(val_auc) if np.isfinite(val_auc) else np.nan)
        print(mode, "seed", seed, "epoch", epoch + 1, "val", val_auc,
              "score_std", float(np.std(scores)), "grad", getattr(g._epoch_body, "last_grad", None),
              flush=True)
        if np.isfinite(val_auc) and val_auc > best_auc:
            best_auc = float(val_auc)
            best_epoch = epoch + 1
            best = {k: v.detach().clone() for k, v in net.state_dict().items()}
    last = {k: v.detach().clone() for k, v in net.state_dict().items()}
    return net, best, last, best_auc, best_epoch, curve


def score_split(net, state, groups, xmem, seed):
    net.load_state_dict(state)
    generator = torch.Generator()
    generator.manual_seed(seed)
    scores, _ = g.run_epoch(net, groups, xmem, opt=None, generator=generator, train=False)
    return scores


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    xmem, groups, _names = g.load_groups()
    val = [item for item in groups["validation"] if item["n"] >= 2]
    test = [item for item in groups["test"] if item["n"] >= 2]
    index_rows = []
    for split, part in (("validation", val), ("test", test)):
        for item in part:
            sta = "|".join(f"{a}.{b}" for a, b in sorted(item["stations"]))
            index_rows.append({
                "split": split, "group_id": item["group_id"], "y": item["y"],
                "n": item["n"], "hour": item["hour"], "station_set": sta,
            })
    import pandas as pd
    pd.DataFrame(index_rows).to_csv(OUT / "score_index.csv", index=False)
    curves = []
    for mode in MODES:
        for seed in g.SEEDS:
            done = OUT / f"scores_{mode}_seed{seed}.npz"
            if done.exists():
                print("skip", mode, seed, flush=True)
                continue
            net, best, last, best_auc, best_epoch, curve = fit_both(mode, groups, xmem, seed)
            for epoch, val_auc in enumerate(curve, start=1):
                curves.append({"mode": mode, "seed": seed, "epoch": epoch, "val_auc": val_auc,
                               "label": "post hoc sensitivity analysis"})
            pd.DataFrame(curves).to_csv(OUT / "epoch15_val_curve.csv", index=False)
            saved = {}
            for split, part in (("validation", val), ("test", test)):
                saved[f"{split}_best"] = score_split(net, best, part, xmem, seed)
                saved[f"{split}_epoch15"] = score_split(net, last, part, xmem, seed)
            np.savez(
                done, best_auc=best_auc, best_epoch=best_epoch,
                **saved,
            )
            print("saved", mode, seed, "best_epoch", best_epoch, "best_val", best_auc, flush=True)
            del net, best, last
    print("done", flush=True)


if __name__ == "__main__":
    main()
