"""Retrain station-matched M1 at g=10 and keep train, validation and test scores."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(r"D:\SEEPS")
RES = ROOT / "results"
OUT = RES / "components" / "R" / "run2"
sys.path.insert(0, str(RES))
import phase3b_train as m1  # noqa: E402
from phase1e_controls import TCNWithSafeAttention  # noqa: E402


def latent_and_prob(net, xmem, idx):
    net.eval()
    h = np.empty((len(idx), 64), dtype=np.float32)
    p = np.empty(len(idx), dtype=np.float32)
    with torch.no_grad():
        for start in range(0, len(idx), 2048):
            sl = idx[start:start + 2048]
            xb = torch.from_numpy(np.ascontiguousarray(np.array(xmem[sl], dtype=np.float32))).unsqueeze(1)
            z = net.block3(net.block2(net.block1(xb)))
            lat = net.attention(z).squeeze(-1)
            prob = torch.softmax(net.classifier(lat), 1)[:, 1]
            h[start:start + len(sl)] = lat.numpy()
            p[start:start + len(sl)] = prob.numpy()
    return h, p


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    meta, x120, _, _ = m1.arrays()
    tr = m1.ids_primary(meta, 10, "train")
    va = m1.ids_primary(meta, 10, "validation")
    te = m1.ids_primary(meta, 10, "test")
    assert set(meta.loc[tr, "group_id"]).isdisjoint(set(meta.loc[va, "group_id"]))
    assert set(meta.loc[tr, "group_id"]).isdisjoint(set(meta.loc[te, "group_id"]))
    parts = []
    for name, idx in (("train", tr), ("validation", va), ("test", te)):
        block = meta.loc[idx, ["group_id", "event_id", "station", "t_start", "kind", "label", "log_rms"]].copy()
        block.insert(0, "role", name)
        block.insert(0, "row", idx)
        parts.append(block)
    pd.concat(parts, ignore_index=True).to_csv(OUT / "m1_rows.csv", index=False)
    print("train", len(tr), "val", len(va), "test", len(te), flush=True)
    ytr = meta.loc[tr, "label"].to_numpy().astype(np.int64)
    yva = meta.loc[va, "label"].to_numpy().astype(np.int64)
    for seed in range(5):
        dest = OUT / f"m1_seed{seed}.npz"
        if dest.exists():
            print("seed", seed, "cached", flush=True)
            continue
        print("seed", seed, flush=True)
        net, epoch = m1.train_tcn(x120, tr, ytr, va, yva, seed, False, 64, None)
        packed = {"epoch": np.array([epoch])}
        for name, idx in (("train", tr), ("validation", va), ("test", te)):
            h, p = latent_and_prob(net, x120, idx)
            packed[f"h_{name}"] = h
            packed[f"p_{name}"] = p
        np.savez_compressed(dest, **packed)
        torch.save(net.state_dict(), OUT / f"m1_seed{seed}.pt")
        print("seed", seed, "saved epoch", epoch, flush=True)
        del net
    print("done", flush=True)


if __name__ == "__main__":
    main()
