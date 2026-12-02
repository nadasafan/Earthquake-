"""Retrain the raw clip network on the first 85 training clusters. Five seeds.

Validation is the last 42 training clusters and is not used to stop an epoch.
The T1 future clusters are scored once after training.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

ROOT = Path(r"D:\SEEPS")
RES = ROOT / "results"
OUT = RES / "components" / "R" / "run2"
sys.path.insert(0, str(RES))
from phase1e_controls import TCNWithSafeAttention  # noqa: E402

EPOCHS = 15
BATCH = 64


def latent_and_prob(net, x):
    net.eval()
    h = np.empty((len(x), 64), dtype=np.float32)
    p = np.empty(len(x), dtype=np.float32)
    with torch.no_grad():
        for i in range(0, len(x), 2048):
            xb = torch.from_numpy(np.ascontiguousarray(x[i:i + 2048])).unsqueeze(1)
            z = net.block3(net.block2(net.block1(xb)))
            lat = net.attention(z).squeeze(-1)
            prob = torch.softmax(net.classifier(lat), 1)[:, 1]
            h[i:i + len(lat)] = lat.numpy()
            p[i:i + len(prob)] = prob.numpy()
    return h, p


def train_one(x, y, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    net = TCNWithSafeAttention()
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    crit = nn.CrossEntropyLoss()
    rng = np.random.default_rng(seed)
    for epoch in range(EPOCHS):
        net.train()
        total, n = 0.0, 0
        order = rng.permutation(len(x))
        for i in range(0, len(order), BATCH):
            start = order[i:i + BATCH]
            xb = torch.from_numpy(np.ascontiguousarray(x[start])).unsqueeze(1)
            yb = torch.from_numpy(y[start].astype(np.int64))
            opt.zero_grad()
            loss = crit(net(xb), yb)
            loss.backward()
            opt.step()
            total += float(loss.item()) * len(start)
            n += len(start)
        print(f"  seed {seed} epoch {epoch+1:02d} loss {total/n:.4f}", flush=True)
    return net


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    meta = pd.read_csv(RES / "phase1e_window_meta.csv")
    stamp = meta.filename.str.extract(r"(\d{4}-\d{2}-\d{2})T(\d{2})_(\d{2})_(\d{2}\.\d+)")
    meta["t"] = pd.to_datetime(stamp[0] + "T" + stamp[1] + ":" + stamp[2] + ":" + stamp[3], utc=True)
    tr = (meta.split == "train_past").to_numpy()
    te = (meta.split == "T1_future").to_numpy()
    order = meta.loc[tr].groupby("event_id").t.min().sort_values()
    assert len(order) == 127
    train_ids = set(order.index[:85])
    val_ids = set(order.index[85:])
    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(set(meta.loc[te, "event_id"]))
    role = np.full(len(meta), "", dtype=object)
    role[tr & meta.event_id.isin(train_ids).to_numpy()] = "train"
    role[tr & meta.event_id.isin(val_ids).to_numpy()] = "validation"
    role[te] = "test"
    meta["role"] = role
    keep = meta.role != ""
    rows = meta.loc[keep, ["filename", "event_id", "station", "start_s", "window_end_s", "onset_s", "positive", "log_rms", "role"]].copy()
    rows.to_csv(OUT / "clip_rows.csv", index=False)
    x_all = np.load(RES / "phase1e_Xraw.npy", mmap_mode="r")
    x = {name: np.asarray(x_all[role == name], dtype=np.float32) for name in ("train", "validation", "test")}
    y = {name: rows.loc[rows.role == name, "positive"].to_numpy().astype(np.int64) for name in x}
    print({k: (len(v), int(y[k].sum())) for k, v in x.items()}, flush=True)
    for seed in range(5):
        dest = OUT / f"clip_seed{seed}.npz"
        if dest.exists():
            print("seed", seed, "cached", flush=True)
            continue
        net = train_one(x["train"], y["train"], seed)
        packed = {}
        for name in x:
            h, p = latent_and_prob(net, x[name])
            packed[f"h_{name}"] = h
            packed[f"p_{name}"] = p
        np.savez_compressed(dest, **packed)
        torch.save(net.state_dict(), OUT / f"clip_seed{seed}.pt")
        print("seed", seed, "saved", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
