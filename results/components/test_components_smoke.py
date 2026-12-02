"""Smoke tests. Training rows only. No test-split score is computed."""
from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ddqn import DuelingQ, ReplayBuffer, fit_ddqn, reward
from scm import acyclicity, fit_linear_scm
from station_gnn import StationGNN, distance_adjacency, symmetric_normalize


ROOT = Path(r"D:\SEEPS\results")


class SmokeTests(unittest.TestCase):
    def test_ddqn_shapes_and_train_update(self):
        rng = np.random.default_rng(0)
        states = rng.normal(size=(64, 5)).astype(np.float32)
        states[:, -1] = rng.random(64)
        labels = rng.integers(0, 2, size=64)
        net = fit_ddqn(states, labels, seed=0, passes=1, batch_size=16, target_every=20)
        q = net(torch.tensor(states[:4]))
        self.assertEqual(tuple(q.shape), (4, 2))
        self.assertEqual(reward(1, 0), -1.0)
        self.assertEqual(reward(0, 1, c_fn=10.0), -10.0)
        buf = ReplayBuffer(8)
        buf.push(states[0], 1, -1.0, states[0], 1.0)
        self.assertEqual(len(buf), 1)
        self.assertIsInstance(net, DuelingQ)

    def test_scm_dag_penalty_on_synthetic_train(self):
        rng = np.random.default_rng(1)
        z = rng.normal(size=(200, 4))
        # A known lower-triangular dependence, used only as synthetic training latents.
        z[:, 1] += 0.8 * z[:, 0]
        z[:, 2] += 0.5 * z[:, 1]
        w = fit_linear_scm(z, l1=0.05, max_iter=15)
        self.assertEqual(w.shape, (4, 4))
        self.assertTrue(np.allclose(np.diag(w), 0))
        self.assertLess(abs(acyclicity(w)), 0.5)

    def test_station_graph_uses_train_event_only(self):
        wins = pd.read_csv(ROOT / "phase3b_windows.csv", usecols=["event_id", "station", "split", "log_rms"])
        train = wins[wins["split"] == "train"]
        counts = train.groupby("event_id").station.nunique()
        event = counts[counts >= 2].index[0]
        block = train[train.event_id == event].drop_duplicates("station")
        self.assertTrue((block["split"] == "train").all())
        meta = pd.read_csv(ROOT / "phase0_station_metadata.csv")
        loc = meta.set_index("station")[["latitude", "longitude"]]
        names = list(block.station)
        dist = np.zeros((len(names), len(names)))
        for i, a in enumerate(names):
            for j, b in enumerate(names):
                if i == j:
                    continue
                lat1, lon1 = loc.loc[a, ["latitude", "longitude"]]
                lat2, lon2 = loc.loc[b, ["latitude", "longitude"]]
                dist[i, j] = _km(float(lat1), float(lon1), float(lat2), float(lon2))
        features = torch.tensor(block.log_rms.to_numpy()[:, None], dtype=torch.float32)
        net = StationGNN(1, hidden=8, learnable=False)
        out = net(features, distance_km=dist)
        self.assertEqual(tuple(out.shape), (2,))
        adj = distance_adjacency(dist)
        norm = symmetric_normalize(adj)
        self.assertTrue(torch.allclose(norm, norm.T, atol=1e-5))
        learned = StationGNN(1, hidden=8, learnable=True)
        learned(features).sum().backward()


def _km(lat1, lon1, lat2, lon2) -> float:
    r = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dl = np.radians(lon2 - lon1)
    h = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return float(2 * r * np.arcsin(np.sqrt(h)))


if __name__ == "__main__":
    unittest.main()
