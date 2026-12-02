"""Station graph, Equation 18, with nodes equal to the stations of one event.

See docs/components_implementation_notes.md.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


def symmetric_normalize(adjacency: torch.Tensor) -> torch.Tensor:
    """D^{-1/2} (A + I) D^{-1/2}. A is square, without a batch dimension."""
    eye = torch.eye(adjacency.shape[0], dtype=adjacency.dtype, device=adjacency.device)
    filled = adjacency + eye
    degree = filled.sum(dim=-1).clamp(min=1e-6)
    scale = degree.pow(-0.5)
    return scale.unsqueeze(1) * filled * scale.unsqueeze(0)


def distance_adjacency(distance_km: np.ndarray) -> torch.Tensor:
    distance = np.asarray(distance_km, dtype=np.float64)
    off = distance[distance > 0]
    scale = float(np.median(off)) if len(off) else 1.0
    kernel = np.exp(-distance / max(scale, 1e-6))
    np.fill_diagonal(kernel, 0.0)
    return torch.tensor(kernel, dtype=torch.float32)


def shuffled_adjacency(adjacency: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """Keep the same number of off-diagonal edges and move them to random pairs."""
    n = adjacency.shape[0]
    weights = adjacency.clone()
    weights.fill_diagonal_(0)
    flat = weights.reshape(-1)
    positive = flat[flat > 0]
    out = torch.zeros_like(weights)
    if positive.numel() == 0 or n < 2:
        return out
    slots = torch.randperm(n * n - n, generator=generator)[: positive.numel()]
    eye_skip = torch.eye(n, dtype=torch.bool).reshape(-1)
    off_index = torch.arange(n * n)[~eye_skip]
    chosen = off_index[slots]
    out.reshape(-1)[chosen] = positive
    return out


class StationGNN(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 32, learnable: bool = False):
        super().__init__()
        self.encoder = nn.Linear(in_dim, hidden)
        self.message = nn.Linear(hidden, hidden)
        self.head = nn.Linear(hidden, 2)
        self.edge_proj = nn.Linear(hidden, hidden, bias=False) if learnable else None

    def adjacency(self, hidden: torch.Tensor, distance_km: np.ndarray | None) -> torch.Tensor:
        if self.edge_proj is not None:
            query = self.edge_proj(hidden)
            logits = query @ query.T
            kernel = torch.sigmoid(logits)
            kernel = kernel * (1.0 - torch.eye(kernel.shape[0], device=kernel.device))
            return kernel
        if distance_km is None:
            raise ValueError("distance adjacency requires distances")
        return distance_adjacency(distance_km).to(hidden.device)

    def forward(self, features: torch.Tensor, distance_km: np.ndarray | None = None, adjacency: torch.Tensor | None = None) -> torch.Tensor:
        hidden = torch.relu(self.encoder(features))
        if adjacency is None:
            adjacency = self.adjacency(hidden, distance_km)
        mixed = symmetric_normalize(adjacency) @ hidden
        updated = torch.relu(self.message(mixed)) + hidden
        return self.head(updated.mean(dim=0))
