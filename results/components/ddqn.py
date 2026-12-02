"""Dueling double Q-learning for one-step alert decisions.

See docs/components_implementation_notes.md. This file does not read a test split.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


class DuelingQ(nn.Module):
    def __init__(self, state_dim: int, n_actions: int = 2, hidden: int = 64):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(state_dim, hidden), nn.ReLU())
        self.value = nn.Linear(hidden, 1)
        self.advantage = nn.Linear(hidden, n_actions)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        hidden = self.body(state)
        value = self.value(hidden)
        advantage = self.advantage(hidden)
        return value + advantage - advantage.mean(dim=-1, keepdim=True)


class ReplayBuffer:
    def __init__(self, capacity: int):
        self.capacity = int(capacity)
        self.state: list[np.ndarray] = []
        self.action: list[int] = []
        self.reward: list[float] = []
        self.nxt: list[np.ndarray] = []
        self.done: list[float] = []
        self.pos = 0

    def __len__(self) -> int:
        return len(self.state)

    def push(self, state, action, reward, nxt, done) -> None:
        if len(self.state) < self.capacity:
            self.state.append(np.asarray(state, dtype=np.float32))
            self.action.append(int(action))
            self.reward.append(float(reward))
            self.nxt.append(np.asarray(nxt, dtype=np.float32))
            self.done.append(float(done))
            return
        i = self.pos % self.capacity
        self.state[i] = np.asarray(state, dtype=np.float32)
        self.action[i] = int(action)
        self.reward[i] = float(reward)
        self.nxt[i] = np.asarray(nxt, dtype=np.float32)
        self.done[i] = float(done)
        self.pos += 1

    def sample(self, n: int, rng: np.random.Generator):
        idx = rng.choice(len(self.state), size=n, replace=False)
        return (
            np.stack([self.state[i] for i in idx]),
            np.asarray([self.action[i] for i in idx], dtype=np.int64),
            np.asarray([self.reward[i] for i in idx], dtype=np.float32),
            np.stack([self.nxt[i] for i in idx]),
            np.asarray([self.done[i] for i in idx], dtype=np.float32),
        )


def reward(action: int, label: int, c_fp: float = 1.0, c_fn: float = 10.0) -> float:
    """Idle on a positive window costs c_fn. An alert on a negative window costs c_fp."""
    if action == 1 and label == 0:
        return -float(c_fp)
    if action == 0 and label == 1:
        return -float(c_fn)
    return 0.0


def ewc_penalty(net: nn.Module, fisher: dict, star: dict) -> torch.Tensor:
    loss = torch.zeros((), device=next(net.parameters()).device)
    for name, param in net.named_parameters():
        if name in fisher:
            loss = loss + (fisher[name] * (param - star[name]).pow(2)).sum()
    return loss


def fit_ddqn(
    states: np.ndarray,
    labels: np.ndarray,
    seed: int,
    passes: int = 5,
    lr: float = 1e-3,
    batch_size: int = 32,
    gamma: float = 0.0,
    ewc_lambda: float = 0.0,
    c_fp: float = 1.0,
    c_fn: float = 10.0,
    target_every: int = 50,
) -> DuelingQ:
    """Fit on the arrays passed in. The caller is responsible for passing training rows only."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    states = np.asarray(states, dtype=np.float32)
    labels = np.asarray(labels, dtype=np.int64)
    net = DuelingQ(states.shape[1])
    target = DuelingQ(states.shape[1])
    target.load_state_dict(net.state_dict())
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    buf = ReplayBuffer(capacity=max(256, len(states)))
    star = {k: v.detach().clone() for k, v in net.named_parameters()}
    fisher = {k: torch.zeros_like(v) for k, v in net.named_parameters()}
    step = 0
    n = len(states)
    for _ in range(passes):
        order = rng.permutation(n)
        for i in order:
            eps = max(0.05, 1.0 - step / max(n, 1))
            s = states[i]
            with torch.no_grad():
                q = net(torch.tensor(s).unsqueeze(0))
                action = int(q.argmax(dim=-1)) if rng.random() > eps else int(rng.integers(0, 2))
            r = reward(action, int(labels[i]), c_fp=c_fp, c_fn=c_fn)
            buf.push(s, action, r, s, 1.0)
            step += 1
            if len(buf) < batch_size:
                continue
            sb, ab, rb, nb, db = buf.sample(batch_size, rng)
            st = torch.tensor(sb)
            at = torch.tensor(ab)
            rt = torch.tensor(rb)
            nt = torch.tensor(nb)
            dt = torch.tensor(db)
            q = net(st).gather(1, at.unsqueeze(1)).squeeze(1)
            with torch.no_grad():
                nxt_act = net(nt).argmax(dim=-1)
                nxt_q = target(nt).gather(1, nxt_act.unsqueeze(1)).squeeze(1)
                y = rt + gamma * (1.0 - dt) * nxt_q
            loss = (q - y).pow(2).mean()
            if ewc_lambda:
                loss = loss + ewc_lambda * ewc_penalty(net, fisher, star)
            opt.zero_grad()
            loss.backward()
            opt.step()
            if step % target_every == 0:
                target.load_state_dict(net.state_dict())
    return net
