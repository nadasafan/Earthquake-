"""Linear structural equation with the NOTEARS acyclicity penalty.

See docs/components_implementation_notes.md. X = X W + E, with a zero diagonal.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize


def acyclicity(w: np.ndarray) -> float:
    """h(W) = tr(exp(W o W)) - d, with the exponential truncated at 8 terms."""
    m = w * w
    d = m.shape[0]
    term = np.eye(d)
    total = np.eye(d)
    for k in range(1, 9):
        term = term @ m / k
        total = total + term
    return float(np.trace(total) - d)


def _pack(w: np.ndarray) -> np.ndarray:
    d = w.shape[0]
    mask = ~np.eye(d, dtype=bool)
    return w[mask]


def _unpack(vec: np.ndarray, d: int) -> np.ndarray:
    w = np.zeros((d, d), dtype=float)
    w[~np.eye(d, dtype=bool)] = vec
    return w


def fit_linear_scm(x: np.ndarray, l1: float = 0.1, max_iter: int = 40, rho: float = 1.0) -> np.ndarray:
    """Return W for X = X W + E. One augmented-Lagrangian loop. Not a global solver."""
    x = np.asarray(x, dtype=float)
    n, d = x.shape
    xtx = x.T @ x / n

    def objective(vec, alpha, rho_now):
        w = _unpack(vec, d)
        resid = xtx - xtx @ w - w.T @ xtx + w.T @ xtx @ w
        loss = 0.5 * float(np.trace(resid)) + l1 * np.abs(w).sum()
        h = acyclicity(w)
        return loss + 0.5 * rho_now * h * h + alpha * h

    vec = np.zeros(d * (d - 1))
    alpha = 0.0
    rho_now = rho
    for _ in range(4):
        sol = minimize(lambda v: objective(v, alpha, rho_now), vec, method="L-BFGS-B", options={"maxiter": max_iter})
        vec = sol.x
        w = _unpack(vec, d)
        h = acyclicity(w)
        alpha = alpha + rho_now * h
        if h > 0.25:
            rho_now = min(rho_now * 10.0, 1e4)
    return _unpack(vec, d)
