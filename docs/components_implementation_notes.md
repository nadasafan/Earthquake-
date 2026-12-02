# Component implementation notes

Date: 2026-12-02 (Africa/Cairo). Amendment 1 of `docs/components_preregistration.md` (commit e101e7f).

These notes say what the new code does and what it simplifies. They are not a result.

## Dueling DDQN (`results/components/ddqn.py`)

New code. The original notebook has no Dueling network, no DDQN, no replay buffer and no Q head.

State of one window: `s = [h, p]`, where `p` is the classifier probability and `h` is a latent vector. Actions: 0 idle, 1 alert.

Reward, with primary costs `c_fn = 10` and `c_fp = 1`:

```
r(idle, y=0) = 0
r(alert, y=1) = 0
r(alert, y=0) = -c_fp
r(idle, y=1) = -c_fn
```

The Q head is dueling. Shared body `b(s)`, value `V`, advantage `A`:

```
Q(s, a) = V(b(s)) + A(b(s), a) - mean_a A(b(s), a)
```

Double target, with target parameters `θ-`:

```
a* = argmax_a Q_θ(s', a)
y = r + γ (1 - done) Q_{θ-}(s', a*)
```

Learning uses a replay buffer, an ε-greedy policy (1.0 down to 0.05), and five seeds (0–4). The quadratic EWC penalty is implemented. For this single-task alert policy `λ = 0`, because there is no previous task. That is a simplification. `γ = 0`, because each window is one decision and the next window is not a continuation of the same episode. That is a simplification.

No DDQN hyperparameter is chosen by a search. The validation-threshold control uses the grid 0.00, 0.01, …, 1.00 (101 values), which is larger than the five DDQN fits. Both budgets are in `results/components/tuning_budget.csv`.

## Linear SCM (`results/components/scm.py`)

New code. The original notebook has no structural equation.

Columns of `X` are latent variables. The model is

```
X = X W + E,    diag(W) = 0
```

`W_ij` is the direct coefficient of column `i` on column `j`. The DAG constraint and the fit are the NOTEARS smooth acyclicity function and an L1 penalty:

```
h(W) = tr(exp(W ∘ W)) - d
loss = (1 / (2 n)) ||X - X W||^2 + λ ||W||_1 + (ρ / 2) h(W)^2 + α h(W)
```

`exp` is the power series of the matrix `W ∘ W`, truncated at 8 terms. The diagonal of `W` is held at 0. This is a simplification of a full NOTEARS solver: one augmented-Lagrangian loop with L-BFGS-B, not the reference implementation and not a guarantee of a global minimum. DirectLiNGAM is not required for the smoke test.

The module does not say that an edge is a cause of an earthquake. An edge is a model-internal coefficient.

## StationGNN (`results/components/station_gnn.py`)

New code. The original `StationGNN` connects neighbouring windows inside a minibatch. It is not used.

Equation 18, as implemented here. Nodes are the stations that have a window for the same event. `H` has one row per station.

```
A~ = D^{-1/2} (A + I) D^{-1/2}
D_ii = sum_j (A + I)_ij
H' = ReLU(A~ H W) + H
```

Distance adjacency, before the self-loops inside `A~`:

```
A_ij = exp(-d_ij / m) for i ≠ j,    A_ii = 0
```

`d_ij` is the great-circle distance in kilometres and `m` is the median of the positive distances in that event. Learnable adjacency uses a trained projection `q = H U` and `A_ij = sigmoid(q_i · q_j)` for `i ≠ j`. The graph score is the mean of `H'` over the stations of that event, then a linear two-class head.

G0 (mean of per-station scores), G3 (shuffled adjacency with the same number of off-diagonal edges) and G1/G2 use the same epoch count, the same five seeds and the same learning rate. No extra GNN grid is searched. The budget rows are in `results/components/tuning_budget.csv`.

## What is not claimed by these notes

Smoke tests in `results/components/test_components_smoke.py` call these modules on synthetic arrays and, for the station graph, on rows whose split is `train`. They do not score a test split.
