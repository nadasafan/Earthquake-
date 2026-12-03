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

Run 2 does not keep that simplification for P4. The earliest half of the training clusters is the previous task. Its diagonal Fisher is the squared gradient of the temporal-difference loss. The later half is trained from those weights with the penalty. λ is chosen on the validation clusters from the 101-point grid. P5 remains the γ = 0 learner with λ = 0. A λ search that does not pass this Fisher into the loss does not apply EWC: every λ then has the same validation cost.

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

## Run notes for the policy comparison

Run 2 retrains the clip network on the first 85 of the 127 `train_past` clusters. The last 42 clusters are the validation set and were not used to fit that network. The test set is T1. P0 is the threshold 0.5. P1 and P3 are chosen on the validation clusters only. P2 remains the test-set oracle. The reward used while tuning is the false-negative cost 10; other cost ratios reuse those actions.

P4 is a dueling DDQN. The target network is copied every 50 transitions. Transitions inside a cluster stay in time order. Gamma is searched at 0.5 and 0.9. The EWC penalty uses a diagonal Fisher from the temporal-difference loss on the earliest half of the training clusters, and the later half is trained with that penalty. The deposited lambda grid has 51 values, `logspace` from 100 to 10000 in 50 steps plus 5000, at both gammas, seed 0, one pass. A comment in the script calls this a 101-point grid; the file `ddqn_tuning.csv` has 51 values per gamma. Both gammas select lambda 10000, which is the top edge of the grid. The other weights sit on a plateau near validation cost 6760, and the edge is the minimum (6414 at gamma 0.5, 6396 at gamma 0.9), so the curve has no interior minimum. The chosen gamma is the one with the lower validation cost. The final fit is 5 seeds and 5 passes. P5 keeps gamma 0 and lambda 0. The station-matched setting uses the run-2 M1 scores and the same rule.

### Appendix — run 1

The stored seed-0 raw network reproduces `p_tcn_raw`. Policy P1 uses the last 42 training clusters as its selection set. Those clusters were already inside the network's training, so the selection scores are in-sample. The Dueling DDQN and the linear bandit take one gradient step per 256 transitions, use gamma 0 and an EWC weight of 0, and stop on that same in-sample third. The test vector is the stored `p_tcn_raw`. This run is tagged "deviation: in-sample validation, gamma=0".

## Amendment 2 — linear SCM penalty

The first fit used an L1 weight of 0.1. On the easy synthetic cell (8 variables, 10,000 rows, exponential noise, equal noise variance) that weight made the empty graph score better than the data-generating graph, and the estimate was all zeros. The default weight is now 0.01 and the penalty is a smooth absolute value. This change is checked on that synthetic cell. A zero estimate is not evidence about the real latent features.

The edge threshold 0.1 was not written in the pre-registration. Real latent fits are reported at the fixed weights 0.1, 0.03, 0.01 and 0.003. None of those four is selected from the real fit.

## Synthetic positive control and training stability

The injected wavelet is 2-8 Hz on the 100 Hz trace. A center that would leave part of the packet outside the 30 s window is moved to the nearest sample that keeps the whole packet inside. The unclipped delay is still distance divided by an apparent velocity drawn from 3-8 km/s.

G0, G1, G2 and G3 share Adam at 1e-3, a gradient clip of 1.0, 15 epochs and five seeds. `clip_grad_norm_` returns the norm before the clip; that is the value printed as `grad`. The printed `score_std` is the standard deviation of the validation scores. On the synthetic run it moved from about 0.004 to about 0.36 while validation AUC stayed near one half. No variant was given a different learning rate or a different epoch count. The graph models are not judged on this environment when M1 does not detect the injected signal.

## Amendment 3 — one clock per event

Run 1 cut each positive window from that station's own predicted arrival, so groups with two or more stations contained 3, 1 and 2 positives in train, validation and test. Those files are tagged "positive groups with >=2 stations: 3/1/2; invalid for inference". Run 2, specified in Amendment 3 of the pre-registration, cuts every station of an event on t_ref = earliest predicted P minus 10 s. The decision epoch is 15. The max-validation checkpoint is reported and is not the decision. A model must beat every test control, not only the control with the best validation AUC. Fewer than 40 positive test groups makes the run underpowered.

## Amendment 4 — attention units instead of principal components

The deposited PCA fits are tagged "orthogonal by construction". The replacement latents are the 16 highest-variance coordinates of the 64-dimensional attention vector, z-scored and not rotated. The twelve synthetic cells are rerun at L1 weight 0.01 into `decision_SC_v2.json`.

## What is not claimed by these notes

Smoke tests in `results/components/test_components_smoke.py` call these modules on synthetic arrays and, for the station graph, on rows whose split is `train`. They do not score a test split.
