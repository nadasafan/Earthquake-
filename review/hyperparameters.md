# Hyperparameters set in the code that produced the reported results

Each value below is an assignment in that script. `requirements.txt` is cited only where it pins a version. If the script does not set the value, the entry is NOT FOUND. Library defaults are not filled in.

The training scripts import `torch` and do not pin a version. The pin file says it records the versions used for the saved results:

- `requirements.txt:6` — `torch==2.11.0`
- `requirements.txt:7` — `scikit-learn==1.8.0`
- `requirements.txt:3` — `scipy==1.17.0` (used by the structural causal module)

Python version: NOT FOUND in the training scripts and NOT FOUND in `requirements.txt`.

No training script selects a GPU or a CPU device. `map_location="cpu"` appears only when a saved network is loaded.

## 1. Clip TCN

Producer of the clip-protocol network, including `results/phase1e_tcn_raw_seed0.pt`: `results/phase1e_controls.py`. The 35-cluster scores are a second scoring of those weights in `results/phase1e_t2.py`; that file does not train.

| Item | Value | Where set |
|---|---|---|
| Library | PyTorch (`import torch`) | `results/phase1e_controls.py:15` |
| Library version | pin `torch==2.11.0`; not pinned in the script | `requirements.txt:6` |
| Python | NOT FOUND | |
| Hardware | NOT FOUND. Thread count `torch.set_num_threads(6)` | `results/phase1e_controls.py:45` |
| Optimizer | Adam | `results/phase1e_controls.py:181` |
| Learning rate | `1e-3` (`LR`) | `results/phase1e_controls.py:40`, used at line 181 |
| Batch size | 64 (`BATCH`) | `results/phase1e_controls.py:39`, used at line 185 |
| Epochs | 15 (`EPOCHS`); the loop runs all 15 | `results/phase1e_controls.py:38`, loop at line 188 |
| Weight decay | NOT FOUND | |
| Dropout | NOT FOUND | |
| Loss | `nn.CrossEntropyLoss()` | `results/phase1e_controls.py:182` |
| Early stopping | NOT FOUND. No validation check inside `train_tcn` | `results/phase1e_controls.py:177–202` |
| Seeds | `SEED = 0` for the raw, z-scored, and label-permuted networks. `PERM_SEED = 1` draws the permuted labels | `results/phase1e_controls.py:32–33`, calls at lines 453, 459, 469 |
| Input shape | 30 s at 100 Hz (3,000 samples) interpolated to 120 points, then a channel axis: `(batch, 1, 120)` | interpolation `results/phase1e_controls.py:41`, `256`, `283–284`; channel axis `results/phase1e_controls.py:167` |
| Channels | 1 → 16, 16 → 32, 32 → 64 | `results/phase1e_controls.py:154–156` |
| Kernel size | 7 | `results/phase1e_controls.py:154–156` |
| Dilations | 1, 2, 4 | `results/phase1e_controls.py:154–156` |

The head is attention pooling (`Conv1d` 64→64, kernel 1, then `AdaptiveAvgPool1d(1)`) and `Linear(64, 2)` at `results/phase1e_controls.py:157–158`.

## 2. Station-matched TCN (M1, M2-TCN, M3)

Producer: `results/phase3b_train.py`. The class is `phase1e_controls.TCNWithSafeAttention` (`results/phase3b_train.py:367`). Channels, kernel, and dilations are the clip network above.

| Item | Value | Where set |
|---|---|---|
| Library | PyTorch | `results/phase3b_train.py:27–28` |
| Library version | pin `torch==2.11.0`; not pinned in the script | `requirements.txt:6` |
| Python | NOT FOUND | |
| Hardware | NOT FOUND. `torch.set_num_threads(8)` and `OMP_NUM_THREADS` / `MKL_NUM_THREADS` default 8 | `results/phase3b_train.py:20–21`, `39` |
| Optimizer | Adam | `results/phase3b_train.py:368` |
| Learning rate | `1e-3` (`LR`) | `results/phase3b_train.py:57`, used at line 368 |
| Batch size | 64 for the 120-sample networks; 32 for the 3,000-sample networks | calls `results/phase3b_train.py:846–847` and `856–857` |
| Epochs | at most 15 (`EPOCHS`) | `results/phase3b_train.py:55`, loop at line 375 |
| Weight decay | NOT FOUND | |
| Dropout | NOT FOUND | |
| Loss | `nn.CrossEntropyLoss()` | `results/phase3b_train.py:369` |
| Early stopping | keep the highest validation AUC; stop after 3 epochs (`PATIENCE`) with no improvement greater than `1e-4` | `results/phase3b_train.py:56`, `391–400` |
| Seeds | `(0, 1, 2, 3, 4)` | `results/phase3b_train.py:52`, loop at line 499 |
| Input shape | M1 and M3-on-M1: `(batch, 1, 120)`. M2-TCN and M3-on-M2: `(batch, 1, 3000)` after a 4th-order 1–20 Hz zero-phase Butterworth | lengths `results/phase3b_train.py:49–51`; filter `results/phase3b_train.py:62`; channel axis `results/phase3b_train.py:357` |
| Channels, kernel, dilations | 16/32/64, kernel 7, dilations 1/2/4 | `results/phase1e_controls.py:154–156` |

The 3,000-sample validation monitor is every validation positive plus 2,000 validation negatives drawn with seed 0 (`results/phase3b_train.py:432–440`), and `use_monitor=True` only for the 3,000-sample calls (`results/phase3b_train.py:856–857`).

`results/multiregion_train.py` trains the regional waveform models with the same class and with `phase3b_train.LR`, `EPOCHS`, `PATIENCE`, and `SEEDS`. Its within-region training calls pass batch 64 for the 120-sample input and batch 32 for the 3,000-sample input (`results/multiregion_train.py:333–335`).

### M2 gradient-boosted trees

This is the non-network M2 named at the end of manuscript line 122. Producer: `results/phase3b_train.py`, function `gbm_fit`.

| Item | Value | Where set |
|---|---|---|
| Library | scikit-learn `GradientBoostingClassifier` | `results/phase3b_train.py:33`, `449` |
| Library version | pin `scikit-learn==1.8.0`; not pinned in the script | `requirements.txt:7` |
| `n_estimators` | 200 | `results/phase3b_train.py:450` |
| `learning_rate` | 0.1 | `results/phase3b_train.py:450` |
| `max_depth` | 3 | `results/phase3b_train.py:450` |
| `subsample` | 1.0 | `results/phase3b_train.py:450` |
| `random_state` | the seed | `results/phase3b_train.py:450` |
| Loss argument | NOT FOUND (no `loss=` argument) | `results/phase3b_train.py:449–451` |
| Trees kept | prefix of staged trees with the best validation AUC; update only if the gain exceeds `1e-4` | `results/phase3b_train.py:455–459` |
| Sampling | one balanced draw per seed | `results/phase3b_train.py:444–446` |
| Seeds | `(0, 1, 2, 3, 4)` through `run_gbm` | `results/phase3b_train.py:52` |

## 3. DDQN

The network class is `DuelingQ`: one hidden layer of 64, two actions (`results/components/ddqn.py:12–17`). `run_r2.py` constructs it as `DuelingQ(states.shape[1])` and does not pass `hidden`, so the hidden size stays 64 (`results/components/R/run_r2.py:121`). The state is the 64-d attention vector plus one classifier probability (`results/components/R/run_r.py:134–145` and `pack` at `149–150`).

Weight decay: NOT FOUND. Dropout: NOT FOUND. Python: NOT FOUND. GPU/CPU device: NOT FOUND.

### Run 1, the in-sample deviation

Producer: `results/components/R/run_r.py`, function `fit_ddqn_fast`. The file states that the stored seed-0 network had already seen the 42 clusters used to stop training (`results/components/R/run_r.py:31–34`).

| Item | Value | Where set |
|---|---|---|
| Library | PyTorch | `results/components/R/run_r.py:18` |
| Optimizer | Adam, learning rate `1e-3` | `results/components/R/run_r.py:196` |
| Batch size | 32 sampled transitions, after a block of 256 | sample `results/components/R/run_r.py:217`; block `204` |
| Epochs | 5 passes | `results/components/R/run_r.py:202` |
| Loss | mean squared error `(q - rt).pow(2).mean()`; the target is the reward, with no discount term | `results/components/R/run_r.py:224–225` |
| Gamma | NOT FOUND as a parameter. The backup does not multiply by gamma | `results/components/R/run_r.py:224` |
| Replay size | capacity `len(states)`. A fixed capacity is NOT FOUND | `results/components/R/run_r.py:197` |
| Target update | when `seen // 50` changes | `results/components/R/run_r.py:229–230` |
| Epsilon schedule | `max(0.05, 1.0 - seen / max(n, 1))`, computed once per 256-row block | `results/components/R/run_r.py:207` |
| Penalty weights | NOT FOUND. No EWC term in this function | `results/components/R/run_r.py:189–238` |
| Early stopping | keep the pass with the lowest validation cost | `results/components/R/run_r.py:231–237` |
| Seeds | `(0, 1, 2, 3, 4)` | `results/components/R/run_r.py:30` |

### Run 2, the reported R1 clip policy and R2 station-matched policy

Producer: `results/components/R/run_r2.py`, function `fit_sequential`. The clip classifier it reads was retrained by `results/components/R/train_clip_r2.py` (Adam `1e-3`, batch 64, 15 epochs, no validation stopping, seeds `range(5)`: `results/components/R/train_clip_r2.py:22–23`, `41–63`). The station-matched M1 weights were retrained by `results/components/R/train_m1_r2.py`, which calls `phase3b_train.train_tcn` with batch 64 and `z=False` (`results/components/R/train_m1_r2.py:60`).

| Item | Value | Where set |
|---|---|---|
| Library | PyTorch | `results/components/R/run_r2.py:14` |
| Optimizer | Adam, learning rate `1e-3` | `results/components/R/run_r2.py:126` |
| Batch size | 32 sampled transitions | `results/components/R/run_r2.py:155` |
| Epochs | tuning: `passes=1`. Final R1 fit: `passes=5`. Final R2 (M1) fit: `passes=3` | tuning `results/components/R/run_r2.py:270`, `279`; R1 `320`; R2 `451` |
| Loss | mean squared temporal-difference error `(q - backup).pow(2).mean()` | `results/components/R/run_r2.py:167` |
| Gamma values | `0.5` and `0.9` for the penalty search; `0.0` for the no-penalty learner | `results/components/R/run_r2.py:269`, `442` |
| Replay size | capacity `len(states)`. A fixed capacity is NOT FOUND | `results/components/R/run_r2.py:127` |
| Target update | when `seen // 50` changes | `results/components/R/run_r2.py:176–177` |
| Epsilon schedule | `max(0.05, 1.0 - seen / max(len(states), 1))`, computed once per event block | `results/components/R/run_r2.py:139` |
| Penalty weights | `np.unique(np.concatenate([np.logspace(2, 4, 50), [5000.0]]))`. Evaluating that expression gives 51 numbers | `results/components/R/run_r2.py:39` |
| Early stopping | NOT FOUND. `best` and `best_cost` are assigned and never used; the function returns the network after the last pass | `results/components/R/run_r2.py:134`, `178` |
| Seeds | tuning `seed=0`. Final fits use `SEEDS = (0, 1, 2, 3, 4)` | tuning `results/components/R/run_r2.py:309`, `437–439`; seeds `results/components/R/run_r2.py:37` |

The Fisher penalty is computed on the earliest half of the clusters and applied on the later half (`results/components/R/run_r2.py:255–261`, `267–279`).

## 4. Structural causal module

The reported attention-unit fits are `results/components/SC/run_sc_units.py` and the stability refits in `results/components/SC/run_sc_units_stability.py`. Both call `fit_linear_scm` in `results/components/scm.py`. This is not a gradient network.

`results/components/SC/run_sc.py` is an earlier principal-component fit. It writes `"bootstrap_events": 200` (`results/components/SC/run_sc.py:213`). That is not the bootstrap count of the attention-unit run.

| Item | Value | Where set |
|---|---|---|
| Library | SciPy `minimize`, method `L-BFGS-B` | `results/components/scm.py:7`, `56` |
| Library version | pin `scipy==1.17.0`; not pinned in the script | `requirements.txt:3` |
| Python | NOT FOUND | |
| Hardware | NOT FOUND | |
| Optimizer | `L-BFGS-B` | `results/components/scm.py:56` |
| Learning rate | NOT FOUND | |
| Batch size | NOT FOUND | |
| Epochs | NOT FOUND as an epoch count. Outer augmented-Lagrangian loops: 6. `max_iter` passed to each `minimize`: 80 | `results/components/scm.py:35`, `55–56` |
| Weight decay | NOT FOUND | |
| Dropout | NOT FOUND | |
| Loss | least squares `0.5 * trace(resid)` plus `l1 *` smooth absolute value plus the acyclicity terms | `results/components/scm.py:47–50` |
| Early stopping | NOT FOUND | |
| Seeds | stability draws use `np.random.default_rng(0)`; the counterfactual shuffle uses `default_rng(1)` | `results/components/SC/run_sc_units_stability.py:59`, `96` |
| Input | 16 unrotated attention units, highest variance, z-scored, taken from the clip TCN seed 0 | units `results/components/SC/run_sc_units.py:55–61`; weights loaded at `run_sc_units.py:36–37` |
| Penalty values | `(0.1, 0.03, 0.01, 0.003)`, passed as `l1` | `results/components/SC/run_sc_units.py:24`; same tuple `results/components/SC/run_sc_units_stability.py:24` |
| Bootstrap number | 20 event-bootstrap refits of `fit_linear_scm` at each penalty (`N_BOOT`) | `results/components/SC/run_sc_units_stability.py:25`, loop at line 66 |
| Separate counterfactual resamples | 200 (`N_CF`). These resample the Spearman check; they do not refit `W` | `results/components/SC/run_sc_units_stability.py:26`, loop at line 113 |

`fit_linear_scm` also has default `l1=0.01`, `max_iter=80`, and `rho=1.0` (`results/components/scm.py:35`). The reported calls pass `l1` and leave `max_iter` and `rho` at those defaults.

## 5. Graph models G0–G4

The reported run is `results/components/GNN/run_gnn_v2.py`. It trains `run_gnn.GraphNet` (`results/components/GNN/run_gnn.py:50–55`). The decision checkpoint is epoch 15; the best-validation state is stored and is not the decision (`results/components/GNN/run_gnn_v2.py:3–5`, `86–87`).

`GraphNet` uses `TCNWithSafeAttention` for every mode. `StationGNN` is constructed only for G1, G2, G3, and G4 (`results/components/GNN/run_gnn.py:55`). G0 averages the single-station logit differences and does not construct `StationGNN` (`results/components/GNN/run_gnn.py:63–65`).

| Item | Value | Where set |
|---|---|---|
| Library | PyTorch | `results/components/GNN/run_gnn.py:15–16` |
| Library version | pin `torch==2.11.0`; not pinned in the script | `requirements.txt:6` |
| Python | NOT FOUND | |
| Hardware | NOT FOUND. `torch.set_num_threads(2)` in the run-2 entry | `results/components/GNN/run_gnn_v2.py:178` |
| Optimizer | Adam, learning rate `1e-3` | `results/components/GNN/run_gnn_v2.py:70` |
| Batch size | 32 groups | `results/components/GNN/run_gnn.py:134` |
| Epochs | 15 (`run_gnn.EPOCHS`); the loop does not break early | `results/components/GNN/run_gnn.py:29`; run 2 loop `results/components/GNN/run_gnn_v2.py:77` |
| Weight decay | NOT FOUND | |
| Dropout | NOT FOUND in the training module. `run_gnn.dropout` is a later diagnostic function, not a training layer | `results/components/GNN/run_gnn.py:362` |
| Loss | `binary_cross_entropy_with_logits` on the group score | `results/components/GNN/run_gnn.py:154` |
| Early stopping | NOT FOUND. All 15 epochs run. Epoch 15 is the decision state; the best validation state is kept separately | `results/components/GNN/run_gnn_v2.py:77–87` |
| Seeds | `(0, 1, 2, 3, 4)` | `results/components/GNN/run_gnn.py:30`; run 2 loop `results/components/GNN/run_gnn_v2.py:186` |
| Modes | `("G0", "G1", "G2", "G3", "G4")` | `results/components/GNN/run_gnn_v2.py:22` |
| Input shape | 120-sample windows, one row per station, read as shape `(len(meta), 120)` | `results/components/GNN/run_gnn_v2.py:33` |
| TCN channels, kernel, dilations | 16/32/64, kernel 7, dilations 1/2/4 | `results/phase1e_controls.py:154–156` |
| Graph hidden size | 32, the default of `StationGNN`. The call passes `in_dim=64` and does not pass `hidden` | default `results/components/station_gnn.py:49`; call `results/components/GNN/run_gnn.py:55` |
| Gradient clip | 1.0 | `results/components/GNN/run_gnn.py:157` |

G2 is the learnable-edge mode (`learnable=(mode == "G2")` at `results/components/GNN/run_gnn.py:55`). G3 shuffles the distance adjacency. G4 passes an all-zero adjacency (`results/components/GNN/run_gnn.py:69–72`).

## 6. Synthetic control M1 and M2

### M1

`results/components/SYN/run_syn.py` does not train M1. It loads `results/components/R/run2/m1_seed{seed}.pt` (`results/components/SYN/run_syn.py:235–237`). Those weights were written by `results/components/R/train_m1_r2.py:60–67`, which uses the station-matched M1 trainer: `TCNWithSafeAttention`, Adam `1e-3`, batch 64, at most 15 epochs, patience 3, seeds 0–4, input `(batch, 1, 120)`. The synthetic script then resamples the 100 Hz trace to 120 points (`results/components/SYN/run_syn.py:49–51`).

SNR values in that script: `(0.1, 0.25, 0.5, 1.0, 2.0)` (`results/components/SYN/run_syn.py:53`).

### M2

Producer: `results/components/SYN/run_syn_m2.py`. It trains `run_gnn.fit_mode` on the 3,000-sample, 1–20 Hz trace (`results/components/SYN/run_syn_m2.py:121`). The architecture, optimizer, learning rate, batch of 32 groups, 15 epochs, loss, hidden size 32, and gradient clip are the graph section above. `fit_mode` keeps the best validation state (`results/components/GNN/run_gnn.py:166–184`), which differs from the epoch-15 decision in `run_gnn_v2.py`.

| Item | Value | Where set |
|---|---|---|
| Library | PyTorch, through `run_gnn` | `results/components/SYN/run_syn_m2.py:20`, `28` |
| Python | NOT FOUND | |
| Hardware | NOT FOUND. `torch.set_num_threads(2)` | `results/components/SYN/run_syn_m2.py:56` |
| Input shape | `(n_stations, 3000)` from the phase-3b 1–20 Hz trace | `results/components/SYN/run_syn_m2.py:1–8`, `58` |
| SNR | `(1.0,)` | `results/components/SYN/run_syn_m2.py:81` |
| Seeds in the current plan | G1 `(0, 1)`, G3 `(0, 1)`, G2 `(0,)` | `results/components/SYN/run_syn_m2.py:80` |
| G0 seeds | NOT FOUND as an assignment in this plan. A comment says G0 seeds 0 and 1 are already deposited and seeds 2–4 are not run | comment `results/components/SYN/run_syn_m2.py:78–79` |
| Weight decay, dropout | NOT FOUND | |

## Manuscript line 122

The marker is `[AUTHORS: add library and hyper-parameters]` at the end of the training-settings paragraph in `manuscript/manuscript_v4_6.md:122`.

These items are already in that paragraph, so they are not missing: Adam, learning rate 0.001, at most 15 epochs, the validation-AUC rule and the three-epoch stop at 0.0001, seeds 0–4, channels 16/32/64, kernel 7, dilations 1/2/4, and the 120-sample and 3,000-sample inputs.

These items are still absent from the paragraph, and the code does set them:

- library and version pin: PyTorch `torch==2.11.0` (`requirements.txt:6`); the gradient-boosted model is scikit-learn `scikit-learn==1.8.0` (`requirements.txt:7`)
- batch size: 64 for 120-sample networks, 32 for 3,000-sample networks (`results/phase3b_train.py:846–847`, `856–857`)
- TCN loss: `nn.CrossEntropyLoss()` (`results/phase3b_train.py:369`)
- gradient-boosted hyperparameters: `n_estimators=200`, `learning_rate=0.1`, `max_depth=3`, `subsample=1.0` (`results/phase3b_train.py:450`)

These required items are still missing because they are NOT FOUND in the code:

- Python version
- GPU or CPU device
- weight decay
- dropout
- a `loss` argument for `GradientBoostingClassifier`
