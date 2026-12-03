# Component validation pre-registration

Date: 2026-12-02 (Africa/Cairo), written before any component experiment and before the test split is scored.

Sections 4 to 8 below are copied unchanged from CURSOR_COMPONENTS_v1.md.

## 4. G — Gating audit

Data: the station-matched continuous segments (positives 2,212, negatives 185,516, 881 events) and, separately, the original clip set (935 windows; 94 pre-quake).

Compute, for every lead g in {0, 10, 30, 60} s and for each split:
1. Windows entering the gate; passing STA/LTA (500/10,000 samples, on 1.5, off 0.5); passing the RMS-quantile gate; passing both; rejected by each rule (counts and percentages).
2. Events: how many events have at least one pre-event window that passes the gate (gate recall at event level), and how many are missed by the gate. List the missed events.
3. End-to-end probability of detection: P(pass gate) x TPR of the classifier, at the thresholds chosen on validation for false-alarm rates of 1, 5, and 10 alarms per station-day. Give bootstrap intervals by event.
4. Alarms per station-day, positive windows per station-hour, and events per station-day (continuous-time prevalence). Contrast with the share of positives in the original future test set (5,696 of 8,640 = 66 %) in one table.
5. Original 94 pre-quake windows: how many independent earthquakes, clusters and stations they represent, and the overlap between windows of the same event (histogram of windows per event).

Deliverables:
- `results/components/G/gate_counts.csv`, `gate_event_recall.csv`, `end_to_end.csv`, `prevalence.csv`, `original_94_events.csv`.
- **Table S1**: one row per event of the station-matched set: event ID, origin time UTC, magnitude and type, depth, latitude, longitude, catalogue (EMSC/USGS), station, epicentral distance, predicted P arrival, split, windows used, windows passing the gate, STA/LTA onset time.
- **Table S2**: the same columns for the events behind the 94 original pre-quake windows, with the number of windows per event.
- Table 22 (gate counts), Table 23 (end-to-end and prevalence), Fig. 10 (funnel from windows to alarms with counts).

Decision rule G: none (descriptive). Report all numbers, including unfavourable ones.

## 5. R — Is the gain reinforcement learning or just a threshold?

Settings: R1 = clip protocol T1 (the original Table 8 setting, 17 later clusters). R2 = station-matched test at g = 10 s (base rate 0.0111).

Cost: c = miss : false alarm. Primary c = 10 (as in the paper). Sensitivity c in {5, 20, 50}. Window-level cost as in the original, plus an event-level cost in which alarms within 60 s are merged and a miss means no alarm in the 150 s before the onset (R1) or in the 30 s window (R2).

Policies, all scored on the same classifier scores:
- P0 fixed threshold 0.5.
- P1 validation-optimal threshold: grid step 0.01, chosen on a cluster-disjoint validation set only.
- P2 test-oracle threshold (upper bound, labelled "oracle", never a claim).
- P3 Bayes threshold: isotonic calibration on validation, then cut at c/(1+c) in terms of cost.
- P4 the Dueling DDQN exactly as described in Methods (state = [latent h, probability p]; actions alert/idle; reward = false-alarm, miss, idle trade-off; EWC regulariser). Train on train clusters, early stopping on validation, 5 seeds.
- P5 a contextual bandit with the same state and reward (simpler learner).
- Trivial baselines: always silent, always alarm.

First reproduce Table 8 (P0 and the "0.71" policy: 1,870 -> 1,496; 650 -> 276; 122 misses) from the saved scores. If the 0.71 value was picked from the test cost curve, say so: it is then P2, not a policy that was learned.

Outputs: `results/components/R/policy_costs.csv` (policy, setting, c, cost, FP, FN, bootstrap CI), `policy_paired.csv` (P4 - P1, P4 - P3, P1 - P0 with paired CI), `attribution.csv` with
`share_threshold = (cost(P0) - cost(P1)) / (cost(P0) - cost(P4))`.
Table 24 (policies x cost ratio), Fig. 11 (cost curve with P0, P1, P2, P3, P4 marked and the always-silent line).

Decision rule R: RL is credited with an operational benefit only if P4 beats P1 and P3 with a paired lower bound above 0 for at least 3 of the 4 cost ratios in R1, AND beats the always-silent policy in R2. Otherwise the text says the gain is attributable to threshold selection (and, in R2, that no policy beats silence).

Expected from theory (do not tune towards it): in R2 the classifier AUC is 0.51, so every policy should be equal to always-silent. Report it as it comes out.

## 6. CL — Continual learning with a valid task sequence

The original EWC experiment used two tasks that both contained all 127 training clusters, so it was not continual learning. Replace it.

Sequence, chronological and cluster-disjoint: Task A = first third of the training clusters, Task B = second third, Task C = last third; later 17 clusters = future test. Assert the disjointness. For the station-matched set use the same idea on events (chronological thirds of the training events), provided each task has at least 100 positive windows and at least 25 events; otherwise write "underpowered" for that setting and do not run it.

Methods (same backbone, same epochs, same optimiser):
- Static: trained on A only.
- Naive fine-tuning A -> B -> C.
- EWC: lambda in {1e2, 1e3, 1e4}, chosen on a held-out slice of the earlier tasks, never on the test.
- Experience replay: buffer 5 % and 10 % of earlier tasks.
- Joint training on A+B+C (upper bound).
- Control model (station one-hot + log-RMS logistic regression) through the identical sequence (naive and joint).

Metrics after each stage on A, B, C and the future test: AUC (primary), F1 (secondary). Average accuracy, backward transfer (BWT), forgetting, forward transfer. Intervals by cluster bootstrap, 5 seeds.

Interpretation guard (script-enforced): forgetting and BWT are interpreted only for a task whose AUC after learning it exceeds the control model by at least 0.03. Otherwise write "not interpretable: the model had not learned more than the control".

Outputs: `results/components/CL/accuracy_matrix.csv`, `cl_metrics.csv`, `cl_paired.csv`. Table 25, Fig. 12 (accuracy matrices as heat-maps for naive, EWC, replay, joint, control).

Decision rule CL: continual learning is credited only if EWC or replay beats naive fine-tuning in forgetting with a paired lower bound above 0 on at least one setting, and the guard above is satisfied. Compare with replay: if replay is equal or better than EWC, say so.

## 7. SC — Structural causal module

The SCM is a linear structural-equation model over latent features (Methods). Tests:
1. **Synthetic recovery.** Simulate latent data from known DAGs (d in {8, 16}, n in {1,000; 10,000}, three noise levels, Gaussian and non-Gaussian noise). Measure structural Hamming distance, orientation accuracy and F1 of edges for: the SCM as implemented, a correlation graph, partial correlation, Granger-type lags where meaningful, and DirectLiNGAM/NOTEARS if installable (record the versions). 50 repetitions.
2. **Stability.** On the real latents, bootstrap over events (200). Report edge selection frequency and the share of edges stable at >= 80 %. Repeat across 5 seeds of the classifier.
3. **Confounder-adjusted effect (the link to the shortcut finding).** Estimate the effect of the pre-onset label on the classifier score (a) unadjusted, (b) adjusted for station and log-RMS by backdoor adjustment (covariate-adjusted logistic regression; also double machine learning with cross-fitting by cluster). State the adjusted/unadjusted ratio with intervals. Do this in the clip protocol and in the station-matched set.
4. **Counterfactual consistency.** For the SCM, intervene on each latent feature (do(z_j = z_j + delta), delta = 1 SD) and compare the predicted change in the output with the actual change from the classifier head: Spearman correlation across features and its bootstrap interval; same with a shuffled graph as the control.
5. **Negative control.** Permute the labels; the SCM must not find a stable label edge. Report the false-edge rate.

Outputs: `results/components/SC/recovery.csv`, `stability.csv`, `adjusted_effect.csv`, `counterfactual.csv`, `permutation.csv`. Table 26, Fig. 13.

Decision rule SC: the module is credited as "interpretable and stable" only if (1) its orientation accuracy beats the correlation graph by a paired lower bound above 0 in at least 6 of the 12 synthetic cells, (2) >= 50 % of edges are stable, (3) the counterfactual Spearman correlation beats the shuffled graph with lower bound above 0, and (4) the permutation false-edge rate is <= 5 %. Item 3 is reported in all cases. The text may never say that the module "identifies causes of earthquakes"; at most that it provides model-internal, observational dependencies.

## 8. GNN — Genuine multi-station experiments

Only if Phase 0 shows >= 20 test events with >= 2 co-recorded stations.

Data: for each event segment, aligned windows (same time index) from every co-recorded station (KC, KR, QZ, others if present). Label as in the main protocol (same-segment negatives, lead g = 10 s). Evaluation unit: one multi-station sample per (event or negative time); event-disjoint splits; group bootstrap.

Variants (same per-station encoder M1, 5 seeds):
- G0 no graph: per-station scores averaged.
- G0b max-pooled station scores.
- G1 StationGNN as in Eq. 18 with distance-based adjacency.
- G2 StationGNN with learnable adjacency.
- G3 StationGNN with shuffled adjacency (same degree, random pairs): negative control.
- G4 identity adjacency (self-loops only).
- Handcrafted multi-station baseline: maximum cross-correlation across station pairs within physically allowed lags + GBM.
- Controls: station-set one-hot, vector of station log-RMS, hour, day.

Also report: test with one station dropped at a time; AUC as a function of the number of stations (1, 2, 3+).

Outputs: `results/components/GNN/gnn_auc.csv`, `gnn_paired.csv`, `dropout.csv`. Table 27, Fig. 14.

Decision rule GNN: credited only if G1 or G2 beats BOTH G0 and G3 by >= 0.03 with a paired lower bound above 0, AND beats the best control by >= 0.03 with a paired lower bound above 0. Otherwise: "no evidence that inter-station coupling improves the classification beyond averaging single-station scores".

### 8b. Synthetic positive control (only if time remains)

Purpose: to show whether the pipeline (and each component) can exploit a real coherent signal when one exists. Take only negative windows from the held-out segments; label half of them at random as pseudo-positives; inject a band-limited (2-8 Hz) wavelet at lead g before the window end, with per-station amplitude set to SNR in {0.1, 0.25, 0.5, 1} of the station noise RMS and a physically consistent moveout (apparent velocity 3-8 km/s from the station geometry). Measure AUC of M1, G0, G1, G3 and the controls against SNR. Label every table and figure "synthetic positive control". State in the text that it says nothing about real earthquakes.

Outputs: `results/components/SYN/synthetic_auc.csv`, Table 28, Fig. 15.

## Amendment 1 — 2026-12-02 (Africa/Cairo)

This amendment does not change sections 4 to 8 above. It records the decisions made after the Phase 0 report.

1. Dueling DDQN, the linear structural causal module, and StationGNN as Equation 18 with a graph whose nodes are the stations of one event were not implemented in the original code. They are written as new code for this revision. That code, and unit tests that are smoke tests on training data only, are committed separately before any score is computed on a test split.

2. The original Table 8 scan is reproduced from the saved scores and classified as policy P2, an oracle on the test split. The threshold 0.71 was chosen by minimising cost on the test probabilities. It is not a learned policy.

3. RMS gate. The value 44392.19 is the 90th percentile of `rms_amp` on all 935 rows of `result/labeled_features.csv`. The recomputed percentile is 44392.192. Of these rows, 96 have `starttime` on or after 2024-02-15, the clip-protocol T1 split, and 839 are earlier. The later rows therefore enter the published percentile. The 90th percentile on the 839 earlier rows only is 45351.846. Component G reports the gate counts under both thresholds.

4. The original EWC experiment is not used as a result. Its two tasks were the two chronological halves of one training matrix and were not cluster-disjoint. Continual learning uses the disjoint sequence A, then B, then C defined in section 6.

## Amendment 2 — 2026-12-02 (Africa/Cairo)

The first linear SCM fit used an L1 weight of 0.1. Sections 4 to 8 do not state that weight. On the easy synthetic cell (8 variables, 10,000 rows, exponential noise, equal noise variance) the empty graph had a better objective than the data-generating graph, and the estimate was all zeros. The default weight is now 0.01 and the penalty is a smooth absolute value. That check used synthetic draws only. Real latent fits are reported at the fixed weights 0.1, 0.03, 0.01 and 0.003. The weight is not chosen from the real latent fits. The edge threshold 0.1 was not in the pre-registration either.

## Amendment 3 — 2026-12-03 (Africa/Cairo)

Run 1 of the station graph is not used for inference. Each positive window was cut from that station's own predicted P arrival, so a shared timestamp almost never contained two positive stations. The deposited table of groups with at least two stations has 3 positive groups in train, 1 in validation and 2 in test. Those files stay in `results/components/GNN/`. They are tagged "positive groups with >=2 stations: 3/1/2; invalid for inference". `decision_GNN.json` is not edited.

Run 2 uses one clock per event, and g = 10 s. For an event with at least two stations in `phase3b_pairs.csv`, t_ref is the earliest predicted P among those stations, minus g. The positive sample is the 30 s window that ends at t_ref, taken from every paired station whose segment covers that window and whose window is free of another catalogue arrival. A sample needs two stations. Negative samples use those same stations and the same 30 s steps from 70 minutes before t_ref until 20 minutes before t_ref. An offset is kept only when every one of those stations covers it and none has another catalogue arrival in [start − 10 min, end + 5 min). The station set of the positive sample and of each kept negative sample is therefore the same. Each sample has one hour, because every station shares t_start. A negative sample sits 20 to 70 minutes earlier, so its hour need not equal the positive sample's hour. The hour control remains a possible between-class cue. Bootstrap clusters are the event, not the old multi-event group id.

The encoder is the M1 input: 120 samples interpolated from the raw 100 Hz window, with the same grid as `phase3b_train.py`. Modes are G0, G1, G2, G3 and G4. Seeds are 0, 1, 2, 3 and 4. The optimiser is Adam at 1e-3 with gradient clip 1.0 for 15 epochs, the same budget for every mode. The decision uses epoch 15 and does not select the epoch with the highest validation AUC. That selected checkpoint is reported beside epoch 15 and is not the decision.

Controls remain the station-set one-hot, mean log-RMS, hour and day. The run-1 credit rule is unchanged, and one condition is added: on the test set the model must beat every one of those four controls by at least 0.03 with a paired lower bound above 0. Beating only the control with the highest validation AUC is not sufficient. If the test set has fewer than 40 positive groups, the run is underpowered and is not given that decision.

This amendment is committed before any run-2 score is computed. The sample counts are reported after the waveforms are cut and before training.

## Amendment 4 — 2026-12-03 (Africa/Cairo)

The 16 real latents used for the linear structural model were principal components of the 64-dimensional attention vector. Principal components are orthogonal by construction, so a linear model of the form X = X W + E has nothing to find among them. Those fits stay in `latent_l1_grid.csv` and are tagged "orthogonal by construction".

The replacement is 16 coordinates of that same attention vector, the 16 with the largest variance, with no rotation. Each coordinate is z-scored before the fit. The penalty grid stays 0.1, 0.03, 0.01 and 0.003, and the weight is still not chosen from the real latents. The twelve synthetic cells are rerun at the default weight 0.01 into `decision_SC_v2.json`. `decision_SC.json` is not edited.
