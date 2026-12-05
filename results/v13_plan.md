# Post-arrival detection (v13)

Locked before any model in this phase is trained. This file is the pre-specification for the post-arrival detection analysis. No number in a later result file may change a rule written here. The hard stop for experiments is 07 Dec 2026 12:00 (Africa/Cairo). This phase uses station-matched segments already on disk. It does not request new waveforms.

This phase tests detection shortly after the P arrival. It does not test forecasting. The arrival time is the iasp91 P arrival already stored on the Phase 3b pair table (catalogue origin and depth). Reports, figure labels, and code comments in this phase do not use the words "predict" or "precursor".

## 0. Rules

- This plan, including the success criteria in section 6, is committed before any model is trained.
- The Phase 3b split is kept exactly: the `split` column already on the Phase 3b windows. That table has 430 train, 158 validation, and 165 test groups, with the 10 min embargo already applied. Groups are not reassigned. Test groups are not read until the final scoring run of that configuration. Epoch choice, early stopping, and the choice of the best control use validation groups only.
- Every number in the report is written by a script into `results/v13_manifest.csv`. No hand-typed numbers.
- All results are reported, including negative ones. Criteria are not changed after any test score is computed.
- If the hard stop is missed, partial results are reported and every unfinished item is marked not run.

## 1. Data

Station-matched segments already in `continuous/phase3b`: 70 min before to 5 min after the catalogue origin, 100 Hz, HHZ, seven stations.

Positives, new for this phase: a 30 s window that ends `tau` seconds after the iasp91 P arrival, for `tau` in {1, 2, 3, 5, 10}. The window contains the first `tau` seconds after that arrival. One positive per kept pair and `tau`.

Negatives: the Phase 3b same-segment negatives (20 to 70 min before the origin, same station, hour, and trace; no catalogue event inside the Phase 3b exclusion; no STA/LTA trigger within ±5 min) and the Phase 3b day-offset negatives. A pair dropped at a given `tau` takes its negatives out of that `tau` only.

Exclusion: drop a pair at that `tau` when another catalogue arrival falls inside the positive window `[t_start, t_end)`. The pair's own arrival does not count. After the drop, the count of remaining positives that contain another catalogue arrival must be 0. The number dropped is reported.

Inventory, written to the manifest: positives per `tau`, per station, per distance bin (`<=100`, `100–200`, `200–400` km), and per magnitude bin (`M<4`, `M>=4`).

The 120-sample waveform is the raw 30 s trace resampled to 120 points on a uniform grid, the same grid as Phase 3b. The 3,000-sample waveform is the Phase 3b band-pass (Butterworth, 4th order, 1–20 Hz). Features for the gradient-boosted model are the Phase 3b feature vector.

## 2. Models

Phase 3b fitting code is reused. For each `tau` and seeds 0, 1, 2, 3, 4:

- M1: TCN, 120-sample input, raw.
- M3: the same TCN, each window z-scored.
- M2-TCN: 3,000-sample band-passed input, raw and z-scored.
- M2-GBM: gradient-boosted trees on the Phase 3b features.
- B1: maximum classic STA/LTA ratio inside the window. Short-term 500 samples, long-term 10,000 samples, computed on the segment so the long-term average has history before the window. This score is not trained.
- B2, only if SeisBench is already installed: PhaseNet or EQTransformer, pretrained weights, maximum P probability on the same window. Version and weight name are reported. Nothing is installed to obtain B2.
- Controls, no waveform shape: station one-hot, log-RMS, hour of day, day of week. Logistic regression, same fitting code as Phase 3b.

Imbalance, epoch cap, learning rate, patience, and the 3,000-sample validation monitor match Phase 3b (`results/phase3b_train.py`). The gradient-boosted model uses one balanced draw per seed and keeps the staged prefix with the best validation ROC-AUC. No hyperparameter is chosen on a test group.

Primary model: M3, 120-sample, z-scored. Primary `tau` = 3 s. Every other model and `tau` is secondary.

## 3. Metrics

Test groups. Group bootstrap, 1,000 resamples, seed 0. The ROC-AUC of a multi-seed model uses the mean score across seeds.

1. ROC-AUC per model and `tau`, with the 95% interval. Paired AUC difference against the best control and against B1, same resample for both scores.
2. Detection delay. For each test pair, slide a 30 s window with a 1 s stride. The window end runs from 10 s before the iasp91 P arrival to 60 s after it. The alert time is the end of the first window whose score exceeds the threshold. The threshold is set on the same-segment negatives of the train and validation groups so that the false-alarm rate is at most 1 per hour. Test groups are not used to set it. A pair with no alert by the end of the scan is assigned an alert time 60 s after the arrival. The reported delay is alert time minus the iasp91 P arrival. Median and interquartile range per model, and the same quantities for B1 at its own 1-per-hour threshold. Hit rate within 10 s, 30 s, and 60 s, over all test pairs.
3. False alarms per hour at that fixed threshold, on the test-group same-segment negatives and on the test-group day-offset negatives. Each kept 30 s negative contributes 30 s of exposure.
4. Strata: ROC-AUC by distance bin, magnitude bin, and station. Leave-one-station-out for M3 at `tau` = 3 s, using the Phase 3b leave-one-station-out split rule on the v13 windows.
5. Placebo and permutation, on the primary model at `tau` = 3 s, same construction as Phase 3b. Placebo windows end at least 15 min before the real positive and contain no other catalogue arrival. Permutation reassigns train and validation labels by donor group. Test labels stay as recorded.

False-alarm versus hit-rate curve: a grid of target rates on the train and validation negatives, applied unchanged to the test scan. The hit rate on the curve is the fraction of test pairs with delay at most 60 s.

## 4. Primary analysis

Primary endpoint: paired ROC-AUC difference, at `tau` = 3 s, between M3 and the best of {station one-hot, log-RMS, B1}.

The best control is the member of that set with the highest validation ROC-AUC. Ties break in the order station one-hot, log-RMS, B1. The choice is written to the manifest before any test score of M3 is computed. The comparison against B1 is always reported, including when B1 is the best control.

Power, before any model is trained. Using the `tau` = 3 s test-group sizes (labels and group ids as the design only; simulated scores, not model scores): independent Gaussian scores, control centred at ROC-AUC 0.5, model centred at 0.5 + D. For each D on a fixed grid, 200 simulations, each with a 1,000-draw group bootstrap. Report the smallest D at which the lower bound of the 95% interval of the paired difference exceeds 0.03 in at least 80% of simulations, and the smallest D at which that happens in at least 95% of simulations.

## 5. Optional replication

Only after section 7 is complete and section 6 has passed: repeat `tau` = 3 s on one other region whose waveforms are already on disk, Chile first, then Turkey. No new download in this phase.

## 6. Success criteria

The result is a "positive" only if all of the following hold at `tau` = 3 s.

1. Primary model ROC-AUC is at least 0.65, and the lower bound of the 95% interval of the paired difference from the best control is greater than 0.03, and the lower bound of the 95% interval of the paired difference from B1 is greater than 0.03.
2. The median alert time of the primary model is earlier than the median alert time of B1 at the same false-alarm rate. The compared quantity is the median of the paired delay difference (primary minus B1). Its 95% group-bootstrap interval excludes zero and lies below zero.
3. The placebo ROC-AUC and the permutation ROC-AUC are each within 0.02 of 0.5 (absolute difference at most 0.02).
4. The primary-model ROC-AUC is at least 0.60 in at least two distance bins, and the leave-one-station-out ROC-AUC is at least 0.60 for at least 5 of the 7 stations.

If any criterion fails, the result is "not established" and the failed criteria are named. Thresholds are not revised afterwards.

## 7. Deliverables

- `results/v13_manifest.csv`
- `results/v13_tables.md` for metrics 3.1 to 3.5
- Figures: ROC-AUC versus `tau` for every model and control that was run; alert-time distributions; false-alarm versus hit-rate curve
- A methods and results section of about 600 words, `results/v13_section.md`, with every number taken from the manifest by the report script
- `results/v13_deviations.md`
- The commit hash of this plan and the commit hash of the final run

## 8. Priority

Stop at the hard stop. Keep finished work. Unfinished items are marked not run.

1. This plan, then the power report.
2. `tau` = 3 s only: M3, the four controls, B1, placebo, permutation, and the manifest rows for those runs.
3. Detection delay and false-alarm analysis.
4. Other values of `tau`, strata, and leave-one-station-out.
5. B2, only if SeisBench is already installed.
6. Section 5 replication, only if every item above is finished and section 6 passed.

## 9. Manuscript

Insertion into the manuscript is left to the author after these results exist. This phase writes `results/v13_section.md` and does not edit the manuscript. Existing manuscript paragraphs stay. If section 6 passes, the section file includes one sentence the author can add to the Abstract and the Conclusion: the classifier alerts earlier than STA/LTA at the same false-alarm rate, and the result is detection after the P arrival. If any criterion fails, the section states "not established", names the failed criterion, and does not offer an Abstract or Conclusion sentence beyond "not established".
