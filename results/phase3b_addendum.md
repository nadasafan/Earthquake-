# Phase 3b addendum

v9 sections 2, 3 and 5. Sections 2.1–2.3 are exploratory: they were run after the primary scores existed, and they were not used to choose the model, the epoch, or the primary lead. The event tables are inventories. Section 4 (external region) and section 6 (Zenodo) were not started.

The amended numerical condition was read after the results. The plan named no minimum effect size, and the station-only control has the same AUC as the primary model (0.510). The sentence that fits is unchanged: no evidence of a pre-onset signal beyond station and noise level.

## 2.1 Paired difference in AUC

Seed-averaged score minus the control, on the same chronological test windows. The interval is a 1,000-draw event-group bootstrap, seed 0. A positive difference means the waveform model ranks windows above that control.

| Lead | Model | Minus | Difference | Interval | Interval excludes 0 |
| ---: | --- | --- | ---: | --- | --- |
| 10 s | M1 raw 120 | station | 0.0007 | −0.0100 to 0.0112 | no |
| 10 s | M1 raw 120 | log RMS | 0.0185 | 0.0026 to 0.0364 | yes |
| 0 s | M1 raw 120 | station | 0.0067 | −0.0051 to 0.0184 | no |
| 0 s | M1 raw 120 | log RMS | 0.0225 | 0.0066 to 0.0399 | yes |
| 0 s | M3 z-score 120 | station | 0.0838 | 0.0561 to 0.1094 | yes |
| 0 s | M3 z-score 120 | log RMS | 0.0996 | 0.0708 to 0.1255 | yes |
| 0 s | M2 raw 3,000 | station | 0.0609 | 0.0395 to 0.0810 | yes |
| 0 s | M2 raw 3,000 | log RMS | 0.0767 | 0.0573 to 0.0968 | yes |
| 0 s | M3 z-score 3,000 | station | 0.1076 | 0.0792 to 0.1353 | yes |
| 0 s | M3 z-score 3,000 | log RMS | 0.1234 | 0.0943 to 0.1510 | yes |
| 0 s | gradient boosting | station | 0.1107 | 0.0818 to 0.1424 | yes |
| 0 s | gradient boosting | log RMS | 0.1265 | 0.0974 to 0.1583 | yes |

At the primary lead, M1 matches the station control. The difference from log RMS excludes 0 because log RMS sits at 0.492 and M1 sits at 0.510. Both are inside 0.02 of 0.5. At a lead of 0 s the richer models sit 0.06 to 0.13 above the station control. That is the arrival window. Source: `results/phase3b_incremental_auc.csv`.

## 2.2 Arrival-contamination curve

Same training protocol as the chronological run, at extra leads. A negative lead means the 30 s window ends after the predicted arrival, so the arrival is inside the window. Leads 0, 10, 30 and 60 s are the models already reported. Leads −10, −5, 2, 5 and 20 s were trained for this curve only. Five seeds. The AUC is the seed-averaged score. The interval is the event-group bootstrap.

| Lead | M1 raw 120 | M3 z-score 3,000 | Gradient boosting |
| ---: | --- | --- | --- |
| −10 s | 0.684 (0.659–0.709) | 0.976 (0.962–0.987) | 0.967 (0.953–0.981) |
| −5 s | 0.636 (0.616–0.658) | 0.937 (0.917–0.954) | 0.924 (0.905–0.944) |
| 0 s | 0.516 (0.506–0.527) | 0.617 (0.590–0.644) | 0.620 (0.591–0.650) |
| 2 s | 0.511 (0.502–0.519) | 0.534 (0.510–0.556) | 0.533 (0.508–0.559) |
| 5 s | 0.507 (0.500–0.516) | 0.511 (0.487–0.535) | 0.506 (0.484–0.529) |
| 10 s | 0.510 (0.502–0.519) | 0.506 (0.480–0.530) | 0.504 (0.482–0.528) |
| 20 s | 0.510 (0.502–0.520) | 0.519 (0.497–0.540) | 0.498 (0.475–0.523) |
| 30 s | 0.510 (0.502–0.518) | 0.480 (0.459–0.501) | 0.508 (0.484–0.530) |
| 60 s | 0.511 (0.503–0.520) | 0.505 (0.489–0.523) | 0.497 (0.473–0.519) |

M1 is inside 0.02 of 0.5 at every lead of 0 s or more on this grid, and outside it at −5 s and −10 s. The z-scored 3,000-sample model and the gradient-boosted model are outside the margin at −10, −5, 0 and 2 s. On this grid, 5 s is the first lead at which both are inside the margin, and both stay inside it at 10, 20, 30 and 60 s. The elevation is present when the window can contain the arrival. It is gone, under the 0.02 rule, once the window ends 5 s before the predicted arrival. Source: `results/phase3b_arrival_curve.csv`.

## 2.3 STA/LTA on the same segments

Detector: classic STA/LTA, 500 and 10,000 samples, trigger on 1.5, off 0.5. Pool: catalogue-kept pairs (M≥3, within 400 km) whose segment is readable at 100 Hz and long enough for the long-term average. That is 3,071 of 3,492 pairs.

A pair is counted as detected when a trigger onset falls in [predicted P − 10 s, predicted P + 60 s]. This is detection after the arrival, not a forecast.

- Detected: 1,024 / 3,071 (33.3%).
- Among those hits, the first trigger in the window lags the predicted arrival by a median of +4.4 s (quarter 1.1 s, three-quarter 16.6 s). 83% of the hits are after the predicted arrival.
- In the stretch from 70 to 20 minutes before the origin, the same detector fires 15,683 times in 2,559 hours, which is 6.13 triggers per hour.

| Magnitude | Distance | Pairs | Detected | Median lag | Triggers per hour in the early stretch |
| --- | --- | ---: | ---: | ---: | ---: |
| 3 ≤ M < 4 | 0–200 km | 489 | 33.9% | +2.8 s | 3.57 |
| 3 ≤ M < 4 | 200–400 km | 1,156 | 17.5% | +24.8 s | 5.09 |
| M ≥ 4 | 0–200 km | 334 | 51.8% | −0.3 s | 5.26 |
| M ≥ 4 | 200–400 km | 1,092 | 44.2% | +4.9 s | 8.63 |

The one negative median (−0.3 s) is inside the 10 s window opened around the predicted arrival. Sources: `results/phase3b_stalta_summary.json`, `results/phase3b_stalta_bins.csv`, `results/phase3b_stalta_pairs.csv`.

## 2.4 Leave-one-station-out

These tables are also in `results/phase3b_results.md`. Refits at g = 10 s. The test is every same-segment window at the held-out station.

| Station | M1 AUC | M1 seed sd | M2 raw 3,000 AUC | M2 seed sd | Windows | Positives |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ARLS | 0.503 | 0.006 | 0.474 | 0.011 | 22,023 | 266 |
| BAET | 0.520 | 0.002 | 0.513 | 0.010 | 10,556 | 116 |
| BTLS | 0.515 | 0.010 | 0.504 | 0.012 | 6,547 | 70 |
| JNKS | 0.527 | 0.009 | 0.491 | 0.018 | 43,556 | 556 |
| SHLS | 0.508 | 0.003 | 0.532 | 0.019 | 36,103 | 417 |
| TARG | 0.504 | 0.006 | 0.528 | 0.031 | 36,105 | 407 |
| TLG | 0.518 | 0.015 | 0.497 | 0.000 | 32,838 | 380 |
| Pooled | 0.494 (0.489–0.499) |  | 0.494 (0.488–0.500) |  | 187,728 | 2,212 |

Log-RMS logistic, pooled: 0.490 (0.486–0.495). The M2 pooled interval was added in this pass; the point estimate was already in `phase3b_loso_m2.csv`.

## 3. Event tables

Station-matched inventory, one row per catalogue-kept event–station pair (3,492 rows): `results/phase3b_event_table.csv` and `results/phase3b_event_table.tex`. Columns are EMSC event id, origin time, magnitude, depth, latitude, longitude, station, epicentral distance, number of kept positive windows, the 30 s window leads that survived, number of same-segment negatives, group id, and split.

Window-level prevalence uses the g = 10 positive plus the same-segment negatives.

| Split | Positives | Negatives | Prevalence | Events with a positive | Groups with a positive |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train | 1,155 | 91,785 | 0.0124 | 527 | 430 |
| Validation | 535 | 47,363 | 0.0112 | 181 | 158 |
| Test | 522 | 46,368 | 0.0111 | 173 | 165 |

Catalogue-kept pairs, including pairs that later lost the waveform: train 2,081 pairs, 633 events, 512 groups; validation 678 pairs, 193 events, 170 groups; test 733 pairs, 181 events, 172 groups. Per-station counts: `results/phase3b_event_summary_by_station.csv`. Prevalence: `results/phase3b_event_prevalence.csv` and `.tex`.

Original clips: 144 clusters, 127 before 2024-02-15 and 17 on or after it. Catalogue ids are filled for 143 clusters and blank for E0036. `results/phase0_cluster_event_table.csv` and `results/phase0_cluster_event_table.tex`.

## 5. Notebook

`Earthquake_complete_SEEPS.ipynb`. The backup hash is unchanged: `32494ec029339bade808b867f3a6d6aece95909a9cf95375b27f47d07d755610`.

- 5.1 The label code is `s <= onset <= s + WINDOW + HORIZON`. WINDOW is 30 s and HORIZON is 120 s, so the onset lies in the 150 s after the window start. Section 2 now says that.
- 5.2 Section 9 reads `RESULTS_DIR`.
- 5.3 The future-set row is displayed as `tcn_raw_cluster_swap_69pct_labels_unchanged` (AUC 0.860). The section states that 69.1% of training labels were unchanged on that cluster-level swap. The source column name in the CSV is still `tcn_raw_permuted_labels`.
- 5.4 Section 12 now records the IRIS segments, the absence of a full-day gate, the STA/LTA counts above, the single region, catalogue completeness, and the M≥3 / 400 km limit.
- 5.5 Sections 4, 6, 7, 8 and 11 are filled. M1 is the primary model. The threshold section says there is no primary-lead score to threshold, records the REINFORCE negative result, and labels Table 8 as a test-set scan. Section 7 labels the Fig. 11 analysis as a historical note on the station-confounded model. Section 8 states that EWC was not evaluated. Section 11 maps paper items to sections and files.
- 5.6 Section 9 carries both commit hashes. The manifest rebuild now keeps the Phase 3b tables and the two hashes. After Run All it has 2,925 rows, including `phase3b_model`, `phase3b_baseline`, `phase3b_dayoffset`, `phase3b_loso_m1`, `phase3b_loso_m2`, `phase3b_loso_logrms`, `phase3b_by_station`, `phase3b_by_stratum`, `phase3b_incremental`, `phase3b_arrival_curve`, `phase3b_stalta`, `phase3b_stalta_bins`, `phase3b_event_prevalence`, and `phase3b_commits`.
- 5.7 Restart and Run All with `RERUN_HEAVY = False` finished with no cell errors. The saved outputs include the renamed permutation row, the Phase 3b tables, and the manifest check. A second pass renamed `phase1e_t2_model_auc.csv` aside and executed the T2 cell. It raised `FileNotFoundError: T2 cache missing: phase1e_t2_model_auc.csv` and did not fit a model. The file was restored. No notebook cell reads `RERUN_HEAVY` to retrain, so there is no subset refit behind that flag.

## Status

| v9 item | Status |
| --- | --- |
| 2.1 Paired AUC | Done. Exploratory. |
| 2.2 Arrival curve | Done. Exploratory. |
| 2.3 STA/LTA | Done. Exploratory. Detection after the arrival. |
| 2.4 LOSO tables | In `phase3b_results.md` and in section 2.4 above. M2 pooled interval added. |
| 3.1–3.3 Event tables | Done. CSV and LaTeX. |
| 4 External region | Superseded by v10. Steps 1–3 are committed in `results/analysis_plan_multiregion.md` (`17d405271e1bf9a1fe4671894e983e19965f9522`). No new waveform has been requested. Steps 4–6 are not started. |
| 5.1–5.7 Notebook | Done. Run All saved. Second pass fails closed when the T2 cache is absent. |
| 6 Zenodo | Not started. |
