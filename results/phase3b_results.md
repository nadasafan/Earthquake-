# Phase 3b results

Amendments A1 and A2 were committed before any of these models were trained.

- Amendment commit `e4b5cf5993c087737462e22690901067790b5338`
- Commit time `2026-11-27T16:28:18+02:00`
- Plan file, original text unchanged: `results/analysis_plan.md`
- Earlier lock: `ecdfb4dada70c13589967a1196cebcf39ad806b0`

Primary window: 30 s ending 10 s before the predicted iasp91 arrival. Windows at 0, 30 and 60 s are exploratory. Same-segment negatives are the control class. The test set is the chronological hold-out: 46,890 windows, 522 positives, 165 event-groups. The positive base rate is 0.0111. No threshold, epoch, or model was chosen on the test set.

## What was fit

Each waveform model is the published residual TCN (channels 16/32/64, kernel 7, dilations 1/2/4, symmetric padding, attention pool, one binary head). Five seeds, 0 through 4. At most 15 epochs, Adam learning rate 0.001. The kept epoch is the one with the highest validation ROC-AUC, and training stops after three epochs without an improvement of 0.0001. Youden's threshold is taken on the validation scores and is reported only as an operating point.

Imbalance, fixed before any test score: each TCN epoch uses every training positive and an equally sized draw of training negatives. The gradient-boosted model uses one such draw per seed. v8 allows weighted loss or balanced sampling; this is the balanced-sampling choice, and the ratio was not searched.

M1 is that TCN on the raw 30 s window interpolated to 120 samples, the published input. M2 is the same TCN on the 100 Hz waveform after a 1–20 Hz band-pass (3,000 samples), plus a gradient-boosted tree on eight features (log RMS, kurtosis, spectral entropy, dominant frequency, band powers 1–5, 5–10 and 10–20 Hz, and a 0.5 s / 5 s STA/LTA ratio). M3 is the per-window z-score of M1 and of the M2 waveform. The tree has no waveform to z-score.

Two implementation limits are deviations from a literal reading and were fixed before the test scores were used. The 3,000-sample epoch is chosen on every validation positive plus 2,000 validation negatives (seed 0); the reported test metrics use every test window. Placebo positives are at least 15 minutes earlier than the g = 10 window, because the downloaded segment does not extend 15 minutes past it. Leave-one-station-out refits are the raw 120-sample TCN and the raw 3,000-sample TCN at g = 10, and the log-RMS logistic. Every chronological model is also scored on the day-offset test.

## Condition

The amended success condition is met on the inequalities it states, and the estimate is the station control.

The raw 120-sample TCN at g = 10 has mean AUC 0.508 across seeds (standard deviation 0.001). The score averaged over seeds has AUC 0.510. The 95% event-group bootstrap interval is 0.502–0.519. The lower end is above 0.5.

Every named control has an absolute AUC difference from 0.5 of at most 0.02:

| Control | AUC | Interval | Distance from 0.5 |
| --- | ---: | --- | ---: |
| Station one-hot | 0.510 | 0.505–0.514 | 0.010 |
| Log RMS | 0.492 | 0.483–0.500 | 0.008 |
| Hour of day | 0.504 | 0.489–0.520 | 0.004 |
| Day of week | 0.497 | 0.489–0.506 | 0.003 |
| Placebo shift, raw TCN | 0.514 | 0.507–0.522 | 0.014 |
| Group label permutation, raw TCN | 0.500 | 0.487–0.511 | 0.000 |
| Leave-one-station-out log RMS, pooled | 0.490 | 0.486–0.495 | 0.010 |

The primary estimate, 0.510, is the station-only estimate. It sits inside the same 0.02 margin. The plan's claim sentence for a met criterion describes a signal in the pre-onset waveform. That description does not fit a result that matches the station control. The fitting claim sentence is the plan's negative one: no evidence of a pre-onset signal beyond station and noise level. The test is not underpowered (165 groups; the power calculation put a window-level AUC of 0.55 at power 0.98).

Nothing here is a prediction or a forecast. A null in these models is not a proof that no signal exists in nature.

## Primary and exploratory windows

ROC-AUC is the average of the five seed scores, then one cluster bootstrap. The mean of the five seed AUCs is shown with its standard deviation. PR-AUC near 0.011 is the base rate.

| Model | g | Mean AUC (sd) | Averaged score | 95% interval | PR-AUC | ECE |
| --- | ---: | --- | ---: | --- | ---: | ---: |
| M1 raw 120 | 10 | 0.508 (0.001) | 0.510 | 0.502–0.519 | 0.012 | 0.235 |
| M3 z-score 120 | 10 | 0.499 (0.005) | 0.500 | 0.485–0.515 | 0.012 | 0.483 |
| M2 raw 3,000 | 10 | 0.500 (0.001) | 0.499 | 0.485–0.514 | 0.011 | 0.481 |
| M3 z-score 3,000 | 10 | 0.511 (0.006) | 0.506 | 0.480–0.530 | 0.012 | 0.492 |
| M2 gradient boosting | 10 | 0.503 (0.002) | 0.504 | 0.482–0.528 | 0.011 | 0.489 |
| M1 raw 120 | 0 | 0.515 (0.008) | 0.516 | 0.506–0.527 | 0.015 | 0.390 |
| M3 z-score 120 | 0 | 0.593 (0.009) | 0.593 | 0.566–0.619 | 0.101 | 0.460 |
| M2 raw 3,000 | 0 | 0.569 (0.005) | 0.570 | 0.552–0.590 | 0.025 | 0.459 |
| M3 z-score 3,000 | 0 | 0.614 (0.005) | 0.617 | 0.590–0.644 | 0.138 | 0.421 |
| M2 gradient boosting | 0 | 0.618 (0.007) | 0.620 | 0.591–0.650 | 0.110 | 0.437 |
| M1 raw 120 | 30 | 0.507 (0.003) | 0.510 | 0.502–0.518 | 0.012 | 0.272 |
| M3 z-score 120 | 30 | 0.502 (0.004) | 0.505 | 0.487–0.523 | 0.011 | 0.486 |
| M2 raw 3,000 | 30 | 0.505 (0.003) | 0.503 | 0.488–0.518 | 0.011 | 0.484 |
| M3 z-score 3,000 | 30 | 0.503 (0.021) | 0.480 | 0.459–0.501 | 0.012 | 0.492 |
| M2 gradient boosting | 30 | 0.504 (0.003) | 0.508 | 0.484–0.530 | 0.011 | 0.485 |
| M1 raw 120 | 60 | 0.506 (0.005) | 0.511 | 0.503–0.520 | 0.012 | 0.317 |
| M3 z-score 120 | 60 | 0.502 (0.007) | 0.502 | 0.484–0.522 | 0.012 | 0.484 |
| M2 raw 3,000 | 60 | 0.499 (0.003) | 0.500 | 0.486–0.515 | 0.011 | 0.488 |
| M3 z-score 3,000 | 60 | 0.501 (0.003) | 0.505 | 0.489–0.523 | 0.011 | 0.479 |
| M2 gradient boosting | 60 | 0.504 (0.008) | 0.497 | 0.473–0.519 | 0.012 | 0.492 |

At g = 10, 30 and 60 every model is inside the 0.02 margin of 0.5, including the full-rate TCN and the spectral features. The 120-sample input is not hiding a signal that the 3,000-sample input can see.

At g = 0 the z-scored networks and the gradient-boosted features rise to 0.57–0.62, and the full-rate raw network rises to 0.570. The raw 120-sample network stays at 0.516. A separation that is present when the window ends at the predicted arrival, and absent when the window ends 10 s or more earlier, is early-arrival contamination. The iasp91 time precedes the STA/LTA trigger by a median 3.9 s, so a g = 0 window can contain the first motion. That is detection of the arrival, not anticipation.

The g = 0 elevation is larger for closer events. For the z-scored 3,000-sample network the AUC is 0.832 within 200 km (11,511 windows, 129 positives) and 0.551 from 200 to 400 km. The gradient-boosted model is 0.821 and 0.549 on the same split. The primary raw network at g = 10 is 0.513 within 200 km and 0.510 beyond it. Magnitude splits at g = 10 are 0.508 below magnitude 4 and 0.515 at magnitude 4 and above.

Calibration is poor on purpose of the training balance. Expected calibration error for the primary model is 0.235, and for the z-scored and full-rate models it is about 0.42–0.49. The scores rank windows; they are not frequencies of events. At the validation Youden threshold the primary model has sensitivity 0.27 and specificity 0.75.

## Stations, on the chronological test

Primary raw 120-sample model, g = 10. Positive counts are small at BTLS.

| Station | AUC | Windows | Positives |
| --- | ---: | ---: | ---: |
| ARLS | 0.532 | 6,979 | 85 |
| BAET | 0.519 | 9,467 | 104 |
| BTLS | 0.555 | 1,735 | 18 |
| JNKS | 0.525 | 7,934 | 95 |
| SHLS | 0.521 | 6,786 | 71 |
| TARG | 0.506 | 7,324 | 77 |
| TLG | 0.525 | 6,665 | 72 |

BAET had no training positives in the chronological split. Its g = 10 AUC is 0.519. At g = 0 the z-scored 3,000-sample model reaches 0.695 at BAET, 0.695 at TARG, and 0.639 at JNKS, and 0.511 at SHLS. The arrival-window score is not confined to one station, and it is not uniform.

## Day-offset test

Same trained models, scored on the event-day positive and the day-offset negatives (2,267 windows, 522 positives at g = 10).

| Model | g | AUC | Interval |
| --- | ---: | ---: | --- |
| M1 raw 120 | 10 | 0.475 | 0.465–0.487 |
| M3 z-score 120 | 10 | 0.493 | 0.475–0.513 |
| M2 raw 3,000 | 10 | 0.496 | 0.480–0.511 |
| M3 z-score 3,000 | 10 | 0.510 | 0.482–0.537 |
| M2 gradient boosting | 10 | 0.491 | 0.467–0.515 |
| M3 z-score 120 | 0 | 0.592 | 0.560–0.620 |
| M2 raw 3,000 | 0 | 0.568 | 0.549–0.588 |
| M3 z-score 3,000 | 0 | 0.614 | 0.583–0.642 |
| M2 gradient boosting | 0 | 0.615 | 0.586–0.647 |

The g = 0 models keep their AUC on this set because the positive is still the event-day window that can contain the arrival, and the negatives are other days. The g = 10 models do not. The primary model's day-offset interval lies below 0.5.

## Leave-one-station-out

These two tables are the refits. They are also `results/phase3b_loso_m1.csv` and `results/phase3b_loso_m2.csv`.

Log-RMS logistic, pooled across held-out stations: AUC 0.490 (0.486–0.495), inside the margin.

Raw 120-sample TCN at g = 10, refit without each station. The test here is every same-segment window at the held-out station, not only the chronological slice.

| Station | M1 AUC | M1 windows | M2 raw 3,000 AUC |
| --- | ---: | ---: | ---: |
| ARLS | 0.503 | 22,023 | 0.474 |
| BAET | 0.520 | 10,556 | 0.513 |
| BTLS | 0.515 | 6,547 | 0.504 |
| JNKS | 0.527 | 43,556 | 0.491 |
| SHLS | 0.508 | 36,103 | 0.532 |
| TARG | 0.504 | 36,105 | 0.528 |
| TLG | 0.518 | 32,838 | 0.497 |
| Pooled | 0.494 (0.489–0.499) | 187,728 | 0.494 (0.488–0.500) |

## Where the files are

Model scores: `results/phase3b_scores/`. Summary tables: `phase3b_model_summary.csv`, `phase3b_baseline_by_g.csv`, `phase3b_by_station.csv`, `phase3b_by_stratum.csv`, `phase3b_dayoffset_auc.csv`, `phase3b_loso_m1.csv`, `phase3b_loso_m2.csv`, `phase3b_loso_logrms.json`. The exploratory paired-AUC test, the arrival-lead curve, and the STA/LTA counts are in `phase3b_addendum.md`. Waveform cache: `continuous/phase3b_cache/`.
