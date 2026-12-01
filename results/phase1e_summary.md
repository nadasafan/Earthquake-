# Phase 1e summary

Date: 26 Nov 2026. Comment IDs: E1, E2, R1-Gate. Item 1d, the event table, and the later modelling were not run.

Controls were fit on the 127 clusters before 2024-02-15 and scored on the 17 clusters on or after that date. The two cluster sets are disjoint. Window counts match Phase 1: 84,150 windows, 75,510 train, 8,640 future, 5,696 future positives. The TCN is the network from cell 93 (channels 16/32/64, kernel 7, dilations 1/2/4, symmetric padding, one binary head), retrained here for 15 epochs, Adam at 1e-3, batch 64, seed 0. No epoch or threshold was chosen with test labels. The raw-input retrain scores ROC-AUC 0.9670 on the future set (cluster bootstrap 0.943–0.988), in line with the published 0.9667.

Tables: `results/phase1e_model_auc.csv`, `phase1e_station_rates.csv`, `phase1e_station_balanced.csv`, `phase1e_reweighted_auc.csv`, `phase1e_within_station_auc.csv`, `phase1e_same_cluster_auc.csv`, `phase1e_onset_proximity.csv`, `phase1e_within_clip_auc.csv`, `phase1e_early_arrival_auc.csv`, `phase1e_predicted_p.csv`, `phase1e_permutation_auc.csv`, `phase1e_permutation_independent.csv`. Scores for every future window are in `phase1e_t1_scores.csv`. The lead-time plot is `figures/phase1e_onset_proximity.png`.

## 1e.1 Station identity

Future-set positive rate by station, with the median window RMS:

| Station | Clips | Positive rate | Median RMS |
|---|---:|---:|---:|
| TLG | 16 | 1.000 | 232 |
| TARG | 17 | 1.000 | 1,325 |
| SHLS | 16 | 0.938 | 661 |
| ARLS | 17 | 0.820 | 1,128 |
| JNKS | 14 | 0.071 | 35,995 |
| BTLS | 16 | 0.022 | 22,603 |

The training rates are the same pattern (TARG 1.000 on 137 clips, TLG 0.998, BTLS 0.068, JNKS 0.210). A station one-hot logistic regression, fit on the training clusters, has future ROC-AUC 0.954 (bootstrap 0.925–0.980). Inside one station the score is constant, so the per-station AUC is 0.5 where both classes exist. TARG and TLG have no future negatives, so a balance that requires all six stations has nothing to draw. On the four stations that have both classes, 200 subsamples of 32 positives and 32 negatives per station give the station model AUC 0.500 on every draw.

## 1e.2 Amplitude and the z-scored network

Window log-RMS has future ROC-AUC 0.957 (bootstrap 0.923–0.985). The logistic coefficient is −1.17: lower RMS, higher probability of the positive class. Correlation of log-RMS with the label on the future set is −0.80. RMS and log-RMS give the same AUC.

Per-window z-scoring, then the same TCN schedule, gives ROC-AUC 0.839 (bootstrap 0.792–0.885).

Reweighting future negatives so their RMS histogram matches the positives covers 3,418 of 5,696 positives (60.0%); 2,278 positives sit in an RMS bin that contains no negative and receive weight 0. On the covered rows the RMS score falls to AUC 0.502. The raw TCN falls to 0.747, the z-scored TCN to 0.730, and the station model to 0.656.

The STA/LTA ratio inside the window, with the same 500 / 10,000 settings as the label, is 0 on 77.8% of windows, because the window ends before the 100 s long-term average has filled. Its AUC on all future windows is 0.521 (bootstrap 0.513–0.530). Matching on it leaves the other AUCs where they were. Restricted to windows that start at 70 s or later, where the ratio is defined (1,920 windows, 1,300 positives), the AUC is 0.751. Station medians on that subset only span 0.98 to 1.10.

The station-balanced subsample from 1e.1, applied to the waveform scores: log-RMS AUC 0.616 (0.585–0.646), raw TCN 0.563 (0.533–0.590), z-scored TCN 0.502 (0.455–0.554).

## 1e.3 Same cluster, and the same station

All 17 future clusters, and 121 of 127 training clusters, contain both a station that triggers and a station that does not. Pooled AUC on the future clusters is therefore the same number as the global AUC (raw TCN 0.967, station 0.954, clip-level onset flag 0.974). Averaged inside each cluster, the raw TCN is 0.991 and the clip flag is 0.972. That average is the quiet stations against the loud stations of one event.

Within one station, future triggering clips against non-triggering clips:

| Station | Positives | Negatives | log-RMS | Raw TCN | Z-scored TCN |
|---|---:|---:|---:|---:|---:|
| ARLS | 1,254 | 276 | 0.575 | 0.571 | 0.516 |
| BTLS | 32 | 1,408 | 0.616 | 0.327 | 0.529 |
| JNKS | 90 | 1,170 | 0.685 | 0.478 | 0.594 |
| SHLS | 1,350 | 90 | 1.000 | 1.000 | 0.518 |
| TARG | 1,530 | 0 | — | — | — |
| TLG | 1,440 | 0 | — | — | — |

The SHLS value of 1.000 is one negative clip (90 windows) against 15 triggering clips. The mean of the four defined raw-TCN values is 0.594. The mean of the z-scored values is 0.539.

Of the raw TCN's score variance on the future set, 99.8% lies between clips. For log-RMS the fraction is 99.7%. For the z-scored TCN it is 58.9%.

## 1e.4 Time until the onset

Future positives against all 2,944 future negatives, by the time from the window end to the onset. AUC of the raw TCN: onset inside the window 0.957 (129 positives), 0–10 s 0.971, 10–30 s 0.971, 30–60 s 0.971, 60–120 s 0.961. Mean raw score of those positives: 0.899, 0.930, 0.915, 0.911, 0.881, against 0.206 for the negatives. The z-scored TCN: 0.739, 0.851, 0.846, 0.841, 0.838. The bin 60–120 s before the onset scores with the bin that ends within 10 s of it.

## 1e.5 Predicted first arrival

iasp91 travel time of the earliest of p, P, Pn, Pg, Pdiff, from the catalogue origin to the station. All 521 matched clips returned a time (P 379, p 127, Pn 15). No predicted arrival falls before the clip start. The STA/LTA onset minus that arrival has median +3.93 s (25th −0.22 s, 75th +6.93 s). The absolute offset is within 10 s for 80.6% of matched clips, and the onset is earlier than the predicted arrival for 27.1%.

On the future set, 59 matched clips cover all 17 clusters and contain 5,156 positives and 154 negatives. Eight positives (0.16%) end after the predicted arrival. With a 5 s margin fixed before looking at the AUC, 269 positives (5.2%) end after the arrival minus 5 s. Removing either set leaves the AUC on this matched subset unchanged (raw TCN 0.825). The matched subset has only the 154 early within-clip negatives, so 0.825 is not the 0.967 figure, and its cluster bootstrap runs from 0.67 to 0.95.

## 1e.6 Inside one triggering clip

The future set has 4 clips, in 4 clusters, with both a positive window and a window that ends more than 120 s before the onset: 206 positives, 154 negatives. Pooled ROC-AUC, cluster bootstrap in parentheses: log-RMS 0.477 (0.071–0.849), raw TCN 0.452 (0.102–0.581), z-scored TCN 0.598 (0.428–0.720). Each interval covers 0.5.

## 1e.7 Label permutation

Copying one cluster's window-label pattern onto another cluster changes little, because a triggering clip is almost entirely positive and the onset sits near 123 s in every such clip. On the draw used for the network, 69.1% of training window labels were unchanged. Across 200 such draws the log-RMS model stayed at AUC 0.956919, and the station model stayed between 0.949 and 0.954. The raw TCN trained on one such draw scored 0.860 on the true future labels.

An independent bit per training cluster, drawn with probability equal to the training positive rate (0.646) and written onto every window of that cluster, is the null in which the label does not depend on the waveform. Over 200 draws the station model has mean future AUC 0.468 (2.5–97.5% over draws: 0.082–0.918) and the log-RMS model has mean 0.463. A one-coefficient RMS model can only reproduce the RMS ranking (AUC 0.957) or reverse it (AUC 0.043); the draws split between those two values. One raw TCN trained on one independent draw, with 56.3% accidental agreement between the random training labels and the true training labels, scored 0.303 on the true future labels.

The clip-level onset flag, which uses the label definition and is not a test-time feature, has future ROC-AUC 0.974.

## What the controls imply for a claim of anticipation

The future-set separation lines up with the station and with the station's window RMS. TLG, TARG, SHLS and ARLS are the quiet clips and the positive class. BTLS and JNKS are about twenty to thirty times higher in RMS and are almost all negative. Giving the four stations that have both classes an equal number of each class brings the station model to 0.50 and the z-scored TCN to 0.50. The raw TCN's score is constant across the windows of a clip (99.8% of its variance), and the AUC in the 60–120 s bin equals the AUC in the 0–10 s bin. The four clips that contain both an early negative and a later positive do not show a reliable within-clip ranking. The catalogue arrival sits a median of 3.9 s before the STA/LTA onset, and 8 of 5,156 future matched positives already extend past that arrival.
