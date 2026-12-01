# Discrepancies

Each item is a file, a row or a count, and the value used in the manuscript.

## 1. Two STA/LTA delay figures

The 3.9 s figure is the clip protocol. `results/phase1e_summary.md` states that, for the 521 catalogue-matched clips, the STA/LTA onset minus the predicted arrival has median +3.93 s, and the absolute offset is within 10 s for 80.6% of those clips. The manuscript keeps 3.9 s and 81% and names that population in the analysis-plan amendment.

The 4.4 s figure is the station-matched set. `results/phase3b_stalta_summary.json` (`lag_median_s` 4.446, `fraction_of_hits_after_arrival` 0.830, `n_readable_pairs` 3071) is the median delay of hits inside predicted P − 10 s to predicted P + 60 s. The manuscript states that population under "STA/LTA as a trigger on the same events". The two figures are not the same set. No headline AUC changes.

## 2. Table 1 arithmetic

`results/phase3b_catalogue_excluded.csv` has 254 rows, reason `other_arrival_within_10min_before_window_end`. `results/phase3b_pair_losses.csv` has 1,280 unique pairs and one reason each: STA/LTA 824, HTTP 404 338, unreadable or bad rate 81, window outside file 37. `results/phase3b_pairs.csv` has 3,492 rows, which is 3,746 − 254. 3,492 − 1,280 = 2,212. The removals do not overlap. The master note that a pair can be removed for more than one reason is not what these files show. The table note now says the removals are sequential and each pair is counted once. The positive-window count 2,212 is unchanged.

## 3. Multi-region funnel

`results/multiregion_loss_counts.csv` accounts for every residual.

- Chile: 3,401 = 1,304 HTTP 404 + 3 unreadable + 2,094 readable; 2,094 = 1,500 STA/LTA + 4 window outside file + 590 windows.
- Anza: 1,542 = 653 + 2 unreadable + 887 readable; 887 = 367 + 3 window outside file + 517 windows.
- Turkey: 920 = 113 + 157 unreadable or bad rate + 650 readable; 650 = 28 + 622 windows. The 157 unaccounted pairs in the earlier stage table are `unreadable_or_bad_rate`.

Table 6 adds those columns and each row adds up. No unexplained residual.

## 4. Placebo definition

`results/phase3b_train.py`, `build_placebo`, sets the latest candidate to 15 minutes before the g = 10 s window and walks back in 30 s steps for up to 60 minutes, skipping a candidate if a catalogue arrival falls in that window. The segment does not extend 15 minutes past the g = 10 s window, so the placebo is earlier, not later. The Methods sentence now says that. It no longer says the times were shifted away from catalogue events in either direction.

## 5. Seed averaging

`results/phase3b_results.md` gives, for M1 at g = 10 s, a mean over seeds of 0.508 (standard deviation 0.001) and an averaged-score AUC of 0.510. `results/multiregion_primary_table.csv` and `results/phase3b_model_summary.csv` store both `auc` (the averaged score) and `auc_seed_mean`. Tables use the averaged score. Methods states that once.

## 6. Chile M1 interval

`results/multiregion_primary_table.csv` has Chile M1 at g = 10 s as 0.531055 (0.493495–0.570344). Rounded to four decimals that is 0.4935–0.5703; rounded to three decimals it is 0.493–0.570. The same endpoints are in `results/multiregion_g_curve.csv`. The manuscript uses three decimals.

The paired-difference interval in `results/paper_multiregion/table_B_within_primary.csv` (−0.010–0.046) is not the interval in `results/multiregion_paired.csv` (−0.0118–0.0402). Rechecked on 1 December 2026: `multiregion_paired.csv` (M1 vs log_rms) gives −0.011785 to 0.040230, while `table_B_within_primary.csv` gives −0.010312 to 0.045563; the M2 rows agree between the files. For the submission version the prose and Table 7 both use `table_B_within_primary.csv`, 0.014 (−0.010 to 0.046), so the text and the table agree. Both intervals include zero. This is not a change to the AUC 0.531. Listed in OPEN_ITEMS item 8.

## 7. Band-pass

`results/phase3b_train.py` builds `butter(4, [1.0, 20.0], btype="bandpass", fs=100, output="sos")` and applies `sosfiltfilt`. That is a 4th-order Butterworth band-pass at 1–20 Hz, zero-phase because the filter is run forward and back. The gradient-boosted model is `GradientBoostingClassifier(n_estimators=200, learning_rate=0.1, max_depth=3)`. Methods states both.

## Outcome category

No within-region row in `results/multiregion_paired.csv` at g = 10 s has `min_effect` true against its best control. The category remains mixed or underpowered. This is not a stop.
