# Phase 1 summary (items 1a–1c only)

Date: 26 Nov 2026. Item 1d and the event table were not run. Comment IDs: E1, E2, R1-Test.

Windows are the published builder, regenerated from `results/phase0_stalta_event_index.csv`: 30 s window, 1 s stride, onset positive when it falls in the 150 s after the window start. That file already matches the notebook counts (84,150 / 75,510 / 8,640). Splits are the date split: train_past = 127 clusters before 2024-02-15, T1 = 17 clusters on or after that date. Counts are in `results/phase1_1a_1b_counts.csv`, lead times in `results/phase1_1a_lead_time.csv`, the onset histogram in `results/phase1_onset_histogram.csv`, and the position model in `results/phase1_1c_position_baseline.csv`.

## 1a. Do positive windows contain the onset?

"Inside" means the STA/LTA onset sample lies in the 30 s window. "After the window end" means the onset is later than the last sample of the window and still inside the 120 s horizon, so the window is positive and does not contain the onset.

| Split | Positives | Onset inside the 30 s window | Onset strictly after the window end |
|---|---:|---:|---:|
| All | 54,457 | 1,993 (3.66%) | 52,464 (96.34%) |
| Train (127 clusters) | 48,761 | 1,864 (3.82%) | 46,897 (96.18%) |
| T1 (17 clusters) | 5,696 | 129 (2.26%) | 5,567 (97.74%) |

Lead time from the end of a positive window to the onset (negative would mean the onset is inside the window):

| Split | Median | 25th | 75th | Inside | 0–10 s | 10–30 s | 30–60 s | 60–120 s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| All | 48.3 s | 24.3 s | 70.9 s | 3.7% | 7.1% | 20.1% | 32.0% | 37.2% |
| Train | 48.3 s | 24.2 s | 70.9 s | 3.8% | 7.1% | 20.0% | 32.0% | 37.1% |
| T1 | 48.3 s | 25.0 s | 71.2 s | 2.3% | 7.0% | 21.1% | 32.1% | 37.4% |

The onset is inside the window for a small minority of positives. The typical positive window ends 48 s before the onset. About 11% of positives have the onset inside the window or within 10 s after it. About 37% end 60–120 s before the onset. Containing the onset is not what most of the positive class is.

Of 625 clips that have an onset, 185 have at least one window that contains it and 438 have none. Two further clips have an onset past sample 23,900, which is beyond the last window's horizon, so they contribute no positive window.

## 1b. What the negatives are, and where the onsets sit

| Split | Negatives | (i) coda, window starts after the onset | (ii) clip has no onset | (iii) window ends more than 120 s before the onset |
|---|---:|---:|---:|---:|
| All | 29,693 | 0 (0%) | 27,900 (93.96%) | 1,793 (6.04%) |
| Train | 26,749 | 0 | 25,110 (93.87%) | 1,639 (6.13%) |
| T1 | 2,944 | 0 | 2,790 (94.77%) | 154 (5.23%) |

There is no coda class. The last window starts at 89 s, and every onset is at or after 99.99 s, so no window starts after an onset.

The onset times are piled up just after 100 s. Among the 625 clips with an onset the minimum is 99.99 s (sample 9,999), the median is 123.4 s, 89.1% fall in [90, 150) s, and 70.4% fall at or after 119 s. The last analysis window ends at 119 s, so for those 70.4% the onset is after every window. The floor is the STA/LTA setting: `nlta = 10,000` samples = 100 s, and the first stored onset index is 9,999. The trigger cannot sit in the first 100 s of the clip under this characteristic function, and in this archive it usually sits about 23 s after that floor.

The 310 clips with no onset are not quiet time. All 310 sit in a time-cluster where another station does have an onset. No cluster is free of an onset. A clip-level indicator "this clip has an STA/LTA onset", which uses information item 1c forbids as a test-time feature, scores ROC-AUC 0.970 on T1 and classifies 98.2% of T1 windows correctly, because 96.8% of windows in a clip that triggers are positive and every window in a clip that does not trigger is negative.

So the negative class is mostly "this station's copy of the bundle did not trigger", and the positive class is "almost any 30 s window from a clip that did trigger". That is a clip-level separation. It is not a separation of coda from pre-event noise, because there are no coda windows.

## 1c. Position-only baseline

Feature is the window's start time inside the clip (0, 1, …, 89 s). The clip's onset time is not a feature. Models were fit on the 127 training clusters and scored on the 17 T1 clusters. Cluster bootstrap is 1,000 resamples of the 17 test clusters, model held fixed.

| Model | Train ROC-AUC | T1 ROC-AUC | T1 bootstrap 2.5–97.5% |
|---|---:|---:|---|
| Positive rate at that offset, estimated on train | 0.525 | 0.521 | 0.505–0.541 |
| Logistic regression on offset | 0.525 | 0.521 | 0.505–0.541 |
| Logistic regression on offset and offset squared | 0.524 | 0.521 | 0.505–0.541 |
| Raw offset in seconds, as a score | 0.525 | 0.521 | — |

The logistic coefficient on offset is +0.0033 per second. Train positive rate across the 90 offsets runs only from 0.591 to 0.665. On T1 it runs from 0.635 to 0.677. Position inside the clip does not carry the label. The label is which clip the window came from.

## What this does to the task statement

Decision D1 stands: the target is an STA/LTA onset, not a catalogue origin. Item 1a adds that the onset is inside the classified window for 2.3% of T1 positives and 3.7% overall; the median positive window ends 48 s before the onset. Item 1b adds that the onset clock is pinned to the 100 s LTA, that negatives are not coda, and that the negative clips are the non-triggering stations of the same bundles. Item 1c adds that a model which sees only where the window sits in the clip has AUC about 0.52. The easy signal, if there is one, is clip identity (which station triggered), not window position and not a short pre-onset interval.

Item 1d (strict label sets S0–S3 and the five-seed TCN) was not started.
