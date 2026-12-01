# Phase 0 audit

Date: 26 Nov 2026. Scope: inspection only. Raw Mini-SEED files and source CSVs were not modified. This file answers Phase 0 of `CURSOR_INSTRUCTIONS_v2.md` and section B of `CURSOR_ADDENDUM_v3.md`.

Comment IDs this audit informs: E1, E2, E3, R1-Abs1, R1-Data, R1-Test, R1-Gate, R1-RL, R1-CL, R1-GNN.

Numbers below are copied from `results/phase0_local_stats.json`, `results/phase0_stalta_event_index.csv`, `results/phase0_catalogue_matches.csv`, and `results/phase0_catalogue_event_summary.csv`, which were produced by `results/phase0_local_audit.py` and `results/phase0_finish.py`. The published window counts were recomputed from the Mini-SEED with the notebook’s STA/LTA settings and match the saved notebook outputs exactly.

## What is in the archive

There is one notebook, `Earthquake_complete_SEEPS.ipynb` (identical copy under `result/`). There is no separate Python training script. The 935 seed clips live in `datasete/train/`. A later set of 212 clips lives in `datasete/test/`. Every one of the 1,147 Mini-SEED files is a 240.0 s, 24,000-sample, 100 Hz, HHZ snippet. The longest file in the archive is 240 s. There is no day-long or continuous stream.

`result/train_events.csv` is empty (1 byte). `result/labeled_test_features.csv` is empty (1 byte). `Comments_Nature.docx` is not in the repo. No CSV contains magnitude, depth, latitude, longitude, or epicentral distance.

## 1. Where the 8,640 and 75,510 windows come from

They are built in notebook cells 91 and 101 (the two cells are the same builder). Cell 57 is the same builder without the date split. Saved cell outputs:

- Cell 57, all 935 files: 84,150 windows, 54,457 positive and 29,693 negative.
- Cell 91 / 101, split date 2024-02-15: 839 files before the date give 75,510 windows (26,749 negative, 48,761 positive); 96 files on or after the date give 8,640 windows (2,944 negative, 5,696 positive).

Recomputing STA/LTA on the 935 train files and applying the same loop reproduces those six counts exactly (`matches_cell57`, `matches_cell91_train`, and `matches_cell91_test` are all true).

Parameters in those cells:

| Quantity | Value |
|---|---|
| Sampling rate | 100 Hz |
| File length used | 24,000 samples (240 s). `MAX_LEN` is 60,000, so nothing is truncated |
| Window length | 3,000 samples = 30 s |
| Stride | 100 samples = 1 s |
| Overlap | 29 s (96.7% of the window) |
| Label horizon | 12,000 samples = 120 s |
| Windows per file | `(24000 − 3000 − 12000) / 100 = 90`. All 935 files produce 90 windows |
| Model input | the 30 s window is linearly interpolated to **120 samples** (`INPUT_LEN = 120`) |

839 × 90 = 75,510 and 96 × 90 = 8,640.

The positive label is `i <= event_index <= i + 3000 + 12000`, where `event_index` is the first STA/LTA onset from cell 55 (`nsta=500`, `nlta=10000`, `trigger_on=1.5`, `trigger_off=0.5`). A window is positive when that onset falls inside the 30 s window or up to 120 s after the window starts. The onset can sit inside the window that is labeled positive.

Task A and Task B are not a second extraction. Cell 103 and cell 108 set `nA = len(ytr) // 2`, so each task is 37,755 windows. 37,755 is not a multiple of 90 (90 × 419 = 37,710, remainder 45). The cut falls 45 windows into one source file, and the 30 s windows on either side of the cut overlap by 29 s.

The file order that reproduces the published Task A / Task B class counts is the row order of `labeled_features.csv`:

- Task A: 2,213 negative, 35,542 positive (94.1% positive)
- Task B: 24,536 negative, 13,219 positive (35.0% positive)
- Boundary file, shared by both tasks: `KR.JNKS.00.HHZ_2024-01-24T21_48_48.518_2024-01-24T21_52_48.518.mseed`

A time-sorted order does not reproduce those class counts (time-sorted Task A is 13,481 / 24,274). The code comment says the split is chronological. The order that matches the published counts is the CSV order, which begins with KC.TARG files and is not sorted by time.

### 12,000 samples versus 120 samples

The manuscript says the model consumes “the final 120 s, 12,000 samples” of each record. In the cells that produced the 8,640-window result, 12,000 is the label horizon, and the tensor the network sees is 120 interpolated points taken from a 30 s window. Cell 113, which printed the reported attribution numbers (z = 2.63, p = 0.035, top-3 share 66.2%), divides that 120-step tensor into 24 segments of 5 steps. An earlier path (cell 57 followed by the slice `X[:, -120:]`) instead keeps the last 120 raw samples of the 30 s window, which is 1.2 s. Neither path feeds 12,000 samples to the model.

## 2. Independent earthquakes

`event_id` is a time cluster: two clips are linked when their 240 s intervals, expanded by a gap, overlap, regardless of station. Primary id is the 60 s gap. Counts are stable from 0 s to 180 s (151 down to 139 clusters), because the clips were cut as simultaneous multi-station bundles.

| Group | Clips | Time-clusters (60 s) |
|---|---:|---:|
| All train clips | 935 | 144 |
| Before 2024-02-15 (the 75,510-window pool) | 839 | 127 |
| On or after 2024-02-15 (the 8,640-window test) | 96 | 17 |
| 2023 H1 | — | 10 |
| 2023 H2 | — | 7 |
| 2024-01-01 to 2024-02-14 | — | 110 |
| 2024-02-15 onward | — | 17 |
| RMS > 44,392.19 (the paper’s 94) | 94 | 63 |

Station count inside the 144 clusters: 106 clusters contain all 6 stations, 35 contain 5, 2 contain 4, 1 contains 3. Zero clusters contain a single station. 935 / 144 ≈ 6.5 clips per cluster. The 935 files are repeated cuts of about 144 time windows, not 935 earthquakes.

Every one of the 144 clusters has at least one clip with a positive sliding-window label. There is no cluster that is purely negative under the label used for the 8,640-window experiment. The negative class exists at the window and file level (312 files have zero positive windows; 310 of those had no cell-55 trigger).

### The 94 pre-quake windows

Cell 34 output, confirmed on disk in `labeled_features_balanced.csv`: RMS above 44,392.19, which is the 90th percentile of `labeled_features.csv` (recomputed percentile 44,392.19). Counts are 841 zeros and 94 ones (10.05%).

Those 94 clips sit in 63 time-clusters (60 clusters at a 180 s gap, 67 at a 0 s gap). By station: JNKS 60, TARG 15, BTLS 9, TLG 5, ARLS 3, SHLS 2. By period: 5 in 2023 H1, 3 in 2023 H2, 48 from 1 Jan 2024 to 14 Feb 2024, 7 on or after 15 Feb 2024. By month, 71 of the 94 are in January 2024.

Of the 94 clips themselves, 33 matched a catalogue origin under the rule in section B2 (magnitudes 4.6 to 7.0, median 5.3), 2 had a cell-55 trigger and did not match, and 59 had no cell-55 trigger. The 63 clusters each contain some other clip that did match, so the cluster-level match count is 63/63. That does not make each of the 94 clips a catalogue earthquake.

## 3. Overlaps

Past/future file split (start time before vs on/after 2024-02-15):

- Shared `event_id`: 0, at every gap from 0 s to 180 s.
- Shared catalogue id among matched clips: 0.
- The 17 test clusters and the 127 training clusters do not share clips.

Train folder vs `datasete/test` folder:

- Shared `event_id`: 0.
- Train clips end 2024-02-28 01:17. Test-folder clips start 2024-03-03 09:22 and run to 2024-12-28 22:27. The intervals do not overlap.
- The 8,640-window “future test” is the 96 late files inside `datasete/train`, not `datasete/test`.

Task A vs Task B, using the `labeled_features.csv` order that reproduces the published class counts:

- 420 files on each side, with one file on both sides.
- Events in Task A: 127. Events in Task B: 127. Events in both: **127**.
- Every training earthquake is in both tasks. The split walks through station-grouped rows, so different stations of the same cluster fall on opposite sides of the midpoint. The tasks are not event-disjoint and are not two time periods.

There is no validation split in the cells that produced the reported temporal-generalisation numbers. Cell 104 holds out the last fifth of `Xtr` for its threshold policy; that run is not the run behind Table 8.

`merged_unique_features.csv` contains none of the `datasete/test` filenames.

## 4. Why the feature tables have 3,740 rows

Cell 27 concatenates five CSVs with `pd.concat` and then `drop_duplicates`. On disk, `earthquake_features_full.csv` is absent (the same table is stored as `#earthquake_features_full.csv`), so that read fails. The other four succeed, each with 935 rows and disjoint columns:

- time-domain features (`earthquake_features_all.csv`): 935 rows
- full MFCC block (`earthquake_mfcc_full_features.csv`): 935 rows
- 13 MFCCs (`mfcc_features.csv`): 935 rows
- wavelet / STFT (`wavelet_stft_features.csv`): 935 rows

4 × 935 = 3,740. Each of the 935 filenames appears exactly four times. The four rows of a filename are four feature families stacked vertically, not four splits. Cell 28 then drops any column that is non-null in 50% or fewer rows. Every feature column is non-null on only one family (25% of rows), so all of them are dropped. `final_cleaned_features.csv` is 3,740 rows by 1 column (`filename` only).

## 5. How the classes were assigned

Several label definitions coexist. They are not the same gate and not the same station mix.

| File or cell | Rule | Counts |
|---|---|---|
| `labeled_features.csv` (cell 31) | RMS > 1,000 | 740 ones, 195 zeros |
| `labeled_features_balanced.csv` (cell 34) | RMS > 44,392.19 (90th percentile) | **94 ones, 841 zeros**. This is the paper’s “94 pre-quake” |
| Cells 55 + 91, the 8,640-window experiment | STA/LTA onset inside a 150 s label span | 64.6% of training windows positive, 65.9% of test windows positive |
| `earthquake_features_labeled.csv` (cell 30) | STA 1 s / LTA 10 s / on 2.5 | 933 ones, 2 zeros |
| `train_labels_sta_lta.csv` | a different STA/LTA; all files triggered | 935 ones. First onset index equals the cell-55 index for 0 of 935 files (median absolute difference 5,915 samples) |
| `Earthquake_features_with_labels.csv` | no cell in the notebook writes this file | 14 ones, 921 zeros |
| `mseed_labels.csv` | 1,431 rows, label `event` on all of them, 526 files | interval length median 5.76 s (min 0.03 s, max 92.41 s). These are short trigger intervals inside the 240 s clip |
| `quake_predictions_*.csv` | model output, not a label | 531 “No Earthquake”, 404 “Earthquake Predicted” |

The 94 and the 8,640-window labels answer different questions. The reviewer compared a 66% positive test set with a 10% positive seed set. Both figures are in the repo, from these two rules: 5,696 / 8,640 = 65.93%, and 94 / 935 = 10.05%.

Station mix for the RMS > 1,000 label: JNKS 154/154 positive, TARG 154/154 positive, BTLS 158/163, SHLS 131/162, ARLS 79/139, TLG 64/163. The 195 zeros are concentrated on TLG (99), ARLS (60), and SHLS (31).

Station mix for the 94: JNKS is 16.5% of clips and 63.8% of the positive class (60/94). TLG is 17.4% of clips and 5.3% of the positive class. The month mix is less distorted, because January 2024 is already 685/935 clips and 71/94 positives. The RMS gate does not hold station fixed. It holds nothing about the waveform fixed except a high amplitude threshold.

The sliding-window gate is a third thing again. TARG’s 154 files contribute 13,860 positive windows and 0 negative windows, because the cell-55 onset sits near 120 s and the 150 s label span then covers every window start in the file. BTLS contributes 934 positive and 13,736 negative. Median onset time, when a trigger exists, is 123.4 s into the 240 s clip.

## 6. Table 8 and the RL policy

The manuscript calls the alert policy a Dueling Double Deep Q-Network. The notebook contains no Dueling network, no DDQN, no replay buffer, and no Q-head. A search of the notebook source for those names returns nothing.

Table 8 is the printed table from cell 110. The saved output is:

| Policy | Threshold | FP | FN | Cost | F1 |
|---|---:|---:|---:|---:|---:|
| Fixed 0.5 | 0.50 | 650 | 122 | 1,870 | 0.9352 |
| “RL learned policy” | 0.71 | 276 | 122 | 1,496 | 0.9655 |

Cost reduction (1,870 − 1,496) / 1,870 = 20.0%. False-alarm reduction (650 − 276) / 650 = 57.5%. Misses stay at 122. Those are the numbers in the manuscript and the README.

The code builds `ths = np.linspace(0.05, 0.95, 181)` and picks the threshold with the lowest cost. The cost is computed on `prob`, which is the probability vector of the 8,640-window test set. The threshold is chosen on the test set. The comment in the cell describes a one-dimensional threshold scan and labels it as a contextual bandit.

Cell 104 is a separate one-parameter REINFORCE loop over a sigmoid threshold, trained on the last fifth of `Xtr` and scored on the test set. Its saved output does not beat a fixed 0.5 threshold (cost change −11.9% at 1:1 and 0.0% at 1:10, 1:5, and 1:3). The manuscript numbers match cell 110, not cell 104.

## 7. Continuous-time prevalence

There is no continuous recording to take a prevalence from. Coverage of the 935 train clips:

| Measure | Hours |
|---|---:|
| Sum of clip durations (6 stations counted separately) | 62.33 |
| Union within each station, then summed | 61.81 |
| Calendar time covered by any station | 13.35 |
| Sum of the 94 high-RMS clip durations | 6.27 |
| Sum of per-clip sliding-label spans (stations counted separately) | 20.15 |

The 13.35 hours are spread over 37 distinct days from 2023-01-13 to 2024-02-28. The `datasete/test` folder adds 14.13 clip-hours and 2.90 calendar hours, also in 240 s pieces, from 2024-03-03 to 2024-12-28.

Within the clips, the RMS-90 rule marks 6.27 / 62.33 = 10.05% of clip-hours. The sliding-label span sums to 32.3% of clip duration. The window-level positive rate of the published test set is 65.9%. Those three percentages are three different objects.

## 8. Stations and channels

`labeled_features.csv` has one channel, HHZ, and six stations. Counts in the 935 train clips:

| Station | Network on the file | Clips | IRIS coordinates | Site name |
|---|---|---:|---|---|
| TLG | QZ | 163 | 43.249 N, 77.224 E | Talgar, Kazakhstan |
| BTLS | QZ | 163 | 45.041 N, 74.046 E | Baital, Kazakhstan |
| SHLS | QZ | 162 | 43.161 N, 79.885 E | Shalkode, Kazakhstan |
| TARG | KC | 154 | 41.729 N, 77.805 E | Taragai, Kyrgyzstan |
| JNKS | KR | 154 | 41.053 N, 75.626 E | Jany-Kuch, Kyrgyzstan |
| ARLS | KR | 139 | 41.853 N, 74.335 E | Aral, Kyrgyzstan |

The `datasete/test` folder adds BAET (KR, 41.090 N, 75.015 E, Baetovo, Kyrgyzstan; metadata start date 2024-07-09) with 12 clips, plus the same six stations. IRIS also lists a historical KZ.TLG at the same Talgar site. The greatest distance between stations used here is BTLS–SHLS, 511 km. The set is three networks (QZ 488 clips, KR 293, KC 154), spanning northern Tien Shan, not a single Almaty array.

## B1. Where t_e comes from

In the code that built the 8,640-window experiment, t_e is the sample index of the first STA/LTA onset (cell 55). It is not read from KNDC, USGS, EMSC, or ISC. No catalogue column exists in any project CSV. The manuscript text that calls t_e a verified catalogue time is not backed by a file in this archive.

Because the positive class is defined from that onset, the label is circular with an STA/LTA trigger: a window is positive when the trigger falls in or just after it. This is the issue behind R1-Abs1, R1-Gate, and E1. The class is a statement about a trigger inside a clip that was already cut around a detection, not a forecast from continuous data against an external origin time.

`mseed_labels.csv` and `train_labels_sta_lta.csv` are also trigger tables. Their intervals (median 5.8 s) and their onset indices do not match cell 55. They were not written by any cell in the notebook.

## B2. Catalogue association (done after the fact, not used as the label)

Public catalogues queried on 26 Nov 2026:

- USGS ComCat, 40–46.5 N, 72–82 E, M ≥ 2, 2023-01-01 to 2025-01-15: 259 events. Smallest magnitude returned is 3.9, largest 7.0. USGS is not complete at M2 in this region.
- EMSC, same box, M ≥ 2: 952 events, smallest magnitude 2.0.
- EMSC, wider box 38–48 N, 68–86 E, M ≥ 1.5: 1,845 events, smallest magnitude 1.6. This wider list plus USGS (2,104 rows before duplicate origins) was used for matching.
- KNDC: the public site returned an HTML homepage (8,674 bytes). No bulletin or FDSN event service was found.
- ISC FDSN: the request failed on an SSL certificate error and was not used.

Match rule, applied to each train clip that has a cell-55 onset: catalogue origin in the 200 s before the onset, epicentral distance ≤ 800 km, implied speed (distance / travel time) between 2.0 and 8.5 km/s. Among passing candidates, keep the speed closest to 6 km/s. Station coordinates are the IRIS values above.

| Outcome | Clips | Time-clusters (60 s) |
|---|---:|---:|
| Matched | 521 | 143 |
| Trigger present, no catalogue event passed the rule | 104 | 1 (cluster E0036, 2024-01-22 23:42, all 6 stations; the other five stations in that cluster also failed) |
| No cell-55 trigger, so no onset to match | 310 | (these clips sit inside clusters that usually matched on another station) |

Matched distances: minimum 44.1 km, median 247.6 km, maximum 585.6 km. Matched magnitudes: 1.6 to 7.0. Matches by station: TARG 140, TLG 136, SHLS 120, ARLS 88, JNKS 23, BTLS 14.

The association is ambiguous. Of 143 matched clusters, 50 contain exactly one catalogue id and 93 contain 2 to 7 ids. All 50 single-id clusters include at least two stations; 38 of them include all 6. Magnitudes on the single-id clusters run from 1.6 to 5.4. No matched catalogue id crosses the 2024-02-15 split.

Unmatched clips and the unmatched cluster are listed in `results/phase0_unmatched_events.csv` and in the `status` column of `results/phase0_catalogue_matches.csv`. Magnitude, depth, and epicentre for those rows are pending a catalogue from the author (fallback F2). The 310 clips without a cell-55 onset have no t_e to associate.

## B3. Multi-station

Same time window at several stations: yes. 106 of 144 clusters contain all 6 stations, and every cluster contains at least 3.

Same catalogue earthquake at several stations: yes for a subset. 50 clusters match a single catalogue id at 2–6 stations (38 of them at all 6). A further 171 catalogue ids, counted across ambiguous clusters, each touch at least two stations. The maximum is 6.

A real multi-station model is possible on the 50 single-id events. It is not justified to treat every 6-station bundle as one earthquake: 93 bundles match more than one catalogue event, and the stations are up to 511 km apart, so a shared clock time is not a shared source. The StationGNN cell in the notebook (cell 106) builds a chain graph over windows inside a minibatch. It does not use stations as nodes. The cell prints that this is a proof of concept and not a multi-station result.

Leave-one-station-out is feasible on the six train stations regardless.

## B4. Continuous Mini-SEED, and what Phase 3 cannot do

Raw continuous streams are not on disk. Phase 3 as written cannot be run. Fallback F1 applies.

Cannot be measured from this archive:

- total continuous windows in a test period
- windows rejected by STA/LTA on a continuous stream
- windows rejected by the RMS gate on a continuous stream
- catalogue earthquakes with no candidate window, as a fraction of all earthquakes in the period
- end-to-end detection probability of the full pipeline
- false alarms per day and alarm-time fraction on continuous time
- a Molchan diagram against continuous time

The clips that do exist are already the output of a cut. Any accuracy computed on them is post-selection. The manuscript will have to say that, and the abstract will have to follow. No detection probability will be estimated to fill the gap.

What can be stated from the files, and only this:

- 1,147 clips, each 240 s, 100 Hz, HHZ
- train: 62.33 clip-hours, 13.35 hours of calendar coverage, 37 days
- test folder: 14.13 clip-hours, 2.90 hours of calendar coverage, no time overlap with train
- 310 of 935 train clips do not trigger under the STA/LTA settings that built the published labels
- the published scores are computed after that cut and, for the 8,640-window run, after the STA/LTA label

## Problems that change the claims

1. t_e in the experiment is an STA/LTA onset. The positive label is circular with that trigger (E1, R1-Abs1, R1-Gate).
2. The 94 and the 8,640-window labels are different rules. The 66% test prevalence and the 10% seed prevalence are both real and are not comparable (R1-Test, E2).
3. Independent earthquakes behind the 935 clips are about 144 time-clusters, of which 17 are the published future test. Behind the 94 high-RMS clips there are 63 clusters, 60 of the clips coming from JNKS (R1-Data, E2).
4. Task A and Task B share all 127 training earthquakes. The EWC comparison was not run on event-disjoint periods (R1-CL, E3, E2).
5. Table 8 is a test-set threshold scan. The archive contains no trained Dueling DDQN. The one REINFORCE threshold run that is in the notebook did not beat 0.5 (R1-RL, E3).
6. The network input in the reported run is 120 resampled points from 30 s. The manuscript’s 12,000-sample input is the label horizon (E3).
7. Catalogue association is possible and often multi-station, and it is ambiguous for 93 of 144 clusters. It was not the source of the labels.
8. Continuous waveforms are absent, so the end-to-end gate question cannot be answered numerically (R1-Gate, E1). Fallback F1.

## Inputs still missing

- Continuous Mini-SEED for the test period, if Phase 3 is to be run rather than written up under F1.
- The author’s catalogue (KNDC or the one used in the paper) for the 104 unmatched triggered clips, cluster E0036, and any origin time they intend to call t_e. USGS and EMSC do not replace that list.
- `Comments_Nature.docx` (R1-Att). The attachment has not been read.
- A non-empty `train_events.csv` is no longer blocking: `results/phase0_stalta_event_index.csv` rebuilds `event_index` and recovers the published window counts. The Colab copy that cell 55 saved was not in this folder.

## Day-by-day plan (27 Nov – 8 Dec 2026)

Deadline 8 Dec 2026. Submission ID `2b3b94d2-fbda-40d9-9200-613edf5899cf`. Phase 6 stays on the SHOULD list and is not scheduled. External-region data and PhaseNet stay on the STRETCH list.

| Day | Work |
|---|---|
| 27 Nov | Phase 1 event table from the match file. Magnitude, depth, and coordinates filled only where `status=matched` and the cluster has one catalogue id. All other rows marked pending. Ask the author for the local catalogue and for `Comments_Nature.docx`. |
| 28–29 Nov | Phase 2. Split by time-cluster, purge gap ≥ 10 min, zero shared `event_id`. Retrain the TCN, 5 seeds. Report window-level, event-level (127 vs 17 at the current date cut), and the clip-hour figures above. |
| 30 Nov | Phase 3 under fallback F1 only: write the gating facts from this audit into `results/phase3_endtoend.csv` with an explicit “not measured” for detection probability. Do not invent the missing rates. |
| 1–2 Dec | Phase 4 items 1–6 on the Phase 2 splits (STA/LTA as a trigger, RMS-only, logistic / forest / boosting, gate-statistics-only, matched sampling, label permutation). Phase 5: fixed 0.5 vs validation-chosen threshold vs cost-sensitive baseline vs the cell-104 policy. Apply the decision rule already: cell 110 does not establish an RL benefit. |
| 3 Dec | Leave-one-station-out on the six train stations. |
| 4–5 Dec | StationGNN on the 50 single-catalogue events only, or, if that run is not finished on 5 Dec, write the removal text for title, abstract, and contributions. |
| 6 Dec | Phase 10 manuscript change list, using only numbers that exist in `results/`. |
| 7 Dec | Phase 11 response skeleton and submission checklist. Phase 9 packaging (pinned requirements, README, seeds). Zenodo DOI is an author action. |
| 8 Dec | Author review. Freeze text. No new experiments. |

The MUST list cannot be finished as originally written by 8 Dec, for two reasons that will not move with more compute. Continuous streams are not in the archive, so Phase 3’s detection probability cannot be measured. A complete event table with magnitude and location for every clip needs a catalogue the public feeds do not fully supply. The rest of the MUST list (event-level re-evaluation, the threshold comparison, baselines 1–6, leave-one-station-out, StationGNN or its removal, the change list, the response, and the code bundle) fits the calendar above only if Phase 6 does not start.

The author can email the journal now, quoting submission ID `2b3b94d2-fbda-40d9-9200-613edf5899cf`, and say that the end-to-end continuous-data analysis the review requests cannot be computed from the archived clips and that the event table needs the local catalogue. That request is optional. The claim corrections in this audit do not depend on it.

Phase 0 stops here.
