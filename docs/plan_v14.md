# CURSOR_ADDENDUM_v14: supplementary tables, multi-region fixes, Zenodo release, optional continual-learning check

Deadline: files in the repo by 07 Dec 2026 12:00 (Cairo time). Every number is written by a script into results/ and listed in results/numbers_used.csv. Do not hand-type numbers. Do not change any analysis result; this addendum only exports, fixes and packages.

## A. Supplementary tables (CSV and a formatted .xlsx for each)

### S1: clip dataset, cluster level (one row per cluster, 144 + 35 rows)
Columns: cluster_id, set (main or second), split (train, test), start_utc, end_utc, stations (list), n_clips, n_clips_with_sta_lta_onset, n_catalogue_events_touched, emsc_event_ids (list), usgs_event_ids (list), min_distance_km, max_distance_km, n_windows, n_positive_windows.
Check and print: sum of clips = 935 (main) and 212 (second); 143 of 144 main clusters touch an event; 50 touch exactly one.

### S2: station-matched dataset, event level (one row per event-station pair; 881 events, 2,212 positives)
Columns: event_id (EMSC), origin_time_utc, magnitude, magnitude_type, depth_km, latitude, longitude, station, epicentral_distance_km, predicted_p_arrival_utc, phase_used (P, p or Pn), group_id, split (train, validation, test), window_length_s (30), lead_g_s (0, 10, 30, 60), n_positive_windows_per_g, n_same_segment_negative_windows, n_day_offset_negative_windows, excluded (yes or no) and exclusion_reason.
Check and print: 881 distinct events; 2,212 positive windows at g = 10; 527 / 181 / 173 events in train / validation / test; 430 / 158 / 165 groups.

### S3: STA/LTA as a trigger, by magnitude and distance bin
Rows: bins M < 4 and M >= 4; distance <= 100, 100-200, 200-400 km; all.
Columns: n_pairs_readable, n_hits (trigger between -10 s and +60 s of the predicted P arrival), hit_rate, median_delay_s, fraction_after_predicted_arrival, false_triggers_per_hour (window 70 to 20 min before origin).
Check and print: 3,071 readable segments, 1,024 hits (33.3%), median delay 4.4 s, 6.13 false triggers per hour.

Add all three tables to results/numbers_used.csv. Report any mismatch with the numbers above instead of editing them.

## B. Multi-region fixes (from the review of the multi-region section)
1. Table D: pooled rows per region must have region-specific paired differences (or blank). Currently every pooled row repeats the "all" value (0.0015 / -0.0060 / -0.0060).
2. Recompute the Chile M1 paired differences for g = 10, 30, 60 against log_rms and station_onehot with the same seed and one script, and use them everywhere (the g = 10 interval differs between multiregion_paired.csv and multiregion_chile_m1_extra_paired.csv).
3. In the text, rename "positional baselines" to "time-of-day and day-of-week controls". Either run the two requested baselines (minutes from segment start to window end; minutes from window end to origin) for Chile and Anza, labelled exploratory, or state that they were not run. Keep the placebo explanation as an untested hypothesis.
4. M2 refit wording: point AUCs match (0.499, 0.504) and the interval bounds differ by at most 0.002.
5. Regenerate section_multiregion.md/.tex/.pdf, Table D and numbers_used.csv. Commit and print the hash.

## C. Zenodo release (code only; no raw waveforms)
1. Repo root must contain: README.md (how to regenerate every table), LICENSE (MIT or Apache-2.0), requirements.txt with pinned versions (Python 3.13, PyTorch 2.11, scikit-learn 1.8, ObsPy 1.5), the notebook(s), src/, the analysis plans (commits ecdfb4d and e4b5cf5 copied as docs/plan_*.md), results/ (manifest, numbers_used.csv, S1-S3), and scripts/fetch_iris.py with a manifest of request parameters and checksums. Do NOT include raw waveforms or files over 50 MB.
2. Add CITATION.cff and a .zenodo.json (title, authors in the manuscript order, description, license, keywords).
3. Run a clean-environment test: create a fresh venv, install requirements, run the script that regenerates Tables 1-12 from the cached results, and compare with numbers_used.csv. Print PASS or the list of differences.
4. Tag release v1.0.0. Do not publish to Zenodo yourself; the author does the next steps.

## D. Optional (only if A-C are finished): continual-learning check with a real regime shift
Purpose: the current EWC experiment uses two chronological parts of the same 127 training clusters. Test it on a real shift.
- Task A: Phase 3b train groups, stations in the original six. Task B: windows from station KR.BAET (absent from Task A) at g = 0 s, split by event group. Test: BAET test groups.
- Compare: base (trained on A only), naive fine-tuning on B, EWC on B (lambda chosen on validation), and replay of 10% of A. Metrics: AUC on A test and on B test, 5 seeds, group-bootstrap intervals; report forgetting of A and gain on B.
- Pre-declare in a committed plan: EWC counts as beneficial only if forgetting of A is smaller than naive fine-tuning by more than 0.02 AUC and B performance is not lower by more than 0.01 AUC (both with intervals excluding zero).
- If time runs out, do not report partial results as findings; write "not run".
