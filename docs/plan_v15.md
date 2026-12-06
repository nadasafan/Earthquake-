# CURSOR_ADDENDUM_v15: Zenodo release package (code only)

Deadline: 07 Dec 2026 12:00 (Cairo time). Do not change any analysis result or
any number. This task only collects, documents, tests and tags. Report every
mismatch instead of editing numbers. Do NOT publish to Zenodo; the author does that.

1. REPO ROOT must contain
- README.md: for every Table 1-14 and every Supplementary Table S1-S3, name the
  script or notebook cell and the exact command that regenerates it, and the input
  files it reads. State clearly any original-paper experiment (EWC, operating-point
  rule, occlusion attribution, clip-based protocol) that cannot be re-run from the
  repo, and why.
- LICENSE (MIT or Apache-2.0).
- requirements.txt with pinned versions: Python 3.13, PyTorch 2.11, scikit-learn 1.8,
  ObsPy 1.5, SeisBench 0.10.2, plus every other package actually imported.
- CITATION.cff and .zenodo.json (new title: "SEEPS: a self-adapting early earthquake
  perception system for onset detection from continuous seismic waveforms"; authors in
  manuscript order: Nada Safan, Gamal F. El-Hady, Hamdy M. Mousa; affiliation
  Computer Science Department, Faculty of Computers and Information, Menoufia
  University, Egypt; description; license; keywords: earthquake, seismic perception,
  temporal convolutional network, early detection, station-matched evaluation).

2. CODE (src/ and notebooks)
- Models: M1, M2-TCN, M2-GBM, M3; controls (station one-hot, log-RMS, hour, weekday);
  B1 (STA/LTA max ratio); B2 (PhaseNet, SeisBench 0.10.2, weights "instance").
- Data construction: station-matched windows, g and tau window definitions, negatives
  (same-segment and day-offset), exclusion rules, chronological event-disjoint splits
  with 10 min embargo, predicted P arrival (iasp91).
- Analyses: group bootstrap, paired differences, placebo, permutation, power
  simulation, detection delay and false-alarm threshold rule, leave-one-station-out,
  strata (distance, magnitude, station).
- Replications: Chile, Anza, Turkey (build script, g = 10 s and tau = 3 s runs).
- Clip-based audit code (cluster bootstrap, station-only and log-RMS baselines,
  balanced subsamples) and the original-paper experiment code if it still exists.
- scripts/fetch_iris.py plus a manifest (request parameters, networks, stations,
  time ranges, sha256 of each file). No credentials.

3. DOCS and RESULTS
- docs/plan_ecdfb4d.md and docs/plan_e4b5cf5.md (Phase 3b plan and amendment);
  docs/plan_multiregion_17d4052.md and docs/plan_multiregion_76685bb.md;
  docs/plan_v13_885a059.md (post-arrival plan); docs/plan_v14.md and docs/plan_v15.md.
- results/: v13_manifest.csv (including the PhaseNet rows, commit edd8a45),
  numbers_used.csv, numbers_used_v14.csv, section_multiregion.md,
  S1_clusters, S2_event_station, S3_stalta_bins (csv and xlsx).
- In S1 use one date format (ISO 8601 with "T") for start_utc and end_utc.
- In the README describe the S2 columns n_positive_windows_per_g,
  n_same_segment_negative_windows and n_day_offset_negative_windows and the
  "lead:count" format.

4. EXCLUDE: raw waveforms (mseed), any file over 50 MB, caches, credentials,
   .env files, personal paths. Print the repo tree with file sizes.

5. CLEAN-ENVIRONMENT TEST
Create a fresh venv, install requirements.txt, run the single script that regenerates
Tables 1-14 and S1-S3 from the cached results, and compare every number with
results/numbers_used.csv and v13_manifest.csv. Print PASS or the full list of
differences. If a table cannot be regenerated, list it with the reason.

6. RELEASE
Commit, tag v1.0.0, print the commit hash and the tag. Write
results/v15_deviations.md listing every departure from this plan with the reason.
Do not publish to Zenodo.
