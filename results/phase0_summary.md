# Phase 0 summary

Date: 26 Nov 2026. Full write-up: `results/phase0_audit.md`. Nothing in the source data or the notebook was modified.

Comment IDs: E1, E2, E3, R1-Abs1, R1-Data, R1-Test, R1-Gate, R1-RL, R1-CL, R1-GNN.

## What was done

The notebook cells that build windows, labels, the date split, Task A/B, and Table 8 were read, and their saved outputs were checked against a recomputation. STA/LTA (`nsta=500`, `nlta=10000`, on 1.5, off 0.5) was rerun on all 935 train clips. Every Mini-SEED header was read. USGS ComCat and EMSC were queried; IRIS supplied station coordinates. KNDC returned no machine-readable catalogue. ISC failed on TLS.

## Exact numbers

- 1,147 Mini-SEED files, all 240.0 s, 24,000 samples, 100 Hz, HHZ. No file is longer than 240 s. Train 935 clips (62.33 clip-hours, 13.35 calendar hours, 37 days, 2023-01-13 to 2024-02-28). `datasete/test` 212 clips (14.13 clip-hours, 2024-03-03 to 2024-12-28), no time overlap with train.
- Window builder (cells 57, 91, 101): 30 s window, 1 s stride, 29 s overlap, 120 s label horizon, 90 windows per file. Recomputation matches the notebook exactly: 84,150 windows (54,457 positive / 29,693 negative); 839 files before 2024-02-15 → 75,510 (26,749 / 48,761); 96 files after → 8,640 (2,944 / 5,696). Test positive rate 5,696/8,640 = 65.93%.
- Model input in that run is 120 interpolated samples from the 30 s window. The 12,000-sample figure is the label horizon. The reported attribution cell segments the 120-step input.
- The 94 pre-quake clips are RMS > 44,392.19 (90th percentile) in cell 34: 94 ones and 841 zeros (10.05%), confirmed in `labeled_features_balanced.csv`. They lie in 63 time-clusters. JNKS contributes 60 of the 94.
- Time-clusters at a 60 s gap: 144 total, 127 before the date split, 17 after. Zero clusters are single-station. 106 contain all 6 stations. All 127 training clusters appear in both Task A and Task B. The past/future file split shares 0 clusters and 0 catalogue ids. The train folder and `datasete/test` share 0 clusters.
- `merged_unique_features.csv` and `final_cleaned_features.csv` are 3,740 rows because four 935-row feature families were stacked. Each filename appears four times. `final_cleaned_features.csv` has only the filename column left. No test-folder name is in that file.
- Table 8 is cell 110: threshold scan on the test probabilities, chosen threshold 0.71, FP 650→276, FN 122→122, cost 1,870→1,496 (20.0% and 57.5%). No Dueling DDQN exists in the notebook. The REINFORCE threshold cell (104) did not beat 0.5.
- Catalogue match (origin in the 200 s before the STA/LTA onset, distance ≤ 800 km, implied speed 2.0–8.5 km/s): 521 clips matched, 104 triggered clips unmatched, 310 clips had no cell-55 onset. 143 of 144 clusters match at least one event; 50 clusters have a single catalogue id (all of them at ≥2 stations, 38 at 6 stations); 93 clusters have 2–7 ids. One cluster, E0036 (2024-01-22, six stations), is unmatched. Matched distances 44–586 km (median 248). Magnitudes 1.6–7.0.
- Stations, with IRIS coordinates: QZ.TLG 43.249 N 77.224 E (163), QZ.BTLS 45.041 N 74.046 E (163), QZ.SHLS 43.161 N 79.885 E (162), KC.TARG 41.729 N 77.805 E (154), KR.JNKS 41.053 N 75.626 E (154), KR.ARLS 41.853 N 74.335 E (139). Farthest pair BTLS–SHLS is 511 km. The test folder also has KR.BAET (12 clips).

## Problems

t_e in the published experiment is the STA/LTA onset, so the positive label is circular with the trigger. The 94 and the 8,640-window labels are different rules. Task A/B is not an event-disjoint chronological split. Table 8 is a test-set threshold sweep. Continuous streams are absent, so Phase 3’s detection probability cannot be measured (fallback F1). Public catalogues do not label every clip (fallback F2 for the unmatched rows).

## Still needed from the author

Continuous Mini-SEED if Phase 3 is to be run; the local catalogue for unmatched clips and for official origins; `Comments_Nature.docx`. `train_events.csv` was empty and has been reconstructed in `results/phase0_stalta_event_index.csv`.

## Schedule

27 Nov event table. 28–29 Nov event-level TCN, 5 seeds. 30 Nov Phase 3 as F1 only. 1–2 Dec baselines 1–6 and the threshold comparison. 3 Dec leave-one-station-out. 4–5 Dec StationGNN on the 50 single-catalogue events, or removal text if that slips. 6 Dec manuscript change list. 7 Dec response skeleton and code bundle. 8 Dec freeze. Phase 6 is not scheduled. An extension email is warranted if the journal is expected to see a continuous-data detection probability; the claim corrections do not require it. Submission ID `2b3b94d2-fbda-40d9-9200-613edf5899cf`.

Phase 0 stops here.
