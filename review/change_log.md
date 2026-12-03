# Change log, manuscript_v4_4.md to manuscript_v4_5.md

Line numbers are the lines in `manuscript/manuscript_v4_5.md`. No other manuscript file was edited. No result file except the two new segment tables was written.

## Results

### Summary of findings (line 219)

- Old: the Results heading was followed immediately by "The results have four parts."
- New: an unnumbered Summary of findings table (lines 219–233), then that sentence. Line 235 adds: "The summary above states the verdict of each pre-specified question."
- Reason: step 4b. The table is unnumbered so Tables 1–28 keep their numbers. Cells cite existing tables and figures and add no result number.

### Supplementary pointers (line 495)

- Old: "Controls at all leads (Supplementary Table S4), the transfer table (S5), the arrival-lead values (S6) and the AUC at all leads in each region (S7) are in the Supplement."
- New: "Controls at g = 10 s (Supplementary Table S4), the transfer table (S5), the strata with fewer than 20 positives (S6), the detection scores at g = 0 s (S7) and the arrival-lead curve (S8) are in the Supplement."
- Reason: step 4c. `manuscript/supplement/supplement.md` defines S4–S8 that way. The four-region lead curve remains Fig. 7.

### Supplementary Table S3 / S3b (line 503)

- Old: "hit rates by magnitude and distance bin are in Supplementary Table S3."
- New: "hit rates by magnitude and distance bin for these segments are in Supplementary Table S3. Supplementary Table S3b: windows with an STA/LTA onset inside the 30 s window is a count of onsets in the window, for the clip data and the station-matched windows, by a different definition from the gate in Table 22, and the two are not comparable."
- Reason: step 2a. The segment file exists (`results/phase3b_stalta_pairs.csv`). S3 is that segment table. S3b names the existing window-onset file. Its cell counts are not copied into the prose.

### Unfinished runs (line 507)

- Old: "Where a run is still in progress it is marked as pending."
- New: "A run that had not finished at the time of writing is reported as not completed, with the number of seeds that did finish."
- Reason: step 2b.

### Gate thresholds and the 94 windows (line 509)

- Old: "91 (9.7%) exceeded the RMS threshold"
- New: "91 (9.7%) exceeded the RMS threshold of the 839 earlier clips (45,351.85)"
- Reason: step 5. Table 22 and Methods already attach 91 clips to 45,351.85.

- Old: "The 94 pre-quake windows that exceed the threshold computed on all clips come from"
- New: "The 94 pre-quake windows that exceed the threshold computed on all clips (44,392.19) come from"
- Reason: step 5. Those windows use the all-rows threshold already stated in Methods.

- Old: "than their count suggests (Supplementary Table S2)."
- New: "than their count suggests."
- Reason: step 4c. Supplementary Table S2 is the 881-event station-matched table. The 63-event list is `results/components/G/table_s2.csv`, which is not Supplement S2. No supplementary number was invented.

### Prevalence sentence (line 533)

- Old: "In the clip protocol the later test set has 5,696 positive windows of 8,640 (65.9%), against 94 of 935 (10.1%) in the original verified set, because several clusters hold many triggering clips; the figure is not a continuous-monitoring prevalence."
- New: "In the clip protocol the later test set has 5,696 positive windows of 8,640 (65.9%); that figure is not a continuous-monitoring prevalence. The 94 of 935 clips (10.1%) are those above the RMS threshold computed on all clips (44,392.19), and the 91 clips (9.7%) in Table 22 are those above the threshold computed on the 839 earlier clips (45,351.85)."
- Reason: step 5. `gate_counts.csv` shows 94 of 935 clips above 44,392.192 and 91 of 935 above 45,351.846. The 65.9% figure is a positive-window share. The two were being set against each other.

### Missing supplement numbers (lines 535 and 537)

- Old: "reproduces them (Supplementary Table S9)."
- New: "reproduces them."
- Reason: step 4c. There is no S9. The source is `results/components/R/table8_source.txt`.

- Old: "ratios (Supplementary Table S10)."
- New: "ratios."
- Reason: step 4c. There is no S10. The four paired differences are already in the sentence. The source is `results/components/R/run2/policy_paired.csv`.

### One rounding of the same positive share (lines 537 and 562)

- Old: "Because 66% of the windows in this test set are positive" and "(66% positive)"
- New: "Because 65.9% of the windows in this test set are positive" and "(65.9% positive)"
- Reason: step 5. Line 108 already states 5,696 of 8,640 (65.9%).

### Arrival sentence (line 398)

- Old: "is what early-arrival contamination predicts"
- New: "is the pattern early-arrival contamination would produce"
- Reason: wording lint. The verb "predicts" was outside the allowed contexts. "predicted arrival" in the same sentence stays.

### First multi-station sample (line 588)

- Old: "they are in Supplementary Table S8, with the tag"
- New: "they are deposited with the tag"
- Reason: step 4c. S8 is the arrival-lead curve. The tag is `results/components/GNN/RUN1_TAG.txt`.

### Synthetic positive control (line 606)

- Old: "G1 seed 1, G3 seeds 0 and 1, and G2 seed 0 were not completed: one seed of G1, and no seed of G2 or G3."
- New: "At the time of writing one seed of G1 had finished; G1 seed 1, G3 seeds 0 and 1 and G2 seed 0 had not, so no conclusion is drawn on G1, G2 or G3 beyond this single seed."
- Reason: step 2c. The 0.987 of G1 seed 0 is not compared with G0.

## Methods

### Equation number that is not in this manuscript (lines 197 and 207)

- Old: "the graph layer of Eq. 18"
- New: "the inter-station graph layer"
- Reason: step 4c. v4.5 has no Eq. 18. The sentence that the Dueling DDQN, the structural causal model and the graph layer were implemented for this revision is unchanged in substance (line 197).

## Discussion

### Causal module (line 647)

- Old: the component paragraph went from the synthetic-control sentence to "We also note that the Dueling DDQN..."
- New: inserted "The causal module estimates statistical dependence in the model’s features, not physical causes of earthquakes, and it is not credited."
- Reason: step 3. The Discussion must not be readable as a claim about physical causes of earthquakes. The credit decision was already in the Results.

## Conclusions

### Graph range (line 685)

- Old: "scored 0.49 to 0.50"
- New: "scored 0.492 to 0.499"
- Reason: step 5. The Results already print this range as 0.492 to 0.499 (the epoch-15 graph variants in Table 27).

## Code and data availability

### Commits, folders, seeds, supplements (lines 689 and 691)

- Old code parenthesis ended at "deposited in c902bf8 before any test score".
- New: adds "the causal stability script was committed in b93650b before its result, which was deposited in 89e2fd8", then names `docs/`, `results/components/` and `manuscript/supplement/` (S1–S8), and seeds 0–4.
- Old data sentence listed S1 and S2.
- New: also lists S3 and "Supplementary Table S3b: windows with an STA/LTA onset inside the 30 s window".
- Reason: step 6. The marker `[DOI to be inserted after the release]` is unchanged. No DOI was invented.

## Claims checked and not rewritten

Title, Abstract, Introduction, the figure and table captions, and the Conclusions were searched for prediction, forecasting, operational use, cross-region generalisation, superiority of SEEPS or of a component, a benefit of self-evolving or continual learning, and a physical cause of earthquakes.

- The task is named pre-onset waveform classification in the title. The abstract separates detection at the predicted P arrival from anticipation. Left as written. Supported by `results/phase3b_arrival_curve.csv` and `results/phase3b_model_summary.csv`.
- Continual learning stays "small" and "clip protocol only" (Table 25; Conclusions). Supported by `results/components/CL/cl_metrics.csv`. The station-matched sequence was not run (`results/components/CL/station_matched_log.txt`).
- The graph "does not" beat the mean of single-station scores (Table 27; Conclusions). Supported by `results/components/GNN/run2/gnn_auc_v2.csv` and `decision_GNN_v2.json` (`passed` false).
- No component is described as validated. `decision_GNN.json`, `decision_GNN_v2.json`, `decision_SC.json` and `decision_SC_v2.json` have `passed` false.
- The sentence that g = 0 "belongs to the early-warning regime, not to forecasting" (line 643) is the detection-versus-anticipation distinction. Left as written.
- "earthquake prediction" and "earthquake-prediction studies" (lines 17, 19, 61, 649) name the literature under discussion, including the cited reviews. Left as written.

## Consistency items reviewed and not changed

- TCN is expanded in the abstract and again at the first use in the Introduction. The body expansion was left, so the Introduction can be read on its own.
- STA/LTA is not expanded. That is the ordinary seismological abbreviation and was left.
- Window, clip, cluster and group are defined in Data (a clip is not an earthquake; clusters are the independent units of the clip protocol; events within 30 min form a group). Those definitions were left.
- 10.1% is the one-decimal form already in v4.4 of 94/935 = 0.100535. It was not rewritten as 10.05%, because that would be a new rounding.
- Figure captions are not in numerical order on the page (Fig. 5 before Fig. 4, Fig. 8 before Fig. 7). They were not renumbered.
- Image paths `figs/fig1_design.png` through `figs/fig11_policy_costs.png` do not exist on disk. They were not retargeted: the files in `manuscript/figures/` use a different numbering, and `figure7_stalta.png` is not the regions plot that Fig. 7 captions.
