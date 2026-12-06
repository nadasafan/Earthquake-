# SEEPS: a self-adapting early earthquake perception system for onset detection from continuous seismic waveforms

The final manuscript is [`SEEPS_final_manuscript.docx`](SEEPS_final_manuscript.docx).

The evaluated classifier does not establish forecasting. The clip-based accuracy 0.954, macro-F1 0.948 and ROC-AUC 0.967 are reproduced by a model that sees only the station name. On station-matched windows that end before the P arrival, the score is 0.510 (0.502–0.519), equal to the station-only control. When a 30 s window ends 3 s after the iasp91 P arrival, the z-scored temporal convolutional network reaches ROC-AUC 0.841 (0.818–0.862), against 0.574 for STA/LTA. PhaseNet (SeisBench 0.10.2, weights `instance`) reaches 0.848 (0.825–0.869) on the same windows. This is detection after the P arrival. Every number in that comparison is written in `results/v13_manifest.csv`.

`Earthquake_complete_SEEPS_ORIGINAL_BACKUP.ipynb` is the notebook of the original submission. It is unchanged. Its headline accuracy describes the clip-based protocol.

## What a reviewer can run

From the repository root, with the packages in `requirements.txt`:

```bash
jupyter nbconvert --to notebook --execute --inplace Earthquake_complete_SEEPS.ipynb
```

The notebook regenerates Figures 1–7 and checks the reported ROC-AUC values against the saved scores. It does not download data and it does not train.

The scripts below hard-code the checkout path `D:\SEEPS`. Run them from this checkout.

## What is not in the repository

Raw waveforms (`datasete/`, `continuous/`) are not redistributed. Feature matrices (`results/*.npy`), network weights (`results/*.pt`) and the Kazakhstan/Kyrgyzstan seed scores (`results/phase3b_scores/`) are local caches. The tables committed under `results/` are the outputs cited in the manuscript. Multi-region seed scores are included, under `results/multiregion_scores/`, and the notebook recomputes the Chile M1 result from them.

## Where the experiment code is

| Step | Script |
| --- | --- |
| Local clip audit and STA/LTA onsets | `results/phase0_local_audit.py` |
| Catalogue fetch and event matching | `results/phase0_catalogue_fetch.py`, `results/phase0_finish.py` |
| Clip labelling | `results/phase1_label_audit.py`, `results/phase1_label_extra.py` |
| Clip-based controls (station, RMS, TCN, cluster permutation) | `results/phase1e_controls.py`, `results/phase1e_null_and_balance.py` |
| Second clip set (T2), no refitting | `results/phase1e_t2.py` |
| Station-matched window construction | `results/phase3b_build.py` |
| Station-matched training and summaries | `results/phase3b_train.py` |
| Arrival-lead curve and STA/LTA trigger inventory | `results/phase3b_v9_curve.py`, `results/phase3b_v9_rest.py` |
| Region design, fetch, windows, training | `results/phase3b_region.py`, `results/phase3b_region_survey.py`, `results/multiregion_fetch.py`, `results/multiregion_windows.py`, `results/multiregion_train.py` |
| Paired differences, power, placebo | `results/multiregion_posthoc.py`, `results/multiregion_posthoc_finish.py` |
| Post-arrival detection at 1, 2, 3, 5 and 10 s | `results/v13_plan.md`, `results/v13_prepare.py`, `results/v13_train.py`, `results/v13_report.py` |
| PhaseNet baseline on the same 3 s windows | `results/v15_b2.py` |
| Derived constants (parameter count, receptive field) | `scripts/derive_quantities.py` |
| Manuscript build | `scripts/build_manuscript.py` |
| Final manuscript | `SEEPS_final_manuscript.docx` |

## Figures

| Figure | Script | Data |
| --- | --- | --- |
| 1 Labelling geometry | `scripts/fig_design.py` | schematic |
| 2 Station-matched dataset | `scripts/fig_dataset.py` | `results/phase3b_event_table.csv` |
| 3 Station-amplitude shortcut | `scripts/fig_shortcut.py` | `results/phase1e_window_meta.csv`, `results/phase1e_model_auc.csv`, `results/phase1e_t2_model_auc.csv`, `results/phase1e_station_balanced.csv`, `results/phase1e_t2_station_balanced.csv`, `results/phase1e_t2_station_rates.csv` |
| 4 Arrival-lead curve | `scripts/fig1_arrival.py` | `results/phase3b_arrival_curve.csv` |
| 5 AUC against lead, four regions | `scripts/fig2_auc_lead.py` | `results/multiregion_g_curve.csv` |
| 6 Paired difference from the best control | `scripts/fig3_transfer.py` | `results/multiregion_paired.csv` |
| 7 STA/LTA as a trigger | `scripts/fig_stalta.py` | `results/phase3b_stalta_pairs.csv` |

## Tables

| Table | File |
| --- | --- |
| 1 Dataset construction | `results/phase3b_catalogue_excluded.csv`, `results/phase3b_pair_losses.csv` |
| 2 Model configurations | `results/paper_derived_quantities.json`, constants in `results/phase3b_train.py` |
| 3 Clip-based ROC-AUC | `results/phase1e_model_auc.csv` |
| 4 Positive rate and RMS by station | `results/phase1e_station_rates.csv` |
| 5 Station-balanced ROC-AUC | `results/phase1e_station_balanced.csv` |
| 6 Station-matched ROC-AUC by lead | `results/phase3b_model_summary.csv` |
| 7 Multi-region funnel | `results/paper_multiregion/table_A_funnel.csv` |
| 8 Within-region ROC-AUC at 10 s | `results/paper_multiregion/table_B_within_primary.csv` |
| 9 Evidence summary | assembled in `scripts/strengthen_manuscript.py` from the files above |
| Post-arrival detection | `results/v13_manifest.csv`, `results/v13_tables.md`, `results/v13_section.md` |

## Equations

| Equation | Implementation |
| --- | --- |
| (1) STA/LTA energy ratio, 500 and 10,000 samples | `classic_sta_lta` in `results/phase0_local_audit.py` and `results/phase3b_build.py` |
| (2) Clip label, onset within 150 s of the window start | `results/phase1e_controls.py` (`WINDOW`, `HORIZON`) |
| (3) Positive window before the predicted arrival; negatives 20–70 min before the origin | `results/phase3b_build.py` |
| (4)–(7) Dilated residual TCN, 62,866 parameters, receptive field 85 samples | `TCNWithSafeAttention` in `results/phase1e_controls.py`; count in `scripts/derive_quantities.py` |
| (8) Per-window z-score | `zscore_rows` in `results/phase3b_train.py` |
| (9) Spectral features | `featurize` in `results/phase3b_train.py` |
| (10) Mean of five seeds | `summarize` in `results/phase3b_train.py` |
| (11) ROC-AUC | `sklearn.metrics.roc_auc_score` |
| (12) Paired difference, group bootstrap | `boot_delta` in `results/multiregion_posthoc.py` (1,000 draws) and `results/multiregion_posthoc_finish.py` (200 draws; the manuscript states which file each interval comes from) |
| (13) Youden threshold on the validation scores | `youden` in `results/phase3b_train.py` |
| (14) Pre-specified minimum effect, 0.03 with the interval above zero | `min_effect` in `results/multiregion_posthoc.py` |
| (15)–(16) Binormal power model | `power` in `results/phase3b_build.py`; `min_detectable_auc` in `results/multiregion_posthoc.py` |
| (17) STA/LTA detection fraction and trigger rate | `results/phase3b_v9_rest.py`, `scripts/fig_stalta.py` |

## Original paper tables

These rows are the cells in `Earthquake__ORIGINAL.ipynb` that produced the original-paper tables. The same notebook is also stored as `Earthquake_complete_SEEPS_ORIGINAL_BACKUP.ipynb` and `result/Earthquake_complete_SEEPS.ipynb`. The saved output is the text stored in the notebook cell, unless a file is named. Table 12 has no code.

| Paper item | Notebook cell | Saved output |
| --- | --- | --- |
| Table 1 Deep-learning backbone comparison | cell 98 | printed comparison in the cell output |
| Table 2 Backbone architecture | cell 62, the 16/32/64 TCN with kernel 7 and dilations 1, 2 and 4 | the class definition; the cell has no printed table |
| Table 4 Quantitative performance summary | cell 66 | printed classification report in the cell output |
| Table 5 Temporal generalization | cell 91 | printed classification report in the cell output |
| Table 12 Capability comparison | no code | prose in `SEEPS_final_manuscript.docx` |
| Table 13 Continual learning, EWC versus naive fine-tuning | cell 108 | printed table in the cell output |
| Table 14 Alert policy versus fixed threshold | cell 110 | printed table in the cell output; figure `results/figures_original/fig_rl_policy.png` |
| Occlusion attribution | cell 89 defines `occlusion_saliency`; cell 112 is the run that was saved | printed ablation table; `results/figures_original/fig_scm_attribution.png` and `fig_scm_attribution_v2.png` |
| 935-clip pipeline | cells 1, 30, 31 and 55 for STA/LTA labelling and the RMS gate; `results/phase0_local_audit.py` for the 127/17 cluster split | `train_events.csv`, copied from `results/phase0_stalta_event_index.csv`, with a `file` column equal to `filename` |
| TCN 16/32/64, dilations 1/2/4 | cell 62, and `results/phase1e_controls.py` | class definition in the notebook; later scores in `results/phase1e_model_auc.csv` |

## How to re-create the clip folders

`D:\SEEPS\train` and `D:\SEEPS\test` are those two folders when this repository is checked out at `D:\SEEPS`. They are not stored in git. `data/clips_manifest.csv` lists the 935 training clips and the 212 test clips, with the file name, station, start and end times, sha256, and the IRIS dataselect parameters. From the repository root:

```bash
python scripts/fetch_iris.py --clips
```

The command reads `data/clips_manifest.csv` and writes each file under `train/` or `test/`. A file already present with the listed sha256 is left unchanged. It uses no credentials. The plain command `python scripts/fetch_iris.py`, without `--clips`, only rewrites `results/iris_request_manifest.csv` and does not download the clips.

`train_events.csv` keeps every column of `results/phase0_stalta_event_index.csv`. It also has a `file` column whose values are identical to `filename`. Cells 57, 91 and 101 of `Earthquake__ORIGINAL.ipynb` read `file` and `event_index`. With `DATA_DIR` set to this checkout, those lookups resolve for all 935 training clips (839 before 2024-02-15 and 96 on or after it) and each named miniSEED file is present under `train/`. The training loops in those cells were not run.

## Release check

From the repository root:

```bash
python scripts/regenerate_release_tables.py
python scripts/fetch_iris.py
```

`scripts/regenerate_release_tables.py` reprints Tables 1–14 and Supplementary Tables S1–S3 from the cached result files. It does not train and it does not change `results/numbers_used.csv` or `results/v13_manifest.csv`. The comparison is written to `results/release_tables/comparison.txt`.

Supplementary Table S2, `results/S2_event_station.csv`, has one row per event–station pair. `n_positive_windows_per_g` uses the form `lead:count`, with leads separated by `|`. A cell `0:1|10:1|30:1|60:1` means one positive window at each lead g of 0, 10, 30 and 60 seconds. `n_same_segment_negative_windows` is the count of negative windows taken from the same segment. `n_day_offset_negative_windows` is the count of negative windows taken from the same station at the same hour on other days.

## Tables 1–14 and S1–S3

| Table | Command | Inputs | What the command does |
| --- | --- | --- | --- |
| 1 Deep-learning backbone comparison | cannot be regenerated | none saved | The original TCN / GRU / Transformer comparison is not in a result file. |
| 2 Backbone architecture | cannot be regenerated | `results/paper_derived_quantities.json` has only the revised TCN count | The original configuration table is not saved. |
| 3 Station-matched construction | `python scripts/regenerate_release_tables.py` | `results/phase3b_catalogue_excluded.csv`, `results/phase3b_pair_losses.csv` | Reprints the cached exclusion rows. The rows were built by `python results/phase3b_build.py`, which also downloads waveforms and is not the release command. |
| 4 Quantitative performance summary | cannot be regenerated | none saved | The original classification report is not in a result file. |
| 5 Temporal generalization report | cannot be regenerated | none saved | The original 8,640-window report is not in a result file. |
| 6 Clip-based ROC-AUC | `python scripts/regenerate_release_tables.py` | `results/phase1e_model_auc.csv` | Reprints the cache. It was written by `python results/phase1e_controls.py`, which reads the local feature matrices. |
| 7 Positive rate and RMS by station | `python scripts/regenerate_release_tables.py` | `results/phase1e_station_rates.csv` | Reprints the cache from `python results/phase1e_controls.py`. |
| 8 Station-balanced ROC-AUC | `python scripts/regenerate_release_tables.py` | `results/phase1e_station_balanced.csv` | Reprints the cache from `python results/phase1e_null_and_balance.py`. |
| 9 Station-matched ROC-AUC by lead g | `python scripts/regenerate_release_tables.py` | `results/phase3b_model_summary.csv` | Reprints the cache from `python results/phase3b_train.py`. |
| 10 Post-arrival ROC-AUC by tau | `python scripts/regenerate_release_tables.py` | `results/v13_manifest.csv` | Copies rows with `section=auc`, including PhaseNet. Written by `python results/v13_report.py` and `python results/v15_b2.py`. |
| 11 Alerts within 60 s and false alarms | `python scripts/regenerate_release_tables.py` | `results/v13_manifest.csv` | Copies `delay`, `false_alarm` and `threshold` rows. |
| 12 Capability comparison | cannot be regenerated | none | Qualitative table, no numeric source file. |
| 13 Continual learning (original EWC) | cannot be regenerated | `results/components/CL/cl_metrics.csv` is a different later check | The original two-task EWC table is not saved. |
| 14 Alert policy versus fixed threshold | cannot be regenerated | `results/components/R/run2/policy_costs.csv` is a different later check | The original table is not saved. |
| S1 Clusters | `python scripts/regenerate_release_tables.py` | `results_v14/S1_clusters.csv` | Rewrites `start_utc` and `end_utc` to ISO 8601 with `T` and writes `results/S1_clusters.csv` and `.xlsx`. Built by `python results_v14/export_v14.py`. |
| S2 Event–station | `python scripts/regenerate_release_tables.py` | `results_v14/S2_event_station.csv` | Copies the csv and xlsx. Same export script. |
| S3 STA/LTA bins | `python scripts/regenerate_release_tables.py` | `results_v14/S3_stalta_bins.csv` | Copies the csv and xlsx. Same export script. |

## Experiments that cannot be re-run from this package

The original-paper EWC run, the operating point chosen on the test probabilities, and the original occlusion attribution cannot be re-run from this package. Their waveform inputs are not in the repository, and their result tables were not saved as separate files. `SEEPS_Complete.ipynb` still contains the original EWC and alert-policy classes. Running that notebook downloads nothing by itself and does not reproduce Tables 13 or 14, because the trained weights and the clip waveforms are absent.

The clip-based protocol can be audited from the saved tables above. Re-fitting it requires `results/phase1e_Xraw.npy` and `results/phase1e_Xz.npy` on the machine that holds them. Those feature matrices are local caches. The command, if the matrices are present, is `python results/phase1e_controls.py` from `results/`.

Several analysis scripts contain the absolute checkout path `D:\SEEPS`. The two release commands above use the repository directory that contains the script.

## Where the models and checks are

There is no `src/` package. The code is in `results/` and `scripts/`.

| Piece | File |
| --- | --- |
| M1, M2-TCN, M3, station, log-RMS, hour, weekday | `results/phase3b_train.py` |
| M2-GBM | `results/phase3b_train.py` |
| B1, STA/LTA max ratio, same-segment and day-offset negatives, g windows, 10 min embargo, iasp91 P time | `results/phase3b_build.py` |
| tau windows and the post-arrival split | `results/v13_prepare.py`, `results/v13_train.py` |
| Group bootstrap, paired differences, placebo, permutation, power, leave-one-station-out, distance, magnitude and station strata | `results/v13_train.py`, `results/v13_report.py`, `results/multiregion_posthoc.py` |
| Detection delay and the 1/hour false-alarm threshold | `results/v13_report.py` |
| B2 PhaseNet, SeisBench 0.10.2, weights `instance` | `results/v15_b2.py` |
| Chile, Anza and Turkey at g = 10 s | `results/phase3b_region.py`, `results/multiregion_fetch.py`, `results/multiregion_windows.py`, `results/multiregion_train.py` |
| Chile and Turkey at tau = 3 s | `results/v13_chile.py` |
| Clip-based cluster bootstrap, station-only and log-RMS baselines, balanced subsamples | `results/phase1e_controls.py`, `results/phase1e_null_and_balance.py` |
| IRIS request manifest, no credentials and no download | `python scripts/fetch_iris.py` reads `results/multiregion_fetch_manifest.csv` and `results/phase3b_pairs.csv` |

## Analysis plans

The station-matched design and its amendments are commits `ecdfb4d`, `e4b5cf5`, `17d4052` and `76685bb`. The post-arrival plan was committed in `885a059` before any model in that analysis was trained. Copies of those locked texts are `docs/plan_ecdfb4d.md`, `docs/plan_e4b5cf5.md`, `docs/plan_multiregion_17d4052.md`, `docs/plan_multiregion_76685bb.md` and `docs/plan_v13_885a059.md`. The v14 and v15 release plans are `docs/plan_v14.md` and `docs/plan_v15.md`.
