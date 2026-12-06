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

## Analysis plans

The station-matched design and its amendments are commits `ecdfb4d`, `e4b5cf5`, `17d4052` and `76685bb`. The post-arrival plan was committed in `885a059` before any model in that analysis was trained. The written plans are `results/analysis_plan.md`, `results/analysis_plan_multiregion.md` and `results/v13_plan.md`.
