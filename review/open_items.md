# Open items in manuscript_v4_5.md

No `[PENDING]` and no `[MISSING]` marker remains.

## Markers that stay, by instruction

| Location | Marker | What closes it |
|---|---|---|
| Line 689 | `[DOI to be inserted after the release]` | The Zenodo DOI, after the deposit. Do not invent one. This checkout has no public DOI. |
| Line 718 | `[AUTHORS TO CONFIRM: acknowledgement of the host institution’s computing facility, as in the original submission.]` | The authors confirm or replace the computing acknowledgement. |
| Line 722 | `[AUTHORS TO CONFIRM]` | The authors confirm the funding sentence. |
| Line 726 | `[AUTHORS TO CONFIRM — draft based on the original statement.]` | The authors confirm roles and authorship order. |
| Line 730 | `[AUTHORS TO CONFIRM]` | The authors confirm the competing-interest statement. |
| Line 734 | `[AUTHORS TO CONFIRM OR EDIT, following the journal policy:]` | The authors confirm the AI-tools statement against the journal policy. |

## Methods order

Methods is at line 104, before Results (line 217). Scientific Reports expects Methods last. Nothing was moved. The supervisors decide whether to move Methods.

## Unfinished synthetic runs

Hard stop: 04 Dec 2026 18:00 (Africa/Cairo). At the time of writing, G1 seed 0 at SNR 1 had finished. G1 seed 1, G3 seeds 0 and 1, and G2 seed 0 had not. No conclusion is drawn on G1, G2 or G3 beyond that single seed (line 606). Do not start a new training run to fill them.

## Reported in the text, still not closed as experiments

- The permutation control on the standardised attention units was not recomputed, so the causal module is not credited (Results).
- The station-matched continual-learning sequence was not run.
- False alarms per day on days of continuous data are not reported (Limitations).

## Pointers that were removed because the target does not exist

- Supplementary Tables S9 and S10 are cited in v4.4 and do not exist. The sentences now stand without those numbers. Sources: `results/components/R/table8_source.txt` and `results/components/R/run2/policy_paired.csv`. Giving them supplement numbers would be a new numbering and was not done.
- The 63-event, 94-window list has no supplement number. It is `results/components/G/original_94_histogram.csv` and `results/components/G/table_s2.csv`. Supplement S2 is the station-matched event table and must not be used for this list. The reviewer also asked for magnitude, depth and coordinates of those 94 windows; those columns are not in that file.
- Eq. 18 is not in this manuscript. The two pointers were removed. The implementation statement for the DDQN, the structural model and the graph layer remains.
- Image paths `figs/fig1_design.png`, `figs/fig2_clip_audit.png`, `figs/fig3_kz_controls.png`, `figs/fig4_arrival.png`, `figs/fig5_station_strata.png`, `figs/fig6_funnel.png`, `figs/fig7_regions.png`, `figs/fig8_controls_power.png`, `figs/fig9_transfer.png`, `figs/fig10_gate_funnel.png` and `figs/fig11_policy_costs.png` are not files in the repository. The PNGs under `manuscript/figures/` and `results/components/` use other names. They were not relinked.

## Rounding left as printed

94/935 = 0.100535. The manuscript says 10.1%, which was already the printed form in v4.4. It was not changed to 10.05%.

## Display order left as printed

Fig. 5 is placed before Fig. 4, and Fig. 8 before Fig. 7. Renumbering was not allowed.
