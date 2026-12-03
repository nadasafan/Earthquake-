# Ten sentences a reviewer is most likely to challenge

Each sentence is in `manuscript/manuscript_v4_5.md`. The file is the evidence already on disk.

1. Line 685. "We therefore find no evidence of a pre-onset waveform signal beyond station and noise level in Kazakhstan and Kyrgyzstan." A reader can hear this as evidence of absence. The next sentence says absence of evidence is not evidence of absence, and the limitations state the magnitude, distance, window and lead bounds. File: `results/phase3b_model_summary.csv` (M1 at g = 10 s equals the station-only control).

2. Line 643. "This separation is detection of the arrival, not anticipation of the event, and it belongs to the early-warning regime, not to forecasting." The second clause places g = 0 in the early-warning regime. The allowed reading is the detection-versus-anticipation distinction; the manuscript does not report an early-warning system. File: `results/phase3b_arrival_curve.csv`.

3. Line 533. "The 94 of 935 clips (10.1%) are those above the RMS threshold computed on all clips (44,392.19)." A reviewer who remembers "about 10% pre-quake" may still read 10.1% as the positive-window share. The sentence now ties it to the all-rows threshold, and 91 clips (9.7%) to 45,351.85. File: `results/components/G/gate_counts.csv`.

4. Line 509. "The end-to-end probability of detecting a pre-event window ... is zero by construction." This is easy to quote as "the system detects nothing." The sentence is the gate at g = 10 s, because the window ends before the arrival. File: `results/components/G/end_to_end.csv`.

5. Line 535 area. "the 0.71 threshold, which was chosen on the test probabilities, is treated as an oracle." This withdraws the original Table 8 operating point. The published 1,870 to 1,496 and 650 to 276 are stated as not reproduced. File: `results/components/R/table8_source.txt`.

6. Line 537. "The DDQN therefore did not beat the validation threshold at any of the four cost ratios." File: `results/components/R/run2/policy_paired.csv` (every paired interval includes zero).

7. Line 685. "continual-learning methods changed forgetting by about 0.01 to 0.02 AUC in the clip protocol only." A reader can hear a benefit. The summary verdict is "not supported" as an improvement, and task B was not interpretable. File: `results/components/CL/cl_metrics.csv`. The station-matched sequence was not run: `results/components/CL/station_matched_log.txt`.

8. Line 647. "The causal module estimates statistical dependence in the model’s features, not physical causes of earthquakes, and it is not credited." The counterfactual correlation is below the shuffled graph at every penalty. File: `results/components/SC/counterfactual_units.csv` and `results/components/SC/stability_units.csv`. `decision_SC_v2.json` has `passed` false. The permutation control was not recomputed.

9. Line 685. "An inter-station graph ... scored 0.492 to 0.499 and did not exceed the mean of single-station scores or its controls." File: `results/components/GNN/run2/gnn_auc_v2.csv`. `decision_GNN_v2.json` has `passed` false. The first sample remains tagged invalid: `results/components/GNN/RUN1_TAG.txt`.

10. Line 606. "so no conclusion is drawn on G1, G2 or G3 beyond this single seed." The finished seed's test AUC is 0.987 (0.984 to 0.989). It is not an improvement on G0, and it is not evidence about earthquakes. File: `results/components/SYN/synthetic_auc_m2.csv` and `results/components/SYN/m2_G1_snr1.0_seed0.npz`.
