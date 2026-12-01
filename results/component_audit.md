# Component audit

Date: 26 Nov 2026. Rule from addendum v4: a component may be called a contribution or "validated" only when this table marks it status A, and only in the form the `claim_allowed` column permits. Status C is removed from the manuscript. Decisions D1–D6 still apply on top of status A.

Source of the judgement: `Earthquake_complete_SEEPS.ipynb` (cells and their saved outputs) and `SEEPS(5).docx`. No figure PNG from the experiment cells is in the repo; the figures were written to the Colab data folder. `result/best_model.pth` is 131 bytes and is not a trained checkpoint.

| Component | Where | What was produced | Status | May it stay |
|---|---|---|---|---|
| Transformer embedding inside the hybrid encoder | Not in any forward pass | Nothing | C | No. Remove |
| Transformer as a Table 1 baseline | Cell 98, class `TransEnc` | F1 0.8185, ROC-AUC 0.9479 on the 8,640-window set, 6 epochs, 15,000-window subset | A | Comparison model only, and only if rerun on cluster-level splits. Not part of SEEPS |
| Squeeze-and-excitation module | Not implemented. The pool in cells 62 and 93 is `Conv1d(64,64,1) + ReLU + AdaptiveAvgPool1d(1)` into a linear layer. Channels are not reweighted | Nothing | C | No. Remove |
| Residual dilated TCN that was actually trained | Cells 62, 93, 98, 102. Channels 16/32/64, kernel 7, dilations 1/2/4, symmetric padding, one binary head | Cell 93: accuracy 0.9539, pre-quake F1 0.9655, ROC-AUC 0.9667 (15 epochs, seed 0, 8,640-window future set). Cell 98: F1 0.8080, ROC-AUC 0.9128 | A | Yes, described as this network. The padding is symmetric, so the convolution is not causal |
| Methods TCN (64/128/256 channels, dilations to 256, causal, three 2/5/9-minute heads, weight norm, dropout 0.2) | Not in the notebook | Nothing | C | No. Remove, including the receptive-field figures that belong to this network |
| Hybrid statistical branch | Feature CSVs are written (cells 19–25). Nothing concatenates them with a learned embedding. Cell 46 is logistic regression on five columns of `merged_dataset_cleaned.csv`, a file that is not in the repo | Cell 46 holdout: 42 rows, 6 positives, class-1 F1 0.714, accuracy 0.905. CV ROC-AUC printed as 0.997. Table 4 prints 0.967 in that cell, which is not this output | C | No. Remove the hybrid-encoder claim. Do not present cell 46 as the SEEPS test |
| Structural causal module (linear SEM, do-operator on latent parents) | Not in the notebook | Nothing | C | No. Remove the name and the latent-space claims |
| Attribution figures (Fig. 11) | Cells 112 and 113. Segment replacement on the 120-step input | Cell 113: z = 2.63, empirical p = 0.035, top-3 share 66.2%, top segment steps 115–120, mean probability drop +0.0003 | A | Only as a sensitivity analysis, with the drop of 0.0003 stated. Not a validated causal module |
| StationGNN (stations as nodes) | Not implemented. Cell 106 chains windows inside a minibatch | Cell 106: F1 stays 0.7946; AUC 0.4933 without the chain and 0.5004 with it. The cell says this is not a multi-station result | C | No. Decision D5. One future-work sentence, labelled not evaluated |
| EWC | Cells 103 and 108 | Cell 108: naive forgetting 0.1905 F1, EWC forgetting 0.0059. Cell 103 printed a difference of 0.0031. Both splits contain all 127 training clusters | A | No, until a cluster-disjoint rerun. Decision D4 |
| Dueling DDQN | Not in the notebook | Nothing | C | No. Decision D2 |
| REINFORCE threshold | Cell 104, one sigmoid parameter | Did not beat a fixed threshold of 0.5 (cost +11.9% at 1:1, 0% at 1:3, 1:5 and 1:10) | A | Negative result only. Decision D2 |
| Table 8 "RL" scan | Cell 110, 181 thresholds, cost minimised on the test probabilities | Threshold 0.71, FP 650→276, FN 122→122, cost 1,870→1,496 | C | No. It is not an RL method, and the threshold was chosen on the test set |
| Calibration diagram | Cell 100, on the cell 93 probabilities | ECE 0.0621. No file in the repo prints ECE 0.034 | A | Yes, with 0.0621. The Methods sentence about early stopping on validation AUC is not what cell 93 does (fixed 15 epochs) |
| Temperature scaling | Cell 85, function only, no output | Not run | B | No |
| Streaming evaluation | Cells 68–69 define a scanner. The only run is a synthetic demo that the cell labels as not a scientific result. Table 4's "≈16,000 windows" is cell 66: `train_test_split(test_size=0.2, stratify=y, random_state=42)` on the 84,150 overlapping windows | Cell 66: 16,830 windows, class-1 F1 0.9076, accuracy 0.8787. The manuscript prints accuracy 0.885. The input in that cell is the last 120 raw samples of the 30 s window, not the interpolated input of cell 93 | C | No. There is no continuous-stream score |
| Graded 2-, 5- and 9-minute heads | Named in the abstract and Fig. 9 | No such heads and no such labels | C | No |

## What status A currently allows in the manuscript

The evaluated binary residual TCN (16/32/64, dilations 1/2/4), the calibration diagram with ECE 0.0621, and a plainly labelled sensitivity analysis of the 120-step input. The Transformer, 1D-CNN and BiLSTM rows may be cited later as baselines if they are rerun on the cluster-level splits; the numbers above are from a 15,000-window, 6-epoch subset. EWC and REINFORCE ran, and neither may be listed as a benefit: EWC's two tasks share every training cluster, and REINFORCE did not beat 0.5.

## Removed (status C, or status A with claim disallowed)

Transformer embedding, squeeze-and-excitation, the hybrid encoder, the structural causal module, StationGNN, Dueling DDQN, the Table 8 reinforcement-learning claim, streaming evaluation, and the 2/5/9-minute heads.
