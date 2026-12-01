# Supervisor summary

## What the editor and reviewer asked

The editor's concerns were: the distinction between forecasting and pre-event waveform classification; the independence of the evaluation samples; insufficient validation of some components; and a limited regional dataset with no independent cross-region validation.

## What the new manuscript does about each

The Introduction separates early warning, detection and phase picking, short-term forecasting, and precursor identification, and the Results separate an arrival inside the window from a window that ends earlier (Figure 1, Table 5).

Positives and negatives in the station-matched test share station, hour and trace, and the test events are later than the training events (Table 1; 165 test groups).

The 0.967 score is set next to a station-identity model and a log-RMS model (Table 2), and the station-matched test is set next to those controls (Table 5).

The same station-matched design was run in Chile, Anza and Turkey under a plan locked before the waveforms were requested (Tables 6 and 7, Figures 2 and 3). The pre-declared outcome is mixed or underpowered.

## Decision that needs the supervisors' approval

The paper has been re-scoped. The original claims (accuracy 0.954, ROC-AUC 0.967 as a finding, and the EWC, RL and causal-attribution results) are not reported as findings. The 0.967 is shown to be reproduced by a station-identity model that uses no waveform. The title and the framing have changed. SEEPS now expands to Station Effects Encode Pre-onset Scores. The original modules (self-evolving learning, causal reasoning and reinforcement) are not carried into this paper.

Consequences for the response letter: the letter cannot defend the original accuracy, the EWC, the reinforcement-learning policy, or the causal module as results of this paper. It should say that the review led to a re-analysis, that the reported score was a station shortcut, and that the station-matched and multi-region tests are the evidence now offered.

## Headline results

The primary model at g = 10 s scored 0.510 (0.502–0.519), the same as the station-only control (0.510).

When the window ended on the predicted P arrival, models scored about 0.57–0.62.

The multi-region outcome category is mixed or underpowered.

A placebo from the same files scored outside the ±0.02 margin in Chile (0.550) and Anza (0.536).

Realised power at AUC 0.55 was at most 0.425, and the minimum detectable AUC at power 0.80 was 0.569–0.585.

No region met the minimum-effect rule against its best control.

## What is still open

The Zenodo DOI, the repository URL (this checkout has no git remote), author roles, the AI statement, the computing acknowledgement, and whether to move Methods to the end. The list is in `manuscript/OPEN_ITEMS.md`.

## What the supervisors are asked to do on 2 December

Read for scientific accuracy. Mark any sentence that overstates. Confirm the authorship order and the back-matter statements. Approve the re-scoping before the response letter is written.
