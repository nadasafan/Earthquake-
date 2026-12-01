# Response to Reviewer 1

**Manuscript:** SEEPS: Station Effects Encode Pre-onset Scores of a residual dilated network, tested in four regions

**Authors:** Nada Safan, Gamal F. El-Hady and Hamdy M. Mousa

We thank the reviewer for a careful and constructive report. The comments on window units, test prevalence, gating and the attribution of gains to individual components led us to re-examine the evaluation itself and not only its presentation. This re-examination changed the paper's central finding, so the revision is substantial. We summarise the main changes first and then answer each comment in turn. Reviewer comments are in italics. Section names, tables and figures refer to the revised manuscript.

## Summary of the main changes

1. **Re-examination of the original score.** In the original evaluation, station identity alone, with no waveform input, reached ROC-AUC 0.954, and window log-RMS alone reached 0.957. The temporal convolutional network (TCN) reached 0.967. After per-window amplitude normalisation, the TCN fell to 0.502–0.563 on station-balanced subsamples (Results, "What the clip-based score measures"; Tables 3–5; Figure 3). The high score therefore reflects station amplitude and the STA/LTA labelling rule, not a pre-earthquake signal.
2. **A new, station-matched evaluation.** We built a dataset from continuous IRIS data. It contains 2,212 positive windows before 881 EMSC events (M ≥ 3, ≤ 400 km) and 185,516 negative windows from the same station segments. Splits are event-disjoint and chronological, and the analysis plan was pre-specified (Data, Table 1; Methods). The primary model reached AUC 0.510 (95% CI 0.502–0.519), equal to the station-only control (0.510) (Table 6; Figure 4).
3. **Pre-specified replication in three further regions** (Chile, Anza and Turkey; Tables 7 and 8; Figures 5 and 6). The outcome is the pre-declared category "mixed or underpowered".
4. **Removed components.** The reinforcement-learning alert agent, the station graph neural network, elastic weight consolidation and the causal module are no longer part of the paper. None of them is used in any empirical claim.
5. **Formal definitions, figures and tables.** Methods now give every procedure as an equation that matches the code: the STA/LTA characteristic function and the clip label (Eqs. 1–2), the window geometry (Eq. 3), the network (Eqs. 4–7), normalisation and features (Eqs. 8–10), the ROC-AUC, group bootstrap, paired differences and Youden threshold (Eqs. 11–13), the decision rule and power model (Eqs. 14–16), and the detection probability and false-trigger rate of STA/LTA (Eq. 17). New figures show the labelling geometry (Figure 1), the dataset (Figure 2), the station shortcut (Figure 3) and STA/LTA as a trigger (Figure 7). New tables list the model configurations (Table 2) and summarise what each analysis tested (Table 9).
6. **New framing.** The title, abstract, introduction and discussion now separate window classification from forecasting, early warning, detection and precursor identification. The paper makes no claim of forecasting, early warning or a physical precursor.

## Title

> *The title overclaims and should be reconsidered.*

We agree. SEEPS is now the abbreviation of the title itself: Station Effects Encode Pre-onset Scores. The full title is "SEEPS: Station Effects Encode Pre-onset Scores of a residual dilated network, tested in four regions". Station identity reached ROC-AUC 0.954 and window log-RMS 0.957, against 0.967 for the network, which is the encoding the title names. The former expansion, "self-evolving earthquake perception system", and the phrases "causal reasoning" and "reinforcement-based continual learning" are not the abbreviation: those components are not used in any reported experiment. The four-region clause covers the station-matched tests, three of which are underpowered. The title makes no forecasting claim.

## Abstract

> *Clarify the difference between forecasting and window classification; remove "each mechanism validated", since the GNN and causal module are not validated.*

The abstract has been rewritten. It describes the task as classifying 30 s windows that precede an onset or a predicted P arrival. It reports the original score together with the station-only and log-RMS controls (0.967 against 0.954 and 0.957). It reports the station-matched result (0.510, equal to the station-only control). It states that class separation appears only when the window ends at the predicted P arrival (AUC 0.57–0.62), which is detection, not anticipation. It closes with: "We make no claim of forecasting, early warning or a physical precursor." The phrase "each mechanism validated" has been deleted, together with every mention of the graph network and the causal module.

## Introduction

> *Discuss early warning, detection, short-term forecasting and precursor identification.*

The Introduction now opens by separating four problems:

- earthquake early warning, which acts after rupture has begun, with lead times of seconds to tens of seconds;
- detection and phase picking, which identify events that have already occurred;
- short-term forecasting, which estimates elevated probabilities over hours to weeks;
- precursor identification, which looks for physical signals that precede rupture.

It then sets out the three conditions a pre-event classifier must meet before its score can be read as evidence of forecasting. Negative windows must be matched in station, time and noise. Labels must be defined without a detector the model could imitate. Test events must be independent of training events.

## Related work

> *STA/LTA should be treated as an event trigger, not as a forecasting baseline.*

We agree, and a new subsection, "STA/LTA as an event trigger", says so explicitly. STA/LTA responds after energy has arrived and has no notion of lead time. We therefore no longer compare it with the classifiers on forecasting metrics. It appears in two roles only: as the labelling detector in the clip-based protocol, and as a trigger evaluated on catalogue events through its detection probability and false-trigger rate (Results, "STA/LTA as a trigger on the same events").

## Methodology: dataset and sampling

> *935 windows with only 94 pre-quake windows; provide an event-level table (earthquake ID, origin time, magnitude, depth, coordinates, station distance, number of windows, precursor-interval duration).*

The 935 units were 240 s recordings (clips) at six stations, not independent windows. Clips that overlap in time record the same seismic episode at different stations. The 935 clips form 144 clusters, and the revised paper treats the cluster as the independent unit. All splits are by cluster, never by window (Data, "Clip dataset"). Of the 935 clips, 521 match a catalogue event, 104 have an STA/LTA onset without a catalogue match, and 310 have no onset. Labels in this protocol are defined by the STA/LTA onset rule in Methods; the earlier manual "pre-quake" label is not used.

Event-level tables are now provided:

- **Supplementary Table S1** (clip protocol, cluster level): the catalogue events touched by each of the 144 clusters.
- **Supplementary Table S2** (station-matched dataset): the 881 events, one row per event–station pair. Each row gives the event ID, origin time, magnitude, depth, latitude, longitude, station, epicentral distance, number of positive windows, window span, number of same-segment negatives, group and split.

In the station-matched dataset, positive windows are 30 s long and end g = 0, 10, 30 or 60 s before the predicted first P arrival. The interval assessed before each event is therefore stated explicitly, not inferred (Eq. 3; Figure 1B, C). Figure 2 shows the magnitude–distance range of the pairs, the chronological split and the pairs per station.

## Methodology: STA/LTA and RMS gating

> *Report the gating counts: total continuous windows, windows rejected by each gate, missed earthquakes and end-to-end detection probability.*

The revised design has no RMS-quantile gate, and the positive label comes from the catalogue, not from a detector. STA/LTA is used only as an exclusion screen, to keep event–station pairs not preceded by a trigger, and its effect is counted in Table 1. Of 3,746 candidate event–station pairs:

- 254 were removed because another catalogue arrival fell within 10 min before the predicted P arrival;
- 824 were removed by the STA/LTA screen;
- 338 were removed by HTTP 404 errors;
- 81 were removed as unreadable or not sampled at 100 Hz;
- 37 were removed because the window fell outside the file.

The remaining 2,212 positive windows were matched with 185,516 same-segment negative windows. Equivalent funnels for Chile, Anza and Turkey are in Table 7. As a trigger, STA/LTA detected 1,024 of 3,071 readable event segments (33.3%) within 10 s before to 60 s after the predicted arrival, so 2,047 segments had no hit. Its median delay was 4.4 s after the predicted arrival, 83% of hits fell after the arrival, and it fired 6.13 times per hour on the 20–70 min pre-origin stretch. Hit rates by magnitude and distance are in Supplementary Table S3 and Figure 7, and Eq. (17) defines both quantities. Detection also depends strongly on the station: the trigger detected 0 of 73 pairs at BTLS and 25 of 686 (3.6%) at JNKS, the two noisiest stations, against 295 of 573 (51.5%) at TARG. A label defined by this detector therefore inherits the station's noise level, which is the mechanism behind the original score. We did not run a gated pipeline on days of continuous data. We therefore state as a limitation that false alarms per day and end-to-end detection probability on a full stream are not reported (Limitations, "No full-stream evaluation").

## Station graph neural network

> *Remove the GNN from the empirical claims or run real multi-station experiments.*

We removed it. All models in the revised paper process one station at a time, and the paper makes no multi-station claim. The Limitations section states that no multi-station or physical validation was performed.

## Reinforcement learning

> *Show that the reported gains (20% and 57.5%) come from reinforcement learning and not from moving the threshold from 0.5 to about 0.71.*

We could not establish that these gains came from reinforcement learning rather than from the threshold change, so the reinforcement-learning agent and the figures derived from it have been removed. All results in the revised paper are reported as ROC-AUC (Eq. 11), which does not depend on a decision threshold. The validation threshold (Youden's index, Eq. 13) is computed only on validation scores and is reported only as an operating point. No result depends on a choice of threshold.

## Results: test-set prevalence

> *The test set has 66% positives, against about 10% in the original data; give event-level counts, continuous-time prevalence and the number of earthquakes.*

The reviewer is correct, and the revised Methods report this explicitly. In the clip protocol, the later test set has 8,640 windows, of which 5,696 (65.9%) are positive, from 17 independent clusters. The station-matched test fixes this. It contains 46,890 windows, 522 of them positive (about 1.1%, between 1.04% and 1.22% at each station), from 173 earthquakes in 165 event groups (Data; Figure 2; Figure 4 legend). Training used 527 events in 430 groups and validation 181 events in 158 groups. Because ROC-AUC does not depend on prevalence, scores from the two protocols can be compared. A prevalence for fully continuous time cannot be computed without a full-stream evaluation, which we list as a limitation.

## Discussion: predictive signal versus physical precursor

> *Distinguish a "predictive signal associated with pre-onset seismic waveforms" from a "physical earthquake precursor".*

The Discussion now defines both terms. A predictive signal associated with pre-onset seismic waveforms is a statistical claim: a model separates pre-onset windows from matched control windows above chance, on events it has not seen. A physical earthquake precursor is a claim about mechanism. It requires a signal linked to a process in the source region, replication across regions, and the exclusion of alternative explanations. Our data do not support the first claim: the primary AUC of 0.510 equals the station-only control. The second claim would require more than the first. The earlier high scores support neither.

## Additional analyses not requested

To test whether the null result is specific to one region, we repeated the station-matched design in Chile, Anza (southern California) and Turkey under a plan locked before any waveform was requested. No model met the pre-declared minimum-effect rule against its best control. The realised power at AUC 0.55 was 0.420, 0.370 and 0.425, and the minimum detectable AUC was 0.579, 0.585 and 0.569. The outcome is therefore reported as "mixed or underpowered", and we do not read it as evidence of absence (Results; Tables 7 and 8; Limitations). The post hoc analyses are listed separately in Methods. All code, results files and figure scripts will be released with the paper (Data and code availability).

We hope the revised manuscript addresses the reviewer's concerns.
