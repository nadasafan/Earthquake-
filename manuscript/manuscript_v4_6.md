# Station amplitude confounds pre-onset seismic waveform classification: a shortcut audit and a station-matched evaluation in four regions

Nada Safan\*, Gamal F. El-Hady & Hamdy M. Mousa

Computer Science Department, Faculty of Computers and Information, Menoufia University, Shebin Elkom 32511, Egypt. nada.safan0843@ci.menofia.edu.eg, gamal.farouk@ci.menofia.edu.eg, hamdimmm@hotmail.com

\*Corresponding author: Nada Safan

**Keywords:** seismic waveform classification; shortcut learning; STA/LTA; station effects; evaluation design; earthquake forecasting

## Abstract

Deep-learning models are often reported to recognize seismic waveforms that precede earthquakes, but evaluation designs can let labeling artifacts stand in for precursors. We audited a residual dilated temporal convolutional network (TCN) that reached AUC 0.967 on 30 s windows preceding STA/LTA onsets in clips from Kazakhstan and Kyrgyzstan. A station-identity model with no waveform input scored 0.954, and window log-RMS alone 0.957. After per-window amplitude normalization the TCN fell to 0.502–0.563 on station-balanced subsamples. A station-matched test from continuous IRIS data (2,212 windows before 881 EMSC events, 185,516 same-segment negatives, event-disjoint splits, pre-specified plan) gave AUC 0.510 (95% CI 0.502 to 0.519), equal to the station-only control (0.510). Classes separated only when windows reached the predicted P arrival, which is detection, not anticipation. Replication in Chile, Anza and Turkey was underpowered and inconclusive. The STA/LTA gate passed none of the pre-event windows, and neither a DDQN alert policy nor an inter-station graph improved on simple controls. We make no claim of forecasting, early warning or a physical precursor.

## Introduction

Four different problems are often grouped under “earthquake prediction”, and each needs different evidence. Earthquake early warning (EEW) issues alerts after rupture has begun, using the first seconds of P-wave data to warn of stronger shaking that has not yet arrived. Lead times are seconds to tens of seconds [1]. Earthquake detection and phase picking identify events that have already occurred, from classical short-term average/long-term average (STA/LTA) triggers [2,3] to deep networks such as Earthquake Transformer and PhaseNet [4,5]. Short-term forecasting estimates elevated probabilities of future events over hours to weeks, mainly from clustering statistics [6]. Precursor identification looks for physical signals that precede rupture. Despite decades of effort, no short-term precursor has been shown to be reliable [7].

Neural-network studies of earthquake prediction often report high scores for separating “pre-event” waveform windows from background windows, and a meta-analysis of that literature points to limited comparison with simple baselines and limited reproducibility [8,9]. A high score is not evidence of forecasting, or of a physical precursor, unless three conditions hold. Negative windows must come from the same stations, hours and noise conditions as positive windows. Classes must be defined without a detector that the model could imitate. Test events must be independent of training events. When a label depends on a detector such as STA/LTA, or when the classes come from different stations, a classifier can reach a high score by learning which station or noise level it is looking at. This failure is an instance of shortcut learning [10].

We examine this issue on a concrete case. A residual dilated temporal convolutional network (TCN) was trained for pre-onset waveform classification of 30 s windows cut from 240 s clips recorded at six stations in Kazakhstan and Kyrgyzstan. A window was positive if an STA/LTA onset fell inside it or within the 120 s after its end. The model reached an area under the receiver operating characteristic curve (AUC) of 0.967 on a later test period. We ask whether that score reflects a pre-onset waveform pattern, and we test three alternative explanations: station identity, amplitude or noise level, and contamination of the window by the arrival itself. We then build a station-matched evaluation from continuous data under a pre-specified analysis plan, and we measure how performance depends on how long before the predicted P arrival the window ends. We finally repeat the station-matched design, under a separate pre-specified plan, in three further regions.

This paper makes five contributions.

1. A shortcut audit of the clip-based protocol. A station-identity model with no waveform input reproduces the TCN’s score on two test sets (17 and 35 independent time clusters, the second including a station absent from training).
2. A station-matched evaluation from continuous IRIS data. Positives and negatives share station, hour and trace. Positives are defined from an independent earthquake catalog, not from a detector. Test events are disjoint from, and later than, training events. The analysis plan was committed before any model was trained on these data, and its two amendments are disclosed.
3. A characterization of class separation as a function of the lead time before the predicted P arrival, which distinguishes anticipation of an event from detection of its arrival.
4. A pre-specified replication in three further regions (Chile, Anza, Turkey), which is reported as underpowered and inconclusive.
5. A test of the components of the original system (gating, alert policy, continual learning, structural causal module (SCM) and inter-station graph) against matched controls and under a protocol committed before any test split was scored.

The Abstract states this limit, and the Conclusions repeat it: we make no claim of forecasting, early warning or a physical precursor.

## Related work

### STA/LTA as an event trigger

STA/LTA compares the mean absolute amplitude in a short window with that in a long window and declares an onset when the ratio exceeds a threshold [2,3]. It is an event trigger: it responds after energy has arrived and has no notion of lead time. It is therefore not a forecasting baseline, and we do not compare it with the classifiers on forecasting metrics. We use it in two roles. In the clip-based protocol it is the detector that defines the labels. In the station-matched dataset we measure it as a trigger, through its detection probability on catalog events and its false-trigger rate.

### Deep learning for detection, picking and early warning

Deep networks now detect events and pick phases at or above the quality of analyst workflows, including convolutional and recurrent detectors [11,12], Earthquake Transformer [4] and PhaseNet [5], with standard benchmarks in SeisBench [13]. EEW models such as the transformer earthquake alerting model estimate source parameters from the first seconds after the P arrival [14]. In all of these the target is an event that is already under way, and the input contains its arrival.

Table 3 lists the controls and the question each one answers.

| Control | Inputs | What a high AUC would show | Protocol |
|---|---|---|---|
| Station one-hot | Station identity | Whether the label can be read from the station | Both |
| Log-RMS | Logarithm of the window RMS | Whether amplitude or noise level separates the classes | Both |
| Hour of day; day of week | Clock time | Whether time of day or week separates the classes | Both |
| Maximum STA/LTA ratio | Largest ratio in the window | Whether the detector response alone separates the classes | Both |
| Window start offset | Offset of the window in the clip | Whether position in the clip separates the classes | Clip only |
| Onset-in-clip diagnostic | Whether the clip contains an onset | How the label is built; unavailable at test time | Clip only |
| Placebo | Windows from the same segment, at least 15 min earlier than the g = 10 s window | Whether structure shared within a file separates the classes | Station-matched |
| Group label permutation | Labels permuted by group | Noise level of the AUC at this test size | Station-matched |
| Leave-one-station-out log-RMS | Log-RMS, refitted without the held-out station | Whether amplitude transfers between stations | Station-matched |

Table 3. Control models. None of them sees waveform shape.

### Evaluation pitfalls

Shortcut learning describes models that solve a benchmark through features that correlate with the label but are not the intended signal [10]. In seismology such features include station identity, instrument gain, background noise level and time of day. Reviews of machine learning in seismology and a meta-analysis of neural-network earthquake-prediction studies stress the need for strong baselines and careful splits [8,9]. Splits made at window level are a further risk: overlapping windows from one event end up in both training and test sets. We therefore split by event, compare against baselines that carry only station, amplitude or clock information, and report the number of independent events behind every result.

## Data

### Overview of the two evaluation designs

We use two designs in this paper (Fig. 1). The clip-based protocol is the one in which the original score was obtained: short clips of continuous recordings are cut into 30 s windows, and a window is labeled positive when the first STA/LTA onset of the clip falls inside it or within the 120 s after its end. The label is therefore produced by a detector, and the clips come from stations with different background levels. The station-matched protocol is built to remove that confound: every positive and every negative window is cut from the same continuous segment of the same station, the positive window ends a fixed lead g before the predicted first P arrival of a catalog event, and the positive label comes from an independent earthquake catalog. The same residual TCN, the same control models and the same bootstrap are used in both, so that differences in the results can be attributed to the design and not to the model.

![](figs/fig1_design.png)

**Fig. 1** The two evaluation designs. **a** Clip-based protocol: 30 s windows cut from 240 s clips. The label is defined by the first STA/LTA onset (red). **b** Station-matched protocol: one continuous segment per event–station pair, from 70 min before to 5 min after the catalog origin. Negative windows are cut 20–70 min before the origin, and the positive window ends g seconds before the predicted first P arrival (iasp91). STA/LTA is the short-term average/long-term average.

Data sources. Waveforms are the vertical channel (HHZ) at 100 Hz from the IRIS Data Management Center (networks KC, KR and QZ for Kazakhstan and Kyrgyzstan; C1 for northern Chile; AZ for Anza, California; KO for Turkey). Earthquake origins come from the EMSC catalog for Kazakhstan and Kyrgyzstan, with the USGS catalog used to cross-check, and from the USGS ComCat for the three further regions. Predicted arrivals use the iasp91 velocity model with the catalog origin time and depth.

### Clip dataset (clip-based protocol)

The clip dataset has 935 clips of 240 s at 100 Hz on the vertical channel (HHZ), recorded at six stations in Kazakhstan and Kyrgyzstan (QZ.TLG, QZ.BTLS, QZ.SHLS, KC.TARG, KR.JNKS, KR.ARLS) on 37 days between 13 January 2023 and 28 February 2024. A second set of 212 clips (2024-03-03 to 2024-12-28) adds the station KR.BAET, which is absent from the first set. Clips whose time spans overlap, allowing a 60 s gap, form one cluster, because they record the same seismic episode at different stations. The 935 clips form 144 clusters, 127 before 15 February 2024 and 17 on or after it. The second set has 35 clusters. We count clusters, not clips or windows, as independent units. A clip is not an earthquake.

We matched clips to the EMSC catalog (1,845 events down to M 1.6 in the study box) and the USGS catalog (259 events, none below M 3.9), using station coordinates from IRIS and a 200 s travel-time window. Of the 935 clips, 521 matched a catalog event, 104 clips with an STA/LTA onset did not, and 310 clips had no onset. 143 of the 144 clusters touch at least one catalog event, but only 50 touch a single catalog event. The others touch two to seven. Matched epicentral distances range from 44 to 586 km (median 248 km). The cluster-level event table is Supplementary Table S1.

### Station-matched continuous dataset

We built a second dataset from continuous data to remove the station confound. Candidate pairs were EMSC events with M ≥ 3 within 400 km of a station, from 1 January 2023 to 31 December 2024, at the six stations above and KR.BAET (data from 9 July 2024). For each retained pair we requested one segment from the IRIS dataselect service, from 70 min before to 5 min after the origin time, and we cut every window from that segment with the same code. Table 1 gives the counts.

| Item | Count |
|---|---|
| Candidate event–station pairs (M ≥ 3, ≤ 400 km) | 3,746 |
| Removed: other catalog arrival within 10 min before the predicted P arrival | 254 |
| Removed: STA/LTA onset within 10 min before the window end | 824 |
| Removed: HTTP 404 from dataselect | 338 |
| Removed: unreadable file or sampling rate not 100 Hz | 81 |
| Removed: window not contained in the file | 37 |
| Positive windows | 2,212 (881 events, 753 groups) |
| Same-segment negative windows | 185,516 |
| Day-offset negative windows | 7,373 |
| Downloaded volume | 1.93 GB in 11,727 files |

Table 1. Construction of the station-matched dataset. Pairs can be removed for more than one reason, so the removals are reported per reason.

A positive window is 30 s long and ends g seconds before the predicted first P arrival (iasp91 phases P, p or Pn, from the catalog origin and depth). Negative windows come from the same segment, between 20 and 70 min before the origin, and are excluded if a catalog event of any magnitude has a predicted arrival within 10 min before or 5 min after the window, or if STA/LTA triggers within ± 5 min. A second negative set, the day-offset set, takes windows from the same station at the same hour of day on days ± 1 and ± 2, with no catalog event within ± 30 min. Positive and negative windows therefore share station, hour and trace, and the positive label comes from the catalog, not from a detector. Supplementary Table S2 lists the 881 events with origin time, magnitude, depth, coordinates, station distance and window counts.

Events within 30 min of each other form one group. We split groups chronologically with a 10 min embargo (which removed nothing): 430 training groups (527 events), 158 validation groups (181 events) and 165 test groups (173 events). KR.BAET has no training positives and 104 test positives. Positives are about 1.1% of test windows, between 1.04% and 1.22% at each station.

## Methods

### Labels in the clip-based protocol

Each clip was cut into 90 sliding windows of 30 s with a 1 s stride, so neighboring windows overlap by 29 s. A window is positive if the first STA/LTA onset of the clip falls inside the window or within the 120 s horizon after its end (the onset lies within 150 s of the window start). Otherwise it is negative. STA/LTA used the classic ratio of mean absolute amplitudes over 500 and 10,000 samples, with trigger on at 1.5 and off at 0.5 [2,3]. Because the long window is 10,000 samples, no onset can occur before 99.99 s. The training set (clips before 15 February 2024) has 75,510 windows (26,749 negative, 48,761 positive). The later test set (17 clusters) has 8,640 windows (2,944 negative, 5,696 positive, 65.9% positive). All splits in this paper are by cluster, never by window.

### Classifier

The classifier is the TCN [15,16]. It has three residual blocks with 16, 32 and 64 channels, kernel size 7 and dilations 1, 2 and 4, with symmetric (non-causal) padding, followed by pooling and one binary output. Its input is the 30 s window interpolated to 120 samples. In the clip-based protocol it was trained with Adam [17] at a learning rate of 1×10⁻³, batch size 64 and 15 epochs, without validation-based epoch selection.

In the station-matched evaluation we trained three model families, each with 5 seeds and each for four values of the lead g (0, 10, 30 and 60 s):

- **M1 (primary):** the same TCN on the same 120-sample input, without per-window normalization.
- **M2 (richer input):** the TCN family on the 100 Hz waveform band-passed and cut to 3,000 samples, and gradient-boosted trees on handcrafted spectral and amplitude features. These test whether a null result is caused by the 120-sample input discarding spectral content.
- **M3:** the M1 and M2 networks with per-window z-scoring of the input.

Early stopping and all model choices used validation groups only; the test groups were scored once per configuration.

*Training settings.* Every waveform model is the residual TCN described above (channels 16/32/64, kernel 7, dilations 1/2/4, symmetric padding, attention pooling, one binary head). Five seeds (0–4) were trained for every configuration. Training used Adam with a learning rate of 0.001 for at most 15 epochs. The kept epoch was the one with the highest validation AUC, and training stopped after three epochs without an improvement of 0.0001. Youden’s threshold was taken on the validation scores and is reported only as an operating point. To handle the class imbalance (positives are 1.1% of test windows), each epoch used every training positive and an equally sized random draw of training negatives (balanced sampling). The gradient-boosted model used one such draw per seed. The ratio was fixed before any test score was computed and was not searched. M2 uses the 100 Hz waveform after a 1–20 Hz fourth-order zero-phase Butterworth band-pass, cut to 3,000 samples, and a gradient-boosted tree model on eight features (log RMS, kurtosis, spectral entropy, dominant frequency, band powers in 1–5, 5–10 and 10–20 Hz, and a 0.5 s / 5 s STA/LTA ratio) [AUTHORS: add library and hyper-parameters]. Two implementation limits deviate from a literal reading of the plan and were fixed before test scores were used: the epoch of the 3,000-sample networks was selected on all validation positives and 2,000 validation negatives (seed 0), while reported test metrics use every test window. And placebo positives are at least 15 minutes earlier than the g = 10 s window, because the downloaded segment does not extend 15 minutes past it. Every AUC reported for a model is the AUC of the score averaged over the five seeds.

Table 2 lists the model families.

| Family | Input | Normalization | Model | Training and selection |
|---|---|---|---|---|
| M1 (primary) | 30 s window interpolated to 120 samples; raw counts | none | Residual TCN (channels 16/32/64, kernel 7, dilations 1/2/4, attention pooling, one binary head) | 5 seeds; epoch with highest validation AUC; balanced sampling |
| M2 (TCN) | 100 Hz waveform, 1–20 Hz band-pass, 3,000 samples | none | Same TCN | as M1 |
| M2 (GBM) | Eight features: log RMS, kurtosis, spectral entropy, dominant frequency, band powers (1–5, 5–10, 10–20 Hz), 0.5 s / 5 s STA/LTA ratio | none (features) | Gradient-boosted trees | one balanced draw per seed; 5 seeds |
| M3 | M1 or M2 waveform input | per-window z-score | Same TCN | as M1 |

Table 2. Model families of the station-matched evaluation. All were trained at four leads (g = 0, 10, 30, 60 s). TCN is the temporal convolutional network. GBM is gradient-boosted trees. RMS is the root mean square. STA/LTA is the short-term average/long-term average. AUC is the area under the receiver operating characteristic curve. Hz is hertz.

### Control models

Controls use no waveform shape. They are logistic regressions on station identity (one-hot), on log-RMS of the window, on hour of day and on day of week, and on the maximum STA/LTA ratio. In the clip-based protocol we added a model that sees only the window’s start offset in the clip, and a diagnostic that knows whether the clip contains an onset, which is unavailable at test time and is reported only to show how the label is built. In the station-matched evaluation we added a placebo (windows from the same segment, at least 15 min earlier than the g = 10 s window) and a label permutation by group. A model with real signal should beat each control. A control that scores well shows a shortcut.

### Evaluation

Every window of the test groups is scored. No STA/LTA or RMS gate selects windows (STA/LTA is used only to exclude windows near triggers when the dataset is built, Table 1). The primary metric is AUC. Intervals are cluster or group bootstraps with 1,000 resamples of whole clusters (clip protocol) or groups (station-matched). The station-balanced subsample draws 200 random sets of k positive and k negative windows from stations that have both classes (k = 32 for the 17 clusters, 39 for the 35 clusters). We also report AUC per station, by magnitude (M < 4, M ≥ 4) and distance (≤ 200 km, 200–400 km) stratum, and under leave-one-station-out. The same evaluation was applied in the three further regions (see “Multi-region replication design”). With 165 test groups, a simulation shows that the design detects an AUC of 0.55 at a power of 0.98, and an AUC of 0.60 or higher at a power of 1.00.

### Metrics, intervals and decision rules

AUC is the probability that a randomly chosen positive window receives a higher score than a randomly chosen negative window. 0.5 is chance. It is the primary metric because positives are about 1.1% of the test windows and AUC does not depend on a threshold. PR-AUC is reported only to show that precision stays near the base rate. Expected calibration error (ECE) and the sensitivity and specificity at the validation Youden threshold are exploratory. The scores of the five seeds were averaged before the AUC was computed. The mean and the standard deviation of the five per-seed AUCs are given for the primary configurations.

Intervals are 95% percentile intervals of 1,000 bootstrap resamples of whole groups (events within 30 min of each other), so that windows of the same event are never separated. The difference between a model and a control is computed on the same resamples (paired bootstrap), which cancels the variation they share. A control passes the margin criterion if its AUC lies within 0.02 of 0.5. Realized power was estimated by simulation at the observed number of test groups, windows and positive events (200 simulated test sets at a target AUC of 0.55), and the minimum detectable AUC is the smallest target AUC at which the simulated power reaches 0.80. Simulation details are in the released code.

### Pre-specified analysis plan and amendments

The analysis plan for the station-matched evaluation was committed to version control (commit ecdfb4d, 26 November 2026) before any waveform segment was requested. It fixed the event stratum (M ≥ 3, ≤ 400 km), the matching rules, the splits and the primary endpoint. Two amendments were committed (commit e4b5cf5, 27 November 2026) after the dataset was built and before any model was trained on it.

1. **Primary lead.** The plan used g = 0 s. Errors in origin time, location and velocity model are several seconds (the predicted arrival precedes the STA/LTA trigger by a median of 3.9 s, and 81% of triggers fall within 10 s of it), so a g = 0 window can contain the first arrival. The primary lead became g = 10 s. G = 0, 30 and 60 s are secondary.
2. **Control margin.** A control passes if its AUC lies within 0.02 of 0.5. The margin was chosen after we saw the control values and before any model outcome. Without it, the station-only control (AUC 0.510, interval 0.505–0.514) would fail by one AUC point.

The plan set no minimum effect size. Our reading of the primary result therefore rests on comparing the model with the station-only control, a choice made after the results were known. We report it as such.

### Timeline and decision rules

Table 4 lists the commits that fix the order of events, and Table 5 the decision rules. The plan for the Kazakhstan/Kyrgyzstan station-matched test set no minimum effect size; the multi-region plan did (Table 5).

| Commit | Time (UTC+02:00) | Content |
|---|---|---|
| ecdfb4d | 26 Nov 2026, 17:40:16 | Locks the station-matched plan before any segment is downloaded |
| e4b5cf5 | 27 Nov 2026, 16:28:18 | Amendments A1 (primary lead g = 10 s) and A2 (margin 0.02) before any model is trained |
| 17d4052 | 28 Nov 2026, 20:11:07 | Locks the multi-region plan before any new waveform is requested |
| 76685bb | 28 Nov 2026, 21:03:19 | Amends the multi-region plan; declares Turkey underpowered |
| — | 28 Nov 2026, 21:04:22 | First waveform request for Chile, Anza and Turkey |
| — | 30 Nov 2026 | Post hoc analyses listed in Methods (no setting changed) |

Table 4. Order of commits and requests. Each plan was committed before the data or models it governs existed.

| Item | Rule |
|---|---|
| Unit of analysis | Event group (events within 30 min); chronological split with 10 min embargo |
| Primary lead | g = 10 s (amendment A1); g = 0, 30 and 60 s exploratory |
| Primary endpoint | AUC of the seed-averaged score on every test window |
| Control margin | A control passes if its AUC is within 0.02 of 0.5 (amendment A2) |
| Minimum effect (multi-region) | Model AUC exceeds the best control by at least 0.03 and the lower end of the paired 95% interval is above 0 |
| Best control | Highest AUC among station one-hot, log-RMS, hour of day and day of week |
| Outcome category when no region meets the rule and power is low | “Mixed or underpowered” |

Table 5. Pre-specified decision rules.

### Multi-region replication design

We repeated the station-matched design in three further regions: northern Chile (network C1), Anza, California (network AZ) and Turkey (network KO). The multi-region plan was locked in commit 17d4052 (28 November 2026, 20:11:07 UTC+02:00) and amended in commit 76685bb (21:03:19) before any waveform for these regions was requested. The first waveform request was made at 21:04:22. Regions were chosen from catalog pair counts and a rule of at least 30 test groups, before any model score from the new regions existed. The plan fixed the stratum (M ≥ 3, epicentral distance ≤ 400 km), the primary lead (g = 10 s), the models (M1 and M2), the controls, the ± 0.02 margin and a minimum-effect rule: a model had to exceed its best control by at least 0.03 AUC, and the lower end of the paired group-bootstrap interval of that difference had to be above zero. The best control is the one with the highest AUC among station one-hot, log-RMS, hour of day and day of week. The placebo and the label permutation are reported separately. The amendment declared Turkey underpowered (expected power 0.45 at AUC 0.55). After the first request, no setting, threshold, window, stratum or model was changed.

Event catalogs for the three regions came from the USGS ComCat and waveforms from the IRIS data-selection service. Pairs were screened as for Kazakhstan/Kyrgyzstan: pairs with an STA/LTA trigger in the 10 min before the window end were removed. Controls were station one-hot, log-RMS, hour of day, day of week, a placebo window taken earlier in the same file, and a label permutation. Realized power at AUC 0.55 was computed by simulation with the test-group counts of each region. Three transfer settings were evaluated: zero-shot (the Kazakhstan/Kyrgyzstan configuration refitted, because the archived run stored scores only; the refit reproduces the M1 AUC of 0.510 (0.502–0.519), and the M2 point AUCs of 0.499 and 0.504), leave-one-region-out with Kazakhstan/Kyrgyzstan as a fourth region, and a pooled region-balanced model. Two window builders appended to the same table at the same time on 28 November. The table was reduced to one row per pair and window (28,975 to 20,027 rows) before any score was computed, with no threshold or screen changed.

### Post hoc analyses

We added the following items on 30 November 2026, after the primary scores had been written and without changing any setting, threshold, window or model:

- paired differences for zero-shot, leave-one-region-out and pooled transfer;
- the Kazakhstan/Kyrgyzstan M2 refit check against the archived AUC;
- the minimum detectable AUC at power 0.80;
- a placebo diagnostic comparing lead and amplitude on shared files;
- reporting of the hour-of-day and day-of-week controls with intervals;
- harmonization of the funnel table across regions;
- paired differences of Chile M1 at g = 30 and 60 s;
- the correction of the outcome sentence from a two-region “no evidence” reading to the pre-declared category “mixed or underpowered”, because no region met the minimum-effect rule against its best control and every region had realized power at AUC 0.55 of at most 0.425. In the Kazakhstan/Kyrgyzstan analysis, the choice to compare the primary model with the station-only control, rather than with a pre-specified effect size, was also made after the results were known (see “Pre-specified analysis plan and amendments”).

### Evaluation of the SEEPS components

The original submission described four components in addition to the classifier: STA/LTA and RMS-quantile gating, a reinforcement-learning alert policy with elastic weight consolidation (EWC), an inter-station graph neural network (GNN; StationGNN in the original submission) and an SCM. In response to the reviewers, each was tested against a matched control under a protocol committed before any test split was scored (commits e8ba34b and e101e7f). The dueling double deep Q-network (DDQN), the linear structural causal model and the inter-station graph layer were implemented for this revision and deposited before any test score was computed (commit c902bf8). The threshold analysis of the original submission, in which the operating point was chosen on the test probabilities, is reported here as an oracle reference (policy P2). The component code is documented in the repository (docs/components_implementation_notes.md) together with the tuning budget of each learned method and its control.

*Gating audit.* The gate was applied as in the original notebook: an STA/LTA onset (500 and 10,000 samples, on 1.5, off 0.5) inside the 30 s window and a window RMS above the 90th percentile of clip RMS. The percentile was first computed on all 935 clips (44,392.19), a set that includes the 96 later clips. We recomputed it on the 839 earlier clips (45,351.85) and use that value in the end-to-end analysis. We counted windows entering and passing each rule, events with at least one passing pre-event window, and the end-to-end probability of detection, the probability of passing the gate multiplied by the true-positive rate of the classifier at thresholds chosen on the validation split for 1, 5 and 10 alarms per station-day. Natural event rates were computed from the EMSC and USGS catalogs for each station over 318 days (15 February to 28 December 2024), for M ≥ 3 within 400 km.

*Alert policy.* The cost of a miss was set to c times that of a false alarm, with c = 10 and c = 5, 20 and 50 as sensitivity analyses. Six policies were applied to the same classifier scores: P0, a fixed threshold of 0.5; P1, the threshold with the lowest cost on a validation set, from a grid of 101 values (0.00 to 1.00); P2, the threshold with the lowest cost on the test set (an oracle, never a result); P3, a Bayes threshold after isotonic calibration on validation data; P4, a DDQN; and P5, a contextual bandit with the same state and reward. The DDQN takes the latent vector and classifier probability as state, chooses between alerting and staying idle, and receives a reward of −1 for a false alarm and −c for a miss. It uses double-Q targets, a replay buffer, an ε-greedy policy (1.0 to 0.05), and an EWC penalty with the Fisher information computed on the earlier half of the training clusters. The discount γ (0.5 or 0.9) and the penalty weight (51 values for each γ, 102 configurations in all, one seed and one pass) were chosen on validation clusters, a budget comparable to the 101 thresholds of P1; the selected configuration was then trained with five seeds. The bandit has γ = 0 and no penalty. Always-silent and always-alarm policies, and a control classifier that sees only station and log-RMS, were scored with P0, P1 and P3. Two settings were used. In R1 (clip protocol) the TCN was retrained on the first 85 training clusters and thresholds were chosen on the remaining 42, which the network had not seen; the first run, in which the selection clusters had been seen by the network, is kept and labeled as a deviation. In R2 the station-matched test at g = 10 s was used. Costs were computed per window and per event (alerts within 60 s merged; a miss is no alert in the 150 s before the onset), with 1,000 cluster or event bootstrap resamples.

*Continual learning.* Three chronological, cluster-disjoint tasks (A, B, C; 43, 42 and 42 training clusters) were followed by the 17 later clusters. We compared naive fine-tuning, EWC (weight chosen from 1 to 10,000 on the last 8 clusters of task A), replay of 5% and 10% of earlier tasks, and a station and log-RMS control. The original EWC experiment used two tasks that both contained all 127 training clusters and is not reported as a continual-learning result. A task was interpreted only if the AUC of the model after learning it exceeded that of the control by at least 0.03.

*Causal module.* The module is a linear structural model, X = XW + E, with the acyclicity constraint of NOTEARS and an L1 penalty on W, fitted to latent features, taken as the 16 attention units with the highest variance, standardized. (A first fit on the 16 principal components was empty, because those components are uncorrelated by construction; it is reported as a failed design.) We examined recovery of known graphs in simulation (the estimator was changed once, see Amendments), stability of edges across event bootstraps, the effect of the pre-onset label on the classifier score with and without adjustment for station and log-RMS (including double machine learning with cross-fitting by cluster), and a label-permutation control. Edges are model-internal dependencies, not causes of earthquakes.

*Inter-station graph.* The inter-station graph layer acts on the stations that record the same event, with distance-based (G1) or learned (G2) adjacency. It was compared with the mean (G0) and maximum (G0b) of single-station scores, a graph with shuffled adjacency and the same number of edges (G3), and self-loops only (G4), with the same epochs, seeds and learning rate, and against station-set, log-RMS, hour and day controls. Samples were rebuilt with a common reference time: t_ref is the earliest predicted P arrival among the stations that record an event, minus 10 s. The 30 s positive window of every station ends at t_ref, and the negatives are windows of the same stations from 70 to 20 min before t_ref, so that station set and hour match by construction. The design was committed before any score was computed (commit feb50e6; sample counts in d1af201). A model was credited only if it exceeded G0, G3 and every control by at least 0.03 with a paired lower bound above zero. The decision uses the final epoch (15) without selection on validation AUC. The epoch with the highest validation AUC is reported beside it.

*Synthetic positive control.* Half of the negative windows were relabeled as positive and a 2–8 Hz wavelet of 2 s was added at a lead of 10 s, with station-dependent delays from apparent velocities of 3–8 km/s and an amplitude of 0.1 to 2 times the noise RMS (signal-to-noise ratio, SNR). A matched filter and the 2–8 Hz band power served as reference detectors. M1 (120 samples over 30 s, Nyquist 2 Hz) and a full-rate input (M2, 3,000 samples, 1–20 Hz) were compared. This control says nothing about real earthquakes.

*Amendments.* After the first results the penalty weight of the structural model was reduced from 0.1 to 0.01 because the empty graph scored better than the true graph on a synthetic cell (commit 2af0d34; checked on synthetic data only). The policy network was retrained on 85 clusters because the first selection clusters had been seen in training. The latent features of the structural model were changed from principal components to standardized attention units. The full-rate input was used for the synthetic control because the M1 input excludes the injected band, and the control was reduced to an SNR of 1 with two seeds (G1, G3) or one seed (G2) because each full-rate run takes 132 min (commit e6878cd). And the multi-station samples were rebuilt with a common reference time (commit feb50e6).

### Implementation

We used Python 3.13, PyTorch 2.11, scikit-learn 1.8 and ObsPy 1.5 [18]. Predicted arrivals use the iasp91 model [19,20]. Seeds were fixed (0–4) and every number in this paper is written by a script into a results manifest.

## Results

Summary of findings. This table is not numbered, so that Tables 1–28 keep their numbers. Each result cites a table or figure already in the paper.

| Question | Result | Verdict |
|---|---|---|
| Does the clip-based score reflect a pre-onset waveform pattern? | Station identity and window log-RMS reproduce the network, and the score falls after per-window normalization on balanced subsamples (Tables 6 and 8) | not supported |
| Does the station-matched design remove that shortcut? | The controls and the primary model lie together (Table 9) | supported |
| Does the primary model beat the station-only control? | It is equal to that control (Tables 9 and 21) | not supported |
| Is the separation anticipation of the event? | Classes separate when the window contains the arrival and not at the primary lead (Fig. 4; Table 10) | not supported |
| Does the station-matched result generalize to the three further regions? | No region met the minimum-effect rule, and the tests were underpowered (Tables 16–19) | inconclusive |
| Does the gate pass pre-event windows? | It does not, on the station-matched test (Tables 22 and 23) | not supported |
| Does a learned alert policy beat a threshold chosen on validation data? | It does not, and the original test-set threshold is the oracle policy P2 (Table 24) | not supported |
| Is continual learning an improvement over its control? | The effect is small and comes from the clip protocol only (Table 25) | not supported |
| Does the causal module identify causes of earthquakes? | It estimates statistical dependence in the model’s features, not physical causes of earthquakes, and it is not credited (Table 26) | not supported |
| Does the inter-station graph beat the mean of single-station scores? | It does not (Table 27) | not supported |
| Is the synthetic control evidence about real earthquakes? | It is a check that an adequate input can use a known injected signal, and it says nothing about real earthquakes (Table 28) | not applicable (method check) |

The results have four parts. First, we audit the clip-based protocol and show that its score is reproduced without waveform shape (Tables 6–8, Fig. 2). Second, in the station-matched test for Kazakhstan and Kyrgyzstan, we report the controls, the primary model, the other models and leads, the stations and strata, the day-offset set, leave-one-station-out and calibration (Tables 9–15, Figs. 3–5). Third, we report the pre-specified replication in three further regions (Tables 16–20, Figs. 6–9). Fourth, we report the tests of the components of the original system (Tables 22–28, Figs. 10–11). The summary above states the verdict of each pre-specified question. The narrative interpretation is kept for the Discussion, except where a result is a direct test of a stated alternative explanation.

### What the clip-based score measures

On the 17 later clusters the TCN reached AUC 0.967 (95% CI 0.943 to 0.988, clusters). CI is the confidence interval. On the 35 clusters of the second set it reached 0.967 (0.951–0.981). A model that knows only the station name reaches 0.954 and 0.948, and window log-RMS alone reaches 0.957 and 0.959 (Table 6). The score is therefore reproduced without any waveform shape.

| Model | 17 later clusters | 35 clusters (second set) |
|---|---|---|
| Station identity (no waveform) | 0.954 (0.925–0.980) | 0.948 (0.930–0.967) |
| Window log-RMS | 0.957 (0.923–0.985) | 0.959 (0.937–0.979) |
| TCN, raw input | 0.967 (0.943–0.988) | 0.967 (0.951–0.981) |
| TCN, per-window z-scored input | 0.839 (0.792–0.885) | 0.826 (0.789–0.865) |

Table 6. AUC (95% CI, clusters) in the clip-based protocol. All models were fitted on the 127 training clusters. The maximum STA/LTA ratio scores 0.521 (0.513–0.530) on the 17 clusters, and a model that sees only the window’s start offset in the clip scores 0.521 (0.505–0.541). STA/LTA is the short-term average/long-term average. AUC is the area under the receiver operating characteristic curve. CI is the confidence interval.

![](figs/fig2_clip_audit.png)

**Fig. 2** Audit of the clip-based protocol. **a** AUC (95% CI, clusters) of a station-identity model, window log-RMS, the raw TCN and the z-scored TCN on the 17 later clusters and on the 35 clusters of the second set. **b** Share of positive windows against median window RMS, by station, in the 17 later clusters: quiet stations are almost always positive, noisy stations almost never. TCN is the temporal convolutional network. RMS is the root mean square. AUC is the area under the receiver operating characteristic curve. CI is the confidence interval.

The reason is in how the labels fall across stations (Table 7). Stations with a low background (TLG, TARG) trigger STA/LTA in almost every clip, so almost all their windows are positive. Stations with a high background (JNKS, BTLS) rarely trigger, so almost all their windows are negative. TARG and TLG have no negative windows in the 17 clusters.

| Station | Clips | Positive rate | Median window RMS |
|---|---|---|---|
| TLG | 16 | 1.000 | 232 |
| TARG | 17 | 1.000 | 1,325 |
| SHLS | 16 | 0.938 | 661 |
| ARLS | 17 | 0.820 | 1,128 |
| JNKS | 14 | 0.071 | 35,995 |
| BTLS | 16 | 0.022 | 22,603 |

Table 7. Positive-window rate and median window RMS (counts) by station in the 17 later clusters. RMS is the root mean square.

Three further checks support this reading. First, the score does not rise as the window nears the onset: the TCN’s AUC is 0.971 for windows ending 0–10 s before the onset and 0.961 for windows ending 60–120 s before it, and 99.8% of the variance of its scores lies between clips. Second, in the four later clips that contain both an early negative and a later positive window (206 and 154 windows), the TCN’s AUC is 0.452 (0.10–0.58). Third, a diagnostic that knows whether a clip contains an onset, which is unavailable at test time, scores 0.970: of the negatives, 94.0% come from clips without an onset at that station, and only 6.0% come from clips with an onset that end more than 120 s before it. Only 3.66% of positives contain the onset in the window (2.26% in the later clusters), and the predicted first arrival precedes the STA/LTA trigger by a median of 3.9 s, so early-arrival contamination does not explain the score.

On subsamples balanced across stations the score collapses (Table 8). With the four stations that have both classes in the 17 clusters (200 draws of 32 positive and 32 negative windows), the station model scores 0.500, the raw TCN 0.563 (0.533–0.590) and the z-scored TCN 0.502 (0.455–0.554). In the second set the raw TCN and log-RMS stay near 0.80 on a balanced subsample, which shows that triggering clips are quieter than non-triggering clips within a station. The z-scored TCN scores 0.538 (0.494–0.578). We read this as a property of the label: STA/LTA triggers more easily on a quiet background. A cluster-level label swap that left 69% of labels unchanged kept a TCN at AUC 0.860, whereas independent random labels per cluster drove a station model to a mean AUC of 0.47.

| Subsample | Station | Log-RMS | TCN raw | TCN z-scored |
|---|---|---|---|---|
| 17 clusters, 4 stations, 32 + 32 windows | 0.500 | 0.616 (0.585–0.646) | 0.563 (0.533–0.590) | 0.502 (0.455–0.554) |
| 35 clusters, 5 stations, 39 + 39 windows | 0.500 | 0.808 (0.786–0.829) | 0.802 (0.779–0.822) | 0.538 (0.494–0.578) |

Table 8. Mean AUC over 200 balanced draws (2.5–97.5 percentile range). AUC is the area under the receiver operating characteristic curve.

### Station-matched evaluation

In the station-matched test (165 groups, 173 events, 46,890 windows) the controls sit at chance (Table 9, Fig. 3). Station identity scores 0.510 (0.505–0.514), log-RMS 0.492 (0.483–0.500), hour of day 0.504 (0.489–0.520) and day of week 0.497 (0.489–0.506). A placebo with shifted positive times scores 0.514, a group-level label permutation 0.500 (0.487–0.511), and leave-one-station-out log-RMS 0.490 (0.486–0.495). All lie within the 0.02 margin of 0.5. The matching worked: the old shortcut is absent.

| Model or control | AUC | 95% interval | Distance from 0.5 | Within ± 0.02 |
|---|---|---|---|---|
| Primary model M1, g = 10 s | 0.510 | 0.502–0.519 | 0.010 | — |
| Station one-hot | 0.510 | 0.505–0.514 | 0.010 | yes |
| Log-RMS | 0.492 | 0.483–0.500 | 0.008 | yes |
| Hour of day | 0.504 | 0.489–0.520 | 0.004 | yes |
| Day of week | 0.497 | 0.489–0.506 | 0.003 | yes |
| Placebo shift (raw TCN) | 0.514 | 0.507–0.522 | 0.014 | yes |
| Group label permutation (raw TCN) | 0.500 | 0.487–0.511 | 0.000 | yes |
| Leave-one-station-out log-RMS (pooled) | 0.490 | 0.486–0.495 | 0.010 | yes |

Table 9. Primary model and controls on the station-matched test (165 groups, 46,890 windows, 522 positives).

![](figs/fig3_kz_controls.png)

**Fig. 3** Primary model and controls on the station-matched test (95% CI, groups). The grey band is the ± 0.02 margin. Every control, and the primary model, lies inside it. The primary estimate (0.510) is the station-only estimate. CI is the confidence interval.

Every control is inside the margin, so the shortcut found in the clip protocol is absent from the matched design: a model that knows only the station, only the amplitude or only the clock cannot separate the classes. The primary model sits at the same value as the station-only control. Because the primary AUC is about 0.01 above 0.5 with an interval that excludes 0.5, a statistical test of AUC > 0.5 alone would call it “significant”. This is why the plan compares it with the station control and not with chance, and why the plan’s own claim sentence for a signal does not fit a result that reproduces the control.

The primary model (M1, g = 10 s) reached AUC 0.510 (0.502–0.519), equal to the station-only control. The other models at g = 10, 30 and 60 s lie between 0.480 and 0.511 (Table 10). Seed-to-seed standard deviations of AUC are at most 0.021. The paired AUC difference between M1 and the station-only control is 0.0007 (group-bootstrap interval −0.010 to 0.011), so the model adds nothing beyond station identity. Its difference from log-RMS is 0.018, which reflects log-RMS sitting at 0.492. In leave-one-station-out refits at g = 10 s, M1 scores 0.503–0.527 on each held-out station and 0.494 (0.489–0.499) pooled. The 3,000-sample TCN scores 0.474–0.532 per station and 0.494 (0.488–0.500) pooled.

| Model | g = 0 s | g = 10 s (primary) | g = 30 s | g = 60 s |
|---|---|---|---|---|
| M1, TCN, 120 samples, raw | 0.516 (0.506–0.527) | 0.510 (0.502–0.519) | 0.510 (0.502–0.518) | 0.511 (0.503–0.520) |
| M3, TCN, 120 samples, z-scored | 0.593 (0.566–0.619) | 0.500 (0.485–0.515) | 0.505 (0.487–0.523) | 0.502 (0.484–0.522) |
| M2, TCN, 3,000 samples, raw | 0.570 (0.552–0.590) | 0.499 (0.485–0.514) | 0.503 (0.488–0.518) | 0.500 (0.486–0.515) |
| M3, TCN, 3,000 samples, z-scored | 0.617 (0.590–0.644) | 0.506 (0.480–0.530) | 0.480 (0.459–0.501) | 0.505 (0.489–0.523) |
| M2, gradient-boosted trees on features | 0.620 (0.591–0.650) | 0.504 (0.482–0.528) | 0.508 (0.484–0.530) | 0.497 (0.473–0.519) |

Table 10. AUC of the seed-averaged score on the station-matched test (95% CI, groups), by lead g between the window end and the predicted first P arrival. AUC is the area under the receiver operating characteristic curve. CI is the confidence interval.

The classes separate only when the window can contain the arrival. At g = 0 s, where the window ends on the predicted arrival, four models score 0.570–0.620. At g = 10 s or more none does. At g = 0 s the z-scored full-rate TCN scores 0.832 within 200 km and 0.551 between 200 and 400 km, and its per-station AUC ranges from 0.511 (SHLS) to 0.695 (TARG, BAET). That pattern, strong for near events, absent once the window ends 10 s earlier, fits detection of the arrival, not anticipation of it.

The primary model’s per-station AUCs at g = 10 s are 0.506–0.555, a little above the pooled value. We report them without interpretation: they have not been tested against within-station controls, and the negatives come from 20–70 min before the origin, so slow noise drift within an hour could contribute. On the day-offset negatives the primary model scores 0.475 (0.465–0.487). That set is not matched on amplitude.

**Stations and strata.** The primary model’s AUC at g = 10 s is 0.506–0.555 by station (Table 11, Fig. 5a), a little above the pooled value. BAET has no training positives, and its g = 10 s AUC (0.519) is not different from that of the stations seen in training. BTLS has only 18 test positives, so its AUC is the least certain. At g = 0 s the separation is heterogeneous: the z-scored full-rate network reaches 0.695 at BAET and TARG, 0.639 at JNKS and 0.511 at SHLS. It is also strongly dependent on distance (Table 12, Fig. 5b): 0.832 for events within 200 km (129 positives) and 0.551 between 200 and 400 km, and the gradient-boosted model shows the same split (0.821 and 0.549). At g = 10 s the distance split disappears (0.513 and 0.510), and so does the magnitude split (0.508 below M 4, 0.515 at M 4 and above).

| Station | Windows | Positives | M1, g = 10 s | M3 z-scored 3,000, g = 0 s |
|---|---|---|---|---|
| ARLS | 6,979 | 85 | 0.532 | — |
| BAET | 9,467 | 104 | 0.519 | 0.695 |
| BTLS | 1,735 | 18 | 0.555 | — |
| JNKS | 7,934 | 95 | 0.525 | 0.639 |
| SHLS | 6,786 | 71 | 0.521 | 0.511 |
| TARG | 7,324 | 77 | 0.506 | 0.695 |
| TLG | 6,665 | 72 | 0.525 | — |
| All | 46,890 | 522 | 0.510 | 0.617 |

Table 11. AUC by station on the chronological test: the primary M1 model at g = 10 s and, where available, the z-scored full-rate TCN at g = 0 s (— = not reported here). TCN is the temporal convolutional network. AUC is the area under the receiver operating characteristic curve.

| Stratum | Model and lead | AUC | Windows | Positives |
|---|---|---|---|---|
| ≤ 200 km | M3 z-scored 3,000, g = 0 s | 0.832 | 11,511 | 129 |
| ≤ 200 km | M2 gradient boosting, g = 0 s | 0.821 | 11,511 | 129 |
| ≤ 200 km | M1 raw 120, g = 10 s | 0.513 | 11,511 | 129 |
| 200–400 km | M3 z-scored 3,000, g = 0 s | 0.551 | — | — |
| 200–400 km | M2 gradient boosting, g = 0 s | 0.549 | — | — |
| 200–400 km | M1 raw 120, g = 10 s | 0.510 | — | — |
| M < 4 | M1 raw 120, g = 10 s | 0.508 | — | — |
| M ≥ 4 | M1 raw 120, g = 10 s | 0.515 | — | — |

Table 12. AUC by epicentral distance and magnitude (— = not reported here). AUC is the area under the receiver operating characteristic curve.

![](figs/fig5_station_strata.png)

**Fig. 5** **a** AUC of the primary model at g = 10 s by station. The number of test positives is shown above each bar and the grey band is the ± 0.02 margin. **b** AUC by epicentral distance for three models: the near-event elevation exists at g = 0 s and is absent at g = 10 s. AUC is the area under the receiver operating characteristic curve.

**Day-offset negatives.** The day-offset set takes negatives from the same station at the same hour on other days. It is not matched on amplitude. On it the g = 10 s models score 0.475–0.510 (Table 13), and the primary model’s interval (0.465–0.487) lies below 0.5. The g = 0 s models keep their AUC (0.568–0.615) because the positive window can still contain the arrival and the negatives are windows from other days. The below-chance value of the primary model shows that an amplitude-sensitive model can fall below 0.5 when the negatives come from a different noise distribution, which is a further reason not to interpret an AUC without its control.

| Model | g (s) | AUC (95% interval) |
|---|---|---|
| M1 raw 120 | 10 | 0.475 (0.465–0.487) |
| M3 z-scored 120 | 10 | 0.493 (0.475–0.513) |
| M2 raw 3,000 | 10 | 0.496 (0.480–0.511) |
| M3 z-scored 3,000 | 10 | 0.510 (0.482–0.537) |
| M2 gradient boosting | 10 | 0.491 (0.467–0.515) |
| M3 z-scored 120 | 0 | 0.592 (0.560–0.620) |
| M2 raw 3,000 | 0 | 0.568 (0.549–0.588) |
| M3 z-scored 3,000 | 0 | 0.614 (0.583–0.642) |
| M2 gradient boosting | 0 | 0.615 (0.586–0.647) |

Table 13. AUC on the day-offset negatives (same models as Table 10; 2,267 windows, 522 positives at g = 10 s). AUC is the area under the receiver operating characteristic curve.

**Leave-one-station-out.** In refits without each station, the primary model scores 0.503–0.527 on the held-out station and 0.494 pooled. The full-rate TCN scores 0.474–0.532 per station and 0.494 pooled (Table 14). The log-RMS logistic model scores 0.490 pooled. Nothing transfers between stations beyond chance.

| Held-out station | M1 AUC | Windows | M2 raw 3,000 AUC |
|---|---|---|---|
| ARLS | 0.503 | 22,023 | 0.474 |
| BAET | 0.520 | 10,556 | 0.513 |
| BTLS | 0.515 | 6,547 | 0.504 |
| JNKS | 0.527 | 43,556 | 0.491 |
| SHLS | 0.508 | 36,103 | 0.532 |
| TARG | 0.504 | 36,105 | 0.528 |
| TLG | 0.518 | 32,838 | 0.497 |
| Pooled | 0.494 (0.489–0.499) | 187,728 | 0.494 (0.488–0.500) |

Table 14. Leave-one-station-out refits at g = 10 s. The held-out test uses every same-segment window at the held-out station, not only the chronological slice.

**Calibration.** The scores rank windows but are not frequencies of events (Table 15): ECE is 0.235 for the primary model and 0.48–0.49 for the others, and PR-AUC is 0.011–0.012, equal to the base rate of 0.0111. At the validation Youden threshold the primary model has sensitivity 0.27 and specificity 0.75. The calibration is poor by construction of the balanced training sample and is reported only to show that no operating point is of use.

| Model (g = 10 s) | Mean AUC over seeds (sd) | AUC of averaged score | PR-AUC | ECE |
|---|---|---|---|---|
| M1 raw 120 | 0.508 (0.001) | 0.510 | 0.012 | 0.235 |
| M3 z-scored 120 | 0.499 (0.005) | 0.500 | 0.012 | 0.483 |
| M2 raw 3,000 | 0.500 (0.001) | 0.499 | 0.011 | 0.481 |
| M3 z-scored 3,000 | 0.511 (0.006) | 0.506 | 0.012 | 0.492 |
| M2 gradient boosting | 0.503 (0.002) | 0.504 | 0.011 | 0.489 |

Table 15. Seed variation, PR-AUC and calibration (exploratory). AUC is the area under the receiver operating characteristic curve. PR-AUC is the area under the precision-recall curve. ECE is the expected calibration error. sd is the standard deviation.

### Where the classes separate relative to the arrival

![](figs/fig4_arrival.png)

**Fig. 4** Class separation as a function of the lead before the predicted P arrival (Kazakhstan/Kyrgyzstan, station-matched test). AUC of three models against the lead g between the window end and the predicted first P arrival, with 95% CIs over groups (165 test groups, 46,890 windows, 522 positives). The horizontal axis is categorical. The grey band is the ± 0.02 margin around 0.5. For g < 0 the window contains the arrival. Contamination extends to about 2 s. From g = 5 s all three models are inside the margin. g = 10 s is the primary lead. AUC is the area under the receiver operating characteristic curve. CI is the confidence interval.

Figure 4 shows the lead dependence. When the window ends after the predicted arrival (g = −10 s and −5 s) the gradient-boosted model scores 0.967 and 0.924 and the z-scored full-rate TCN 0.976 and 0.937. The raw 120-sample TCN scores 0.684 and 0.636. At g = 0 s the three models score 0.516, 0.620 and 0.617. At g = 2 s the gradient-boosted model (0.533; 0.508–0.559) and the z-scored full-rate TCN (0.534; 0.510–0.556) are still outside the ± 0.02 margin. From g = 5 s onward all three are inside it, including at g = 10, 20, 30 and 60 s. The loss of separation within a few seconds of the predicted arrival is the pattern early-arrival contamination would produce, and it is not what a slowly growing pre-onset signal would produce.

### Pre-specified replication in three further regions

*Data funnel.* The funnel was lossy (Table 16). In Chile 3,401 candidate pairs were requested, 1,304 returned HTTP 404 (38.3%) and 2,094 were readable. The STA/LTA screen removed 1,500 of these (72%), leaving 590 windows in 96 test groups. In Anza 1,542 pairs gave 653 HTTP 404 (42.3%), 887 readable pairs and 367 removed by the screen (41%), leaving 517 windows in 44 test groups. In Turkey 920 pairs gave 113 HTTP 404, 650 readable pairs and 28 removed, leaving 622 windows in 82 test groups. The screen removes pairs with a trigger in the 10 min before the window end, so the results apply to events not preceded by such a trigger.

| Region (network) | Candidate pairs requested | HTTP 404 | Responses with data | Not readable as one 100 Hz trace | STA/LTA screen | Window outside file | Windows | Test groups |
|---|---|---|---|---|---|---|---|---|
| Northern Chile (C1) | 3,401 | 1,304 | 2,097 | 3 | 1,500 | 4 | 590 | 96 |
| Anza, California (AZ) | 1,542 | 653 | 889 | 2 | 367 | 3 | 517 | 44 |
| Turkey (KO) | 920 | 113 | 807 | 157 | 28 | 0 | 622 | 82 |

Table 16. Data funnel of the multi-region replication. “Readable” means a file with one unmasked trace at 100 Hz. For each region, responses with data − not readable − STA/LTA screen − window outside file = windows. STA/LTA is the short-term average/long-term average.

![](figs/fig6_funnel.png)

**Fig. 6** Fate of the requested event–station pairs in each region. HTTP 404 and the STA/LTA screen remove most pairs in Chile and Anza. In Turkey 157 responses were not readable as one 100 Hz trace (unreadable files or files not sampled at 100 Hz). STA/LTA is the short-term average/long-term average.

*Within-region results at g = 10 s.* No model in any region met the minimum-effect rule against its best control (Table 17). In Chile, M1 scored AUC 0.531 (95% CI 0.493 to 0.570). Its difference from the best control, log-RMS, was 0.014 (−0.012 to 0.040). At g = 30 s the difference from log-RMS was 0.023 (0.002–0.047) and at g = 60 s 0.017 (−0.001 to 0.043): at g = 30 s the lower bound was above zero, but the difference was below the 0.03 minimum effect. Two comparisons exceeded the numerical minimum-effect thresholds against a control that was not the best control, namely Chile M2 (TCN) against the label permutation at g = 10 s (0.036; 0.001–0.070) and Chile M1 against the station one-hot control at g = 60 s (0.036; 0.000–0.074). Because the claim rule requires the best control, neither meets the pre-declared claim. In Anza the best control was the station one-hot model (AUC 0.527), and M1 scored 0.504 (0.451–0.557), 0.024 below it. Realized power at AUC 0.55 was 0.420 in Chile, 0.370 in Anza and 0.425 in Turkey, and the minimum AUC detectable with power 0.80 was 0.579, 0.585 and 0.569. The pre-declared outcome category is therefore “mixed or underpowered”: the within-region results are inconclusive and are not evidence of absence.

| Region | Model | AUC (95% CI) | Best control (AUC) | Difference (95% CI) | Minimum effect met |
|---|---|---|---|---|---|
| Chile | M1 | 0.531 (0.493–0.570) | log-RMS (0.517) | 0.014 (−0.012 to 0.040) | no |
| Chile | M2 (TCN) | 0.518 (0.496–0.545) | log-RMS (0.517) | 0.002 (−0.039 to 0.050) | no |
| Chile | M2 (GBM) | 0.542 (0.486–0.601) | log-RMS (0.517) | 0.026 (−0.038 to 0.092) | no |
| Anza | M1 | 0.504 (0.451–0.557) | station one-hot (0.527) | −0.024 (−0.081 to 0.035) | no |
| Anza | M2 (TCN) | 0.507 (0.444–0.569) | station one-hot (0.527) | −0.020 (−0.082 to 0.041) | no |
| Anza | M2 (GBM) | 0.481 (0.420–0.546) | station one-hot (0.527) | −0.046 (−0.107 to 0.020) | no |
| Turkey | M1 | 0.502 (0.473–0.533) | log-RMS (0.508) | −0.006 (−0.049 to 0.038) | no |
| Turkey | M2 (TCN) | 0.508 (0.482–0.538) | log-RMS (0.508) | 0.000 (−0.036 to 0.037) | no |
| Turkey | M2 (GBM) | 0.485 (0.437–0.532) | log-RMS (0.508) | −0.022 (−0.073 to 0.027) | no |

Table 17. Within-region AUC at g = 10 s (95% CI, groups), the best control, and the paired difference from it (95% interval). The Chile M1 interval comes from the script that also gave the g = 30 and 60 s differences. Minimum effect: difference ≥ 0.03 with a lower bound above zero. AUC is the area under the receiver operating characteristic curve. CI is the confidence interval. GBM is gradient-boosted trees.

*Placebo and calendar controls.* Placebo windows taken earlier in the same downloaded files scored AUC 0.550 (0.523–0.580) in Chile and 0.536 (0.501–0.566) in Anza, both outside the ± 0.02 margin, and 0.506 (0.493–0.522) in Turkey, inside it. The median distance of the placebo before the g = 10 s positive was 44.5 min (Chile) and 44.0 min (Anza). A placebo that separates the classes shows that a model can use structure that is shared within a file and unrelated to the earthquake. We did not test the cause directly. Six controls were outside the ± 0.02 margin at g = 10 s: Chile placebo (0.550), Anza station one-hot (0.527), Anza day of week (0.466), Anza placebo (0.536), Anza label permutation (0.471) and Turkey hour of day (0.477). A label permutation that scores 0.471 in Anza shows that, with 44 test groups, sampling noise of this size occurs by construction. The exploratory baselines “minutes from segment start to window end” and “minutes from window end to origin” were not run for Chile or Anza.

| Region | Control | AUC (95% interval) | Within ± 0.02 |
|---|---|---|---|
| Chile | Station one-hot | 0.506 (0.493–0.520) | yes |
| Chile | Log-RMS | 0.517 (0.487–0.546) | yes |
| Chile | Hour of day | 0.510 (0.487–0.537) | yes |
| Chile | Day of week | 0.500 (0.480–0.519) | yes |
| Chile | Placebo | 0.550 (0.523–0.580) | NO |
| Chile | Label permutation | 0.483 (0.455–0.511) | yes |
| Anza | Station one-hot | 0.527 (0.509–0.544) | NO |
| Anza | Log-RMS | 0.515 (0.471–0.559) | yes |
| Anza | Hour of day | 0.501 (0.447–0.551) | yes |
| Anza | Day of week | 0.466 (0.414–0.518) | NO |
| Anza | Placebo | 0.536 (0.501–0.566) | NO |
| Anza | Label permutation | 0.471 (0.430–0.512) | NO |
| Turkey | Station one-hot | 0.503 (0.499–0.508) | yes |
| Turkey | Log-RMS | 0.508 (0.487–0.528) | yes |
| Turkey | Hour of day | 0.477 (0.450–0.501) | NO |
| Turkey | Day of week | 0.484 (0.468–0.495) | yes |
| Turkey | Placebo | 0.506 (0.493–0.522) | yes |
| Turkey | Label permutation | 0.500 (0.500–0.500) | yes |

Table 18. Controls at g = 10 s in the three further regions. Six controls are outside the ± 0.02 margin.

![](figs/fig8_controls_power.png)

**Fig. 8** **a** Controls at g = 10 s in the three regions (95% CI, groups). The grey band is the ± 0.02 margin. **b** Realized power at AUC 0.55 (bars) and minimum detectable AUC at power 0.80 (diamonds). No region reaches a power of 0.80 at AUC 0.55. AUC is the area under the receiver operating characteristic curve. CI is the confidence interval.

| Region | Test groups | Test windows | Test events | Power at AUC 0.55 | Minimum detectable AUC (power 0.80) |
|---|---|---|---|---|---|
| Kazakhstan/Kyrgyzstan | 165 | 46,890 | 173 | 0.98 | — |
| Northern Chile | 96 | 8,091 | 97 | 0.420 | 0.579 |
| Anza, California | 44 | 5,618 | 47 | 0.370 | 0.585 |
| Turkey | 82 | 11,049 | 84 | 0.425 | 0.569 |

Table 19. Power and resolution. The Kazakhstan/Kyrgyzstan power is from the design simulation (0.98 at AUC 0.55); its minimum detectable AUC was not computed here (—). AUC is the area under the receiver operating characteristic curve.

The power table shows why the replication cannot decide the question. A region needs an AUC of 0.569–0.585 to be detected with power 0.80, whereas the largest within-region AUC at g = 10 s is 0.542 (Chile, gradient-boosted features) and the Kazakhstan/Kyrgyzstan values are at most 0.511. An effect of the size seen in Kazakhstan/Kyrgyzstan (about 0.01–0.02 above chance) would be far below what any of these test sets can resolve.

*Detection at arrival.* At g = 0 the lower bound of the AUC interval was above 0.5 for 11 of the 12 model–region combinations. The exception was Turkey M1 (0.515; 0.481–0.552). The gradient-boosted model scored 0.740 (0.671–0.807) in Chile, 0.824 (0.754–0.889) in Anza, 0.617 (0.566–0.669) in Turkey and 0.620 (0.591–0.650) in Kazakhstan/Kyrgyzstan. This separation shows that the pipeline finds an arrival-time signal when the window can contain the arrival. It is not anticipation at longer leads. Figure 7 shows the AUC against lead in the four regions.

| Region | Model | AUC at g = 0 s (95% interval) | Lower bound above 0.5 |
|---|---|---|---|
| Kazakhstan/Kyrgyzstan | M1 | 0.516 (0.506–0.527) | yes |
| Kazakhstan/Kyrgyzstan | M2 (TCN) | 0.570 (0.552–0.590) | yes |
| Kazakhstan/Kyrgyzstan | M2 (GBM) | 0.620 (0.591–0.650) | yes |
| Chile | M1 | 0.664 (0.605–0.721) | yes |
| Chile | M2 (TCN) | 0.616 (0.573–0.661) | yes |
| Chile | M2 (GBM) | 0.740 (0.671–0.807) | yes |
| Anza | M1 | 0.576 (0.515–0.644) | yes |
| Anza | M2 (TCN) | 0.761 (0.688–0.833) | yes |
| Anza | M2 (GBM) | 0.824 (0.754–0.889) | yes |
| Turkey | M1 | 0.515 (0.481–0.552) | no |
| Turkey | M2 (TCN) | 0.577 (0.540–0.620) | yes |
| Turkey | M2 (GBM) | 0.617 (0.566–0.669) | yes |

Table 20. Detection at arrival (g = 0 s) in the four regions.

![](figs/fig7_regions.png)

**Fig. 7** AUC against lead in four regions for M1, M2 (TCN) and M2 (gradient boosting), with 95% CIs over groups. The grey band is the ± 0.02 margin. Test groups: 165 (Kazakhstan/Kyrgyzstan), 96 (Chile), 44 (Anza), 82 (Turkey). Kazakhstan/Kyrgyzstan values are from the station-matched test of the previous subsections. TCN is the temporal convolutional network. AUC is the area under the receiver operating characteristic curve. CI is the confidence interval.

*Transfer.* Zero-shot transfer used a refit of the Kazakhstan/Kyrgyzstan configuration (the archived run stored scores only). In Chile the zero-shot M1 scored 0.542 (0.513–0.574). Its difference from the best control was 0.026 (−0.004 to 0.061), below the minimum effect. Leave-one-region-out scored 0.532 (0.522–0.541) in Chile, with a difference from the best control of 0.007 (−0.003 to 0.019). In Anza the leave-one-region-out M1 scored 0.477 (0.462–0.493), 0.054 below the best control (−0.082 to −0.026). The pooled M1 scored 0.513 (0.505–0.520) with a paired difference from the best control, log-RMS, of 0.001 (−0.006 to 0.010), consistent with station or noise-level structure (Figure 9). Controls at g = 10 s (Supplementary Table S4), the transfer table (S5), the strata with fewer than 20 positives (S6), the detection scores at g = 0 s (S7) and the arrival-lead curve (S8) are in the Supplement.

![](figs/fig9_transfer.png)

**Fig. 9** Paired difference in AUC from the best control (95% CI, groups) for leave-one-region-out M1 and for the pooled models. The dotted line is the pre-specified minimum effect (0.03). The solid line is zero. AUC is the area under the receiver operating characteristic curve. CI is the confidence interval.

### STA/LTA as a trigger on the same events

On the 3,071 readable segments, STA/LTA (500 and 10,000 samples, on 1.5, off 0.5) triggered between 10 s before and 60 s after the predicted P arrival for 1,024 event–station pairs (33.3%). The median delay of the trigger after the predicted arrival was 4.4 s, and 83% of the hits came after the predicted arrival. In the stretch from 70 to 20 min before the origin the same detector fired 6.13 times per hour. STA/LTA is therefore a detector of the arrival and not an anticipation of it. We report its hit rate and false-trigger rate only to place it correctly against the classifiers. Hit rates by magnitude and distance bin for these segments are in Supplementary Table S3. Supplementary Table S3b: windows with an STA/LTA onset inside the 30 s window is a count of onsets in the window, for the clip data and the station-matched windows, by a different definition from the gate in Table 22, and the two are not comparable.

### Validation of the SEEPS components

The five components of the original system were tested against matched controls (Methods). A run that had not finished at the time of writing is reported as not completed, with the number of seeds that did finish.

**Gating and end-to-end detection.** In the clip protocol, 625 of 935 clips (66.8%) contained an STA/LTA onset and 91 (9.7%) exceeded the RMS threshold of the 839 earlier clips (45,351.85). 34 passed both (Table 22, Fig. 10a). The 94 pre-quake windows that exceed the threshold computed on all clips (44,392.19) come from 63 independent events at six stations: 50 events contribute one window, 8 two, 4 three and one event 16 windows (17% of the 94). They are therefore far fewer independent samples than their count suggests. In the station-matched test, no window passed the gate: STA/LTA found no onset inside any of the 46,890 test windows, because each window ends 10 s before the predicted arrival and the detector fires at the arrival (Table 22, Fig. 10b). The recall of the gate at event level at g = 10 s was 0 of 173 test events, 0 of 181 validation events and 0 of 527 training events. The end-to-end probability of detecting a pre-event window, the probability of passing the gate multiplied by the true-positive rate, is zero by construction (Table 23). The classifier alone, scored on all windows without a gate and with thresholds from validation data, detected 1.3%, 6.9% and 8.6% of the test positives at 1.4, 5.9 and 8.9 alarms per station-day. Alarms per station-day are the alarms on negative windows divided by the number of distinct (calendar day, station) pairs among the negative windows of the split (337 in validation, 396 in test). This is the density of the sampled evaluation grid and not continuous operation, so a target of one alarm per station-day sets the threshold at the 337th highest validation score.

| Set | Windows entering | STA/LTA onset | RMS above threshold | Both | Events with ≥ 1 pass |
|---|---|---|---|---|---|
| Clip protocol, all clips | 935 | 625 (66.8%) | 91 (9.7%) | 34 | — |
| Clip protocol, 17 later clusters | 96 | 65 (67.7%) | 7 (7.3%) | 2 | — |
| Station-matched, train, g = 10 s | 92,940 | 0 (0.0%) | 15,616 (16.8%) | 0 | 0 of 527 |
| Station-matched, validation, g = 10 s | 47,898 | 0 (0.0%) | 6,438 (13.4%) | 0 | 0 of 181 |
| Station-matched, test, g = 10 s | 46,890 | 0 (0.0%) | 5,685 (12.1%) | 0 | 0 of 173 |

Table 22. Windows entering and passing the gate. The RMS threshold is the 90th percentile of the 839 earlier clips (45,351.85). Event recall is given for the station-matched sets only. RMS is the root mean square.

| Target alarms per station-day | Threshold (validation) | Realized alarms per station-day | True-positive rate | P(pass gate) | End-to-end |
|---|---|---|---|---|---|
| 1 | 0.466 | 1.43 | 0.0134 | 0.0 | 0.0 |
| 5 | 0.431 | 5.89 | 0.0690 | 0.0 | 0.0 |
| 10 | 0.428 | 8.86 | 0.0862 | 0.0 | 0.0 |

Table 23. End-to-end detection of pre-event windows at g = 10 s on the test set (M1, mean of five seeds, thresholds chosen on validation data). P(pass gate) is the share of positive windows passing STA/LTA and RMS. STA/LTA is the short-term average/long-term average. RMS is the root mean square.

![](figs/fig10_gate_funnel.png)

**Fig. 10** Windows entering and passing each stage of the gate: (a) clip protocol, (b) station-matched test at g = 10 s.

*Prevalence.* The station-matched set holds 0.75 positive windows per station-hour by construction (one 30 s window per retained event-station pair). The catalogs list 0.61 to 0.77 events per station-day in the EMSC at six stations (0.10 at BTLS) and 0.18 to 0.20 in the USGS (0.01 at BTLS) for M ≥ 3 within 400 km between 15 February and 28 December 2024. With 30 s windows tiled over a day, 0.75 events per day corresponds to about one pre-event window in 3,800, against 1.1% (522 of 46,890) in the test set, an enrichment of about 40 times. The catalog download covered 40–46.5° N and 72–82° E, so circles of 400 km at the edge are not fully covered. AUC does not depend on this enrichment, but precision and false-alarm rates do. In the clip protocol the later test set has 5,696 positive windows of 8,640 (65.9%). That figure is not a continuous-monitoring prevalence. The 94 of 935 clips (10.1%) are those above the RMS threshold computed on all clips (44,392.19), and the 91 clips (9.7%) in Table 22 are those above the threshold computed on the 839 earlier clips (45,351.85).

**Alert policy against a threshold.** The reduction of operating cost by 20.0% (1,870 to 1,496) and of false alarms by 57.5% (650 to 276) reported in the original submission cannot be reproduced from the stored scores. With the stored probabilities of the TCN on the 8,640 later windows, the threshold 0.5 gives 456 false alarms, 122 misses and a cost of 1,676, and the threshold 0.71 gives 207 false alarms, 607 misses and a cost of 6,277. On a grid with a step of 0.01 the lowest cost is 1,676, reached at every threshold from 0.45 to 0.56. The original notebook prints the published values but does not store the probability vector, and no other stored vector of 8,640 scores reproduces them. We therefore do not use the published values, and the 0.71 threshold, which was chosen on the test probabilities, is treated as an oracle.

With the TCN retrained on the first 85 training clusters and thresholds chosen on the remaining 42, the threshold 0.5 cost 2,606 (276 false alarms, 233 misses), the validation threshold 2,126 (906, 122) and the test-oracle threshold 1,527 (287, 124) (Table 24, Fig. 11a). Because 65.9% of the windows in this test set are positive, always alarming is a strong baseline (2,944). The DDQN raised an alert for almost every window (2,404 false alarms, no misses), close to always alarming, and cost more than the validation threshold. The paired difference in cost, validation threshold minus DDQN, was c = 5: -876 (-1,800 to 192); c = 10: -283 (-1,800 to 1,794); c = 20: -184 (-540 to 180); c = 50: -123 (-438 to 180); negative values mean that the DDQN was costlier, and every interval includes zero. The DDQN therefore did not beat the validation threshold at any of the four cost ratios. The chosen penalty weight was at the edge of the grid (10,000), and the validation cost changed by only about 5% along the grid for γ = 0.5. The control that sees only station and log-RMS cost 1,586 at 0.5 and 1,501 at its validation threshold, less than every policy applied to the TCN, including its test oracle (1,527): in this setting the shortcut is cheaper than the network. In the station-matched test every policy was equal to staying silent (cost 5,220, with 522 misses) within the resolution of the bootstrap: the DDQN cost 5,208 (difference from silence 12, interval 0 to 34), and the oracle 5,212. A policy cannot gain where the classifier carries no information beyond its controls.

| Setting | Classifier | Policy | Cost | False alarms | Misses | 95% interval of cost |
|---|---|---|---|---|---|---|
| Clip protocol | TCN | P0 threshold 0.5 | 2,606 | 276 | 233 | 694 to 4,920 |
| Clip protocol | TCN | P1 validation threshold | 2,126 | 906 | 122 | 858 to 4,009 |
| Clip protocol | TCN | P2 test-oracle threshold | 1,527 | 287 | 124 | 244 to 3,786 |
| Clip protocol | TCN | P3 Bayes threshold | 16,869 | 69 | 1,680 | 11,782 to 22,859 |
| Clip protocol | TCN | P4 DDQN | 2,404 | 2,404 | 0 | 1,862 to 2,933 |
| Clip protocol | TCN | P5 bandit | 2,362 | 2,362 | 0 | 1,744 to 2,914 |
| Clip protocol | TCN | Always silent | 56,960 | 0 | 5,696 | 51,840 to 61,470 |
| Clip protocol | TCN | Always alarm | 2,944 | 2,944 | 0 | 2,474 to 3,341 |
| Clip protocol | Station + log-RMS | P0 threshold 0.5 | 1,586 | 366 | 122 | 301 to 3,510 |
| Clip protocol | Station + log-RMS | P1 validation threshold | 1,501 | 1,181 | 32 | 875 to 2,208 |
| Clip protocol | Station + log-RMS | P2 test-oracle threshold | 1,136 | 816 | 32 | 508 to 1,837 |
| Clip protocol | Station + log-RMS | P3 Bayes threshold | 21,263 | 53 | 2,121 | 17,000 to 25,444 |
| Station-matched g = 10 s | M1 | P0 threshold 0.5 | 5,236 | 26 | 521 | 4,807 to 5,707 |
| Station-matched g = 10 s | M1 | P1 validation threshold | 5,220 | 0 | 522 | 4,850 to 5,660 |
| Station-matched g = 10 s | M1 | P2 test-oracle threshold | 5,212 | 2 | 521 | 4,792 to 5,632 |
| Station-matched g = 10 s | M1 | P3 Bayes threshold | 5,220 | 0 | 522 | 4,780 to 5,610 |
| Station-matched g = 10 s | M1 | P4 DDQN | 5,208 | 8 | 520 | 4,800 to 5,640 |
| Station-matched g = 10 s | M1 | P5 bandit | 5,996 | 886 | 511 | 5,246 to 6,861 |
| Station-matched g = 10 s | M1 | Always silent | 5,220 | 0 | 522 | 4,780 to 5,670 |
| Station-matched g = 10 s | M1 | Always alarm | 46,368 | 46,368 | 0 | 42,163 to 50,369 |

Table 24. Cost of each policy at a miss-to-false-alarm ratio of 10 (window level). R1 uses the 8,640 later clip windows (65.9% positive). R2 uses the 46,890 station-matched test windows (1.1% positive). P4 used γ = 0.9 (R1) and 0.5 (R2).

![](figs/fig11_policy_costs.png)

**Fig. 11** (a) Cost of each policy in the clip protocol (the 17 later clusters), for the TCN (blue) and for the station and log-RMS control (orange). (b) Cost minus the cost of staying silent on the station-matched test. TCN is the temporal convolutional network. RMS is the root mean square.

**Continual learning.** In the clip protocol the model learned task A with an AUC of 0.966, above the 0.934 of the control by 0.032, so forgetting of task A could be interpreted (Table 25). After tasks B and C, naive fine-tuning lost 0.027 AUC on task A, EWC 0.017, replay of 5% 0.010 and replay of 10% 0.013. The reduction in forgetting relative to naive fine-tuning was ewc: 0.010 (0.002 to 0.022). Replay05: 0.017 (0.005 to 0.035). Replay10: 0.014 (0.005 to 0.028). EWC therefore reduced forgetting by about 0.01 AUC, and replay reduced it at least as much. Task B could not be interpreted, because the control (0.976) was above the model (0.960 to 0.963). The sequence in the station-matched design was not run, because M1 does not exceed its control there (Table 9). The effect is small, was measured in the protocol in which the classifier is carried by station and amplitude, and does not show that EWC protects a pre-onset signal.

| Method | AUC after learning A | AUC on A at the end | Forgetting of A | Control AUC on A | Task A interpretable | Task B interpretable |
|---|---|---|---|---|---|---|
| Naive fine-tuning | 0.966 | 0.939 | 0.027 | 0.934 | yes | no |
| EWC (weight 100) | 0.966 | 0.949 | 0.017 | 0.934 | yes | no |
| Replay 5% | 0.966 | 0.956 | 0.010 | 0.934 | yes | no |
| Replay 10% | 0.966 | 0.954 | 0.013 | 0.934 | yes | no |

Table 25. Continual learning in the clip protocol. Forgetting is the AUC on task A after learning it minus its AUC after task C. A task is interpretable if the model exceeds the control by at least 0.03 after learning it. AUC is the area under the receiver operating characteristic curve.

**Causal module.** In the clip protocol the coefficient of the pre-onset label on the TCN score was 0.696 unadjusted and 0.006 after adjusting for station and log-RMS (Table 26): the apparent effect of the label is carried by station and amplitude. In the station-matched test the unadjusted coefficient was 0.0037 (−0.0010 to 0.0095), the adjusted 0.0028 (0.0005 to 0.0059) and the double-machine-learning estimate 0.0040 (0.0005 to 0.0068). The adjusted estimates are small and positive. We do not interpret them as a signal given the AUC of 0.510 and the minimum-effect rule. The coefficients are differences in the probability of the positive class, from a linear regression of the score on the binary label. In the station-matched test the score is the mean of five seeds and ranges from 0 to 0.843. The first fit of the structural graph on the 16 principal components of the attention vector was empty. The components are uncorrelated by construction, so a linear model has nothing to find among them, and that estimate is not evidence about dependencies. On the 16 attention units with the highest variance (standardized) the fit was no longer empty: the largest absolute coefficient was 0.83, 0.98, 1.24 and 1.64, and 52, 50, 65 and 77 coefficients exceeded 0.1, at penalties of 0.1, 0.03, 0.01 and 0.003 (the penalty was not chosen from these fits). In synthetic recovery the amended estimator oriented edges better than a correlation graph in 4 of 12 cells, all with 16 variables (paired differences 0.32 to 0.44, with lower bounds of 0.12 to 0.25), against the pre-specified requirement of at least 6. In none of the cells with 8 variables did it do so. On the standardized attention units, the share of full-sample edges present in at least 80% of 20 event-bootstrap fits was 0.212 (11 of 52), 0.220 (11 of 50), 0.415 (27 of 65) and 0.325 (25 of 77) at penalties of 0.1, 0.03, 0.01 and 0.003. The counterfactual Spearman correlation was below that of a shuffled graph at every penalty, by −0.324, −0.703, −0.897 and −0.921, and each bootstrap interval equalled its point. The permutation control was not recomputed, so the module is not credited.

| Setting | Unadjusted | Adjusted for station and log-RMS | Double machine learning |
|---|---|---|---|
| Clip protocol | 0.6961 (0.6315 to 0.7576) | 0.0056 (-0.0774 to 0.0768) | 0.0148 (-0.0941 to 0.0941) |
| Station-matched, g = 10 s | 0.0037 (-0.0010 to 0.0095) | 0.0028 (0.0005 to 0.0059) | 0.0040 (0.0005 to 0.0068) |

Table 26. Coefficient of the label on the classifier score, with 95% intervals.

**Inter-station graph.** The first multi-station sample could not support an inference. Only 3 training, 1 validation and 2 test positive groups had windows from two or more stations, because each positive window had been cut relative to the predicted arrival at its own station. In that sample the hour control scored 0.852 on validation and 0.162 on test, and log-RMS 0.149 and 0.860, so its controls were not stable and we do not report the model scores in the main text (they are deposited with the tag “invalid for inference”). The samples were therefore rebuilt with a common reference time (Methods). The rebuilt set has 420, 151 and 144 positive and 37,993, 14,396 and 13,710 negative groups in the training, validation and test splits. The test positives have two to seven stations (24, 37, 23, 29, 29 and 2 groups for two to seven stations), and every negative has the station set of its positive, so the station-set and hour controls are balanced by design. Five events (four in training, one in test) have a positive window but no retained negative. Their positives remain in the counts. With 144 positive test groups the experiment meets the pre-specified threshold of 40. The decision uses the final epoch (15), without selection on validation AUC, which fluctuated widely in the first run. At that epoch the test AUC was 0.499 for G0 (mean of single-station scores), 0.492 for G1 (distance graph), 0.497 for G2 (learned graph), 0.499 for G3 (shuffled graph) and 0.492 for G4 (self-loops), against 0.506 for the station-set control, 0.503 for log-RMS, 0.527 for hour and 0.506 for day. No graph variant exceeded the mean of single-station scores or the controls, and the decision rule was not met. The intervals and the checkpoint rule do not change the reading. The 95% intervals of the test AUC at epoch 15 were 0.471 to 0.524 for G0, 0.466 to 0.519 for G1, 0.468 to 0.525 for G2, 0.473 to 0.525 for G3 and 0.469 to 0.516 for G4, all including 0.5. At the epoch with the best validation AUC (a selection that was not used for the decision) the test AUC was 0.503, 0.505, 0.503, 0.504 and 0.501 for G0 to G4, with validation AUC of 0.516 to 0.521, and the intervals again included 0.5. The paired differences at epoch 15 were −0.004 (−0.053 to 0.041) for G1 minus G0, −0.006 (−0.019 to 0.005) for G1 minus G3 and −0.001 (−0.015 to 0.011) for G2 minus G0, so the distance graph and the learned graph did not exceed the mean of single-station scores or the shuffled graph. The station-set control scored 0.506 (0.501 to 0.512) and the hour control 0.527 (0.512 to 0.541), with a lower bound above 0.5, so a small amount of information is carried by the time of day and by the station set, as in the single-station analyses. The graph models carry no more than this (G1 minus hour −0.037, −0.066 to −0.007; Table 27).

| Model | Test AUC, epoch 15 (95% interval) | Test AUC, best validation epoch (95% interval) | Validation AUC, epoch 15 |
| --- | --- | --- | --- |
| G0 mean of stations | 0.499 (0.471 to 0.524) | 0.503 (0.479 to 0.529) | 0.506 |
| G1 distance graph | 0.492 (0.466 to 0.519) | 0.505 (0.477 to 0.531) | 0.497 |
| G2 learned graph | 0.497 (0.468 to 0.525) | 0.503 (0.476 to 0.530) | 0.503 |
| G3 shuffled graph | 0.499 (0.473 to 0.525) | 0.504 (0.479 to 0.530) | 0.493 |
| G4 self-loops | 0.492 (0.469 to 0.516) | 0.501 (0.477 to 0.525) | 0.508 |
| Station set (control) | 0.506 (0.501 to 0.512) | 0.506 (0.501 to 0.512) | 0.496 |
| Log-RMS (control) | 0.503 (0.482 to 0.522) | 0.503 (0.484 to 0.522) | 0.495 |
| Hour (control) | 0.527 (0.512 to 0.541) | 0.527 (0.514 to 0.541) | 0.513 |
| Day (control) | 0.506 (0.495 to 0.522) | 0.506 (0.496 to 0.521) | 0.495 |


Table 27. Inter-station graph models: test AUC with 95% CIs at epoch 15 and at the epoch with the best validation AUC, by graph variant and control. G0, mean of single-station scores; G1, distance graph; G2, learned graph; G3, shuffled graph; G4, self-loops only. AUC is the area under the receiver operating characteristic curve. CI is the confidence interval.


**Synthetic positive control.** A matched filter detected the injected wavelet from an SNR of 0.5 (AUC 0.790) and almost perfectly at 1 (0.992), whereas the band power of the 2–8 Hz range alone did not (0.544 at 1; Table 28). M1 stayed between 0.490 and 0.512 up to an SNR of 1. This is a property of its input: 120 samples over 30 s have a Nyquist frequency of 2 Hz, so the injected band is not in the input, and the result says nothing about the graph models. With the full-rate input (M2) the mean-of-stations model G0 reached 0.966 and 0.962 on the test groups at an SNR of 1 (two seeds), and the station, log-RMS, hour and day controls stayed between 0.496 and 0.515. A model given an adequate input can therefore use a known coherent signal, so the pipeline is not blind to one. G1 seed 0 at an SNR of 1 finished, with a test AUC of 0.987 (0.984 to 0.989). At the time of writing one seed of G1 had finished; G1 seed 1, G3 seeds 0 and 1 and G2 seed 0 had not, so no conclusion is drawn on G1, G2 or G3 beyond this single seed.

| SNR | Matched filter | Band power 2–8 Hz | M1 (120 samples) |
|---|---|---|---|
| 0.1 | 0.495 | 0.500 | 0.490 |
| 0.25 | 0.537 | 0.503 | 0.490 |
| 0.5 | 0.790 | 0.513 | 0.493 |
| 1.0 | 0.992 | 0.544 | 0.512 |
| 2.0 | 1.000 | 0.621 | 0.605 |

Table 28. Synthetic positive control: AUC of reference detectors and of M1 by amplitude relative to noise (SNR). The 2 s wavelet is added at a lead of 10 s. This table says nothing about real earthquakes. SNR is the signal-to-noise ratio. AUC is the area under the receiver operating characteristic curve.

## Discussion

Table 21 summarizes the evidence by question.

| Question | Evidence | Answer |
|---|---|---|
| Does the clip-based score reflect a pre-onset waveform pattern? | Station identity 0.954 and log-RMS 0.957 reproduce the TCN’s 0.967; z-scoring lowers it to 0.502–0.563 on balanced subsamples | No (Tables 6, 8) |
| Does the station-matched design remove the shortcut? | All controls within ± 0.02 of 0.5 | Yes (Table 9) |
| Does the primary model beat the station control? | 0.510 (0.502–0.519) against 0.510 | No |
| Does separation depend on the lead? | Elevated only for g ≤ 2 s (window contains the arrival); inside the margin from g = 5 s | Yes, detection of the arrival (Fig. 4) |
| Does the result replicate in other regions? | No region meets the minimum-effect rule; power at most 0.425; placebo outside the margin in Chile and Anza | Inconclusive (Tables 16–19) |
| Does the gate pass pre-event windows? | STA/LTA onset in none of 46,890 test windows; 0 of 173 events | No (Tables 22–23) |
| Does a learned alert policy beat a threshold? | DDQN versus validation threshold at c = 10: −283 (−1,800 to 1,794) | No (Table 24) |
| Does EWC reduce forgetting? | 0.010 AUC on task A; replay equal or better; task B not interpretable | Small, clip protocol only (Table 25) |
| Does the label effect survive adjustment for station and amplitude? | 0.696 to 0.006 (clip); 0.0028 (0.0005 to 0.0059) station-matched | No in the clip protocol; small and not interpreted in the matched test (Table 26) |
| Does inter-station coupling help? | Test AUC at epoch 15: 0.492 to 0.499 for all graph variants; controls 0.503 to 0.527 | No (decision rule not met) |

Table 21. Summary of the evidence.

**Why the clip-based score arose.** STA/LTA compares short-term with long-term mean amplitude and declares an onset when the ratio exceeds 1.5. On a quiet station a small increase in amplitude exceeds the threshold, so almost every clip triggers. On a noisy station the same increase does not. The label of the clip protocol therefore encodes the noise level of the station, and a network that receives raw amplitude can read the station and the background from the input. This is the pattern in Tables 6 and 7 and Fig. 2: stations at the quiet end are positive in nearly all windows (TLG, TARG 1.000) and stations at the noisy end almost never (JNKS 0.071, BTLS 0.022). Normalizing each window removes the amplitude information and removes most of the TCN’s advantage (0.967 to 0.839).

The clip-based score measured which stations trigger STA/LTA, not a pre-onset waveform pattern. Station identity and background level fix the label, a model without waveform input reproduces the TCN’s AUC, per-window normalization removes most of the TCN’s advantage, and the score does not change with the distance to the onset. Within a station, the triggering clips are the quieter ones, which is what a ratio detector would produce.

Two statements must be kept apart. A *predictive signal associated with pre-onset seismic waveforms* is a statistical claim: a model separates pre-onset windows from matched control windows above chance, on events it has not seen. A *physical earthquake precursor* is a claim about mechanism: a signal tied to a process in the source region, that replicates elsewhere and survives alternative explanations. We found the first claim unsupported in this dataset: the primary model’s AUC of 0.510 equals the station-only control at 0.510. The second claim would need more than the first, namely independent regions, a physical link, and a rejection of other sources of variation such as unlisted small events and noise sources. The earlier high scores support neither.

The g = 0 results act as a positive control. When the window can contain the arrival, four models reach 0.570–0.620, and the separation is strongest for events within 200 km. The same pipeline therefore finds a real signal when one exists, which makes the null at g ≥ 10 s harder to attribute to a broken design. This separation is detection of the arrival, not anticipation of the event, and it belongs to the early-warning regime, not to forecasting.

**What the matched design adds and does not add.** The matched design controls the station, the hour and the trace, and it defines positives from a catalog. It does not control slow changes within the 20–70 min before the origin, and the placebo in Chile and Anza shows that such structure exists in at least some files. For that reason, even a result above the controls would need a within-file control (for example, negatives taken at the same time offset relative to a different, non-event origin) before it could be read as pre-event information.

**What the component tests show.** The tests give a consistent picture. The gate cannot pass a window that ends before the arrival, so a gated pipeline of this kind detects arrivals and does not anticipate them. A learned alert policy was no better than a threshold chosen on validation data, and on the station-matched test no policy was better than staying silent, as expected when the classifier carries no information beyond its controls. In the clip protocol the station and log-RMS control was cheaper than the network at the 0.5, validation and oracle thresholds. An inter-station graph, tested on 144 positive test groups with matched station sets, did not exceed the mean of single-station scores or the controls. Continual-learning methods reduced forgetting by 0.01 to 0.02 AUC on the first task, replay was as good as EWC, and the second task could not be interpreted. The effect of the label on the score disappeared after adjustment for station and amplitude in the clip protocol, and the structural model beat a correlation baseline in 4 of 12 synthetic cells, fewer than the 6 required. These tests do not show that the components cannot work. They show that no benefit can be measured where the underlying classifier has none, and the synthetic control shows that a classifier with an adequate input can use a known signal, so the pipeline itself is not blind to one. The causal module estimates statistical dependence in the model’s features, not physical causes of earthquakes, and it is not credited. The DDQN, the structural model and the graph layer were implemented for this revision, so their results describe our implementations and our tuning budget, which is listed in the repository.

**Relation to earlier work.** The concern that neural-network studies of earthquake prediction are rarely compared with simple baselines, and are hard to reproduce, was raised by Mignan and Broccardo [8,9]. Our audit is a concrete instance of why such baselines matter. We do not claim that other published studies have the same problem. Each would need its own audit with its own data.

The replication in Chile, Anza and Turkey neither extended nor overturned the result in Central Asia. No region met the pre-specified minimum-effect rule, but every region was underpowered for an AUC of 0.55 (power at most 0.425), so the within-region results are inconclusive. Two features weaken any positive reading. In Chile and Anza a placebo taken about 44 min earlier in the same files separated the classes (AUC 0.550 and 0.536), so some of the separation at g = 10 s is likely to reflect structure within a file and not the earthquake. The same-segment design controls the station but not trends within a file. In Chile, the differences from the log-RMS control (0.014 at g = 10 s, 0.023 at 30 s, 0.017 at 60 s) are small and are not resolved by this design. They should be tested with more events and with controls for within-file trends before any interpretation. In Anza, the leave-one-region-out M1 scored below its best control. The minimum detectable AUC in the three regions (0.569–0.585) lies well above the values seen in Kazakhstan/Kyrgyzstan (at most 0.52 at g ≥ 10 s), so these test sets could not have confirmed or excluded an effect of that size.

For future work on pre-event classification we suggest six checks before any claim of forecasting or precursors:

- report station-only and amplitude-only baselines next to the model;
- draw negatives from the same station, hour and trace as the positives;
- define positives from a catalog and not from a detector, with the window ending before the predicted arrival by more than the arrival-time error;
- split by event and report the number of independent events;
- report performance against lead time, so that detection and anticipation can be told apart;
- commit an analysis plan, with a minimum effect size, before training.

The null result has limits. It applies to small models trained on 527 events, to events of M ≥ 3 within 400 km, to windows of 30 s, to leads up to 60 s, and to four regions, in only one of which the test was adequately powered. The earlier framing used horizons of minutes. We did not test those in the station-matched design. Absence of evidence in these models is not evidence of absence in nature.

### Future work

Future work should address three questions that this study cannot. First, whether changes in the seismic response of the medium can be separated from changes in the station itself. This can be tested with real continuous data into which known station artifacts and known medium changes are injected, and validated against documented instrument changes and the response change after a large earthquake. Second, whether any pre-event relation persists once station effects are removed, tested against a catalog-clustering baseline and, for any claim, prospectively on data that arrive after the model is frozen. Third, whether the null result holds in other regions, at longer lead times and with other sensor types, with test sets large enough for the effect size of interest: in the three regions studied here, the minimum detectable AUC at 80% power was 0.569–0.585.

## Limitations

- **Four regions, one conclusive.** Data come from seven stations in Kazakhstan and Kyrgyzstan and from three further regions in which the pre-specified replication was underpowered (power ≤ 0.43 at AUC 0.55; minimum detectable AUC 0.569–0.585). The findings say nothing about generalization beyond these regions, magnitude ≥ 3, epicentral distance ≤ 400 km, 30 s windows and leads up to 60 s.
- **Few independent units in the clip protocol.** The test sets have 17 and 35 clusters, not 8,640 or 19,080 windows. A cluster can touch several catalog events, and catalog completeness below M 3 is unknown (the USGS catalog has nothing below M 3.9 in the study box).
- **Labels from a detector.** In the clip protocol the onset is the first STA/LTA trigger, not a catalog origin, so the label depends on station sensitivity by construction.
- **Limited stratum in the station-matched test.** It covers M ≥ 3 within 400 km, 30 s windows, leads of 0–60 s and small models. Unlisted small events could remain in the negatives despite the STA/LTA screen, and negatives come from 20–70 min before the origin, so slow noise drift is not excluded. Leads of minutes were not tested. Power for single strata (magnitude or distance bins, single stations) is lower than for the pooled test.
- **Analysis plan.** The plan set no minimum effect size and was amended twice before training. Our reading of the primary result against the station-only control was made after the results were known. The multi-region plan set a minimum effect (0.03) and was amended once, before any waveform was requested for the new regions.
- **No continuous-stream operation.** The gate passed none of the pre-event windows, and the classifier was scored on windows from a sampled grid and not on days of continuous data, so false alarms per day for a deployed system are not reported. The station-day denominators in Table 23 describe the evaluation grid.
- **Components tested on classifiers without signal.** The component tests were run on classifiers whose score is carried by station and amplitude (clip protocol) or equals its control (station-matched test). They cannot show a benefit that the classifier does not offer. The DDQN, the structural model and the graph layer were implemented for this revision with a limited tuning budget, and the first multi-station sample had too few positive groups with two stations (3, 1 and 2) for inference. The rebuilt sample has 144 positive test groups, and no graph variant exceeded its controls. The structural model beat a correlation baseline in 4 of 12 synthetic cells, fewer than the 6 required. No physical mechanism was tested.
- **Lossy retrieval.** HTTP 404 removed 38% (Chile) and 42% (Anza) of the requested pairs, and the STA/LTA screen removed 72% (Chile) and 41% (Anza) of readable pairs. Results apply to station–event pairs with available data and to events not preceded by a trigger in the 10 min before the window end.
- **Catalog completeness.** ComCat is incomplete below magnitude 3 in Chile and Turkey, which weakens the exclusion of small events from the negatives.
- **Residual structure in the controls.** A placebo window from the same file separated the classes in Chile and Anza (AUC 0.550 and 0.536). Same-segment negatives control the station but not trends within a file. The baselines “minutes from segment start to window end” and “minutes from window end to origin” were not run for Chile or Anza.
- **Post hoc items.** The items listed under “Post hoc analyses” were added after the first scores were written. None changed a setting, threshold, window or model.
- **Sampling noise.** With 44 to 96 test groups per region, a label permutation scored 0.471 in Anza, so differences of about 0.03 cannot be resolved in a single region.

## Conclusions

A TCN score of AUC 0.967 on pre-onset windows was reproduced by station identity alone (0.954), and it fell to 0.502–0.563 on station-balanced subsamples. In a station-matched test built from continuous data, with event-disjoint chronological splits and a pre-specified plan, the primary model scored 0.510 (0.502–0.519), the same as the station-only control, and no model separated the classes when the window ended 10 s or more before the predicted P arrival. A pre-specified replication in Chile, Anza and Turkey was underpowered (power at most 0.425 at AUC 0.55) and inconclusive: no region met the minimum-effect rule, and a placebo from the same files separated the classes in Chile and Anza. We therefore find no evidence of a pre-onset waveform signal beyond station and noise level in Kazakhstan and Kyrgyzstan, and cannot decide the question in the three further regions. Models separated the classes only when the window contained the arrival, which is detection. Absence of evidence in these models is not evidence of absence in nature. We make no claim of earthquake forecasting, early warning or a physical precursor. Tested against matched controls, the STA/LTA gate passed none of the pre-event windows, a DDQN alert policy did not improve on a threshold chosen on validation data, continual-learning methods changed forgetting by about 0.01 to 0.02 AUC in the clip protocol only, and the apparent effect of the pre-onset label on the score disappeared after adjustment for station and amplitude. An inter-station graph, tested on 144 positive test groups with matched station sets, scored 0.492 to 0.499 and did not exceed the mean of single-station scores or its controls. Credible tests of pre-event classification need station-matched negatives, catalog-defined labels, event-level splits, lead-time analysis and an analysis plan committed in advance. We release code and plans so that others can run them on other regions.

## Code and data availability

**Code availability.** The code, the analysis plans (commits ecdfb4d, e4b5cf5, 17d4052 and 76685bb for the station-matched and multi-region plans; e8ba34b and e101e7f for the component protocol; the component code was deposited in c902bf8 before any test score; the causal stability script was committed in b93650b before its result, which was deposited in 89e2fd8), the results manifest and the notebook that regenerates every table and figure are deposited at Zenodo: [DOI to be inserted after the release]. The repository folders are docs/ (pre-registration and implementation notes), results/components/ (component code and outputs) and manuscript/supplement/ (Supplementary Tables S1–S8). Seeds of the learned models are 0–4, and a run that finished on fewer seeds is reported with the number of seeds that did finish. The archive contains a fetch script and a manifest of request parameters and checksums for the IRIS segments. The raw waveforms are not redistributed.

**Data availability.** Waveforms are public from the IRIS Data Management Center through the dataselect service (networks KC, KR and QZ for Kazakhstan and Kyrgyzstan; C1 for Chile; AZ for Anza; KO for Turkey). Event catalogs are public from the EMSC and the USGS. The derived window tables, the cluster table (Supplementary Table S1), the event table (Supplementary Table S2), the segment hit rates (Supplementary Table S3) and the window-onset counts (Supplementary Table S3b: windows with an STA/LTA onset inside the 30 s window) are in the Zenodo archive.

## References

1. Allen, R. M. & Melgar, D. Earthquake early warning: advances, scientific challenges, and societal needs. Annu. Rev. Earth Planet. Sci. 47, 361–388 (2019).
2. Allen, R. V. Automatic earthquake recognition and timing from single traces. Bull. Seismol. Soc. Am. 68, 1521–1532 (1978).
3. Trnkoczy, A. Understanding and parameter setting of STA/LTA trigger algorithm. In New Manual of Seismological Observatory Practice 2 (NMSOP-2) (GFZ German Research Centre for Geosciences, 2012).
4. Mousavi, S. M., Ellsworth, W. L., Zhu, W., Chuang, L. Y. & Beroza, G. C. Earthquake Transformer: an attentive deep-learning model for simultaneous earthquake detection and phase picking. Nat. Commun. 11, 3952 (2020).
5. Zhu, W. & Beroza, G. C. PhaseNet: a deep-neural-network-based seismic arrival-time picking method. Geophys. J. Int. 216, 261–273 (2019).
6. Jordan, T. H. et al. Operational earthquake forecasting: state of knowledge and guidelines for utilization. Ann. Geophys. 54, 315–391 (2011).
7. Geller, R. J. Earthquake prediction: a critical review. Geophys. J. Int. 131, 425–450 (1997).
8. Mignan, A. & Broccardo, M. Neural network applications in earthquake prediction (1994–2019): meta-analytic and statistical insights on their limitations. Seismol. Res. Lett. 91, 2330–2342 (2020).
9. Mousavi, S. M. & Beroza, G. C. Deep-learning seismology. Science 377, eabm4470 (2022).
10. Geirhos, R. et al. Shortcut learning in deep neural networks. Nat. Mach. Intell. 2, 665–673 (2020).
11. Mousavi, S. M., Zhu, W., Sheng, Y. & Beroza, G. C. CRED: a deep residual network of convolutional and recurrent units for earthquake signal detection. Sci. Rep. 9, 10267 (2019).
12. Perol, T., Gharbi, M. & Denolle, M. Convolutional neural network for earthquake detection and location. Sci. Adv. 4, e1700578 (2018).
13. Woollam, J. et al. SeisBench: a toolbox for machine learning in seismology. Seismol. Res. Lett. 93, 1695–1709 (2022).
14. Münchmeyer, J., Bindi, D., Leser, U. & Tilmann, F. The transformer earthquake alerting model: a new versatile approach to earthquake early warning. Geophys. J. Int. 225, 646–656 (2021).
15. Bai, S., Kolter, J. Z. & Koltun, V. An empirical evaluation of generic convolutional and recurrent networks for sequence modeling. Preprint at https://arxiv.org/abs/1803.01271 (2018).
16. He, K., Zhang, X., Ren, S. & Sun, J. Deep residual learning for image recognition. Proc. CVPR 770–778 (2016).
17. Kingma, D. P. & Ba, J. Adam: a method for stochastic optimization. Proc. ICLR (2015).
18. Beyreuther, M. et al. ObsPy: a Python toolbox for seismology. Seismol. Res. Lett. 81, 530–533 (2010).
19. Kennett, B. L. N. & Engdahl, E. R. Traveltimes for global earthquake location and phase identification. Geophys. J. Int. 105, 429–465 (1991).
20. Crotwell, H. P., Owens, T. J. & Ritsema, J. The TauP Toolkit: flexible seismic travel-time and ray-path utilities. Seismol. Res. Lett. 70, 154–160 (1999).

## Acknowledgements

Waveform data were obtained from the IRIS Data Management Center and the operators of networks KC, KR, QZ, C1, AZ and KO. [AUTHORS TO CONFIRM: acknowledgement of the host institution’s computing facility, as in the original submission.]

## Funding

This research received no external funding. [AUTHORS TO CONFIRM]

## Author contributions

[AUTHORS TO CONFIRM — draft based on the original statement.] Nada Safan conceived the research idea, designed the study, implemented the analysis, conducted all numerical experiments, analyzed the results and prepared the manuscript draft. Gamal F. El-Hady contributed to the methodology, provided technical guidance and reviewed the experimental analysis. Hamdy M. Mousa provided domain expertise in seismology and contributed to the interpretation of the results. All authors reviewed, revised and approved the final version of the manuscript.

## Competing interests

The authors declare no competing interests. [AUTHORS TO CONFIRM]

## Use of AI tools

[AUTHORS TO CONFIRM OR EDIT, following the journal policy:] AI-assisted tools were used for code development and for language editing. The authors designed the study, checked every result against the output files, and take responsibility for the content.

## Figure legends

Figure legends are placed under each figure (Figs. 1–11).
