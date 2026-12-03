# SEEPS: Station Effects Encode Pre-onset Scores of a residual dilated network, tested in four regions

Nada Safan*, Gamal F. El-Hady & Hamdy M. Mousa

Computer Science Department, Faculty of Computers and Information, Menoufia University, Shebin Elkom 32511, Egypt. nada.safan0843@ci.menofia.edu.eg, gamal.farouk@ci.menofia.edu.eg, hamdimmm@hotmail.com

*Corresponding author: Nada Safan

*Keywords:* seismic waveform classification; shortcut learning; STA/LTA; station effects; evaluation design; pre-onset classification

## Abstract

Deep-learning models are often reported to recognise seismic waveforms that precede earthquakes, but evaluation designs can let labelling artefacts stand in for precursors. We audited SEEPS (Station Effects Encode Pre-onset Scores), a residual dilated temporal convolutional network (TCN) that reached ROC-AUC 0.967 on 30 s windows preceding STA/LTA onsets in clips from Kazakhstan and Kyrgyzstan. A station-identity model with no waveform input scored 0.954, and window log-RMS alone 0.957; after per-window amplitude normalisation the TCN fell to 0.502–0.563 on station-balanced subsamples. We then built a station-matched test from continuous IRIS data: 2,212 windows before 881 EMSC events (M ≥ 3, ≤ 400 km) against 185,516 same-segment negatives, with event-disjoint chronological splits (165 test groups) and a pre-specified plan. The primary model reached AUC 0.510 (95% CI 0.502–0.519), equal to the station-only control (0.510). Classes separated only when windows ended at the predicted P arrival (AUC 0.57–0.62), which is detection, not anticipation. A pre-specified replication in Chile, Anza (network AZ, southern California) and Turkey was underpowered (power ≤ 0.43 at AUC 0.55) and inconclusive. We make no claim of forecasting, early warning or a physical precursor.

## Introduction

Four different problems are often grouped under “earthquake prediction”, and each needs different evidence. Earthquake early warning (EEW) issues alerts after rupture has begun, using the first seconds of P-wave data to warn of stronger shaking that has not yet arrived; lead times are seconds to tens of seconds \[1\]. Earthquake detection and phase picking identify events that have already occurred, from classical STA/LTA triggers \[2,3\] to deep networks such as Earthquake Transformer and PhaseNet \[4,5\]. Short-term forecasting estimates elevated probabilities of future events over hours to weeks, mainly from clustering statistics \[6\]. Precursor identification looks for physical signals that precede rupture; despite decades of effort, no short-term precursor has been shown to be reliable \[7\].

Neural-network studies of earthquake prediction often report high scores for separating “pre-event” waveform windows from background windows, and a meta-analysis of that literature points to limited comparison with simple baselines and limited reproducibility \[8,9\]. A high score is not evidence of forecasting, or of a physical precursor, unless three conditions hold. Negative windows must come from the same stations, hours and noise conditions as positive windows. Classes must be defined without a detector that the model could imitate. Test events must be independent of training events. When a label depends on a detector such as STA/LTA, or when the classes come from different stations, a classifier can reach a high score by learning which station or noise level it is looking at. This failure is an instance of shortcut learning \[10\].

We examine this issue on a concrete case. SEEPS expands to Station Effects Encode Pre-onset Scores: the reported score is carried by the station and its amplitude. Causal reasoning, reinforcement learning and continual learning are outside the reported experiments. A residual dilated temporal convolutional network (TCN) was trained to classify 30 s windows cut from 240 s clips recorded at six stations in Kazakhstan and Kyrgyzstan. A window was positive if the first STA/LTA onset fell within 150 s of the window start (Eq. 2). The model reached ROC-AUC 0.967 on a later test period. We ask whether that score reflects a pre-onset waveform pattern, and we test three alternative explanations: station identity, amplitude or noise level, and contamination of the window by the arrival itself. We then build a station-matched evaluation from continuous data under a pre-specified analysis plan, and we measure how performance depends on how long before the predicted P arrival the window ends. We finally repeat the station-matched design, under a separate pre-specified plan, in three further regions.

This paper makes four contributions.

1.  A shortcut audit of the clip-based protocol. A station-identity model with no waveform input reproduces the TCN’s score on two test sets (17 and 35 independent time clusters, the second including a station absent from training).

2.  A station-matched evaluation from continuous IRIS data. Positives and negatives share station, hour and trace; positives are defined from an independent earthquake catalogue, not from a detector; test events are disjoint from, and later than, training events. The analysis plan was committed before any model was trained on these data, and its two amendments are disclosed.

3.  A characterisation of class separation as a function of the lead before the predicted P arrival, which separates detection of an arrival from anticipation of an event.

4.  A pre-specified replication in three further regions (Chile, Anza (southern California, network AZ), Turkey), which is reported as underpowered and inconclusive.

We do not claim earthquake forecasting, early warning, or the identification of a physical precursor.

## Related work

### STA/LTA as an event trigger

STA/LTA compares the mean signal energy (squared amplitude) in a short window with that in a long window and declares an onset when the ratio exceeds a threshold \[2,3\]. It is an event trigger: it responds after energy has arrived and has no notion of lead time. It is therefore not a forecasting baseline, and we do not compare it with the classifiers on forecasting metrics. We use it in two roles. In the clip-based protocol it is the detector that defines the labels. In the station-matched dataset we measure it as a trigger, through its detection probability on catalogue events and its false-trigger rate.

### Deep learning for detection, picking and early warning

Deep networks now detect events and pick phases at or above the quality of analyst workflows, including convolutional and recurrent detectors \[11,12\], Earthquake Transformer \[4\] and PhaseNet \[5\], with standard benchmarks in SeisBench \[13\]. EEW models such as the transformer earthquake alerting model estimate source parameters from the first seconds after the P arrival \[14\]. In all of these the target is an event that is already under way, and the input contains its arrival.

### Evaluation pitfalls

Shortcut learning describes models that solve a benchmark through features that correlate with the label but are not the intended signal \[10\]. In seismology such features include station identity, instrument gain, background noise level and time of day. Reviews of machine learning in seismology and a meta-analysis of neural-network earthquake-prediction studies stress the need for strong baselines and careful splits \[8,9\]. Splits made at window level are a further risk: overlapping windows from one event end up in both training and test sets. We therefore split by event, compare against baselines that carry only station, amplitude or clock information, and report the number of independent events behind every result.

## Data

### Clip dataset (clip-based protocol)

The clip dataset has 935 clips of 240 s at 100 Hz on the vertical channel (HHZ), recorded at six stations in Kazakhstan and Kyrgyzstan (QZ.TLG, QZ.BTLS, QZ.SHLS, KC.TARG, KR.JNKS, KR.ARLS) on 37 days between 13 January 2023 and 28 February 2024. A second set of 212 clips (2024-03-03 to 2024-12-28) adds the station KR.BAET, which is absent from the first set. Clips whose time spans overlap, allowing a 60 s gap, form one cluster, because they record the same seismic episode at different stations. The 935 clips form 144 clusters, 127 before 15 February 2024 and 17 on or after it; the second set has 35 clusters. We count clusters, not clips or windows, as independent units. A clip is not an earthquake. Figure 1A shows how windows are cut and labelled in this protocol.

We matched clips to the EMSC catalogue (1,845 events down to M 1.6 in the study box) and the USGS catalogue (259 events, none below M 3.9), using station coordinates from IRIS and a 200 s travel-time window. Of the 935 clips, 521 matched a catalogue event, 104 clips with an STA/LTA onset did not, and 310 clips had no onset. 143 of the 144 clusters touch at least one catalogue event, but only 50 touch a single catalogue event; the others touch two to seven. Matched epicentral distances range from 44 to 586 km (median 248 km). The cluster-level event table is Supplementary Table S1.

### Station-matched continuous dataset

We built a second dataset from continuous data to remove the station confound. Candidate pairs were EMSC events with M ≥ 3 within 400 km of a station, from 1 January 2023 to 31 December 2024, at the six stations above and KR.BAET (data from 9 July 2024). For each retained pair we requested one segment from the IRIS dataselect service, from 75 min before the origin time to 5 min after it, and we cut every window from that segment with the same code. Both offsets hold for all 3,492 rows of results/phase3b_pairs.csv. Negative windows are cut later, from 70 to 20 min before the origin, inside this segment. Table 1 gives the counts.

| Item | Count |
|----|----|
| Candidate event–station pairs (M ≥ 3, ≤ 400 km) | 3,746 |
| Removed: other catalogue arrival within 10 min before the predicted P arrival | 254 |
| Removed: STA/LTA onset within 10 min before the window end | 824 |
| Removed: HTTP 404 from dataselect | 338 |
| Removed: unreadable file or sampling rate not 100 Hz | 81 |
| Removed: window not contained in the file | 37 |
| Positive windows | 2,212 (881 events, 753 groups) |
| Same-segment negative windows | 185,516 |
| Day-offset negative windows | 7,373 |
| Downloaded volume | 1.93 GB in 11,727 files |

Table 1. Construction of the station-matched dataset. Removals are sequential and each pair is counted once: 3,746 candidates, 254 removed for another catalogue arrival, then 824, 338, 81 and 37 removed for one reason each (results/phase3b_catalogue_excluded.csv, results/phase3b_pair_losses.csv). The subtraction equals 2,212 positive windows.

A positive window is 30 s long and ends g seconds before the predicted first P arrival (iasp91 phases P, p or Pn, from the catalogue origin and depth). Negative windows come from the same segment, between 20 and 70 min before the origin, and are excluded if a catalogue event of any magnitude has a predicted arrival within 10 min before or 5 min after the window, or if STA/LTA triggers within ±5 min. A second negative set, the day-offset set, takes windows from the same station at the same hour of day on days ±1 and ±2, with no catalogue event within ±30 min. Positive and negative windows therefore share station, hour and trace, and the positive label comes from the catalogue, not from a detector. Supplementary Table S2 lists the 881 events with origin time, magnitude, depth, coordinates, station distance and window counts. Supplementary Tables S3–S8 report the STA/LTA hit-rate bins, the multi-region controls, the transfer results, the strata with fewer than 20 positives, the detection scores at g = 0, and the arrival-lead curve.

Formally, for an event with origin time $t_0$ and focal depth $h$, recorded at epicentral distance $\Delta$, the predicted arrival is $t_P=t_0+\tau(\Delta,h)$, where $\tau$ is the earliest iasp91 travel time among the direct P phases (p, P, Pn, Pg, Pdiff) computed with TauP \[15,16\]. With window length $T_w=30$ s, the positive window at lead $g$ and the same-segment negative windows are

$$
W^{+}_{g}=\left[t_P-g-T_w,\ t_P-g\right),\qquad W^{-}\subset\left[t_0-70\ \mathrm{min},\ t_0-20\ \mathrm{min}\right],\qquad g\in\{0,10,30,60\}\ \mathrm{s}. \qquad (3)
$$

Because $W^{+}_{g}$ and $W^{-}$ are cut from the same trace, any property of the station, sensor or site is shared by both classes (Figure 1B, C).

Two rules form a group, and union-find makes the merge transitive. Events whose origins are at most 30 min apart form one group. Events whose requested segments overlap at the same station are merged as well, including through a chain of overlaps. After pairs that lose their window are removed, 753 groups remain in results/phase3b_windows.csv. Of these, 46 span more than 30 min between the first and last origin; the longest spans 482.3 min and contains 17 events. Groups were split chronologically with a 10 min embargo (which removed nothing): 430 training groups (527 events), 158 validation groups (181 events) and 165 test groups (173 events). KR.BAET has no training positives and 104 test positives. Positives are about 1.1% of test windows, between 1.04% and 1.22% at each station. Figure 2 shows the magnitude–distance range of the pairs, the chronological split and the number of pairs per station.

## Methods

### Labels in the clip-based protocol

Each clip was cut into 90 sliding windows of 30 s with a 1 s stride, so neighbouring windows overlap by 29 s. A window is positive if the first STA/LTA onset of the clip falls inside the window or within 120 s after its end, that is, within 150 s of the window start; otherwise it is negative (Figure 1A). STA/LTA used the classic ratio of mean signal energy over 500 and 10,000 samples (5 s and 100 s), with trigger on at 1.5 and off at 0.5 \[2,3\]. Because the long window is 10,000 samples, no onset can occur before 99.99 s.

For a trace $x[n]$ sampled at $f_s=100$ Hz, the characteristic function computed by ObsPy \[17\] is

$$
R[n]=\frac{\frac{1}{N_s}\sum_{k=0}^{N_s-1}x^{2}[n-k]}{\frac{1}{N_l}\sum_{k=0}^{N_l-1}x^{2}[n-k]},\qquad N_s=500,\quad N_l=10^{4}, \qquad (1)
$$

with $R[n]=0$ for $n<N_l-1$. The onset $t_{\mathrm{on}}$ is the first time at which $R$ exceeds $\theta_{\mathrm{on}}=1.5$; the trigger is released when $R$ falls below $\theta_{\mathrm{off}}=0.5$. For a window that starts at $s$, the label is

$$
y(s)=\mathbb{1}\left[s\le t_{\mathrm{on}}\le s+T_w+H\right],\qquad T_w=30\ \mathrm{s},\quad H=120\ \mathrm{s}, \qquad (2)
$$

and $y(s)=0$ in clips without an onset. Equation (2) depends on the waveform only through the timing of $R$. Any variable that changes the probability of a trigger, such as the background level in the denominator of Eq. (1), therefore changes the rate of positive labels at a station.

The training set (clips before 15 February 2024) has 75,510 windows (26,749 negative, 48,761 positive). The later test set (17 clusters) has 8,640 windows (2,944 negative, 5,696 positive, 65.9% positive). All splits in this paper are by cluster, never by window.

### Classifier

The classifier is a residual dilated temporal convolutional network \[18,19\]. It has three residual blocks with 16, 32 and 64 channels, kernel size 7 and dilations 1, 2 and 4, with symmetric (non-causal) padding, followed by pooling and a two-class linear layer. The reported score is the softmax probability of the positive class (Eq. 6). Its input is the 30 s window interpolated to 120 samples. In the clip-based protocol it was trained with Adam \[20\] at a learning rate of 1×10⁻³, batch size 64 and 15 epochs, without validation-based epoch selection.

Each residual block $b=1,2,3$, with dilation $d_b\in\{1,2,4\}$, applies two dilated convolutions of kernel size $K=7$ with symmetric zero padding:

$$
(\mathbf{w}*_{d}\mathbf{h})[t]=\sum_{i=0}^{K-1}\mathbf{w}_{i}\,\mathbf{h}\left[t+d\left(i-\tfrac{K-1}{2}\right)\right], \qquad (4)
$$

$$
\mathbf{h}^{(b)}=\mathrm{ReLU}\left(\mathrm{ReLU}\left(\mathbf{w}^{(b)}_{2}*_{d_b}\mathrm{ReLU}\left(\mathbf{w}^{(b)}_{1}*_{d_b}\mathbf{h}^{(b-1)}\right)\right)+\mathbf{U}^{(b)}\mathbf{h}^{(b-1)}\right), \qquad (5)
$$

where $\mathbf{h}^{(0)}$ is the input and $\mathbf{U}^{(b)}$ is a 1×1 convolution that matches the number of channels. Equations (4) and (5) are written without the bias of each convolution. The implementation uses the default bias on every convolution and on the linear layer, and those parameters are included in the 62,866. The output head, including its biases, is

$$
\mathbf{z}=\frac{1}{T}\sum_{t=1}^{T}\mathrm{ReLU}\left(\mathbf{A}\,\mathbf{h}^{(3)}[t]+\mathbf{a}\right),\qquad \hat{p}=\mathrm{softmax}\left(\mathbf{V}\mathbf{z}+\mathbf{c}\right)_{1}, \qquad (6)
$$

and the network is trained with the cross-entropy loss. Because the padding is symmetric, each sample of $\mathbf{h}^{(3)}$ depends on earlier and later input samples within the receptive field

$$
r=1+2(K-1)\sum_{b=1}^{3}d_b=85\ \text{samples}. \qquad (7)
$$

This is about 21.2 s of the 120-sample input (sample spacing 0.252 s) and 0.84 s of the 3,000-sample input. The time average in Eq. (6) summarises these local responses over the whole window. The network has 62,866 trainable parameters (Table 2).

In the station-matched evaluation we trained three model families, each with 5 seeds and each for four values of the lead g (0, 10, 30 and 60 s):

- **M1 (primary):** the same TCN on the same 120-sample input, without per-window normalisation.

- **M2 (richer input):** the TCN family on the 100 Hz waveform band-passed and cut to 3,000 samples, and gradient-boosted trees on handcrafted spectral and amplitude features. These test whether a null result is caused by the 120-sample input discarding spectral content.

- **M3:** the M1 and M2 networks with per-window z-scoring of the input.

Early stopping and all model choices used validation groups only; the test groups were scored once per configuration.

### Training settings

Every waveform model is the residual TCN described above (channels 16/32/64, kernel 7, dilations 1/2/4, symmetric padding, a pointwise convolution followed by global average pooling, one two-class output). Five seeds (0–4) were trained for every configuration. Training used Adam with a learning rate of 0.001, a batch size of 64 for the 120-sample networks and a batch size of 32 for the 3,000-sample networks, for at most 15 epochs; the kept epoch was the one with the highest validation ROC-AUC, and training stopped after three epochs without an improvement of 0.0001. The validation threshold of Youden's index was taken on validation scores and is reported only as an operating point. To handle the class imbalance (positives are 1.1% of test windows), each epoch used every training positive and an equally sized random draw of training negatives (balanced sampling); the gradient-boosted model \[21\] used one such draw per seed. The ratio was fixed before any test score was computed and was not searched. M1 is the TCN on the raw 30 s window interpolated to 120 samples. M2 is the same TCN on the 100 Hz waveform after a 1–20 Hz band-pass (4th-order Butterworth, applied zero-phase by a forward–backward second-order-sections filter, `sosfiltfilt`, in results/phase3b_train.py) cut to 3,000 samples, and a gradient-boosted tree model on eight features: log RMS, unbiased excess kurtosis (a normal distribution has kurtosis zero; `scipy.stats.kurtosis` with `fisher=True` and `bias=False`), spectral entropy, dominant frequency, band powers in 1–5, 5–10 and 10–20 Hz, and the STA/LTA ratio at the last sample of the window (50 and 500 samples, 0.5 s and 5 s; not the maximum of the ratio). The classifier is scikit-learn `GradientBoostingClassifier` with 200 trees, learning rate 0.1, maximum depth 3 and one balanced draw per seed. All 200 trees are fitted. The kept model is the prefix whose validation ROC-AUC exceeds the best earlier prefix by more than 0.0001. At g = 10 s the five seeds kept 2, 11, 99, 37 and 23 trees, stored in the `epoch` field of `results/phase3b_scores/M2_gbm_g10_seed*.npz`. M3 is M1 or the M2 waveform network with per-window z-scoring of the input. Two implementation limits deviate from a literal reading of the plan and were fixed before test scores were used: the epoch of the 3,000-sample networks was selected on all validation positives and 2,000 validation negatives (seed 0), while reported test metrics use every test window; and placebo positives are windows at least 15 minutes earlier than the g = 10 s window, chosen on a 30 s grid up to 60 minutes earlier among times that do not contain a catalogue arrival, because the downloaded segment does not extend 15 minutes past it. Every AUC reported for a model is the AUC of the score averaged over the five seeds; the mean and standard deviation of the five per-seed AUCs are given in the supplement.

Per-window z-scoring (M3) maps an input $\mathbf{x}=(x_1,\dots,x_T)$ to

$$
\tilde{x}_t=\frac{x_t-\bar{x}}{\max(\sigma_x,10^{-6})},\qquad \bar{x}=\frac{1}{T}\sum_{t=1}^{T}x_t,\qquad \sigma_x^{2}=\frac{1}{T}\sum_{t=1}^{T}(x_t-\bar{x})^{2}. \qquad (8)
$$

This removes the window's mean and scale, and with them the quantity used by the log-RMS control, $\log\sqrt{T^{-1}\sum_t x_t^{2}}$. The spectral features of the gradient-boosted model are computed from the periodogram $P_k=|X_k|^{2}$ of the band-passed window over the set $\mathcal{B}$ of $K_b=571$ frequency bins between 1 and 20 Hz (resolution 0.033 Hz):

$$
p_k=\frac{P_k}{\sum_{j\in\mathcal{B}}P_j},\qquad H=-\frac{1}{\ln K_b}\sum_{k\in\mathcal{B}}p_k\ln p_k,
$$

$$
f_{\mathrm{dom}}=\arg\max_{f_k\in\mathcal{B}}P_k,\qquad E_{[f_1,f_2)}=\sum_{f_1\le f_k<f_2}p_k, \qquad (9)
$$

where $H$ is the normalised spectral entropy, $f_{\mathrm{dom}}$ the dominant frequency and $E$ the fraction of band power in 1–5, 5–10 and 10–20 Hz. Log RMS and the unbiased excess kurtosis of the band-passed window are the other two waveform summaries, and the eighth feature is the STA/LTA ratio at the last sample. The score of a configuration for window $i$ is the mean over the five seeds,

$$
\bar{s}_i=\frac{1}{5}\sum_{m=0}^{4}s_i^{(m)}. \qquad (10)
$$

| Model | Input | Normalisation | Classifier | Trainable parameters | Temporal context |
|----|----|----|----|----|----|
| M1 (primary) | 30 s raw window interpolated to 120 samples | none | residual TCN, Eqs. (4)–(7) | 62,866 | 85 samples (≈21.2 s) per output, averaged over the window |
| M2 TCN | 30 s window, 1–20 Hz band-pass, 3,000 samples at 100 Hz | none | residual TCN | 62,866 | 85 samples (0.84 s) per output, averaged over the window |
| M2 gradient boosting | eight features: log RMS, excess kurtosis, Eq. (9), STA/LTA at the last sample | none | 200 trees fitted; validation prefix kept; depth 3; learning rate 0.1 | – | whole window |
| M3 | input of M1 or of the M2 TCN | per-window z-score, Eq. (8) | residual TCN | 62,866 | as M1 or the M2 TCN |
| Controls | station one-hot, log-RMS, hour of day, day of week | – | logistic regression | – | – |

Table 2. Models of the station-matched evaluation. Every waveform model was trained with five seeds (0–4) at each lead g ∈ {0, 10, 30, 60} s. The 120-sample networks use batch size 64 and the 3,000-sample networks use batch size 32. The gradient-boosted model fits 200 trees and keeps the prefix described in the text; at g = 10 s the five seeds kept 2, 11, 99, 37 and 23 trees. Parameter counts and receptive fields are computed from the model definition (results/paper_derived_quantities.json). The kept-tree counts are in results/paper_code_alignment.json.

### Control models

Controls use no waveform shape. In the station-matched evaluation they are logistic regressions on station identity (one-hot), on log-RMS of the window, on hour of day and on day of week (`baselines` in results/phase3b_train.py). In the clip-based protocol the controls are station identity, window RMS, log-RMS and the maximum STA/LTA ratio in the window. We also fitted a model that sees only the window’s start offset in the clip, and a diagnostic that knows whether the clip contains an onset, which is unavailable at test time and is reported only to show how the label is built. In the station-matched evaluation we added a placebo (a window at least 15 min earlier than the g = 10 s positive, on a 30 s grid up to 60 min earlier, skipping any window that contains a catalogue arrival; the segment does not extend 15 min past that positive) and a label permutation by group. A model with real signal should beat each control; a control that scores well shows a shortcut.

### Evaluation

The primary metric is ROC-AUC. Intervals are cluster or group bootstraps with 1,000 resamples of whole clusters (clip protocol) or groups (station-matched). The station-balanced subsample draws 200 random sets of k positive and k negative windows from stations that have both classes (k = 32 for the 17 clusters, 39 for the 35 clusters). We also report AUC per station, by magnitude (M \< 4, M ≥ 4) and distance (≤ 200 km, 200–400 km) stratum, and under leave-one-station-out. With 165 test groups, a simulation shows that the design detects an AUC of 0.55 at a power of 0.98, and an AUC of 0.60 or higher at a power of 1.00. The same evaluation was applied in the three further regions (Methods, multi-region replication design).

For $n_+$ positive and $n_-$ negative windows with scores $s$, the ROC-AUC is the Mann–Whitney probability \[22\]

$$
\mathrm{AUC}=\frac{1}{n_+n_-}\sum_{i:\,y_i=1}\ \sum_{j:\,y_j=0}\left(\mathbb{1}[s_i>s_j]+\tfrac{1}{2}\mathbb{1}[s_i=s_j]\right), \qquad (11)
$$

the probability that a randomly chosen positive window scores above a randomly chosen negative one. It does not depend on the class prevalence or on a decision threshold, and 0.5 is chance. Windows of one cluster or event group are not independent, so intervals resample whole groups \[23,24\]. Each bootstrap draw $b=1,\dots,B$ samples the $G$ test groups with replacement, keeps all windows of the chosen groups and recomputes the statistic; the 95% interval is formed by the 2.5th and 97.5th percentiles of the draws. A model and a control are compared on the same draws,

$$
\Delta^{*}_{b}=\mathrm{AUC}^{*}_{b}(\mathrm{model})-\mathrm{AUC}^{*}_{b}(\mathrm{control}),\qquad \mathrm{CI}_{95}(\Delta)=\left[Q_{0.025}(\Delta^{*}),\ Q_{0.975}(\Delta^{*})\right], \qquad (12)
$$

which keeps the correlation between the two scores on shared windows. $B=1{,}000$ for the station-matched intervals and for the within-region primary table (`results/paper_multiregion/table_B_within_primary.csv`). `results/multiregion_posthoc_finish.py` and `results/multiregion_chile_m1_paired.py` use $B=200$; those intervals are in `results/multiregion_paired.csv` and `results/multiregion_chile_m1_extra_paired.csv`. Where one comparison has both intervals, both are reported. The operating point reported with each model maximises Youden's index on validation scores \[25\],

$$
J(\theta)=\mathrm{TPR}(\theta)+\mathrm{TNR}(\theta)-1,\qquad \theta^{*}=\arg\max_{\theta}J(\theta), \qquad (13)
$$

searched over 101 quantiles of the validation scores. No AUC in this paper depends on $\theta^{*}$.

### Pre-specified analysis plan and amendments

The analysis plan for the station-matched evaluation was committed to version control (commit ecdfb4d, 26 November 2026) before any waveform segment was requested. It fixed the event stratum (M ≥ 3, ≤ 400 km), the matching rules, the splits and the primary endpoint. Two amendments were committed (commit e4b5cf5, 27 November 2026) after the dataset was built and before any model was trained on it.

1.  **Primary lead.** The plan used g = 0 s. Errors in origin time, location and velocity model are several seconds (on the 521 catalogue-matched clips, the predicted arrival precedes the STA/LTA trigger by a median of 3.9 s, and the absolute offset is within 10 s for 81% of those clips), so a g = 0 window can contain the first arrival. The primary lead became g = 10 s; g = 0, 30 and 60 s are secondary.

2.  **Control margin.** A control passes if its AUC lies within 0.02 of 0.5. The margin was chosen after we saw the control values and before any model outcome. Without it, the station-only control (AUC 0.510, interval 0.505–0.514) would fail by one AUC point.

The plan set no minimum effect size. Our reading of the primary result therefore rests on comparing the model with the station-only control, a choice made after the results were known; we report it as such.

### Multi-region replication design

We repeated the station-matched design in three further regions: Chile, Anza (southern California, network AZ) and Turkey. The multi-region plan was locked in commit 17d4052 and amended in commit 76685bb before any waveform for these regions was requested; the first waveform request was made on 28 November 2026 at 21:04:22 (UTC+02:00), after the amendment (commit time 21:03:19). Regions were chosen from catalogue pair counts and a rule of at least 30 test groups, before any model score from the new regions existed. The plan fixed the stratum (M ≥ 3, epicentral distance ≤ 400 km), the primary lead (g = 10 s), the models (M1 and M2), the controls, the ±0.02 margin and a minimum-effect rule: a model had to exceed its best control by at least 0.03 AUC, and the lower end of the paired group-bootstrap interval of that difference had to be above zero. The amendment declared Turkey underpowered (expected power 0.45 at AUC 0.55). After the first request, no setting, threshold, window, stratum or model was changed. Event catalogues were USGS ComCat ⟦CHECK: provenance.md does not name the catalogue; analysis_plan_multiregion.md names USGS ComCat and does not name AFAD or CSN⟧; waveforms came from the IRIS data-selection service (networks KC, KR and QZ, and C1, AZ and KO). Pairs were screened exactly as for Kazakhstan/Kyrgyzstan: pairs with a catalogue arrival or an STA/LTA trigger in the 10 min before the window end were removed. Controls were station one-hot, log-RMS, hour of day, day of week, a placebo window taken earlier in the same file, and a label permutation. Realised power at AUC 0.55 was computed by simulation with the test-group counts of each region. Three transfer settings were evaluated: zero-shot (the Kazakhstan/Kyrgyzstan configuration refitted, because the archived run stored scores only; the refit reproduces M1 AUC 0.510 (0.502–0.519) and the M2 point AUCs 0.499 and 0.504), leave-one-region-out with Kazakhstan/Kyrgyzstan as a fourth region, and a pooled region-balanced model.

A control passes if $|\mathrm{AUC}_c-0.5|\le0.02$. With $c^{*}$ the control with the highest AUC (the best control), a model meets the minimum-effect rule if

$$
\Delta=\mathrm{AUC}_{\mathrm{model}}-\mathrm{AUC}_{c^{*}}\ge0.03\qquad\text{and}\qquad Q_{0.025}(\Delta^{*})>0. \qquad (14)
$$

Power was computed by simulation on the realised test windows and groups of each region. Scores are drawn as $s_i\sim\mathcal{N}(\delta y_i,1)$, an equal-variance binormal model for which

$$
\mathrm{AUC}=\Phi\left(\delta/\sqrt{2}\right)\quad\Longleftrightarrow\quad\delta=\sqrt{2}\,\Phi^{-1}(\mathrm{AUC}), \qquad (15)
$$

so $\delta=0.178$ at AUC 0.55. Power is the fraction of simulations in which the lower end of the 95% group-bootstrap interval exceeds chance,

$$
\pi(\mathrm{AUC})=\Pr\left[Q_{0.025}\left(\mathrm{AUC}^{*}\right)>0.5\right], \qquad (16)
$$

estimated from 200 simulations with 400 bootstrap draws each. The minimum detectable AUC is the smallest AUC with $\pi\ge0.80$, found by bisection between 0.55 and 0.90 with 100 simulations of 100 draws at each step.

### Post hoc analyses

The following items were added on 30 November 2026, after the primary scores had been written and without changing any setting, threshold, window or model: paired differences for zero-shot, leave-one-region-out and pooled transfer; the Kazakhstan/Kyrgyzstan M2 refit check against the archived AUC; the minimum detectable AUC at power 0.80; a placebo diagnostic comparing lead and amplitude on shared files; reporting of the hour-of-day and day-of-week controls with intervals; harmonisation of the funnel table across regions; and the correction of the outcome sentence from a two-region "no evidence" reading to the pre-declared category "mixed or underpowered", because no region met the minimum-effect rule against its best control and every region had realised power at AUC 0.55 of at most 0.425. In the Kazakhstan/Kyrgyzstan analysis, the choice to compare the primary model with the station-only control, rather than with a pre-specified effect size, was also made after the results were known (see "Pre-specified analysis plan and amendments").

### Implementation

We used Python 3.13, PyTorch 2.11, scikit-learn 1.8 and ObsPy 1.5 \[17\]. Predicted arrivals use the iasp91 model \[15,16\]. Seeds were fixed (0–4) and every number in this paper is written by a script into a results manifest.

## Results

### What the clip-based score measures

On the 17 later clusters the TCN reached ROC-AUC 0.967 (95% cluster-bootstrap interval 0.943–0.988); on the 35 clusters of the second set it reached 0.967 (0.951–0.981). A model that knows only the station name reaches 0.954 and 0.948, and window log-RMS alone reaches 0.957 and 0.959 (Table 3). The score is therefore reproduced without any waveform shape.

| Model | 17 later clusters | 35 clusters (second set) |
|----|----|----|
| Station identity (no waveform) | 0.954 (0.925–0.980) | 0.948 (0.930–0.967) |
| Window log-RMS | 0.957 (0.923–0.985) | 0.959 (0.937–0.979) |
| TCN, raw input | 0.967 (0.943–0.988) | 0.967 (0.951–0.981) |
| TCN, per-window z-scored input | 0.839 (0.792–0.885) | 0.826 (0.789–0.865) |

Table 3. ROC-AUC (95% cluster-bootstrap interval) in the clip-based protocol. All models were fitted on the 127 training clusters. The maximum STA/LTA ratio scores 0.521 (0.513–0.530) on the 17 clusters, and a model that sees only the window’s start offset in the clip scores 0.521 (0.505–0.541).

The reason is in how the labels fall across stations (Table 4; Figure 3A, B). Stations with a low background (TLG, TARG) trigger STA/LTA in almost every clip, so almost all their windows are positive. Stations with a high background (JNKS, BTLS) rarely trigger, so almost all their windows are negative. TARG and TLG have no negative windows in the 17 clusters.

| Station | Clips | Positive rate | Median window RMS |
|---------|-------|---------------|-------------------|
| TLG     | 16    | 1.000         | 232               |
| TARG    | 17    | 1.000         | 1,325             |
| SHLS    | 16    | 0.938         | 661               |
| ARLS    | 17    | 0.820         | 1,128             |
| JNKS    | 14    | 0.071         | 35,995            |
| BTLS    | 16    | 0.022         | 22,603            |

Table 4. Positive-window rate and median window RMS (counts) by station in the 17 later clusters.

Three further checks support this reading. First, the score does not rise as the window nears the onset: the TCN’s AUC is 0.971 for windows ending 0–10 s before the onset and 0.961 for windows ending 60–120 s before it, and 99.8% of the variance of its scores lies between clips. Second, in the four later clips that contain both an early negative and a later positive window (206 and 154 windows), the TCN’s AUC is 0.452 (0.10–0.58). Third, a diagnostic that knows whether a clip contains an onset, which is unavailable at test time, scores 0.970: of the negatives, 94.0% come from clips without an onset at that station, and only 6.0% come from clips with an onset that end more than 120 s before it. Only 3.66% of positives contain the onset in the window (2.26% in the later clusters), and, on the 521 catalogue-matched clips, the predicted first arrival precedes the STA/LTA trigger by a median of 3.9 s, so early-arrival contamination does not explain the score.

On subsamples balanced across stations the score collapses (Table 5; Figure 3C). With the four stations that have both classes in the 17 clusters (200 draws of 32 positive and 32 negative windows), the station model scores 0.500, the raw TCN 0.563 (0.533–0.590) and the z-scored TCN 0.502 (0.455–0.554). In the second set the raw TCN and log-RMS stay near 0.80 on a balanced subsample, which shows that triggering clips are quieter than non-triggering clips within a station; the z-scored TCN scores 0.538 (0.494–0.578). We read this as a property of the label: STA/LTA triggers more easily on a quiet background. A cluster-level label swap that left 69% of labels unchanged kept a TCN at AUC 0.860, whereas independent random labels per cluster drove a station model to a mean AUC of 0.47.

| Subsample | Station | Log-RMS | TCN raw | TCN z-scored |
|----|----|----|----|----|
| 17 clusters, 4 stations, 32 + 32 windows | 0.500 | 0.616 (0.585–0.646) | 0.563 (0.533–0.590) | 0.502 (0.455–0.554) |
| 35 clusters, 5 stations, 39 + 39 windows | 0.500 | 0.808 (0.786–0.829) | 0.802 (0.779–0.822) | 0.538 (0.494–0.578) |

Table 5. Mean ROC-AUC over 200 balanced draws (2.5–97.5 percentile range).

### Station-matched evaluation

In the station-matched test (165 groups, 173 events, 46,890 windows) the controls sit at chance (Table 6). Station identity scores 0.510 (0.505–0.514), log-RMS 0.492 (0.483–0.500), hour of day 0.504 (0.489–0.520) and day of week 0.497 (0.489–0.506). A placebo with shifted positive times scores 0.514, a group-level label permutation 0.500 (0.487–0.511), and leave-one-station-out log-RMS 0.490 (0.486–0.495). All lie within the 0.02 margin of 0.5. The matching worked: the old shortcut is absent.

The primary model (M1, g = 10 s) reached AUC 0.510 (0.502–0.519), equal to the station-only control. The other models at g = 10, 30 and 60 s lie between 0.480 and 0.511 (Table 6). Seed-to-seed standard deviations of AUC are at most 0.021.

| Model | g = 0 s | g = 10 s (primary) | g = 30 s | g = 60 s |
|----|----|----|----|----|
| M1, TCN, 120 samples, raw | 0.516 (0.506–0.527) | 0.510 (0.502–0.519) | 0.510 (0.502–0.518) | 0.511 (0.503–0.520) |
| M3, TCN, 120 samples, z-scored | 0.593 (0.566–0.619) | 0.500 (0.485–0.515) | 0.505 (0.487–0.523) | 0.502 (0.484–0.522) |
| M2, TCN, 3,000 samples, raw | 0.570 (0.552–0.590) | 0.499 (0.485–0.514) | 0.503 (0.488–0.518) | 0.500 (0.486–0.515) |
| M3, TCN, 3,000 samples, z-scored | 0.617 (0.590–0.644) | 0.506 (0.480–0.530) | 0.480 (0.459–0.501) | 0.505 (0.489–0.523) |
| M2, gradient-boosted trees on features | 0.620 (0.591–0.650) | 0.504 (0.482–0.528) | 0.508 (0.484–0.530) | 0.497 (0.473–0.519) |

Table 6. ROC-AUC of the seed-averaged score on the station-matched test (95% group-bootstrap interval), by lead g between the window end and the predicted first P arrival.

The classes separate only when the window can contain the arrival. At g = 0 s, where the window ends on the predicted arrival, four models score 0.570–0.620; at g = 10 s or more none does. At g = 0 s the z-scored full-rate TCN scores 0.832 within 200 km and 0.551 between 200 and 400 km, and its per-station AUC ranges from 0.511 (SHLS) to 0.695 (TARG, BAET). That pattern, strong for near events, absent once the window ends 10 s earlier, fits detection of the arrival, not anticipation of it.

The primary model’s per-station AUCs at g = 10 s are 0.506–0.555, a little above the pooled value. We report them without interpretation: they have not been tested against within-station controls, and the negatives come from 20–70 min before the origin, so slow noise drift within an hour could contribute. On the day-offset negatives the primary model scores 0.475 (0.465–0.487); that set is not matched on amplitude.

### Where the classes separate relative to the arrival

Table 6 and Figure 4 report ROC-AUC against the lead before the predicted arrival for the Kazakhstan/Kyrgyzstan station-matched test.

### Pre-specified replication in three further regions

**Data funnel.** The funnel was lossy (Table 7). In Chile 3,401 candidate pairs were requested, 1,304 returned HTTP 404 (38.3%) and 2,094 were readable; the STA/LTA screen removed 1,500 of these (72%), leaving 590 windows in 96 test groups. In Anza 1,542 pairs gave 653 HTTP 404 (42.3%), 887 readable pairs and 367 removed by the screen (41%), leaving 517 windows in 44 test groups. In Turkey 920 pairs gave 113 HTTP 404, 650 readable pairs and 28 removed, leaving 622 windows in 82 test groups. Other exclusions, from results/multiregion_loss_counts.csv, are unreadable files or a sampling rate other than 100 Hz (Chile 3, Anza 2, Turkey 157) and readable files whose g = 10 s window fell outside the file (Chile 4, Anza 3, Turkey 0). With those counts, requested pairs equal HTTP 404 plus unreadable files plus readable pairs, and readable pairs equal the STA/LTA drop plus windows outside the file plus kept windows. The screen removes pairs with a trigger in the 10 min before the window end, so the results apply to events not preceded by such a trigger.

| Region | Requested | HTTP 404 | Unreadable or bad rate | Readable | STA/LTA drop | Window outside file | Windows | Test groups |
|---|---|---|---|---|---|---|---|---|
| Northern Chile (C1) | 3401 | 1304 | 3 | 2094 | 1500 | 4 | 590 | 96 |
| Anza (AZ) | 1542 | 653 | 2 | 887 | 367 | 3 | 517 | 44 |
| Turkey (KO) | 920 | 113 | 157 | 650 | 28 | 0 | 622 | 82 |

Table 7. Multi-region data funnel at g = 10 s. Each pair is counted once. Readable means one unmasked trace at 100 Hz. Intervals are not applicable; counts are pairs or, in the last two columns, kept windows and test groups. Data: `results/paper_multiregion/table_A_funnel.csv` and `results/multiregion_loss_counts.csv`.

**Within-region results at g = 10 s.** No model in any region met the minimum-effect rule against its best control (Table 8). In Chile, M1 scored AUC 0.531 (95% CI 0.493–0.570); its difference from the best control, log-RMS, was 0.014 (−0.010 to 0.046) with 1,000 draws (`results/paper_multiregion/table_B_within_primary.csv`). The same difference with 200 draws is 0.014 (−0.012 to 0.040) (`results/multiregion_paired.csv`). Both intervals include zero, so neither meets the minimum-effect rule. At g = 30 s the 200-draw difference from log-RMS was 0.023 (0.002–0.047) and at g = 60 s 0.017 (−0.001 to 0.043) (`results/multiregion_chile_m1_extra_paired.csv`): at g = 30 s the lower bound was above zero, but the difference was below the 0.03 minimum effect. Two comparisons exceeded the numerical minimum-effect thresholds against a control that was not the best control, namely Chile M2 (TCN) against the label permutation at g = 10 s (0.036; 0.001–0.070) and Chile M1 against the station one-hot control at g = 60 s (0.036; 0.000–0.074); because the claim rule requires the best control, neither meets the pre-declared claim. Realised power at AUC 0.55 was 0.420 in Chile, 0.370 in Anza and 0.425 in Turkey, and the minimum AUC detectable with power 0.80 was 0.579, 0.585 and 0.569. The pre-declared outcome category is therefore "mixed or underpowered": the within-region results are inconclusive and are not evidence of absence.

| Region | Model | ROC-AUC (95% CI) | Best control | Paired difference (95% CI) | Minimum effect met | Test groups |
|---|---|---|---|---|---|---|
| Chile | M1 | 0.531 (0.493–0.570) | log-RMS | 0.014 (−0.010 to 0.046) | no | 96 |
| Chile | M2 TCN | 0.518 (0.496–0.545) | log-RMS | 0.002 (−0.039 to 0.050) | no | 96 |
| Chile | M2 gradient boosting | 0.542 (0.486–0.601) | log-RMS | 0.026 (−0.038 to 0.092) | no | 96 |
| Anza | M1 | 0.504 (0.451–0.557) | station one-hot | −0.024 (−0.081 to 0.035) | no | 44 |
| Anza | M2 TCN | 0.507 (0.444–0.569) | station one-hot | −0.020 (−0.082 to 0.041) | no | 44 |
| Anza | M2 gradient boosting | 0.481 (0.420–0.546) | station one-hot | −0.046 (−0.107 to 0.020) | no | 44 |
| Turkey | M1 | 0.502 (0.473–0.533) | log-RMS | −0.006 (−0.049 to 0.038) | no | 82 |
| Turkey | M2 TCN | 0.508 (0.482–0.538) | log-RMS | 0.000 (−0.036 to 0.037) | no | 82 |
| Turkey | M2 gradient boosting | 0.485 (0.437–0.532) | log-RMS | −0.022 (−0.073 to 0.027) | no | 82 |

Table 8. Within-region ROC-AUC at g = 10 s for the score averaged over five seeds, with the 95% group-bootstrap interval from 1,000 draws, and the paired difference from the best control. The minimum-effect rule requires a difference of at least 0.03 whose interval lies above zero. Data: `results/paper_multiregion/table_B_within_primary.csv`. The 200-draw interval for Chile M1 is given in the text.

**Placebo and calendar controls.** Placebo windows taken earlier in the same downloaded files scored AUC 0.550 (0.523–0.580) in Chile and 0.536 (0.501–0.566) in Anza, both outside the ±0.02 margin, and 0.506 (0.493–0.522) in Turkey, inside it. The median distance of the placebo before the g = 10 s positive was 44.5 min (Chile) and 44.0 min (Anza). A placebo that separates the classes shows that a model can use structure that is shared within a file and unrelated to the earthquake; we did not test the cause directly. Six controls were outside the ±0.02 margin at g = 10 s: Chile placebo (0.550), Anza station one-hot (0.527), Anza day of week (0.466), Anza placebo (0.536), Anza label permutation (0.471) and Turkey hour of day (0.477). A label permutation that scores 0.471 in Anza shows that, with 44 test groups, sampling noise of this size occurs by construction. The exploratory baselines "minutes from segment start to window end" and "minutes from window end to origin" were not run for Chile or Anza.

**Detection at arrival.** At g = 0 the lower bound of the AUC interval was above 0.5 for 11 of the 12 model–region combinations; the exception was Turkey M1 (0.515; 0.481–0.552). The gradient-boosted model scored 0.740 (0.671–0.807) in Chile, 0.824 (0.754–0.889) in Anza, 0.617 (0.566–0.669) in Turkey and 0.620 (0.591–0.650) in Kazakhstan/Kyrgyzstan. This separation shows that the pipeline finds an arrival-time signal when the window can contain the arrival; it is not anticipation at longer leads. Figure 4 shows the Kazakhstan/Kyrgyzstan arrival-lead curve and Figure 5 the AUC against lead in the four regions.

**Transfer.** Zero-shot transfer used a refit of the Kazakhstan/Kyrgyzstan configuration (the archived run stored scores only). In Chile the zero-shot M1 scored 0.542 (0.513–0.574); its difference from the best control was 0.026 (−0.004 to 0.061), below the minimum effect. Leave-one-region-out scored 0.532 (0.522–0.541) in Chile, with a difference from the best control of 0.007 (−0.003 to 0.019). Anza leave-one-region-out M1 scored 0.477, and its difference from the best control was −0.054 (−0.082 to −0.026) (results/paper_multiregion/table_D_transfer.csv). The pooled M1 scored 0.513 (0.505–0.520) with a paired difference from the best control, log-RMS, of 0.001 (−0.006 to 0.010), consistent with station or noise-level structure (Figure 6).

### STA/LTA as a trigger on the same events

On the 3,071 readable station-matched segments, an STA/LTA hit inside the window from 10 s before to 60 s after the predicted arrival has a median delay of 4.4 s after that arrival, and 83% of those hits fall after the predicted arrival. Of the 3,071 segments, 1,024 (33.3%) had such a hit. In the stretch from 70 to 20 min before the origin, the same detector fires 15,683 times in 2,559 hours, or 6.13 triggers per hour; hit rates by magnitude and distance are in Supplementary Table S3. This population differs from the 521 catalogue-matched clips of the clip protocol. For $N$ event–station pairs, the detection probability and the false-trigger rate are

$$
\hat{p}_{\mathrm{det}}=\frac{1}{N}\sum_{j=1}^{N}\mathbb{1}\left[\exists\,t_{\mathrm{on}}\in\left[t_{P,j}-10\ \mathrm{s},\ t_{P,j}+60\ \mathrm{s}\right]\right],\qquad \hat{\lambda}=\frac{\sum_{j}n^{\mathrm{trig}}_{j}}{N\times50\ \mathrm{min}}, \qquad (17)
$$

where $n^{\mathrm{trig}}_{j}$ counts triggers in the 50 min from 70 to 20 min before origin $j$.

Detection depends on magnitude, distance and station (Figure 7). For 3 ≤ M < 4 it fell from 0.571 at 50–100 km to 0.116 at 350–400 km, whereas for M ≥ 4 it stayed between 0.417 and 0.548 from 50 to 400 km (95% Wilson intervals \[26\] in Figure 7B; results/phase3b_stalta_by_distance.csv). By station, the trigger detected 0 of 73 pairs at BTLS and 25 of 686 (3.6%) at JNKS, the two stations with the highest background in the clip data (Table 4), and 295 of 573 (51.5%) at TARG; false triggers ranged from 0.12 to 12.6 per hour (Figure 7C; results/phase3b_stalta_by_station.csv). The station ordering that set the positive rate in the clip protocol therefore also sets the sensitivity of the trigger, so any label defined by this detector inherits the noise level of the station.

## Discussion

The clip-based score measured which stations trigger STA/LTA, not a pre-onset waveform pattern. Station identity and background level fix the label, a model without waveform input reproduces the TCN’s AUC, per-window normalisation removes most of the TCN’s advantage, and the score does not change with the distance to the onset. Within a station, the triggering clips are the quieter ones, which is what a ratio detector would produce. Table 9 summarises what each analysis tested and what it showed.

| Analysis | Question | Result | Reading |
|----|----|----|----|
| Station-only control, clip protocol (Table 3) | Is the score reached without the waveform? | 0.954, against 0.967 for the TCN | The score encodes station identity |
| Station-balanced subsample (Table 5) | Does the TCN keep its score within stations? | raw 0.563, z-scored 0.502 | The score collapses |
| Station-matched primary test, M1 at g = 10 s (Table 6) | Do pre-arrival windows separate when station, hour and trace are matched? | 0.510 (0.502–0.519); station-only 0.510 | No predictive signal detected |
| Lead curve at g = 0 s (Table 6; Figure 4) | Does the pipeline detect a signal that is present? | 0.570–0.620 | Positive control: arrival detection |
| Replication in three regions (Table 8; Figure 5) | Does the result hold elsewhere? | No model met the minimum effect; power 0.370–0.425 at AUC 0.55 | Mixed or underpowered |
| Same-file placebo, Chile and Anza | Is there structure within a file unrelated to the event? | 0.550 and 0.536 | Within-file trends are not controlled |
| Pooled transfer (Figure 6) | Does a model trained on all regions beat its best control? | difference 0.001 (−0.006 to 0.010) | No transferable signal |
| STA/LTA trigger (Figure 7) | Does the detector anticipate the arrival? | median 4.4 s after the predicted arrival; 33.3% detected; 6.13 false triggers per hour | Event trigger, not a forecast |

Table 9. Summary of the analyses. AUC values are for the seed-averaged score with 95% group-bootstrap intervals where given.

Two statements must be kept apart. A *predictive signal associated with pre-onset seismic waveforms* is a statistical claim: a model separates pre-onset windows from matched control windows above chance, on events it has not seen. A *physical earthquake precursor* is a claim about mechanism: a signal tied to a process in the source region, that replicates elsewhere and survives alternative explanations. We found the first claim unsupported in this dataset: the primary model’s AUC of 0.510 equals the station-only control at 0.510. The second claim would need more than the first, namely independent regions, a physical link, and a rejection of other sources of variation such as unlisted small events and noise sources. The earlier high scores support neither.

The g = 0 results act as a positive control. When the window can contain the arrival, four models reach 0.570–0.620, and the separation is strongest for events within 200 km. The same pipeline therefore finds a real signal when one exists, which makes the null at g ≥ 10 s harder to attribute to a broken design. This separation is detection of the arrival, not anticipation of the event, and it belongs to the early-warning regime, not to forecasting.

The replication in Chile, Anza and Turkey neither extended nor overturned the result in Central Asia. No region met the pre-specified minimum-effect rule, but every region was underpowered for an AUC of 0.55 (power at most 0.425), so the within-region results are inconclusive. Two features weaken any positive reading. In Chile and Anza a placebo taken about 44 min earlier in the same files separated the classes (AUC 0.550 and 0.536), so some of the separation at g = 10 s is likely to reflect structure within a file and not the earthquake; the same-segment design controls the station but not trends within a file. In Chile, the differences from the log-RMS control (0.014 at g = 10 s, 0.023 at 30 s, 0.017 at 60 s) are small and are not resolved by this design; they should be tested with more events and with controls for within-file trends before any interpretation. In Anza, the leave-one-region-out M1 scored below its best control. The minimum detectable AUC in the three regions (0.569–0.585) lies well above the values seen in Kazakhstan/Kyrgyzstan (at most 0.52 at g ≥ 10 s), so these test sets could not have confirmed or excluded an effect of that size.

### Future work

For future work on pre-event classification we suggest six checks before any claim of forecasting or precursors:

- report station-only and amplitude-only baselines next to the model;

- draw negatives from the same station, hour and trace as the positives;

- define positives from a catalogue and not from a detector, with the window ending before the predicted arrival by more than the arrival-time error;

- split by event and report the number of independent events;

- report performance against lead time, so that detection and anticipation can be told apart;

- commit an analysis plan, with a minimum effect size, before training.

A further open question is whether the null result holds in other regions, at longer leads and with other sensor types, with test sets large enough for the effect size of interest: in the three regions studied here, the minimum detectable AUC at 80% power was 0.569–0.585.

The null result has limits. It applies to small models trained on 527 events, to events of M ≥ 3 within 400 km, to windows of 30 s, to leads up to 60 s, and to four regions, one of them conclusive. The earlier framing used horizons of minutes; we did not test those in the station-matched design. Absence of evidence in these models is not evidence of absence in nature.

## Limitations

- **Four regions, one conclusive.** Data come from seven stations in Kazakhstan and Kyrgyzstan and from three further regions in which the pre-specified replication was underpowered (power ≤ 0.43 at AUC 0.55; minimum detectable AUC 0.569–0.585). The findings say nothing about generalisation beyond these regions, magnitude ≥ 3, epicentral distance ≤ 400 km, 30 s windows and leads up to 60 s.

- **Few independent units in the clip protocol.** The test sets have 17 and 35 clusters, not 8,640 or 19,080 windows. A cluster can touch several catalogue events, and catalogue completeness below M 3 is unknown (the USGS catalogue has nothing below M 3.9 in the study box).

- **Labels from a detector.** In the clip protocol the onset is the first STA/LTA trigger, not a catalogue origin, so the label depends on station sensitivity by construction.

- **Limited stratum in the station-matched test.** It covers M ≥ 3 within 400 km, 30 s windows, leads of 0–60 s and small models. Unlisted small events could remain in the negatives despite the STA/LTA screen, and negatives come from 20–70 min before the origin, so slow noise drift is not excluded. Leads of minutes were not tested. Power for single strata (magnitude or distance bins, single stations) is lower than for the pooled test.

- **Analysis plan.** The plan set no minimum effect size and was amended twice before training. Our reading of the primary result against the station-only control was made after the results were known. The multi-region plan set a minimum effect (0.03) and was amended once, before any waveform was requested for the new regions.

- **No full-stream evaluation.** We did not run a gated detection pipeline on days of continuous data, so false alarms per day and end-to-end detection probability are not reported.

- **No multi-station or physical validation.** The classifier uses one station at a time and non-causal convolutions, and no physical mechanism was tested.

- **Lossy retrieval.** HTTP 404 removed 38% (Chile) and 42% (Anza) of the requested pairs, and the STA/LTA screen removed 72% (Chile) and 41% (Anza) of readable pairs. Results apply to station–event pairs with available data and to events not preceded by a trigger in the 10 min before the window end.

- **Catalogue completeness.** ComCat is incomplete below magnitude 3 in Chile and Turkey, which weakens the exclusion of small events from the negatives.

- **Residual structure in the controls.** A placebo window from the same file separated the classes in Chile and Anza (AUC 0.550 and 0.536). Same-segment negatives control the station but not trends within a file. The baselines "minutes from segment start to window end" and "minutes from window end to origin" were not run for Chile or Anza.

- **Post hoc items.** The items listed in "Post hoc analyses" were added after the first scores were written; none changed a setting, threshold, window or model.

- **Sampling noise.** With 44 to 96 test groups per region, a label permutation scored 0.471 in Anza, so differences of about 0.03 cannot be resolved in a single region.

## Conclusions

A TCN score of ROC-AUC 0.967 on pre-onset windows was reproduced by station identity alone (0.954), and it fell to 0.502–0.563 on station-balanced subsamples. In a station-matched test built from continuous data, with event-disjoint chronological splits and a pre-specified plan, the primary model scored 0.510 (0.502–0.519), the same as the station-only control, and no model separated the classes when the window ended 10 s or more before the predicted P arrival. A pre-specified replication in Chile, Anza and Turkey was underpowered (power at most 0.425 at AUC 0.55) and inconclusive: no region met the minimum-effect rule, and a placebo from the same files separated the classes in Chile and Anza. We therefore find no evidence of a pre-onset waveform signal beyond station and noise level in Kazakhstan and Kyrgyzstan, and cannot decide the question in the three further regions. Absence of evidence in these models is not evidence of absence in nature. We make no claim of earthquake forecasting, early warning or a physical precursor. Credible tests of pre-event classification need station-matched negatives, catalogue-defined labels, event-level splits, lead-time analysis and an analysis plan committed in advance; we release code and plans so that others can run them on other regions.

## Data and code availability

**Data availability.** Waveforms are public from the IRIS Data Management Center (networks KC, KR and QZ, and C1, AZ and KO) through the data-selection service. Event catalogues are public from EMSC (Kazakhstan and Kyrgyzstan) and USGS ComCat (Chile, Anza and Turkey). Derived window tables, the cluster table (Supplementary Table S1) and the event table (Supplementary Table S2) are in the Zenodo archive at <https://doi.org/10.5281/zenodo.24730853>. Raw waveforms are not redistributed; the archive contains a fetch script and a manifest of request parameters and checksums.

**Code availability.** The analysis scripts are in `results/` (catalogue audit, labelling, window construction, training and evaluation) and `scripts/` (figures, tables and the manuscript build). `Earthquake_complete_SEEPS.ipynb` regenerates Figures 1–7 and checks the reported tables against the saved result files; it does not retrain the models. `README.md` maps each table, figure and equation to the script and the file it reads. Analysis plans: commits ecdfb4d, e4b5cf5, 17d4052 and 76685bb. Raw waveforms are not redistributed. The code and the saved results are available at <https://doi.org/10.5281/zenodo.24730853> and <https://github.com/nadasafan/Earthquake-/tree/manuscript-v3>.

## Acknowledgements

Waveform data were obtained from the IRIS Data Management Center and the network operators of networks KC, KR, QZ, C1, AZ and KO. ⟦AUTHOR TO CONFIRM: the original manuscript thanks the host institution’s high-performance computing facility; keep that sentence only if it applies to this work.⟧

## Funding

This research received no external funding.

## Author contributions

⟦AUTHORS TO CONFIRM roles⟧ Nada Safan conceived the research idea, designed the study, developed and implemented the proposed framework, conducted all numerical experiments, analyzed the results, and prepared the original manuscript draft. Gamal F. El-Hady contributed to the research methodology, provided technical guidance, and reviewed the experimental analysis. Hamdy M. Mousa provided domain expertise in seismology and contributed to the interpretation of the results. All authors reviewed, revised, and approved the final version of the manuscript.

## Competing interests

The authors declare no competing interests. ⟦AUTHORS TO CONFIRM⟧

## Use of AI tools

⟦AUTHORS TO CONFIRM the AI statement⟧ AI-assisted tools were used for code development and for language editing. The authors designed the study, checked every result against the output files, and take responsibility for the content.

## Figure legends

![Figure 1](figures/figure1_design.png)

**Fig. 1** Labelling geometry of the two protocols. **A** Clip-based protocol: a 30 s window that starts at s (s = 0, 1, …, 89 s in a 240 s clip) is positive if the first STA/LTA onset $t_{on}$ lies within 150 s of its start (Eq. 2); the 100 s long-term window means that no onset occurs earlier. The onset position is illustrative. **B** Station-matched design: the positive window ends before the predicted P arrival $t_P$; negatives come from 20–70 min before the origin in the same segment, and pairs with another catalogue arrival or an STA/LTA trigger in the 10 min before the window end are removed (Eq. 3). **C** Positive windows at the four leads g; the shaded band marks the 10 s before $t_P$, the range within which the predicted arrival and the STA/LTA onset agree for 81% of the catalogue-matched clips. Script `scripts/fig_design.py`.

![Figure 2](figures/figure2_dataset.png)

**Fig. 2** Station-matched dataset (Kazakhstan/Kyrgyzstan). **A** Magnitude against epicentral distance for the 2,212 event–station pairs with a positive window, by split (527 training, 181 validation and 173 test events). **B** Events per month; the split is chronological by event group. **C** Pairs per station by split; KR.BAET (data from 9 July 2024) has no training positives. Data: `results/phase3b_event_table.csv`; script `scripts/fig_dataset.py`.

![Figure 3](figures/figure3_shortcut.png)

**Fig. 3** The station-amplitude shortcut in the clip-based protocol. **A** Window log₁₀ RMS by station and label in the 17 later clusters; the numbers above the boxes are the fraction of positive windows at each station. Boxes show quartiles and whiskers 1.5 times the interquartile range. **B** Fraction of positive windows against median window RMS by station, for the 17 later clusters (filled) and the 35 clusters of the second set (open). **C** ROC-AUC of station identity, window log-RMS and the TCN with raw and z-scored input, on all test windows (95% cluster-bootstrap intervals) and on station-balanced subsamples (mean and 2.5–97.5 percentile range over 200 draws). Data: `results/phase1e_window_meta.csv`, `results/phase1e_model_auc.csv`, `results/phase1e_t2_model_auc.csv`, `results/phase1e_station_balanced.csv`, `results/phase1e_t2_station_balanced.csv` and `results/phase1e_t2_station_rates.csv`; script `scripts/fig_shortcut.py`.

![Figure 4](figures/figure4_arrival_lead.png)

**Fig. 4** Class separation as a function of the lead before the predicted P arrival (Kazakhstan/Kyrgyzstan, station-matched test). ROC-AUC of three models (raw 120-sample TCN, gradient-boosted features, z-scored 3,000-sample TCN) against the lead g between the window end and the predicted first P arrival, with 95% group-bootstrap intervals (165 test groups, 46,890 windows, 522 positives). The grey band is the ±0.02 margin around 0.5. For g < 0 the window contains the arrival. Contamination extends to about 2–5 s; from g = 5 s all models are inside the margin. g = 10 s is the primary lead. Data: `results/phase3b_arrival_curve.csv`; script `scripts/fig1_arrival.py`.

![Figure 5](figures/figure5_auc_lead.png)

**Fig. 5** ROC-AUC against lead in four regions for M1, M2 (TCN) and M2 (gradient boosting), with 95% group-bootstrap intervals. Panels are A Kazakhstan/Kyrgyzstan (165 test groups), B Chile (96), C Anza (44) and D Turkey (82). The grey band is the ±0.02 margin. Placebo and permutation levels are not drawn; they are not columns of `results/multiregion_g_curve.csv`. Data: `results/multiregion_g_curve.csv`; script `scripts/fig2_auc_lead.py`.

![Figure 6](figures/figure6_transfer.png)

**Fig. 6** Paired difference in AUC from the best control (with 95% group-bootstrap interval) for zero-shot, leave-one-region-out and pooled transfer. The dotted line is the pre-specified minimum effect (0.03); the solid line is zero. Data: `results/multiregion_paired.csv`; script `scripts/fig3_transfer.py`.

![Figure 7](figures/figure7_stalta.png)

**Fig. 7** STA/LTA as a trigger on the 3,071 readable station-matched segments (Kazakhstan/Kyrgyzstan). **A** Trigger time minus predicted P arrival for the 1,024 detected pairs (2 s bins); the median is 4.4 s. **B** Fraction of pairs detected within [$t_P$ − 10 s, $t_P$ + 60 s] against epicentral distance, by magnitude class, with 95% Wilson intervals; bins with fewer than 20 pairs are omitted. **C** Fraction of pairs detected (bars) and false triggers per hour in the stretch 20–70 min before the origin (diamonds), by station. Data: `results/phase3b_stalta_pairs.csv`, `results/phase3b_stalta_by_station.csv` and `results/phase3b_stalta_by_distance.csv`; script `scripts/fig_stalta.py`.

## References

1.  Allen, R. M. & Melgar, D. Earthquake early warning: advances, scientific challenges, and societal needs. Annu. Rev. Earth Planet. Sci. 47, 361–388 (2019).

2.  Allen, R. V. Automatic earthquake recognition and timing from single traces. Bull. Seismol. Soc. Am. 68, 1521–1532 (1978).

3.  Trnkoczy, A. Understanding and parameter setting of STA/LTA trigger algorithm. In New Manual of Seismological Observatory Practice 2 (NMSOP-2) (GFZ German Research Centre for Geosciences, 2012).

4.  Mousavi, S. M., Ellsworth, W. L., Zhu, W., Chuang, L. Y. & Beroza, G. C. Earthquake Transformer: an attentive deep-learning model for simultaneous earthquake detection and phase picking. Nat. Commun. 11, 3952 (2020).

5.  Zhu, W. & Beroza, G. C. PhaseNet: a deep-neural-network-based seismic arrival-time picking method. Geophys. J. Int. 216, 261–273 (2019).

6.  Jordan, T. H. et al. Operational earthquake forecasting: state of knowledge and guidelines for utilization. Ann. Geophys. 54, 315–391 (2011).

7.  Geller, R. J. Earthquake prediction: a critical review. Geophys. J. Int. 131, 425–450 (1997).

8.  Mignan, A. & Broccardo, M. Neural network applications in earthquake prediction (1994–2019): meta-analytic and statistical insights on their limitations. Seismol. Res. Lett. 91, 2330–2342 (2020).

9.  Mousavi, S. M. & Beroza, G. C. Deep-learning seismology. Science 377, eabm4470 (2022).

10.  Geirhos, R. et al. Shortcut learning in deep neural networks. Nat. Mach. Intell. 2, 665–673 (2020).

11.  Mousavi, S. M., Zhu, W., Sheng, Y. & Beroza, G. C. CRED: a deep residual network of convolutional and recurrent units for earthquake signal detection. Sci. Rep. 9, 10267 (2019).

12.  Perol, T., Gharbi, M. & Denolle, M. Convolutional neural network for earthquake detection and location. Sci. Adv. 4, e1700578 (2018).

13.  Woollam, J. et al. SeisBench: a toolbox for machine learning in seismology. Seismol. Res. Lett. 93, 1695–1709 (2022).

14.  Münchmeyer, J., Bindi, D., Leser, U. & Tilmann, F. The transformer earthquake alerting model: a new versatile approach to earthquake early warning. Geophys. J. Int. 225, 646–656 (2021).

15.  Kennett, B. L. N. & Engdahl, E. R. Traveltimes for global earthquake location and phase identification. Geophys. J. Int. 105, 429–465 (1991).

16.  Crotwell, H. P., Owens, T. J. & Ritsema, J. The TauP Toolkit: flexible seismic travel-time and ray-path utilities. Seismol. Res. Lett. 70, 154–160 (1999).

17.  Beyreuther, M. et al. ObsPy: a Python toolbox for seismology. Seismol. Res. Lett. 81, 530–533 (2010).

18.  Bai, S., Kolter, J. Z. & Koltun, V. An empirical evaluation of generic convolutional and recurrent networks for sequence modeling. Preprint at https://arxiv.org/abs/1803.01271 (2018).

19.  He, K., Zhang, X., Ren, S. & Sun, J. Deep residual learning for image recognition. Proc. CVPR 770–778 (2016).

20.  Kingma, D. P. & Ba, J. Adam: a method for stochastic optimization. Proc. ICLR (2015).

21.  Friedman, J. H. Greedy function approximation: a gradient boosting machine. Ann. Stat. 29, 1189–1232 (2001).

22.  Hanley, J. A. & McNeil, B. J. The meaning and use of the area under a receiver operating characteristic (ROC) curve. Radiology 143, 29–36 (1982).

23.  Efron, B. & Tibshirani, R. J. An Introduction to the Bootstrap (Chapman & Hall, 1993).

24.  Field, C. A. & Welsh, A. H. Bootstrapping clustered data. J. R. Stat. Soc. B 69, 369–390 (2007).

25.  Youden, W. J. Index for rating diagnostic tests. Cancer 3, 32–35 (1950).

26.  Wilson, E. B. Probable inference, the law of succession, and statistical inference. J. Am. Stat. Assoc. 22, 209–212 (1927).

