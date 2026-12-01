"""Add formal definitions (Eqs. 1-17), Table 2 (model configurations), Table 9 (evidence summary)
and Figures 1-3 and 7 to manuscript/manuscript.md; renumber tables, figures and references.

Every number inserted here is read from a results file or from results/paper_derived_quantities.json."""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAN = ROOT / "manuscript" / "manuscript.md"
RES = ROOT / "results"

NEW_REFS = {
    "FRIEDMAN": "Friedman, J. H. Greedy function approximation: a gradient boosting machine. Ann. Stat. 29, 1189–1232 (2001).",
    "HANLEY": "Hanley, J. A. & McNeil, B. J. The meaning and use of the area under a receiver operating characteristic (ROC) curve. Radiology 143, 29–36 (1982).",
    "EFRON": "Efron, B. & Tibshirani, R. J. An Introduction to the Bootstrap (Chapman & Hall, 1993).",
    "FIELD": "Field, C. A. & Welsh, A. H. Bootstrapping clustered data. J. R. Stat. Soc. B 69, 369–390 (2007).",
    "YOUDEN": "Youden, W. J. Index for rating diagnostic tests. Cancer 3, 32–35 (1950).",
    "WILSON": "Wilson, E. B. Probable inference, the law of succession, and statistical inference. J. Am. Stat. Assoc. 22, 209–212 (1927).",
}


def sub(text: str, old: str, new: str) -> str:
    if old not in text:
        raise SystemExit(f"anchor not found: {old[:80]}")
    return text.replace(old, new, 1)


def renumber_tables_figures(body: str) -> str:
    table_map = {n: n + 1 for n in range(2, 8)}
    body = re.sub(r"\bTable (\d)\b", lambda m: f"Table {table_map.get(int(m.group(1)), int(m.group(1)))}", body)
    fig_map = {1: 4, 2: 5, 3: 6}
    body = re.sub(r"\b(Figure|Fig\.) (\d)\b", lambda m: f"{m.group(1)} {fig_map[int(m.group(2))]}", body)
    return body


def renumber_references(text: str) -> str:
    head, tail = text.split("## References", 1)
    ref_block, after = tail.split("## Figure legends", 1) if "## Figure legends" in tail else (tail, "")
    entries = re.findall(r"(?m)^(\d+)\.\s+(.*)$", ref_block)
    old = {int(n): body for n, body in entries}
    for key, body in NEW_REFS.items():
        old[key] = body
    order: list = []
    for block in re.findall(r"\\\[([0-9A-Z,\s]+)\\\]", head):
        for tok in re.findall(r"[0-9]+|[A-Z]+", block):
            key = int(tok) if tok.isdigit() else tok
            if key not in order:
                order.append(key)
    missing = [k for k in old if k not in order]
    if missing:
        raise SystemExit(f"uncited references: {missing}")
    new_num = {k: i + 1 for i, k in enumerate(order)}

    def repl(m: re.Match) -> str:
        toks = re.findall(r"[0-9]+|[A-Z]+", m.group(1))
        nums = sorted(new_num[int(t) if t.isdigit() else t] for t in toks)
        return "\\[" + ",".join(str(n) for n in nums) + "\\]"

    head = re.sub(r"\\\[([0-9A-Z,\s]+)\\\]", repl, head)
    refs = "\n\n".join(f"{i + 1}.  {old[k]}" for i, k in enumerate(order))
    out = head + "## References\n\n" + refs + "\n\n"
    if after:
        out += "## Figure legends" + after
    return out


def main() -> None:
    q = json.loads((RES / "paper_derived_quantities.json").read_text(encoding="utf-8"))
    params = f"{q['tcn_trainable_parameters']:,}"
    rf = q["tcn_receptive_field_samples"]
    rf120 = f"{q['input120_receptive_field_s']:.1f}"
    rf3000 = f"{q['input3000_receptive_field_s']:.2f}"
    step120 = f"{q['input120_sample_spacing_s']:.3f}"
    delta = f"{q['power_binormal_shift_auc055']:.3f}"
    nbins = q["spectral_band_bins_1_20hz"]
    dfreq = f"{q['spectral_resolution_hz']:.3f}"

    t = MAN.read_text(encoding="utf-8")
    body, legends = t.split("## Figure legends", 1)
    body = renumber_tables_figures(body)

    # Factual corrections against the code.
    body = sub(body,
               "STA/LTA compares the mean absolute amplitude in a short window with that in a long window",
               "STA/LTA compares the mean signal energy (squared amplitude) in a short window with that in a long window")
    body = sub(body,
               "A window is positive if the first STA/LTA onset of the clip falls inside the window or within 120 s after its start; otherwise it is negative. STA/LTA used the classic ratio of mean absolute amplitudes over 500 and 10,000 samples, with trigger on at 1.5 and off at 0.5 \\[2,3\\].",
               "A window is positive if the first STA/LTA onset of the clip falls inside the window or within 120 s after its end, that is, within 150 s of the window start; otherwise it is negative (Figure 1A). STA/LTA used the classic ratio of mean signal energy over 500 and 10,000 samples (5 s and 100 s), with trigger on at 1.5 and off at 0.5 \\[2,3\\].")
    body = sub(body, "symmetric padding, attention pooling, one binary head",
               "symmetric padding, a pointwise convolution followed by global average pooling, one two-class output")

    # Figure 1 and 2 citations in Data.
    body = sub(body, "We count clusters, not clips or windows, as independent units. A clip is not an earthquake.",
               "We count clusters, not clips or windows, as independent units. A clip is not an earthquake. Figure 1A shows how windows are cut and labelled in this protocol.")
    body = sub(body, "Positives are about 1.1% of test windows, between 1.04% and 1.22% at each station.",
               "Positives are about 1.1% of test windows, between 1.04% and 1.22% at each station. Figure 2 shows the magnitude–distance range of the pairs, the chronological split and the number of pairs per station.")

    # Eq. 3: station-matched windows.
    body = sub(body, "Supplementary Tables S3–S8 report the STA/LTA hit-rate bins, the multi-region controls, the transfer results, the strata with fewer than 20 positives, the detection scores at g = 0, and the arrival-lead curve.\n",
               "Supplementary Tables S3–S8 report the STA/LTA hit-rate bins, the multi-region controls, the transfer results, the strata with fewer than 20 positives, the detection scores at g = 0, and the arrival-lead curve.\n\n"
               "Formally, for an event with origin time $t_0$ and focal depth $h$, recorded at epicentral distance $\\Delta$, the predicted arrival is $t_P=t_0+\\tau(\\Delta,h)$, where $\\tau$ is the earliest iasp91 travel time among the direct P phases (p, P, Pn, Pg, Pdiff) computed with TauP \\[19,20\\]. With window length $T_w=30$ s, the positive window at lead $g$ and the same-segment negative windows are\n\n"
               "$$\nW^{+}_{g}=\\left[t_P-g-T_w,\\ t_P-g\\right),\\qquad W^{-}\\subset\\left[t_0-70\\ \\mathrm{min},\\ t_0-20\\ \\mathrm{min}\\right],\\qquad g\\in\\{0,10,30,60\\}\\ \\mathrm{s}. \\qquad (3)\n$$\n\n"
               "Because $W^{+}_{g}$ and $W^{-}$ are cut from the same trace, any property of the station, sensor or site is shared by both classes (Figure 1B, C).\n")

    # Eqs. 1-2: STA/LTA and clip label.
    body = sub(body, "Because the long window is 10,000 samples, no onset can occur before 99.99 s.",
               "Because the long window is 10,000 samples, no onset can occur before 99.99 s.\n\n"
               "For a trace $x[n]$ sampled at $f_s=100$ Hz, the characteristic function computed by ObsPy \\[18\\] is\n\n"
               "$$\nR[n]=\\frac{\\frac{1}{N_s}\\sum_{k=0}^{N_s-1}x^{2}[n-k]}{\\frac{1}{N_l}\\sum_{k=0}^{N_l-1}x^{2}[n-k]},\\qquad N_s=500,\\quad N_l=10^{4}, \\qquad (1)\n$$\n\n"
               "with $R[n]=0$ for $n<N_l-1$. The onset $t_{\\mathrm{on}}$ is the first time at which $R$ exceeds $\\theta_{\\mathrm{on}}=1.5$; the trigger is released when $R$ falls below $\\theta_{\\mathrm{off}}=0.5$. For a window that starts at $s$, the label is\n\n"
               "$$\ny(s)=\\mathbb{1}\\left[s\\le t_{\\mathrm{on}}\\le s+T_w+H\\right],\\qquad T_w=30\\ \\mathrm{s},\\quad H=120\\ \\mathrm{s}, \\qquad (2)\n$$\n\n"
               "and $y(s)=0$ in clips without an onset. Equation (2) depends on the waveform only through the timing of $R$. Any variable that changes the probability of a trigger, such as the background level in the denominator of Eq. (1), therefore changes the rate of positive labels at a station.\n\nThe remaining counts are as follows.")
    body = sub(body, "\n\nThe remaining counts are as follows. The training set", "\n\nThe training set")

    # Eqs. 4-7: classifier.
    body = sub(body, "In the clip-based protocol it was trained with Adam \\[17\\] at a learning rate of 1×10⁻³, batch size 64 and 15 epochs, without validation-based epoch selection.",
               "In the clip-based protocol it was trained with Adam \\[17\\] at a learning rate of 1×10⁻³, batch size 64 and 15 epochs, without validation-based epoch selection.\n\n"
               "Each residual block $b=1,2,3$, with dilation $d_b\\in\\{1,2,4\\}$, applies two dilated convolutions of kernel size $K=7$ with symmetric zero padding:\n\n"
               "$$\n(\\mathbf{w}*_{d}\\mathbf{h})[t]=\\sum_{i=0}^{K-1}\\mathbf{w}_{i}\\,\\mathbf{h}\\left[t+d\\left(i-\\tfrac{K-1}{2}\\right)\\right], \\qquad (4)\n$$\n\n"
               "$$\n\\mathbf{h}^{(b)}=\\mathrm{ReLU}\\left(\\mathrm{ReLU}\\left(\\mathbf{w}^{(b)}_{2}*_{d_b}\\mathrm{ReLU}\\left(\\mathbf{w}^{(b)}_{1}*_{d_b}\\mathbf{h}^{(b-1)}\\right)\\right)+\\mathbf{U}^{(b)}\\mathbf{h}^{(b-1)}\\right), \\qquad (5)\n$$\n\n"
               "where $\\mathbf{h}^{(0)}$ is the input, $\\mathbf{U}^{(b)}$ is a 1×1 convolution that matches the number of channels, and biases are omitted. The output head is\n\n"
               "$$\n\\mathbf{z}=\\frac{1}{T}\\sum_{t=1}^{T}\\mathrm{ReLU}\\left(\\mathbf{A}\\,\\mathbf{h}^{(3)}[t]+\\mathbf{a}\\right),\\qquad \\hat{p}=\\mathrm{softmax}\\left(\\mathbf{V}\\mathbf{z}+\\mathbf{c}\\right)_{1}, \\qquad (6)\n$$\n\n"
               "and the network is trained with the cross-entropy loss. Because the padding is symmetric, each sample of $\\mathbf{h}^{(3)}$ depends on earlier and later input samples within the receptive field\n\n"
               f"$$\nr=1+2(K-1)\\sum_{{b=1}}^{{3}}d_b={rf}\\ \\text{{samples}}. \\qquad (7)\n$$\n\n"
               f"This is about {rf120} s of the 120-sample input (sample spacing {step120} s) and {rf3000} s of the 3,000-sample input. The time average in Eq. (6) summarises these local responses over the whole window. The network has {params} trainable parameters (Table 2).")

    # Eqs. 8-10 and Table 2: training settings.
    body = sub(body, "the gradient-boosted model used one such draw per seed. The ratio was fixed",
               "the gradient-boosted model \\[FRIEDMAN\\] used one such draw per seed. The ratio was fixed")
    body = sub(body, "the mean and standard deviation of the five per-seed AUCs are given in the supplement.\n",
               "the mean and standard deviation of the five per-seed AUCs are given in the supplement.\n\n"
               "Per-window z-scoring (M3) maps an input $\\mathbf{x}=(x_1,\\dots,x_T)$ to\n\n"
               "$$\n\\tilde{x}_t=\\frac{x_t-\\bar{x}}{\\max(\\sigma_x,10^{-6})},\\qquad \\bar{x}=\\frac{1}{T}\\sum_{t=1}^{T}x_t,\\qquad \\sigma_x^{2}=\\frac{1}{T}\\sum_{t=1}^{T}(x_t-\\bar{x})^{2}. \\qquad (8)\n$$\n\n"
               "This removes the window's mean and scale, and with them the quantity used by the log-RMS control, $\\log\\mathrm{RMS}=\\log\\sqrt{T^{-1}\\sum_t x_t^{2}}$. "
               f"The spectral features of the gradient-boosted model are computed from the periodogram $P_k=|X_k|^{{2}}$ of the band-passed window over the set $\\mathcal{{B}}$ of $K_b={nbins}$ frequency bins between 1 and 20 Hz (resolution {dfreq} Hz):\n\n"
               "$$\nH=-\\frac{1}{\\ln K_b}\\sum_{k\\in\\mathcal{B}}p_k\\ln p_k,\\qquad p_k=\\frac{P_k}{\\sum_{j\\in\\mathcal{B}}P_j},\\qquad f_{\\mathrm{dom}}=\\arg\\max_{f_k\\in\\mathcal{B}}P_k,\\qquad E_{[f_1,f_2)}=\\sum_{f_1\\le f_k<f_2}p_k, \\qquad (9)\n$$\n\n"
               "where $H$ is the normalised spectral entropy, $f_{\\mathrm{dom}}$ the dominant frequency and $E$ the fraction of band power in 1–5, 5–10 and 10–20 Hz. The score of a configuration for window $i$ is the mean over the five seeds,\n\n"
               "$$\n\\bar{s}_i=\\frac{1}{5}\\sum_{m=0}^{4}s_i^{(m)}. \\qquad (10)\n$$\n\n"
               "| Model | Input | Normalisation | Classifier | Trainable parameters | Temporal context |\n"
               "|----|----|----|----|----|----|\n"
               f"| M1 (primary) | 30 s raw window interpolated to 120 samples | none | residual TCN, Eqs. (4)–(7) | {params} | {rf} samples (≈{rf120} s) per output, averaged over the window |\n"
               f"| M2 TCN | 30 s window, 1–20 Hz band-pass, 3,000 samples at 100 Hz | none | residual TCN | {params} | {rf} samples ({rf3000} s) per output, averaged over the window |\n"
               "| M2 gradient boosting | eight features, Eq. (9) | none | 200 trees, maximum depth 3, learning rate 0.1 | – | whole window |\n"
               f"| M3 | input of M1 or of the M2 TCN | per-window z-score, Eq. (8) | residual TCN | {params} | as M1 or the M2 TCN |\n"
               "| Controls | station one-hot, log-RMS, hour of day, day of week, maximum STA/LTA ratio | – | logistic regression | – | – |\n\n"
               "Table 2. Models of the station-matched evaluation. Every waveform model was trained with five seeds (0–4) at each lead g ∈ {0, 10, 30, 60} s. Parameter counts and receptive fields are computed from the model definition (results/paper_derived_quantities.json).\n")

    # Eqs. 11-13: evaluation.
    body = sub(body, "The same evaluation was applied in the three further regions (Methods, multi-region replication design).\n",
               "The same evaluation was applied in the three further regions (Methods, multi-region replication design).\n\n"
               "For $n_+$ positive and $n_-$ negative windows with scores $s$, the ROC-AUC is the Mann–Whitney probability \\[HANLEY\\]\n\n"
               "$$\n\\mathrm{AUC}=\\frac{1}{n_+n_-}\\sum_{i:\\,y_i=1}\\ \\sum_{j:\\,y_j=0}\\left(\\mathbb{1}[s_i>s_j]+\\tfrac{1}{2}\\mathbb{1}[s_i=s_j]\\right), \\qquad (11)\n$$\n\n"
               "the probability that a randomly chosen positive window scores above a randomly chosen negative one. It does not depend on the class prevalence or on a decision threshold, and 0.5 is chance. Windows of one cluster or event group are not independent, so intervals resample whole groups \\[EFRON,FIELD\\]. Each bootstrap draw $b=1,\\dots,B$ samples the $G$ test groups with replacement, keeps all windows of the chosen groups and recomputes the statistic; the 95% interval is formed by the 2.5th and 97.5th percentiles of the draws. A model and a control are compared on the same draws,\n\n"
               "$$\n\\Delta^{*}_{b}=\\mathrm{AUC}^{*}_{b}(\\mathrm{model})-\\mathrm{AUC}^{*}_{b}(\\mathrm{control}),\\qquad \\mathrm{CI}_{95}(\\Delta)=\\left[Q_{0.025}(\\Delta^{*}),\\ Q_{0.975}(\\Delta^{*})\\right], \\qquad (12)\n$$\n\n"
               "which keeps the correlation between the two scores on shared windows. $B=1{,}000$ throughout, except for the post hoc paired differences written by results/multiregion_posthoc_finish.py, which use $B=200$. The operating point reported with each model maximises Youden's index on validation scores \\[YOUDEN\\],\n\n"
               "$$\nJ(\\theta)=\\mathrm{TPR}(\\theta)+\\mathrm{TNR}(\\theta)-1,\\qquad \\theta^{*}=\\arg\\max_{\\theta}J(\\theta), \\qquad (13)\n$$\n\n"
               "searched over 101 quantiles of the validation scores. No AUC in this paper depends on $\\theta^{*}$.\n")

    # Eqs. 14-16: multi-region decision rule and power.
    body = sub(body, "leave-one-region-out with Kazakhstan/Kyrgyzstan as a fourth region, and a pooled region-balanced model.\n",
               "leave-one-region-out with Kazakhstan/Kyrgyzstan as a fourth region, and a pooled region-balanced model.\n\n"
               "A control passes if $|\\mathrm{AUC}_c-0.5|\\le0.02$. With $c^{*}$ the control with the highest AUC (the best control), a model meets the minimum-effect rule if\n\n"
               "$$\n\\Delta=\\mathrm{AUC}_{\\mathrm{model}}-\\mathrm{AUC}_{c^{*}}\\ge0.03\\qquad\\text{and}\\qquad Q_{0.025}(\\Delta^{*})>0. \\qquad (14)\n$$\n\n"
               "Power was computed by simulation on the realised test windows and groups of each region. Scores are drawn as $s_i\\sim\\mathcal{N}(\\delta y_i,1)$, an equal-variance binormal model for which\n\n"
               "$$\n\\mathrm{AUC}=\\Phi\\left(\\delta/\\sqrt{2}\\right)\\quad\\Longleftrightarrow\\quad\\delta=\\sqrt{2}\\,\\Phi^{-1}(\\mathrm{AUC}), \\qquad (15)\n$$\n\n"
               f"so $\\delta={delta}$ at AUC 0.55. Power is the fraction of simulations in which the lower end of the 95% group-bootstrap interval exceeds chance,\n\n"
               "$$\n\\pi(\\mathrm{AUC})=\\Pr\\left[Q_{0.025}\\left(\\mathrm{AUC}^{*}\\right)>0.5\\right], \\qquad (16)\n$$\n\n"
               "estimated from 200 simulations with 400 bootstrap draws each. The minimum detectable AUC is the smallest AUC with $\\pi\\ge0.80$, found by bisection between 0.55 and 0.90 with 100 simulations of 100 draws at each step.\n")

    # Figure 3 citations in clip results.
    body = sub(body, "The reason is in how the labels fall across stations (Table 4).",
               "The reason is in how the labels fall across stations (Table 4; Figure 3A, B).")
    body = sub(body, "On subsamples balanced across stations the score collapses (Table 5).",
               "On subsamples balanced across stations the score collapses (Table 5; Figure 3C).")

    # Eq. 17 and Figure 7: STA/LTA as a trigger.
    sta = (RES / "phase3b_stalta_by_station.csv").read_text(encoding="utf-8")
    assert "BTLS,73,0" in sta and "JNKS,686,25" in sta and "TARG,573,295" in sta
    body = sub(body, "This population differs from the 521 catalogue-matched clips of the clip protocol.",
               "This population differs from the 521 catalogue-matched clips of the clip protocol. For $N$ event–station pairs, the detection probability and the false-trigger rate are\n\n"
               "$$\n\\hat{p}_{\\mathrm{det}}=\\frac{1}{N}\\sum_{j=1}^{N}\\mathbb{1}\\left[\\exists\\,t_{\\mathrm{on}}\\in\\left[t_{P,j}-10\\ \\mathrm{s},\\ t_{P,j}+60\\ \\mathrm{s}\\right]\\right],\\qquad \\hat{\\lambda}=\\frac{\\sum_{j}n^{\\mathrm{trig}}_{j}}{N\\times50\\ \\mathrm{min}}, \\qquad (17)\n$$\n\n"
               "where $n^{\\mathrm{trig}}_{j}$ counts triggers in the 50 min from 70 to 20 min before origin $j$.\n\n"
               "Detection depends on magnitude, distance and station (Figure 7). For 3 ≤ M < 4 it fell from 0.571 at 50–100 km to 0.116 at 350–400 km, whereas for M ≥ 4 it stayed between 0.417 and 0.548 from 50 to 400 km (95% Wilson intervals \\[WILSON\\] in Figure 7B; results/phase3b_stalta_by_distance.csv). By station, the trigger detected 0 of 73 pairs at BTLS and 25 of 686 (3.6%) at JNKS, the two stations with the highest background in the clip data (Table 4), and 295 of 573 (51.5%) at TARG; false triggers ranged from 0.12 to 12.6 per hour (Figure 7C; results/phase3b_stalta_by_station.csv). The station ordering that set the positive rate in the clip protocol therefore also sets the sensitivity of the trigger, so any label defined by this detector inherits the noise level of the station.")

    # Table 9 in the Discussion.
    body = sub(body, "Within a station, the triggering clips are the quieter ones, which is what a ratio detector would produce.\n",
               "Within a station, the triggering clips are the quieter ones, which is what a ratio detector would produce. Table 9 summarises what each analysis tested and what it showed.\n\n"
               "| Analysis | Question | Result | Reading |\n"
               "|----|----|----|----|\n"
               "| Station-only control, clip protocol (Table 3) | Is the score reached without the waveform? | 0.954, against 0.967 for the TCN | The score encodes station identity |\n"
               "| Station-balanced subsample (Table 5) | Does the TCN keep its score within stations? | raw 0.563, z-scored 0.502 | The score collapses |\n"
               "| Station-matched primary test, M1 at g = 10 s (Table 6) | Do pre-arrival windows separate when station, hour and trace are matched? | 0.510 (0.502–0.519); station-only 0.510 | No predictive signal detected |\n"
               "| Lead curve at g = 0 s (Table 6; Figure 4) | Does the pipeline detect a signal that is present? | 0.570–0.620 | Positive control: arrival detection |\n"
               "| Replication in three regions (Table 8; Figure 5) | Does the result hold elsewhere? | No model met the minimum effect; power 0.370–0.425 at AUC 0.55 | Mixed or underpowered |\n"
               "| Same-file placebo, Chile and Anza | Is there structure within a file unrelated to the event? | 0.550 and 0.536 | Within-file trends are not controlled |\n"
               "| Pooled transfer (Figure 6) | Does a model trained on all regions beat its best control? | difference 0.001 (−0.006 to 0.010) | No transferable signal |\n"
               "| STA/LTA trigger (Figure 7) | Does the detector anticipate the arrival? | median 4.4 s after the predicted arrival; 33.3% detected; 6.13 false triggers per hour | Event trigger, not a forecast |\n\n"
               "Table 9. Summary of the analyses. AUC values are for the seed-averaged score with 95% group-bootstrap intervals where given.\n")

    legends_new = (
        "\n\n![Figure 1](figures/figure1_design.png)\n\n"
        "**Fig. 1** Labelling geometry of the two protocols. **A** Clip-based protocol: a 30 s window that starts at s (s = 0, 1, …, 89 s in a 240 s clip) is positive if the first STA/LTA onset $t_{on}$ lies within 150 s of its start (Eq. 2); the 100 s long-term window means that no onset occurs earlier. The onset position is illustrative. **B** Station-matched design: the positive window ends before the predicted P arrival $t_P$; negatives come from 20–70 min before the origin in the same segment, and pairs with another catalogue arrival or an STA/LTA trigger in the 10 min before the window end are removed (Eq. 3). **C** Positive windows at the four leads g; the shaded band marks the 10 s before $t_P$, the range within which the predicted arrival and the STA/LTA onset agree for 81% of the catalogue-matched clips. Script `scripts/fig_design.py`.\n\n"
        "![Figure 2](figures/figure2_dataset.png)\n\n"
        "**Fig. 2** Station-matched dataset (Kazakhstan/Kyrgyzstan). **A** Magnitude against epicentral distance for the 2,212 event–station pairs with a positive window, by split (527 training, 181 validation and 173 test events). **B** Events per month; the split is chronological by event group. **C** Pairs per station by split; KR.BAET (data from 9 July 2024) has no training positives. Data: `results/phase3b_event_table.csv`; script `scripts/fig_dataset.py`.\n\n"
        "![Figure 3](figures/figure3_shortcut.png)\n\n"
        "**Fig. 3** The station-amplitude shortcut in the clip-based protocol. **A** Window log₁₀ RMS by station and label in the 17 later clusters; the numbers above the boxes are the fraction of positive windows at each station. Boxes show quartiles and whiskers 1.5 times the interquartile range. **B** Fraction of positive windows against median window RMS by station, for the 17 later clusters (filled) and the 35 clusters of the second set (open). **C** ROC-AUC of station identity, window log-RMS and the TCN with raw and z-scored input, on all test windows (95% cluster-bootstrap intervals) and on station-balanced subsamples (mean and 2.5–97.5 percentile range over 200 draws). Data: `results/phase1e_window_meta.csv`, `results/phase1e_model_auc.csv`, `results/phase1e_t2_model_auc.csv`, `results/phase1e_station_balanced.csv`, `results/phase1e_t2_station_balanced.csv` and `results/phase1e_t2_station_rates.csv`; script `scripts/fig_shortcut.py`.\n\n"
        "![Figure 4](figures/figure4_arrival_lead.png)\n\n"
        "**Fig. 4** Class separation as a function of the lead before the predicted P arrival (Kazakhstan/Kyrgyzstan, station-matched test). ROC-AUC of three models (raw 120-sample TCN, gradient-boosted features, z-scored 3,000-sample TCN) against the lead g between the window end and the predicted first P arrival, with 95% group-bootstrap intervals (165 test groups, 46,890 windows, 522 positives). The grey band is the ±0.02 margin around 0.5. For g < 0 the window contains the arrival. Contamination extends to about 2–5 s; from g = 5 s all models are inside the margin. g = 10 s is the primary lead. Data: `results/phase3b_arrival_curve.csv`; script `scripts/fig1_arrival.py`.\n\n"
        "![Figure 5](figures/figure5_auc_lead.png)\n\n"
        "**Fig. 5** ROC-AUC against lead in four regions for M1, M2 (TCN) and M2 (gradient boosting), with 95% group-bootstrap intervals. Panels are A Kazakhstan/Kyrgyzstan (165 test groups), B Chile (96), C Anza (44) and D Turkey (82). The grey band is the ±0.02 margin. Placebo and permutation levels are not drawn; they are not columns of `results/multiregion_g_curve.csv`. Data: `results/multiregion_g_curve.csv`; script `scripts/fig2_auc_lead.py`.\n\n"
        "![Figure 6](figures/figure6_transfer.png)\n\n"
        "**Fig. 6** Paired difference in AUC from the best control (with 95% group-bootstrap interval) for zero-shot, leave-one-region-out and pooled transfer. The dotted line is the pre-specified minimum effect (0.03); the solid line is zero. Data: `results/multiregion_paired.csv`; script `scripts/fig3_transfer.py`.\n\n"
        "![Figure 7](figures/figure7_stalta.png)\n\n"
        "**Fig. 7** STA/LTA as a trigger on the 3,071 readable station-matched segments (Kazakhstan/Kyrgyzstan). **A** Trigger time minus predicted P arrival for the 1,024 detected pairs (2 s bins); the median is 4.4 s. **B** Fraction of pairs detected within [t_P − 10 s, t_P + 60 s] against epicentral distance, by magnitude class, with 95% Wilson intervals; bins with fewer than 20 pairs are omitted. **C** Fraction of pairs detected (bars) and false triggers per hour in the stretch 20–70 min before the origin (diamonds), by station. Data: `results/phase3b_stalta_pairs.csv`, `results/phase3b_stalta_by_station.csv` and `results/phase3b_stalta_by_distance.csv`; script `scripts/fig_stalta.py`.\n"
    )
    refs_part = legends.split("## References", 1)[1]
    text = body + "## Figure legends" + legends_new + "\n## References" + refs_part
    text = renumber_references(text)
    MAN.write_text(text, encoding="utf-8")
    print("manuscript strengthened")


if __name__ == "__main__":
    main()
