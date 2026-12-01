"""Build manuscript/manuscript.md from the converted master and section 6."""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MASTER = ROOT / "manuscript" / "MASTER_from_doc.md"
OUT = ROOT / "manuscript" / "manuscript.md"
TABLE6 = (ROOT / "manuscript" / "tables" / "table6.md").read_text(encoding="utf-8").strip()
TABLE7 = (ROOT / "manuscript" / "tables" / "table7.md").read_text(encoding="utf-8").strip()

TITLE = (
    "# Station amplitude confounds pre-onset seismic waveform classification: "
    "a shortcut audit and a station-matched evaluation in four regions"
)
AUTHOR = """
Nada Safan*, Gamal F. El-Hady & Hamdy M. Mousa

Computer Science Department, Faculty of Computers and Information, Menoufia University, Shebin Elkom 32511, Egypt. nada.safan0843@ci.menofia.edu.eg, gamal.farouk@ci.menofia.edu.eg, hamdimmm@hotmail.com

*Corresponding author: Nada Safan

*Keywords:* seismic waveform classification; shortcut learning; STA/LTA; station effects; evaluation design; earthquake forecasting
""".strip()

ABSTRACT = (
    "Deep-learning models are often reported to recognise seismic waveforms that precede earthquakes, "
    "but evaluation designs can let labelling artefacts stand in for precursors. We audited a residual "
    "dilated temporal convolutional network (TCN) that reached ROC-AUC 0.967 on 30 s windows preceding "
    "STA/LTA onsets in clips from Kazakhstan and Kyrgyzstan. A station-identity model with no waveform "
    "input scored 0.954, and window log-RMS alone 0.957; after per-window amplitude normalisation the TCN "
    "fell to 0.502–0.563 on station-balanced subsamples. We then built a station-matched test from continuous "
    "IRIS data: 2,212 windows before 881 EMSC events (M ≥ 3, ≤ 400 km) against 185,516 same-segment negatives, "
    "with event-disjoint chronological splits (165 test groups) and a pre-specified plan. The primary model "
    "reached AUC 0.510 (95% CI 0.502–0.519), equal to the station-only control (0.510). Classes separated only "
    "when windows ended at the predicted P arrival (AUC 0.57–0.62), which is detection, not anticipation. "
    "A pre-specified replication in Chile, Anza and Turkey was underpowered (power ≤ 0.43 at AUC 0.55) and "
    "inconclusive. We make no claim of forecasting, early warning or a physical precursor."
)

TRAINING = """
### Training settings

Every waveform model is the residual TCN described above (channels 16/32/64, kernel 7, dilations 1/2/4, symmetric padding, attention pooling, one binary head). Five seeds (0–4) were trained for every configuration. Training used Adam with a learning rate of 0.001 for at most 15 epochs; the kept epoch was the one with the highest validation ROC-AUC, and training stopped after three epochs without an improvement of 0.0001. The validation threshold of Youden's index was taken on validation scores and is reported only as an operating point. To handle the class imbalance (positives are 1.1% of test windows), each epoch used every training positive and an equally sized random draw of training negatives (balanced sampling); the gradient-boosted model used one such draw per seed. The ratio was fixed before any test score was computed and was not searched. M1 is the TCN on the raw 30 s window interpolated to 120 samples. M2 is the same TCN on the 100 Hz waveform after a 1–20 Hz band-pass (4th-order Butterworth, applied zero-phase by a forward–backward second-order-sections filter, `sosfiltfilt`, in results/phase3b_train.py) cut to 3,000 samples, and a gradient-boosted tree model on eight features (log RMS, kurtosis, spectral entropy, dominant frequency, band powers in 1–5, 5–10 and 10–20 Hz, and a 0.5 s / 5 s STA/LTA ratio) (scikit-learn GradientBoostingClassifier, 200 trees, learning rate 0.1, maximum depth 3, one balanced draw per seed). M3 is M1 or the M2 waveform network with per-window z-scoring of the input. Two implementation limits deviate from a literal reading of the plan and were fixed before test scores were used: the epoch of the 3,000-sample networks was selected on all validation positives and 2,000 validation negatives (seed 0), while reported test metrics use every test window; and placebo positives are windows at least 15 minutes earlier than the g = 10 s window, chosen on a 30 s grid up to 60 minutes earlier among times that do not contain a catalogue arrival, because the downloaded segment does not extend 15 minutes past it. Every AUC reported for a model is the AUC of the score averaged over the five seeds; the mean and standard deviation of the five per-seed AUCs are given in the supplement.
""".strip()

MULTI = """
### Multi-region replication design

We repeated the station-matched design in three further regions: Chile, Anza (southern California, network AZ) and Turkey. The multi-region plan was locked in commit 17d4052 and amended in commit 76685bb before any waveform for these regions was requested; the first waveform request was made on 28 November 2026 at 21:04:22 (UTC+02:00), after the amendment (commit time 21:03:19). Regions were chosen from catalogue pair counts and a rule of at least 30 test groups, before any model score from the new regions existed. The plan fixed the stratum (M ≥ 3, epicentral distance ≤ 400 km), the primary lead (g = 10 s), the models (M1 and M2), the controls, the ±0.02 margin and a minimum-effect rule: a model had to exceed its best control by at least 0.03 AUC, and the lower end of the paired group-bootstrap interval of that difference had to be above zero. The amendment declared Turkey underpowered (expected power 0.45 at AUC 0.55). After the first request, no setting, threshold, window, stratum or model was changed. Event catalogues were USGS ComCat ⟦CHECK: provenance.md does not name the catalogue; analysis_plan_multiregion.md names USGS ComCat and does not name AFAD or CSN⟧; waveforms came from the IRIS data-selection service (networks KC, KR and QZ, and C1, AZ and KO). Pairs were screened exactly as for Kazakhstan/Kyrgyzstan: pairs with a catalogue arrival or an STA/LTA trigger in the 10 min before the window end were removed. Controls were station one-hot, log-RMS, hour of day, day of week, a placebo window taken earlier in the same file, and a label permutation. Realised power at AUC 0.55 was computed by simulation with the test-group counts of each region. Three transfer settings were evaluated: zero-shot (the Kazakhstan/Kyrgyzstan configuration refitted, because the archived run stored scores only; the refit reproduces M1 AUC 0.510 (0.502–0.519) and the M2 point AUCs 0.499 and 0.504), leave-one-region-out with Kazakhstan/Kyrgyzstan as a fourth region, and a pooled region-balanced model.
""".strip()

POSTHOC = """
### Post hoc analyses

The following items were added on 30 November 2026, after the primary scores had been written and without changing any setting, threshold, window or model: paired differences for zero-shot, leave-one-region-out and pooled transfer; the Kazakhstan/Kyrgyzstan M2 refit check against the archived AUC; the minimum detectable AUC at power 0.80; a placebo diagnostic comparing lead and amplitude on shared files; reporting of the hour-of-day and day-of-week controls with intervals; harmonisation of the funnel table across regions; and the correction of the outcome sentence from a two-region "no evidence" reading to the pre-declared category "mixed or underpowered", because no region met the minimum-effect rule against its best control and every region had realised power at AUC 0.55 of at most 0.425. In the Kazakhstan/Kyrgyzstan analysis, the choice to compare the primary model with the station-only control, rather than with a pre-specified effect size, was also made after the results were known (see "Pre-specified analysis plan and amendments").
""".strip()

REPLICATION = f"""
### Pre-specified replication in three further regions

**Data funnel.** The funnel was lossy (Table 6). In Chile 3,401 candidate pairs were requested, 1,304 returned HTTP 404 (38.3%) and 2,094 were readable; the STA/LTA screen removed 1,500 of these (72%), leaving 590 windows in 96 test groups. In Anza 1,542 pairs gave 653 HTTP 404 (42.3%), 887 readable pairs and 367 removed by the screen (41%), leaving 517 windows in 44 test groups. In Turkey 920 pairs gave 113 HTTP 404, 650 readable pairs and 28 removed, leaving 622 windows in 82 test groups. Other exclusions, from results/multiregion_loss_counts.csv, are unreadable files or a sampling rate other than 100 Hz (Chile 3, Anza 2, Turkey 157) and readable files whose g = 10 s window fell outside the file (Chile 4, Anza 3, Turkey 0). With those counts, requested pairs equal HTTP 404 plus unreadable files plus readable pairs, and readable pairs equal the STA/LTA drop plus windows outside the file plus kept windows. The screen removes pairs with a trigger in the 10 min before the window end, so the results apply to events not preceded by such a trigger.

{TABLE6}

Table 6. Multi-region data funnel at g = 10 s. Each pair is counted once. Readable means one unmasked trace at 100 Hz. Intervals are not applicable; counts are pairs or, in the last two columns, kept windows and test groups. Data: `results/paper_multiregion/table_A_funnel.csv` and `results/multiregion_loss_counts.csv`.

**Within-region results at g = 10 s.** No model in any region met the minimum-effect rule against its best control (Table 7). In Chile, M1 scored AUC 0.531 (95% CI 0.493–0.570); its difference from the best control, log-RMS, was 0.014 (−0.012 to 0.040). At g = 30 s the difference from log-RMS was 0.023 (0.002–0.047) and at g = 60 s 0.017 (−0.001 to 0.043): at g = 30 s the lower bound was above zero, but the difference was below the 0.03 minimum effect. Two comparisons exceeded the numerical minimum-effect thresholds against a control that was not the best control, namely Chile M2 (TCN) against the label permutation at g = 10 s (0.036; 0.001–0.070) and Chile M1 against the station one-hot control at g = 60 s (0.036; 0.000–0.074); because the claim rule requires the best control, neither meets the pre-declared claim. Realised power at AUC 0.55 was 0.420 in Chile, 0.370 in Anza and 0.425 in Turkey, and the minimum AUC detectable with power 0.80 was 0.579, 0.585 and 0.569. The pre-declared outcome category is therefore "mixed or underpowered": the within-region results are inconclusive and are not evidence of absence.

{TABLE7}

Table 7. Within-region ROC-AUC at g = 10 s for the score averaged over five seeds, with the 95% group-bootstrap interval, and the paired difference from the best control. The minimum-effect rule requires a difference of at least 0.03 whose interval lies above zero. Data: `results/multiregion_primary_table.csv` and `results/multiregion_paired.csv`.

**Placebo and calendar controls.** Placebo windows taken earlier in the same downloaded files scored AUC 0.550 (0.523–0.580) in Chile and 0.536 (0.501–0.566) in Anza, both outside the ±0.02 margin, and 0.506 (0.493–0.522) in Turkey, inside it. The median distance of the placebo before the g = 10 s positive was 44.5 min (Chile) and 44.0 min (Anza). A placebo that separates the classes shows that a model can use structure that is shared within a file and unrelated to the earthquake; we did not test the cause directly. Six controls were outside the ±0.02 margin at g = 10 s: Chile placebo (0.550), Anza station one-hot (0.527), Anza day of week (0.466), Anza placebo (0.536), Anza label permutation (0.471) and Turkey hour of day (0.477). A label permutation that scores 0.471 in Anza shows that, with 44 test groups, sampling noise of this size occurs by construction. The exploratory baselines "minutes from segment start to window end" and "minutes from window end to origin" were not run for Chile or Anza.

**Detection at arrival.** At g = 0 the lower bound of the AUC interval was above 0.5 for 11 of the 12 model–region combinations; the exception was Turkey M1 (0.515; 0.481–0.552). The gradient-boosted model scored 0.740 (0.671–0.807) in Chile, 0.824 (0.754–0.889) in Anza, 0.617 (0.566–0.669) in Turkey and 0.620 (0.591–0.650) in Kazakhstan/Kyrgyzstan. This separation shows that the pipeline finds an arrival-time signal when the window can contain the arrival; it is not anticipation at longer leads. Figure 1 shows the Kazakhstan/Kyrgyzstan arrival-lead curve and Figure 2 the AUC against lead in the four regions.

**Transfer.** Zero-shot transfer used a refit of the Kazakhstan/Kyrgyzstan configuration (the archived run stored scores only). In Chile the zero-shot M1 scored 0.542 (0.513–0.574); its difference from the best control was 0.026 (−0.004 to 0.061), below the minimum effect. Leave-one-region-out scored 0.532 (0.522–0.541) in Chile, with a difference from the best control of 0.007 (−0.003 to 0.019). Anza leave-one-region-out M1 scored 0.477, and its difference from the best control was −0.054 (−0.082 to −0.026) (results/paper_multiregion/table_D_transfer.csv). The pooled M1 scored 0.513 (0.505–0.520) with a paired difference from the best control, log-RMS, of 0.001 (−0.006 to 0.010), consistent with station or noise-level structure (Figure 3).
""".strip()

DISCUSSION_ADD = (
    "The replication in Chile, Anza and Turkey neither extended nor overturned the result in Central Asia. "
    "No region met the pre-specified minimum-effect rule, but every region was underpowered for an AUC of 0.55 "
    "(power at most 0.425), so the within-region results are inconclusive. Two features weaken any positive reading. "
    "In Chile and Anza a placebo taken about 44 min earlier in the same files separated the classes (AUC 0.550 and 0.536), "
    "so some of the separation at g = 10 s is likely to reflect structure within a file and not the earthquake; the "
    "same-segment design controls the station but not trends within a file. In Chile, the differences from the log-RMS "
    "control (0.014 at g = 10 s, 0.023 at 30 s, 0.017 at 60 s) are small and are not resolved by this design; they should "
    "be tested with more events and with controls for within-file trends before any interpretation. In Anza, the "
    "leave-one-region-out M1 scored below its best control. The minimum detectable AUC in the three regions (0.569–0.585) "
    "lies well above the values seen in Kazakhstan/Kyrgyzstan (at most 0.52 at g ≥ 10 s), so these test sets could not "
    "have confirmed or excluded an effect of that size."
)

LIMITATIONS = """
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
""".strip()

CONCLUSIONS_TAIL = (
    "A pre-specified replication in Chile, Anza and Turkey was underpowered (power at most 0.425 at AUC 0.55) and "
    "inconclusive: no region met the minimum-effect rule, and a placebo from the same files separated the classes in "
    "Chile and Anza. We therefore find no evidence of a pre-onset waveform signal beyond station and noise level in "
    "Kazakhstan and Kyrgyzstan, and cannot decide the question in the three further regions. Absence of evidence in "
    "these models is not evidence of absence in nature. We make no claim of earthquake forecasting, early warning or "
    "a physical precursor. Credible tests of pre-event classification need station-matched negatives, catalogue-defined "
    "labels, event-level splits, lead-time analysis and an analysis plan committed in advance; we release code and plans "
    "so that others can run them on other regions."
)

BACK = """
## Data and code availability

**Data availability.** Waveforms are public from the IRIS Data Management Center (networks KC, KR and QZ, and C1, AZ and KO) through the data-selection service. Event catalogues are public from EMSC and USGS ComCat ⟦CHECK: provenance.md does not name a national catalogue beyond this⟧. Derived window tables, the cluster table (Supplementary Table S1) and the event table (Supplementary Table S2) are in the Zenodo archive. Raw waveforms are not redistributed; the archive contains a fetch script and a manifest of request parameters and checksums.

**Code availability.** The code, the analysis plans (commits ecdfb4d, e4b5cf5, 17d4052 and 76685bb), the results manifest and the notebook that regenerates every table and figure are deposited at Zenodo: ⟦DOI to be inserted after the release; leave this marker until I give you the DOI⟧. Source repository: ⟦URL: git remote -v returned no remote⟧. Release tag: manuscript-v3-supervisor.

## Acknowledgements

Waveform data were obtained from the IRIS Data Management Center and the network operators of networks KC, KR, QZ, C1, AZ and KO. ⟦AUTHOR TO CONFIRM: the original manuscript thanks the host institution’s high-performance computing facility; keep that sentence only if it applies to this work.⟧

## Funding

This research received no external funding.

## Author contributions

⟦AUTHORS TO CONFIRM roles⟧ Draft from the original manuscript, with placeholders replaced by names and with "supplied the seismic dataset" removed: Nada Safan conceived the research idea, designed the study, developed and implemented the proposed framework, conducted all numerical experiments, analyzed the results, and prepared the original manuscript draft. Gamal F. El-Hady contributed to the research methodology, provided technical guidance, and reviewed the experimental analysis. Hamdy M. Mousa provided domain expertise in seismology and contributed to the interpretation of the results. All authors reviewed, revised, and approved the final version of the manuscript.

## Competing interests

The authors declare no competing interests. ⟦AUTHORS TO CONFIRM⟧

## Use of AI tools

⟦AUTHORS TO CONFIRM the AI statement⟧ AI-assisted tools were used for code development and for language editing. The authors designed the study, checked every result against the output files, and take responsibility for the content.

## Figure legends

![Figure 1](figures/figure1_arrival_lead.png)

**Fig. 1** Class separation as a function of the lead before the predicted P arrival (Kazakhstan/Kyrgyzstan, station-matched test). ROC-AUC of three models (raw 120-sample TCN, gradient-boosted features, z-scored 3,000-sample TCN) against the lead g between the window end and the predicted first P arrival, with 95% group-bootstrap intervals (165 test groups, 46,890 windows, 522 positives). The grey band is the ±0.02 margin around 0.5. For g < 0 the window contains the arrival. Contamination extends to about 2–5 s; from g = 5 s all models are inside the margin. g = 10 s is the primary lead. Data: `results/phase3b_arrival_curve.csv`; script `scripts/fig1_arrival.py`.

![Figure 2](figures/figure2_auc_lead.png)

**Fig. 2** ROC-AUC against lead in four regions for M1, M2 (TCN) and M2 (gradient boosting), with 95% group-bootstrap intervals. Panels are A Kazakhstan/Kyrgyzstan (165 test groups), B Chile (96), C Anza (44) and D Turkey (82). The grey band is the ±0.02 margin. Placebo and permutation levels are not drawn; they are not columns of `results/multiregion_g_curve.csv`. Data: `results/multiregion_g_curve.csv`; script `scripts/fig2_auc_lead.py`.

![Figure 3](figures/figure3_transfer.png)

**Fig. 3** Paired difference in AUC from the best control (with 95% group-bootstrap interval) for zero-shot, leave-one-region-out and pooled transfer. The dotted line is the pre-specified minimum effect (0.03); the solid line is zero. Data: `results/multiregion_paired.csv`; script `scripts/fig3_transfer.py`.
""".strip()


def must_replace(text: str, old: str, new: str, label: str) -> str:
    if old not in text:
        raise SystemExit(f"MISSING BLOCK: {label}")
    return text.replace(old, new, 1)


def renumber_citations(body: str) -> str:
    mapping = {15: 19, 16: 18, 17: 20, 18: 15, 19: 16, 20: 17}

    def repl(match: re.Match) -> str:
        nums = [int(part) for part in match.group(1).split(",")]
        return "\\[" + ",".join(str(mapping.get(n, n)) for n in nums) + "\\]"

    return re.sub(r"\\\[(\d+(?:\s*,\s*\d+)*)\\\]", repl, body)


def reorder_references(refs: str) -> str:
    entries = re.findall(r"(?m)^(\d+)\.\s+(.*(?:\n(?!\d+\.).*)*)", refs)
    by_num = {int(n): body.strip() for n, body in entries}
    order = list(range(1, 15)) + [18, 19, 20, 16, 15, 17]
    lines = ["## References", ""]
    for new_n, old_n in enumerate(order, start=1):
        lines.append(f"{new_n}.  {by_num[old_n]}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def main() -> None:
    text = MASTER.read_text(encoding="utf-8")
    text = must_replace(
        text,
        text.split("## Abstract")[0],
        TITLE + "\n\n" + AUTHOR + "\n\n",
        "header",
    )
    abstract_old = text.split("## Abstract\n\n", 1)[1].split("\n\n## Introduction", 1)[0]
    text = must_replace(text, abstract_old, ABSTRACT, "abstract")
    text = must_replace(
        text,
        "and we measure how performance depends on how long before the predicted P arrival the window ends.",
        "and we measure how performance depends on how long before the predicted P arrival the window ends. We finally repeat the station-matched design, under a separate pre-specified plan, in three further regions.",
        "intro-append",
    )
    text = must_replace(text, "This paper makes three contributions.", "This paper makes four contributions.", "four")
    text = must_replace(
        text,
        "3.  A characterisation of class separation as a function of the lead time before the predicted P arrival, which distinguishes anticipation of an event from detection of its arrival.\n\nWe do not claim earthquake forecasting, early warning, or the identification of a physical precursor.",
        "3.  A characterisation of class separation as a function of the lead before the predicted P arrival, which separates detection of an arrival from anticipation of an event.\n\n4.  A pre-specified replication in three further regions (Chile, Anza (southern California, network AZ), Turkey), which is reported as underpowered and inconclusive.\n\nWe do not claim earthquake forecasting, early warning, or the identification of a physical precursor.",
        "contributions",
    )
    text = must_replace(
        text,
        "Table 1. Construction of the station-matched dataset. Pairs can be removed for more than one reason, so the removals are reported per reason.",
        "Table 1. Construction of the station-matched dataset. Removals are sequential and each pair is counted once: 3,746 candidates, 254 removed for another catalogue arrival, then 824, 338, 81 and 37 removed for one reason each (results/phase3b_catalogue_excluded.csv, results/phase3b_pair_losses.csv). The subtraction equals 2,212 positive windows.",
        "table1-note",
    )
    text = must_replace(
        text,
        "In the station-matched evaluation we added a placebo (positive times shifted by at least 15 min, away from catalogue events) and a label permutation by group.",
        "In the station-matched evaluation we added a placebo (a window at least 15 min earlier than the g = 10 s positive, on a 30 s grid up to 60 min earlier, skipping any window that contains a catalogue arrival; the segment does not extend 15 min past that positive) and a label permutation by group.",
        "placebo",
    )
    text = must_replace(
        text,
        "Early stopping and all model choices used validation groups only; the test groups were scored once per configuration. \\[Confirm from results/phase3b_results.md: handling of the 1.1% class imbalance, epochs, band-pass corners, tree-model settings.\\]",
        "Early stopping and all model choices used validation groups only; the test groups were scored once per configuration.\n\n" + TRAINING,
        "training",
    )
    text = must_replace(
        text,
        "With 165 test groups, a simulation shows that the design detects an AUC of 0.55 at a power of 0.98, and an AUC of 0.60 or higher at a power of 1.00.",
        "With 165 test groups, a simulation shows that the design detects an AUC of 0.55 at a power of 0.98, and an AUC of 0.60 or higher at a power of 1.00. The same evaluation was applied in the three further regions (Methods, multi-region replication design).",
        "evaluation",
    )
    text = must_replace(
        text,
        "(the predicted arrival precedes the STA/LTA trigger by a median of 3.9 s, and 81% of triggers fall within 10 s of it)",
        "(on the 521 catalogue-matched clips, the predicted arrival precedes the STA/LTA trigger by a median of 3.9 s, and the absolute offset is within 10 s for 81% of those clips)",
        "delay-population",
    )
    text = must_replace(
        text,
        "### Implementation",
        MULTI + "\n\n" + POSTHOC + "\n\n### Implementation",
        "methods-insert",
    )
    text = must_replace(
        text,
        "### STA/LTA as a trigger on the same events\n\n## Discussion",
        REPLICATION
        + "\n\n### STA/LTA as a trigger on the same events\n\n"
        + "On the 3,071 readable station-matched segments, an STA/LTA hit inside the window from 10 s before to 60 s after the predicted arrival has a median delay of 4.4 s after that arrival, and 83% of those hits fall after the predicted arrival (results/phase3b_stalta_summary.json). That population is not the clip-protocol set named above.\n\n## Discussion",
        "results-insert",
    )
    text = must_replace(
        text,
        "This separation is detection of the arrival, not anticipation of the event, and it belongs to the early-warning regime, not to forecasting.",
        "This separation is detection of the arrival, not anticipation of the event, and it belongs to the early-warning regime, not to forecasting.\n\n" + DISCUSSION_ADD,
        "discussion-add",
    )
    text = must_replace(
        text,
        "For future work on pre-event classification we suggest six checks before any claim of forecasting or precursors:",
        "### Future work\n\nFor future work on pre-event classification we suggest six checks before any claim of forecasting or precursors:",
        "future-heading",
    )
    text = must_replace(
        text,
        "- commit an analysis plan, with a minimum effect size, before training.\n\nThe null result has limits.",
        "- commit an analysis plan, with a minimum effect size, before training.\n\n"
        "Third, whether the null result holds in other regions, at longer leads and with other sensor types, with test sets large enough for the effect size of interest: in the three regions studied here, the minimum detectable AUC at 80% power was 0.569–0.585.\n\n"
        "The null result has limits.",
        "future-third",
    )
    text = must_replace(
        text,
        "and to one region.",
        "and to four regions, one of them conclusive.",
        "four-regions",
    )
    lim_old = text.split("## Limitations\n\n", 1)[1].split("\n\n## Conclusions", 1)[0]
    text = must_replace(text, lim_old, LIMITATIONS, "limitations")
    text = must_replace(
        text,
        "We therefore find no evidence of a pre-onset waveform signal beyond station and noise level in this region and magnitude range, and we do not claim earthquake forecasting or a physical precursor. Models separated the classes only when the window contained the arrival, which is detection. Credible tests of pre-event classification need station-matched negatives, catalogue-defined labels, event-level splits, lead-time analysis and an analysis plan committed in advance; we release code and plans so that others can run them on other regions.",
        CONCLUSIONS_TAIL,
        "conclusions",
    )
    body, refs = text.split("## Code and data availability", 1)
    refs = "## Code and data availability" + refs
    ref_part = refs.split("## References", 1)[1]
    body = renumber_citations(body)
    # The code-availability section is replaced, so citations inside it are none.
    new_refs = reorder_references("## References" + ref_part.split("## ")[0] if False else "## References\n" + ref_part)
    # ref_part includes everything after ## References. Drop anything after the last reference if present.
    OUT.write_text(body.rstrip() + "\n\n" + BACK + "\n\n" + new_refs, encoding="utf-8")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
