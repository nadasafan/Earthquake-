"""Apply section 6 and section 7 edits to manuscript/manuscript.md."""
from __future__ import annotations

import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAN = ROOT / "manuscript" / "manuscript.md"
INS = ROOT / "manuscript" / "_inserts"
LOG = []


def load(name: str) -> str:
    return (INS / name).read_text(encoding="utf-8").strip() + "\n"


def must_replace(text: str, old: str, new: str, label: str) -> str:
    if old not in text:
        raise SystemExit(f"MISSING ANCHOR: {label}")
    LOG.append(label)
    return text.replace(old, new, 1)


def main() -> None:
    text = MAN.read_text(encoding="utf-8")
    table6 = (ROOT / "manuscript" / "tables" / "table6.md").read_text(encoding="utf-8").strip()
    table7 = (ROOT / "manuscript" / "tables" / "table7.md").read_text(encoding="utf-8").strip()
    results = load("results_multi.md").replace("@@TABLE6@@", table6).replace("@@TABLE7@@", table7)

    abstract = load("abstract.md").strip()
    text = must_replace(
        text,
        text.split("## Abstract\n", 1)[1].split("\n## Introduction", 1)[0],
        "\n" + abstract + "\n",
        "6.1 replace abstract",
    )
    # The split replacement above may have eaten the heading newline. Repair if needed.
    if "## Abstract\n\n" not in text:
        text = text.replace("## Abstract\n", "## Abstract\n\n", 1)

    text = must_replace(
        text,
        "and we measure how performance depends on how long before the predicted P arrival the window ends.",
        "and we measure how performance depends on how long before the predicted P arrival the window ends. We finally repeat the station-matched design, under a separate pre-specified plan, in three further regions.",
        "7.1 append replication sentence",
    )
    text = must_replace(
        text,
        "This paper makes three contributions.",
        "This paper makes four contributions.",
        "6.6 four contributions",
    )
    old_list = """1.  A shortcut audit of the clip-based protocol. A station-identity model with no waveform input reproduces the TCN’s score on two test sets (17 and 35 independent time clusters, the second including a station absent from training).

2.  A station-matched evaluation from continuous IRIS data. Positives and negatives share station, hour and trace; positives are defined from an independent earthquake catalogue, not from a detector; test events are disjoint from, and later than, training events. The analysis plan was committed before any model was trained on these data, and its two amendments are disclosed.

3.  A characterisation of class separation as a function of the lead time before the predicted P arrival, which distinguishes anticipation of an event from detection of its arrival."""
    new_list = """1.  A shortcut audit of the clip-based protocol. A station-identity model with no waveform input reproduces the TCN's score on two test sets (17 and 35 independent time clusters, the second including a station absent from training).

2.  A station-matched evaluation from continuous IRIS data. Positives and negatives share station, hour and trace; positives are defined from an independent earthquake catalogue, not from a detector; test events are disjoint from, and later than, training events. The analysis plan was committed before any model was trained on these data, and its two amendments are disclosed.

3.  A characterisation of class separation as a function of the lead before the predicted P arrival, which separates detection of an arrival from anticipation of an event.

4.  A pre-specified replication in three further regions (Chile, Anza, Turkey), which is reported as underpowered and inconclusive."""
    text = must_replace(text, old_list, new_list, "6.6 contributions list")

    text = must_replace(
        text,
        "In the station-matched evaluation we added a placebo (positive times shifted by at least 15 min, away from catalogue events)",
        "In the station-matched evaluation we added a placebo (a window at least 15 min earlier than the g = 10 s positive, in the same segment, rejected when a catalogue arrival falls in the 10 min before the window or the 5 min after its end)",
        "3.4 placebo aligned to code",
    )
    text = must_replace(
        text,
        "With 165 test groups, a simulation shows that the design detects an AUC of 0.55 at a power of 0.98, and an AUC of 0.60 or higher at a power of 1.00.",
        "With 165 test groups, a simulation shows that the design detects an AUC of 0.55 at a power of 0.98, and an AUC of 0.60 or higher at a power of 1.00. The same evaluation was applied in the three further regions (Methods, multi-region replication design).",
        "7.2 evaluation sentence",
    )
    text = must_replace(
        text,
        "(the predicted arrival precedes the STA/LTA trigger by a median of 3.9 s, and 81% of triggers fall within 10 s of it)",
        "(on the 521 catalogue-matched clips, the predicted arrival precedes the STA/LTA trigger by a median of 3.9 s, and the absolute offset is within 10 s for 81% of those clips)",
        "3.1 population for the 3.9 s figure in Methods",
    )
    text = must_replace(
        text,
        "the predicted first arrival precedes the STA/LTA trigger by a median of 3.9 s, so early-arrival contamination does not explain the score.",
        "on the 521 catalogue-matched clips the predicted first arrival precedes the STA/LTA trigger by a median of 3.9 s (the absolute offset is within 10 s for 81% of those clips), so early-arrival contamination does not explain the score.",
        "3.1 population for the 3.9 s figure in Results",
    )
    confirm = "\\[Confirm from results/phase3b_results.md: handling of the 1.1% class imbalance, epochs, band-pass corners, tree-model settings.\\]"
    if confirm not in text:
        confirm = "[Confirm from results/phase3b_results.md: handling of the 1.1% class imbalance, epochs, band-pass corners, tree-model settings.]"
    text = must_replace(text, confirm, "\n\n" + load("training.md").strip(), "6.2 training settings")
    text = must_replace(
        text,
        "The plan set no minimum effect size. Our reading of the primary result therefore rests on comparing the model with the station-only control, a choice made after the results were known; we report it as such.",
        "The plan set no minimum effect size. Our reading of the primary result therefore rests on comparing the model with the station-only control, a choice made after the results were known; we report it as such.\n\n"
        + load("multiregion.md").strip()
        + "\n\n"
        + load("posthoc.md").strip(),
        "6.3 and 6.4 methods subsections",
    )
    text = must_replace(
        text,
        "Pairs can be removed for more than one reason, so the removals are reported per reason.",
        "Each pair is removed for one reason. The five removal counts and the 2,212 kept windows are a partition of the 3,746 candidates.",
        "3.2 table 1 note",
    )
    text = must_replace(
        text,
        "### STA/LTA as a trigger on the same events",
        results.strip()
        + "\n\n### STA/LTA as a trigger on the same events\n\n"
        + "On the station-matched readable segments, a hit is the first STA/LTA onset inside the window from 10 s before to 60 s after the predicted arrival. That window contains a hit for 1,024 of 3,071 segments. Among those hits the median lag after the predicted arrival is 4.4 s, and 83% of the hits fall after the predicted arrival. These figures are not the clip-protocol median of 3.9 s, which is the onset minus the predicted arrival on 521 catalogue-matched clips.",
        "6.5 replication subsection and 3.1 trigger population",
    )
    text = must_replace(
        text,
        "This separation is detection of the arrival, not anticipation of the event, and it belongs to the early-warning regime, not to forecasting.",
        "This separation is detection of the arrival, not anticipation of the event, and it belongs to the early-warning regime, not to forecasting.\n\n"
        + load("discussion_rep.md").strip(),
        "6.7 discussion paragraph",
    )
    text = must_replace(
        text,
        "and to one region.",
        "and to four regions, one of them conclusive.",
        "7.3 one region clause",
    )
    old_lim = "- **One region.** All data come from seven stations in Kazakhstan and Kyrgyzstan. We have no independent validation from another region, so the findings say nothing about generalisation beyond this area."
    new_lim = """- **Four regions, one conclusive.** Data come from seven stations in Kazakhstan and Kyrgyzstan and from three further regions in which the pre-specified replication was underpowered (power ≤ 0.43 at AUC 0.55; minimum detectable AUC 0.569–0.585). The findings say nothing about generalisation beyond these regions, magnitude ≥ 3, epicentral distance ≤ 400 km, 30 s windows and leads up to 60 s."""
    text = must_replace(text, old_lim, new_lim, "6.9 limitations bullet")
    text = must_replace(
        text,
        "- **Analysis plan.** The plan set no minimum effect size and was amended twice before training. Our reading of the primary result against the station-only control was made after the results were known.",
        "- **Analysis plan.** The plan set no minimum effect size and was amended twice before training. Our reading of the primary result against the station-only control was made after the results were known. The multi-region plan set a minimum effect (0.03) and was amended once, before any waveform was requested for the new regions.",
        "7.4 analysis-plan bullet",
    )
    extra_lim = """
- **Lossy retrieval.** HTTP 404 removed 38% (Chile) and 42% (Anza) of the requested pairs, and the STA/LTA screen removed 72% (Chile) and 41% (Anza) of readable pairs. Results apply to station–event pairs with available data and to events not preceded by a trigger in the 10 min before the window end.

- **Catalogue completeness.** ComCat is incomplete below magnitude 3 in Chile and Turkey, which weakens the exclusion of small events from the negatives.

- **Residual structure in the controls.** A placebo window from the same file separated the classes in Chile and Anza (AUC 0.550 and 0.536). Same-segment negatives control the station but not trends within a file. The baselines "minutes from segment start to window end" and "minutes from window end to origin" were not run for Chile or Anza.

- **Post hoc items.** The items listed in "Post hoc analyses" were added after the first scores were written; none changed a setting, threshold, window or model.

- **Sampling noise.** With 44 to 96 test groups per region, a label permutation scored 0.471 in Anza, so differences of about 0.03 cannot be resolved in a single region.
"""
    text = must_replace(
        text,
        "- **No multi-station or physical validation.** The classifier uses one station at a time and non-causal convolutions, and no physical mechanism was tested.",
        "- **No multi-station or physical validation.** The classifier uses one station at a time and non-causal convolutions, and no physical mechanism was tested."
        + extra_lim,
        "6.9 append six limitation bullets",
    )
    text = must_replace(
        text,
        "- commit an analysis plan, with a minimum effect size, before training.\n\nThe null result has limits.",
        "- commit an analysis plan, with a minimum effect size, before training.\n\n### Future work\n\n"
        + "⟦MISSING: the master has no three-question Future work list and does not contain a sentence on the seismic response of the medium, so questions 1 and 2 were not invented.⟧ "
        + "Third, whether the null result holds in other regions, at longer leads and with other sensor types, with test sets large enough for the effect size of interest: in the three regions studied here, the minimum detectable AUC at 80% power was 0.569–0.585.\n\nThe null result has limits.",
        "6.8 future-work sentence",
    )
    last_two = (
        "Models separated the classes only when the window contained the arrival, which is detection. "
        "Credible tests of pre-event classification need station-matched negatives, catalogue-defined labels, "
        "event-level splits, lead-time analysis and an analysis plan committed in advance; we release code and plans so that others can run them on other regions."
    )
    text = must_replace(text, last_two, load("conclusions_end.md").strip(), "6.10 conclusions ending")

    back = load("backmatter.md").strip()
    text = must_replace(
        text,
        text.split("## Code and data availability", 1)[1].split("## References", 1)[0],
        "\n\n" + back + "\n\n",
        "6.11 and 6.12 back matter and legends",
    )

    cite_map = {15: 19, 16: 18, 17: 20, 18: 15, 19: 16, 20: 17}

    def remap_bracket(match: re.Match) -> str:
        inner = match.group(1)
        nums = [int(x) for x in re.findall(r"\d+", inner)]
        mapped = [cite_map.get(n, n) for n in nums]
        return "\\[" + ",".join(str(n) for n in mapped) + "\\]"

    body, refs = text.split("## References", 1)
    body = re.sub(r"\\\[([0-9,\s]+)\\\]", remap_bracket, body)
    # Rebuild the reference list in first-appearance order for items 15–20.
    items = re.findall(r"(?m)^(\d+)\.\s+(.*(?:\n(?!\d+\.\s).*)*)", refs)
    by_num = {int(n): block.strip() for n, block in items}
    order = list(range(1, 15)) + [18, 19, 20, 16, 15, 17]
    new_refs = ["## References", ""]
    for i, old in enumerate(order, start=1):
        new_refs.append(f"{i}.  {by_num[old]}")
        new_refs.append("")
    text = body + "\n".join(new_refs).rstrip() + "\n"
    LOG.append("8.3 renumber references by first appearance")

    MAN.write_text(text, encoding="utf-8")
    (ROOT / "manuscript" / "CHANGELOG_vs_master.md").write_text(
        "# CHANGELOG versus MASTER_from_doc.md\n\n"
        + "\n".join(f"- {item}" for item in LOG)
        + "\n",
        encoding="utf-8",
    )
    print("\n".join(LOG))


if __name__ == "__main__":
    main()
