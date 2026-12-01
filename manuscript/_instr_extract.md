<timestamp>Monday, Nov 30, 2026, 9:18 PM (UTC+2)</timestamp>
<user_query>
# CURSOR_MANUSCRIPT_FINAL_v1 — build the complete revised manuscript for supervisor reading on 2 December 2026

Repository: the same repo as v9/v10. Work on a new branch `manuscript-v3`.
Deadline for this task: finished and committed by **Tuesday 1 December 2026, 18:00 Cairo time**. Supervisors read the full paper on Wednesday 2 December. Journal deadline is 8 December and will not be extended.

This file is a complete, self-contained instruction. Read all of it before you touch any file. Do not skip the STOP rules.

---

## 0. What this task is, and what it is not

**It is:** assembling one complete, internally consistent manuscript (Word + PDF) from (a) the master text written in the Claude Doc, (b) the multi-region section already produced in `results/paper_multiregion/`, and (c) the result files in `results/`. You insert the text I supply verbatim in section 6, fix the listed defects, verify every number against its source, and deliver an audit trail.

**It is not:** new science. You run **no training, no new scoring, no new model, no new threshold, no new window, no new stratum, no new seed.** The only code you may write is for tables, figures, number checks, formatting and document building. If something seems to need a new analysis, do not run it: write it in `manuscript/OPEN_ITEMS.md` and continue.

## 1. Non-negotiable rules (read twice)

1. **No invented numbers.** Every numeral in the manuscript (except years, citation numbers, section numbers, and counts of items in a list) must trace to a row in `results/paper_number_manifest.csv`, `results/paper_multiregion/numbers_used.csv`, or a `results/*.csv|md|json` file. If it does not, write `⟦MISSING: <what>⟧` in the text and list it in `OPEN_ITEMS.md`. Never fill a gap from memory, from this file, or by arithmetic of your own.
2. **My verbatim text (section 6) contains numbers I copied by hand from files you can read.** Treat them as claims to verify, not as truth. If a number in my text differs from the source file: **do not silently fix it**. Keep my number, add the marker `⟦CHECK: text says X, source says Y (file, row)⟧`, and list it in `OPEN_ITEMS.md`. I decide.
3. **Wording lint.** The words *predict, prediction, predictive, forecast, forecasting, early warning, precursor, anticipate, anticipation* may appear **only** (a) in the Introduction when defining the four problems, (b) in explicit negations ("we do not claim…", "not anticipation"), (c) in the description of what other studies claim, (d) in the title of cited references. Every other occurrence is a failure. Also banned anywhere: *novel, state-of-the-art, outperforms, demonstrates that, proves, breakthrough, significant* (unless it refers to a named statistical test with its p-value), *robust* (unless a robustness check is named), *no signal exists*, *generalises/generalizes* (except in a negation). Produce `manuscript/lint_report.md` listing every occurrence of these words with 80 characters of context and pass/fail.
4. **No claim of novelty, no claim of generalisation beyond the tested setting, no claim that a null result proves absence.** Where my text says "absence of evidence in these models is not evidence of absence in nature", keep it.
5. Keep the **outcome category** for the multi-region replication exactly as: **"mixed or underpowered"**. Never write "no evidence in two regions" or "replicated null".
6. Never delete a limitation, a post hoc disclosure, or a power statement to make the text shorter. If you must cut words, cut descriptive prose, not caveats.
7. One canonical source after this task: `manuscript/manuscript.md`. The Claude Doc is frozen as an archive. All later edits (after supervisor comments) are made in `manuscript.md` and rebuilt with the script from section 9.

## 2. Inputs (locate them; report any that are missing before you start)

Run `git ls-files | grep -E "paper_multiregion|phase3b|multiregion|number_manifest|analysis_plan"` and print the list at the top of `manuscript/BUILD_LOG.md`.

| Input | Expected location | Use |
| --- | --- | --- |
| Master text (exported from the Claude Doc as Markdown) | `manuscript/MASTER_from_doc.md` — **I will place this file; if it is absent, STOP and tell me** | base text of the whole paper |
| Original submitted manuscript | `SEEPS.docx` (root or `manuscript/`) | author block, affiliations, acknowledgements wording, original reference list entries |
| Multi-region section, tables, figures | `results/paper_multiregion/` (`section_multiregion.md/.tex/.pdf`, `table_A..E`, `figure1..3`, `numbers_used.csv`) | multi-region results |
| Phase 3b result summary | `results/phase3b_results.md` | training settings, KZ results |
| Arrival-lead curve | `results/phase3b_arrival_curve.csv` | Figure 1 |
| Number manifest | `results/paper_number_manifest.csv` | number audit |
| Plans | `results/analysis_plan.md`, `results/analysis_plan_multiregion.md` | design statements, commit hashes |
| Provenance | `results/multiregion_provenance.md` | networks, catalogues, dates, funnel |
| Multi-region tables | `results/multiregion_*.csv` | verification |

**The attached `SEEPS.docx` in the project is the ORIGINAL submitted paper** (SEEPS, accuracy 0.954, EWC, RL, causal module). Do not carry any of its results, claims, figures or tables into the new manuscript. Use it only for the items in the table above.

## 3. Final structure of the manuscript

Keep the order of the master text (Abstract → Introduction → Related work → Data → Methods → Results → Discussion → Future work → Limitations → Conclusions → Code and data availability → References → declarations → figure legends). Do **not** reorder to the journal's "Methods last" layout now; I will decide that with the supervisors. Only these changes:

1. Add a new **Results** subsection "Pre-specified replication in three further regions" (text in 6.5).
2. Add a new **Methods** subsection "Multi-region replication design" (6.3), a "Post hoc analyses" subsection (6.4), and "Training settings" (6.2) in place of the placeholder.
3. Replace Abstract, the contributions list in the Introduction, the Discussion paragraph on regions, the Limitations list, the Conclusions, the Data/Code availability, and the back-matter statements as specified in section 6.
4. Update title (6.0).

## 4. Step-by-step work list (do in this order; commit after each numbered step: `ms-stepN: <what>`)

### Step 1 — Baseline and sanity
1. Create branch `manuscript-v3`. Copy `MASTER_from_doc.md` to `manuscript/manuscript.md`. Remove the Doc's header line (date chip and mention chip) and replace it with the title and author block from 6.0.
2. Run `pandoc manuscript/manuscript.md -t plain | wc -w` and record word counts per section in `BUILD_LOG.md`: Abstract, Introduction+Related work+Data (as one), Methods, Results, Discussion+Future work, Limitations, Conclusions, References.
3. Report the counts. Scientific Reports expects roughly ≤4,500 words for the main text excluding abstract, Methods, references and legends. After all insertions, report the final count; if main text (Intro + Related work + Results + Discussion + Future work + Limitations + Conclusions) exceeds 4,500, apply the cutting rule in section 8 and log what was cut.

### Step 2 — Number audit of the master text (before inserting anything)
Write `scripts/audit_numbers.py`:
- Extract every numeric token from `manuscript.md` (decimals, percentages, thousands separators, intervals "a–b", "p = …"), with line number and 60 characters of context. Ignore: reference list numbers, citation brackets, section numbers, years 19xx/20xx, table/figure/equation numbers, commit hashes.
- For each token try to match it to a value in `results/paper_number_manifest.csv`, `numbers_used.csv`, or any `results/*.csv|json|md` (match after rounding to the number of decimals shown; for intervals match both ends).
- Output `manuscript/NUMBER_AUDIT.csv` with columns `line, token, context, matched_file, matched_row, status` where status ∈ {MATCH, NO_SOURCE, ROUNDING_AMBIGUOUS, CONFLICT}.
- Output `manuscript/NUMBER_AUDIT_SUMMARY.md`: counts per status and the full list of all NO_SOURCE and CONFLICT rows.
**Do not edit the manuscript to resolve these yet.** Print the summary in the chat. Then continue; resolutions happen in Step 7.

### Step 3 — Known discrepancies you must resolve by reading the files (report each)
Report the outcome of each of these in `manuscript/DISCREPANCIES.md` with file, row, and the value found:
1. **Two different delay figures for the STA/LTA trigger.** The master states the predicted arrival precedes the trigger by a median of 3.9 s (Methods, amendment 1; Results clip section) and, in "STA/LTA as a trigger on the same events", a median delay after the predicted arrival of 4.4 s with 83% of hits after the predicted arrival. Find which population each figure belongs to (all trigger hits within −10 s to +60 s of the predicted arrival on 3,071 readable segments, versus another set) and state the population in the text for both, or reconcile. Also check the "81% within 10 s" statement.
2. **Table 1 arithmetic.** 3,746 − 254 − 824 − 338 − 81 − 37 = 2,212. Confirm the removals are sequential (each pair counted once) and not overlapping, and fix the table note accordingly (the master note says pairs can be removed for more than one reason; if so the subtraction chain is wrong).
3. **Multi-region funnel reconciliation (Table A).** For each region list every stage and reconcile: Chile 3,401 requested − 1,304 HTTP 404 = 2,097 vs 2,094 readable; 2,094 − 1,500 STA/LTA = 594 vs 590 windows. Anza 1,542 − 653 = 889 vs 887 readable; 887 − 367 = 520 vs 517 windows. **Turkey 920 − 113 HTTP 404 = 807 vs 650 readable (157 unaccounted)**; 650 − 28 = 622 windows. Find the cause of each residual in the provenance/fetch logs (other HTTP codes, empty files, wrong sampling rate, window outside file, duplicates) and add an "Other exclusions" column so each row adds up exactly. If a residual cannot be explained from the logs, write `⟦UNEXPLAINED: n⟧` and list it.
4. **Placebo definition.** `phase3b_results.md` says placebo positives are at least 15 minutes earlier than the g = 10 s window (because the segment does not extend 15 minutes past it). The master says "shifted by at least 15 min away from catalogue events". Align the Methods sentence to what the code did (read the code, not the summary).
5. **Seed averaging.** `phase3b_results.md` gives, for M1 g = 10 s, a mean over seeds of 0.508 (sd 0.001) and an averaged-score AUC of 0.510. Confirm that every AUC in tables is the averaged-score AUC, and that the text says so once, in Methods.
6. **Bootstrap seeds / scripts.** Chile M1 at g = 10 s appears in two files with slightly different intervals (earlier files: 0.4935–0.5703; section: 0.493–0.570). Confirm they are the same numbers at different rounding; if not, find which script wrote which and use one.
7. **Band-pass.** `phase3b_results.md` says 1–20 Hz band-pass; find in the code the filter type, order, and zero-phase or causal, and state them in Methods 6.2 (replace `⟦…⟧`).

### Step 4 — Figures
Use matplotlib, vector PDF plus 300 dpi PNG, font ≥ 8 pt at final size, colour-blind-safe palette, same style across figures, no figure titles inside the image (titles go in legends), axis labels with units, a panel letter where there is more than one panel. Save to `manuscript/figures/`.
- **Figure 1 — arrival-lead curve (Kazakhstan/Kyrgyzstan).** From `results/phase3b_arrival_curve.csv` (columns `g, model, auc, boot_p2.5, boot_p97.5, …`). x = lead g in seconds (−10, −5, 0, 2, 5, 10, 20, 30, 60) with a broken or log-free axis that keeps negative values visible; y = ROC-AUC; lines for M1_raw, M2_gbm, M3_z3000, with the 95% group-bootstrap band; grey band for the ±0.02 margin around 0.5; vertical line at g = 0 labelled "predicted P arrival"; shade g < 0 and label "window contains the arrival". Mark g = 10 s as the primary lead. **Do not drop g = 2 s**: at g = 2 s M2_gbm (0.533, 0.508–0.559) and M3_z3000 (0.534, 0.510–0.556) are outside the margin; the legend must say that contamination extends to about 2–5 s and that all models are inside the margin from g = 5 s. (At g = −10 s M2_gbm is 0.967 and M3_z3000 0.976: windows ending after the arrival; keep them.)
- **Figure 2 — AUC against lead in four regions.** Rebuild from `results/paper_multiregion/figure2` data (do not reuse the PNG if the source CSV is available) with 95% group-bootstrap bands; one panel per region; same y-range across panels; the margin band; the permutation/placebo level marked if the data are in the same CSV.
- **Figure 3 — transfer and paired differences.** From `figure3` data: paired difference against the best control with 95% interval for zero-shot, leave-one-region-out and pooled; vertical lines at 0 and at the 0.03 minimum effect.
- Add a data-source line to every figure legend: "Data: `results/<file>`; script `scripts/<file>.py`".
- Write one script per figure, `scripts/fig1_arrival.py` etc., deterministic, runnable from a clean checkout.

### Step 5 — Tables
Main text tables (final numbering):
1. Construction of the station-matched dataset (master Table 1, with the reconciliation of Step 3.2).
2. ROC-AUC in the clip-based protocol (master Table 2).
3. Positive rate and median RMS by station (master Table 3).
4. Balanced subsamples (master Table 4).
5. KZ station-matched ROC-AUC by model and lead (master Table 5).
6. **Multi-region data funnel** (from table_A, with the "Other exclusions" column).
7. **Multi-region results at g = 10 s** (from table_B: per region, M1/M2_tcn/M2_gbm AUC with interval, paired difference against best control with interval, minimum-effect flag; plus controls outside the ±0.02 margin).

Supplementary tables (put in `manuscript/supplement/`, each as CSV and as a formatted table in the supplement document):
- S1 cluster-level table of clip events; S2 the 881 events (origin time, magnitude, depth, coordinates, station distance, window counts); S3 STA/LTA hit rates by magnitude and distance bin;
- S4 multi-region controls (table_C or equivalent); S5 transfer table (table_D, after the duplicate-row fix below); S6 strata with fewer than 20 positives (table_E or the strata table); S7 g = 0 detection AUCs for the four regions and three models; S8 the arrival-lead curve (`phase3b_arrival_curve.csv` as a table).
- If S1/S2/S3 source data are missing in the repo, produce what exists and mark the rest `⟦MISSING⟧`; do not rebuild them from memory.

Defects to fix in the multi-region tables before they are used (they were reported earlier and are not yet fixed in the files I have):
- **Table D**: per-region "pooled" AUC rows leave the paired-difference columns blank or duplicated from the "all" row. Each row must carry its own paired difference or an explicit "n/a — defined on the pooled set only". No duplicated rows.
- **"Positional baselines"** is a wrong label for hour-of-day and day-of-week controls. Rename to "Calendar controls (hour of day, day of week)". The exploratory baselines "minutes from segment start to window end" and "minutes from window end to origin" were **not run** for Chile or Anza: say exactly that in the table note and in Methods; do not leave an empty column that looks like a result.
- Every table: caption below the title in plain words (what is counted, what the interval is, which seed rule), units in column headers, intervals as `x (lo–hi)` with the same decimals as the main number, N shown.

### Step 6 — Insert the verbatim text (section 6) and apply the edits (section 7)
Insert each block exactly as given. You may fix typography (en dashes, ≥, ≤, thin spaces), table/figure numbers, and citation numbers. You may **not** reword, add adjectives, soften or strengthen. If a block contains `⟦…⟧`, fill it from the named file or leave the marker.

### Step 7 — Resolve the number audit
Re-run `audit_numbers.py` on the assembled manuscript. Target: **0 CONFLICT, 0 NO_SOURCE**, except items explicitly in `OPEN_ITEMS.md`. For every CONFLICT: show the manuscript value, the source value, and the file/row; fix the manuscript to the source **only if** the source is a results file written by the pipeline (not a hand-typed summary); otherwise leave the marker `⟦CHECK⟧`. Re-run until the only remaining items are the ones listed in `OPEN_ITEMS.md`.

### Step 8 — Internal consistency checks (script them, `scripts/check_consistency.py`, print a pass/fail table)
1. Title ≤ 20 words; abstract ≤ 200 words, unstructured, no citations, no abbreviations undefined.
2. Every figure and table cited in the text exists, is cited in numerical order, and every one that exists is cited.
3. Every citation number resolves to a reference; **references are numbered by order of first appearance** (Nature style). Renumber automatically with a script and keep a map old→new. The master cites [18,19] and [20] in Methods before [16] and [15,17] — fix by renumbering, not by moving text.
4. Primary-result numbers are identical everywhere they appear (Abstract, Results, Discussion, Conclusions): 0.510 (0.502–0.519); station-only 0.510; 165 test groups; 46,890 windows; 522 positives; 2,212 windows; 881 events; 185,516 negatives; 0.967/0.954/0.957 in the clip protocol; 0.502–0.563 on balanced subsamples. Print each with every line it appears on.
5. Every statement of the form "all within the ±0.02 margin" is checked against the table it refers to (compute |AUC − 0.5| ≤ 0.02 from the CSV and report any violation; note that M3 z-scored 3,000 at g = 30 s is 0.480 and that M1 at g = 2 s is not part of the table).
6. Words "primary", "exploratory", "post hoc" are used consistently: primary = g = 10 s, M1; exploratory = other leads; post hoc = anything added after the first score was written (list in 6.4).
7. No sentence in Results interprets a number; interpretation lives in Discussion only (except the single sentence on g = 0 = detection).
8. The wording lint of rule 3.

### Step 9 — Build the deliverables
Write `scripts/build_manuscript.sh` (one command, deterministic) that produces from `manuscript/manuscript.md` + figures + tables:
- `manuscript/SEEPS_revised_v3.docx` — A4, Times New Roman 12 pt, 1.5 spacing, **continuous line numbers**, page numbers, numbered headings off, tables as real Word tables (not images), figures embedded at 300 dpi with legend underneath, reference list numbered. Use `pandoc` with a `reference.docx` and post-process with python-docx for line numbering (`w:lnNumType w:countBy="1" w:restart="continuous"`).
- `manuscript/SEEPS_revised_v3.pdf` — converted from the .docx with LibreOffice (`soffice --headless --convert-to pdf`). **Open every page as an image (pdftoppm -r 80) and check: no table overflowing the margin, no figure cut, no orphan heading, no `⟦` markers except those in OPEN_ITEMS.md, no `??` citations.** List the pages you checked in `BUILD_LOG.md`.
- `manuscript/SEEPS_supplement_v3.docx` and `.pdf` — S1–S8.
- `manuscript/SUPERVISOR_SUMMARY.docx` and `.pdf` — one to two pages, content specified in section 10.
- `manuscript/CHANGELOG_vs_master.md` — every insertion/replacement relative to `MASTER_from_doc.md`, in order, with the line ranges.
- `manuscript/NUMBER_AUDIT.csv`, `NUMBER_AUDIT_SUMMARY.md`, `DISCREPANCIES.md`, `OPEN_ITEMS.md`, `lint_report.md`, `BUILD_LOG.md`.

### Step 10 — Commit, tag, report
`git add manuscript scripts results/paper_multiregion`; commit `manuscript-v3: complete revised manuscript for supervisor review`; tag `manuscript-v3-supervisor`; print `git rev-parse HEAD`, `git status --short` (must be clean), the byte size and page count of the PDF, and the final word counts. Then print the contents of `OPEN_ITEMS.md` and `DISCREPANCIES.md` in the chat.

---

## 5. STOP rules (stop and ask me; do not improvise)
- `MASTER_from_doc.md` is missing or its first heading is not the new title.
- Any of the inputs in the section 2 table is missing and I did not list it as optional.
- A number in a results file contradicts the claim rule outcome ("mixed or underpowered") — for example a region that actually meets the minimum-effect rule against its best control.
- A discrepancy in Step 3 that changes a headline number (primary AUC, control AUC, power, test-group count).
- You would need to run any model or re-score any set.
- The wording lint finds a forbidden use that I wrote in section 6.

---

## 6. VERBATIM TEXT TO INSERT

Typography: use en dashes in ranges, ≥ ≤ −, thin space before units. Keep one decimal convention: three decimals for AUC, as written.

### 6.0 Title and author block

**Title (17 words):** Station amplitude confounds pre-onset seismic waveform classification: a shortcut audit and a station-matched evaluation in four regions

Author block: copy names, affiliations, e-mails and corresponding-author line from `SEEPS.docx` unchanged (Nada Safan\*, Gamal F. El-Hady, Hamdy M. Mousa; Computer Science Department, Faculty of Computers and Information, Menoufia University, Shebin Elkom 32511, Egypt). Remove the "OPEN" badge line. Remove the Keywords of the original paper and use: *seismic waveform classification; shortcut learning; STA/LTA; station effects; evaluation design; earthquake forecasting*.

### 6.1 Abstract (replace the whole abstract; 175 words)

Deep-learning models are often reported to recognise seismic waveforms that precede earthquakes, but evaluation designs can let labelling artefacts stand in for precursors. We audited a residual dilated temporal convolutional network (TCN) that reached ROC-AUC 0.967 on 30 s windows preceding STA/LTA onsets in clips from Kazakhstan and Kyrgyzstan. A station-identity model with no waveform input scored 0.954, and window log-RMS alone 0.957; after per-window amplitude normalisation the TCN fell to 0.502–0.563 on station-balanced subsamples. We then built a station-matched test from continuous IRIS data: 2,212 windows before 881 EMSC events (M ≥ 3, ≤ 400 km) against 185,516 same-segment negatives, with event-disjoint chronological splits (165 test groups) and a pre-specified plan. The primary model reached AUC 0.510 (95% CI 0.502–0.519), equal to the station-only control (0.510). Classes separated only when windows ended at the predicted P arrival (AUC 0.57–0.62), which is detection, not anticipation. A pre-specified replication in Chile, Anza and Turkey was underpowered (power ≤ 0.43 at AUC 0.55) and inconclusive. We make no claim of forecasting, early warning or a physical precursor.

(Check: count words with `wc -w`; must be ≤ 200. "Anza" must be defined at first use in the main text as the Anza network in southern California — read the network code and location from `multiregion_provenance.md`; if the provenance says otherwise, write what it says and add a `⟦CHECK⟧`.)

### 6.2 Methods — new subsection "Training settings" (replace the placeholder sentence beginning "[Confirm from results/phase3b_results.md …"; keep every other sentence of that Methods paragraph)

Every waveform model is the residual TCN described above (channels 16/32/64, kernel 7, dilations 1/2/4, symmetric padding, attention pooling, one binary head). Five seeds (0–4) were trained for every configuration. Training used Adam with a learning rate of 0.001 for at most 15 epochs; the kept epoch was the one with the highest validation ROC-AUC, and training stopped after three epochs without an improvement of 0.0001. The validation threshold of Youden's index was taken on validation scores and is reported only as an operating point. To handle the class imbalance (positives are 1.1% of test windows), each epoch used every training positive and an equally sized random draw of training negatives (balanced sampling); the gradient-boosted model used one such draw per seed. The ratio was fixed before any test score was computed and was not searched. M1 is the TCN on the raw 30 s window interpolated to 120 samples. M2 is the same TCN on the 100 Hz waveform after a 1–20 Hz band-pass (⟦filter type, order, zero-phase or causal: from the code⟧) cut to 3,000 samples, and a gradient-boosted tree model on eight features (log RMS, kurtosis, spectral entropy, dominant frequency, band powers in 1–5, 5–10 and 10–20 Hz, and a 0.5 s / 5 s STA/LTA ratio) (⟦tree library and hyper-parameters: from the code⟧). M3 is M1 or the M2 waveform network with per-window z-scoring of the input. Two implementation limits deviate from a literal reading of the plan and were fixed before test scores were used: the epoch of the 3,000-sample networks was selected on all validation positives and 2,000 validation negatives (seed 0), while reported test metrics use every test window; and placebo positives are at least 15 minutes earlier than the g = 10 s window ⟦align with the code, Step 3.4⟧ because the downloaded segment does not extend 15 minutes past it. Every AUC reported for a model is the AUC of the score averaged over the five seeds; the mean and standard deviation of the five per-seed AUCs are given in the supplement.

### 6.3 Methods — new subsection "Multi-region replication design" (insert after the amended-plan subsection)

We repeated the station-matched design in three further regions: Chile, Anza (⟦network and location from provenance⟧) and Turkey. The multi-region plan was locked in commit 17d4052 and amended in commit 76685bb before any waveform for these regions was requested; the first waveform request was made on 28 November 2026 at 21:04:22 (UTC+02:00), after the amendment (commit time 21:03:19). Regions were chosen from catalogue pair counts and a rule of at least 30 test groups, before any model score from the new regions existed. The plan fixed the stratum (M ≥ 3, epicentral distance ≤ 400 km), the primary lead (g = 10 s), the models (M1 and M2), the controls, the ±0.02 margin and a minimum-effect rule: a model had to exceed its best control by at least 0.03 AUC, and the lower end of the paired group-bootstrap interval of that difference had to be above zero. The amendment declared Turkey underpowered (expected power 0.45 at AUC 0.55). After the first request, no setting, threshold, window, stratum or model was changed. Event catalogues were ⟦USGS ComCat / AFAD / CSN — from provenance⟧; waveforms came from the IRIS data-selection service (networks ⟦list from provenance⟧). Pairs were screened exactly as for Kazakhstan/Kyrgyzstan: pairs with a catalogue arrival or an STA/LTA trigger in the 10 min before the window end were removed. Controls were station one-hot, log-RMS, hour of day, day of week, a placebo window taken earlier in the same file, and a label permutation. Realised power at AUC 0.55 was computed by simulation with the test-group counts of each region. Three transfer settings were evaluated: zero-shot (the Kazakhstan/Kyrgyzstan configuration refitted, because the archived run stored scores only; the refit reproduces M1 AUC 0.510 (0.502–0.519) and the M2 point AUCs 0.499 and 0.504), leave-one-region-out with Kazakhstan/Kyrgyzstan as a fourth region, and a pooled region-balanced model.

### 6.4 Methods — new subsection "Post hoc analyses" (insert after 6.3)

The following items were added on 30 November 2026, after the primary scores had been written and without changing any setting, threshold, window or model: paired differences for zero-shot, leave-one-region-out and pooled transfer; the Kazakhstan/Kyrgyzstan M2 refit check against the archived AUC; the minimum detectable AUC at power 0.80; a placebo diagnostic comparing lead and amplitude on shared files; reporting of the hour-of-day and day-of-week controls with intervals; harmonisation of the funnel table across regions; and the correction of the outcome sentence from a two-region "no evidence" reading to the pre-declared category "mixed or underpowered", because no region met the minimum-effect rule against its best control and every region had realised power at AUC 0.55 of at most 0.425. In the Kazakhstan/Kyrgyzstan analysis, the choice to compare the primary model with the station-only control, rather than with a pre-specified effect size, was also made after the results were known (see "Pre-specified analysis plan and amendments").

### 6.5 Results — new subsection "Pre-specified replication in three further regions" (insert after the Kazakhstan/Kyrgyzstan lead-dependence subsection and before "STA/LTA as a trigger on the same events")

**Data funnel.** The funnel was lossy (Table 6). In Chile 3,401 candidate pairs were requested, 1,304 returned HTTP 404 (38.3%) and 2,094 were readable; the STA/LTA screen removed 1,500 of these (72%), leaving 590 windows in 96 test groups. In Anza 1,542 pairs gave 653 HTTP 404 (42.3%), 887 readable pairs and 367 removed by the screen (41%), leaving 517 windows in 44 test groups. In Turkey 920 pairs gave 113 HTTP 404, 650 readable pairs and 28 removed, leaving 622 windows in 82 test groups ⟦add the "other exclusions" counts from Step 3.3 here and in Table 6⟧. The screen removes pairs with a trigger in the 10 min before the window end, so the results apply to events not preceded by such a trigger.

**Within-region results at g = 10 s.** No model in any region met the minimum-effect rule against its best control (Table 7). In Chile, M1 scored AUC 0.531 (95% CI 0.493–0.570); its difference from the best control, log-RMS, was 0.014 (−0.012 to 0.040). At g = 30 s the difference from log-RMS was 0.023 (0.002–0.047) and at g = 60 s 0.017 (−0.001 to 0.043): at g = 30 s the lower bound was above zero, but the difference was below the 0.03 minimum effect. Two comparisons exceeded the numerical minimum-effect thresholds against a control that was not the best control, namely Chile M2 (TCN) against the label permutation at g = 10 s (0.036; 0.001–0.070) and Chile M1 against the station one-hot control at g = 60 s (0.036; 0.000–0.074); because the claim rule requires the best control, neither meets the pre-declared claim. Realised power at AUC 0.55 was 0.420 in Chile, 0.370 in Anza and 0.425 in Turkey, and the minimum AUC detectable with power 0.80 was 0.579, 0.585 and 0.569. The pre-declared outcome category is therefore "mixed or underpowered": the within-region results are inconclusive and are not evidence of absence.

**Placebo and calendar controls.** Placebo windows taken earlier in the same downloaded files scored AUC 0.550 (0.523–0.580) in Chile and 0.536 (0.501–0.566) in Anza, both outside the ±0.02 margin, and 0.506 (0.493–0.522) in Turkey, inside it. The median distance of the placebo before the g = 10 s positive was 44.5 min (Chile) and 44.0 min (Anza). A placebo that separates the classes shows that a model can use structure that is shared within a file and unrelated to the earthquake; we did not test the cause directly. Six controls were outside the ±0.02 margin at g = 10 s: Chile placebo (0.550), Anza station one-hot (0.527), Anza day of week (0.466), Anza placebo (0.536), Anza label permutation (0.471) and Turkey hour of day (0.477). A label permutation that scores 0.471 in Anza shows that, with 44 test groups, sampling noise of this size occurs by construction. The exploratory baselines "minutes from segment start to window end" and "minutes from window end to origin" were not run for Chile or Anza.

**Detection at arrival.** At g = 0 the lower bound of the AUC interval was above 0.5 for 11 of the 12 model–region combinations; the exception was Turkey M1 (0.515; 0.481–0.552). The gradient-boosted model scored 0.740 (0.671–0.807) in Chile, 0.824 (0.754–0.889) in Anza, 0.617 (0.566–0.669) in Turkey and 0.620 (0.591–0.650) in Kazakhstan/Kyrgyzstan. This separation shows that the pipeline finds an arrival-time signal when the window can contain the arrival; it is not anticipation at longer leads. Figure 1 shows the Kazakhstan/Kyrgyzstan arrival-lead curve and Figure 2 the AUC against lead in the four regions.

**Transfer.** Zero-shot transfer used a refit of the Kazakhstan/Kyrgyzstan configuration (the archived run stored scores only). In Chile the zero-shot M1 scored 0.542 (0.513–0.574); its difference from the best control was 0.026 (−0.004 to 0.061), below the minimum effect. Leave-one-region-out scored 0.532 (0.522–0.541) in Chile, with a difference from the best control of 0.007 (−0.003 to 0.019). ⟦Anza leave-one-region-out: M1 AUC 0.477, difference from the best control −0.054 (−0.082 to −0.026): verify in table_D, then keep⟧. The pooled M1 scored 0.513 (0.505–0.520) with a paired difference from the best control, log-RMS, of 0.001 (−0.006 to 0.010), consistent with station or noise-level structure (Figure 3).

### 6.6 Introduction — contributions list (replace the existing list, keep the lead-in "This paper makes three contributions." but change to "four")

1. A shortcut audit of the clip-based protocol. A station-identity model with no waveform input reproduces the TCN's score on two test sets (17 and 35 independent time clusters, the second including a station absent from training).
2. A station-matched evaluation from continuous IRIS data. Positives and negatives share station, hour and trace; positives are defined from an independent earthquake catalogue, not from a detector; test events are disjoint from, and later than, training events. The analysis plan was committed before any model was trained on these data, and its two amendments are disclosed.
3. A characterisation of class separation as a function of the lead before the predicted P arrival, which separates detection of an arrival from anticipation of an event.
4. A pre-specified replication in three further regions (Chile, Anza, Turkey), which is reported as underpowered and inconclusive.

(Keep the sentence "We do not claim earthquake forecasting, early warning, or the identification of a physical precursor." immediately after the list.)

### 6.7 Discussion — add after the paragraph on the g = 0 positive control (new paragraph)

The replication in Chile, Anza and Turkey neither extended nor overturned the result in Central Asia. No region met the pre-specified minimum-effect rule, but every region was underpowered for an AUC of 0.55 (power at most 0.425), so the within-region results are inconclusive. Two features weaken any positive reading. In Chile and Anza a placebo taken about 44 min earlier in the same files separated the classes (AUC 0.550 and 0.536), so some of the separation at g = 10 s is likely to reflect structure within a file and not the earthquake; the same-segment design controls the station but not trends within a file. In Chile, the differences from the log-RMS control (0.014 at g = 10 s, 0.023 at 30 s, 0.017 at 60 s) are small and are not resolved by this design; they should be tested with more events and with controls for within-file trends before any interpretation. In Anza, the leave-one-region-out M1 scored below its best control. The minimum detectable AUC in the three regions (0.569–0.585) lies well above the values seen in Kazakhstan/Kyrgyzstan (at most 0.52 at g ≥ 10 s), so these test sets could not have confirmed or excluded an effect of that size.

### 6.8 Discussion — "Future work": keep the three questions of the master. Replace the third question's last sentence by

Third, whether the null result holds in other regions, at longer leads and with other sensor types, with test sets large enough for the effect size of interest: in the three regions studied here, the minimum detectable AUC at 80% power was 0.569–0.585.

(Do **not** mention Paper 2, medium-response change detection, or any new method name anywhere except this generic sentence already present in the master: "whether changes in the seismic response of the medium can be separated from changes in the station itself".)

### 6.9 Limitations — replace the list by the master list with these changes: (a) edit the bullet "One region" to the text below; (b) append the six new bullets; keep every other bullet.

- **Four regions, one conclusive.** Data come from seven stations in Kazakhstan and Kyrgyzstan and from three further regions in which the pre-specified replication was underpowered (power ≤ 0.43 at AUC 0.55; minimum detectable AUC 0.569–0.585). The findings say nothing about generalisation beyond these regions, magnitude ≥ 3, epicentral distance ≤ 400 km, 30 s windows and leads up to 60 s.
- **Lossy retrieval.** HTTP 404 removed 38% (Chile) and 42% (Anza) of the requested pairs, and the STA/LTA screen removed 72% (Chile) and 41% (Anza) of readable pairs. Results apply to station–event pairs with available data and to events not preceded by a trigger in the 10 min before the window end.
- **Catalogue completeness.** ComCat is incomplete below magnitude 3 in Chile and Turkey, which weakens the exclusion of small events from the negatives.
- **Residual structure in the controls.** A placebo window from the same file separated the classes in Chile and Anza (AUC 0.550 and 0.536). Same-segment negatives control the station but not trends within a file. The baselines "minutes from segment start to window end" and "minutes from window end to origin" were not run for Chile or Anza.
- **Post hoc items.** The items listed in "Post hoc analyses" were added after the first scores were written; none changed a setting, threshold, window or model.
- **Sampling noise.** With 44 to 96 test groups per region, a label permutation scored 0.471 in Anza, so differences of about 0.03 cannot be resolved in a single region.

### 6.10 Conclusions — replace the master's last two sentences by

A pre-specified replication in Chile, Anza and Turkey was underpowered (power at most 0.425 at AUC 0.55) and inconclusive: no region met the minimum-effect rule, and a placebo from the same files separated the classes in Chile and Anza. We therefore find no evidence of a pre-onset waveform signal beyond station and noise level in Kazakhstan and Kyrgyzstan, and cannot decide the question in the three further regions. Absence of evidence in these models is not evidence of absence in nature. We make no claim of earthquake forecasting, early warning or a physical precursor. Credible tests of pre-event classification need station-matched negatives, catalogue-defined labels, event-level splits, lead-time analysis and an analysis plan committed in advance; we release code and plans so that others can run them on other regions.

(Keep the preceding sentences of the master's Conclusions unchanged.)

### 6.11 Back matter — replace the original statements entirely

**Data availability.** Waveforms are public from the IRIS Data Management Center (networks ⟦full list from provenance, including Kazakhstan/Kyrgyzstan networks KC, KR, QZ and the three new regions⟧) through the data-selection service. Event catalogues are public from EMSC, USGS ComCat ⟦and the national catalogues named in provenance⟧. Derived window tables, the cluster table (Supplementary Table S1) and the event table (Supplementary Table S2) are in the Zenodo archive. Raw waveforms are not redistributed; the archive contains a fetch script and a manifest of request parameters and checksums.

**Code availability.** The code, the analysis plans (commits ecdfb4d, e4b5cf5, 17d4052 and 76685bb), the results manifest and the notebook that regenerates every table and figure are deposited at Zenodo: ⟦DOI to be inserted after the release; leave this marker until I give you the DOI⟧. Source repository: ⟦URL of the repository used for this work — read `git remote -v`; do NOT use https://github.com/nadasafan/Earthquake- unless it is the same repository⟧. Release tag: ⟦tag⟧.

**Acknowledgements.** Waveform data were obtained from the IRIS Data Management Center and the network operators of ⟦networks⟧. ⟦Keep the original acknowledgement of the host institution's computing facility only if the authors confirm it applies to this work: write `⟦AUTHOR TO CONFIRM⟧`⟧. Remove the sentence thanking the Institute of Seismology of Kazakhstan for providing continuous recordings unless the data in this paper were obtained from it; the data used here are from IRIS.

**Funding.** ⟦Copy from the original: "This research received no external funding."⟧ (remove the duplicated "Funding" heading and the stray heading-level formatting of the original).

**Author contributions.** ⟦The original text has placeholders "[Author 2]" and "[Author 3]" and says Author 3 "supplied the seismic dataset". Replace the placeholders with the real names (Gamal F. El-Hady; Hamdy M. Mousa). Do not decide who did what: write `⟦AUTHORS TO CONFIRM roles⟧` and give the original sentence as a draft. Remove "supplied the seismic dataset" unless the authors confirm it.⟧

**Competing interests.** The authors declare no competing interests. ⟦AUTHORS TO CONFIRM⟧

**Use of AI tools.** ⟦Draft for the authors to confirm or edit; do not delete the marker: "AI-assisted tools were used for code development and for language editing. The authors designed the study, checked every result against the output files, and take responsibility for the content." — follow the journal's AI policy; the authors decide the final wording.⟧

### 6.12 Figure legends (replace the original's legends entirely)

**Fig. 1** Class separation as a function of the lead before the predicted P arrival (Kazakhstan/Kyrgyzstan, station-matched test). ROC-AUC of three models (raw 120-sample TCN, gradient-boosted features, z-scored 3,000-sample TCN) against the lead g between the window end and the predicted first P arrival, with 95% group-bootstrap intervals (165 test groups, 46,890 windows, 522 positives). The grey band is the ±0.02 margin around 0.5. For g < 0 the window contains the arrival. Contamination extends to about 2–5 s; from g = 5 s all models are inside the margin. g = 10 s is the primary lead. Data: `results/phase3b_arrival_curve.csv`.

**Fig. 2** ROC-AUC against lead in four regions (Kazakhstan/Kyrgyzstan, Chile, Anza, Turkey) for M1, M2 (TCN) and M2 (gradient boosting), with 95% group-bootstrap intervals. The grey band is the ±0.02 margin. ⟦Number of test groups per region from Table 6.⟧

**Fig. 3** Paired difference in AUC from the best control (with 95% group-bootstrap interval) for zero-shot, leave-one-region-out and pooled transfer. The dotted line is the pre-specified minimum effect (0.03); the solid line is zero.

(Add legends for any new figure you create. Tables: captions as defined in Step 5.)

---

## 7. Edits to existing master text (apply exactly; report each in the CHANGELOG)

1. Master Introduction last paragraph before the contributions: change "We then build a station-matched evaluation from continuous data under a pre-specified analysis plan, and we measure how performance depends on how long before the predicted P arrival the window ends." — append: " We finally repeat the station-matched design, under a separate pre-specified plan, in three further regions."
2. Master Methods "Evaluation": after "(165 test groups)" statements keep as is; add the sentence: "The same evaluation was applied in the three further regions (Methods, multi-region replication design)."
3. Master Discussion paragraph "The null result has limits…" — keep; delete the clause "and to one region" and replace it by "and to four regions, one of them conclusive".
4. Master Limitations bullet "Analysis plan": keep and append: "The multi-region plan set a minimum effect (0.03) and was amended once, before any waveform was requested for the new regions."
5. In every place the master says "one region", check and update (Abstract is replaced; Limitations replaced; Discussion; Conclusions).
6. Replace "Anza" at first use in the text by "Anza (southern California)" only if provenance confirms; otherwise write what provenance says.
7. Delete the pointer sentences in the master written as editorial notes (any text in square brackets starting with "Confirm", "Authors to reuse", "DOI to be inserted") after the corresponding block has been filled by section 6; leave the marker `⟦…⟧` only where I told you to.

## 8. Cutting rule if the main text exceeds 4,500 words
Cut in this order and log each cut: (1) repeated explanations of the same control in Methods and Results; (2) the "Evaluation pitfalls" paragraph in Related work (keep two sentences and the citations); (3) the interpretation sentences in Results that duplicate Discussion; (4) move Table 4 and the per-station paragraph to the supplement. **Never cut:** a limitation, the power statement, the post hoc list, the outcome category, the plan commit hashes and timestamps, the g = 0 positive-control statement.

## 9. What "done" means (acceptance checklist — print it with PASS/FAIL at the end)
- [ ] `SEEPS_revised_v3.docx` and `.pdf` open; line numbers present; A4; every page inspected as an image.
- [ ] Title ≤ 20 words; abstract ≤ 200 words.
- [ ] 0 CONFLICT and 0 NO_SOURCE in `NUMBER_AUDIT.csv` except items listed in `OPEN_ITEMS.md`.
- [ ] Table A funnel reconciles for every region (no unexplained residual, or the residual is marked).
- [ ] Table D has no duplicated rows; "positional baselines" label gone.
- [ ] Wording lint: 0 failures.
- [ ] References numbered by first appearance; 0 unresolved citations; every reference in the list is cited.
- [ ] Figures 1–3 regenerate from scripts on a clean checkout (`bash scripts/build_manuscript.sh`).
- [ ] No `⟦` left except those in `OPEN_ITEMS.md` (Zenodo DOI, author roles, AI statement, authors' confirmations).
- [ ] Commit hash, tag and clean `git status` printed.

## 10. SUPERVISOR_SUMMARY (1–2 pages, plain English, no marketing)
Sections, in this order:
1. **What the editor and reviewer asked** (quote the editor's three concerns: distinction between forecasting and pre-event waveform classification; independence of evaluation samples; insufficient validation of some components; limited regional dataset and no independent cross-region validation).
2. **What the new manuscript does about each**, one line each, with the table/figure where it is answered.
3. **Decision that needs the supervisors' approval:** the paper has been re-scoped. The original claims (accuracy 0.954, ROC-AUC 0.967, the EWC, RL and causal-attribution results) are not reported as findings; the 0.967 is shown to be reproduced by a station-identity model. The title and framing changed. The SEEPS modules are not carried into this paper. State this plainly, and list the consequences for the response letter.
4. **Headline results** (six lines, numbers from the manifest): primary 0.510 (0.502–0.519) = station control 0.510; arrival-window AUC 0.57–0.62; multi-region "mixed or underpowered"; placebo outside margin in Chile and Anza.
5. **What is still open** (from `OPEN_ITEMS.md`): Zenodo DOI, author roles, AI statement, funding/acknowledgement confirmation, whether to reorder to the journal's Methods-last format.
6. **What the supervisors are asked to do on 2 December**: read for scientific accuracy, tell us any sentence that overstates, confirm authorship order and statements, approve re-scoping.

## 11. Final message in the chat (keep it short)
Print: commit hash; tag; PDF page count; word counts (abstract, main text); the acceptance checklist with PASS/FAIL; the content of `OPEN_ITEMS.md`; the five most serious items in `DISCREPANCIES.md`. Do not summarise the science.
</user_query>