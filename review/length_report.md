# Length report, manuscript_v4_5.md

Words are alphanumeric tokens. Table rows, captions that begin "Table N.", lines that begin with `**Fig.`, and image lines are excluded.

## Main text

13,465 words from the title through Code and data availability. References (462 words) and the back matter after them are outside this count. Figure legends that sit under the figures are outside it.

By section:

| Section | Words | Starts |
|---|---|---|
| Title block | 75 | line 1 |
| Abstract | 197 | line 11 |
| Introduction | 610 | line 15 |
| Related work | 326 | line 33 |
| Data | 812 | line 63 |
| Methods | 3,460 | line 104 |
| Results | 5,322 | line 217 |
| Discussion, including Future work | 1,434 | line 618 |
| Limitations | 643 | line 668 |
| Conclusions | 341 | line 683 |
| Code and data availability | 245 | line 687 |

The longest sections are Results (5,322), Methods (3,460) and Discussion (1,434).

Inside Results, the longest subsections are validation of the components (2,399), the station-matched evaluation (988) and the three-region replication (947). Inside Methods, the longest subsection is evaluation of the components (1,335).

A second count, excluding the abstract and Methods as well, is 9,808 words. The note in `manuscript/BUILD_LOG.md` says Scientific Reports is often about 4,500 words of main text excluding the abstract, Methods, references and legends. On that definition the text is still about 5,300 words over 4,500. On the definition used above (13,465) it is about 9,000 words over 4,500.

## Paragraphs that could move to the supplement

Listed only. Nothing was moved. Limitations, the summary of findings, and the negative component results should stay in the main text if any of these move.

1. Methods, "Evaluation of the SEEPS components" (line 195, about 1,335 words). The implementation statement for the DDQN, the structural model and the graph layer would need to remain in Methods.
2. Results, "Validation of the SEEPS components" (line 505, about 2,399 words of prose). Tables 22–28 and the summary verdicts would need a home that the main text still points to.
3. Results, "Station-matched evaluation" after the primary-model paragraph (part of the 988 words at line 278): stations and strata, day-offset negatives, leave-one-station-out, calibration.
4. Results, "Pre-specified replication in three further regions" (line 400, about 947 words), if Tables 16–20 and Figs. 6–9 remain cited from a shorter paragraph.
5. Methods, "Multi-region replication design" (line 185, about 407 words).
6. Methods, "Classifier" beyond the three family definitions (part of the 514 words at line 110).
7. Data, "Clip dataset" catalogue-matching detail (part of the 252 words at line 75), if Supplementary Table S1 stays cited.
8. Discussion, "Relation to earlier work" and the six checks (part of the 1,291 words at line 618). The predictive-signal versus physical-precursor paragraph should stay.

Moving items 1–5 is about 6,100 words and would leave the main text near 7,400, still above 4,500. Reaching about 4,500 also requires the Methods-order decision in `open_items.md`. Methods was not moved.
