# Multi-region analysis plan

Locked before any waveform segment is requested for these regions. v10 steps 1–3. v10 overrides v9 section 4. Steps 4–6 of v10 (training, transfer, the results write-up) are not part of this commit. No model score from any region was used to choose a region or a setting.

The design function is `build_design` in `results/phase3b_region.py`. Its parameters are the arrival table (stations, catalogue, period), the magnitude floor, the distance cap, the lead `g`, and the group gap. The Kazakhstan/Kyrgyzstan call of that function, with lead 0 s, magnitude 3, distance 400 km and a 30-minute group gap, reproduces the archived run: 3,746 primary pairs, 2,212 positives, 881 events, 753 groups, the same kept pair ids, and the same event-group partition. The check is `results/phase3b_region_replay.json`.

## Rules this file fixes

- Primary stratum: magnitude at least 3.0, epicentral distance at most 400 km. Any other magnitude or distance is exploratory and is not used to choose a model, an epoch, or a threshold.
- Primary lead: g = 10 s. The 30 s window ends 10 s before the iasp91 arrival (earliest of p, P, Pn, Pg, Pdiff). Depth 0 is used as 0 km. A missing or negative depth, or a failed travel-time call, drops the pair. g = 0, 30 and 60 s are exploratory. g = 0 is the detection-at-arrival check: a separation there shows that the pipeline can see the arrival, and it is not a forecast.
- Catalogue exclusion uses the primary window end. A pair is dropped when any other event in the catalogue file has its predicted arrival at the same station in [window end − 10 min, window end). The pair's own arrival does not count. The region-choice counts below used lead 0 s, the screen that built the archived Kazakhstan pairs. A 10 s shift of that screen is not large enough to change which regions clear 30 test groups. The experiment itself uses g = 10 s.
- Group rule: two events are linked when their origins differ by at most 30 minutes, or when they share a station and their requested intervals overlap. Chronological split, seed-free: first 60% of groups train, next 20% validation, remainder test. A group whose earliest origin is within 10 minutes of a group in another split is embargoed.
- Models, as defined in v8. M1 is the residual TCN (channels 16/32/64, kernel 7, dilations 1/2/4, symmetric padding) on the raw 30 s window interpolated to 120 samples. M2 is the same TCN on the 100 Hz waveform after a 1–20 Hz band-pass (3,000 samples), and the gradient-boosted tree on the eight features used in the Kazakhstan run. Five seeds, 0 through 4. Epoch and threshold are chosen on validation groups only.
- Controls: station-only, log RMS, hour of day, day of week, placebo, and label permutation. A control passes when |AUC − 0.5| ≤ 0.02. The control AUCs and intervals are reported whether or not they pass.
- Minimum effect size, required for any claim of a signal: the model AUC must exceed the best control by at least 0.03, and the lower end of the 95% event-group bootstrap interval of the paired difference (model minus that control, same resampled groups) must lie above 0. Two separate intervals are not enough.
- Fewer than about 30 independent test groups: that region is underpowered, and no claim is made for it.
- The words prediction, forecasting, and early warning are not used for these results.

Claim language, used only after the runs that this plan does not yet authorize:

- Effect in at least two regions, with the minimum effect size and with the controls inside the margin: a predictive statistical signal in pre-onset waveforms, in these regions and magnitude range; not shown to be a physical precursor; not tested at leads longer than 60 s.
- No effect: no evidence of a pre-onset signal beyond station and noise level in N regions.
- Mixed or underpowered: say so and give the per-region numbers.

## Regions

Stations are 100 Hz HHZ channels served by the EarthScope station service for 2023–2024. Up to seven stations were kept by farthest-point sampling. CI, CX, and AK were not used: CI.PAS HHZ on this service ends in 2006, CX returns no stations, and AK has three 100 Hz HHZ stations, which is not a regional network. That screen used station metadata only.

Catalogue: USGS ComCat, requested at minimum magnitude 1.6, event type earthquake, for origins in [2023-01-01, 2025-01-01), in a box 6 degrees outside the station box. All three regions have at least 30 chronological test groups after the catalogue exclusion, so the fallback period 2018–2025 was not opened. A region under 30 test groups would have been dropped.

| Region | Setting | Stations | Candidate pairs | After catalogue exclusion | Events | Groups | Test groups | Power at AUC 0.55 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Anza, southern California (AZ) | transform | AZ.BZN, AZ.SIO5, AZ.MONP2, AZ.SMER, AZ.TRO, AZ.RDM, AZ.LVA2 | 2,403 | 1,528 | 245 | 236 | 48 | 0.87 |
| Northern Chile (C1) | subduction | C1.AC01, C1.AP01, C1.AF01, C1.IN40, C1.TA03, C1.AC04, C1.AC02 | 3,454 | 3,399 | 1,638 | 1,488 | 299 | 1.00 |
| Turkey (KO) | Anatolian faults | KO.BNN, KO.DKL, KO.KARS, KO.MDUB, KO.ELL, KO.SNOP, KO.SIRT | 1,172 | 921 | 712 | 552 | 111 | 0.45 |

All three are locked. The drop rule written before the counts was 30 test groups, not the power figure. Turkey clears that count. Its expected power at a window AUC of 0.55 is 0.45, because the pairs are spread across many small groups, so a small effect there may be underpowered and will be described that way if the realized interval says so. Anza is 0.87 and Chile is 1.00 under the same simulation (one positive and 10 negatives per test pair, 60 simulations, 200 group-bootstrap draws, seed 0).

USGS ComCat is not a complete local catalogue. The Anza file contains events from magnitude 1.6. The Chile file returned by the same request has minimum magnitude 3.0 (1,988 events, all at or above 3). The Turkey file has minimum magnitude 1.8 and only six events below 3. The small-event half of the catalogue exclusion therefore barely operates in Chile and Turkey. Those two pair counts are what ComCat supports. They are not a claim that a local M1.6 catalogue would exclude the same pairs. Chile's 299 test groups would remain above 30 under a much heavier exclusion. Station start and end dates already restrict pairs: AZ.SIO5 and AZ.MONP2 start in mid-2023, AZ.LVA2 ends on 2024-10-01, C1.AC02 ends on 2023-08-15, KO.DKL starts on 2023-01-03, and KO.SIRT starts on 2023-06-08.

Counts and station tables: `results/phase3b_region_candidates.csv` and `results/region_catalogues/`. No waveform segment for these stations has been requested.

## Amendment (2026-11-28)

Appended before any waveform segment is requested for Anza, Chile, or Turkey. The text above is unchanged. Where this amendment differs from that text, this amendment is the rule.

(i) Turkey (KO) is declared underpowered. The expected power at a window AUC of 0.55 is 0.45. A null result in Turkey is reported as inconclusive. It is not reported as absence of a signal.

(ii) ComCat is incomplete below magnitude 3 in Chile and in Turkey. That incompleteness weakens the small-event exclusion. It is reported as a limitation.

(iii) The experiments run in this order, and stop at the first limit reached:
1. Fetch the segments for Chile (C1), Anza (AZ), and Turkey (KO). Write a fetch manifest with the request parameters, the counts, and the checksums. Report how many segments are actually readable in each region before any model is trained.
2. Within-region training and test, five seeds, in all three regions.
3. Zero-shot transfer: the frozen Kazakhstan/Kyrgyzstan M1 and M2, scored on each new region, with no fine-tuning.
4. Leave-one-region-out, with Kazakhstan/Kyrgyzstan included as a fourth region.
5. A pooled model with region-balanced sampling. This experiment is skipped if it is not finished by Tuesday 1 December 2026, 18:00 (UTC+2).
The hard stop for all computation is Wednesday 2 December 2026, 12:00 (UTC+2). Anything not finished by the limit that is reached is reported as unfinished.

(iv) After the first waveform is requested, no setting, threshold, window, stratum, or model may change.
