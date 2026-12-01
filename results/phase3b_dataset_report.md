# Phase 3b dataset report

The analysis plan was locked and committed before any segment request.

- Commit `ecdfb4dada70c13589967a1196cebcf39ad806b0`
- Commit time `2026-11-26T17:40:16+02:00`
- Message: Lock the Phase 3b analysis plan before any segment is downloaded.
- Plan file: `results/analysis_plan.md`

No TCN was trained. The checks below are the pre-declared station, amplitude, and clock baselines, plus the power calculation, on the new windows only.

## Design that was executed

Catalogue: `results/phase0_emsc_m15_wide.txt` only. Origins in `[2023-01-01, 2025-01-01)` UTC. That window holds 1,799 catalogue rows. Depth 0 km is used as 0 km. iasp91 first arrival. Station metadata start and end further restrict pairs. Travel times were computed for every event–station pair inside that window (11,337 arrivals), with no distance cutoff on the exclusion table.

Primary stratum: magnitude at least 3, epicentral distance at most 400 km, one positive per kept pair. The positive is 30 s ending at the predicted arrival (`g = 0`).

Catalogue exclusion, applied before download: another EMSC event of any magnitude whose predicted arrival at the same station falls in `[t_P − 10 min, t_P)`.

Each kept pair was requested once, sequentially, from `https://service.iris.edu/fdsnws/dataselect/1/query` (HHZ, location `*`). The request is `[origin − 75 min, max(origin + 5 min, t_P + 60 s)]`. The extra five minutes before origin − 70 min put a trigger five minutes before the earliest negative inside the file. Retries on timeout, connection failure, 429, and 5xx waited 2, 8, and 30 s. HTTP 204, 400, and 404 were not retried. Readable cached miniSEED was skipped. Files are in `D:\SEEPS\continuous\phase3b\`, outside `results/`.

Same-segment negatives: 100 non-overlapping 30 s windows, stride 30 s, from origin − 70 min to origin − 20 min. A negative is kept when no catalogue arrival falls in `[window start − 10 min, window end + 5 min)` and no STA/LTA onset falls in `[window start − 5 min, window end + 5 min)`. STA/LTA settings are the published ones (`nsta = 500`, `nlta = 10000`, trigger on 1.5, off 0.5).

Day-offset negatives: the same UTC clock time as the positive, on days −2, −1, +1, and +2. Each request is the 30 s window with two seconds of pad on each side so the fractional-second cut is inside the file. The cut itself is 30 s. A window is kept when no catalogue arrival falls within 30 minutes of it. This set is a separate control.

RMS-matched weights, not a new download: within each station and calendar month, negatives are reweighted so their log-RMS histogram matches the positives in 10 quantile bins. A positive whose bin contains no negative has weight 0. Windows in a station-month that has only one class stay at weight 0. Weights are computed on the test split alone.

Groups: events whose origins differ by at most 30 minutes are linked, and pairs at the same station whose requested intervals overlap are linked. The union-find is applied to catalogue-kept primary pairs. A group is not split across train, validation, and test.

Chronological split, seed-free: groups ordered by earliest origin, first 60% train, next 20% validation, remainder test, then a 10-minute embargo. The embargo removed 0 groups.

## How many pairs were lost

Primary pairs before the catalogue screen: 3,746, from 1,062 events. The catalogue screen removed 254 pairs (58 events, of which 3 still have another kept station). After that screen: 3,492 pairs and 1,007 events.

| Reason | Pairs |
| --- | ---: |
| Another catalogue arrival in the 10 minutes before predicted P (not downloaded) | 254 |
| Dataselect HTTP 404 | 338 |
| Trace unreadable, gapped, or not 100 Hz | 81 |
| Positive 30 s window not covered by the file | 37 |
| STA/LTA onset in the 10 minutes before the window end | 824 |
| Kept as a positive | 2,212 |

2,212 positives come from 881 events and 753 groups. By split, events with a positive window are train 527, validation 181, test 173. Groups with a positive window are train 430, validation 158, test 165.

Same-segment negative candidates on the 2,212 kept positives: 221,200. The trigger neighborhood removed 28,050 of them. The catalogue neighborhood then removed 7,634. The final same-segment set has 185,516 negatives.

Day-offset requests: 8,848 (four per positive). HTTP 200 for 8,573 and HTTP 404 for 275. After the cut, 8,570 windows remained, and the ±30 minute catalogue screen removed 1,197. Kept day-offset negatives: 7,373 (day −2: 1,844; day −1: 1,861; day +1: 1,827; day +2: 1,841).

## Counts by station

Catalogue-kept pairs, before the waveform screens:

| Station | Pairs | Events |
| --- | ---: | ---: |
| ARLS | 824 | 824 |
| BAET | 169 | 169 |
| BTLS | 75 | 75 |
| JNKS | 819 | 819 |
| SHLS | 491 | 491 |
| TARG | 605 | 605 |
| TLG | 509 | 509 |

Surviving positives (`g = 0`):

| Station | Train | Validation | Test | Test windows | Test positive rate |
| --- | ---: | ---: | ---: | ---: | ---: |
| ARLS | 64 | 117 | 85 | 6,979 | 0.0122 |
| BAET | 0 | 12 | 104 | 9,467 | 0.0110 |
| BTLS | 39 | 13 | 18 | 1,735 | 0.0104 |
| JNKS | 351 | 110 | 95 | 7,934 | 0.0120 |
| SHLS | 244 | 102 | 71 | 6,786 | 0.0105 |
| TARG | 237 | 93 | 77 | 7,324 | 0.0105 |
| TLG | 220 | 88 | 72 | 6,665 | 0.0108 |

BAET’s metadata start is 2024-07-09, so its groups sit in the later part of the chronological split: 0 training positives, 12 validation, 104 test. In the station-only model those test rows are an all-zero one-hot, because the column set is the training stations.

Primary windows (`pos_g0` + `neg_segment`): train 92,940 (1,155 positives), validation 47,898 (535 positives), test 46,890 (522 positives, 165 groups, 173 events).

Exploratory magnitude-at-least-4 positives, cut and not scored: train 633 windows / 291 events / 219 groups, validation 154 / 62 / 56, test 156 / 57 / 57. Exploratory lead times were also cut from the same files and not scored: `g = 10` and `g = 30` have 2,212 windows each; `g = 60` has 2,211.

## Download volume

| Set | Requests | Bytes |
| --- | ---: | ---: |
| Primary segments | 3,492 (3,154 with data, 338 HTTP 404) | 1,885,592,064 |
| Day-offset windows | 8,848 (8,573 with data, 275 HTTP 404) | 40,855,552 |
| Total on disk in `continuous/phase3b` | 11,727 files | 1,926,447,616 |

## Splits

Groups were assigned on the 3,492 catalogue-kept pairs, before the waveform screens.

| Split | Groups assigned | Events assigned | Groups with a positive | Events with a positive |
| --- | ---: | ---: | ---: | ---: |
| Train | 512 | 633 | 430 | 527 |
| Validation | 170 | 193 | 158 | 181 |
| Test | 172 | 181 | 165 | 173 |
| Embargo | 0 | 0 | 0 | 0 |

The chronological test has 165 independent groups and 173 events with a surviving positive. The pre-declared sample-size line is about 30 independent test events. This test set is above that line, so the primary stratum stays magnitude at least 3 within 400 km. Leave-one-station-out sample sizes are the per-station test columns above. The fitted baselines in this pass are the chronological split.

## Baselines

Logistic regression, `max_iter = 500`, `random_state = 0`, fit on the chronological training windows and scored on the chronological test windows. Features, fit separately: station one-hot (training stations only), log RMS, hour of day as sine and cosine of the UTC hour fraction, and day of week as seven indicators. Cluster bootstrap: 1,000 resamples of test groups, seed 0. An interval that includes 0.5 is the pre-declared “indistinguishable from 0.5” rule.

Same-segment test (46,890 windows, 522 positives, 165 groups):

| Model | AUC | 2.5% | 97.5% | Interval includes 0.5 |
| --- | ---: | ---: | ---: | --- |
| Station one-hot | 0.510 | 0.505 | 0.514 | no |
| Log RMS | 0.494 | 0.485 | 0.502 | yes |
| Hour of day | 0.504 | 0.489 | 0.520 | yes |
| Day of week | 0.497 | 0.489 | 0.506 | yes |

Test positive rates by station lie between 0.0104 and 0.0122. The station-only interval sits entirely above 0.5, by about one percentage point of AUC. Log RMS, hour, and day of week include 0.5.

RMS-matched log RMS on the same test windows: AUC 0.499 (0.486–0.512). The interval includes 0.5. Coverage is 0.990 of test positives (a positive in a bin that contains a negative).

Day-offset test (2,267 windows, 522 positives, 165 groups):

| Model | AUC | 2.5% | 97.5% | Interval includes 0.5 |
| --- | ---: | ---: | ---: | --- |
| Station one-hot | 0.502 | 0.498 | 0.505 | yes |
| Log RMS | 0.523 | 0.511 | 0.534 | no |
| Hour of day | 0.485 | 0.476 | 0.495 | no |
| Day of week | 0.507 | 0.446 | 0.566 | yes |

The day-offset rule matches station and clock time. It does not match amplitude, and the ±30 minute catalogue screen changes which neighboring-day hours remain. Log RMS is 0.523 with the interval above 0.5. The hour score is 0.485 with the interval below 0.5.

## Power

Synthetic window scores were drawn so that two unit Gaussians have the target window-level AUC (`delta = sqrt(2) Φ^{-1}(target)`). Each of 200 simulations, seed 0, used the real test-group membership and a 400-draw cluster bootstrap. Power is the fraction of simulations whose interval lies entirely above 0.5.

| Target AUC | Simulations | Power |
| ---: | ---: | ---: |
| 0.55 | 200 | 0.98 |
| 0.60 | 200 | 1.00 |
| 0.65 | 200 | 1.00 |
| 0.70 | 200 | 1.00 |
| 0.75 | 200 | 1.00 |
| 0.80 | 200 | 1.00 |

The smallest listed AUC with power at least 0.8 is 0.55.

## What this pass does not do

The TCN was not trained. No threshold, epoch, or learning rate was chosen. The exploratory magnitude and lead-time windows were cut and stored, and they were not scored. Section 9 of `Earthquake_complete_SEEPS.ipynb` is the unrun skeleton “Station-matched continuous evaluation” (`RUN_SECTION_9 = False`). The backup notebook was not modified.
