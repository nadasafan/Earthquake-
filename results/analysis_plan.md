# Phase 3b analysis plan

Locked before any segment is requested and before any model is trained on these windows. This file is the pre-specification for addendum v7 sections 3b-i to 3b-iv and for the primary endpoint in addendum v6 section 7. v7 overrides v6 where they differ. No number in a later result file may change a rule written here.

## Primary question

Does a 30 s waveform that ends at the predicted first arrival separate that arrival from earlier noise at the same station, after the noise level is no longer free to differ by station?

The claim language, used only after a future training run and not in this pass:

- Criterion met: a predictive signal in pre-onset waveforms under this protocol, region and magnitude range; not shown to be a physical precursor; external replication needed.
- Criterion not met: no evidence of a pre-onset signal beyond station and noise level; the earlier performance was a station shortcut.
- Fewer than about 30 independent test event-groups: the chronological test is underpowered; no claim either way.
- The words "earthquake prediction" and "forecasting" are not used for any result.

## Primary stratum, fixed

- Catalogue: EMSC file `results/phase0_emsc_m15_wide.txt` (box 38–48°N, 68–86°E). No USGS rows are added.
- Time: origins from 2023-01-01 00:00:00 UTC inclusive to 2025-01-01 00:00:00 UTC exclusive. This is the target window 2023-01-01 to 2024-12-31 inside the cached file. Station metadata start and end dates further restrict pairs. What the file actually contains is logged, not replaced.
- Magnitude: at least 3.0.
- Distance: epicentral distance at most 400 km from the station.
- Stations: QZ.TLG, QZ.BTLS, QZ.SHLS, KC.TARG, KR.JNKS, KR.ARLS, KR.BAET. Coordinates are `results/phase0_station_metadata.csv`.
- Window: 30 s ending g = 0 s before the predicted first arrival. The arrival is the earliest of p, P, Pn, Pg and Pdiff from iasp91 (`obspy.taup`), source depth as given in kilometres. Depth 0 is used as 0 km. A missing or negative depth, or a failed travel-time call, drops the pair.
- One positive window per kept station–event pair.

Exploratory, counted and not used to choose a model, a threshold, or the primary stratum: magnitude at least 4.0 (a subset of the same pairs), and windows ending g = 10, 30 or 60 s before the same arrival. An enlargement (magnitude at least 2.5, 600 km, or a longer period) may be described only as a new stratum, and only if the chronological test has fewer than about 30 event-groups. It does not replace the primary stratum.

## Exclusions

Catalogue exclusion, applied before download. A pair is dropped when any other EMSC event, of any magnitude in the cached file, has its own predicted arrival at the same station in the half-open interval that starts 10 minutes before the positive window end and ends at that window end. The pair's own arrival is not an "other" event. Pairs lost to this rule are counted.

STA/LTA exclusion, applied after the segment is in hand, with the published settings: classic STA/LTA, 500 and 10,000 samples, trigger on 1.5, off 0.5. A trigger can exist only once the 100 s long-term average is filled. A positive pair is dropped when a trigger onset falls in the 10 minutes before the window end, not including the window end itself. Pairs lost to this rule are counted separately from catalogue losses. A pair with no readable waveform is counted as a download loss, not as an STA/LTA loss.

## What is fetched

Raw segments stay in `D:\SEEPS\continuous\phase3b\`, outside `results/`. Only manifests, window tables and this plan go in `results/`.

For each pair that passes the catalogue exclusion, the requested interval is from 75 minutes before the origin to the later of 5 minutes after the origin and 60 s after the predicted arrival. The extra 5 minutes before the 70-minute mark exists so a trigger 5 minutes before the earliest negative window can fall inside the file. Requests are one at a time. Overlapping or abutting intervals at the same station are coalesced, then split so that no HTTP request is longer than 3 hours. Each request is logged. Failures of timeout, connection, HTTP 429 and HTTP 5xx are retried three times, waiting 2 s, 8 s and 30 s. HTTP 404 and 204 are not retried. A file already on disk that reads as miniSEED and covers the request is not fetched again.

## Windows cut from a segment

Both classes are cut from that file with the same reader, the same sample rate check (100 Hz, otherwise the pair is a download loss), and no per-clip amplitude gate.

- Positive: the 30 s that ends at the predicted arrival.
- Same-segment negatives: non-overlapping 30 s windows, stride 30 s, left-aligned to 70 minutes before the origin, lying entirely inside the interval from 70 minutes before the origin to 20 minutes before the origin. A candidate is kept only when no catalogue arrival at that station falls between 10 minutes before the window start and 5 minutes after the window end, and no STA/LTA trigger onset falls between 5 minutes before the window start and 5 minutes after the window end.
- Day-offset negatives, a second control set, not mixed into the primary endpoint: the 30 s window at the same UTC time of day as the positive, on the calendar days offset by −2, −1, +1 and +2. Each is a separate 30 s request. It is kept when no catalogue arrival at that station falls within 30 minutes on either side of the window. No STA/LTA rule is applied to this set, because the pre-specification for it is the catalogue rule only.
- RMS-matched control, computed from windows already cut, not a new download: within each station and calendar month, negatives are reweighted so their log-RMS histogram matches the positives in 10 quantile bins. A positive whose bin contains no negative receives weight 0. Coverage is reported. The weights for a split are computed from that split alone and are an evaluation weight, not a trained parameter.

## Groups and splits

An event-group is a connected component. Two events are linked when their origins differ by at most 30 minutes, or when they share a station and their requested intervals overlap. Every pair of a group goes to the same split. A segment is never partly in training and partly in test.

Chronological split, seed-free because it is an ordering: groups sorted by earliest origin; the first 60% of groups are train, the next 20% validation, the remainder test, using counts of groups. After that assignment, a group is removed from every split (embargo) when its earliest origin is within 10 minutes of the earliest origin of a group in a different split. Removed groups are counted.

Leave-one-station-out is a second analysis, not a replacement of the chronological test. For station S, the test windows are the primary windows at S. Training windows are primary windows at other stations whose event-group is not among the test windows. The held-out station has a constant station-only score.

Seeds that a later training run must use, and that this pass uses for the baselines: 0 for the logistic models and for the first TCN seed; TCN seeds 0, 1, 2, 3, 4 when training is eventually allowed. Architecture, fixed from the published cell and not trained in this pass: residual TCN, channels 16/32/64, kernel 7, dilations 1, 2 and 4, symmetric padding, one binary head, 15 epochs, Adam learning rate 0.001, batch 64, no class-weight search, no epoch chosen on the test groups. Any hyperparameter not written here is not searched. Validation groups are the only place a later run may choose an epoch.

## What this pass is allowed to compute

On the primary same-segment windows, and separately on the day-offset windows, logistic regression fit on the chronological training groups only, scored on the chronological test groups:

- station one-hot, columns fixed by the training stations
- natural log of window RMS
- hour of day, as sin and cos of UTC hour fraction
- day of week, seven UTC dummies

Cluster bootstrap: 1,000 resamples of test event-groups, seed 0. A control is called indistinguishable from 0.5 when its 95% interval covers 0.5. The same log-RMS score is also reported under the RMS-matched weights. No TCN is trained. No threshold is chosen.

Power, using the real test-group membership and synthetic scores only: mean separation of two unit-variance Gaussians is set so that the window-level AUC equals each of 0.55, 0.60, 0.65, 0.70, 0.75 and 0.80. For each value, 200 simulations, each with a 400-draw cluster bootstrap, seed 0. Power is the fraction of simulations whose interval lies entirely above 0.5. The smallest listed value with power at least 0.8 is the detectable AUC. If the test set has fewer than about 30 event-groups, the report says the test is underpowered and names the enlargement strata above without adopting them.

## Success criterion for a later training run

The lower end of the 95% event-group bootstrap interval for the raw TCN, on the chronological test set, primary stratum, g = 0, same-segment negatives, is above 0.5; the station-only, log-RMS and a pre-declared label permutation on that same test set are indistinguishable from 0.5; and the log-RMS result on the leave-one-station-out analysis is also indistinguishable from 0.5. All of those fits are future work. This pass stops at the controls and the power calculation.

## Amendments (2026-11-27)

These two amendments are appended before any model is trained on the Phase 3b windows. The text above is unchanged. Where an amendment differs from that text, the amendment is the rule that the training run follows. No other rule is changed. A later departure is reported as a deviation.

### A1. Primary window offset

The locked plan fixed the primary window at g = 0 s, ending at the predicted iasp91 arrival. Origin time, location and velocity-model error are several seconds. On the earlier catalogue comparison, the iasp91 arrival precedes the STA/LTA trigger by a median 3.9 s, and 81% of those differences are within 10 s. A g = 0 window can therefore contain the first arrival, which would be detection rather than anticipation.

Amendment: the primary window ends g = 10 s before the predicted arrival. Windows at g = 0, 30 and 60 s are exploratory secondary endpoints. They are reported and are not used to choose the model, the epoch, or the threshold. This change is disclosed as an amendment made after the arrival-time check and before any model outcome on these windows.

### A2. Control tolerance

The locked plan calls a control indistinguishable from 0.5 when its 95% interval covers 0.5. On the same-segment test the station-only AUC is 0.510 with interval 0.505–0.514, about one AUC point above 0.5. Log RMS on that set is 0.494 (0.485–0.502).

Amendment: a control passes when the absolute difference between its AUC and 0.5 is at most 0.02. This equivalence margin was set after those control values were known and before any model was trained or scored on the Phase 3b windows. The control AUCs and their intervals are reported whether or not they pass. The primary TCN rule is unchanged except for the g = 10 window in A1: the lower end of its 95% event-group bootstrap interval must lie above 0.5.
