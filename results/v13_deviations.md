# Departures from the v13 plan

Declared before any test-group score in this phase was computed. The success criteria in `results/v13_plan.md` section 6 are unchanged.

1. Day-offset B1. The day-offset miniSEED files already on disk are 34 s long (for example `KC.TARG_20230101_0000245_d+1.mseed`, 3,401 samples). Classic STA/LTA with a 10,000-sample long-term average needs 100 s of history, which those files do not contain. This phase does not download waveforms. The B1 false-alarm rate on day-offset negatives is marked not run. The primary model is still scored on the cached day-offset windows. Same-segment B1 uses the long segment, which does contain the long-term average.

2. Placebo file boundary. Phase 3b drew one earlier time and dropped the row if the cut fell outside the file. Here, if that cut falls outside the file, another catalogue-clean time from the same 60 min walk is used. The catalogue rule is unchanged: no other arrival from 10 min before the window through 5 min after it, and the window ends at least 15 min before the real positive. The number of pairs that needed another time is the manifest item `placebo` / `retried`.

3. Scheduling inside priority 4. Distance, magnitude, and station slices of the primary model are computed in the same pass as its test scores, because they are partitions of those scores. Leave-one-station-out is run after the delay analysis and before the other values of tau and the other waveform models. Nothing in that order chooses a model, an epoch, or a threshold.
