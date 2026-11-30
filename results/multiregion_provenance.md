# Multi-region provenance

The waveform request time below is compared with the commits. A request is valid only if its timestamp is later than both commits.

## git log --format="%H %ci %s"

```
76685bb506bd6dda55b0332c38c897022d48fc58 2026-11-28 21:03:19 +0200 Amend the multi-region plan before any new waveform is requested.
17d405271e1bf9a1fe4671894e983e19965f9522 2026-11-28 20:11:07 +0200 Lock the multi-region plan before any new waveform is requested.
e4b5cf5993c087737462e22690901067790b5338 2026-11-27 16:28:18 +0200 Amend the Phase 3b plan before any model is trained.
ecdfb4dada70c13589967a1196cebcf39ad806b0 2026-11-26 17:40:16 +0200 Lock the Phase 3b analysis plan before any segment is downloaded.
```

Plan commit: `17d405271e1bf9a1fe4671894e983e19965f9522` at 2026-11-28 20:11:07 +0200.

Amendment commit: `76685bb506bd6dda55b0332c38c897022d48fc58` at 2026-11-28 21:03:19 +0200.

## First waveform request

2026-11-28T21:04:22+02:00

## Duplicate window rows

On 2026-11-28 two window builders were appending to `results/multiregion_windows.csv` at the same time. Both were stopped. The table was reduced to one row per pair and window, and one builder was started again. No threshold and no screen was changed.

Dedup rule: keep the first row for each (`pair_id`, `kind`, `t_start`). Loss rows were reduced to one row per `pair_id`. A pair that kept a g = 10 s window was not left in the loss table.

| Table | Rows before | Pairs before | Rows after | Pairs after |
| --- | ---: | ---: | ---: | ---: |
| Windows | 28,975 | 230 | 20,027 | 230 |
| Losses | 1,188 | 810 | 810 | 810 |

After the reduction there were 230 primary windows, one per remaining pair. No pair was in both the kept primary windows and the loss table. Rows written after this reduction come from the single builder.

## Stage counts

Kept pairs are the g = 10 s catalogue pairs. Requested and HTTP 404 come from the fetch manifest. Readable means the file yielded one unmasked trace at 100 Hz. The STA/LTA drop is a trigger in the 10 minutes before that window end. Windows are pairs that kept a g = 10 s window. Test groups are test-split groups among those windows. A row is closed only when every kept pair has been requested and has either a window or a loss.

<!-- stage-counts -->
| Region | Kept pairs | Requested | HTTP 404 | Readable | Dropped by STA/LTA | Windows | Test groups | Closed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Northern Chile (C1) | 3401 | 3401 | 1304 | 2094 | 1500 | 590 | 96 | yes |
| Anza (AZ) | 1542 | 1542 | 653 | 887 | 367 | 517 | 44 | yes |
| Turkey (KO) | 920 | 920 | 113 | 650 | 28 | 622 | 82 | yes |
<!-- /stage-counts -->

Chile also had 3 unreadable files among the 2,097 responses that were not HTTP 404, and 4 readable files whose g = 10 s window was outside the file. Those 4 are included in readable and are not in the STA/LTA drop or in windows: 2,094 = 1,500 + 4 + 590.

## Kazakhstan M1 refit, before zero-shot

Zero-shot uses a refit of the Kazakhstan/Kyrgyzstan M1 at g = 10 s. The refit reproduces AUC 0.510 (0.502-0.519).

Refit AUC of the mean score 0.510207, bootstrap 0.502038 to 0.519161, seed-mean AUC 0.507944. The archived figure is 0.510207 (0.502038-0.519161).

## Kazakhstan M2 refit, before zero-shot

Zero-shot uses a refit of Kazakhstan/Kyrgyzstan M2_tcn at g = 10 s. The refit does not reproduce the archived figure; refit AUC is 0.499 (0.483-0.512).

Zero-shot uses a refit of Kazakhstan/Kyrgyzstan M2_gbm at g = 10 s. The refit does not reproduce the archived figure; refit AUC is 0.504 (0.485-0.526).
