# Post-arrival detection tables

Every value is read from `results/v13_manifest.csv`.

## 3.1 ROC-AUC

| Tau (s) | Model | AUC (95% interval) | Seeds mean | Seed sd |
| ---: | --- | --- | ---: | ---: |
| 1 | M1 | 0.538 (0.525–0.551) | 0.534 | 0.011 |
| 1 | M2_GBM | 0.717 (0.685–0.745) | 0.714 | 0.003 |
| 1 | M3 | 0.650 (0.622–0.677) | 0.650 | 0.003 |
| 10 | M1 | 0.684 (0.659–0.709) | 0.651 | 0.029 |
| 10 | M2_GBM | 0.967 (0.952–0.980) | 0.966 | 0.000 |
| 10 | M3 | 0.957 (0.942–0.969) | 0.953 | 0.005 |
| 2 | M1 | 0.587 (0.566–0.607) | 0.573 | 0.016 |
| 2 | M2_GBM | 0.792 (0.763–0.819) | 0.790 | 0.003 |
| 2 | M3 | 0.753 (0.730–0.777) | 0.747 | 0.013 |
| 3 | B1 | 0.574 (0.552–0.597) |  |  |
| 3 | M1 | 0.590 (0.572–0.609) | 0.584 | 0.012 |
| 3 | M2_GBM | 0.878 (0.855–0.900) | 0.875 | 0.005 |
| 3 | M3 | 0.841 (0.818–0.862) | 0.833 | 0.012 |
| 3 | M3_permutation | 0.502 (0.484–0.521) | 0.519 | 0.124 |
| 3 | M3_placebo | 0.512 (0.500–0.526) | 0.511 | 0.003 |
| 3 | day_of_week | 0.497 (0.489–0.506) |  |  |
| 3 | hour_of_day | 0.504 (0.490–0.519) |  |  |
| 3 | log_rms | 0.503 (0.494–0.513) |  |  |
| 3 | station_onehot | 0.510 (0.505–0.515) |  |  |
| 5 | M1 | 0.636 (0.613–0.656) | 0.616 | 0.032 |
| 5 | M2_GBM | 0.924 (0.905–0.942) | 0.922 | 0.002 |
| 5 | M3 | 0.914 (0.895–0.932) | 0.911 | 0.004 |

Paired difference, tau = 3 s.

| Comparison | Difference | 95% interval |
| --- | ---: | --- |
| M3 minus best_control (B1) | 0.266 | 0.238–0.295 |
| M3 minus B1 (B1) | 0.266 | 0.238–0.295 |

## 3.2 Alert time

Delay is the alert time minus the iasp91 P arrival. A pair with no alert is entered as +60 s. Hit rates count only pairs that alerted.

| Model | Median (s) | Q25 | Q75 | Hit ≤10 s | Hit ≤30 s | Hit ≤60 s | Fraction alerted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| M3 | 3.00 | 2.00 | 8.00 | 0.780 | 0.822 | 0.866 | 0.866 |
| B1 | 60.00 | 11.50 | 60.00 | 0.247 | 0.289 | 0.375 | 0.375 |
| log_rms | 60.00 | 60.00 | 60.00 | 0.021 | 0.021 | 0.021 | 0.021 |
| station_onehot | 60.00 | 60.00 | 60.00 | 0.199 | 0.199 | 0.199 | 0.199 |
| hour_of_day | 60.00 | 60.00 | 60.00 | 0.000 | 0.000 | 0.000 | 0.000 |
| day_of_week | 60.00 | 60.00 | 60.00 | 0.000 | 0.000 | 0.000 | 0.000 |

Median of (M3 delay − B1 delay): -35.00 s (95% interval -41.00 to -26.98).

## 3.3 False alarms per hour

| Model | Same-segment test | Day-offset test |
| --- | ---: | ---: |
| M3 | 0.626 | 0.688 |
| B1 | 0.712 | not run |
| log_rms | 2.751 | 2.888 |
| station_onehot | 24.231 | 24.344 |
| hour_of_day | 1.366 | 0.000 |
| day_of_week | 0.000 | 0.000 |

## 3.4 Strata and leave-one-station-out

| Stratum | AUC (95% interval) | Windows | Positives |
| --- | --- | ---: | ---: |
| distance:100_200 | 0.959 (0.927–0.984) | 8554 | 98 |
| distance:200_400 | 0.802 (0.771–0.831) | 35379 | 393 |
| distance:le100 | 0.984 (0.963–0.999) | 2957 | 31 |
| magnitude:ge4 | 0.887 (0.851–0.921) | 14379 | 156 |
| magnitude:lt4 | 0.822 (0.795–0.847) | 32511 | 366 |
| station:ARLS | 0.831 (0.775–0.884) | 6979 | 85 |
| station:BAET | 0.897 (0.860–0.932) | 9467 | 104 |
| station:BTLS | 0.780 (0.642–0.907) | 1735 | 18 |
| station:JNKS | 0.788 (0.731–0.844) | 7934 | 95 |
| station:SHLS | 0.897 (0.848–0.941) | 6786 | 71 |
| station:TARG | 0.826 (0.754–0.896) | 7324 | 77 |
| station:TLG | 0.783 (0.710–0.850) | 6665 | 72 |

| Held-out station | AUC | Windows | Positives |
| --- | ---: | ---: | ---: |
| ARLS | 0.821 | 22023 | 266 |
| BAET | 0.888 | 10556 | 116 |
| BTLS | 0.739 | 6547 | 70 |
| JNKS | 0.688 | 43556 | 556 |
| SHLS | 0.836 | 36103 | 417 |
| TARG | 0.883 | 36105 | 407 |
| TLG | 0.772 | 32838 | 380 |

## 3.5 Placebo and permutation

Placebo AUC: 0.512 (0.500–0.526).
Permutation AUC: 0.502 (0.484–0.521).

## Criteria

Overall: positive.
- c1_auc: 1
- c1_interval: 1
- c2_delay: 1
- c3_placebo: 1
- c3_permutation: 1
- c3: 1
- c4: 1
- c4_loso_ge_5: 1
- distance bins at or above 0.60: 3
- stations at or above 0.60 under leave-one-station-out: 7
