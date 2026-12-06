# Post-arrival detection tables

Every value is read from `results/v13_manifest.csv`.

## 3.1 ROC-AUC

| Tau (s) | Model | AUC (95% interval) | Seeds mean | Seed sd |
| ---: | --- | --- | ---: | ---: |
| 1 | M1 | 0.538 (0.525–0.551) | 0.534 | 0.011 |
| 1 | M2_GBM | 0.717 (0.685–0.745) | 0.714 | 0.003 |
| 1 | M2_raw | 0.670 (0.645–0.697) | 0.635 | 0.043 |
| 1 | M2_z | 0.704 (0.674–0.730) | 0.704 | 0.009 |
| 1 | M3 | 0.650 (0.622–0.677) | 0.650 | 0.003 |
| 10 | M1 | 0.684 (0.659–0.709) | 0.651 | 0.029 |
| 10 | M2_GBM | 0.967 (0.952–0.980) | 0.966 | 0.000 |
| 10 | M2_raw | 0.936 (0.920–0.952) | 0.934 | 0.004 |
| 10 | M2_z | 0.976 (0.962–0.987) | 0.975 | 0.001 |
| 10 | M3 | 0.957 (0.942–0.969) | 0.953 | 0.005 |
| 2 | M1 | 0.587 (0.566–0.607) | 0.573 | 0.016 |
| 2 | M2_GBM | 0.792 (0.763–0.819) | 0.790 | 0.003 |
| 2 | M2_raw | 0.738 (0.713–0.763) | 0.707 | 0.036 |
| 2 | M2_z | 0.788 (0.757–0.814) | 0.787 | 0.008 |
| 2 | M3 | 0.753 (0.730–0.777) | 0.747 | 0.013 |
| 3 | B1 | 0.574 (0.552–0.597) |  |  |
| 3 | B2_PhaseNet | 0.848 (0.825–0.869) |  |  |
| 3 | M1 | 0.590 (0.572–0.609) | 0.584 | 0.012 |
| 3 | M2_GBM | 0.878 (0.855–0.900) | 0.875 | 0.005 |
| 3 | M2_raw | 0.848 (0.826–0.869) | 0.797 | 0.069 |
| 3 | M2_z | 0.876 (0.853–0.897) | 0.875 | 0.001 |
| 3 | M3 | 0.841 (0.818–0.862) | 0.833 | 0.012 |
| 3 | M3_permutation | 0.502 (0.484–0.521) | 0.519 | 0.124 |
| 3 | M3_placebo | 0.512 (0.500–0.526) | 0.511 | 0.003 |
| 3 | day_of_week | 0.497 (0.489–0.506) |  |  |
| 3 | hour_of_day | 0.504 (0.490–0.519) |  |  |
| 3 | log_rms | 0.503 (0.494–0.513) |  |  |
| 3 | station_onehot | 0.510 (0.505–0.515) |  |  |
| 5 | M1 | 0.636 (0.613–0.656) | 0.616 | 0.032 |
| 5 | M2_GBM | 0.924 (0.905–0.942) | 0.922 | 0.002 |
| 5 | M2_raw | 0.872 (0.851–0.891) | 0.872 | 0.037 |
| 5 | M2_z | 0.937 (0.919–0.954) | 0.937 | 0.001 |
| 5 | M3 | 0.914 (0.895–0.932) | 0.911 | 0.004 |

Paired ROC-AUC difference against the best control and against B1. The best control was locked on the validation groups at tau = 3 s.

| Tau (s) | Comparison | Difference | 95% interval |
| ---: | --- | ---: | --- |
| 1 | M1_minus_B1 (B1) | -0.007 | -0.023–0.012 |
| 1 | M1_minus_best_control (B1) | -0.007 | -0.023–0.012 |
| 1 | M2_GBM_minus_B1 (B1) | 0.173 | 0.139–0.205 |
| 1 | M2_GBM_minus_best_control (B1) | 0.173 | 0.139–0.205 |
| 1 | M2_raw_minus_B1 (B1) | 0.126 | 0.098–0.156 |
| 1 | M2_raw_minus_best_control (B1) | 0.126 | 0.098–0.156 |
| 1 | M2_z_minus_B1 (B1) | 0.159 | 0.124–0.190 |
| 1 | M2_z_minus_best_control (B1) | 0.159 | 0.124–0.190 |
| 1 | M3_minus_B1 (B1) | 0.106 | 0.077–0.135 |
| 1 | M3_minus_best_control (B1) | 0.106 | 0.077–0.135 |
| 2 | M1_minus_B1 (B1) | 0.027 | 0.001–0.050 |
| 2 | M1_minus_best_control (B1) | 0.027 | 0.001–0.050 |
| 2 | M2_GBM_minus_B1 (B1) | 0.233 | 0.200–0.266 |
| 2 | M2_GBM_minus_best_control (B1) | 0.233 | 0.200–0.266 |
| 2 | M2_raw_minus_B1 (B1) | 0.178 | 0.150–0.208 |
| 2 | M2_raw_minus_best_control (B1) | 0.178 | 0.150–0.208 |
| 2 | M2_z_minus_B1 (B1) | 0.228 | 0.193–0.259 |
| 2 | M2_z_minus_best_control (B1) | 0.228 | 0.193–0.259 |
| 2 | M3_minus_B1 (B1) | 0.194 | 0.163–0.224 |
| 2 | M3_minus_best_control (B1) | 0.194 | 0.163–0.224 |
| 3 | M1_minus_B1 (B1) | 0.016 | -0.004–0.036 |
| 3 | M1_minus_best_control (B1) | 0.016 | -0.004–0.036 |
| 3 | M2_GBM_minus_B1 (B1) | 0.304 | 0.275–0.332 |
| 3 | M2_GBM_minus_best_control (B1) | 0.304 | 0.275–0.332 |
| 3 | M2_raw_minus_B1 (B1) | 0.274 | 0.247–0.302 |
| 3 | M2_raw_minus_best_control (B1) | 0.274 | 0.247–0.302 |
| 3 | M2_z_minus_B1 (B1) | 0.302 | 0.272–0.330 |
| 3 | M2_z_minus_best_control (B1) | 0.302 | 0.272–0.330 |
| 3 | M3_minus_B1 (B1) | 0.266 | 0.238–0.295 |
| 3 | M3_minus_B2_PhaseNet (B2_PhaseNet) | -0.007 | -0.027–0.012 |
| 3 | M3_minus_best_control (B1) | 0.266 | 0.238–0.295 |
| 5 | M1_minus_B1 (B1) | 0.030 | 0.011–0.049 |
| 5 | M1_minus_best_control (B1) | 0.030 | 0.011–0.049 |
| 5 | M2_GBM_minus_B1 (B1) | 0.318 | 0.293–0.345 |
| 5 | M2_GBM_minus_best_control (B1) | 0.318 | 0.293–0.345 |
| 5 | M2_raw_minus_B1 (B1) | 0.266 | 0.240–0.291 |
| 5 | M2_raw_minus_best_control (B1) | 0.266 | 0.240–0.291 |
| 5 | M2_z_minus_B1 (B1) | 0.331 | 0.304–0.359 |
| 5 | M2_z_minus_best_control (B1) | 0.331 | 0.304–0.359 |
| 5 | M3_minus_B1 (B1) | 0.308 | 0.282–0.335 |
| 5 | M3_minus_best_control (B1) | 0.308 | 0.282–0.335 |
| 10 | M1_minus_B1 (B1) | 0.036 | 0.014–0.058 |
| 10 | M1_minus_best_control (B1) | 0.036 | 0.014–0.058 |
| 10 | M2_GBM_minus_B1 (B1) | 0.319 | 0.295–0.346 |
| 10 | M2_GBM_minus_best_control (B1) | 0.319 | 0.295–0.346 |
| 10 | M2_raw_minus_B1 (B1) | 0.288 | 0.264–0.312 |
| 10 | M2_raw_minus_best_control (B1) | 0.288 | 0.264–0.312 |
| 10 | M2_z_minus_B1 (B1) | 0.328 | 0.302–0.355 |
| 10 | M2_z_minus_best_control (B1) | 0.328 | 0.302–0.355 |
| 10 | M3_minus_B1 (B1) | 0.309 | 0.284–0.335 |
| 10 | M3_minus_best_control (B1) | 0.309 | 0.284–0.335 |

## 3.2 Alert time

Delay is the alert time minus the iasp91 P arrival. A pair with no alert is entered as +60 s. Hit rates count only pairs that alerted.

| Model | Median (s) | Q25 | Q75 | Hit ≤10 s | Hit ≤30 s | Hit ≤60 s | Fraction alerted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| M3 | 3.00 | 2.00 | 8.00 | 0.780 | 0.822 | 0.866 | 0.866 |
| B1 | 60.00 | 11.50 | 60.00 | 0.247 | 0.289 | 0.375 | 0.375 |
| B2_PhaseNet | 7.00 | 2.00 | 60.00 | 0.534 | 0.563 | 0.573 | 0.573 |
| B2_EQTransformer | not run | | | | | | |
| log_rms | 60.00 | 60.00 | 60.00 | 0.021 | 0.021 | 0.021 | 0.021 |
| station_onehot | 60.00 | 60.00 | 60.00 | 0.199 | 0.199 | 0.199 | 0.199 |
| hour_of_day | 60.00 | 60.00 | 60.00 | 0.000 | 0.000 | 0.000 | 0.000 |
| day_of_week | 60.00 | 60.00 | 60.00 | 0.000 | 0.000 | 0.000 | 0.000 |

Median of (M3 delay − B1 delay): -35.00 s (95% interval -41.00 to -26.98).
Median of (M3 delay − PhaseNet delay): 0.00 s (95% interval -1.00 to 0.00).

## 3.3 False alarms per hour

| Model | Same-segment test | Day-offset test |
| --- | ---: | ---: |
| M3 | 0.626 | 0.688 |
| B1 | 0.712 | not run |
| B2_PhaseNet | 0.476 | not run |
| B2_EQTransformer | not run | not run |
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
## Other regions, tau = 3 s

Each region uses the multi-region split already stored with its segments. A missing row was not run.

| Region | Model | AUC (95% interval) |
| --- | --- | --- |
| northern_chile | B1 | 0.920 (0.885–0.950) |
| northern_chile | M3 | 0.952 (0.921–0.978) |
| northern_chile | log_rms | 0.703 (0.652–0.758) |
| northern_chile | station_onehot | 0.508 (0.494–0.522) |
| turkey | B1 | 0.698 (0.643–0.755) |
| turkey | M3 | 0.904 (0.863–0.937) |
| turkey | log_rms | 0.458 (0.423–0.487) |
| turkey | station_onehot | 0.503 (0.499–0.509) |

northern_chile, M3_minus_B1 (B1): 0.032 (95% interval -0.002–0.068).
northern_chile, M3_minus_best_control (B1): 0.032 (95% interval -0.002–0.068).
turkey, M3_minus_B1 (B1): 0.206 (95% interval 0.147–0.261).
turkey, M3_minus_best_control (B1): 0.206 (95% interval 0.147–0.261).

