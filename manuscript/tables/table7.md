| Region | Model | AUC (95% CI) | Best control | Paired difference (95% CI) | Minimum effect | Test groups | Positives |
|---|---|---|---|---|---|---|---|
| Chile | M1 | 0.531 (0.493–0.570) | log_rms | 0.014 (−0.010–0.046) | no | 96 | 98 |
| Chile | M2 TCN | 0.518 (0.496–0.545) | log_rms | 0.002 (−0.039–0.050) | no | 96 | 98 |
| Chile | M2 gradient boosting | 0.542 (0.486–0.601) | log_rms | 0.026 (−0.038–0.092) | no | 96 | 98 |
| Anza | M1 | 0.504 (0.451–0.557) | station_onehot | −0.024 (−0.081–0.035) | no | 44 | 84 |
| Anza | M2 TCN | 0.507 (0.444–0.569) | station_onehot | −0.020 (−0.082–0.041) | no | 44 | 84 |
| Anza | M2 gradient boosting | 0.481 (0.420–0.546) | station_onehot | −0.046 (−0.107–0.020) | no | 44 | 84 |
| Turkey | M1 | 0.502 (0.473–0.533) | log_rms | −0.006 (−0.049–0.038) | no | 82 | 113 |
| Turkey | M2 TCN | 0.508 (0.482–0.538) | log_rms | −0.000 (−0.036–0.037) | no | 82 | 113 |
| Turkey | M2 gradient boosting | 0.485 (0.437–0.532) | log_rms | −0.022 (−0.073–0.027) | no | 82 | 113 |

Table 7. Within-region ROC-AUC at g = 10 s. The interval is a group bootstrap of the seed-averaged score. The paired difference is the model minus its best control. Minimum effect requires a difference of at least 0.03 and a lower interval bound above zero.

| Region | Control | AUC (95% CI) | Outside ±0.02 margin |
|---|---|---|---|
| Chile | placebo | 0.550 (0.523–0.580) | yes |
| Anza | station onehot | 0.527 (0.509–0.544) | yes |
| Anza | day of week | 0.466 (0.414–0.518) | yes |
| Anza | placebo | 0.536 (0.501–0.566) | yes |
| Anza | permutation | 0.471 (0.430–0.512) | yes |
| Turkey | hour of day | 0.477 (0.450–0.501) | yes |

Controls at g = 10 s whose AUC is outside the ±0.02 margin around 0.5. Calendar controls are hour of day and day of week. The exploratory baselines “minutes from segment start to window end” and “minutes from window end to origin” were not run for Chile or Anza.
