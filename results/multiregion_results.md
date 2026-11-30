# Multi-region results

Provenance is in `results/multiregion_provenance.md`. The first waveform request is later than the plan commit and the amendment commit.

## Kazakhstan refit label for zero-shot

Zero-shot uses a refit of the Kazakhstan/Kyrgyzstan M1 at g = 10 s. The refit reproduces AUC 0.510 (0.502-0.519).

## Readable segments and test counts

| region | readable_files | fetch_rows | pairs_with_primary_window | test_groups | test_events | test_pos_events | test_windows | loss_pairs |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| northern_chile | 2097 | 3401 | 590 | 96 | 97 | 97 | 8091 | 2811 |
| anza_california | 889 | 1542 | 517 | 44 | 47 | 47 | 5618 | 1025 |
| turkey | 807 | 920 | 622 | 82 | 84 | 84 | 11049 | 298 |

## Outcome

northern_chile: no model exceeded the best control by the minimum-effect rule (realized power at AUC 0.55 is 0.42).

anza_california: no model exceeded the best control by the minimum-effect rule (realized power at AUC 0.55 is 0.37).

Turkey: inconclusive. The pre-declared power at AUC 0.55 is 0.45, and the realized power is 0.42. A null here is not reported as absence of a signal.

Note: northern_chile M2_tcn vs permutation has min_effect=True (delta 0.036, 0.001 to 0.070), but that control is not the best control, so the claim rule is not met.

Placebo northern_chile: AUC 0.550 is outside the +/-0.02 margin. Placebo AUC exceeds the +/-0.02 margin. Placebo windows are earlier segments of the same downloaded files as the g=10 positives. A separation there can arise from station or ambient structure that is shared within a file and is not evidence of anticipation at g = 10 s.

Placebo anza_california: AUC 0.536 is outside the +/-0.02 margin. Placebo AUC exceeds the +/-0.02 margin. Placebo windows are earlier segments of the same downloaded files as the g=10 positives. A separation there can arise from station or ambient structure that is shared within a file and is not evidence of anticipation at g = 10 s.

Outcome: mixed or underpowered. No model exceeded the best control by the minimum effect in any region; every region had power <= 0.42 at AUC 0.55, so the within-region results are inconclusive rather than evidence of absence.

ComCat is incomplete below magnitude 3 in Chile and in Turkey. That incompleteness weakens the small-event exclusion. It is a limitation.

## Primary table, g = 10 s, within region

| region | model | auc | boot_p2.5 | boot_p97.5 | n_seeds | n_test | n_pos | n_groups | n_events |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| northern_chile | M1 | 0.5311 | 0.4935 | 0.5703 | 5 | 8091 | 98 | 96 | 97 |
| northern_chile | M2_tcn | 0.5183 | 0.4959 | 0.5454 | 5 | 8091 | 98 | 96 | 97 |
| northern_chile | M2_gbm | 0.5424 | 0.4860 | 0.6012 | 5 | 8091 | 98 | 96 | 97 |
| anza_california | M1 | 0.5035 | 0.4506 | 0.5571 | 5 | 5618 | 84 | 44 | 47 |
| anza_california | M2_tcn | 0.5072 | 0.4441 | 0.5692 | 5 | 5618 | 84 | 44 | 47 |
| anza_california | M2_gbm | 0.4813 | 0.4201 | 0.5462 | 5 | 5618 | 84 | 44 | 47 |
| turkey | M1 | 0.5015 | 0.4733 | 0.5331 | 5 | 11049 | 113 | 82 | 84 |
| turkey | M2_tcn | 0.5076 | 0.4819 | 0.5381 | 5 | 11049 | 113 | 82 | 84 |
| turkey | M2_gbm | 0.4852 | 0.4371 | 0.5319 | 5 | 11049 | 113 | 82 | 84 |

## Paired difference against the controls, g = 10 s

| region | experiment | model | g | control | model_auc | control_auc | delta | delta_p2.5 | delta_p97.5 | min_effect | best_control |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| northern_chile | within | M1 | 10 | station_onehot | 0.5311 | 0.5062 | 0.0249 | -0.0125 | 0.0647 | False |  |
| northern_chile | within | M1 | 10 | log_rms | 0.5311 | 0.5166 | 0.0145 | -0.0103 | 0.0456 | False | True |
| northern_chile | within | M1 | 10 | hour_of_day | 0.5311 | 0.5105 | 0.0206 | -0.0236 | 0.0622 | False |  |
| northern_chile | within | M1 | 10 | day_of_week | 0.5311 | 0.5003 | 0.0307 | -0.0072 | 0.0736 | False |  |
| northern_chile | within | M1 | 10 | permutation | 0.5311 | 0.4825 | 0.0485 | -0.0057 | 0.1071 | False |  |
| northern_chile | within | M2_tcn | 10 | station_onehot | 0.5183 | 0.5062 | 0.0121 | -0.0110 | 0.0366 | False |  |
| northern_chile | within | M2_tcn | 10 | log_rms | 0.5183 | 0.5166 | 0.0017 | -0.0390 | 0.0498 | False | True |
| northern_chile | within | M2_tcn | 10 | hour_of_day | 0.5183 | 0.5105 | 0.0078 | -0.0212 | 0.0367 | False |  |
| northern_chile | within | M2_tcn | 10 | day_of_week | 0.5183 | 0.5003 | 0.0180 | -0.0171 | 0.0585 | False |  |
| northern_chile | within | M2_tcn | 10 | permutation | 0.5183 | 0.4825 | 0.0358 | 0.0014 | 0.0698 | True |  |
| northern_chile | within | M2_gbm | 10 | station_onehot | 0.5424 | 0.5062 | 0.0363 | -0.0212 | 0.0936 | False |  |
| northern_chile | within | M2_gbm | 10 | log_rms | 0.5424 | 0.5166 | 0.0259 | -0.0377 | 0.0922 | False | True |
| northern_chile | within | M2_gbm | 10 | hour_of_day | 0.5424 | 0.5105 | 0.0320 | -0.0270 | 0.0893 | False |  |
| northern_chile | within | M2_gbm | 10 | day_of_week | 0.5424 | 0.5003 | 0.0421 | -0.0201 | 0.1077 | False |  |
| northern_chile | within | M2_gbm | 10 | permutation | 0.5424 | 0.4825 | 0.0599 | -0.0083 | 0.1316 | False |  |
| anza_california | within | M1 | 10 | station_onehot | 0.5035 | 0.5272 | -0.0236 | -0.0813 | 0.0354 | False | True |
| anza_california | within | M1 | 10 | log_rms | 0.5035 | 0.5151 | -0.0116 | -0.0553 | 0.0340 | False |  |
| anza_california | within | M1 | 10 | hour_of_day | 0.5035 | 0.5011 | 0.0024 | -0.0628 | 0.0790 | False |  |
| anza_california | within | M1 | 10 | day_of_week | 0.5035 | 0.4665 | 0.0371 | -0.0092 | 0.0875 | False |  |
| anza_california | within | M1 | 10 | permutation | 0.5035 | 0.4711 | 0.0325 | -0.0139 | 0.0866 | False |  |
| anza_california | within | M2_tcn | 10 | station_onehot | 0.5072 | 0.5272 | -0.0200 | -0.0817 | 0.0408 | False | True |
| anza_california | within | M2_tcn | 10 | log_rms | 0.5072 | 0.5151 | -0.0079 | -0.0710 | 0.0540 | False |  |
| anza_california | within | M2_tcn | 10 | hour_of_day | 0.5072 | 0.5011 | 0.0060 | -0.0488 | 0.0661 | False |  |
| anza_california | within | M2_tcn | 10 | day_of_week | 0.5072 | 0.4665 | 0.0407 | -0.0247 | 0.1088 | False |  |
| anza_california | within | M2_tcn | 10 | permutation | 0.5072 | 0.4711 | 0.0361 | -0.0315 | 0.0980 | False |  |
| anza_california | within | M2_gbm | 10 | station_onehot | 0.4813 | 0.5272 | -0.0459 | -0.1070 | 0.0195 | False | True |
| anza_california | within | M2_gbm | 10 | log_rms | 0.4813 | 0.5151 | -0.0339 | -0.0912 | 0.0262 | False |  |
| anza_california | within | M2_gbm | 10 | hour_of_day | 0.4813 | 0.5011 | -0.0199 | -0.0962 | 0.0657 | False |  |
| anza_california | within | M2_gbm | 10 | day_of_week | 0.4813 | 0.4665 | 0.0148 | -0.0483 | 0.0741 | False |  |
| anza_california | within | M2_gbm | 10 | permutation | 0.4813 | 0.4711 | 0.0102 | -0.0497 | 0.0715 | False |  |
| turkey | within | M1 | 10 | station_onehot | 0.5015 | 0.5026 | -0.0010 | -0.0302 | 0.0313 | False |  |
| turkey | within | M1 | 10 | log_rms | 0.5015 | 0.5077 | -0.0062 | -0.0489 | 0.0378 | False | True |
| turkey | within | M1 | 10 | hour_of_day | 0.5015 | 0.4767 | 0.0248 | -0.0021 | 0.0563 | False |  |
| turkey | within | M1 | 10 | day_of_week | 0.5015 | 0.4837 | 0.0179 | -0.0097 | 0.0487 | False |  |
| turkey | within | M1 | 10 | permutation | 0.5015 | 0.5000 | 0.0015 | -0.0267 | 0.0331 | False |  |
| turkey | within | M2_tcn | 10 | station_onehot | 0.5076 | 0.5026 | 0.0051 | -0.0224 | 0.0354 | False |  |
| turkey | within | M2_tcn | 10 | log_rms | 0.5076 | 0.5077 | -0.0001 | -0.0361 | 0.0370 | False | True |
| turkey | within | M2_tcn | 10 | hour_of_day | 0.5076 | 0.4767 | 0.0309 | -0.0042 | 0.0692 | False |  |
| turkey | within | M2_tcn | 10 | day_of_week | 0.5076 | 0.4837 | 0.0240 | -0.0010 | 0.0529 | False |  |
| turkey | within | M2_tcn | 10 | permutation | 0.5076 | 0.5000 | 0.0076 | -0.0181 | 0.0381 | False |  |
| turkey | within | M2_gbm | 10 | station_onehot | 0.4852 | 0.5026 | -0.0173 | -0.0636 | 0.0289 | False |  |
| turkey | within | M2_gbm | 10 | log_rms | 0.4852 | 0.5077 | -0.0225 | -0.0729 | 0.0267 | False | True |
| turkey | within | M2_gbm | 10 | hour_of_day | 0.4852 | 0.4767 | 0.0085 | -0.0444 | 0.0659 | False |  |
| turkey | within | M2_gbm | 10 | day_of_week | 0.4852 | 0.4837 | 0.0016 | -0.0488 | 0.0538 | False |  |
| turkey | within | M2_gbm | 10 | permutation | 0.4852 | 0.5000 | -0.0148 | -0.0629 | 0.0319 | False |  |

## AUC against lead

g = 0 is the detection-at-arrival check.

| region | experiment | model | g | auc | boot_p2.5 | boot_p97.5 | n_groups |
| --- | --- | --- | --- | --- | --- | --- | --- |
| anza_california | within | M1 | 0 | 0.5764 | 0.5154 | 0.6442 | 44 |
| anza_california | within | M1 | 10 | 0.5035 | 0.4506 | 0.5571 | 44 |
| anza_california | within | M1 | 30 | 0.4905 | 0.4470 | 0.5335 | 44 |
| anza_california | within | M1 | 60 | 0.4885 | 0.4496 | 0.5315 | 44 |
| anza_california | within | M2_gbm | 0 | 0.8242 | 0.7543 | 0.8893 | 44 |
| anza_california | within | M2_gbm | 10 | 0.4813 | 0.4201 | 0.5462 | 44 |
| anza_california | within | M2_gbm | 30 | 0.4749 | 0.4160 | 0.5361 | 44 |
| anza_california | within | M2_gbm | 60 | 0.5112 | 0.4447 | 0.5867 | 44 |
| anza_california | within | M2_tcn | 0 | 0.7605 | 0.6880 | 0.8334 | 44 |
| anza_california | within | M2_tcn | 10 | 0.5072 | 0.4441 | 0.5692 | 44 |
| anza_california | within | M2_tcn | 30 | 0.5277 | 0.4898 | 0.5822 | 44 |
| anza_california | within | M2_tcn | 60 | 0.4946 | 0.4611 | 0.5282 | 44 |
| anza_california | zeroshot | M1 | 0 | 0.5853 | 0.5301 | 0.6476 | 44 |
| anza_california | zeroshot | M1 | 10 | 0.5159 | 0.4714 | 0.5579 | 44 |
| anza_california | zeroshot | M1 | 30 | 0.5198 | 0.4746 | 0.5661 | 44 |
| anza_california | zeroshot | M1 | 60 | 0.5159 | 0.4737 | 0.5557 | 44 |
| anza_california | zeroshot | M2_gbm | 0 | 0.6779 | 0.6017 | 0.7508 | 44 |
| anza_california | zeroshot | M2_gbm | 10 | 0.5526 | 0.4945 | 0.6158 | 44 |
| anza_california | zeroshot | M2_gbm | 30 | 0.5024 | 0.4508 | 0.5606 | 44 |
| anza_california | zeroshot | M2_gbm | 60 | 0.4803 | 0.4206 | 0.5402 | 44 |
| anza_california | zeroshot | M2_tcn | 0 | 0.7343 | 0.6684 | 0.8043 | 44 |
| anza_california | zeroshot | M2_tcn | 10 | 0.5179 | 0.4777 | 0.5584 | 44 |
| anza_california | zeroshot | M2_tcn | 30 | 0.5108 | 0.4736 | 0.5484 | 44 |
| anza_california | zeroshot | M2_tcn | 60 | 0.4968 | 0.4654 | 0.5279 | 44 |
| northern_chile | within | M1 | 0 | 0.6637 | 0.6049 | 0.7213 | 96 |
| northern_chile | within | M1 | 10 | 0.5311 | 0.4935 | 0.5703 | 96 |
| northern_chile | within | M1 | 30 | 0.5394 | 0.5073 | 0.5752 | 96 |
| northern_chile | within | M1 | 60 | 0.5426 | 0.5101 | 0.5771 | 96 |
| northern_chile | within | M2_gbm | 0 | 0.7404 | 0.6708 | 0.8068 | 96 |
| northern_chile | within | M2_gbm | 10 | 0.5424 | 0.4860 | 0.6012 | 96 |
| northern_chile | within | M2_gbm | 30 | 0.5155 | 0.4590 | 0.5693 | 96 |
| northern_chile | within | M2_gbm | 60 | 0.5445 | 0.4860 | 0.5997 | 96 |
| northern_chile | within | M2_tcn | 0 | 0.6158 | 0.5726 | 0.6611 | 96 |
| northern_chile | within | M2_tcn | 10 | 0.5183 | 0.4959 | 0.5454 | 96 |
| northern_chile | within | M2_tcn | 30 | 0.5139 | 0.4924 | 0.5395 | 96 |
| northern_chile | within | M2_tcn | 60 | 0.4982 | 0.4763 | 0.5231 | 96 |
| northern_chile | zeroshot | M1 | 0 | 0.5899 | 0.5478 | 0.6340 | 96 |
| northern_chile | zeroshot | M1 | 10 | 0.5422 | 0.5128 | 0.5740 | 96 |
| northern_chile | zeroshot | M1 | 30 | 0.5441 | 0.5122 | 0.5778 | 96 |
| northern_chile | zeroshot | M1 | 60 | 0.5362 | 0.5040 | 0.5674 | 96 |
| northern_chile | zeroshot | M2_gbm | 0 | 0.6072 | 0.5481 | 0.6662 | 96 |
| northern_chile | zeroshot | M2_gbm | 10 | 0.4911 | 0.4384 | 0.5388 | 96 |
| northern_chile | zeroshot | M2_gbm | 30 | 0.5040 | 0.4510 | 0.5537 | 96 |
| northern_chile | zeroshot | M2_gbm | 60 | 0.4726 | 0.4272 | 0.5197 | 96 |
| northern_chile | zeroshot | M2_tcn | 0 | 0.5621 | 0.5366 | 0.5914 | 96 |
| northern_chile | zeroshot | M2_tcn | 10 | 0.5133 | 0.4965 | 0.5341 | 96 |
| northern_chile | zeroshot | M2_tcn | 30 | 0.5133 | 0.4944 | 0.5362 | 96 |
| northern_chile | zeroshot | M2_tcn | 60 | 0.5002 | 0.4817 | 0.5192 | 96 |
| turkey | within | M1 | 0 | 0.5148 | 0.4815 | 0.5517 | 82 |
| turkey | within | M1 | 10 | 0.5015 | 0.4733 | 0.5331 | 82 |
| turkey | within | M1 | 30 | 0.5070 | 0.4817 | 0.5344 | 82 |
| turkey | within | M1 | 60 | 0.5084 | 0.4796 | 0.5399 | 82 |
| turkey | within | M2_gbm | 0 | 0.6166 | 0.5662 | 0.6686 | 82 |
| turkey | within | M2_gbm | 10 | 0.4852 | 0.4371 | 0.5319 | 82 |
| turkey | within | M2_gbm | 30 | 0.4790 | 0.4274 | 0.5269 | 82 |
| turkey | within | M2_gbm | 60 | 0.4960 | 0.4519 | 0.5438 | 82 |
| turkey | within | M2_tcn | 0 | 0.5770 | 0.5397 | 0.6198 | 82 |
| turkey | within | M2_tcn | 10 | 0.5076 | 0.4819 | 0.5381 | 82 |
| turkey | within | M2_tcn | 30 | 0.5092 | 0.4768 | 0.5417 | 82 |
| turkey | within | M2_tcn | 60 | 0.5108 | 0.4807 | 0.5453 | 82 |
| turkey | zeroshot | M1 | 0 | 0.5340 | 0.5061 | 0.5651 | 82 |
| turkey | zeroshot | M1 | 10 | 0.5004 | 0.4794 | 0.5200 | 82 |
| turkey | zeroshot | M1 | 30 | 0.5095 | 0.4873 | 0.5350 | 82 |
| turkey | zeroshot | M1 | 60 | 0.5110 | 0.4866 | 0.5367 | 82 |
| turkey | zeroshot | M2_gbm | 0 | 0.5729 | 0.5160 | 0.6342 | 82 |
| turkey | zeroshot | M2_gbm | 10 | 0.5158 | 0.4593 | 0.5728 | 82 |
| turkey | zeroshot | M2_gbm | 30 | 0.4815 | 0.4346 | 0.5274 | 82 |
| turkey | zeroshot | M2_gbm | 60 | 0.4967 | 0.4465 | 0.5481 | 82 |
| turkey | zeroshot | M2_tcn | 0 | 0.5675 | 0.5283 | 0.6125 | 82 |
| turkey | zeroshot | M2_tcn | 10 | 0.5074 | 0.4811 | 0.5366 | 82 |
| turkey | zeroshot | M2_tcn | 30 | 0.5016 | 0.4737 | 0.5310 | 82 |
| turkey | zeroshot | M2_tcn | 60 | 0.5097 | 0.4780 | 0.5445 | 82 |

## Controls

| region | experiment | model | g | auc | boot_p2.5 | boot_p97.5 | auc_seed_mean | auc_seed_std | n_seeds | n_test | n_pos | n_groups | n_events | within_margin |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| northern_chile | within | station_onehot | 10 | 0.5062 | 0.4928 | 0.5203 | 0.5062 | 0.0000 | 1 | 8091 | 98 | 96 | 97 | True |
| northern_chile | within | station_onehot | 0 | 0.5062 | 0.4928 | 0.5203 | 0.5062 | 0.0000 | 1 | 8091 | 98 | 96 | 97 | True |
| northern_chile | within | station_onehot | 30 | 0.5062 | 0.4928 | 0.5203 | 0.5062 | 0.0000 | 1 | 8091 | 98 | 96 | 97 | True |
| northern_chile | within | station_onehot | 60 | 0.5062 | 0.4928 | 0.5203 | 0.5062 | 0.0000 | 1 | 8091 | 98 | 96 | 97 | True |
| northern_chile | within | log_rms | 10 | 0.5166 | 0.4872 | 0.5456 | 0.5166 | 0.0000 | 1 | 8091 | 98 | 96 | 97 | True |
| northern_chile | within | log_rms | 0 | 0.4735 | 0.4328 | 0.5101 | 0.4735 | 0.0000 | 1 | 8091 | 98 | 96 | 97 | False |
| northern_chile | within | log_rms | 30 | 0.5163 | 0.4855 | 0.5457 | 0.5163 | 0.0000 | 1 | 8091 | 98 | 96 | 97 | True |
| northern_chile | within | log_rms | 60 | 0.5258 | 0.4964 | 0.5561 | 0.5258 | 0.0000 | 1 | 8091 | 98 | 96 | 97 | False |
| northern_chile | within | hour_of_day | 10 | 0.5105 | 0.4867 | 0.5368 | 0.5105 | 0.0000 | 1 | 8091 | 98 | 96 | 97 | True |
| northern_chile | within | hour_of_day | 0 | 0.5109 | 0.4870 | 0.5372 | 0.5109 | 0.0000 | 1 | 8091 | 98 | 96 | 97 | True |
| northern_chile | within | hour_of_day | 30 | 0.5102 | 0.4864 | 0.5367 | 0.5102 | 0.0000 | 1 | 8091 | 98 | 96 | 97 | True |
| northern_chile | within | hour_of_day | 60 | 0.5102 | 0.4867 | 0.5365 | 0.5102 | 0.0000 | 1 | 8091 | 98 | 96 | 97 | True |
| northern_chile | within | day_of_week | 10 | 0.5003 | 0.4800 | 0.5194 | 0.5003 | 0.0000 | 1 | 8091 | 98 | 96 | 97 | True |
| northern_chile | within | day_of_week | 0 | 0.5003 | 0.4800 | 0.5194 | 0.5003 | 0.0000 | 1 | 8091 | 98 | 96 | 97 | True |
| northern_chile | within | day_of_week | 30 | 0.5003 | 0.4800 | 0.5194 | 0.5003 | 0.0000 | 1 | 8091 | 98 | 96 | 97 | True |
| northern_chile | within | day_of_week | 60 | 0.5003 | 0.4800 | 0.5194 | 0.5003 | 0.0000 | 1 | 8091 | 98 | 96 | 97 | True |
| northern_chile | within | placebo | 10 | 0.5496 | 0.5231 | 0.5800 | 0.5369 | 0.0123 | 5 | 8091 | 98 | 96 | 97 | False |
| northern_chile | within | permutation | 10 | 0.4825 | 0.4546 | 0.5108 | 0.4886 | 0.0181 | 5 | 8091 | 98 | 96 | 97 | True |
| anza_california | within | station_onehot | 10 | 0.5272 | 0.5093 | 0.5440 | 0.5272 | 0.0000 | 1 | 5618 | 84 | 44 | 47 | False |
| anza_california | within | station_onehot | 0 | 0.5272 | 0.5093 | 0.5440 | 0.5272 | 0.0000 | 1 | 5618 | 84 | 44 | 47 | False |
| anza_california | within | station_onehot | 30 | 0.5272 | 0.5093 | 0.5440 | 0.5272 | 0.0000 | 1 | 5618 | 84 | 44 | 47 | False |
| anza_california | within | station_onehot | 60 | 0.5272 | 0.5093 | 0.5440 | 0.5272 | 0.0000 | 1 | 5618 | 84 | 44 | 47 | False |
| anza_california | within | log_rms | 10 | 0.5151 | 0.4712 | 0.5590 | 0.5151 | 0.0000 | 1 | 5618 | 84 | 44 | 47 | True |
| anza_california | within | log_rms | 0 | 0.4767 | 0.4166 | 0.5295 | 0.4767 | 0.0000 | 1 | 5618 | 84 | 44 | 47 | False |
| anza_california | within | log_rms | 30 | 0.5145 | 0.4696 | 0.5583 | 0.5145 | 0.0000 | 1 | 5618 | 84 | 44 | 47 | True |
| anza_california | within | log_rms | 60 | 0.5140 | 0.4705 | 0.5580 | 0.5140 | 0.0000 | 1 | 5618 | 84 | 44 | 47 | True |
| anza_california | within | hour_of_day | 10 | 0.5011 | 0.4466 | 0.5512 | 0.5011 | 0.0000 | 1 | 5618 | 84 | 44 | 47 | True |
| anza_california | within | hour_of_day | 0 | 0.5012 | 0.4465 | 0.5509 | 0.5012 | 0.0000 | 1 | 5618 | 84 | 44 | 47 | True |
| anza_california | within | hour_of_day | 30 | 0.5014 | 0.4472 | 0.5514 | 0.5014 | 0.0000 | 1 | 5618 | 84 | 44 | 47 | True |
| anza_california | within | hour_of_day | 60 | 0.5016 | 0.4466 | 0.5506 | 0.5016 | 0.0000 | 1 | 5618 | 84 | 44 | 47 | True |
| anza_california | within | day_of_week | 10 | 0.4665 | 0.4135 | 0.5183 | 0.4665 | 0.0000 | 1 | 5618 | 84 | 44 | 47 | False |
| anza_california | within | day_of_week | 0 | 0.4665 | 0.4135 | 0.5183 | 0.4665 | 0.0000 | 1 | 5618 | 84 | 44 | 47 | False |
| anza_california | within | day_of_week | 30 | 0.4665 | 0.4135 | 0.5183 | 0.4665 | 0.0000 | 1 | 5618 | 84 | 44 | 47 | False |
| anza_california | within | day_of_week | 60 | 0.4665 | 0.4135 | 0.5183 | 0.4665 | 0.0000 | 1 | 5618 | 84 | 44 | 47 | False |
| anza_california | within | placebo | 10 | 0.5357 | 0.5006 | 0.5655 | 0.5140 | 0.0126 | 5 | 5615 | 81 | 43 | 46 | False |
| anza_california | within | permutation | 10 | 0.4711 | 0.4299 | 0.5122 | 0.5007 | 0.0057 | 5 | 5618 | 84 | 44 | 47 | False |
| turkey | within | station_onehot | 10 | 0.5026 | 0.4989 | 0.5080 | 0.5026 | 0.0000 | 1 | 11049 | 113 | 82 | 84 | True |
| turkey | within | station_onehot | 0 | 0.5026 | 0.4989 | 0.5080 | 0.5026 | 0.0000 | 1 | 11049 | 113 | 82 | 84 | True |
| turkey | within | station_onehot | 30 | 0.5026 | 0.4989 | 0.5080 | 0.5026 | 0.0000 | 1 | 11049 | 113 | 82 | 84 | True |
| turkey | within | station_onehot | 60 | 0.5026 | 0.4989 | 0.5080 | 0.5026 | 0.0000 | 1 | 11049 | 113 | 82 | 84 | True |
| turkey | within | log_rms | 10 | 0.5077 | 0.4873 | 0.5276 | 0.5077 | 0.0000 | 1 | 11049 | 113 | 82 | 84 | True |
| turkey | within | log_rms | 0 | 0.5058 | 0.4850 | 0.5260 | 0.5058 | 0.0000 | 1 | 11049 | 113 | 82 | 84 | True |
| turkey | within | log_rms | 30 | 0.5067 | 0.4854 | 0.5270 | 0.5067 | 0.0000 | 1 | 11049 | 113 | 82 | 84 | True |
| turkey | within | log_rms | 60 | 0.5056 | 0.4841 | 0.5263 | 0.5056 | 0.0000 | 1 | 11049 | 113 | 82 | 84 | True |
| turkey | within | hour_of_day | 10 | 0.4767 | 0.4500 | 0.5006 | 0.4767 | 0.0000 | 1 | 11049 | 113 | 82 | 84 | False |
| turkey | within | hour_of_day | 0 | 0.4767 | 0.4498 | 0.5007 | 0.4767 | 0.0000 | 1 | 11049 | 113 | 82 | 84 | False |
| turkey | within | hour_of_day | 30 | 0.4768 | 0.4502 | 0.5007 | 0.4768 | 0.0000 | 1 | 11049 | 113 | 82 | 84 | False |
| turkey | within | hour_of_day | 60 | 0.4770 | 0.4507 | 0.5006 | 0.4770 | 0.0000 | 1 | 11049 | 113 | 82 | 84 | False |
| turkey | within | day_of_week | 10 | 0.4837 | 0.4684 | 0.4948 | 0.4837 | 0.0000 | 1 | 11049 | 113 | 82 | 84 | True |
| turkey | within | day_of_week | 0 | 0.4837 | 0.4684 | 0.4948 | 0.4837 | 0.0000 | 1 | 11049 | 113 | 82 | 84 | True |
| turkey | within | day_of_week | 30 | 0.4837 | 0.4684 | 0.4948 | 0.4837 | 0.0000 | 1 | 11049 | 113 | 82 | 84 | True |
| turkey | within | day_of_week | 60 | 0.4837 | 0.4684 | 0.4948 | 0.4837 | 0.0000 | 1 | 11049 | 113 | 82 | 84 | True |
| turkey | within | placebo | 10 | 0.5061 | 0.4927 | 0.5220 | 0.5019 | 0.0026 | 5 | 11049 | 113 | 82 | 84 | True |
| turkey | within | permutation | 10 | 0.5000 | 0.5000 | 0.5000 | 0.5030 | 0.0042 | 5 | 11049 | 113 | 82 | 84 | True |

## Strata

| region | experiment | model | g | stratum | auc | boot_p2.5 | boot_p97.5 | n | n_pos | n_groups |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| northern_chile | within | M1 | 10 | 3<=M<4 | 0.6626 | 0.4054 | 0.8830 | 496 | 6 | 6 |
| northern_chile | within | M1 | 10 | M>=4 | 0.5248 | 0.4879 | 0.5636 | 7595 | 92 | 90 |
| northern_chile | within | M1 | 10 | 0-200 km | 0.5381 | 0.4551 | 0.6293 | 2118 | 26 | 26 |
| northern_chile | within | M1 | 10 | 200-400 km | 0.5279 | 0.4804 | 0.5765 | 5973 | 72 | 70 |
| northern_chile | within | M1 | 0 | 3<=M<4 | 0.6946 | 0.3888 | 0.9353 | 496 | 6 | 6 |
| northern_chile | within | M1 | 0 | M>=4 | 0.6624 | 0.6033 | 0.7225 | 7595 | 92 | 90 |
| northern_chile | within | M1 | 0 | 0-200 km | 0.7766 | 0.6739 | 0.8759 | 2118 | 26 | 26 |
| northern_chile | within | M1 | 0 | 200-400 km | 0.6197 | 0.5552 | 0.6887 | 5973 | 72 | 70 |
| northern_chile | within | M2_tcn | 10 | 3<=M<4 | 0.5714 | 0.3819 | 0.8203 | 496 | 6 | 6 |
| northern_chile | within | M2_tcn | 10 | M>=4 | 0.5153 | 0.4937 | 0.5397 | 7595 | 92 | 90 |
| northern_chile | within | M2_tcn | 10 | 0-200 km | 0.5396 | 0.4971 | 0.6008 | 2118 | 26 | 26 |
| northern_chile | within | M2_tcn | 10 | 200-400 km | 0.5090 | 0.4821 | 0.5391 | 5973 | 72 | 70 |
| northern_chile | within | M2_tcn | 0 | 3<=M<4 | 0.6588 | 0.5814 | 0.8417 | 496 | 6 | 6 |
| northern_chile | within | M2_tcn | 0 | M>=4 | 0.6133 | 0.5728 | 0.6619 | 7595 | 92 | 90 |
| northern_chile | within | M2_tcn | 0 | 0-200 km | 0.6614 | 0.5797 | 0.7683 | 2118 | 26 | 26 |
| northern_chile | within | M2_tcn | 0 | 200-400 km | 0.6045 | 0.5581 | 0.6562 | 5973 | 72 | 70 |
| northern_chile | within | M2_gbm | 10 | 3<=M<4 | 0.6034 | 0.3764 | 0.8425 | 496 | 6 | 6 |
| northern_chile | within | M2_gbm | 10 | M>=4 | 0.5383 | 0.4815 | 0.5953 | 7595 | 92 | 90 |
| northern_chile | within | M2_gbm | 10 | 0-200 km | 0.5298 | 0.4239 | 0.6442 | 2118 | 26 | 26 |
| northern_chile | within | M2_gbm | 10 | 200-400 km | 0.5469 | 0.4833 | 0.6069 | 5973 | 72 | 70 |
| northern_chile | within | M2_gbm | 0 | 3<=M<4 | 0.8500 | 0.7022 | 0.9945 | 496 | 6 | 6 |
| northern_chile | within | M2_gbm | 0 | M>=4 | 0.7333 | 0.6594 | 0.8065 | 7595 | 92 | 90 |
| northern_chile | within | M2_gbm | 0 | 0-200 km | 0.6907 | 0.5481 | 0.8180 | 2118 | 26 | 26 |
| northern_chile | within | M2_gbm | 0 | 200-400 km | 0.7575 | 0.6871 | 0.8230 | 5973 | 72 | 70 |
| northern_chile | zeroshot | M1 | 10 | 3<=M<4 | 0.6769 | 0.5347 | 0.8973 | 496 | 6 | 6 |
| northern_chile | zeroshot | M1 | 10 | M>=4 | 0.5329 | 0.5037 | 0.5646 | 7595 | 92 | 90 |
| northern_chile | zeroshot | M1 | 10 | 0-200 km | 0.5620 | 0.4992 | 0.6338 | 2118 | 26 | 26 |
| northern_chile | zeroshot | M1 | 10 | 200-400 km | 0.5346 | 0.4978 | 0.5771 | 5973 | 72 | 70 |
| northern_chile | zeroshot | M1 | 0 | 3<=M<4 | 0.6486 | 0.4071 | 0.8865 | 496 | 6 | 6 |
| northern_chile | zeroshot | M1 | 0 | M>=4 | 0.5866 | 0.5450 | 0.6303 | 7595 | 92 | 90 |
| northern_chile | zeroshot | M1 | 0 | 0-200 km | 0.6708 | 0.5609 | 0.7767 | 2118 | 26 | 26 |
| northern_chile | zeroshot | M1 | 0 | 200-400 km | 0.5623 | 0.5198 | 0.6087 | 5973 | 72 | 70 |
| northern_chile | zeroshot | M2_tcn | 10 | 3<=M<4 | 0.5520 | 0.4532 | 0.7179 | 496 | 6 | 6 |
| northern_chile | zeroshot | M2_tcn | 10 | M>=4 | 0.5120 | 0.4919 | 0.5330 | 7595 | 92 | 90 |
| northern_chile | zeroshot | M2_tcn | 10 | 0-200 km | 0.5257 | 0.4929 | 0.5674 | 2118 | 26 | 26 |
| northern_chile | zeroshot | M2_tcn | 10 | 200-400 km | 0.5083 | 0.4852 | 0.5339 | 5973 | 72 | 70 |
| northern_chile | zeroshot | M2_tcn | 0 | 3<=M<4 | 0.6024 | 0.5692 | 0.7582 | 496 | 6 | 6 |
| northern_chile | zeroshot | M2_tcn | 0 | M>=4 | 0.5610 | 0.5342 | 0.5904 | 7595 | 92 | 90 |
| northern_chile | zeroshot | M2_tcn | 0 | 0-200 km | 0.5951 | 0.5352 | 0.6718 | 2118 | 26 | 26 |
| northern_chile | zeroshot | M2_tcn | 0 | 200-400 km | 0.5556 | 0.5237 | 0.5909 | 5973 | 72 | 70 |
| northern_chile | zeroshot | M2_gbm | 10 | 3<=M<4 | 0.4626 | 0.2031 | 0.7287 | 496 | 6 | 6 |
| northern_chile | zeroshot | M2_gbm | 10 | M>=4 | 0.4931 | 0.4424 | 0.5428 | 7595 | 92 | 90 |
| northern_chile | zeroshot | M2_gbm | 10 | 0-200 km | 0.4933 | 0.3984 | 0.5820 | 2118 | 26 | 26 |
| northern_chile | zeroshot | M2_gbm | 10 | 200-400 km | 0.4890 | 0.4289 | 0.5463 | 5973 | 72 | 70 |
| northern_chile | zeroshot | M2_gbm | 0 | 3<=M<4 | 0.7027 | 0.4653 | 0.9003 | 496 | 6 | 6 |
| northern_chile | zeroshot | M2_gbm | 0 | M>=4 | 0.6009 | 0.5436 | 0.6630 | 7595 | 92 | 90 |
| northern_chile | zeroshot | M2_gbm | 0 | 0-200 km | 0.6610 | 0.5411 | 0.7628 | 2118 | 26 | 26 |
| northern_chile | zeroshot | M2_gbm | 0 | 200-400 km | 0.5889 | 0.5246 | 0.6521 | 5973 | 72 | 70 |
| anza_california | within | M1 | 10 | 3<=M<4 | 0.5121 | 0.4607 | 0.5651 | 4776 | 71 | 40 |
| anza_california | within | M1 | 10 | M>=4 | 0.4498 | 0.3442 | 0.5425 | 842 | 13 | 6 |
| anza_california | within | M1 | 10 | 0-200 km | 0.5159 | 0.4591 | 0.5836 | 3046 | 37 | 25 |
| anza_california | within | M1 | 10 | 200-400 km | 0.5193 | 0.4471 | 0.6029 | 2572 | 47 | 22 |
| anza_california | within | M1 | 0 | 3<=M<4 | 0.5537 | 0.5086 | 0.6056 | 4776 | 71 | 40 |
| anza_california | within | M1 | 0 | M>=4 | 0.6732 | 0.4552 | 0.9272 | 842 | 13 | 6 |
| anza_california | within | M1 | 0 | 0-200 km | 0.6140 | 0.5405 | 0.6981 | 3046 | 37 | 25 |
| anza_california | within | M1 | 0 | 200-400 km | 0.5595 | 0.4688 | 0.6820 | 2572 | 47 | 22 |
| anza_california | within | M2_tcn | 10 | 3<=M<4 | 0.5195 | 0.4516 | 0.5871 | 4776 | 71 | 40 |
| anza_california | within | M2_tcn | 10 | M>=4 | 0.4351 | 0.3693 | 0.5095 | 842 | 13 | 6 |
| anza_california | within | M2_tcn | 10 | 0-200 km | 0.5203 | 0.4400 | 0.5977 | 3046 | 37 | 25 |
| anza_california | within | M2_tcn | 10 | 200-400 km | 0.5029 | 0.4228 | 0.6012 | 2572 | 47 | 22 |
| anza_california | within | M2_tcn | 0 | 3<=M<4 | 0.7296 | 0.6355 | 0.8249 | 4776 | 71 | 40 |
| anza_california | within | M2_tcn | 0 | M>=4 | 0.9010 | 0.6829 | 1.0000 | 842 | 13 | 6 |
| anza_california | within | M2_tcn | 0 | 0-200 km | 0.9303 | 0.8769 | 0.9734 | 3046 | 37 | 25 |
| anza_california | within | M2_tcn | 0 | 200-400 km | 0.6263 | 0.5322 | 0.7309 | 2572 | 47 | 22 |
| anza_california | within | M2_gbm | 10 | 3<=M<4 | 0.4884 | 0.4241 | 0.5541 | 4776 | 71 | 40 |
| anza_california | within | M2_gbm | 10 | M>=4 | 0.4533 | 0.3438 | 0.5527 | 842 | 13 | 6 |
| anza_california | within | M2_gbm | 10 | 0-200 km | 0.4799 | 0.3896 | 0.5639 | 3046 | 37 | 25 |
| anza_california | within | M2_gbm | 10 | 200-400 km | 0.4780 | 0.3966 | 0.5758 | 2572 | 47 | 22 |
| anza_california | within | M2_gbm | 0 | 3<=M<4 | 0.8114 | 0.7287 | 0.8826 | 4776 | 71 | 40 |
| anza_california | within | M2_gbm | 0 | M>=4 | 0.8906 | 0.6576 | 0.9966 | 842 | 13 | 6 |
| anza_california | within | M2_gbm | 0 | 0-200 km | 0.9840 | 0.9687 | 0.9952 | 3046 | 37 | 25 |
| anza_california | within | M2_gbm | 0 | 200-400 km | 0.6817 | 0.5938 | 0.7618 | 2572 | 47 | 22 |
| anza_california | zeroshot | M1 | 10 | 3<=M<4 | 0.5259 | 0.4786 | 0.5693 | 4776 | 71 | 40 |
| anza_california | zeroshot | M1 | 10 | M>=4 | 0.4465 | 0.3151 | 0.5535 | 842 | 13 | 6 |
| anza_california | zeroshot | M1 | 10 | 0-200 km | 0.4716 | 0.4112 | 0.5239 | 3046 | 37 | 25 |
| anza_california | zeroshot | M1 | 10 | 200-400 km | 0.5294 | 0.4623 | 0.6004 | 2572 | 47 | 22 |
| anza_california | zeroshot | M1 | 0 | 3<=M<4 | 0.5667 | 0.5182 | 0.6167 | 4776 | 71 | 40 |
| anza_california | zeroshot | M1 | 0 | M>=4 | 0.6923 | 0.4681 | 0.9164 | 842 | 13 | 6 |
| anza_california | zeroshot | M1 | 0 | 0-200 km | 0.5840 | 0.5061 | 0.6786 | 3046 | 37 | 25 |
| anza_california | zeroshot | M1 | 0 | 200-400 km | 0.5622 | 0.4715 | 0.6690 | 2572 | 47 | 22 |
| anza_california | zeroshot | M2_tcn | 10 | 3<=M<4 | 0.5260 | 0.4838 | 0.5690 | 4776 | 71 | 40 |
| anza_california | zeroshot | M2_tcn | 10 | M>=4 | 0.4434 | 0.3027 | 0.5706 | 842 | 13 | 6 |
| anza_california | zeroshot | M2_tcn | 10 | 0-200 km | 0.5068 | 0.4595 | 0.5507 | 3046 | 37 | 25 |
| anza_california | zeroshot | M2_tcn | 10 | 200-400 km | 0.5278 | 0.4607 | 0.6048 | 2572 | 47 | 22 |
| anza_california | zeroshot | M2_tcn | 0 | 3<=M<4 | 0.7148 | 0.6372 | 0.7871 | 4776 | 71 | 40 |
| anza_california | zeroshot | M2_tcn | 0 | M>=4 | 0.7909 | 0.4900 | 1.0000 | 842 | 13 | 6 |
| anza_california | zeroshot | M2_tcn | 0 | 0-200 km | 0.8924 | 0.8218 | 0.9500 | 3046 | 37 | 25 |
| anza_california | zeroshot | M2_tcn | 0 | 200-400 km | 0.6122 | 0.5286 | 0.6969 | 2572 | 47 | 22 |
| anza_california | zeroshot | M2_gbm | 10 | 3<=M<4 | 0.5753 | 0.5081 | 0.6385 | 4776 | 71 | 40 |
| anza_california | zeroshot | M2_gbm | 10 | M>=4 | 0.4367 | 0.3667 | 0.5699 | 842 | 13 | 6 |
| anza_california | zeroshot | M2_gbm | 10 | 0-200 km | 0.6096 | 0.5152 | 0.6967 | 3046 | 37 | 25 |
| anza_california | zeroshot | M2_gbm | 10 | 200-400 km | 0.4939 | 0.4198 | 0.5662 | 2572 | 47 | 22 |
| anza_california | zeroshot | M2_gbm | 0 | 3<=M<4 | 0.6491 | 0.5599 | 0.7292 | 4776 | 71 | 40 |
| anza_california | zeroshot | M2_gbm | 0 | M>=4 | 0.8427 | 0.6443 | 0.9590 | 842 | 13 | 6 |
| anza_california | zeroshot | M2_gbm | 0 | 0-200 km | 0.7755 | 0.6591 | 0.8811 | 3046 | 37 | 25 |
| anza_california | zeroshot | M2_gbm | 0 | 200-400 km | 0.5812 | 0.4888 | 0.6531 | 2572 | 47 | 22 |
| turkey | within | M1 | 10 | 3<=M<4 | 0.4237 | 0.2779 | 0.5831 | 808 | 8 | 7 |
| turkey | within | M1 | 10 | M>=4 | 0.5076 | 0.4781 | 0.5394 | 10241 | 105 | 75 |
| turkey | within | M1 | 10 | 0-200 km | 0.5513 | 0.5042 | 0.6062 | 2954 | 30 | 30 |
| turkey | within | M1 | 10 | 200-400 km | 0.4879 | 0.4500 | 0.5215 | 8095 | 83 | 63 |
| turkey | within | M1 | 0 | 3<=M<4 | 0.4489 | 0.2967 | 0.6009 | 808 | 8 | 7 |
| turkey | within | M1 | 0 | M>=4 | 0.5204 | 0.4864 | 0.5595 | 10241 | 105 | 75 |
| turkey | within | M1 | 0 | 0-200 km | 0.5977 | 0.5241 | 0.6813 | 2954 | 30 | 30 |
| turkey | within | M1 | 0 | 200-400 km | 0.4959 | 0.4569 | 0.5342 | 8095 | 83 | 63 |
| turkey | within | M2_tcn | 10 | 3<=M<4 | 0.4794 | 0.3418 | 0.6300 | 808 | 8 | 7 |
| turkey | within | M2_tcn | 10 | M>=4 | 0.5093 | 0.4824 | 0.5378 | 10241 | 105 | 75 |
| turkey | within | M2_tcn | 10 | 0-200 km | 0.4828 | 0.4359 | 0.5286 | 2954 | 30 | 30 |
| turkey | within | M2_tcn | 10 | 200-400 km | 0.5171 | 0.4852 | 0.5502 | 8095 | 83 | 63 |
| turkey | within | M2_tcn | 0 | 3<=M<4 | 0.4964 | 0.3586 | 0.6735 | 808 | 8 | 7 |
| turkey | within | M2_tcn | 0 | M>=4 | 0.5825 | 0.5384 | 0.6252 | 10241 | 105 | 75 |
| turkey | within | M2_tcn | 0 | 0-200 km | 0.6831 | 0.5798 | 0.7887 | 2954 | 30 | 30 |
| turkey | within | M2_tcn | 0 | 200-400 km | 0.5371 | 0.5040 | 0.5742 | 8095 | 83 | 63 |
| turkey | within | M2_gbm | 10 | 3<=M<4 | 0.4970 | 0.3423 | 0.6368 | 808 | 8 | 7 |
| turkey | within | M2_gbm | 10 | M>=4 | 0.4848 | 0.4310 | 0.5334 | 10241 | 105 | 75 |
| turkey | within | M2_gbm | 10 | 0-200 km | 0.4650 | 0.3751 | 0.5566 | 2954 | 30 | 30 |
| turkey | within | M2_gbm | 10 | 200-400 km | 0.4916 | 0.4331 | 0.5499 | 8095 | 83 | 63 |
| turkey | within | M2_gbm | 0 | 3<=M<4 | 0.5200 | 0.2914 | 0.7140 | 808 | 8 | 7 |
| turkey | within | M2_gbm | 0 | M>=4 | 0.6234 | 0.5681 | 0.6761 | 10241 | 105 | 75 |
| turkey | within | M2_gbm | 0 | 0-200 km | 0.7871 | 0.6728 | 0.8842 | 2954 | 30 | 30 |
| turkey | within | M2_gbm | 0 | 200-400 km | 0.5586 | 0.5069 | 0.6114 | 8095 | 83 | 63 |
| turkey | zeroshot | M1 | 10 | 3<=M<4 | 0.5377 | 0.4089 | 0.6336 | 808 | 8 | 7 |
| turkey | zeroshot | M1 | 10 | M>=4 | 0.4971 | 0.4735 | 0.5168 | 10241 | 105 | 75 |
| turkey | zeroshot | M1 | 10 | 0-200 km | 0.4778 | 0.4463 | 0.5080 | 2954 | 30 | 30 |
| turkey | zeroshot | M1 | 10 | 200-400 km | 0.5055 | 0.4804 | 0.5301 | 8095 | 83 | 63 |
| turkey | zeroshot | M1 | 0 | 3<=M<4 | 0.5344 | 0.3300 | 0.6674 | 808 | 8 | 7 |
| turkey | zeroshot | M1 | 0 | M>=4 | 0.5323 | 0.5021 | 0.5646 | 10241 | 105 | 75 |
| turkey | zeroshot | M1 | 0 | 0-200 km | 0.5875 | 0.5074 | 0.6806 | 2954 | 30 | 30 |
| turkey | zeroshot | M1 | 0 | 200-400 km | 0.5131 | 0.4892 | 0.5377 | 8095 | 83 | 63 |
| turkey | zeroshot | M2_tcn | 10 | 3<=M<4 | 0.4645 | 0.3441 | 0.5784 | 808 | 8 | 7 |
| turkey | zeroshot | M2_tcn | 10 | M>=4 | 0.5094 | 0.4832 | 0.5371 | 10241 | 105 | 75 |
| turkey | zeroshot | M2_tcn | 10 | 0-200 km | 0.4813 | 0.4362 | 0.5246 | 2954 | 30 | 30 |
| turkey | zeroshot | M2_tcn | 10 | 200-400 km | 0.5167 | 0.4836 | 0.5502 | 8095 | 83 | 63 |
| turkey | zeroshot | M2_tcn | 0 | 3<=M<4 | 0.4561 | 0.3371 | 0.5685 | 808 | 8 | 7 |
| turkey | zeroshot | M2_tcn | 0 | M>=4 | 0.5757 | 0.5333 | 0.6199 | 10241 | 105 | 75 |
| turkey | zeroshot | M2_tcn | 0 | 0-200 km | 0.6737 | 0.5684 | 0.7866 | 2954 | 30 | 30 |
| turkey | zeroshot | M2_tcn | 0 | 200-400 km | 0.5285 | 0.4969 | 0.5637 | 8095 | 83 | 63 |
| turkey | zeroshot | M2_gbm | 10 | 3<=M<4 | 0.4938 | 0.2919 | 0.7543 | 808 | 8 | 7 |
| turkey | zeroshot | M2_gbm | 10 | M>=4 | 0.5179 | 0.4585 | 0.5767 | 10241 | 105 | 75 |
| turkey | zeroshot | M2_gbm | 10 | 0-200 km | 0.5089 | 0.4112 | 0.6083 | 2954 | 30 | 30 |
| turkey | zeroshot | M2_gbm | 10 | 200-400 km | 0.5186 | 0.4528 | 0.5862 | 8095 | 83 | 63 |
| turkey | zeroshot | M2_gbm | 0 | 3<=M<4 | 0.6716 | 0.5032 | 0.8360 | 808 | 8 | 7 |
| turkey | zeroshot | M2_gbm | 0 | M>=4 | 0.5646 | 0.5015 | 0.6259 | 10241 | 105 | 75 |
| turkey | zeroshot | M2_gbm | 0 | 0-200 km | 0.6848 | 0.5679 | 0.7952 | 2954 | 30 | 30 |
| turkey | zeroshot | M2_gbm | 0 | 200-400 km | 0.5325 | 0.4723 | 0.5955 | 8095 | 83 | 63 |

## Leave-one-region-out and pooled

| region | experiment | model | g | auc | boot_p2.5 | boot_p97.5 | n_seeds | n_test | n_pos | n_groups |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| northern_chile | loso | M1 | 10 | 0.5315 | 0.5224 | 0.5407 | 5 | 47583 | 590 | 530 |
| northern_chile | loso | M2_tcn | 10 | 0.5175 | 0.5081 | 0.5272 | 5 | 47583 | 590 | 530 |
| northern_chile | loso | M2_gbm | 10 | 0.5208 | 0.5019 | 0.5412 | 5 | 47583 | 590 | 530 |
| anza_california | loso | M1 | 10 | 0.4774 | 0.4623 | 0.4932 | 5 | 37477 | 517 | 216 |
| anza_california | loso | M2_tcn | 10 | 0.5326 | 0.5180 | 0.5480 | 5 | 37477 | 517 | 216 |
| anza_california | loso | M2_gbm | 10 | 0.5159 | 0.4939 | 0.5404 | 5 | 37477 | 517 | 216 |
| turkey | loso | M1 | 10 | 0.5042 | 0.4944 | 0.5135 | 5 | 56557 | 622 | 420 |
| turkey | loso | M2_tcn | 10 | 0.5255 | 0.5007 | 0.5541 | 5 | 56557 | 622 | 420 |
| turkey | loso | M2_gbm | 10 | 0.5190 | 0.4935 | 0.5428 | 5 | 56557 | 622 | 420 |
| kazakhstan_kyrgyzstan | loso | M1 | 10 | 0.4998 | 0.4934 | 0.5054 | 5 | 187728 | 2212 | 753 |
| kazakhstan_kyrgyzstan | loso | M2_tcn | 10 | 0.5105 | 0.5006 | 0.5200 | 5 | 187728 | 2212 | 753 |
| kazakhstan_kyrgyzstan | loso | M2_gbm | 10 | 0.4996 | 0.4914 | 0.5076 | 5 | 187728 | 2212 | 753 |
| kazakhstan_kyrgyzstan | pooled | M1 | 10 | 0.5020 | 0.4923 | 0.5111 | 5 | 46890 | 522 | 165 |
| northern_chile | pooled | M1 | 10 | 0.4887 | 0.4606 | 0.5164 | 5 | 8091 | 98 | 96 |
| anza_california | pooled | M1 | 10 | 0.5198 | 0.4890 | 0.5514 | 5 | 5618 | 84 | 44 |
| turkey | pooled | M1 | 10 | 0.5109 | 0.4909 | 0.5322 | 5 | 11049 | 113 | 82 |
| all | pooled | M1 | 10 | 0.5128 | 0.5052 | 0.5201 | 5 | 71648 | 817 | 387 |
| kazakhstan_kyrgyzstan | pooled | M2_tcn | 10 | 0.4997 | 0.4850 | 0.5147 | 5 | 46890 | 522 | 165 |
| northern_chile | pooled | M2_tcn | 10 | 0.5182 | 0.4970 | 0.5437 | 5 | 8091 | 98 | 96 |
| anza_california | pooled | M2_tcn | 10 | 0.5108 | 0.4767 | 0.5432 | 5 | 5618 | 84 | 44 |
| turkey | pooled | M2_tcn | 10 | 0.5023 | 0.4751 | 0.5351 | 5 | 11049 | 113 | 82 |
| all | pooled | M2_tcn | 10 | 0.5053 | 0.4948 | 0.5167 | 5 | 71648 | 817 | 387 |
| kazakhstan_kyrgyzstan | pooled | M2_gbm | 10 | 0.5105 | 0.4895 | 0.5325 | 5 | 46890 | 522 | 165 |
| northern_chile | pooled | M2_gbm | 10 | 0.5149 | 0.4570 | 0.5750 | 5 | 8091 | 98 | 96 |
| anza_california | pooled | M2_gbm | 10 | 0.4725 | 0.4052 | 0.5370 | 5 | 5618 | 84 | 44 |
| turkey | pooled | M2_gbm | 10 | 0.5061 | 0.4564 | 0.5584 | 5 | 11049 | 113 | 82 |
| all | pooled | M2_gbm | 10 | 0.5053 | 0.4868 | 0.5227 | 5 | 71648 | 817 | 387 |

## Power

| region | target_auc | power | n_sim | n_test_groups | n_test_windows | n_test_events | n_test_pos_events |
| --- | --- | --- | --- | --- | --- | --- | --- |
| northern_chile | 0.5500 | 0.4200 | 200 | 96 | 8091 | 97 | 97 |
| anza_california | 0.5500 | 0.3700 | 200 | 44 | 5618 | 47 | 47 |
| turkey | 0.5500 | 0.4250 | 200 | 82 | 11049 | 84 | 84 |

## Unfinished

- None recorded by the runner.
