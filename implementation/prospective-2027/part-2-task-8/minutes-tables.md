# Part II.8 sequence minutes diagnostic — tables

Generated 2026-12-31T06:26:43Z; retrospective diagnostic on already-inspected Task 2 blocks; `activationAllowed=false`.

- Forecast cases: 87,153 (29,051 distinct outcomes, 24 ISO weeks); outcome states {'authoritative_played': 36495, 'verified_dnp': 15513, 'provisional_played': 35145}.
- Accuracy sample: authoritative played 36,495 cases / 12,165 outcomes; verified DNP and provisional played are excluded from accuracy and never zero-filled.
- Debut coverage: {'eligibleCases': 1028, 'eligibleOutcomes': 459, 'authoritativeCases': 204, 'authoritativeOutcomes': 100, 'forecastAvailableOnEligible': 1028, 'forecastAvailableRateOnEligible': 1.0, 'forecastAvailableOnAuthoritative': 204, 'forecastAvailableRateOnAuthoritative': 1.0, 'fallbackRule': 'zero prior played appearances -> pure pooled prior; 1-5 -> fixed mixture; all cases issued'}

## Overall authoritative played metrics (case-weighted)

| Arm | Min CRPS | Med MAE | Cov50 | Cov80 | W50 | W80 | Mean PIT | PIT cal err | Low tail 5% | High tail 5% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| sequence | 3.7188 | 5.245 | 0.437 | 0.727 | 7.681 | 14.795 | 0.485 | 0.087 | 0.080 | 0.075 |
| recent_workload | 3.7316 | 5.216 | 0.519 | 0.799 | 9.019 | 16.986 | 0.496 | 0.035 | 0.063 | 0.050 |
| ii1_prior | 5.5476 | 8.004 | 0.451 | 0.766 | 12.946 | 24.203 | 0.529 | 0.094 | 0.077 | 0.041 |

## Paired contrasts (left minus right; negative CRPS/MAE is better; week-block 95% CI)

| Contrast | Min CRPS | Med MAE | Cov50 | Cov80 | W50 | W80 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| sequence - recent_workload | -0.0128 [-0.0510, +0.0284] | +0.0297 [-0.0263, +0.0860] | -0.0818 [-0.1005, -0.0634] | -0.0714 [-0.0875, -0.0583] | -1.3385 [-1.7027, -1.0065] | -2.1907 [-2.9256, -1.6184] |
| ii1_prior - recent_workload | +1.8160 [+1.7137, +1.9107] | +2.7888 [+2.6442, +2.9350] | -0.0677 [-0.0844, -0.0507] | -0.0327 [-0.0466, -0.0204] | +3.9271 [+3.5205, +4.2561] | +7.2170 [+6.4575, +7.8265] |

## By block

### confirmation

| Arm | Min CRPS | Med MAE | Cov50 | Cov80 | W50 | W80 | Mean PIT | PIT cal err | Low tail 5% | High tail 5% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| sequence | 3.7150 | 5.253 | 0.449 | 0.723 | 7.869 | 14.910 | 0.494 | 0.114 | 0.077 | 0.089 |
| recent_workload | 3.7572 | 5.261 | 0.494 | 0.777 | 8.581 | 16.177 | 0.501 | 0.027 | 0.066 | 0.061 |
| ii1_prior | 5.5941 | 8.053 | 0.451 | 0.761 | 12.802 | 23.904 | 0.549 | 0.113 | 0.072 | 0.055 |

Counts: 18,654 cases, 6,218 outcomes, authoritative 18,654 cases / 6,218 outcomes, 13 ISO weeks.
- **sequence - recent_workload**: Min CRPS -0.0422 [-0.0753, -0.0113], Med MAE -0.0080 [-0.0779, +0.0520]
- **ii1_prior - recent_workload**: Min CRPS +1.8370 [+1.7172, +1.9327], Med MAE +2.7920 [+2.6221, +2.9368]

### diagnostic_repeat

| Arm | Min CRPS | Med MAE | Cov50 | Cov80 | W50 | W80 | Mean PIT | PIT cal err | Low tail 5% | High tail 5% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| sequence | 3.4233 | 4.851 | 0.431 | 0.767 | 7.298 | 14.595 | 0.537 | 0.093 | 0.051 | 0.054 |
| recent_workload | 3.5483 | 4.939 | 0.553 | 0.826 | 9.000 | 16.945 | 0.538 | 0.089 | 0.045 | 0.049 |
| ii1_prior | 5.4107 | 7.816 | 0.424 | 0.770 | 12.360 | 23.114 | 0.559 | 0.110 | 0.056 | 0.060 |

Counts: 3,174 cases, 1,058 outcomes, authoritative 3,174 cases / 1,058 outcomes, 3 ISO weeks.
- **sequence - recent_workload**: Min CRPS -0.1250 [-0.1748, -0.1107], Med MAE -0.0885 [-0.1203, -0.0408]
- **ii1_prior - recent_workload**: Min CRPS +1.8624 [+1.2670, +2.0103], Med MAE +2.8766 [+2.1377, +3.1079]

### final_validation

| Arm | Min CRPS | Med MAE | Cov50 | Cov80 | W50 | W80 | Mean PIT | PIT cal err | Low tail 5% | High tail 5% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| sequence | 3.7876 | 5.321 | 0.423 | 0.724 | 7.524 | 14.692 | 0.462 | 0.103 | 0.091 | 0.061 |
| recent_workload | 3.7387 | 5.217 | 0.544 | 0.821 | 9.580 | 18.024 | 0.480 | 0.056 | 0.063 | 0.035 |
| ii1_prior | 5.5179 | 7.983 | 0.458 | 0.771 | 13.256 | 24.818 | 0.498 | 0.093 | 0.088 | 0.018 |

Counts: 14,667 cases, 4,889 outcomes, authoritative 14,667 cases / 4,889 outcomes, 9 ISO weeks.
- **sequence - recent_workload**: Min CRPS +0.0489 [-0.0124, +0.1121], Med MAE +0.1032 [+0.0273, +0.1925]
- **ii1_prior - recent_workload**: Min CRPS +1.7792 [+1.5415, +1.9585], Med MAE +2.7657 [+2.4317, +3.0284]

## By history depth (autoritative played)

| Depth | Cases / outcomes | Arm | Min CRPS | Med MAE | Cov50 | Cov80 | Mean PIT |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 0_debut | 356 / 175 | sequence | 6.7796 | 9.938 | 0.309 | 0.539 | 0.481 |
| 0_debut | 356 / 175 | recent_workload | 7.8505 | 11.258 | 0.346 | 0.612 | 0.328 |
| 0_debut | 356 / 175 | ii1_prior | 7.0583 | 10.153 | 0.261 | 0.511 | 0.490 |
| 1_5_early | 1044 / 470 | sequence | 4.5270 | 6.254 | 0.506 | 0.761 | 0.439 |
| 1_5_early | 1044 / 470 | recent_workload | 4.8527 | 6.894 | 0.426 | 0.711 | 0.405 |
| 1_5_early | 1044 / 470 | ii1_prior | 6.9381 | 10.016 | 0.324 | 0.605 | 0.335 |
| 6_20 | 3127 / 1197 | sequence | 4.0088 | 5.573 | 0.446 | 0.709 | 0.493 |
| 6_20 | 3127 / 1197 | recent_workload | 4.1227 | 5.801 | 0.458 | 0.746 | 0.481 |
| 6_20 | 3127 / 1197 | ii1_prior | 6.1896 | 8.886 | 0.397 | 0.673 | 0.397 |
| 21_plus | 31968 / 10728 | sequence | 3.6300 | 5.128 | 0.435 | 0.730 | 0.486 |
| 21_plus | 31968 / 10728 | recent_workload | 3.6108 | 5.036 | 0.530 | 0.809 | 0.502 |
| 21_plus | 31968 / 10728 | ii1_prior | 5.4225 | 7.829 | 0.463 | 0.783 | 0.549 |

- **sequence - recent_workload** — 0_debut: CRPS -1.0709 [-2.1633, -0.1086], MAE -1.3204 [-2.7777, +0.1705]; 1_5_early: CRPS -0.3257 [-0.6216, -0.1346], MAE -0.6401 [-1.1259, -0.3044]; 6_20: CRPS -0.1139 [-0.1951, -0.0361], MAE -0.2283 [-0.3823, -0.0809]; 21_plus: CRPS +0.0191 [-0.0214, +0.0641], MAE +0.0919 [+0.0243, +0.1633]
- **ii1_prior - recent_workload** — 0_debut: CRPS -0.7921 [-2.1213, +0.5837], MAE -1.1059 [-2.8814, +0.7619]; 1_5_early: CRPS +2.0854 [+1.6994, +2.5908], MAE +3.1220 [+2.4891, +3.8859]; 6_20: CRPS +2.0669 [+1.8445, +2.2951], MAE +3.0850 [+2.7627, +3.4009]; 21_plus: CRPS +1.8117 [+1.7112, +1.9058], MAE +2.7923 [+2.6434, +2.9461]

## Held-out player control

| Slice | Cases / outcomes | Arm | Min CRPS | Med MAE | Cov50 | Cov80 | Mean PIT |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| held_out | 7476 / 2492 | sequence | 3.5833 | 5.107 | 0.434 | 0.738 | 0.490 |
| held_out | 7476 / 2492 | recent_workload | 3.5804 | 4.980 | 0.543 | 0.810 | 0.496 |
| held_out | 7476 / 2492 | ii1_prior | 5.7122 | 8.374 | 0.406 | 0.752 | 0.547 |
| in_fit_players | 29019 / 9673 | sequence | 3.7537 | 5.281 | 0.438 | 0.724 | 0.484 |
| in_fit_players | 29019 / 9673 | recent_workload | 3.7705 | 5.276 | 0.513 | 0.796 | 0.496 |
| in_fit_players | 29019 / 9673 | ii1_prior | 5.5051 | 7.909 | 0.463 | 0.770 | 0.525 |

- **sequence - recent_workload** — held_out: CRPS +0.0029 [-0.0513, +0.0608], MAE +0.1264 [+0.0387, +0.2229]; in_fit_players: CRPS -0.0168 [-0.0545, +0.0224], MAE +0.0048 [-0.0483, +0.0548]
- **ii1_prior - recent_workload** — held_out: CRPS +2.1317 [+2.0153, +2.2457], MAE +3.3935 [+3.1790, +3.6007]; in_fit_players: CRPS +1.7346 [+1.6203, +1.8374], MAE +2.6330 [+2.4719, +2.7905]

### Held-out players by history depth (cold-start disclosure)

| Slice | Depth | Cases / outcomes | Arm | Min CRPS | Med MAE | Cov50 | Cov80 | Mean PIT |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| held_out | 0_debut | 88 / 41 | sequence | 6.9107 | 10.379 | 0.273 | 0.568 | 0.589 |
| held_out | 0_debut | 88 / 41 | recent_workload | 6.6882 | 9.089 | 0.523 | 0.716 | 0.404 |
| held_out | 0_debut | 88 / 41 | ii1_prior | 7.6791 | 11.005 | 0.239 | 0.420 | 0.594 |
| held_out | 1_5_early | 226 / 103 | sequence | 4.2876 | 6.016 | 0.562 | 0.845 | 0.503 |
| held_out | 1_5_early | 226 / 103 | recent_workload | 4.1949 | 5.856 | 0.531 | 0.805 | 0.494 |
| held_out | 1_5_early | 226 / 103 | ii1_prior | 6.3389 | 9.086 | 0.425 | 0.699 | 0.403 |
| held_out | 6_20 | 745 / 277 | sequence | 3.5902 | 5.056 | 0.477 | 0.741 | 0.473 |
| held_out | 6_20 | 745 / 277 | recent_workload | 3.7459 | 5.299 | 0.489 | 0.788 | 0.467 |
| held_out | 6_20 | 745 / 277 | ii1_prior | 5.4697 | 7.930 | 0.442 | 0.734 | 0.391 |
| held_out | 21_plus | 6417 / 2152 | sequence | 3.5121 | 5.008 | 0.426 | 0.737 | 0.490 |
| held_out | 21_plus | 6417 / 2152 | recent_workload | 3.4970 | 4.856 | 0.549 | 0.814 | 0.501 |
| held_out | 21_plus | 6417 / 2152 | ii1_prior | 5.6913 | 8.364 | 0.404 | 0.760 | 0.570 |
| in_fit_players | 0_debut | 268 / 134 | sequence | 6.7365 | 9.793 | 0.321 | 0.530 | 0.446 |
| in_fit_players | 0_debut | 268 / 134 | recent_workload | 8.2321 | 11.971 | 0.287 | 0.578 | 0.303 |
| in_fit_players | 0_debut | 268 / 134 | ii1_prior | 6.8545 | 9.873 | 0.269 | 0.541 | 0.456 |
| in_fit_players | 1_5_early | 818 / 367 | sequence | 4.5932 | 6.320 | 0.490 | 0.738 | 0.421 |
| in_fit_players | 1_5_early | 818 / 367 | recent_workload | 5.0344 | 7.181 | 0.397 | 0.685 | 0.381 |
| in_fit_players | 1_5_early | 818 / 367 | ii1_prior | 7.1037 | 10.273 | 0.296 | 0.579 | 0.317 |
| in_fit_players | 6_20 | 2382 / 920 | sequence | 4.1397 | 5.735 | 0.437 | 0.699 | 0.499 |
| in_fit_players | 6_20 | 2382 / 920 | recent_workload | 4.2405 | 5.958 | 0.448 | 0.733 | 0.486 |
| in_fit_players | 6_20 | 2382 / 920 | ii1_prior | 6.4147 | 9.185 | 0.383 | 0.654 | 0.399 |
| in_fit_players | 21_plus | 25551 / 8576 | sequence | 3.6596 | 5.158 | 0.438 | 0.728 | 0.485 |
| in_fit_players | 21_plus | 25551 / 8576 | recent_workload | 3.6394 | 5.082 | 0.525 | 0.807 | 0.502 |
| in_fit_players | 21_plus | 25551 / 8576 | ii1_prior | 5.3550 | 7.694 | 0.478 | 0.789 | 0.544 |

- **sequence - recent_workload** — held_out|0_debut n=88: CRPS +0.2225 [-1.5182, +1.3487], MAE +1.2903 [-0.9889, +2.7785]; held_out|1_5_early n=226: CRPS +0.0926 [-0.1358, +0.3497], MAE +0.1601 [-0.3085, +0.8081]; held_out|6_20 n=745: CRPS -0.1557 [-0.3502, +0.0256], MAE -0.2433 [-0.5594, +0.0554]; held_out|21_plus n=6417: CRPS +0.0151 [-0.0481, +0.0811], MAE +0.1521 [+0.0453, +0.2635]; in_fit_players|0_debut n=268: CRPS -1.4956 [-2.4946, -0.5452], MAE -2.1776 [-3.4572, -0.7993]; in_fit_players|1_5_early n=818: CRPS -0.4412 [-0.8025, -0.2173], MAE -0.8612 [-1.4577, -0.4917]; in_fit_players|6_20 n=2382: CRPS -0.1008 [-0.1891, -0.0134], MAE -0.2236 [-0.3890, -0.0613]; in_fit_players|21_plus n=25551: CRPS +0.0201 [-0.0180, +0.0627], MAE +0.0767 [+0.0139, +0.1430]
- **ii1_prior - recent_workload** — held_out|0_debut n=88: CRPS +0.9910 [-1.2921, +2.4585], MAE +1.9164 [-0.8155, +3.8393]; held_out|1_5_early n=226: CRPS +2.1439 [+1.0663, +3.4703], MAE +3.2294 [+1.7183, +5.1124]; held_out|6_20 n=745: CRPS +1.7237 [+1.2960, +2.2045], MAE +2.6310 [+2.0008, +3.3143]; held_out|21_plus n=6417: CRPS +2.1943 [+2.0810, +2.3034], MAE +3.5081 [+3.2955, +3.7187]; in_fit_players|0_debut n=268: CRPS -1.3776 [-2.5738, -0.0640], MAE -2.0983 [-3.6293, -0.3776]; in_fit_players|1_5_early n=818: CRPS +2.0693 [+1.6283, +2.5461], MAE +3.0923 [+2.3771, +3.8263]; in_fit_players|6_20 n=2382: CRPS +2.1742 [+1.9135, +2.4423], MAE +3.2270 [+2.8413, +3.6008]; in_fit_players|21_plus n=25551: CRPS +1.7156 [+1.6036, +1.8169], MAE +2.6125 [+2.4514, +2.7707]

## Cohort slices (authoritative played; cases / outcomes)

| Cohort | Cases / outcomes | Arm | Min CRPS | Med MAE | Cov50 | Cov80 | Mean PIT |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| debut | 204 / 100 | sequence | 7.1834 | 10.547 | 0.265 | 0.495 | 0.445 |
| debut | 204 / 100 | recent_workload | 8.4205 | 12.156 | 0.304 | 0.564 | 0.316 |
| debut | 204 / 100 | ii1_prior | 7.4524 | 10.846 | 0.221 | 0.485 | 0.462 |
| earlyRookie | 764 / 295 | sequence | 5.1038 | 7.182 | 0.438 | 0.677 | 0.435 |
| earlyRookie | 764 / 295 | recent_workload | 5.6091 | 8.062 | 0.381 | 0.666 | 0.378 |
| earlyRookie | 764 / 295 | ii1_prior | 7.1876 | 10.394 | 0.288 | 0.542 | 0.351 |
| trueRookie | 4239 / 1413 | sequence | 4.1063 | 5.802 | 0.451 | 0.714 | 0.499 |
| trueRookie | 4239 / 1413 | recent_workload | 4.2295 | 5.983 | 0.437 | 0.726 | 0.492 |
| trueRookie | 4239 / 1413 | ii1_prior | 5.8287 | 8.359 | 0.425 | 0.716 | 0.504 |
| injuryReturn | 8829 / 2943 | sequence | 3.6665 | 5.166 | 0.439 | 0.725 | 0.474 |
| injuryReturn | 8829 / 2943 | recent_workload | 3.7365 | 5.210 | 0.533 | 0.809 | 0.468 |
| injuryReturn | 8829 / 2943 | ii1_prior | 5.3966 | 7.808 | 0.457 | 0.770 | 0.514 |
| roleChange | 15163 / 6305 | sequence | 3.8032 | 5.357 | 0.431 | 0.721 | 0.477 |
| roleChange | 15163 / 6305 | recent_workload | 3.7434 | 5.239 | 0.519 | 0.803 | 0.502 |
| roleChange | 15163 / 6305 | ii1_prior | 5.2769 | 7.562 | 0.492 | 0.805 | 0.569 |
| stableRole | 14893 / 6200 | sequence | 3.6130 | 5.109 | 0.440 | 0.735 | 0.496 |
| stableRole | 14893 / 6200 | recent_workload | 3.6326 | 5.067 | 0.522 | 0.799 | 0.505 |
| stableRole | 14893 / 6200 | ii1_prior | 5.7604 | 8.338 | 0.423 | 0.744 | 0.509 |
| sustainedOpeningStart | 723 / 241 | sequence | 3.3811 | 4.613 | 0.481 | 0.716 | 0.534 |
| sustainedOpeningStart | 723 / 241 | recent_workload | 3.2360 | 4.504 | 0.592 | 0.882 | 0.533 |
| sustainedOpeningStart | 723 / 241 | ii1_prior | 5.3094 | 7.790 | 0.441 | 0.835 | 0.712 |
| teammateAbsenceOpening | 4983 / 3130 | sequence | 3.9960 | 5.658 | 0.433 | 0.716 | 0.457 |
| teammateAbsenceOpening | 4983 / 3130 | recent_workload | 3.9212 | 5.493 | 0.506 | 0.783 | 0.478 |
| teammateAbsenceOpening | 4983 / 3130 | ii1_prior | 5.6743 | 8.141 | 0.456 | 0.737 | 0.517 |
| oneGameSpike | 2349 / 1872 | sequence | 4.1224 | 5.811 | 0.438 | 0.707 | 0.497 |
| oneGameSpike | 2349 / 1872 | recent_workload | 4.1578 | 5.829 | 0.462 | 0.760 | 0.540 |
| oneGameSpike | 2349 / 1872 | ii1_prior | 5.4223 | 7.811 | 0.476 | 0.785 | 0.570 |
| overtimeTrigger | 1129 / 925 | sequence | 3.6593 | 5.096 | 0.441 | 0.720 | 0.492 |
| overtimeTrigger | 1129 / 925 | recent_workload | 3.7102 | 5.127 | 0.532 | 0.812 | 0.511 |
| overtimeTrigger | 1129 / 925 | ii1_prior | 5.2704 | 7.582 | 0.480 | 0.799 | 0.567 |
| hotShootingTrigger | 4125 / 2939 | sequence | 3.2333 | 4.550 | 0.431 | 0.728 | 0.520 |
| hotShootingTrigger | 4125 / 2939 | recent_workload | 3.2626 | 4.549 | 0.578 | 0.868 | 0.533 |
| hotShootingTrigger | 4125 / 2939 | ii1_prior | 5.4919 | 8.074 | 0.430 | 0.791 | 0.678 |

- **sequence - recent_workload** — debut: CRPS -1.2371 [-3.1134, +0.4139], MAE -1.6090 [-4.0089, +0.8289]; earlyRookie: CRPS -0.5053 [-1.0685, -0.1120], MAE -0.8803 [-1.6615, -0.2995]; trueRookie: CRPS -0.1233 [-0.2326, -0.0279], MAE -0.1812 [-0.3785, -0.0159]; injuryReturn: CRPS -0.0700 [-0.1277, -0.0109], MAE -0.0441 [-0.1626, +0.0642]; roleChange: CRPS +0.0598 [-0.0198, +0.1451], MAE +0.1173 [+0.0102, +0.2265]; stableRole: CRPS -0.0196 [-0.0482, +0.0125], MAE +0.0419 [-0.0142, +0.1035]; sustainedOpeningStart: CRPS +0.1450 [-0.0446, +0.4043], MAE +0.1081 [-0.1873, +0.4949]; teammateAbsenceOpening: CRPS +0.0749 [-0.0588, +0.1905], MAE +0.1652 [-0.0475, +0.3298]; oneGameSpike: CRPS -0.0354 [-0.1207, +0.0615], MAE -0.0182 [-0.1487, +0.1342]; overtimeTrigger: CRPS -0.0508 [-0.1486, +0.0530], MAE -0.0309 [-0.1812, +0.1331]; hotShootingTrigger: CRPS -0.0293 [-0.0791, +0.0269], MAE +0.0012 [-0.0925, +0.1286]
- **ii1_prior - recent_workload** — debut: CRPS -0.9681 [-3.2312, +1.4687], MAE -1.3100 [-4.1927, +1.9292]; earlyRookie: CRPS +1.5786 [+0.6264, +2.5481], MAE +2.3321 [+0.9495, +3.7182]; trueRookie: CRPS +1.5992 [+1.3342, +1.8647], MAE +2.3759 [+1.9535, +2.7992]; injuryReturn: CRPS +1.6601 [+1.5139, +1.8038], MAE +2.5979 [+2.3620, +2.8388]; roleChange: CRPS +1.5335 [+1.4071, +1.6655], MAE +2.3224 [+2.1401, +2.5155]; stableRole: CRPS +2.1278 [+1.9769, +2.2700], MAE +3.2711 [+3.0273, +3.5018]; sustainedOpeningStart: CRPS +2.0734 [+1.6669, +2.5568], MAE +3.2855 [+2.5503, +4.0800]; teammateAbsenceOpening: CRPS +1.7532 [+1.5580, +1.9301], MAE +2.6485 [+2.3845, +2.8820]; oneGameSpike: CRPS +1.2645 [+1.0828, +1.4329], MAE +1.9824 [+1.6830, +2.2468]; overtimeTrigger: CRPS +1.5602 [+1.2664, +1.9244], MAE +2.4549 [+1.9975, +3.0143]; hotShootingTrigger: CRPS +2.2293 [+2.0141, +2.4475], MAE +3.5257 [+3.1926, +3.8609]

## Missing-covariate slices (authoritative played)

| Group | State | Cases | Arm | Min CRPS | Med MAE | Cov50 | Cov80 |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| core_history | missing | 356 | sequence | 6.7796 | 9.938 | 0.309 | 0.539 |
| core_history | missing | 356 | recent_workload | 7.8505 | 11.258 | 0.346 | 0.612 |
| core_history | missing | 356 | ii1_prior | 7.0583 | 10.153 | 0.261 | 0.511 |
| core_history | present | 36139 | sequence | 3.6887 | 5.199 | 0.438 | 0.729 |
| core_history | present | 36139 | recent_workload | 3.6910 | 5.156 | 0.521 | 0.801 |
| core_history | present | 36139 | ii1_prior | 5.5327 | 7.983 | 0.453 | 0.768 |
| role_hmm | missing | 356 | sequence | 6.7796 | 9.938 | 0.309 | 0.539 |
| role_hmm | missing | 356 | recent_workload | 7.8505 | 11.258 | 0.346 | 0.612 |
| role_hmm | missing | 356 | ii1_prior | 7.0583 | 10.153 | 0.261 | 0.511 |
| role_hmm | present | 36139 | sequence | 3.6887 | 5.199 | 0.438 | 0.729 |
| role_hmm | present | 36139 | recent_workload | 3.6910 | 5.156 | 0.521 | 0.801 |
| role_hmm | present | 36139 | ii1_prior | 5.5327 | 7.983 | 0.453 | 0.768 |
| matchup | missing | 36495 | sequence | 3.7188 | 5.245 | 0.437 | 0.727 |
| matchup | missing | 36495 | recent_workload | 3.7316 | 5.216 | 0.519 | 0.799 |
| matchup | missing | 36495 | ii1_prior | 5.5476 | 8.004 | 0.451 | 0.766 |
| quarter_closing | missing | 356 | sequence | 6.7796 | 9.938 | 0.309 | 0.539 |
| quarter_closing | missing | 356 | recent_workload | 7.8505 | 11.258 | 0.346 | 0.612 |
| quarter_closing | missing | 356 | ii1_prior | 7.0583 | 10.153 | 0.261 | 0.511 |
| quarter_closing | present | 36139 | sequence | 3.6887 | 5.199 | 0.438 | 0.729 |
| quarter_closing | present | 36139 | recent_workload | 3.6910 | 5.156 | 0.521 | 0.801 |
| quarter_closing | present | 36139 | ii1_prior | 5.5327 | 7.983 | 0.453 | 0.768 |
| advanced | missing | 36495 | sequence | 3.7188 | 5.245 | 0.437 | 0.727 |
| advanced | missing | 36495 | recent_workload | 3.7316 | 5.216 | 0.519 | 0.799 |
| advanced | missing | 36495 | ii1_prior | 5.5476 | 8.004 | 0.451 | 0.766 |
| schedule | missing | 356 | sequence | 6.7796 | 9.938 | 0.309 | 0.539 |
| schedule | missing | 356 | recent_workload | 7.8505 | 11.258 | 0.346 | 0.612 |
| schedule | missing | 356 | ii1_prior | 7.0583 | 10.153 | 0.261 | 0.511 |
| schedule | present | 36139 | sequence | 3.6887 | 5.199 | 0.438 | 0.729 |
| schedule | present | 36139 | recent_workload | 3.6910 | 5.156 | 0.521 | 0.801 |
| schedule | present | 36139 | ii1_prior | 5.5327 | 7.983 | 0.453 | 0.768 |
| team_context | missing | 498 | sequence | 6.7458 | 9.681 | 0.313 | 0.536 |
| team_context | missing | 498 | recent_workload | 7.6110 | 10.886 | 0.339 | 0.610 |
| team_context | missing | 498 | ii1_prior | 7.0623 | 10.082 | 0.281 | 0.518 |
| team_context | present | 35997 | sequence | 3.6769 | 5.184 | 0.439 | 0.730 |
| team_context | present | 35997 | recent_workload | 3.6779 | 5.137 | 0.521 | 0.801 |
| team_context | present | 35997 | ii1_prior | 5.5266 | 7.976 | 0.454 | 0.769 |

## Calibration details (PIT deciles; uniform = 0.10 each)

| Arm | Slice | d0 | d1 | d2 | d3 | d4 | d5 | d6 | d7 | d8 | d9 | cal err |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| sequence | all | 0.135 | 0.106 | 0.112 | 0.093 | 0.086 | 0.071 | 0.087 | 0.086 | 0.091 | 0.135 | 0.087 |
| sequence | confirmation | 0.118 | 0.091 | 0.127 | 0.113 | 0.092 | 0.065 | 0.068 | 0.082 | 0.088 | 0.156 | 0.114 |
| sequence | diagnostic_repeat | 0.100 | 0.097 | 0.086 | 0.076 | 0.075 | 0.073 | 0.116 | 0.117 | 0.129 | 0.131 | 0.093 |
| sequence | final_validation | 0.163 | 0.126 | 0.097 | 0.072 | 0.080 | 0.077 | 0.105 | 0.084 | 0.087 | 0.110 | 0.103 |
| recent_workload | all | 0.109 | 0.091 | 0.093 | 0.098 | 0.104 | 0.107 | 0.111 | 0.105 | 0.094 | 0.090 | 0.035 |
| recent_workload | confirmation | 0.114 | 0.094 | 0.090 | 0.093 | 0.101 | 0.102 | 0.105 | 0.099 | 0.097 | 0.107 | 0.027 |
| recent_workload | diagnostic_repeat | 0.077 | 0.073 | 0.076 | 0.091 | 0.103 | 0.121 | 0.136 | 0.123 | 0.106 | 0.095 | 0.089 |
| recent_workload | final_validation | 0.111 | 0.090 | 0.101 | 0.105 | 0.109 | 0.110 | 0.112 | 0.108 | 0.087 | 0.067 | 0.056 |
| ii1_prior | all | 0.123 | 0.076 | 0.074 | 0.076 | 0.086 | 0.095 | 0.099 | 0.118 | 0.144 | 0.109 | 0.094 |
| ii1_prior | confirmation | 0.113 | 0.071 | 0.066 | 0.073 | 0.084 | 0.093 | 0.108 | 0.121 | 0.147 | 0.124 | 0.113 |
| ii1_prior | diagnostic_repeat | 0.094 | 0.080 | 0.069 | 0.076 | 0.082 | 0.101 | 0.089 | 0.113 | 0.161 | 0.136 | 0.110 |
| ii1_prior | final_validation | 0.142 | 0.082 | 0.085 | 0.081 | 0.091 | 0.095 | 0.089 | 0.115 | 0.136 | 0.085 | 0.093 |

