# Task 2 online role-update backtest: scorecard tables

**Retrospective, non-authoritative diagnostic only. `activationAllowed=false`; no serving default changes.**

Generated: 2026-12-30T04:36:03.521625+00:00  
Freeze: `implementation/evaluation-run-20261230/online-role-updates/freeze.json` (SHA-256 `9ea4fcf241eb0c652dbbba0501253f8ba9974221513a809b34820a45f1a0b2b2`)

Headline and coverage tables cover every scored block. Paired, cohort, early-response, false-breakout and gate tables emphasise the two gate blocks (`confirmation`, `final_validation`); full per-block detail for `development` and `diagnostic_repeat` is in `scorecard.json`.

## Coverage

| Block | Eligible cases | Distinct outcomes | Authoritative | Provisional | Verified DNP | Missing | Common cases | Common outcomes | Common ISO weeks | Common weight |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| development | 29172 | 9724 | 11043 | 13245 | 4884 | 0 | 0 | 0 | 0 | 0.000 |
| confirmation | 48738 | 16246 | 18654 | 21396 | 8688 | 0 | 18473 | 6179 | 13 | 6157.667 |
| final_validation | 30831 | 10277 | 14667 | 10434 | 5730 | 0 | 14497 | 4856 | 9 | 4832.333 |
| diagnostic_repeat | 7584 | 2528 | 3174 | 3315 | 1095 | 0 | 3169 | 1057 | 3 | 1056.333 |

### Per-arm forecast coverage (overall)

| Arm | Present | Usable | Fallback | Unavailable | Invalid draws | Usable rate (auth) | Usable rate (all) | Auth usable | Auth eligible |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| hmm_current | 85537 | 85537 | 0 | 30788 | 0 | 0.7602 | 0.7353 | 36139 | 47538 |
| hmm_role_off | 85537 | 85537 | 0 | 30788 | 0 | 0.7602 | 0.7353 | 36139 | 47538 |
| hmm_dispersion | 85537 | 85537 | 0 | 30788 | 0 | 0.7602 | 0.7353 | 36139 | 47538 |
| recent_workload | 87153 | 87153 | 0 | 29172 | 0 | 0.7677 | 0.7492 | 36495 | 47538 |
| pooled_fixed | 87153 | 87153 | 0 | 29172 | 0 | 0.7677 | 0.7492 | 36495 | 47538 |
| online_update | 87153 | 87153 | 0 | 29172 | 0 | 0.7677 | 0.7492 | 36495 | 47538 |

## Headline (common matched authoritative played cases)

| Block | Arm | Cases | FPTS CRPS | FPTS med MAE | FPTS cov50 | FPTS cov80 | FPTS w50 | FPTS w80 | Mean Brier | Min med MAE | Min cov50 | Min cov80 | FGA MAE | FG3A MAE | FTA MAE | AST MAE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| development | hmm_current | 0 | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| development | hmm_role_off | 0 | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| development | hmm_dispersion | 0 | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| development | recent_workload | 0 | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| development | pooled_fixed | 0 | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| development | online_update | 0 | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| confirmation | hmm_current | 18473 | 3.17467 | 4.41995 | 0.4081 | 0.6875 | 6.0897 | 11.5754 | 0.11629 | 5.36109 | 0.2987 | 0.5375 | 2.8693 | 1.5340 | 1.5773 | 1.3835 |
| confirmation | hmm_role_off | 18473 | 3.12884 | 4.39347 | 0.4421 | 0.7377 | 6.4615 | 12.2812 | 0.11553 | 5.22483 | 0.3885 | 0.6677 | 2.8490 | 1.5197 | 1.5698 | 1.3715 |
| confirmation | hmm_dispersion | 18473 | 3.18037 | 4.43997 | 0.4478 | 0.7393 | 6.7403 | 12.8395 | 0.11604 | 5.36109 | 0.4356 | 0.7191 | 2.9340 | 1.5518 | 1.5819 | 1.3826 |
| confirmation | recent_workload | 18473 | 3.12383 | 4.40240 | 0.4795 | 0.7823 | 7.4105 | 14.1829 | 0.11506 | 5.21437 | 0.4945 | 0.7780 | 2.8683 | 1.5302 | 1.5859 | 1.3537 |
| confirmation | pooled_fixed | 18473 | 3.41029 | 4.79384 | 0.4570 | 0.7517 | 7.5887 | 14.5564 | 0.12520 | 5.79943 | 0.4531 | 0.7305 | 3.1734 | 1.6461 | 1.6495 | 1.4122 |
| confirmation | online_update | 18473 | 3.18347 | 4.48333 | 0.4655 | 0.7645 | 7.2743 | 13.9213 | 0.11701 | 5.44804 | 0.4599 | 0.7413 | 2.9230 | 1.5500 | 1.6041 | 1.3596 |
| final_validation | hmm_current | 14497 | 3.21103 | 4.44220 | 0.3900 | 0.6638 | 5.9833 | 11.3515 | 0.11058 | 5.27676 | 0.2824 | 0.5056 | 2.8095 | 1.5223 | 1.6094 | 1.4005 |
| final_validation | hmm_role_off | 14497 | 3.15807 | 4.39177 | 0.4169 | 0.6988 | 6.1585 | 11.6858 | 0.10953 | 5.25558 | 0.3432 | 0.5996 | 2.7903 | 1.5160 | 1.5866 | 1.3797 |
| final_validation | hmm_dispersion | 14497 | 3.24397 | 4.48081 | 0.4247 | 0.7068 | 6.5530 | 12.4950 | 0.11207 | 5.27666 | 0.4044 | 0.6686 | 2.8908 | 1.5555 | 1.6092 | 1.3978 |
| final_validation | recent_workload | 14497 | 3.09242 | 4.34041 | 0.5047 | 0.7973 | 7.8059 | 14.9536 | 0.10729 | 5.13451 | 0.5470 | 0.8234 | 2.7810 | 1.5125 | 1.5853 | 1.3244 |
| final_validation | pooled_fixed | 14497 | 3.71897 | 5.25697 | 0.4597 | 0.7535 | 8.7778 | 16.8806 | 0.12798 | 6.33446 | 0.4735 | 0.7686 | 3.5008 | 1.7596 | 1.7251 | 1.5016 |
| final_validation | online_update | 14497 | 3.17991 | 4.48556 | 0.4900 | 0.7849 | 7.8231 | 14.9900 | 0.10978 | 5.43962 | 0.5211 | 0.8140 | 2.8814 | 1.5454 | 1.6177 | 1.3537 |
| diagnostic_repeat | hmm_current | 3169 | 3.04185 | 4.26133 | 0.4178 | 0.7050 | 6.2230 | 11.8716 | 0.10518 | 5.03875 | 0.3092 | 0.5636 | 2.6766 | 1.4935 | 1.5707 | 1.3159 |
| diagnostic_repeat | hmm_role_off | 3169 | 3.04177 | 4.27369 | 0.4475 | 0.7400 | 6.4239 | 12.2377 | 0.10494 | 5.17124 | 0.3749 | 0.6523 | 2.6871 | 1.4822 | 1.5584 | 1.3097 |
| diagnostic_repeat | hmm_dispersion | 3169 | 3.02930 | 4.27712 | 0.4576 | 0.7542 | 6.7731 | 12.9355 | 0.10523 | 5.03875 | 0.4389 | 0.7236 | 2.6841 | 1.4784 | 1.5630 | 1.3222 |
| diagnostic_repeat | recent_workload | 3169 | 2.96678 | 4.19840 | 0.4983 | 0.8003 | 7.4599 | 14.2751 | 0.10427 | 4.91603 | 0.5535 | 0.8274 | 2.6657 | 1.4961 | 1.5967 | 1.3020 |
| diagnostic_repeat | pooled_fixed | 3169 | 3.15786 | 4.46871 | 0.4755 | 0.7867 | 7.5638 | 14.4856 | 0.11098 | 5.52080 | 0.4708 | 0.7678 | 2.8930 | 1.5325 | 1.6865 | 1.3968 |
| diagnostic_repeat | online_update | 3169 | 2.99537 | 4.24769 | 0.4913 | 0.7851 | 7.3000 | 13.9862 | 0.10570 | 5.09390 | 0.5036 | 0.8021 | 2.6999 | 1.4987 | 1.6300 | 1.3165 |

Strict-threshold Brier scores by threshold are in `scorecard.json` (`headline.byBlock[*].arms[*].fpts.brier_*`). Opportunity per-minute errors and denominators are in `headline.byBlock[*].arms[*].opportunity`.

## Paired differences (anchor-arm contrasts)

Week-block bootstrap: ISO-week blocks of target date, 2,000 replicates, seed 20261220, case weights. Player-cluster: whole player IDs resampled with the same seed/replicates. Values are `left minus right`; negative CRPS/minutes MAE/Brier is better.

### CRPS

| Block | Contrast | CRPS point | Week-block 95% CI | Player-cluster 95% CI | Week upper < 0 |
|---|---:|---:|---:|---:|---:|
| confirmation | hmm_role_off_minus_hmm_current | -0.04583 | -0.04583 [-0.06179, -0.03028] | -0.04583 [-0.06361, -0.02816] | yes |
| confirmation | hmm_dispersion_minus_hmm_current | 0.00571 | 0.00571 [-0.00645, 0.01879] | 0.00571 [-0.00785, 0.02108] | no |
| confirmation | recent_workload_minus_hmm_current | -0.05084 | -0.05084 [-0.07239, -0.03273] | -0.05084 [-0.07725, -0.02377] | yes |
| confirmation | pooled_fixed_minus_hmm_current | 0.23562 | 0.23562 [0.17223, 0.29264] | 0.23562 [0.17514, 0.30556] | no |
| confirmation | online_update_minus_hmm_current | 0.00880 | 0.00880 [-0.01267, 0.03128] | 0.00880 [-0.01925, 0.03858] | no |
| confirmation | online_update_minus_pooled_fixed | -0.22682 | -0.22682 [-0.27010, -0.17727] | -0.22682 [-0.28706, -0.17404] | yes |
| final_validation | hmm_role_off_minus_hmm_current | -0.05296 | -0.05296 [-0.07109, -0.03444] | -0.05296 [-0.07228, -0.03417] | yes |
| final_validation | hmm_dispersion_minus_hmm_current | 0.03295 | 0.03295 [-0.00920, 0.07914] | 0.03295 [0.00479, 0.06353] | no |
| final_validation | recent_workload_minus_hmm_current | -0.11860 | -0.11860 [-0.16568, -0.06645] | -0.11860 [-0.15216, -0.08876] | yes |
| final_validation | pooled_fixed_minus_hmm_current | 0.50795 | 0.50795 [0.35596, 0.63595] | 0.50795 [0.37142, 0.64605] | no |
| final_validation | online_update_minus_hmm_current | -0.03112 | -0.03112 [-0.06055, 0.00129] | -0.03112 [-0.07205, 0.00865] | no |
| final_validation | online_update_minus_pooled_fixed | -0.53907 | -0.53907 [-0.64979, -0.39282] | -0.53907 [-0.67159, -0.41437] | yes |

### Mean Brier and minutes median MAE

| Block | Contrast | Mean Brier Δ (95% CI) | Minutes MAE Δ (95% CI) |
|---|---:|---:|---:|
| confirmation | hmm_role_off_minus_hmm_current | -0.00076 [-0.00114, -0.00045] | -0.13626 [-0.23699, -0.05804] |
| confirmation | hmm_dispersion_minus_hmm_current | -0.00025 [-0.00077, 0.00020] | 0.00000 [-0.00000, 0.00000] |
| confirmation | recent_workload_minus_hmm_current | -0.00123 [-0.00197, -0.00057] | -0.14672 [-0.23737, -0.08612] |
| confirmation | pooled_fixed_minus_hmm_current | 0.00891 [0.00627, 0.01146] | 0.43833 [0.34310, 0.52650] |
| confirmation | online_update_minus_hmm_current | 0.00072 [-0.00027, 0.00174] | 0.08695 [0.03856, 0.12875] |
| confirmation | online_update_minus_pooled_fixed | -0.00819 [-0.00989, -0.00637] | -0.35138 [-0.43093, -0.27319] |
| final_validation | hmm_role_off_minus_hmm_current | -0.00105 [-0.00158, -0.00046] | -0.02118 [-0.06463, 0.01892] |
| final_validation | hmm_dispersion_minus_hmm_current | 0.00149 [0.00014, 0.00330] | -0.00011 [-0.00023, -0.00000] |
| final_validation | recent_workload_minus_hmm_current | -0.00329 [-0.00472, -0.00169] | -0.14226 [-0.18282, -0.09287] |
| final_validation | pooled_fixed_minus_hmm_current | 0.01740 [0.01195, 0.02211] | 1.05770 [0.84995, 1.23939] |
| final_validation | online_update_minus_hmm_current | -0.00080 [-0.00188, 0.00047] | 0.16286 [0.10836, 0.24041] |
| final_validation | online_update_minus_pooled_fixed | -0.01820 [-0.02223, -0.01285] | -0.89484 [-1.10456, -0.62504] |

### FPTS coverage and width

| Block | Contrast | Cov50 Δ (95% CI) | Cov80 Δ (95% CI) | Width50 Δ | Width80 Δ |
|---|---:|---:|---:|---:|---:|
| confirmation | hmm_role_off_minus_hmm_current | 0.0340 [0.0251, 0.0433] | 0.0502 [0.0452, 0.0559] | 0.3717 | 0.7058 |
| confirmation | hmm_dispersion_minus_hmm_current | 0.0398 [0.0360, 0.0435] | 0.0519 [0.0483, 0.0550] | 0.6505 | 1.2640 |
| confirmation | recent_workload_minus_hmm_current | 0.0714 [0.0633, 0.0794] | 0.0948 [0.0894, 0.1008] | 1.3208 | 2.6075 |
| confirmation | pooled_fixed_minus_hmm_current | 0.0489 [0.0395, 0.0581] | 0.0642 [0.0588, 0.0701] | 1.4990 | 2.9809 |
| confirmation | online_update_minus_hmm_current | 0.0574 [0.0485, 0.0652] | 0.0770 [0.0709, 0.0830] | 1.1846 | 2.3458 |
| confirmation | online_update_minus_pooled_fixed | 0.0085 [0.0043, 0.0135] | 0.0128 [0.0074, 0.0177] | -0.3144 | -0.6351 |
| final_validation | hmm_role_off_minus_hmm_current | 0.0269 [0.0213, 0.0335] | 0.0350 [0.0276, 0.0455] | 0.1752 | 0.3343 |
| final_validation | hmm_dispersion_minus_hmm_current | 0.0347 [0.0283, 0.0410] | 0.0430 [0.0306, 0.0549] | 0.5697 | 1.1435 |
| final_validation | recent_workload_minus_hmm_current | 0.1147 [0.0995, 0.1321] | 0.1335 [0.1099, 0.1585] | 1.8225 | 3.6021 |
| final_validation | pooled_fixed_minus_hmm_current | 0.0697 [0.0554, 0.0809] | 0.0897 [0.0702, 0.1084] | 2.7945 | 5.5291 |
| final_validation | online_update_minus_hmm_current | 0.1000 [0.0860, 0.1166] | 0.1211 [0.1019, 0.1391] | 1.8398 | 3.6385 |
| final_validation | online_update_minus_pooled_fixed | 0.0304 [0.0177, 0.0473] | 0.0314 [0.0291, 0.0348] | -0.9548 | -1.8906 |

### Minutes coverage and width

| Block | Contrast | Min cov50 Δ (95% CI) | Min cov80 Δ (95% CI) | Min width50 Δ | Min width80 Δ |
|---|---:|---:|---:|---:|---:|
| confirmation | hmm_role_off_minus_hmm_current | 0.0898 [0.0825, 0.0963] | 0.1302 [0.1231, 0.1365] | 1.5436 | 3.1561 |
| confirmation | hmm_dispersion_minus_hmm_current | 0.1369 [0.1282, 0.1447] | 0.1816 [0.1731, 0.1888] | 2.4880 | 4.7989 |
| confirmation | recent_workload_minus_hmm_current | 0.1957 [0.1844, 0.2061] | 0.2405 [0.2261, 0.2525] | 3.5403 | 6.4255 |
| confirmation | pooled_fixed_minus_hmm_current | 0.1544 [0.1403, 0.1670] | 0.1930 [0.1808, 0.2043] | 3.4965 | 6.3375 |
| confirmation | online_update_minus_hmm_current | 0.1612 [0.1527, 0.1706] | 0.2038 [0.1905, 0.2150] | 3.1857 | 5.7731 |
| confirmation | online_update_minus_pooled_fixed | 0.0068 [0.0001, 0.0161] | 0.0108 [0.0054, 0.0165] | -0.3108 | -0.5643 |
| final_validation | hmm_role_off_minus_hmm_current | 0.0608 [0.0530, 0.0679] | 0.0940 [0.0867, 0.1016] | 1.0055 | 2.0339 |
| final_validation | hmm_dispersion_minus_hmm_current | 0.1220 [0.1114, 0.1329] | 0.1630 [0.1530, 0.1718] | 2.3195 | 4.4627 |
| final_validation | recent_workload_minus_hmm_current | 0.2646 [0.2360, 0.3037] | 0.3178 [0.2760, 0.3650] | 4.8698 | 8.8868 |
| final_validation | pooled_fixed_minus_hmm_current | 0.1911 [0.1703, 0.2087] | 0.2630 [0.2315, 0.2908] | 5.4696 | 10.0310 |
| final_validation | online_update_minus_hmm_current | 0.2387 [0.2133, 0.2696] | 0.3083 [0.2682, 0.3520] | 4.9661 | 9.0960 |
| final_validation | online_update_minus_pooled_fixed | 0.0476 [0.0297, 0.0737] | 0.0454 [0.0270, 0.0726] | -0.5035 | -0.9349 |

## Cohorts

### confirmation

| Cohort | Eligible auth cases | Common cases | Common outcomes | Common weeks | Weight | Claimable | CRPS hmm_current | CRPS pooled_fixed | CRPS online_update | online−pooled CRPS (95% CI) | MinMAE hmm_current | MinMAE online_update | Usable cov hmm_current | Usable cov online_update |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| debut | 61 | 0 | 0 | 0 | 0.00 | no | — | — | — | — | — | — | 0.0000 | 1.0000 |
| early1 | 17 | 17 | 12 | 3 | 5.67 | no | 3.27585 | 3.60561 | 2.97870 | -0.62690 [-0.75879, -0.40503] | 5.33216 | 10.53275 | 1.0000 | 1.0000 |
| early2 | 17 | 17 | 13 | 5 | 5.67 | no | 2.10280 | 3.43282 | 2.90242 | -0.53040 [-2.60664, 0.36719] | 4.43265 | 10.40814 | 1.0000 | 1.0000 |
| early3 | 35 | 35 | 20 | 8 | 11.67 | no | 3.07240 | 3.30304 | 3.04937 | -0.25367 [-1.54149, 0.79632] | 7.73933 | 8.80129 | 1.0000 | 1.0000 |
| early4 | 23 | 23 | 18 | 7 | 7.67 | no | 2.48584 | 3.27789 | 2.66833 | -0.60956 [-2.59405, 0.65831] | 5.08594 | 7.05768 | 1.0000 | 1.0000 |
| early5 | 22 | 22 | 14 | 6 | 7.33 | no | 4.10732 | 4.88060 | 4.00538 | -0.87521 [-3.28003, 0.31243] | 5.57424 | 6.65939 | 1.0000 | 1.0000 |
| early1to5 | 114 | 114 | 50 | 10 | 38.00 | no | 3.03953 | 3.66688 | 3.12454 | -0.54234 [-1.48259, -0.02003] | 5.93411 | 8.53398 | 1.0000 | 1.0000 |
| trueRookieAll | 2625 | 2564 | 860 | 13 | 854.67 | no | 3.11395 | 3.47925 | 3.10171 | -0.37754 [-0.46652, -0.28475] | 6.18493 | 6.27574 | 0.9768 | 1.0000 |
| sustainedOpeningStart | 432 | 427 | 143 | 13 | 142.33 | yes | 3.39115 | 3.43862 | 3.38839 | -0.05023 [-0.15552, 0.06500] | 4.79592 | 4.97553 | 0.9884 | 1.0000 |
| injuryReturn | 5100 | 4988 | 1674 | 13 | 1662.67 | yes | 3.18512 | 3.32041 | 3.20599 | -0.11442 [-0.14474, -0.08423] | 5.23617 | 5.37203 | 0.9780 | 1.0000 |
| absenceLength1 | 2775 | 2750 | 921 | 13 | 916.67 | yes | 3.25135 | 3.41442 | 3.27881 | -0.13561 [-0.19235, -0.08266] | 4.98609 | 5.15614 | 0.9910 | 1.0000 |
| absenceLength2to3 | 1095 | 1082 | 362 | 13 | 360.67 | yes | 3.17420 | 3.30166 | 3.21730 | -0.08436 [-0.15576, -0.02304] | 5.52340 | 5.53258 | 0.9881 | 1.0000 |
| absenceLength4to7 | 630 | 608 | 204 | 13 | 202.67 | yes | 2.91453 | 3.02126 | 2.97703 | -0.04423 [-0.14281, 0.01685] | 5.40296 | 5.76935 | 0.9651 | 1.0000 |
| absenceLength8plus | 600 | 548 | 187 | 13 | 182.67 | yes | 3.17451 | 3.21757 | 3.07230 | -0.14526 [-0.25127, -0.05605] | 5.73895 | 5.69762 | 0.9133 | 1.0000 |
| returnH0 | 1278 | 1198 | 402 | 13 | 399.33 | yes | 3.21909 | 3.38706 | 3.23999 | -0.14707 [-0.23651, -0.06191] | 5.91218 | 6.03610 | 0.9374 | 1.0000 |
| returnH1 | 990 | 970 | 328 | 13 | 323.33 | yes | 3.10937 | 3.21337 | 3.13709 | -0.07628 [-0.14820, -0.00738] | 4.96597 | 5.26740 | 0.9798 | 1.0000 |
| returnH2 | 810 | 802 | 270 | 13 | 267.33 | yes | 2.96245 | 3.21104 | 3.05771 | -0.15333 [-0.24388, -0.05588] | 4.81921 | 5.05409 | 0.9901 | 1.0000 |
| returnH3 | 753 | 750 | 251 | 13 | 250.00 | yes | 3.44012 | 3.64241 | 3.48301 | -0.15940 [-0.24629, -0.09204] | 5.10452 | 5.15809 | 0.9960 | 1.0000 |
| returnH4 | 693 | 692 | 231 | 13 | 230.67 | yes | 3.32248 | 3.39102 | 3.31683 | -0.07419 [-0.15831, 0.00636] | 5.28388 | 5.29262 | 0.9986 | 1.0000 |
| returnH5 | 576 | 576 | 192 | 13 | 192.00 | yes | 3.05501 | 3.01022 | 2.96392 | -0.04629 [-0.13416, 0.02139] | 4.97986 | 4.98372 | 1.0000 | 1.0000 |
| roleExpansion | 4483 | 4483 | 2174 | 13 | 1494.33 | yes | 3.45411 | 3.55451 | 3.46700 | -0.08751 [-0.10318, -0.07212] | 5.75188 | 5.82258 | 1.0000 | 1.0000 |
| roleContraction | 3161 | 3161 | 1555 | 13 | 1053.67 | yes | 3.17722 | 3.19913 | 3.17565 | -0.02348 [-0.03303, -0.01175] | 4.93267 | 4.99328 | 1.0000 | 1.0000 |
| oneGameSpike | 1300 | 1300 | 1062 | 13 | 433.33 | yes | 3.35640 | 3.50546 | 3.30919 | -0.19628 [-0.24984, -0.14066] | 6.30360 | 6.22820 | 1.0000 | 1.0000 |
| overtimeTrigger | 423 | 423 | 373 | 13 | 141.00 | yes | 2.92802 | 3.15636 | 2.95244 | -0.20392 [-0.35312, -0.07665] | 4.92150 | 5.04969 | 1.0000 | 1.0000 |
| hotShootingTrigger | 2186 | 2186 | 1596 | 13 | 728.67 | yes | 3.39110 | 3.53401 | 3.42532 | -0.10869 [-0.14219, -0.07281] | 4.58200 | 4.68913 | 1.0000 | 1.0000 |
| teammateAbsenceOpening | 2475 | 2475 | 1544 | 13 | 825.00 | yes | 3.27467 | 3.60376 | 3.29193 | -0.31183 [-0.44888, -0.17282] | 5.92956 | 5.95924 | 1.0000 | 1.0000 |
| stableRole | 7344 | 7309 | 3110 | 13 | 2436.33 | yes | 3.09253 | 3.50180 | 3.08858 | -0.41322 [-0.53161, -0.29394] | 5.31668 | 5.35093 | 0.9952 | 1.0000 |
| allEligible | 18654 | 18473 | 6179 | 13 | 6157.67 | yes | 3.17467 | 3.41029 | 3.18347 | -0.22682 [-0.27010, -0.17727] | 5.36109 | 5.44804 | 0.9903 | 1.0000 |

### final_validation

| Cohort | Eligible auth cases | Common cases | Common outcomes | Common weeks | Weight | Claimable | CRPS hmm_current | CRPS pooled_fixed | CRPS online_update | online−pooled CRPS (95% CI) | MinMAE hmm_current | MinMAE online_update | Usable cov hmm_current | Usable cov online_update |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| debut | 138 | 0 | 0 | 0 | 0.00 | no | — | — | — | — | — | — | 0.0000 | 1.0000 |
| early1 | 87 | 87 | 68 | 6 | 29.00 | no | 2.46281 | 6.30687 | 3.25291 | -3.05395 [-3.75132, -1.80758] | 5.35502 | 8.06805 | 1.0000 | 1.0000 |
| early2 | 87 | 87 | 70 | 7 | 29.00 | no | 2.61023 | 5.69287 | 2.76832 | -2.92456 [-3.40636, -1.51664] | 5.30964 | 7.00603 | 1.0000 | 1.0000 |
| early3 | 91 | 91 | 77 | 5 | 30.33 | no | 3.11638 | 5.38318 | 2.92711 | -2.45606 [-3.20700, -1.45534] | 5.15440 | 6.70641 | 1.0000 | 1.0000 |
| early4 | 83 | 83 | 75 | 5 | 27.67 | no | 3.20856 | 5.82977 | 2.97116 | -2.85860 [-4.30376, -1.25260] | 5.18930 | 5.83731 | 1.0000 | 1.0000 |
| early5 | 74 | 74 | 62 | 8 | 24.67 | no | 2.60676 | 4.85394 | 2.67043 | -2.18351 [-3.49018, -0.66256] | 6.40859 | 6.14685 | 1.0000 | 1.0000 |
| early1to5 | 422 | 422 | 193 | 9 | 140.67 | no | 2.80606 | 5.63248 | 2.92520 | -2.70729 [-3.17549, -1.93131] | 5.45456 | 6.77984 | 1.0000 | 1.0000 |
| trueRookieAll | 1329 | 1191 | 417 | 9 | 397.00 | no | 2.98086 | 6.37658 | 3.00208 | -3.37450 [-3.87878, -2.85653] | 5.12236 | 5.63183 | 0.8962 | 1.0000 |
| sustainedOpeningStart | 246 | 220 | 77 | 9 | 73.33 | yes | 3.92074 | 4.81499 | 4.14153 | -0.67346 [-1.16760, -0.09151] | 3.45481 | 5.09192 | 0.8943 | 1.0000 |
| injuryReturn | 2982 | 2951 | 987 | 9 | 983.67 | yes | 3.07056 | 3.30664 | 3.12765 | -0.17899 [-0.26520, -0.10224] | 5.05130 | 5.31240 | 0.9896 | 1.0000 |
| absenceLength1 | 1770 | 1768 | 590 | 9 | 589.33 | yes | 3.18744 | 3.43281 | 3.28059 | -0.15222 [-0.23366, -0.07074] | 5.05045 | 5.20390 | 0.9989 | 1.0000 |
| absenceLength2to3 | 657 | 650 | 218 | 9 | 216.67 | yes | 2.79963 | 2.85906 | 2.76004 | -0.09902 [-0.21857, 0.01028] | 4.81092 | 5.01063 | 0.9893 | 1.0000 |
| absenceLength4to7 | 330 | 311 | 105 | 8 | 103.67 | yes | 3.04329 | 3.73549 | 3.16449 | -0.57100 [-0.90502, -0.22716] | 4.45511 | 5.60288 | 0.9424 | 1.0000 |
| absenceLength8plus | 225 | 222 | 74 | 7 | 74.00 | yes | 2.97115 | 3.01151 | 2.93435 | -0.07715 [-0.17305, 0.00594] | 6.59709 | 6.65314 | 0.9867 | 1.0000 |
| returnH0 | 732 | 713 | 238 | 9 | 237.67 | yes | 3.07392 | 3.43266 | 3.20423 | -0.22843 [-0.35144, -0.09059] | 5.89095 | 6.17149 | 0.9740 | 1.0000 |
| returnH1 | 576 | 569 | 191 | 9 | 189.67 | yes | 2.97068 | 3.26453 | 3.07780 | -0.18673 [-0.36893, -0.03853] | 4.59633 | 5.07296 | 0.9878 | 1.0000 |
| returnH2 | 576 | 573 | 192 | 8 | 191.00 | yes | 3.08643 | 3.20854 | 3.05528 | -0.15326 [-0.28537, -0.03111] | 5.00704 | 5.25183 | 0.9948 | 1.0000 |
| returnH3 | 420 | 419 | 140 | 8 | 139.67 | yes | 2.99575 | 3.39115 | 3.12235 | -0.26880 [-0.46598, -0.10242] | 4.46679 | 4.71679 | 0.9976 | 1.0000 |
| returnH4 | 357 | 356 | 119 | 8 | 118.67 | yes | 3.14306 | 3.13266 | 3.14024 | 0.00759 [-0.11289, 0.19072] | 4.73771 | 4.96070 | 0.9972 | 1.0000 |
| returnH5 | 321 | 321 | 107 | 7 | 107.00 | yes | 3.22903 | 3.35912 | 3.16805 | -0.19108 [-0.46152, 0.03832] | 5.18248 | 5.10424 | 1.0000 | 1.0000 |
| roleExpansion | 3207 | 3207 | 1551 | 9 | 1069.00 | yes | 3.32680 | 3.26607 | 3.24816 | -0.01791 [-0.04795, 0.03594] | 5.43304 | 5.46063 | 1.0000 | 1.0000 |
| roleContraction | 3047 | 3047 | 1439 | 9 | 1015.67 | yes | 3.30419 | 3.34829 | 3.22090 | -0.12739 [-0.17473, -0.06576] | 5.90068 | 5.83074 | 1.0000 | 1.0000 |
| oneGameSpike | 956 | 956 | 763 | 9 | 318.67 | yes | 3.28828 | 3.40631 | 3.30145 | -0.10486 [-0.22979, 0.02326] | 6.03458 | 5.93807 | 1.0000 | 1.0000 |
| overtimeTrigger | 590 | 590 | 489 | 8 | 196.67 | yes | 3.22570 | 3.50218 | 3.12726 | -0.37492 [-0.51994, -0.25559] | 5.14310 | 4.87234 | 1.0000 | 1.0000 |
| hotShootingTrigger | 1561 | 1561 | 1164 | 9 | 520.33 | yes | 3.49948 | 3.59133 | 3.42972 | -0.16161 [-0.25978, -0.05353] | 4.74957 | 4.77065 | 1.0000 | 1.0000 |
| teammateAbsenceOpening | 2332 | 2332 | 1513 | 9 | 777.33 | yes | 3.32083 | 3.66181 | 3.23229 | -0.42952 [-0.58635, -0.24683] | 5.47607 | 5.69065 | 1.0000 | 1.0000 |
| stableRole | 6082 | 6058 | 2552 | 9 | 2019.33 | yes | 3.17639 | 4.10340 | 3.14936 | -0.95405 [-1.24325, -0.60900] | 5.07998 | 5.30392 | 0.9961 | 1.0000 |
| allEligible | 14667 | 14497 | 4856 | 9 | 4832.33 | yes | 3.21103 | 3.71897 | 3.17991 | -0.53907 [-0.64979, -0.39282] | 5.27676 | 5.43962 | 0.9884 | 1.0000 |

## Early response

### Role episodes (primary 1-day lead)

| Block | Direction | Arm | Eligible episodes | Met within 5 | Censored at h5 | Censored incomplete | Met rate | Median updates | Median elapsed days |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| confirmation | expansion | hmm_current | 960 | 409 | 60 | 491 | 0.4260 | 1.00 | 1.00 |
| confirmation | expansion | hmm_role_off | 960 | 367 | 63 | 530 | 0.3823 | 1.00 | 2.00 |
| confirmation | expansion | hmm_dispersion | 960 | 417 | 57 | 486 | 0.4344 | 1.00 | 1.00 |
| confirmation | expansion | recent_workload | 960 | 389 | 57 | 514 | 0.4052 | 1.00 | 2.00 |
| confirmation | expansion | pooled_fixed | 960 | 262 | 76 | 622 | 0.2729 | 1.00 | 1.00 |
| confirmation | expansion | online_update | 960 | 323 | 70 | 567 | 0.3365 | 1.00 | 1.00 |
| confirmation | contraction | hmm_current | 672 | 246 | 54 | 372 | 0.3661 | 1.00 | 2.00 |
| confirmation | contraction | hmm_role_off | 672 | 263 | 49 | 360 | 0.3914 | 1.00 | 2.00 |
| confirmation | contraction | hmm_dispersion | 672 | 244 | 55 | 373 | 0.3631 | 1.00 | 1.00 |
| confirmation | contraction | recent_workload | 672 | 312 | 42 | 318 | 0.4643 | 1.00 | 2.00 |
| confirmation | contraction | pooled_fixed | 672 | 265 | 55 | 352 | 0.3943 | 1.00 | 1.00 |
| confirmation | contraction | online_update | 672 | 298 | 51 | 323 | 0.4435 | 1.00 | 1.00 |
| final_validation | expansion | hmm_current | 541 | 273 | 32 | 236 | 0.5046 | 1.00 | 2.00 |
| final_validation | expansion | hmm_role_off | 541 | 246 | 34 | 261 | 0.4547 | 1.00 | 2.00 |
| final_validation | expansion | hmm_dispersion | 541 | 272 | 34 | 235 | 0.5028 | 1.00 | 2.00 |
| final_validation | expansion | recent_workload | 541 | 292 | 32 | 217 | 0.5397 | 1.00 | 2.00 |
| final_validation | expansion | pooled_fixed | 541 | 166 | 54 | 321 | 0.3068 | 1.00 | 2.00 |
| final_validation | expansion | online_update | 541 | 253 | 37 | 251 | 0.4677 | 1.00 | 2.00 |
| final_validation | contraction | hmm_current | 525 | 282 | 35 | 208 | 0.5371 | 1.00 | 2.00 |
| final_validation | contraction | hmm_role_off | 525 | 293 | 34 | 198 | 0.5581 | 1.00 | 2.00 |
| final_validation | contraction | hmm_dispersion | 525 | 281 | 33 | 211 | 0.5352 | 1.00 | 2.00 |
| final_validation | contraction | recent_workload | 525 | 298 | 34 | 193 | 0.5676 | 1.00 | 2.00 |
| final_validation | contraction | pooled_fixed | 525 | 231 | 41 | 253 | 0.4400 | 1.00 | 2.00 |
| final_validation | contraction | online_update | 525 | 305 | 29 | 191 | 0.5810 | 1.00 | 2.00 |

### Rookies (early buckets 1-5)

| Block | Arm | Eligible players | Evaluable | Met | Censored at bucket 5 | Censored incomplete | Met rate | Median bucket | Median elapsed days |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| confirmation | hmm_current | 31 | 31 | 11 | 5 | 15 | 0.3548 | 1.00 | 2.00 |
| confirmation | hmm_role_off | 31 | 31 | 9 | 5 | 17 | 0.2903 | 1.00 | 1.00 |
| confirmation | hmm_dispersion | 31 | 31 | 11 | 5 | 15 | 0.3548 | 1.00 | 2.00 |
| confirmation | recent_workload | 31 | 31 | 20 | 3 | 8 | 0.6452 | 1.00 | 7.50 |
| confirmation | pooled_fixed | 31 | 31 | 0 | 5 | 26 | 0.0000 | — | — |
| confirmation | online_update | 31 | 31 | 11 | 5 | 15 | 0.3548 | 1.00 | 2.00 |
| final_validation | hmm_current | 60 | 60 | 22 | 8 | 30 | 0.3667 | 1.00 | 3.00 |
| final_validation | hmm_role_off | 60 | 60 | 17 | 11 | 32 | 0.2833 | 1.00 | 1.00 |
| final_validation | hmm_dispersion | 60 | 60 | 22 | 8 | 30 | 0.3667 | 1.00 | 3.00 |
| final_validation | recent_workload | 60 | 60 | 21 | 11 | 28 | 0.3500 | 1.00 | 1.00 |
| final_validation | pooled_fixed | 60 | 60 | 0 | 22 | 38 | 0.0000 | — | — |
| final_validation | online_update | 60 | 60 | 11 | 16 | 33 | 0.1833 | 1.00 | 1.00 |

### Injury returns (h0-h5)

| Block | Arm | Eligible episodes | Evaluable | Met by h5 | Censored at h5 | Censored incomplete | Met rate | Median first horizon | Median elapsed days |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| confirmation | hmm_current | 1041 | 1028 | 443 | 169 | 416 | 0.4309 | 0.00 | -1.00 |
| confirmation | hmm_role_off | 1041 | 1028 | 373 | 190 | 465 | 0.3628 | 0.00 | -1.00 |
| confirmation | hmm_dispersion | 1041 | 1028 | 446 | 163 | 419 | 0.4339 | 0.00 | -1.00 |
| confirmation | recent_workload | 1041 | 1041 | 308 | 233 | 500 | 0.2959 | 0.00 | -1.00 |
| confirmation | pooled_fixed | 1041 | 1041 | 0 | 363 | 678 | 0.0000 | — | — |
| confirmation | online_update | 1041 | 1041 | 49 | 335 | 657 | 0.0471 | 3.00 | 5.00 |
| final_validation | hmm_current | 404 | 401 | 174 | 74 | 153 | 0.4339 | 0.00 | -1.00 |
| final_validation | hmm_role_off | 404 | 401 | 160 | 78 | 163 | 0.3990 | 0.00 | -1.00 |
| final_validation | hmm_dispersion | 404 | 401 | 165 | 77 | 159 | 0.4115 | 0.00 | -1.00 |
| final_validation | recent_workload | 404 | 404 | 129 | 105 | 170 | 0.3193 | 0.00 | -1.00 |
| final_validation | pooled_fixed | 404 | 404 | 0 | 173 | 231 | 0.0000 | — | — |
| final_validation | online_update | 404 | 404 | 30 | 155 | 219 | 0.0743 | 0.00 | -1.00 |

## False breakout / overreaction

### Case-level role expansion

| Block | Arm | Eligible | Usable | Upward revisions | False breakouts | False/upward | False/eligible | Upward/usable |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| confirmation | hmm_current | 4483 | 4483 | 1368 | 856 | 0.6257 | 0.1909 | 0.3052 |
| confirmation | hmm_role_off | 4483 | 4483 | 1182 | 725 | 0.6134 | 0.1617 | 0.2637 |
| confirmation | hmm_dispersion | 4483 | 4483 | 1393 | 868 | 0.6231 | 0.1936 | 0.3107 |
| confirmation | recent_workload | 4483 | 4483 | 1119 | 649 | 0.5800 | 0.1448 | 0.2496 |
| confirmation | pooled_fixed | 4483 | 4483 | 897 | 548 | 0.6109 | 0.1222 | 0.2001 |
| confirmation | online_update | 4483 | 4483 | 1074 | 654 | 0.6089 | 0.1459 | 0.2396 |
| final_validation | hmm_current | 3207 | 3207 | 1177 | 815 | 0.6924 | 0.2541 | 0.3670 |
| final_validation | hmm_role_off | 3207 | 3207 | 1020 | 714 | 0.7000 | 0.2226 | 0.3181 |
| final_validation | hmm_dispersion | 3207 | 3207 | 1154 | 804 | 0.6967 | 0.2507 | 0.3598 |
| final_validation | recent_workload | 3207 | 3207 | 1094 | 738 | 0.6746 | 0.2301 | 0.3411 |
| final_validation | pooled_fixed | 3207 | 3207 | 668 | 473 | 0.7081 | 0.1475 | 0.2083 |
| final_validation | online_update | 3207 | 3207 | 967 | 648 | 0.6701 | 0.2021 | 0.3015 |

### Controls (noRoleChange subset, case-weighted)

| Block | Control cohort | Arm | Eligible | Upward/usable | False/upward | False/eligible (control rate) |
|---|---:|---:|---:|---:|---:|---:|
| confirmation | oneGameSpike | hmm_current | 351 | 0.4017 | 0.5461 | 0.2194 |
| confirmation | oneGameSpike | online_update | 351 | 0.4473 | 0.5478 | 0.2450 |
| confirmation | overtimeTrigger | hmm_current | 207 | 0.3237 | 0.8657 | 0.2802 |
| confirmation | overtimeTrigger | online_update | 207 | 0.3430 | 0.8169 | 0.2802 |
| confirmation | hotShootingTrigger | hmm_current | 1205 | 0.2440 | 0.7517 | 0.1834 |
| confirmation | hotShootingTrigger | online_update | 1205 | 0.1751 | 0.6872 | 0.1203 |
| confirmation | teammateAbsenceOpening | hmm_current | 1288 | 0.2655 | 0.6433 | 0.1708 |
| confirmation | teammateAbsenceOpening | online_update | 1288 | 0.3075 | 0.6919 | 0.2127 |
| final_validation | oneGameSpike | hmm_current | 265 | 0.3925 | 0.6827 | 0.2679 |
| final_validation | oneGameSpike | online_update | 265 | 0.4868 | 0.6357 | 0.3094 |
| final_validation | overtimeTrigger | hmm_current | 287 | 0.1568 | 0.7333 | 0.1150 |
| final_validation | overtimeTrigger | online_update | 287 | 0.2369 | 0.7353 | 0.1742 |
| final_validation | hotShootingTrigger | hmm_current | 857 | 0.2159 | 0.7622 | 0.1645 |
| final_validation | hotShootingTrigger | online_update | 857 | 0.1552 | 0.7594 | 0.1179 |
| final_validation | teammateAbsenceOpening | hmm_current | 1069 | 0.2413 | 0.7791 | 0.1880 |
| final_validation | teammateAbsenceOpening | online_update | 1069 | 0.2816 | 0.7874 | 0.2217 |

### Episode-level overreaction (role expansion)

| Block | Arm | Episodes | With upward revision | Follow-up evaluable | Sustained | False positive | Incomplete follow-up | False/evaluable |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| confirmation | hmm_current | 960 | 359 | 259 | 100 | 159 | 100 | 0.6139 |
| confirmation | hmm_role_off | 960 | 316 | 234 | 93 | 141 | 82 | 0.6026 |
| confirmation | hmm_dispersion | 960 | 370 | 267 | 104 | 163 | 103 | 0.6105 |
| confirmation | recent_workload | 960 | 323 | 242 | 96 | 146 | 81 | 0.6033 |
| confirmation | pooled_fixed | 960 | 221 | 165 | 60 | 105 | 56 | 0.6364 |
| confirmation | online_update | 960 | 266 | 197 | 73 | 124 | 69 | 0.6294 |
| final_validation | hmm_current | 541 | 252 | 237 | 69 | 168 | 15 | 0.7089 |
| final_validation | hmm_role_off | 541 | 215 | 202 | 56 | 146 | 13 | 0.7228 |
| final_validation | hmm_dispersion | 541 | 251 | 235 | 69 | 166 | 16 | 0.7064 |
| final_validation | recent_workload | 541 | 248 | 227 | 72 | 155 | 21 | 0.6828 |
| final_validation | pooled_fixed | 541 | 137 | 124 | 34 | 90 | 13 | 0.7258 |
| final_validation | online_update | 541 | 218 | 199 | 65 | 134 | 19 | 0.6734 |

## Gate status

| Arm | Role | Criteria | Confirmation | Final validation | Earns prospective test | Decision | Reasons |
|---|---:|---:|---:|---:|---:|---:|---:|
| hmm_role_off | control | core | fail | fail | no | not_candidate | confirmation:failed:roleExpansionFalseBreakoutAtMost25pct; confirmation:inconclusive:usableCoverageFocalCohortsAtLeastHmmCurrent; final_validation:failed:roleExpansionFalseBreakoutAtMost25pct; final_validation:inconclusive:usableCoverageFocalCohortsAtLeastHmmCurrent; notACandidateArm:control |
| hmm_dispersion | candidate | dispersion | pass | fail | no | does_not_earn | final_validation:failed:dispersionCrpsDeteriorationAtMost0.5pct; final_validation:failed:dispersionStrictBrierDeteriorationAtMost0.001 |
| recent_workload | reference | core | fail | fail | no | not_candidate | confirmation:failed:roleExpansionFalseBreakoutAtMost25pct; confirmation:inconclusive:usableCoverageFocalCohortsAtLeastHmmCurrent; final_validation:failed:roleExpansionFalseBreakoutAtMost25pct; final_validation:inconclusive:usableCoverageFocalCohortsAtLeastHmmCurrent; notACandidateArm:reference |
| pooled_fixed | prior_comparator | core | fail | fail | no | not_candidate | confirmation:failed:crpsImprovementAtLeast1pct; confirmation:failed:minutesMedianMaeDeteriorationAtMost0.5pct; confirmation:failed:pairedCrpsUpperBelowZero; confirmation:failed:roleExpansionEarlyResponseWithinFiveAtLeast30pct; confirmation:failed:roleExpansionFalseBreakoutAtMost25pct; confirmation:failed:strictBrierDeteriorationAtMost0.001; confirmation:inconclusive:usableCoverageFocalCohortsAtLeastHmmCurrent; final_validation:failed:crpsImprovementAtLeast1pct; final_validation:failed:minutesMedianMaeDeteriorationAtMost0.5pct; final_validation:failed:pairedCrpsUpperBelowZero; final_validation:failed:roleExpansionFalseBreakoutAtMost25pct; final_validation:failed:strictBrierDeteriorationAtMost0.001; final_validation:inconclusive:usableCoverageFocalCohortsAtLeastHmmCurrent; notACandidateArm:prior_comparator |
| online_update | candidate | core | fail | fail | no | does_not_earn | confirmation:failed:crpsImprovementAtLeast1pct; confirmation:failed:minutesMedianMaeDeteriorationAtMost0.5pct; confirmation:failed:pairedCrpsUpperBelowZero; confirmation:failed:roleExpansionFalseBreakoutAtMost25pct; confirmation:inconclusive:usableCoverageFocalCohortsAtLeastHmmCurrent; final_validation:failed:crpsImprovementAtLeast1pct; final_validation:failed:minutesMedianMaeDeteriorationAtMost0.5pct; final_validation:failed:pairedCrpsUpperBelowZero; final_validation:failed:roleExpansionFalseBreakoutAtMost25pct; final_validation:inconclusive:usableCoverageFocalCohortsAtLeastHmmCurrent |

### Candidate gate facts

| Arm | Block | Status | CRPS rel change | CRPS upper95 | Brier Δ | MinMAE rel Δ | Usable overall | FB rate | ER met rate | ER median updates | Online vs pooled CRPS rel | Online vs pooled upper95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| hmm_dispersion | confirmation | pass | 0.00180 | — | -0.000251 | — | — | — | — | — | — | — |
| hmm_dispersion | final_validation | fail | 0.01026 | — | 0.001492 | — | — | — | — | — | — | — |
| online_update | confirmation | fail | -0.00277 | 0.03128 | 0.000718 | 0.01622 | 1.0000 | 0.6089 | 0.3365 | 1.00 | 0.06651 | -0.17727 |
| online_update | final_validation | fail | 0.00969 | 0.00129 | -0.000804 | 0.03086 | 1.0000 | 0.6701 | 0.4677 | 1.00 | 0.14495 | -0.39282 |

All gate checks, failed/inconclusive names, sample minima and prerequisites are in `scorecard.json` under `gateStatus`. `activationAllowed` is **false** for every arm.

## Reproduction

```bash
cd /home/aether/Documents/fantasy/fantasy-projections
PYTHONDONTWRITEBYTECODE=1 model/.venv/bin/python implementation/scripts/eval_online_20261230_grade.py --cases data/eval/20261230/online-role-updates/cases/cases.jsonl.gz --outcomes data/eval/20261230/online-role-updates/cases/outcomes.jsonl.gz --episodes data/eval/20261230/online-role-updates/cases/episodes.jsonl.gz --predictions data/eval/20261230/online-role-updates/predictions/predictions.npz --freeze implementation/evaluation-run-20261230/online-role-updates/freeze.json --output-dir data/eval/20261230/online-role-updates/scorecard
PYTHONDONTWRITEBYTECODE=1 model/.venv/bin/python -m unittest model.test_online_grade
```

Input and output hashes are recorded in `scorecard.json` (`metadata.inputs`, `reproduction`).
