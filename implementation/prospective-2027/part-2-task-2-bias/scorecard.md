# Part II Task 2 — signed median bias scorecard (retrospective diagnostic)

## fit (2328 cases / 2308 usable / 772 outcomes / 2026-W12, 2026-W13)

| Arm | Avail | Fallback | Unavail | FPTS signed median | FPTS median signed | FPTS mean signed | FPTS MAE | FPTS >P50 | Min signed median | Min median signed | Min mean signed | Min MAE | Min >P50 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| released_simulator_core | 2308 | 0 | 20 | 0.567 | 0.150 | 0.144 | 4.226 | 0.510 | -0.038 | -0.175 | -0.069 | 5.402 | 0.489 |
| season_to_date_median | 2308 | 0 | 20 | 1.248 | 0.900 | 0.749 | 4.504 | 0.556 | 0.889 | 0.327 | 0.959 | 5.873 | 0.524 |
| recent_workload | 63 | 0 | 2265 | 1.546 | 0.375 | 0.803 | 4.128 | 0.544 | -0.207 | 0.245 | -0.290 | 4.813 | 0.509 |

| Contrast | Metric | Point | 95% week CI | Cases / outcomes / weeks |
|---|---|---:|---|---|
| season_to_date_median - released_simulator_core | fpts_signed | 0.6809 | [0.6468, 0.6919] | 2308 / 772 / 2 |
| season_to_date_median - released_simulator_core | minutes_signed | 0.9271 | [0.8629, 0.9477] | 2308 / 772 / 2 |
| season_to_date_median - released_simulator_core | fpts_abs | 0.2779 | [0.2360, 0.4080] | 2308 / 772 / 2 |
| season_to_date_median - released_simulator_core | minutes_abs | 0.4705 | [0.3799, 0.7519] | 2308 / 772 / 2 |
| season_to_date_median - released_simulator_core | fpts_above_p50 | 0.0458 | [0.0408, 0.0474] | 2308 / 772 / 2 |
| recent_workload - released_simulator_core | fpts_signed | 0.5786 | [0.5465, 0.6846] | 60 / 56 / 2 |
| recent_workload - released_simulator_core | minutes_signed | 0.6352 | [0.5791, 0.6522] | 60 / 56 / 2 |
| recent_workload - released_simulator_core | fpts_abs | -0.0379 | [-0.3000, 0.0413] | 60 / 56 / 2 |
| recent_workload - released_simulator_core | minutes_abs | -0.0599 | [-0.1040, 0.0860] | 60 / 56 / 2 |
| recent_workload - released_simulator_core | fpts_above_p50 | 0.0179 | [0.0000, 0.0233] | 60 / 56 / 2 |
| season_to_date_median - recent_workload | fpts_signed | 0.2853 | [-0.4942, 0.5209] | 60 / 56 / 2 |
| season_to_date_median - recent_workload | minutes_signed | 0.5669 | [-0.3855, 0.8548] | 60 / 56 / 2 |
| season_to_date_median - recent_workload | fpts_abs | 0.2013 | [0.1907, 0.2365] | 60 / 56 / 2 |
| season_to_date_median - recent_workload | minutes_abs | 0.5558 | [-0.6537, 0.9214] | 60 / 56 / 2 |

### Slices

| Slice | Cases | Arm | FPTS signed median | FPTS median signed | FPTS MAE | FPTS >P50 | Min signed median | Min MAE | Min >P50 |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| stable_role | 876 | released_simulator_core | 0.522 | -0.050 | 4.065 | 0.499 | -0.233 | 5.515 | 0.483 |
| stable_role | 876 | season_to_date_median | 1.040 | 0.525 | 4.308 | 0.537 | 0.443 | 5.946 | 0.510 |
| stable_role | 876 | recent_workload | 1.766 | -0.075 | 4.597 | 0.500 | -2.064 | 5.345 | 0.438 |
| role_change | 923 | released_simulator_core | 0.572 | 0.250 | 4.455 | 0.531 | 0.375 | 5.484 | 0.505 |
| role_change | 923 | season_to_date_median | 1.507 | 1.550 | 4.820 | 0.573 | 1.616 | 6.238 | 0.551 |
| role_change | 923 | recent_workload | 2.120 | 2.950 | 4.342 | 0.661 | 0.971 | 4.936 | 0.536 |
| role_expansion | 589 | released_simulator_core | 0.880 | 0.600 | 4.688 | 0.552 | 0.690 | 5.763 | 0.521 |
| role_expansion | 589 | season_to_date_median | 1.971 | 2.150 | 5.149 | 0.610 | 2.052 | 6.559 | 0.571 |
| role_expansion | 589 | recent_workload | 2.039 | 2.950 | 4.287 | 0.639 | 1.054 | 4.270 | 0.556 |
| role_contraction | 334 | released_simulator_core | 0.449 | 0.250 | 4.151 | 0.526 | -0.021 | 4.993 | 0.500 |
| role_contraction | 334 | season_to_date_median | 1.200 | 0.750 | 4.531 | 0.540 | 1.186 | 5.850 | 0.536 |
| role_contraction | 334 | recent_workload | 2.265 | 2.350 | 4.440 | 0.700 | 0.821 | 6.136 | 0.500 |
| first_appearances_le10 | 166 | released_simulator_core | 0.525 | -0.150 | 4.691 | 0.461 | -0.851 | 6.094 | 0.476 |
| first_appearances_le10 | 166 | season_to_date_median | 0.980 | -0.250 | 4.722 | 0.497 | -0.113 | 5.428 | 0.524 |
| first_appearances_le10 | 166 | recent_workload | 2.435 | -2.175 | 5.907 | 0.333 | 2.253 | 2.542 | 0.667 |
| first_appearances_le5 | 110 | released_simulator_core | 0.704 | -0.100 | 5.078 | 0.462 | -0.584 | 5.936 | 0.436 |
| first_appearances_le5 | 110 | season_to_date_median | 1.409 | 0.850 | 5.212 | 0.530 | 0.016 | 5.477 | 0.496 |
| first_appearances_le5 | 110 | recent_workload | 4.740 | -2.600 | 7.773 | 0.500 | 2.147 | 2.580 | 0.500 |
| debut_or_zero_history | 20 | recent_workload | -3.033 | -3.025 | 3.033 | 0.000 | 4.727 | 4.727 | 1.000 |
| injury_return | 729 | released_simulator_core | 0.380 | -0.150 | 4.330 | 0.486 | -0.682 | 5.060 | 0.449 |
| injury_return | 729 | season_to_date_median | 0.996 | 0.450 | 4.541 | 0.529 | 0.098 | 5.187 | 0.493 |
| injury_return | 729 | recent_workload | 2.335 | 1.000 | 4.345 | 0.643 | 1.146 | 4.681 | 0.571 |
| injury_return_h0 | 189 | released_simulator_core | 0.020 | -0.850 | 4.585 | 0.446 | -2.703 | 5.429 | 0.339 |
| injury_return_h0 | 189 | season_to_date_median | 0.797 | -0.375 | 4.782 | 0.478 | -1.721 | 5.559 | 0.419 |
| injury_return_h0 | 189 | recent_workload | 2.881 | -0.700 | 5.940 | 0.500 | 1.396 | 3.874 | 0.500 |
| injury_return_later | 540 | released_simulator_core | 0.504 | 0.050 | 4.243 | 0.500 | 0.014 | 4.933 | 0.487 |
| injury_return_later | 540 | season_to_date_median | 1.065 | 0.625 | 4.458 | 0.546 | 0.724 | 5.059 | 0.519 |
| injury_return_later | 540 | recent_workload | 2.117 | 1.000 | 3.707 | 0.700 | 1.046 | 5.003 | 0.600 |
| lead_R1 | 776 | released_simulator_core | 0.549 | 0.075 | 4.176 | 0.506 | -0.028 | 5.317 | 0.487 |
| lead_R1 | 776 | season_to_date_median | 1.222 | 0.900 | 4.471 | 0.556 | 0.852 | 5.810 | 0.523 |
| lead_R1 | 776 | recent_workload | 0.156 | -0.675 | 3.508 | 0.500 | -0.323 | 3.877 | 0.444 |
| lead_R3 | 776 | released_simulator_core | 0.509 | 0.125 | 4.216 | 0.508 | -0.111 | 5.384 | 0.485 |
| lead_R3 | 776 | season_to_date_median | 1.220 | 0.875 | 4.493 | 0.555 | 0.846 | 5.851 | 0.523 |
| lead_R3 | 776 | recent_workload | 2.872 | 1.100 | 4.510 | 0.636 | 0.555 | 5.063 | 0.636 |
| lead_R7 | 776 | released_simulator_core | 0.636 | 0.250 | 4.271 | 0.518 | -0.008 | 5.475 | 0.493 |
| lead_R7 | 776 | season_to_date_median | 1.303 | 1.025 | 4.539 | 0.559 | 0.949 | 5.933 | 0.524 |
| lead_R7 | 776 | recent_workload | 2.230 | 0.000 | 5.000 | 0.478 | -0.235 | 4.969 | 0.435 |
| lead_near | 776 | released_simulator_core | 0.549 | 0.075 | 4.176 | 0.506 | -0.028 | 5.317 | 0.487 |
| lead_near | 776 | season_to_date_median | 1.222 | 0.900 | 4.471 | 0.556 | 0.852 | 5.810 | 0.523 |
| lead_near | 776 | recent_workload | 0.156 | -0.675 | 3.508 | 0.500 | -0.323 | 3.877 | 0.444 |
| lead_mid | 776 | released_simulator_core | 0.509 | 0.125 | 4.216 | 0.508 | -0.111 | 5.384 | 0.485 |
| lead_mid | 776 | season_to_date_median | 1.220 | 0.875 | 4.493 | 0.555 | 0.846 | 5.851 | 0.523 |
| lead_mid | 776 | recent_workload | 2.872 | 1.100 | 4.510 | 0.636 | 0.555 | 5.063 | 0.636 |
| lead_far | 776 | released_simulator_core | 0.636 | 0.250 | 4.271 | 0.518 | -0.008 | 5.475 | 0.493 |
| lead_far | 776 | season_to_date_median | 1.303 | 1.025 | 4.539 | 0.559 | 0.949 | 5.933 | 0.524 |
| lead_far | 776 | recent_workload | 2.230 | 0.000 | 5.000 | 0.478 | -0.235 | 4.969 | 0.435 |
| role_bin_low | 803 | released_simulator_core | 0.566 | 0.050 | 4.412 | 0.502 | -0.030 | 4.635 | 0.505 |
| role_bin_low | 803 | season_to_date_median | 1.048 | 0.800 | 4.632 | 0.542 | 0.535 | 4.886 | 0.524 |
| role_bin_low | 803 | recent_workload | 3.305 | 4.075 | 4.740 | 0.824 | 0.417 | 3.911 | 0.706 |
| role_bin_mid | 809 | released_simulator_core | 0.482 | -0.100 | 4.311 | 0.498 | -0.388 | 5.533 | 0.466 |
| role_bin_mid | 809 | season_to_date_median | 1.375 | 0.850 | 4.601 | 0.562 | 0.871 | 5.992 | 0.515 |
| role_bin_mid | 809 | recent_workload | 1.788 | -0.075 | 4.323 | 0.478 | 0.809 | 4.581 | 0.522 |
| role_bin_high | 696 | released_simulator_core | 0.765 | 0.400 | 3.963 | 0.538 | -0.016 | 6.185 | 0.477 |
| role_bin_high | 696 | season_to_date_median | 1.623 | 1.250 | 4.274 | 0.590 | 1.340 | 6.828 | 0.527 |
| role_bin_high | 696 | recent_workload | -0.356 | -0.700 | 2.933 | 0.389 | -2.553 | 5.639 | 0.222 |
| history_bin_thin | 271 | released_simulator_core | 1.235 | 0.600 | 4.660 | 0.530 | 0.124 | 6.119 | 0.532 |
| history_bin_thin | 271 | season_to_date_median | 1.797 | 1.400 | 4.791 | 0.577 | 1.376 | 5.932 | 0.593 |
| history_bin_thin | 271 | recent_workload | 1.446 | -0.075 | 3.559 | 0.200 | -0.001 | 2.879 | 0.400 |
| history_bin_medium | 1312 | released_simulator_core | 0.672 | 0.475 | 4.201 | 0.537 | 0.383 | 5.572 | 0.503 |
| history_bin_medium | 1312 | season_to_date_median | 1.502 | 1.300 | 4.549 | 0.575 | 1.479 | 6.160 | 0.549 |
| history_bin_medium | 1312 | recent_workload | 1.737 | 1.600 | 4.085 | 0.621 | 1.019 | 5.081 | 0.586 |
| history_bin_deep | 745 | released_simulator_core | 0.394 | -0.225 | 4.255 | 0.478 | -0.220 | 4.963 | 0.487 |
| history_bin_deep | 745 | season_to_date_median | 0.978 | 0.650 | 4.542 | 0.545 | 0.487 | 5.504 | 0.509 |
| history_bin_deep | 745 | recent_workload | 1.327 | 0.050 | 4.307 | 0.522 | -1.797 | 4.895 | 0.435 |
| control_hot_shooting | 282 | released_simulator_core | 0.607 | 0.025 | 4.612 | 0.502 | 1.114 | 5.324 | 0.533 |
| control_hot_shooting | 282 | season_to_date_median | 1.210 | 0.775 | 4.946 | 0.545 | 1.677 | 5.987 | 0.549 |
| control_hot_shooting | 282 | recent_workload | -1.547 | -2.175 | 2.634 | 0.375 | -1.047 | 3.816 | 0.500 |
| control_overtime | 106 | released_simulator_core | -0.061 | -0.350 | 3.710 | 0.467 | -0.092 | 4.891 | 0.500 |
| control_overtime | 106 | season_to_date_median | 0.821 | 0.775 | 4.153 | 0.527 | 0.672 | 5.328 | 0.538 |
| control_overtime | 106 | recent_workload | -2.525 | -4.300 | 3.592 | 0.333 | -9.730 | 9.730 | 0.000 |
| control_one_game_spike | 177 | released_simulator_core | 1.266 | 1.025 | 4.429 | 0.597 | 1.808 | 6.330 | 0.585 |
| control_one_game_spike | 177 | season_to_date_median | 1.955 | 2.250 | 4.836 | 0.634 | 2.767 | 7.049 | 0.613 |
| control_one_game_spike | 177 | recent_workload | 0.790 | 0.225 | 1.150 | 0.600 | -1.174 | 2.599 | 0.200 |
| control_teammate_absence_opening | 326 | released_simulator_core | 0.946 | 0.325 | 4.484 | 0.513 | 0.197 | 5.954 | 0.503 |
| control_teammate_absence_opening | 326 | season_to_date_median | 2.173 | 1.725 | 5.000 | 0.592 | 2.155 | 6.584 | 0.585 |
| control_teammate_absence_opening | 326 | recent_workload | -0.069 | 0.225 | 3.265 | 0.583 | -1.331 | 3.256 | 0.333 |
| control_debut | 3 | recent_workload | -3.033 | -3.025 | 3.033 | 0.000 | 4.727 | 4.727 | 1.000 |
| control_early_bucket | 26 | released_simulator_core | 4.142 | 2.725 | 5.608 | 0.833 | -0.040 | 5.525 | 0.417 |
| control_early_bucket | 26 | season_to_date_median | 5.015 | 4.050 | 6.195 | 0.833 | 0.136 | 5.208 | 0.417 |

## confirmation_late (960 cases / 952 usable / 320 outcomes / 2026-W14, 2026-W15)

| Arm | Avail | Fallback | Unavail | FPTS signed median | FPTS median signed | FPTS mean signed | FPTS MAE | FPTS >P50 | Min signed median | Min median signed | Min mean signed | Min MAE | Min >P50 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| released_simulator_core | 952 | 0 | 8 | 0.702 | 0.175 | 0.257 | 4.960 | 0.508 | 1.173 | 1.150 | 1.094 | 6.437 | 0.557 |
| season_to_date_median | 952 | 0 | 8 | 1.245 | 0.900 | 0.733 | 5.231 | 0.547 | 2.053 | 1.760 | 1.938 | 6.833 | 0.579 |
| recent_workload | 40 | 0 | 920 | 1.707 | 2.575 | 0.969 | 5.911 | 0.615 | 2.241 | 2.867 | 2.107 | 6.778 | 0.641 |

| Contrast | Metric | Point | 95% week CI | Cases / outcomes / weeks |
|---|---|---:|---|---|
| season_to_date_median - released_simulator_core | fpts_signed | 0.5430 | [0.5222, 0.6812] | 952 / 320 / 2 |
| season_to_date_median - released_simulator_core | minutes_signed | 0.8800 | [0.8416, 1.1337] | 952 / 320 / 2 |
| season_to_date_median - released_simulator_core | fpts_abs | 0.2705 | [0.2359, 0.4990] | 952 / 320 / 2 |
| season_to_date_median - released_simulator_core | minutes_abs | 0.3965 | [0.3370, 0.7906] | 952 / 320 / 2 |
| season_to_date_median - released_simulator_core | fpts_above_p50 | 0.0385 | [0.0384, 0.0397] | 952 / 320 / 2 |
| recent_workload - released_simulator_core | fpts_signed | 0.4434 | [0.3961, 0.6958] | 38 / 38 / 2 |
| recent_workload - released_simulator_core | minutes_signed | 0.3918 | [0.1101, 1.8944] | 38 / 38 / 2 |
| recent_workload - released_simulator_core | fpts_abs | -0.0421 | [-0.0458, -0.0414] | 38 / 38 / 2 |
| recent_workload - released_simulator_core | minutes_abs | -0.4071 | [-0.5501, 0.3556] | 38 / 38 / 2 |
| recent_workload - released_simulator_core | fpts_above_p50 | 0.0000 | [0.0000, 0.0000] | 38 / 38 / 2 |
| season_to_date_median - recent_workload | fpts_signed | 0.0737 | [-0.4250, 0.1672] | 38 / 38 / 2 |
| season_to_date_median - recent_workload | minutes_signed | 0.2891 | [-0.0153, 0.3462] | 38 / 38 / 2 |
| season_to_date_median - recent_workload | fpts_abs | 0.3447 | [0.0844, 1.7333] | 38 / 38 / 2 |
| season_to_date_median - recent_workload | minutes_abs | 0.6637 | [0.5714, 1.1558] | 38 / 38 / 2 |

### Slices

| Slice | Cases | Arm | FPTS signed median | FPTS median signed | FPTS MAE | FPTS >P50 | Min signed median | Min MAE | Min >P50 |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| stable_role | 352 | released_simulator_core | 1.428 | 1.150 | 5.130 | 0.575 | 1.844 | 6.543 | 0.562 |
| stable_role | 352 | season_to_date_median | 1.953 | 1.650 | 5.424 | 0.609 | 2.744 | 7.055 | 0.595 |
| stable_role | 352 | recent_workload | 2.028 | 2.875 | 7.159 | 0.625 | 2.421 | 7.366 | 0.750 |
| role_change | 405 | released_simulator_core | 0.080 | -0.300 | 5.317 | 0.492 | 0.623 | 6.628 | 0.573 |
| role_change | 405 | season_to_date_median | 0.752 | 1.100 | 5.693 | 0.554 | 1.695 | 7.185 | 0.573 |
| role_change | 405 | recent_workload | 2.348 | 2.575 | 4.991 | 0.714 | 1.551 | 6.059 | 0.571 |
| role_expansion | 258 | released_simulator_core | 0.462 | -0.125 | 5.340 | 0.497 | 1.493 | 6.687 | 0.622 |
| role_expansion | 258 | season_to_date_median | 1.302 | 1.350 | 5.682 | 0.577 | 2.841 | 7.374 | 0.626 |
| role_expansion | 258 | recent_workload | 1.955 | 2.575 | 5.318 | 0.636 | 1.570 | 7.094 | 0.636 |
| role_contraction | 147 | released_simulator_core | -0.197 | 0.175 | 4.955 | 0.519 | 0.490 | 6.634 | 0.562 |
| role_contraction | 147 | season_to_date_median | 0.370 | 1.000 | 5.598 | 0.543 | 1.389 | 7.272 | 0.548 |
| role_contraction | 147 | recent_workload | 3.792 | 4.500 | 3.792 | 1.000 | 1.481 | 2.263 | 0.333 |
| first_appearances_le10 | 87 | released_simulator_core | 2.231 | 0.750 | 4.797 | 0.556 | 7.473 | 9.313 | 0.767 |
| first_appearances_le10 | 87 | season_to_date_median | 2.787 | 1.800 | 4.935 | 0.556 | 8.314 | 9.700 | 0.767 |
| first_appearances_le10 | 87 | recent_workload | 1.032 | 2.800 | 4.840 | 0.667 | 7.312 | 10.334 | 0.778 |
| first_appearances_le5 | 32 | released_simulator_core | 3.027 | 0.750 | 5.575 | 0.583 | 8.825 | 11.378 | 0.667 |
| first_appearances_le5 | 32 | season_to_date_median | 3.223 | 1.800 | 5.580 | 0.500 | 10.039 | 11.515 | 0.667 |
| first_appearances_le5 | 32 | recent_workload | -7.637 | -8.275 | 7.637 | 0.000 | 9.357 | 9.357 | 1.000 |
| debut_or_zero_history | 8 | recent_workload | -7.637 | -8.275 | 7.637 | 0.000 | 9.357 | 9.357 | 1.000 |
| injury_return | 276 | released_simulator_core | 0.075 | -1.000 | 4.409 | 0.428 | 0.953 | 5.912 | 0.551 |
| injury_return | 276 | season_to_date_median | 0.524 | -0.600 | 4.667 | 0.446 | 1.307 | 5.792 | 0.558 |
| injury_return | 276 | recent_workload | 0.642 | -1.725 | 4.652 | 0.500 | 1.895 | 7.335 | 0.500 |
| injury_return_h0 | 60 | released_simulator_core | 0.111 | -0.650 | 3.775 | 0.433 | -1.260 | 4.613 | 0.367 |
| injury_return_h0 | 60 | season_to_date_median | 0.671 | -0.500 | 4.197 | 0.450 | -0.685 | 4.831 | 0.400 |
| injury_return_h0 | 60 | recent_workload | -0.508 | -4.550 | 5.825 | 0.333 | -0.623 | 8.444 | 0.333 |
| injury_return_later | 216 | released_simulator_core | 0.065 | -1.300 | 4.585 | 0.426 | 1.567 | 6.273 | 0.602 |
| injury_return_later | 216 | season_to_date_median | 0.484 | -0.800 | 4.797 | 0.444 | 1.860 | 6.059 | 0.602 |
| injury_return_later | 216 | recent_workload | 1.136 | 1.775 | 4.150 | 0.571 | 2.974 | 6.860 | 0.571 |
| lead_R1 | 320 | released_simulator_core | 0.684 | -0.175 | 4.884 | 0.497 | 1.103 | 6.204 | 0.553 |
| lead_R1 | 320 | season_to_date_median | 1.196 | 0.800 | 5.199 | 0.544 | 1.962 | 6.728 | 0.581 |
| lead_R1 | 320 | recent_workload | 0.444 | -1.525 | 5.565 | 0.500 | 0.732 | 5.041 | 0.500 |
| lead_R3 | 320 | released_simulator_core | 0.727 | 0.250 | 4.983 | 0.511 | 1.145 | 6.525 | 0.552 |
| lead_R3 | 320 | season_to_date_median | 1.260 | 0.900 | 5.224 | 0.549 | 2.001 | 6.825 | 0.574 |
| lead_R3 | 320 | recent_workload | 1.147 | 2.275 | 6.222 | 0.600 | 3.850 | 7.575 | 0.700 |
| lead_R7 | 320 | released_simulator_core | 0.622 | 0.125 | 4.945 | 0.511 | 0.944 | 6.390 | 0.556 |
| lead_R7 | 320 | season_to_date_median | 1.216 | 0.850 | 5.206 | 0.543 | 1.865 | 6.738 | 0.571 |
| lead_R7 | 320 | recent_workload | 2.340 | 3.025 | 6.065 | 0.667 | 2.750 | 7.637 | 0.722 |
| lead_near | 320 | released_simulator_core | 0.684 | -0.175 | 4.884 | 0.497 | 1.103 | 6.204 | 0.553 |
| lead_near | 320 | season_to_date_median | 1.196 | 0.800 | 5.199 | 0.544 | 1.962 | 6.728 | 0.581 |
| lead_near | 320 | recent_workload | 0.444 | -1.525 | 5.565 | 0.500 | 0.732 | 5.041 | 0.500 |
| lead_mid | 320 | released_simulator_core | 0.727 | 0.250 | 4.983 | 0.511 | 1.145 | 6.525 | 0.552 |
| lead_mid | 320 | season_to_date_median | 1.260 | 0.900 | 5.224 | 0.549 | 2.001 | 6.825 | 0.574 |
| lead_mid | 320 | recent_workload | 1.147 | 2.275 | 6.222 | 0.600 | 3.850 | 7.575 | 0.700 |
| lead_far | 320 | released_simulator_core | 0.622 | 0.125 | 4.945 | 0.511 | 0.944 | 6.390 | 0.556 |
| lead_far | 320 | season_to_date_median | 1.216 | 0.850 | 5.206 | 0.543 | 1.865 | 6.738 | 0.571 |
| lead_far | 320 | recent_workload | 2.340 | 3.025 | 6.065 | 0.667 | 2.750 | 7.637 | 0.722 |
| role_bin_low | 318 | released_simulator_core | 0.522 | 0.175 | 5.344 | 0.516 | 0.566 | 5.161 | 0.553 |
| role_bin_low | 318 | season_to_date_median | 1.068 | 0.825 | 5.586 | 0.550 | 1.330 | 5.431 | 0.580 |
| role_bin_low | 318 | recent_workload | 4.364 | 2.875 | 6.971 | 0.643 | 3.650 | 5.957 | 0.786 |
| role_bin_mid | 330 | released_simulator_core | 0.788 | 0.550 | 5.146 | 0.529 | 1.317 | 6.067 | 0.592 |
| role_bin_mid | 330 | season_to_date_median | 1.506 | 1.450 | 5.520 | 0.562 | 2.649 | 6.727 | 0.629 |
| role_bin_mid | 330 | recent_workload | -1.261 | -1.725 | 5.354 | 0.500 | -0.899 | 7.330 | 0.357 |
| role_bin_high | 304 | released_simulator_core | 1.371 | 0.675 | 4.600 | 0.514 | 2.079 | 7.824 | 0.543 |
| role_bin_high | 304 | season_to_date_median | 1.893 | 1.500 | 4.874 | 0.569 | 2.970 | 8.162 | 0.575 |
| role_bin_high | 304 | recent_workload | 3.075 | 2.575 | 5.035 | 0.800 | 3.954 | 6.897 | 0.800 |
| history_bin_thin | 122 | released_simulator_core | 2.318 | 1.100 | 4.725 | 0.574 | 6.666 | 9.153 | 0.744 |
| history_bin_thin | 122 | season_to_date_median | 2.860 | 1.800 | 4.886 | 0.574 | 7.635 | 9.573 | 0.744 |
| history_bin_thin | 122 | recent_workload | 1.032 | 2.800 | 4.840 | 0.667 | 7.312 | 10.334 | 0.778 |
| history_bin_medium | 424 | released_simulator_core | 0.936 | 1.300 | 5.365 | 0.548 | 0.906 | 7.227 | 0.535 |
| history_bin_medium | 424 | season_to_date_median | 1.680 | 2.450 | 5.685 | 0.584 | 2.116 | 7.628 | 0.584 |
| history_bin_medium | 424 | recent_workload | -0.048 | 1.775 | 7.380 | 0.545 | -1.630 | 8.503 | 0.364 |
| history_bin_deep | 414 | released_simulator_core | 0.316 | -0.450 | 4.797 | 0.472 | 0.204 | 4.864 | 0.537 |
| history_bin_deep | 414 | season_to_date_median | 0.604 | 0.350 | 5.108 | 0.519 | 0.694 | 5.411 | 0.540 |
| history_bin_deep | 414 | recent_workload | 3.042 | 2.575 | 5.568 | 0.632 | 2.081 | 4.095 | 0.737 |
| control_hot_shooting | 128 | released_simulator_core | 0.824 | 0.575 | 5.308 | 0.524 | 2.327 | 5.882 | 0.660 |
| control_hot_shooting | 128 | season_to_date_median | 1.580 | 1.050 | 5.575 | 0.578 | 3.182 | 6.346 | 0.650 |
| control_hot_shooting | 128 | recent_workload | 5.600 | 7.025 | 8.283 | 0.667 | 5.194 | 5.194 | 1.000 |
| control_overtime | 22 | released_simulator_core | 0.094 | 1.875 | 5.527 | 0.524 | -0.107 | 3.117 | 0.571 |
| control_overtime | 22 | season_to_date_median | 0.063 | 2.350 | 5.580 | 0.571 | -0.304 | 3.660 | 0.619 |
| control_one_game_spike | 89 | released_simulator_core | 0.933 | 1.100 | 5.068 | 0.542 | 2.865 | 7.293 | 0.718 |
| control_one_game_spike | 89 | season_to_date_median | 1.842 | 2.500 | 5.436 | 0.662 | 4.501 | 8.245 | 0.718 |
| control_one_game_spike | 89 | recent_workload | 2.913 | 2.575 | 2.913 | 1.000 | 5.592 | 5.592 | 1.000 |
| control_teammate_absence_opening | 112 | released_simulator_core | 1.195 | 1.650 | 4.771 | 0.572 | 1.872 | 6.894 | 0.667 |
| control_teammate_absence_opening | 112 | season_to_date_median | 2.049 | 2.325 | 5.109 | 0.667 | 3.344 | 7.623 | 0.667 |
| control_teammate_absence_opening | 112 | recent_workload | 3.138 | 1.775 | 3.138 | 1.000 | 6.817 | 6.817 | 1.000 |
| control_debut | 2 | recent_workload | -7.637 | -8.275 | 7.637 | 0.000 | 9.357 | 9.357 | 1.000 |
| control_early_bucket | 10 | released_simulator_core | -1.183 | -1.550 | 5.708 | 0.250 | 0.656 | 6.306 | 0.500 |
| control_early_bucket | 10 | season_to_date_median | -0.635 | -1.550 | 5.185 | 0.250 | 2.044 | 4.577 | 0.500 |

## diagnostic_repeat (960 cases / 960 usable / 320 outcomes / 2026-W51, 2026-W52, 2026-W53)

| Arm | Avail | Fallback | Unavail | FPTS signed median | FPTS median signed | FPTS mean signed | FPTS MAE | FPTS >P50 | Min signed median | Min median signed | Min mean signed | Min MAE | Min >P50 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| released_simulator_core | 960 | 0 | 0 | 0.930 | 0.800 | 0.372 | 4.240 | 0.532 | 0.707 | 0.717 | 0.791 | 4.853 | 0.558 |
| season_to_date_median | 960 | 3 | 0 | 1.261 | 1.050 | 0.871 | 4.341 | 0.572 | 1.703 | 1.466 | 1.717 | 5.104 | 0.610 |
| recent_workload | 124 | 0 | 836 | 1.169 | 1.100 | 0.385 | 4.691 | 0.569 | 0.613 | 1.000 | 0.549 | 5.105 | 0.573 |

| Contrast | Metric | Point | 95% week CI | Cases / outcomes / weeks |
|---|---|---:|---|---|
| season_to_date_median - released_simulator_core | fpts_signed | 0.3316 | [0.2825, 0.4569] | 960 / 320 / 3 |
| season_to_date_median - released_simulator_core | minutes_signed | 0.9960 | [0.9282, 1.3353] | 960 / 320 / 3 |
| season_to_date_median - released_simulator_core | fpts_abs | 0.1007 | [0.0968, 0.1510] | 960 / 320 / 3 |
| season_to_date_median - released_simulator_core | minutes_abs | 0.2511 | [0.1298, 0.4215] | 960 / 320 / 3 |
| season_to_date_median - released_simulator_core | fpts_above_p50 | 0.0396 | [0.0196, 0.0424] | 960 / 320 / 3 |
| recent_workload - released_simulator_core | fpts_signed | 0.0558 | [-0.0176, 0.6500] | 124 / 116 / 3 |
| recent_workload - released_simulator_core | minutes_signed | 0.0520 | [-0.0395, 1.6222] | 124 / 116 / 3 |
| recent_workload - released_simulator_core | fpts_abs | -0.0170 | [-0.9167, 0.5458] | 124 / 116 / 3 |
| recent_workload - released_simulator_core | minutes_abs | 0.1016 | [-1.0667, 0.6418] | 124 / 116 / 3 |
| recent_workload - released_simulator_core | fpts_above_p50 | 0.0172 | [0.0000, 0.0198] | 124 / 116 / 3 |
| season_to_date_median - recent_workload | fpts_signed | 0.1953 | [-0.7167, 0.2564] | 124 / 116 / 3 |
| season_to_date_median - recent_workload | minutes_signed | 0.8488 | [-0.7200, 0.9056] | 124 / 116 / 3 |
| season_to_date_median - recent_workload | fpts_abs | 0.0448 | [-0.4000, 0.0985] | 124 / 116 / 3 |
| season_to_date_median - recent_workload | minutes_abs | 0.2149 | [-1.0049, 0.3580] | 124 / 116 / 3 |

### Slices

| Slice | Cases | Arm | FPTS signed median | FPTS median signed | FPTS MAE | FPTS >P50 | Min signed median | Min MAE | Min >P50 |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| stable_role | 478 | released_simulator_core | 1.002 | 0.875 | 4.172 | 0.534 | 1.316 | 4.551 | 0.581 |
| stable_role | 478 | season_to_date_median | 1.296 | 1.100 | 4.277 | 0.568 | 2.309 | 4.961 | 0.651 |
| stable_role | 478 | recent_workload | 0.820 | 0.325 | 4.199 | 0.509 | 1.181 | 4.975 | 0.623 |
| role_change | 355 | released_simulator_core | 0.398 | 0.425 | 4.088 | 0.507 | 0.067 | 5.229 | 0.525 |
| role_change | 355 | season_to_date_median | 0.750 | 0.850 | 4.145 | 0.547 | 1.038 | 5.273 | 0.552 |
| role_change | 355 | recent_workload | 1.037 | 1.100 | 4.381 | 0.611 | 1.731 | 4.465 | 0.611 |
| role_expansion | 201 | released_simulator_core | 0.946 | 1.400 | 4.032 | 0.569 | 0.500 | 5.166 | 0.549 |
| role_expansion | 201 | season_to_date_median | 1.563 | 2.050 | 4.073 | 0.634 | 1.943 | 5.301 | 0.610 |
| role_expansion | 201 | recent_workload | 2.411 | 2.625 | 4.602 | 0.739 | 2.284 | 4.921 | 0.652 |
| role_contraction | 154 | released_simulator_core | -0.214 | -1.625 | 4.379 | 0.429 | -0.448 | 5.161 | 0.494 |
| role_contraction | 154 | season_to_date_median | -0.242 | -1.100 | 4.433 | 0.446 | -0.141 | 5.119 | 0.475 |
| role_contraction | 154 | recent_workload | -1.393 | -2.975 | 3.989 | 0.385 | 0.752 | 3.658 | 0.538 |
| first_appearances_le10 | 30 | released_simulator_core | -0.209 | -0.650 | 2.451 | 0.400 | -0.924 | 3.487 | 0.433 |
| first_appearances_le10 | 30 | season_to_date_median | 1.319 | 1.025 | 3.124 | 0.700 | 1.618 | 4.658 | 0.600 |
| first_appearances_le10 | 30 | recent_workload | -3.638 | -5.050 | 4.362 | 0.250 | -8.187 | 8.187 | 0.000 |
| first_appearances_le5 | 4 | released_simulator_core | -0.642 | -0.650 | 0.642 | 0.000 | -2.850 | 2.850 | 0.000 |
| first_appearances_le5 | 4 | season_to_date_median | -0.475 | -1.100 | 0.625 | 0.500 | -0.208 | 0.408 | 0.500 |
| first_appearances_le5 | 4 | recent_workload | -5.050 | -5.050 | 5.050 | 0.000 | -10.167 | 10.167 | 0.000 |
| injury_return | 216 | released_simulator_core | 1.217 | 0.950 | 4.324 | 0.551 | -0.437 | 4.837 | 0.495 |
| injury_return | 216 | season_to_date_median | 1.717 | 1.050 | 4.442 | 0.620 | 0.852 | 4.877 | 0.565 |
| injury_return | 216 | recent_workload | 1.588 | 1.400 | 5.748 | 0.548 | -1.464 | 5.670 | 0.452 |
| injury_return_h0 | 45 | released_simulator_core | 0.979 | -0.625 | 5.276 | 0.400 | -3.221 | 5.220 | 0.400 |
| injury_return_h0 | 45 | season_to_date_median | 1.809 | 0.150 | 5.377 | 0.600 | -2.030 | 5.266 | 0.556 |
| injury_return_h0 | 45 | recent_workload | 0.066 | -2.975 | 6.359 | 0.375 | -6.514 | 8.883 | 0.250 |
| injury_return_later | 171 | released_simulator_core | 1.279 | 1.150 | 4.074 | 0.591 | 0.295 | 4.736 | 0.520 |
| injury_return_later | 171 | season_to_date_median | 1.693 | 1.200 | 4.196 | 0.626 | 1.611 | 4.774 | 0.567 |
| injury_return_later | 171 | recent_workload | 2.117 | 1.450 | 5.535 | 0.609 | 0.293 | 4.552 | 0.522 |
| lead_R1 | 320 | released_simulator_core | 0.993 | 0.850 | 4.232 | 0.541 | 0.713 | 4.821 | 0.562 |
| lead_R1 | 320 | season_to_date_median | 1.249 | 1.025 | 4.303 | 0.572 | 1.657 | 4.990 | 0.606 |
| lead_R1 | 320 | recent_workload | 1.226 | 1.200 | 4.654 | 0.579 | 0.670 | 4.703 | 0.579 |
| lead_R3 | 320 | released_simulator_core | 0.945 | 0.775 | 4.225 | 0.528 | 0.736 | 4.798 | 0.566 |
| lead_R3 | 320 | season_to_date_median | 1.240 | 0.900 | 4.336 | 0.562 | 1.700 | 5.061 | 0.613 |
| lead_R3 | 320 | recent_workload | -0.909 | -3.000 | 4.453 | 0.375 | -1.736 | 4.145 | 0.375 |
| lead_R7 | 320 | released_simulator_core | 0.851 | 0.575 | 4.263 | 0.528 | 0.673 | 4.939 | 0.547 |
| lead_R7 | 320 | season_to_date_median | 1.294 | 1.050 | 4.383 | 0.581 | 1.753 | 5.260 | 0.613 |
| lead_R7 | 320 | recent_workload | -2.381 | -3.925 | 7.003 | 0.222 | -1.320 | 9.488 | 0.444 |
| lead_near | 320 | released_simulator_core | 0.993 | 0.850 | 4.232 | 0.541 | 0.713 | 4.821 | 0.562 |
| lead_near | 320 | season_to_date_median | 1.249 | 1.025 | 4.303 | 0.572 | 1.657 | 4.990 | 0.606 |
| lead_near | 320 | recent_workload | 1.226 | 1.200 | 4.654 | 0.579 | 0.670 | 4.703 | 0.579 |
| lead_mid | 320 | released_simulator_core | 0.945 | 0.775 | 4.225 | 0.528 | 0.736 | 4.798 | 0.566 |
| lead_mid | 320 | season_to_date_median | 1.240 | 0.900 | 4.336 | 0.562 | 1.700 | 5.061 | 0.613 |
| lead_mid | 320 | recent_workload | -0.909 | -3.000 | 4.453 | 0.375 | -1.736 | 4.145 | 0.375 |
| lead_far | 320 | released_simulator_core | 0.851 | 0.575 | 4.263 | 0.528 | 0.673 | 4.939 | 0.547 |
| lead_far | 320 | season_to_date_median | 1.294 | 1.050 | 4.383 | 0.581 | 1.753 | 5.260 | 0.613 |
| lead_far | 320 | recent_workload | -2.381 | -3.925 | 7.003 | 0.222 | -1.320 | 9.488 | 0.444 |
| role_bin_low | 282 | released_simulator_core | 1.255 | 1.275 | 4.721 | 0.557 | 0.567 | 4.130 | 0.563 |
| role_bin_low | 282 | season_to_date_median | 1.310 | 1.400 | 4.823 | 0.588 | 1.193 | 4.304 | 0.619 |
| role_bin_low | 282 | recent_workload | 0.857 | 0.025 | 4.992 | 0.514 | 0.232 | 3.738 | 0.595 |
| role_bin_mid | 383 | released_simulator_core | 0.835 | 0.850 | 4.282 | 0.552 | 0.678 | 4.795 | 0.575 |
| role_bin_mid | 383 | season_to_date_median | 1.221 | 1.400 | 4.381 | 0.594 | 1.646 | 4.955 | 0.628 |
| role_bin_mid | 383 | recent_workload | 0.904 | 0.500 | 5.571 | 0.558 | -0.217 | 5.571 | 0.500 |
| role_bin_high | 295 | released_simulator_core | 0.985 | 0.750 | 3.855 | 0.529 | 1.245 | 5.796 | 0.582 |
| role_bin_high | 295 | season_to_date_median | 1.502 | 0.750 | 3.868 | 0.575 | 2.525 | 6.240 | 0.610 |
| role_bin_high | 295 | recent_workload | 0.891 | 1.200 | 3.533 | 0.576 | 1.647 | 5.649 | 0.606 |
| history_bin_thin | 77 | released_simulator_core | 1.436 | -0.125 | 3.980 | 0.481 | 1.868 | 5.323 | 0.617 |
| history_bin_thin | 77 | season_to_date_median | 2.425 | 2.000 | 4.602 | 0.642 | 3.867 | 6.443 | 0.691 |
| history_bin_thin | 77 | recent_workload | -0.056 | -2.125 | 4.475 | 0.500 | -0.966 | 7.821 | 0.375 |
| history_bin_medium | 229 | released_simulator_core | 0.330 | -0.725 | 4.167 | 0.472 | 0.679 | 5.771 | 0.502 |
| history_bin_medium | 229 | season_to_date_median | 0.808 | 0.175 | 4.077 | 0.519 | 1.690 | 5.611 | 0.558 |
| history_bin_medium | 229 | recent_workload | 0.080 | -1.625 | 4.056 | 0.375 | -0.514 | 4.715 | 0.458 |
| history_bin_deep | 654 | released_simulator_core | 1.050 | 0.950 | 4.279 | 0.555 | 0.558 | 4.448 | 0.570 |
| history_bin_deep | 654 | season_to_date_median | 1.240 | 1.200 | 4.387 | 0.576 | 1.414 | 4.734 | 0.618 |
| history_bin_deep | 654 | recent_workload | 1.597 | 1.550 | 4.893 | 0.631 | 1.086 | 4.957 | 0.625 |
| control_hot_shooting | 122 | released_simulator_core | 1.503 | -0.450 | 5.034 | 0.483 | 0.754 | 3.952 | 0.610 |
| control_hot_shooting | 122 | season_to_date_median | 1.736 | 0.200 | 4.959 | 0.525 | 1.301 | 4.049 | 0.644 |
| control_hot_shooting | 122 | recent_workload | 2.499 | 0.500 | 6.122 | 0.588 | 1.078 | 5.030 | 0.588 |
| control_overtime | 33 | released_simulator_core | 0.521 | -1.625 | 6.187 | 0.450 | 0.341 | 8.950 | 0.500 |
| control_overtime | 33 | season_to_date_median | 0.495 | -1.550 | 6.186 | 0.450 | 0.931 | 9.037 | 0.500 |
| control_overtime | 33 | recent_workload | -1.285 | -4.000 | 6.630 | 0.400 | -2.243 | 11.691 | 0.300 |
| control_one_game_spike | 31 | released_simulator_core | 1.585 | 2.700 | 5.108 | 0.647 | 0.746 | 5.251 | 0.647 |
| control_one_game_spike | 31 | season_to_date_median | 2.277 | 1.550 | 4.898 | 0.706 | 1.732 | 5.401 | 0.647 |
| control_one_game_spike | 31 | recent_workload | 1.330 | 1.200 | 4.060 | 0.600 | 0.366 | 1.784 | 0.400 |
| control_teammate_absence_opening | 52 | released_simulator_core | 3.154 | 1.950 | 4.815 | 0.714 | 2.802 | 4.506 | 0.730 |
| control_teammate_absence_opening | 52 | season_to_date_median | 3.591 | 3.150 | 5.009 | 0.730 | 4.384 | 5.400 | 0.825 |
| control_teammate_absence_opening | 52 | recent_workload | 7.800 | 6.500 | 7.800 | 1.000 | 4.139 | 4.777 | 0.500 |
| control_early_bucket | 4 | released_simulator_core | -0.642 | -0.650 | 0.642 | 0.000 | -2.850 | 2.850 | 0.000 |
| control_early_bucket | 4 | season_to_date_median | -0.475 | -1.100 | 0.625 | 0.500 | -0.208 | 0.408 | 0.500 |
| control_early_bucket | 4 | recent_workload | -5.050 | -5.050 | 5.050 | 0.000 | -10.167 | 10.167 | 0.000 |

