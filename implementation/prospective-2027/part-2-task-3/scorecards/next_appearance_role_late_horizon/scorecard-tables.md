# Prospective-2027 retrospective/diagnostic scorecard

**Retrospective/diagnostic only; `activationAllowed=false`.** Inspected Task 2 blocks are labelled development/diagnostic.

- Cases: 396 (182 authoritative played; 396 distinct outcomes; 3 ISO weeks)
- Arms: fixed_workload, constant_hazard, duration_hazard, ii2_robust_duration, retained_recent_workload, retained_hmm_current; control: fixed_workload
- Draw count: 320; bootstrap: 2,000 week-block replicates, seed 20261220

## Coverage (full eligible cohort)

| Arm | Cases | Auth played | Forecast available | Release-eligible | Issued | Fallback | Official zero | Diagnostic | Abstained | Error | Missing | Verified DNP | Pending | Missing outcome | Unverified |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fixed_workload | 396 | 182 | 100.00% | 0.00% | 0 | 0 | 0 | 396 | 0 | 0 | 0 | 44 | 0 | 0 | 170 |
| constant_hazard | 396 | 182 | 100.00% | 0.00% | 0 | 0 | 0 | 396 | 0 | 0 | 0 | 44 | 0 | 0 | 170 |
| duration_hazard | 396 | 182 | 100.00% | 0.00% | 0 | 0 | 0 | 396 | 0 | 0 | 0 | 44 | 0 | 0 | 170 |
| ii2_robust_duration | 396 | 182 | 100.00% | 0.00% | 0 | 0 | 0 | 396 | 0 | 0 | 0 | 44 | 0 | 0 | 170 |
| retained_recent_workload | 396 | 182 | 100.00% | 0.00% | 0 | 0 | 0 | 396 | 0 | 0 | 0 | 44 | 0 | 0 | 170 |
| retained_hmm_current | 396 | 182 | 100.00% | 0.00% | 0 | 0 | 0 | 396 | 0 | 0 | 0 | 44 | 0 | 0 | 170 |

## Matched performance on authoritative played outcomes

| Arm | Set | Cases | Outcomes | Weeks | FPTS CRPS | FPTS med MAE | FPTS cov50 | FPTS cov80 | FPTS w80 | Mean Brier | Min med MAE | Min cov50 | Min cov80 | Min w80 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fixed_workload | common | 182 | 182 | 3 | 2.6453 | 3.7058 | 0.5330 | 0.8516 | 13.9982 | 0.09280 | 5.1310 | 0.5220 | 0.8132 | 16.8753 |
| fixed_workload | standalone | 182 | 182 | 3 | 2.6453 | 3.7058 | 0.5330 | 0.8516 | 13.9982 | 0.09280 | 5.1310 | 0.5220 | 0.8132 | 16.8753 |
| constant_hazard | common | 182 | 182 | 3 | 2.7707 | 3.8390 | 0.5659 | 0.8681 | 14.9516 | 0.09751 | 5.2979 | 0.5769 | 0.8132 | 19.1049 |
| constant_hazard | standalone | 182 | 182 | 3 | 2.7707 | 3.8390 | 0.5659 | 0.8681 | 14.9516 | 0.09751 | 5.2979 | 0.5769 | 0.8132 | 19.1049 |
| duration_hazard | common | 182 | 182 | 3 | 2.7545 | 3.8174 | 0.5659 | 0.8626 | 14.9118 | 0.09718 | 5.2650 | 0.5714 | 0.8132 | 19.0239 |
| duration_hazard | standalone | 182 | 182 | 3 | 2.7545 | 3.8174 | 0.5659 | 0.8626 | 14.9118 | 0.09718 | 5.2650 | 0.5714 | 0.8132 | 19.0239 |
| ii2_robust_duration | common | 182 | 182 | 3 | 2.7904 | 3.8942 | 0.5495 | 0.8681 | 15.1088 | 0.09899 | 5.2449 | 0.5934 | 0.8297 | 19.6190 |
| ii2_robust_duration | standalone | 182 | 182 | 3 | 2.7904 | 3.8942 | 0.5495 | 0.8681 | 15.1088 | 0.09899 | 5.2449 | 0.5934 | 0.8297 | 19.6190 |
| retained_recent_workload | common | 182 | 182 | 3 | 2.6453 | 3.7058 | 0.5330 | 0.8516 | 13.9982 | 0.09284 | 5.1310 | 0.5220 | 0.8132 | 16.8753 |
| retained_recent_workload | standalone | 182 | 182 | 3 | 2.6453 | 3.7058 | 0.5330 | 0.8516 | 13.9982 | 0.09284 | 5.1310 | 0.5220 | 0.8132 | 16.8753 |
| retained_hmm_current | common | 182 | 182 | 3 | 2.6789 | 3.7731 | 0.4670 | 0.7857 | 12.4858 | 0.09150 | 4.9691 | 0.3571 | 0.5824 | 9.8871 |
| retained_hmm_current | standalone | 182 | 182 | 3 | 2.6789 | 3.7731 | 0.4670 | 0.7857 | 12.4858 | 0.09150 | 4.9691 | 0.3571 | 0.5824 | 9.8871 |

## Paired contrasts (left minus right; negative is better)

| Contrast | Cases | Outcomes | Weeks | FPTS CRPS Δ (95% week CI) | Relative CRPS % | Mean Brier Δ | Minutes MAE Δ |
|---|---:|---:|---:|---|---:|---:|---:|
| constant_hazard - fixed_workload | 182 | 182 | 3 | +0.12547 [-0.07716, +0.13294] | 4.74 | +0.00472 [-0.01810, +0.00543] | +0.16689 [+0.05548, +0.24290] |
| duration_hazard - fixed_workload | 182 | 182 | 3 | +0.10922 [-0.05596, +0.11938] | 4.13 | +0.00438 [-0.01296, +0.00502] | +0.13392 [+0.02690, +0.25000] |
| ii2_robust_duration - fixed_workload | 182 | 182 | 3 | +0.14516 [-0.24171, +0.17902] | 5.49 | +0.00620 [-0.03282, +0.00940] | +0.11386 [+0.02262, +0.20000] |
| retained_recent_workload - fixed_workload | 182 | 182 | 3 | +0.00000 [-0.00000, +0.00000] | 0.00 | +0.00004 [-0.00029, +0.00006] | +0.00000 [+0.00000, +0.00000] |
| retained_hmm_current - fixed_workload | 182 | 182 | 3 | +0.03365 [+0.00707, +0.09244] | 1.27 | -0.00130 [-0.00381, +0.00109] | -0.16192 [-0.44380, +0.02713] |

## By block

### diagnostic_repeat

| Arm | Cases | Outcomes | Weeks | FPTS CRPS | Mean Brier | FPTS cov50 | FPTS cov80 | Min med MAE | Min cov50 | Min cov80 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fixed_workload | 182 | 182 | 3 | 2.6453 | 0.09280 | 0.5330 | 0.8516 | 5.1310 | 0.5220 | 0.8132 |
| constant_hazard | 182 | 182 | 3 | 2.7707 | 0.09751 | 0.5659 | 0.8681 | 5.2979 | 0.5769 | 0.8132 |
| duration_hazard | 182 | 182 | 3 | 2.7545 | 0.09718 | 0.5659 | 0.8626 | 5.2650 | 0.5714 | 0.8132 |
| ii2_robust_duration | 182 | 182 | 3 | 2.7904 | 0.09899 | 0.5495 | 0.8681 | 5.2449 | 0.5934 | 0.8297 |
| retained_recent_workload | 182 | 182 | 3 | 2.6453 | 0.09284 | 0.5330 | 0.8516 | 5.1310 | 0.5220 | 0.8132 |
| retained_hmm_current | 182 | 182 | 3 | 2.6789 | 0.09150 | 0.4670 | 0.7857 | 4.9691 | 0.3571 | 0.5824 |

- constant_hazard - fixed_workload: n=182, outcomes=182; FPTS CRPS Δ +0.12547 [-0.07716, +0.13294]; relative 4.74%
- duration_hazard - fixed_workload: n=182, outcomes=182; FPTS CRPS Δ +0.10922 [-0.05596, +0.11938]; relative 4.13%
- ii2_robust_duration - fixed_workload: n=182, outcomes=182; FPTS CRPS Δ +0.14516 [-0.24171, +0.17902]; relative 5.49%
- retained_recent_workload - fixed_workload: n=182, outcomes=182; FPTS CRPS Δ +0.00000 [-0.00000, +0.00000]; relative 0.00%
- retained_hmm_current - fixed_workload: n=182, outcomes=182; FPTS CRPS Δ +0.03365 [+0.00707, +0.09244]; relative 1.27%
