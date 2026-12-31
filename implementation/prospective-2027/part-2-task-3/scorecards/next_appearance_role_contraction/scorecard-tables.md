# Prospective-2027 retrospective/diagnostic scorecard

**Retrospective/diagnostic only; `activationAllowed=false`.** Inspected Task 2 blocks are labelled development/diagnostic.

- Cases: 309 (152 authoritative played; 309 distinct outcomes; 3 ISO weeks)
- Arms: fixed_workload, constant_hazard, duration_hazard, ii2_robust_duration, retained_recent_workload, retained_hmm_current; control: fixed_workload
- Draw count: 320; bootstrap: 2,000 week-block replicates, seed 20261220

## Coverage (full eligible cohort)

| Arm | Cases | Auth played | Forecast available | Release-eligible | Issued | Fallback | Official zero | Diagnostic | Abstained | Error | Missing | Verified DNP | Pending | Missing outcome | Unverified |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fixed_workload | 309 | 152 | 100.00% | 0.00% | 0 | 0 | 0 | 309 | 0 | 0 | 0 | 20 | 0 | 0 | 137 |
| constant_hazard | 309 | 152 | 100.00% | 0.00% | 0 | 0 | 0 | 309 | 0 | 0 | 0 | 20 | 0 | 0 | 137 |
| duration_hazard | 309 | 152 | 100.00% | 0.00% | 0 | 0 | 0 | 309 | 0 | 0 | 0 | 20 | 0 | 0 | 137 |
| ii2_robust_duration | 309 | 152 | 100.00% | 0.00% | 0 | 0 | 0 | 309 | 0 | 0 | 0 | 20 | 0 | 0 | 137 |
| retained_recent_workload | 309 | 152 | 100.00% | 0.00% | 0 | 0 | 0 | 309 | 0 | 0 | 0 | 20 | 0 | 0 | 137 |
| retained_hmm_current | 309 | 152 | 100.00% | 0.00% | 0 | 0 | 0 | 309 | 0 | 0 | 0 | 20 | 0 | 0 | 137 |

## Matched performance on authoritative played outcomes

| Arm | Set | Cases | Outcomes | Weeks | FPTS CRPS | FPTS med MAE | FPTS cov50 | FPTS cov80 | FPTS w80 | Mean Brier | Min med MAE | Min cov50 | Min cov80 | Min w80 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fixed_workload | common | 152 | 152 | 3 | 2.9650 | 4.2842 | 0.4934 | 0.8355 | 14.9388 | 0.11101 | 4.5426 | 0.5855 | 0.8750 | 17.2309 |
| fixed_workload | standalone | 152 | 152 | 3 | 2.9650 | 4.2842 | 0.4934 | 0.8355 | 14.9388 | 0.11101 | 4.5426 | 0.5855 | 0.8750 | 17.2309 |
| constant_hazard | common | 152 | 152 | 3 | 3.0528 | 4.3561 | 0.4934 | 0.8553 | 16.0725 | 0.11517 | 4.7732 | 0.5921 | 0.8750 | 18.9076 |
| constant_hazard | standalone | 152 | 152 | 3 | 3.0528 | 4.3561 | 0.4934 | 0.8553 | 16.0725 | 0.11517 | 4.7732 | 0.5921 | 0.8750 | 18.9076 |
| duration_hazard | common | 152 | 152 | 3 | 3.0429 | 4.3117 | 0.4934 | 0.8487 | 15.9809 | 0.11431 | 4.7238 | 0.5855 | 0.8750 | 18.8164 |
| duration_hazard | standalone | 152 | 152 | 3 | 3.0429 | 4.3117 | 0.4934 | 0.8487 | 15.9809 | 0.11431 | 4.7238 | 0.5855 | 0.8750 | 18.8164 |
| ii2_robust_duration | common | 152 | 152 | 3 | 3.0901 | 4.3768 | 0.4605 | 0.8487 | 15.9503 | 0.11625 | 4.8575 | 0.5987 | 0.8750 | 19.1592 |
| ii2_robust_duration | standalone | 152 | 152 | 3 | 3.0901 | 4.3768 | 0.4605 | 0.8487 | 15.9503 | 0.11625 | 4.8575 | 0.5987 | 0.8750 | 19.1592 |
| retained_recent_workload | common | 152 | 152 | 3 | 2.9650 | 4.2842 | 0.4934 | 0.8289 | 14.9388 | 0.11090 | 4.5426 | 0.5855 | 0.8750 | 17.2309 |
| retained_recent_workload | standalone | 152 | 152 | 3 | 2.9650 | 4.2842 | 0.4934 | 0.8289 | 14.9388 | 0.11090 | 4.5426 | 0.5855 | 0.8750 | 17.2309 |
| retained_hmm_current | common | 152 | 152 | 3 | 3.0757 | 4.4253 | 0.4211 | 0.7368 | 13.1702 | 0.11408 | 4.9748 | 0.3684 | 0.6118 | 9.5309 |
| retained_hmm_current | standalone | 152 | 152 | 3 | 3.0757 | 4.4253 | 0.4211 | 0.7368 | 13.1702 | 0.11408 | 4.9748 | 0.3684 | 0.6118 | 9.5309 |

## Paired contrasts (left minus right; negative is better)

| Contrast | Cases | Outcomes | Weeks | FPTS CRPS Δ (95% week CI) | Relative CRPS % | Mean Brier Δ | Minutes MAE Δ |
|---|---:|---:|---:|---|---:|---:|---:|
| constant_hazard - fixed_workload | 152 | 152 | 3 | +0.08779 [-0.30961, +0.15500] | 2.96 | +0.00416 [-0.02302, +0.00733] | +0.23055 [-0.56250, +0.34229] |
| duration_hazard - fixed_workload | 152 | 152 | 3 | +0.07792 [-0.29823, +0.13684] | 2.63 | +0.00330 [-0.01932, +0.00605] | +0.18121 [-0.37500, +0.31244] |
| ii2_robust_duration - fixed_workload | 152 | 152 | 3 | +0.12511 [-0.62769, +0.18441] | 4.22 | +0.00525 [-0.04126, +0.00857] | +0.31485 [-0.68750, +0.36791] |
| retained_recent_workload - fixed_workload | 152 | 152 | 3 | +0.00000 [-0.00000, +0.00000] | 0.00 | -0.00011 [-0.00016, -0.00006] | +0.00000 [+0.00000, +0.00000] |
| retained_hmm_current - fixed_workload | 152 | 152 | 3 | +0.11068 [-0.15200, +0.12261] | 3.73 | +0.00307 [-0.01174, +0.00395] | +0.43214 [-1.91333, +0.58623] |

## By block

### diagnostic_repeat

| Arm | Cases | Outcomes | Weeks | FPTS CRPS | Mean Brier | FPTS cov50 | FPTS cov80 | Min med MAE | Min cov50 | Min cov80 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fixed_workload | 152 | 152 | 3 | 2.9650 | 0.11101 | 0.4934 | 0.8355 | 4.5426 | 0.5855 | 0.8750 |
| constant_hazard | 152 | 152 | 3 | 3.0528 | 0.11517 | 0.4934 | 0.8553 | 4.7732 | 0.5921 | 0.8750 |
| duration_hazard | 152 | 152 | 3 | 3.0429 | 0.11431 | 0.4934 | 0.8487 | 4.7238 | 0.5855 | 0.8750 |
| ii2_robust_duration | 152 | 152 | 3 | 3.0901 | 0.11625 | 0.4605 | 0.8487 | 4.8575 | 0.5987 | 0.8750 |
| retained_recent_workload | 152 | 152 | 3 | 2.9650 | 0.11090 | 0.4934 | 0.8289 | 4.5426 | 0.5855 | 0.8750 |
| retained_hmm_current | 152 | 152 | 3 | 3.0757 | 0.11408 | 0.4211 | 0.7368 | 4.9748 | 0.3684 | 0.6118 |

- constant_hazard - fixed_workload: n=152, outcomes=152; FPTS CRPS Δ +0.08779 [-0.30961, +0.15500]; relative 2.96%
- duration_hazard - fixed_workload: n=152, outcomes=152; FPTS CRPS Δ +0.07792 [-0.29823, +0.13684]; relative 2.63%
- ii2_robust_duration - fixed_workload: n=152, outcomes=152; FPTS CRPS Δ +0.12511 [-0.62769, +0.18441]; relative 4.22%
- retained_recent_workload - fixed_workload: n=152, outcomes=152; FPTS CRPS Δ +0.00000 [-0.00000, +0.00000]; relative 0.00%
- retained_hmm_current - fixed_workload: n=152, outcomes=152; FPTS CRPS Δ +0.11068 [-0.15200, +0.12261]; relative 3.73%
