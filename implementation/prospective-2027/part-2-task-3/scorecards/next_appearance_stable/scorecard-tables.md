# Prospective-2027 retrospective/diagnostic scorecard

**Retrospective/diagnostic only; `activationAllowed=false`.** Inspected Task 2 blocks are labelled development/diagnostic.

- Cases: 401 (158 authoritative played; 401 distinct outcomes; 3 ISO weeks)
- Arms: fixed_workload, constant_hazard, duration_hazard, ii2_robust_duration, retained_recent_workload, retained_hmm_current; control: fixed_workload
- Draw count: 320; bootstrap: 2,000 week-block replicates, seed 20261220

## Coverage (full eligible cohort)

| Arm | Cases | Auth played | Forecast available | Release-eligible | Issued | Fallback | Official zero | Diagnostic | Abstained | Error | Missing | Verified DNP | Pending | Missing outcome | Unverified |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fixed_workload | 401 | 158 | 100.00% | 0.00% | 0 | 0 | 0 | 401 | 0 | 0 | 0 | 79 | 0 | 0 | 164 |
| constant_hazard | 401 | 158 | 100.00% | 0.00% | 0 | 0 | 0 | 401 | 0 | 0 | 0 | 79 | 0 | 0 | 164 |
| duration_hazard | 401 | 158 | 100.00% | 0.00% | 0 | 0 | 0 | 401 | 0 | 0 | 0 | 79 | 0 | 0 | 164 |
| ii2_robust_duration | 401 | 158 | 100.00% | 0.00% | 0 | 0 | 0 | 401 | 0 | 0 | 0 | 79 | 0 | 0 | 164 |
| retained_recent_workload | 401 | 158 | 100.00% | 0.00% | 0 | 0 | 0 | 401 | 0 | 0 | 0 | 79 | 0 | 0 | 164 |
| retained_hmm_current | 401 | 158 | 100.00% | 0.00% | 0 | 0 | 0 | 398 | 3 | 0 | 0 | 79 | 0 | 0 | 164 |

## Matched performance on authoritative played outcomes

| Arm | Set | Cases | Outcomes | Weeks | FPTS CRPS | FPTS med MAE | FPTS cov50 | FPTS cov80 | FPTS w80 | Mean Brier | Min med MAE | Min cov50 | Min cov80 | Min w80 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fixed_workload | common | 158 | 158 | 3 | 3.0760 | 4.4021 | 0.4810 | 0.7722 | 14.3515 | 0.10194 | 5.1509 | 0.5443 | 0.7785 | 16.3696 |
| fixed_workload | standalone | 158 | 158 | 3 | 3.0760 | 4.4021 | 0.4810 | 0.7722 | 14.3515 | 0.10194 | 5.1509 | 0.5443 | 0.7785 | 16.3696 |
| constant_hazard | common | 158 | 158 | 3 | 3.0760 | 4.4021 | 0.4810 | 0.7722 | 14.3515 | 0.10194 | 5.1509 | 0.5443 | 0.7785 | 16.3696 |
| constant_hazard | standalone | 158 | 158 | 3 | 3.0760 | 4.4021 | 0.4810 | 0.7722 | 14.3515 | 0.10194 | 5.1509 | 0.5443 | 0.7785 | 16.3696 |
| duration_hazard | common | 158 | 158 | 3 | 3.0760 | 4.4021 | 0.4810 | 0.7722 | 14.3515 | 0.10194 | 5.1509 | 0.5443 | 0.7785 | 16.3696 |
| duration_hazard | standalone | 158 | 158 | 3 | 3.0760 | 4.4021 | 0.4810 | 0.7722 | 14.3515 | 0.10194 | 5.1509 | 0.5443 | 0.7785 | 16.3696 |
| ii2_robust_duration | common | 158 | 158 | 3 | 3.1200 | 4.4881 | 0.4430 | 0.7785 | 14.2539 | 0.10287 | 5.1781 | 0.5570 | 0.7848 | 16.5538 |
| ii2_robust_duration | standalone | 158 | 158 | 3 | 3.1200 | 4.4881 | 0.4430 | 0.7785 | 14.2539 | 0.10287 | 5.1781 | 0.5570 | 0.7848 | 16.5538 |
| retained_recent_workload | common | 158 | 158 | 3 | 3.0760 | 4.4021 | 0.4810 | 0.7722 | 14.3515 | 0.10183 | 5.1509 | 0.5443 | 0.7785 | 16.3696 |
| retained_recent_workload | standalone | 158 | 158 | 3 | 3.0760 | 4.4021 | 0.4810 | 0.7722 | 14.3515 | 0.10183 | 5.1509 | 0.5443 | 0.7785 | 16.3696 |
| retained_hmm_current | common | 158 | 158 | 3 | 3.2024 | 4.5066 | 0.3671 | 0.6835 | 11.9399 | 0.10290 | 5.0555 | 0.2595 | 0.5190 | 8.5639 |
| retained_hmm_current | standalone | 158 | 158 | 3 | 3.2024 | 4.5066 | 0.3671 | 0.6835 | 11.9399 | 0.10290 | 5.0555 | 0.2595 | 0.5190 | 8.5639 |

## Paired contrasts (left minus right; negative is better)

| Contrast | Cases | Outcomes | Weeks | FPTS CRPS Δ (95% week CI) | Relative CRPS % | Mean Brier Δ | Minutes MAE Δ |
|---|---:|---:|---:|---|---:|---:|---:|
| constant_hazard - fixed_workload | 158 | 158 | 3 | +0.00000 [+0.00000, +0.00000] | 0.00 | +0.00000 [+0.00000, +0.00000] | +0.00000 [+0.00000, +0.00000] |
| duration_hazard - fixed_workload | 158 | 158 | 3 | +0.00000 [+0.00000, +0.00000] | 0.00 | +0.00000 [+0.00000, +0.00000] | +0.00000 [+0.00000, +0.00000] |
| ii2_robust_duration - fixed_workload | 158 | 158 | 3 | +0.04403 [+0.04129, +0.06186] | 1.43 | +0.00092 [+0.00076, +0.00534] | +0.02726 [-0.10000, +0.06077] |
| retained_recent_workload - fixed_workload | 158 | 158 | 3 | +0.00000 [-0.00000, +0.00000] | 0.00 | -0.00011 [-0.00064, +0.00001] | +0.00000 [+0.00000, +0.00000] |
| retained_hmm_current - fixed_workload | 158 | 158 | 3 | +0.12644 [+0.07592, +0.16155] | 4.11 | +0.00096 [-0.00145, +0.01363] | -0.09543 [-1.66600, -0.00708] |

## By block

### diagnostic_repeat

| Arm | Cases | Outcomes | Weeks | FPTS CRPS | Mean Brier | FPTS cov50 | FPTS cov80 | Min med MAE | Min cov50 | Min cov80 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fixed_workload | 158 | 158 | 3 | 3.0760 | 0.10194 | 0.4810 | 0.7722 | 5.1509 | 0.5443 | 0.7785 |
| constant_hazard | 158 | 158 | 3 | 3.0760 | 0.10194 | 0.4810 | 0.7722 | 5.1509 | 0.5443 | 0.7785 |
| duration_hazard | 158 | 158 | 3 | 3.0760 | 0.10194 | 0.4810 | 0.7722 | 5.1509 | 0.5443 | 0.7785 |
| ii2_robust_duration | 158 | 158 | 3 | 3.1200 | 0.10287 | 0.4430 | 0.7785 | 5.1781 | 0.5570 | 0.7848 |
| retained_recent_workload | 158 | 158 | 3 | 3.0760 | 0.10183 | 0.4810 | 0.7722 | 5.1509 | 0.5443 | 0.7785 |
| retained_hmm_current | 158 | 158 | 3 | 3.2024 | 0.10290 | 0.3671 | 0.6835 | 5.0555 | 0.2595 | 0.5190 |

- constant_hazard - fixed_workload: n=158, outcomes=158; FPTS CRPS Δ +0.00000 [+0.00000, +0.00000]; relative 0.00%
- duration_hazard - fixed_workload: n=158, outcomes=158; FPTS CRPS Δ +0.00000 [+0.00000, +0.00000]; relative 0.00%
- ii2_robust_duration - fixed_workload: n=158, outcomes=158; FPTS CRPS Δ +0.04403 [+0.04129, +0.06186]; relative 1.43%
- retained_recent_workload - fixed_workload: n=158, outcomes=158; FPTS CRPS Δ +0.00000 [-0.00000, +0.00000]; relative 0.00%
- retained_hmm_current - fixed_workload: n=158, outcomes=158; FPTS CRPS Δ +0.12644 [+0.07592, +0.16155]; relative 4.11%
