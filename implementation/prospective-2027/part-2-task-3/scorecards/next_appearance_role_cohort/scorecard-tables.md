# Prospective-2027 retrospective/diagnostic scorecard

**Retrospective/diagnostic only; `activationAllowed=false`.** Inspected Task 2 blocks are labelled development/diagnostic.

- Cases: 764 (355 authoritative played; 764 distinct outcomes; 3 ISO weeks)
- Arms: fixed_workload, constant_hazard, duration_hazard, ii2_robust_duration, retained_recent_workload, retained_hmm_current; control: fixed_workload
- Draw count: 320; bootstrap: 2,000 week-block replicates, seed 20261220

## Coverage (full eligible cohort)

| Arm | Cases | Auth played | Forecast available | Release-eligible | Issued | Fallback | Official zero | Diagnostic | Abstained | Error | Missing | Verified DNP | Pending | Missing outcome | Unverified |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fixed_workload | 764 | 355 | 100.00% | 0.00% | 0 | 0 | 0 | 764 | 0 | 0 | 0 | 74 | 0 | 0 | 335 |
| constant_hazard | 764 | 355 | 100.00% | 0.00% | 0 | 0 | 0 | 764 | 0 | 0 | 0 | 74 | 0 | 0 | 335 |
| duration_hazard | 764 | 355 | 100.00% | 0.00% | 0 | 0 | 0 | 764 | 0 | 0 | 0 | 74 | 0 | 0 | 335 |
| ii2_robust_duration | 764 | 355 | 100.00% | 0.00% | 0 | 0 | 0 | 764 | 0 | 0 | 0 | 74 | 0 | 0 | 335 |
| retained_recent_workload | 764 | 355 | 100.00% | 0.00% | 0 | 0 | 0 | 764 | 0 | 0 | 0 | 74 | 0 | 0 | 335 |
| retained_hmm_current | 764 | 355 | 100.00% | 0.00% | 0 | 0 | 0 | 764 | 0 | 0 | 0 | 74 | 0 | 0 | 335 |

## Matched performance on authoritative played outcomes

| Arm | Set | Cases | Outcomes | Weeks | FPTS CRPS | FPTS med MAE | FPTS cov50 | FPTS cov80 | FPTS w80 | Mean Brier | Min med MAE | Min cov50 | Min cov80 | Min w80 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fixed_workload | common | 355 | 355 | 3 | 2.8471 | 4.0483 | 0.5014 | 0.8254 | 14.1697 | 0.10304 | 4.8363 | 0.5465 | 0.8338 | 16.9510 |
| fixed_workload | standalone | 355 | 355 | 3 | 2.8471 | 4.0483 | 0.5014 | 0.8254 | 14.1697 | 0.10304 | 4.8363 | 0.5465 | 0.8338 | 16.9510 |
| constant_hazard | common | 355 | 355 | 3 | 2.9221 | 4.1373 | 0.5099 | 0.8479 | 14.7686 | 0.10608 | 4.9916 | 0.5606 | 0.8366 | 18.3621 |
| constant_hazard | standalone | 355 | 355 | 3 | 2.9221 | 4.1373 | 0.5099 | 0.8479 | 14.7686 | 0.10608 | 4.9916 | 0.5606 | 0.8366 | 18.3621 |
| duration_hazard | common | 355 | 355 | 3 | 2.9161 | 4.1139 | 0.5127 | 0.8366 | 14.7427 | 0.10555 | 4.9747 | 0.5577 | 0.8338 | 18.3215 |
| duration_hazard | standalone | 355 | 355 | 3 | 2.9161 | 4.1139 | 0.5127 | 0.8366 | 14.7427 | 0.10555 | 4.9747 | 0.5577 | 0.8338 | 18.3215 |
| ii2_robust_duration | common | 355 | 355 | 3 | 2.9321 | 4.1472 | 0.4930 | 0.8423 | 14.8287 | 0.10655 | 4.9765 | 0.5718 | 0.8563 | 18.7521 |
| ii2_robust_duration | standalone | 355 | 355 | 3 | 2.9321 | 4.1472 | 0.4930 | 0.8423 | 14.8287 | 0.10655 | 4.9765 | 0.5718 | 0.8563 | 18.7521 |
| retained_recent_workload | common | 355 | 355 | 3 | 2.8471 | 4.0483 | 0.5014 | 0.8225 | 14.1697 | 0.10302 | 4.8363 | 0.5465 | 0.8338 | 16.9510 |
| retained_recent_workload | standalone | 355 | 355 | 3 | 2.8471 | 4.0483 | 0.5014 | 0.8225 | 14.1697 | 0.10302 | 4.8363 | 0.5465 | 0.8338 | 16.9510 |
| retained_hmm_current | common | 355 | 355 | 3 | 2.9804 | 4.2088 | 0.4254 | 0.7211 | 12.3366 | 0.10474 | 5.1475 | 0.3437 | 0.5775 | 9.6166 |
| retained_hmm_current | standalone | 355 | 355 | 3 | 2.9804 | 4.2088 | 0.4254 | 0.7211 | 12.3366 | 0.10474 | 5.1475 | 0.3437 | 0.5775 | 9.6166 |

## Paired contrasts (left minus right; negative is better)

| Contrast | Cases | Outcomes | Weeks | FPTS CRPS Δ (95% week CI) | Relative CRPS % | Mean Brier Δ | Minutes MAE Δ |
|---|---:|---:|---:|---|---:|---:|---:|
| constant_hazard - fixed_workload | 355 | 355 | 3 | +0.07491 [-0.03571, +0.08685] | 2.63 | +0.00304 [-0.00762, +0.00380] | +0.15529 [+0.06394, +0.16174] |
| duration_hazard - fixed_workload | 355 | 355 | 3 | +0.06899 [+0.00773, +0.07266] | 2.42 | +0.00251 [-0.00454, +0.00282] | +0.13838 [+0.12489, +0.15529] |
| ii2_robust_duration - fixed_workload | 355 | 355 | 3 | +0.08495 [-0.10980, +0.10148] | 2.98 | +0.00351 [-0.01442, +0.00502] | +0.14016 [+0.06394, +0.17067] |
| retained_recent_workload - fixed_workload | 355 | 355 | 3 | -0.00000 [-0.00000, +0.00000] | -0.00 | -0.00002 [-0.00019, +0.00000] | +0.00000 [+0.00000, +0.00000] |
| retained_hmm_current - fixed_workload | 355 | 355 | 3 | +0.13326 [+0.00574, +0.18263] | 4.68 | +0.00170 [-0.00339, +0.00331] | +0.31119 [-0.11318, +0.33743] |

## By block

### diagnostic_repeat

| Arm | Cases | Outcomes | Weeks | FPTS CRPS | Mean Brier | FPTS cov50 | FPTS cov80 | Min med MAE | Min cov50 | Min cov80 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fixed_workload | 355 | 355 | 3 | 2.8471 | 0.10304 | 0.5014 | 0.8254 | 4.8363 | 0.5465 | 0.8338 |
| constant_hazard | 355 | 355 | 3 | 2.9221 | 0.10608 | 0.5099 | 0.8479 | 4.9916 | 0.5606 | 0.8366 |
| duration_hazard | 355 | 355 | 3 | 2.9161 | 0.10555 | 0.5127 | 0.8366 | 4.9747 | 0.5577 | 0.8338 |
| ii2_robust_duration | 355 | 355 | 3 | 2.9321 | 0.10655 | 0.4930 | 0.8423 | 4.9765 | 0.5718 | 0.8563 |
| retained_recent_workload | 355 | 355 | 3 | 2.8471 | 0.10302 | 0.5014 | 0.8225 | 4.8363 | 0.5465 | 0.8338 |
| retained_hmm_current | 355 | 355 | 3 | 2.9804 | 0.10474 | 0.4254 | 0.7211 | 5.1475 | 0.3437 | 0.5775 |

- constant_hazard - fixed_workload: n=355, outcomes=355; FPTS CRPS Δ +0.07491 [-0.03571, +0.08685]; relative 2.63%
- duration_hazard - fixed_workload: n=355, outcomes=355; FPTS CRPS Δ +0.06899 [+0.00773, +0.07266]; relative 2.42%
- ii2_robust_duration - fixed_workload: n=355, outcomes=355; FPTS CRPS Δ +0.08495 [-0.10980, +0.10148]; relative 2.98%
- retained_recent_workload - fixed_workload: n=355, outcomes=355; FPTS CRPS Δ -0.00000 [-0.00000, +0.00000]; relative -0.00%
- retained_hmm_current - fixed_workload: n=355, outcomes=355; FPTS CRPS Δ +0.13326 [+0.00574, +0.18263]; relative 4.68%
