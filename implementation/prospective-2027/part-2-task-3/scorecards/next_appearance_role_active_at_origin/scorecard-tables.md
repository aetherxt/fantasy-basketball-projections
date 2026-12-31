# Prospective-2027 retrospective/diagnostic scorecard

**Retrospective/diagnostic only; `activationAllowed=false`.** Inspected Task 2 blocks are labelled development/diagnostic.

- Cases: 382 (178 authoritative played; 382 distinct outcomes; 3 ISO weeks)
- Arms: fixed_workload, constant_hazard, duration_hazard, ii2_robust_duration, retained_recent_workload, retained_hmm_current; control: fixed_workload
- Draw count: 320; bootstrap: 2,000 week-block replicates, seed 20261220

## Coverage (full eligible cohort)

| Arm | Cases | Auth played | Forecast available | Release-eligible | Issued | Fallback | Official zero | Diagnostic | Abstained | Error | Missing | Verified DNP | Pending | Missing outcome | Unverified |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fixed_workload | 382 | 178 | 100.00% | 0.00% | 0 | 0 | 0 | 382 | 0 | 0 | 0 | 42 | 0 | 0 | 162 |
| constant_hazard | 382 | 178 | 100.00% | 0.00% | 0 | 0 | 0 | 382 | 0 | 0 | 0 | 42 | 0 | 0 | 162 |
| duration_hazard | 382 | 178 | 100.00% | 0.00% | 0 | 0 | 0 | 382 | 0 | 0 | 0 | 42 | 0 | 0 | 162 |
| ii2_robust_duration | 382 | 178 | 100.00% | 0.00% | 0 | 0 | 0 | 382 | 0 | 0 | 0 | 42 | 0 | 0 | 162 |
| retained_recent_workload | 382 | 178 | 100.00% | 0.00% | 0 | 0 | 0 | 382 | 0 | 0 | 0 | 42 | 0 | 0 | 162 |
| retained_hmm_current | 382 | 178 | 100.00% | 0.00% | 0 | 0 | 0 | 382 | 0 | 0 | 0 | 42 | 0 | 0 | 162 |

## Matched performance on authoritative played outcomes

| Arm | Set | Cases | Outcomes | Weeks | FPTS CRPS | FPTS med MAE | FPTS cov50 | FPTS cov80 | FPTS w80 | Mean Brier | Min med MAE | Min cov50 | Min cov80 | Min w80 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fixed_workload | common | 178 | 178 | 3 | 3.2503 | 4.7221 | 0.4326 | 0.7528 | 14.1091 | 0.11682 | 4.9375 | 0.5225 | 0.8202 | 16.9404 |
| fixed_workload | standalone | 178 | 178 | 3 | 3.2503 | 4.7221 | 0.4326 | 0.7528 | 14.1091 | 0.11682 | 4.9375 | 0.5225 | 0.8202 | 16.9404 |
| constant_hazard | common | 178 | 178 | 3 | 3.2913 | 4.7713 | 0.3989 | 0.7921 | 14.4513 | 0.11847 | 5.1497 | 0.5225 | 0.8315 | 17.7272 |
| constant_hazard | standalone | 178 | 178 | 3 | 3.2913 | 4.7713 | 0.3989 | 0.7921 | 14.4513 | 0.11847 | 5.1497 | 0.5225 | 0.8315 | 17.7272 |
| duration_hazard | common | 178 | 178 | 3 | 3.2795 | 4.7249 | 0.4045 | 0.7697 | 14.3997 | 0.11742 | 5.1160 | 0.5169 | 0.8258 | 17.6463 |
| duration_hazard | standalone | 178 | 178 | 3 | 3.2795 | 4.7249 | 0.4045 | 0.7697 | 14.3997 | 0.11742 | 5.1160 | 0.5169 | 0.8258 | 17.6463 |
| ii2_robust_duration | common | 178 | 178 | 3 | 3.2810 | 4.7081 | 0.3820 | 0.7809 | 14.4328 | 0.11775 | 5.1360 | 0.5281 | 0.8539 | 18.0020 |
| ii2_robust_duration | standalone | 178 | 178 | 3 | 3.2810 | 4.7081 | 0.3820 | 0.7809 | 14.4328 | 0.11775 | 5.1360 | 0.5281 | 0.8539 | 18.0020 |
| retained_recent_workload | common | 178 | 178 | 3 | 3.2503 | 4.7221 | 0.4326 | 0.7528 | 14.1091 | 0.11671 | 4.9375 | 0.5225 | 0.8202 | 16.9404 |
| retained_recent_workload | standalone | 178 | 178 | 3 | 3.2503 | 4.7221 | 0.4326 | 0.7528 | 14.1091 | 0.11671 | 4.9375 | 0.5225 | 0.8202 | 16.9404 |
| retained_hmm_current | common | 178 | 178 | 3 | 3.4743 | 4.9330 | 0.3483 | 0.6292 | 12.1700 | 0.12165 | 5.5574 | 0.3483 | 0.5506 | 9.7316 |
| retained_hmm_current | standalone | 178 | 178 | 3 | 3.4743 | 4.9330 | 0.3483 | 0.6292 | 12.1700 | 0.12165 | 5.5574 | 0.3483 | 0.5506 | 9.7316 |

## Paired contrasts (left minus right; negative is better)

| Contrast | Cases | Outcomes | Weeks | FPTS CRPS Δ (95% week CI) | Relative CRPS % | Mean Brier Δ | Minutes MAE Δ |
|---|---:|---:|---:|---|---:|---:|---:|
| constant_hazard - fixed_workload | 178 | 178 | 3 | +0.04100 [-0.16404, +0.07924] | 1.26 | +0.00165 [-0.01137, +0.00302] | +0.21219 [-0.34958, +0.29052] |
| duration_hazard - fixed_workload | 178 | 178 | 3 | +0.02919 [-0.10430, +0.05306] | 0.90 | +0.00060 [-0.00713, +0.00122] | +0.17848 [-0.25583, +0.27861] |
| ii2_robust_duration - fixed_workload | 178 | 178 | 3 | +0.03068 [-0.32107, +0.06980] | 0.94 | +0.00093 [-0.02280, +0.00253] | +0.19850 [-0.47458, +0.28119] |
| retained_recent_workload - fixed_workload | 178 | 178 | 3 | -0.00000 [-0.00000, +0.00000] | -0.00 | -0.00011 [-0.00056, -0.00006] | +0.00000 [+0.00000, +0.00000] |
| retained_hmm_current - fixed_workload | 178 | 178 | 3 | +0.22406 [-0.12508, +0.29403] | 6.89 | +0.00483 [-0.00154, +0.00566] | +0.61996 [-0.51479, +0.81043] |

## By block

### diagnostic_repeat

| Arm | Cases | Outcomes | Weeks | FPTS CRPS | Mean Brier | FPTS cov50 | FPTS cov80 | Min med MAE | Min cov50 | Min cov80 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fixed_workload | 178 | 178 | 3 | 3.2503 | 0.11682 | 0.4326 | 0.7528 | 4.9375 | 0.5225 | 0.8202 |
| constant_hazard | 178 | 178 | 3 | 3.2913 | 0.11847 | 0.3989 | 0.7921 | 5.1497 | 0.5225 | 0.8315 |
| duration_hazard | 178 | 178 | 3 | 3.2795 | 0.11742 | 0.4045 | 0.7697 | 5.1160 | 0.5169 | 0.8258 |
| ii2_robust_duration | 178 | 178 | 3 | 3.2810 | 0.11775 | 0.3820 | 0.7809 | 5.1360 | 0.5281 | 0.8539 |
| retained_recent_workload | 178 | 178 | 3 | 3.2503 | 0.11671 | 0.4326 | 0.7528 | 4.9375 | 0.5225 | 0.8202 |
| retained_hmm_current | 178 | 178 | 3 | 3.4743 | 0.12165 | 0.3483 | 0.6292 | 5.5574 | 0.3483 | 0.5506 |

- constant_hazard - fixed_workload: n=178, outcomes=178; FPTS CRPS Δ +0.04100 [-0.16404, +0.07924]; relative 1.26%
- duration_hazard - fixed_workload: n=178, outcomes=178; FPTS CRPS Δ +0.02919 [-0.10430, +0.05306]; relative 0.90%
- ii2_robust_duration - fixed_workload: n=178, outcomes=178; FPTS CRPS Δ +0.03068 [-0.32107, +0.06980]; relative 0.94%
- retained_recent_workload - fixed_workload: n=178, outcomes=178; FPTS CRPS Δ -0.00000 [-0.00000, +0.00000]; relative -0.00%
- retained_hmm_current - fixed_workload: n=178, outcomes=178; FPTS CRPS Δ +0.22406 [-0.12508, +0.29403]; relative 6.89%
