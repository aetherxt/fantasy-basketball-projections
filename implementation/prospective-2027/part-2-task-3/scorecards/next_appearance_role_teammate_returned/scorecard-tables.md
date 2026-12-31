# Prospective-2027 retrospective/diagnostic scorecard

**Retrospective/diagnostic only; `activationAllowed=false`.** Inspected Task 2 blocks are labelled development/diagnostic.

- Cases: 93 (29 authoritative played; 93 distinct outcomes; 3 ISO weeks)
- Arms: fixed_workload, constant_hazard, duration_hazard, ii2_robust_duration, retained_recent_workload, retained_hmm_current; control: fixed_workload
- Draw count: 320; bootstrap: 2,000 week-block replicates, seed 20261220

## Coverage (full eligible cohort)

| Arm | Cases | Auth played | Forecast available | Release-eligible | Issued | Fallback | Official zero | Diagnostic | Abstained | Error | Missing | Verified DNP | Pending | Missing outcome | Unverified |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fixed_workload | 93 | 29 | 100.00% | 0.00% | 0 | 0 | 0 | 93 | 0 | 0 | 0 | 20 | 0 | 0 | 44 |
| constant_hazard | 93 | 29 | 100.00% | 0.00% | 0 | 0 | 0 | 93 | 0 | 0 | 0 | 20 | 0 | 0 | 44 |
| duration_hazard | 93 | 29 | 100.00% | 0.00% | 0 | 0 | 0 | 93 | 0 | 0 | 0 | 20 | 0 | 0 | 44 |
| ii2_robust_duration | 93 | 29 | 100.00% | 0.00% | 0 | 0 | 0 | 93 | 0 | 0 | 0 | 20 | 0 | 0 | 44 |
| retained_recent_workload | 93 | 29 | 100.00% | 0.00% | 0 | 0 | 0 | 93 | 0 | 0 | 0 | 20 | 0 | 0 | 44 |
| retained_hmm_current | 93 | 29 | 100.00% | 0.00% | 0 | 0 | 0 | 93 | 0 | 0 | 0 | 20 | 0 | 0 | 44 |

## Matched performance on authoritative played outcomes

| Arm | Set | Cases | Outcomes | Weeks | FPTS CRPS | FPTS med MAE | FPTS cov50 | FPTS cov80 | FPTS w80 | Mean Brier | Min med MAE | Min cov50 | Min cov80 | Min w80 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fixed_workload | common | 29 | 29 | 2 | 3.4210 | 5.1060 | 0.3103 | 0.7241 | 13.6683 | 0.13022 | 4.5095 | 0.5172 | 0.8966 | 17.2017 |
| fixed_workload | standalone | 29 | 29 | 2 | 3.4210 | 5.1060 | 0.3103 | 0.7241 | 13.6683 | 0.13022 | 4.5095 | 0.5172 | 0.8966 | 17.2017 |
| constant_hazard | common | 29 | 29 | 2 | 3.4556 | 5.1578 | 0.3793 | 0.7586 | 13.8097 | 0.13093 | 4.8768 | 0.5172 | 0.8966 | 18.4534 |
| constant_hazard | standalone | 29 | 29 | 2 | 3.4556 | 5.1578 | 0.3793 | 0.7586 | 13.8097 | 0.13093 | 4.8768 | 0.5172 | 0.8966 | 18.4534 |
| duration_hazard | common | 29 | 29 | 2 | 3.4195 | 5.1647 | 0.3793 | 0.7241 | 13.8495 | 0.12787 | 4.8682 | 0.5172 | 0.8966 | 18.4207 |
| duration_hazard | standalone | 29 | 29 | 2 | 3.4195 | 5.1647 | 0.3793 | 0.7241 | 13.8495 | 0.12787 | 4.8682 | 0.5172 | 0.8966 | 18.4207 |
| ii2_robust_duration | common | 29 | 29 | 2 | 3.4500 | 5.1914 | 0.3793 | 0.7586 | 14.4929 | 0.12914 | 4.9096 | 0.5172 | 0.9310 | 19.3741 |
| ii2_robust_duration | standalone | 29 | 29 | 2 | 3.4500 | 5.1914 | 0.3793 | 0.7586 | 14.4929 | 0.12914 | 4.9096 | 0.5172 | 0.9310 | 19.3741 |
| retained_recent_workload | common | 29 | 29 | 2 | 3.4210 | 5.1060 | 0.3103 | 0.7241 | 13.6683 | 0.12991 | 4.5095 | 0.5172 | 0.8966 | 17.2017 |
| retained_recent_workload | standalone | 29 | 29 | 2 | 3.4210 | 5.1060 | 0.3103 | 0.7241 | 13.6683 | 0.12991 | 4.5095 | 0.5172 | 0.8966 | 17.2017 |
| retained_hmm_current | common | 29 | 29 | 2 | 3.7591 | 5.2095 | 0.3448 | 0.6552 | 11.0345 | 0.14239 | 5.0593 | 0.4138 | 0.5862 | 10.2076 |
| retained_hmm_current | standalone | 29 | 29 | 2 | 3.7591 | 5.2095 | 0.3448 | 0.6552 | 11.0345 | 0.14239 | 5.0593 | 0.4138 | 0.5862 | 10.2076 |

## Paired contrasts (left minus right; negative is better)

| Contrast | Cases | Outcomes | Weeks | FPTS CRPS Δ (95% week CI) | Relative CRPS % | Mean Brier Δ | Minutes MAE Δ |
|---|---:|---:|---:|---|---:|---:|---:|
| constant_hazard - fixed_workload | 29 | 29 | 2 | +0.03460 [+0.03100, +0.03753] | 1.01 | +0.00071 [-0.00014, +0.00176] | +0.36736 [+0.20313, +0.56949] |
| duration_hazard - fixed_workload | 29 | 29 | 2 | -0.00155 [-0.01363, +0.00827] | -0.05 | -0.00235 [-0.00404, -0.00028] | +0.35874 [+0.18750, +0.56949] |
| ii2_robust_duration - fixed_workload | 29 | 29 | 2 | +0.02897 [-0.03057, +0.10225] | 0.85 | -0.00108 [-0.00456, +0.00320] | +0.40011 [+0.12188, +0.74256] |
| retained_recent_workload - fixed_workload | 29 | 29 | 2 | +0.00000 [-0.00000, +0.00000] | 0.00 | -0.00031 [-0.00035, -0.00027] | +0.00000 [+0.00000, +0.00000] |
| retained_hmm_current - fixed_workload | 29 | 29 | 2 | +0.33812 [-0.04176, +0.64678] | 9.88 | +0.01217 [+0.00493, +0.01806] | +0.54977 [+0.27000, +0.89410] |

## By block

### diagnostic_repeat

| Arm | Cases | Outcomes | Weeks | FPTS CRPS | Mean Brier | FPTS cov50 | FPTS cov80 | Min med MAE | Min cov50 | Min cov80 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fixed_workload | 29 | 29 | 2 | 3.4210 | 0.13022 | 0.3103 | 0.7241 | 4.5095 | 0.5172 | 0.8966 |
| constant_hazard | 29 | 29 | 2 | 3.4556 | 0.13093 | 0.3793 | 0.7586 | 4.8768 | 0.5172 | 0.8966 |
| duration_hazard | 29 | 29 | 2 | 3.4195 | 0.12787 | 0.3793 | 0.7241 | 4.8682 | 0.5172 | 0.8966 |
| ii2_robust_duration | 29 | 29 | 2 | 3.4500 | 0.12914 | 0.3793 | 0.7586 | 4.9096 | 0.5172 | 0.9310 |
| retained_recent_workload | 29 | 29 | 2 | 3.4210 | 0.12991 | 0.3103 | 0.7241 | 4.5095 | 0.5172 | 0.8966 |
| retained_hmm_current | 29 | 29 | 2 | 3.7591 | 0.14239 | 0.3448 | 0.6552 | 5.0593 | 0.4138 | 0.5862 |

- constant_hazard - fixed_workload: n=29, outcomes=29; FPTS CRPS Δ +0.03460 [+0.03100, +0.03753]; relative 1.01%
- duration_hazard - fixed_workload: n=29, outcomes=29; FPTS CRPS Δ -0.00155 [-0.01363, +0.00827]; relative -0.05%
- ii2_robust_duration - fixed_workload: n=29, outcomes=29; FPTS CRPS Δ +0.02897 [-0.03057, +0.10225]; relative 0.85%
- retained_recent_workload - fixed_workload: n=29, outcomes=29; FPTS CRPS Δ +0.00000 [-0.00000, +0.00000]; relative 0.00%
- retained_hmm_current - fixed_workload: n=29, outcomes=29; FPTS CRPS Δ +0.33812 [-0.04176, +0.64678]; relative 9.88%
