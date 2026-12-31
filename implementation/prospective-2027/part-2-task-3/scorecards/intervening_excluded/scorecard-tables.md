# Prospective-2027 retrospective/diagnostic scorecard

**Retrospective/diagnostic only; `activationAllowed=false`.** Inspected Task 2 blocks are labelled development/diagnostic.

- Cases: 235 (102 authoritative played; 235 distinct outcomes; 3 ISO weeks)
- Arms: fixed_workload, constant_hazard, duration_hazard, ii2_robust_duration, retained_recent_workload, retained_hmm_current; control: fixed_workload
- Draw count: 320; bootstrap: 2,000 week-block replicates, seed 20261220

## Coverage (full eligible cohort)

| Arm | Cases | Auth played | Forecast available | Release-eligible | Issued | Fallback | Official zero | Diagnostic | Abstained | Error | Missing | Verified DNP | Pending | Missing outcome | Unverified |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fixed_workload | 235 | 102 | 100.00% | 0.00% | 0 | 0 | 0 | 235 | 0 | 0 | 0 | 9 | 0 | 0 | 124 |
| constant_hazard | 235 | 102 | 100.00% | 0.00% | 0 | 0 | 0 | 235 | 0 | 0 | 0 | 9 | 0 | 0 | 124 |
| duration_hazard | 235 | 102 | 100.00% | 0.00% | 0 | 0 | 0 | 235 | 0 | 0 | 0 | 9 | 0 | 0 | 124 |
| ii2_robust_duration | 235 | 102 | 100.00% | 0.00% | 0 | 0 | 0 | 235 | 0 | 0 | 0 | 9 | 0 | 0 | 124 |
| retained_recent_workload | 235 | 102 | 100.00% | 0.00% | 0 | 0 | 0 | 235 | 0 | 0 | 0 | 9 | 0 | 0 | 124 |
| retained_hmm_current | 235 | 102 | 100.00% | 0.00% | 0 | 0 | 0 | 235 | 0 | 0 | 0 | 9 | 0 | 0 | 124 |

## Matched performance on authoritative played outcomes

| Arm | Set | Cases | Outcomes | Weeks | FPTS CRPS | FPTS med MAE | FPTS cov50 | FPTS cov80 | FPTS w80 | Mean Brier | Min med MAE | Min cov50 | Min cov80 | Min w80 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fixed_workload | common | 102 | 102 | 2 | 3.3484 | 4.6659 | 0.4706 | 0.7549 | 14.3080 | 0.13779 | 5.4878 | 0.4902 | 0.8137 | 17.3799 |
| fixed_workload | standalone | 102 | 102 | 2 | 3.3484 | 4.6659 | 0.4706 | 0.7549 | 14.3080 | 0.13779 | 5.4878 | 0.4902 | 0.8137 | 17.3799 |
| constant_hazard | common | 102 | 102 | 2 | 3.3211 | 4.6961 | 0.5000 | 0.7843 | 14.6480 | 0.13534 | 5.6377 | 0.5098 | 0.8039 | 18.3377 |
| constant_hazard | standalone | 102 | 102 | 2 | 3.3211 | 4.6961 | 0.5000 | 0.7843 | 14.6480 | 0.13534 | 5.6377 | 0.5098 | 0.8039 | 18.3377 |
| duration_hazard | common | 102 | 102 | 2 | 3.3307 | 4.6809 | 0.4902 | 0.7745 | 14.7640 | 0.13577 | 5.6377 | 0.5196 | 0.8039 | 18.3137 |
| duration_hazard | standalone | 102 | 102 | 2 | 3.3307 | 4.6809 | 0.4902 | 0.7745 | 14.7640 | 0.13577 | 5.6377 | 0.5196 | 0.8039 | 18.3137 |
| ii2_robust_duration | common | 102 | 102 | 2 | 3.3627 | 4.6998 | 0.5000 | 0.7843 | 14.8205 | 0.13770 | 5.6072 | 0.5196 | 0.8235 | 18.7647 |
| ii2_robust_duration | standalone | 102 | 102 | 2 | 3.3627 | 4.6998 | 0.5000 | 0.7843 | 14.8205 | 0.13770 | 5.6072 | 0.5196 | 0.8235 | 18.7647 |
| retained_recent_workload | common | 102 | 102 | 2 | 3.3484 | 4.6659 | 0.4706 | 0.7451 | 14.3080 | 0.13780 | 5.4878 | 0.4902 | 0.8137 | 17.3799 |
| retained_recent_workload | standalone | 102 | 102 | 2 | 3.3484 | 4.6659 | 0.4706 | 0.7451 | 14.3080 | 0.13780 | 5.4878 | 0.4902 | 0.8137 | 17.3799 |
| retained_hmm_current | common | 102 | 102 | 2 | 3.3217 | 4.5461 | 0.4412 | 0.7157 | 12.3216 | 0.13725 | 5.3389 | 0.2647 | 0.5196 | 9.3985 |
| retained_hmm_current | standalone | 102 | 102 | 2 | 3.3217 | 4.5461 | 0.4412 | 0.7157 | 12.3216 | 0.13725 | 5.3389 | 0.2647 | 0.5196 | 9.3985 |

## Paired contrasts (left minus right; negative is better)

| Contrast | Cases | Outcomes | Weeks | FPTS CRPS Δ (95% week CI) | Relative CRPS % | Mean Brier Δ | Minutes MAE Δ |
|---|---:|---:|---:|---|---:|---:|---:|
| constant_hazard - fixed_workload | 102 | 102 | 2 | -0.02732 [-0.02973, -0.00249] | -0.82 | -0.00245 [-0.00263, -0.00067] | +0.14984 [+0.14552, +0.19444] |
| duration_hazard - fixed_workload | 102 | 102 | 2 | -0.01770 [-0.01951, +0.00101] | -0.53 | -0.00202 [-0.00214, -0.00074] | +0.14984 [+0.14552, +0.19444] |
| ii2_robust_duration - fixed_workload | 102 | 102 | 2 | +0.01432 [+0.01254, +0.03279] | 0.43 | -0.00009 [-0.00059, +0.00506] | +0.11941 [+0.08333, +0.12290] |
| retained_recent_workload - fixed_workload | 102 | 102 | 2 | +0.00000 [-0.00000, +0.00000] | 0.00 | +0.00001 [-0.00024, +0.00004] | +0.00000 [+0.00000, +0.00000] |
| retained_hmm_current - fixed_workload | 102 | 102 | 2 | -0.02671 [-0.08495, -0.02108] | -0.80 | -0.00054 [-0.00219, -0.00038] | -0.14893 [-0.38926, -0.12567] |

## By block

### diagnostic_repeat

| Arm | Cases | Outcomes | Weeks | FPTS CRPS | Mean Brier | FPTS cov50 | FPTS cov80 | Min med MAE | Min cov50 | Min cov80 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fixed_workload | 102 | 102 | 2 | 3.3484 | 0.13779 | 0.4706 | 0.7549 | 5.4878 | 0.4902 | 0.8137 |
| constant_hazard | 102 | 102 | 2 | 3.3211 | 0.13534 | 0.5000 | 0.7843 | 5.6377 | 0.5098 | 0.8039 |
| duration_hazard | 102 | 102 | 2 | 3.3307 | 0.13577 | 0.4902 | 0.7745 | 5.6377 | 0.5196 | 0.8039 |
| ii2_robust_duration | 102 | 102 | 2 | 3.3627 | 0.13770 | 0.5000 | 0.7843 | 5.6072 | 0.5196 | 0.8235 |
| retained_recent_workload | 102 | 102 | 2 | 3.3484 | 0.13780 | 0.4706 | 0.7451 | 5.4878 | 0.4902 | 0.8137 |
| retained_hmm_current | 102 | 102 | 2 | 3.3217 | 0.13725 | 0.4412 | 0.7157 | 5.3389 | 0.2647 | 0.5196 |

- constant_hazard - fixed_workload: n=102, outcomes=102; FPTS CRPS Δ -0.02732 [-0.02973, -0.00249]; relative -0.82%
- duration_hazard - fixed_workload: n=102, outcomes=102; FPTS CRPS Δ -0.01770 [-0.01951, +0.00101]; relative -0.53%
- ii2_robust_duration - fixed_workload: n=102, outcomes=102; FPTS CRPS Δ +0.01432 [+0.01254, +0.03279]; relative 0.43%
- retained_recent_workload - fixed_workload: n=102, outcomes=102; FPTS CRPS Δ +0.00000 [-0.00000, +0.00000]; relative 0.00%
- retained_hmm_current - fixed_workload: n=102, outcomes=102; FPTS CRPS Δ -0.02671 [-0.08495, -0.02108]; relative -0.80%
