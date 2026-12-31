# Prospective-2027 retrospective/diagnostic scorecard

**Retrospective/diagnostic only; `activationAllowed=false`.** Inspected Task 2 blocks are labelled development/diagnostic.

- Cases: 1,400 (615 authoritative played; 1,400 distinct outcomes; 3 ISO weeks)
- Arms: fixed_workload, constant_hazard, duration_hazard, ii2_robust_duration, retained_recent_workload, retained_hmm_current; control: fixed_workload
- Draw count: 320; bootstrap: 2,000 week-block replicates, seed 20261220

## Coverage (full eligible cohort)

| Arm | Cases | Auth played | Forecast available | Release-eligible | Issued | Fallback | Official zero | Diagnostic | Abstained | Error | Missing | Verified DNP | Pending | Missing outcome | Unverified |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fixed_workload | 1,400 | 615 | 100.00% | 0.00% | 0 | 0 | 0 | 1,400 | 0 | 0 | 0 | 162 | 0 | 0 | 623 |
| constant_hazard | 1,400 | 615 | 100.00% | 0.00% | 0 | 0 | 0 | 1,400 | 0 | 0 | 0 | 162 | 0 | 0 | 623 |
| duration_hazard | 1,400 | 615 | 100.00% | 0.00% | 0 | 0 | 0 | 1,400 | 0 | 0 | 0 | 162 | 0 | 0 | 623 |
| ii2_robust_duration | 1,400 | 615 | 100.00% | 0.00% | 0 | 0 | 0 | 1,400 | 0 | 0 | 0 | 162 | 0 | 0 | 623 |
| retained_recent_workload | 1,400 | 615 | 100.00% | 0.00% | 0 | 0 | 0 | 1,400 | 0 | 0 | 0 | 162 | 0 | 0 | 623 |
| retained_hmm_current | 1,400 | 615 | 100.00% | 0.00% | 0 | 0 | 0 | 1,397 | 3 | 0 | 0 | 162 | 0 | 0 | 623 |

## Matched performance on authoritative played outcomes

| Arm | Set | Cases | Outcomes | Weeks | FPTS CRPS | FPTS med MAE | FPTS cov50 | FPTS cov80 | FPTS w80 | Mean Brier | Min med MAE | Min cov50 | Min cov80 | Min w80 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fixed_workload | common | 615 | 615 | 3 | 2.9891 | 4.2416 | 0.4911 | 0.8000 | 14.2394 | 0.10852 | 5.0252 | 0.5366 | 0.8163 | 16.8728 |
| fixed_workload | standalone | 615 | 615 | 3 | 2.9891 | 4.2416 | 0.4911 | 0.8000 | 14.2394 | 0.10852 | 5.0252 | 0.5366 | 0.8163 | 16.8728 |
| constant_hazard | common | 615 | 615 | 3 | 3.0278 | 4.2980 | 0.5008 | 0.8179 | 14.6414 | 0.10987 | 5.1397 | 0.5480 | 0.8163 | 17.8462 |
| constant_hazard | standalone | 615 | 615 | 3 | 3.0278 | 4.2980 | 0.5008 | 0.8179 | 14.6414 | 0.10987 | 5.1397 | 0.5480 | 0.8163 | 17.8462 |
| duration_hazard | common | 615 | 615 | 3 | 3.0260 | 4.2820 | 0.5008 | 0.8098 | 14.6457 | 0.10964 | 5.1299 | 0.5480 | 0.8146 | 17.8188 |
| duration_hazard | standalone | 615 | 615 | 3 | 3.0260 | 4.2820 | 0.5008 | 0.8098 | 14.6457 | 0.10964 | 5.1299 | 0.5480 | 0.8146 | 17.8188 |
| ii2_robust_duration | common | 615 | 615 | 3 | 3.0518 | 4.3264 | 0.4813 | 0.8163 | 14.6797 | 0.11077 | 5.1329 | 0.5593 | 0.8325 | 18.1894 |
| ii2_robust_duration | standalone | 615 | 615 | 3 | 3.0518 | 4.3264 | 0.4813 | 0.8163 | 14.6797 | 0.11077 | 5.1329 | 0.5593 | 0.8325 | 18.1894 |
| retained_recent_workload | common | 615 | 615 | 3 | 2.9891 | 4.2416 | 0.4911 | 0.7967 | 14.2394 | 0.10848 | 5.0252 | 0.5366 | 0.8163 | 16.8728 |
| retained_recent_workload | standalone | 615 | 615 | 3 | 2.9891 | 4.2416 | 0.4911 | 0.7967 | 14.2394 | 0.10848 | 5.0252 | 0.5366 | 0.8163 | 16.8728 |
| retained_hmm_current | common | 615 | 615 | 3 | 3.0941 | 4.3413 | 0.4130 | 0.7106 | 12.2322 | 0.10966 | 5.1556 | 0.3089 | 0.5528 | 9.3100 |
| retained_hmm_current | standalone | 615 | 615 | 3 | 3.0941 | 4.3413 | 0.4130 | 0.7106 | 12.2322 | 0.10966 | 5.1556 | 0.3089 | 0.5528 | 9.3100 |

## Paired contrasts (left minus right; negative is better)

| Contrast | Cases | Outcomes | Weeks | FPTS CRPS Δ (95% week CI) | Relative CRPS % | Mean Brier Δ | Minutes MAE Δ |
|---|---:|---:|---:|---|---:|---:|---:|
| constant_hazard - fixed_workload | 615 | 615 | 3 | +0.03871 [-0.01661, +0.05956] | 1.30 | +0.00135 [-0.00360, +0.00260] | +0.11449 [+0.09813, +0.11782] |
| duration_hazard - fixed_workload | 615 | 615 | 3 | +0.03689 [+0.00377, +0.04983] | 1.23 | +0.00112 [-0.00226, +0.00193] | +0.10473 [+0.10202, +0.12813] |
| ii2_robust_duration - fixed_workload | 615 | 615 | 3 | +0.06272 [-0.02414, +0.08404] | 2.10 | +0.00225 [-0.00346, +0.00370] | +0.10771 [+0.03813, +0.11627] |
| retained_recent_workload - fixed_workload | 615 | 615 | 3 | +0.00000 [+0.00000, +0.00000] | 0.00 | -0.00004 [-0.00030, +0.00001] | +0.00000 [+0.00000, +0.00000] |
| retained_hmm_current - fixed_workload | 615 | 615 | 3 | +0.10498 [-0.01287, +0.17601] | 3.51 | +0.00114 [-0.00008, +0.00316] | +0.13041 [-0.52313, +0.18485] |

## By block

### diagnostic_repeat

| Arm | Cases | Outcomes | Weeks | FPTS CRPS | Mean Brier | FPTS cov50 | FPTS cov80 | Min med MAE | Min cov50 | Min cov80 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fixed_workload | 615 | 615 | 3 | 2.9891 | 0.10852 | 0.4911 | 0.8000 | 5.0252 | 0.5366 | 0.8163 |
| constant_hazard | 615 | 615 | 3 | 3.0278 | 0.10987 | 0.5008 | 0.8179 | 5.1397 | 0.5480 | 0.8163 |
| duration_hazard | 615 | 615 | 3 | 3.0260 | 0.10964 | 0.5008 | 0.8098 | 5.1299 | 0.5480 | 0.8146 |
| ii2_robust_duration | 615 | 615 | 3 | 3.0518 | 0.11077 | 0.4813 | 0.8163 | 5.1329 | 0.5593 | 0.8325 |
| retained_recent_workload | 615 | 615 | 3 | 2.9891 | 0.10848 | 0.4911 | 0.7967 | 5.0252 | 0.5366 | 0.8163 |
| retained_hmm_current | 615 | 615 | 3 | 3.0941 | 0.10966 | 0.4130 | 0.7106 | 5.1556 | 0.3089 | 0.5528 |

- constant_hazard - fixed_workload: n=615, outcomes=615; FPTS CRPS Δ +0.03871 [-0.01661, +0.05956]; relative 1.30%
- duration_hazard - fixed_workload: n=615, outcomes=615; FPTS CRPS Δ +0.03689 [+0.00377, +0.04983]; relative 1.23%
- ii2_robust_duration - fixed_workload: n=615, outcomes=615; FPTS CRPS Δ +0.06272 [-0.02414, +0.08404]; relative 2.10%
- retained_recent_workload - fixed_workload: n=615, outcomes=615; FPTS CRPS Δ +0.00000 [+0.00000, +0.00000]; relative 0.00%
- retained_hmm_current - fixed_workload: n=615, outcomes=615; FPTS CRPS Δ +0.10498 [-0.01287, +0.17601]; relative 3.51%
