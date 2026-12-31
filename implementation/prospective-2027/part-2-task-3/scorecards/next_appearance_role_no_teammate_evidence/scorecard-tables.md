# Prospective-2027 retrospective/diagnostic scorecard

**Retrospective/diagnostic only; `activationAllowed=false`.** Inspected Task 2 blocks are labelled development/diagnostic.

- Cases: 659 (325 authoritative played; 659 distinct outcomes; 3 ISO weeks)
- Arms: fixed_workload, constant_hazard, duration_hazard, ii2_robust_duration, retained_recent_workload, retained_hmm_current; control: fixed_workload
- Draw count: 320; bootstrap: 2,000 week-block replicates, seed 20261220

## Coverage (full eligible cohort)

| Arm | Cases | Auth played | Forecast available | Release-eligible | Issued | Fallback | Official zero | Diagnostic | Abstained | Error | Missing | Verified DNP | Pending | Missing outcome | Unverified |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fixed_workload | 659 | 325 | 100.00% | 0.00% | 0 | 0 | 0 | 659 | 0 | 0 | 0 | 53 | 0 | 0 | 281 |
| constant_hazard | 659 | 325 | 100.00% | 0.00% | 0 | 0 | 0 | 659 | 0 | 0 | 0 | 53 | 0 | 0 | 281 |
| duration_hazard | 659 | 325 | 100.00% | 0.00% | 0 | 0 | 0 | 659 | 0 | 0 | 0 | 53 | 0 | 0 | 281 |
| ii2_robust_duration | 659 | 325 | 100.00% | 0.00% | 0 | 0 | 0 | 659 | 0 | 0 | 0 | 53 | 0 | 0 | 281 |
| retained_recent_workload | 659 | 325 | 100.00% | 0.00% | 0 | 0 | 0 | 659 | 0 | 0 | 0 | 53 | 0 | 0 | 281 |
| retained_hmm_current | 659 | 325 | 100.00% | 0.00% | 0 | 0 | 0 | 659 | 0 | 0 | 0 | 53 | 0 | 0 | 281 |

## Matched performance on authoritative played outcomes

| Arm | Set | Cases | Outcomes | Weeks | FPTS CRPS | FPTS med MAE | FPTS cov50 | FPTS cov80 | FPTS w80 | Mean Brier | Min med MAE | Min cov50 | Min cov80 | Min w80 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fixed_workload | common | 325 | 325 | 3 | 2.7995 | 3.9621 | 0.5169 | 0.8338 | 14.2063 | 0.10072 | 4.8615 | 0.5508 | 0.8277 | 16.9283 |
| fixed_workload | standalone | 325 | 325 | 3 | 2.7995 | 3.9621 | 0.5169 | 0.8338 | 14.2063 | 0.10072 | 4.8615 | 0.5508 | 0.8277 | 16.9283 |
| constant_hazard | common | 325 | 325 | 3 | 2.8780 | 4.0535 | 0.5200 | 0.8554 | 14.8468 | 0.10395 | 4.9952 | 0.5662 | 0.8308 | 18.3534 |
| constant_hazard | standalone | 325 | 325 | 3 | 2.8780 | 4.0535 | 0.5200 | 0.8554 | 14.8468 | 0.10395 | 4.9952 | 0.5662 | 0.8308 | 18.3534 |
| duration_hazard | common | 325 | 325 | 3 | 2.8748 | 4.0274 | 0.5231 | 0.8462 | 14.8150 | 0.10364 | 4.9776 | 0.5631 | 0.8277 | 18.3120 |
| duration_hazard | standalone | 325 | 325 | 3 | 2.8748 | 4.0274 | 0.5231 | 0.8462 | 14.8150 | 0.10364 | 4.9776 | 0.5631 | 0.8277 | 18.3120 |
| ii2_robust_duration | common | 325 | 325 | 3 | 2.8890 | 4.0603 | 0.5015 | 0.8492 | 14.8470 | 0.10458 | 4.9766 | 0.5785 | 0.8492 | 18.6972 |
| ii2_robust_duration | standalone | 325 | 325 | 3 | 2.8890 | 4.0603 | 0.5015 | 0.8492 | 14.8470 | 0.10458 | 4.9766 | 0.5785 | 0.8492 | 18.6972 |
| retained_recent_workload | common | 325 | 325 | 3 | 2.7995 | 3.9621 | 0.5169 | 0.8308 | 14.2063 | 0.10072 | 4.8615 | 0.5508 | 0.8277 | 16.9283 |
| retained_recent_workload | standalone | 325 | 325 | 3 | 2.7995 | 3.9621 | 0.5169 | 0.8308 | 14.2063 | 0.10072 | 4.8615 | 0.5508 | 0.8277 | 16.9283 |
| retained_hmm_current | common | 325 | 325 | 3 | 2.9147 | 4.1256 | 0.4308 | 0.7262 | 12.4407 | 0.10145 | 5.1537 | 0.3385 | 0.5785 | 9.5731 |
| retained_hmm_current | standalone | 325 | 325 | 3 | 2.9147 | 4.1256 | 0.4308 | 0.7262 | 12.4407 | 0.10145 | 5.1537 | 0.3385 | 0.5785 | 9.5731 |

## Paired contrasts (left minus right; negative is better)

| Contrast | Cases | Outcomes | Weeks | FPTS CRPS Δ (95% week CI) | Relative CRPS % | Mean Brier Δ | Minutes MAE Δ |
|---|---:|---:|---:|---|---:|---:|---:|
| constant_hazard - fixed_workload | 325 | 325 | 3 | +0.07847 [-0.03571, +0.09252] | 2.80 | +0.00323 [-0.00762, +0.00425] | +0.13376 [+0.06394, +0.15698] |
| duration_hazard - fixed_workload | 325 | 325 | 3 | +0.07523 [+0.00773, +0.08007] | 2.69 | +0.00293 [-0.00454, +0.00361] | +0.11607 [+0.08686, +0.15158] |
| ii2_robust_duration - fixed_workload | 325 | 325 | 3 | +0.08942 [-0.10980, +0.11668] | 3.19 | +0.00386 [-0.01442, +0.00613] | +0.11509 [+0.06394, +0.17628] |
| retained_recent_workload - fixed_workload | 325 | 325 | 3 | -0.00000 [-0.00000, +0.00000] | -0.00 | +0.00001 [-0.00019, +0.00002] | +0.00000 [+0.00000, +0.00000] |
| retained_hmm_current - fixed_workload | 325 | 325 | 3 | +0.11515 [+0.00574, +0.12920] | 4.11 | +0.00074 [-0.00339, +0.00161] | +0.29225 [-0.11318, +0.31382] |

## By block

### diagnostic_repeat

| Arm | Cases | Outcomes | Weeks | FPTS CRPS | Mean Brier | FPTS cov50 | FPTS cov80 | Min med MAE | Min cov50 | Min cov80 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fixed_workload | 325 | 325 | 3 | 2.7995 | 0.10072 | 0.5169 | 0.8338 | 4.8615 | 0.5508 | 0.8277 |
| constant_hazard | 325 | 325 | 3 | 2.8780 | 0.10395 | 0.5200 | 0.8554 | 4.9952 | 0.5662 | 0.8308 |
| duration_hazard | 325 | 325 | 3 | 2.8748 | 0.10364 | 0.5231 | 0.8462 | 4.9776 | 0.5631 | 0.8277 |
| ii2_robust_duration | 325 | 325 | 3 | 2.8890 | 0.10458 | 0.5015 | 0.8492 | 4.9766 | 0.5785 | 0.8492 |
| retained_recent_workload | 325 | 325 | 3 | 2.7995 | 0.10072 | 0.5169 | 0.8308 | 4.8615 | 0.5508 | 0.8277 |
| retained_hmm_current | 325 | 325 | 3 | 2.9147 | 0.10145 | 0.4308 | 0.7262 | 5.1537 | 0.3385 | 0.5785 |

- constant_hazard - fixed_workload: n=325, outcomes=325; FPTS CRPS Δ +0.07847 [-0.03571, +0.09252]; relative 2.80%
- duration_hazard - fixed_workload: n=325, outcomes=325; FPTS CRPS Δ +0.07523 [+0.00773, +0.08007]; relative 2.69%
- ii2_robust_duration - fixed_workload: n=325, outcomes=325; FPTS CRPS Δ +0.08942 [-0.10980, +0.11668]; relative 3.19%
- retained_recent_workload - fixed_workload: n=325, outcomes=325; FPTS CRPS Δ -0.00000 [-0.00000, +0.00000]; relative -0.00%
- retained_hmm_current - fixed_workload: n=325, outcomes=325; FPTS CRPS Δ +0.11515 [+0.00574, +0.12920]; relative 4.11%
