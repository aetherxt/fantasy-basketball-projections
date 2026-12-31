# Prospective-2027 retrospective/diagnostic scorecard

**Retrospective/diagnostic only; `activationAllowed=false`.** Inspected Task 2 blocks are labelled development/diagnostic.

- Cases: 1,165 (513 authoritative played; 1,165 distinct outcomes; 3 ISO weeks)
- Arms: fixed_workload, constant_hazard, duration_hazard, ii2_robust_duration, retained_recent_workload, retained_hmm_current; control: fixed_workload
- Draw count: 320; bootstrap: 2,000 week-block replicates, seed 20261220

## Coverage (full eligible cohort)

| Arm | Cases | Auth played | Forecast available | Release-eligible | Issued | Fallback | Official zero | Diagnostic | Abstained | Error | Missing | Verified DNP | Pending | Missing outcome | Unverified |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fixed_workload | 1,165 | 513 | 100.00% | 0.00% | 0 | 0 | 0 | 1,165 | 0 | 0 | 0 | 153 | 0 | 0 | 499 |
| constant_hazard | 1,165 | 513 | 100.00% | 0.00% | 0 | 0 | 0 | 1,165 | 0 | 0 | 0 | 153 | 0 | 0 | 499 |
| duration_hazard | 1,165 | 513 | 100.00% | 0.00% | 0 | 0 | 0 | 1,165 | 0 | 0 | 0 | 153 | 0 | 0 | 499 |
| ii2_robust_duration | 1,165 | 513 | 100.00% | 0.00% | 0 | 0 | 0 | 1,165 | 0 | 0 | 0 | 153 | 0 | 0 | 499 |
| retained_recent_workload | 1,165 | 513 | 100.00% | 0.00% | 0 | 0 | 0 | 1,165 | 0 | 0 | 0 | 153 | 0 | 0 | 499 |
| retained_hmm_current | 1,165 | 513 | 100.00% | 0.00% | 0 | 0 | 0 | 1,162 | 3 | 0 | 0 | 153 | 0 | 0 | 499 |

## Matched performance on authoritative played outcomes

| Arm | Set | Cases | Outcomes | Weeks | FPTS CRPS | FPTS med MAE | FPTS cov50 | FPTS cov80 | FPTS w80 | Mean Brier | Min med MAE | Min cov50 | Min cov80 | Min w80 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fixed_workload | common | 513 | 513 | 3 | 2.9176 | 4.1573 | 0.4951 | 0.8090 | 14.2257 | 0.10270 | 4.9332 | 0.5458 | 0.8168 | 16.7719 |
| fixed_workload | standalone | 513 | 513 | 3 | 2.9176 | 4.1573 | 0.4951 | 0.8090 | 14.2257 | 0.10270 | 4.9332 | 0.5458 | 0.8168 | 16.7719 |
| constant_hazard | common | 513 | 513 | 3 | 2.9695 | 4.2188 | 0.5010 | 0.8246 | 14.6401 | 0.10481 | 5.0407 | 0.5556 | 0.8187 | 17.7484 |
| constant_hazard | standalone | 513 | 513 | 3 | 2.9695 | 4.2188 | 0.5010 | 0.8246 | 14.6401 | 0.10481 | 5.0407 | 0.5556 | 0.8187 | 17.7484 |
| duration_hazard | common | 513 | 513 | 3 | 2.9654 | 4.2027 | 0.5029 | 0.8168 | 14.6222 | 0.10444 | 5.0290 | 0.5536 | 0.8168 | 17.7204 |
| duration_hazard | standalone | 513 | 513 | 3 | 2.9654 | 4.2027 | 0.5029 | 0.8168 | 14.6222 | 0.10444 | 5.0290 | 0.5536 | 0.8168 | 17.7204 |
| ii2_robust_duration | common | 513 | 513 | 3 | 2.9900 | 4.2522 | 0.4776 | 0.8226 | 14.6517 | 0.10542 | 5.0386 | 0.5673 | 0.8343 | 18.0750 |
| ii2_robust_duration | standalone | 513 | 513 | 3 | 2.9900 | 4.2522 | 0.4776 | 0.8226 | 14.6517 | 0.10542 | 5.0386 | 0.5673 | 0.8343 | 18.0750 |
| retained_recent_workload | common | 513 | 513 | 3 | 2.9176 | 4.1573 | 0.4951 | 0.8070 | 14.2257 | 0.10265 | 4.9332 | 0.5458 | 0.8168 | 16.7719 |
| retained_recent_workload | standalone | 513 | 513 | 3 | 2.9176 | 4.1573 | 0.4951 | 0.8070 | 14.2257 | 0.10265 | 4.9332 | 0.5458 | 0.8168 | 16.7719 |
| retained_hmm_current | common | 513 | 513 | 3 | 3.0488 | 4.3005 | 0.4074 | 0.7096 | 12.2144 | 0.10417 | 5.1192 | 0.3177 | 0.5595 | 9.2924 |
| retained_hmm_current | standalone | 513 | 513 | 3 | 3.0488 | 4.3005 | 0.4074 | 0.7096 | 12.2144 | 0.10417 | 5.1192 | 0.3177 | 0.5595 | 9.2924 |

## Paired contrasts (left minus right; negative is better)

| Contrast | Cases | Outcomes | Weeks | FPTS CRPS Δ (95% week CI) | Relative CRPS % | Mean Brier Δ | Minutes MAE Δ |
|---|---:|---:|---:|---|---:|---:|---:|
| constant_hazard - fixed_workload | 513 | 513 | 3 | +0.05184 [-0.02455, +0.05956] | 1.78 | +0.00210 [-0.00524, +0.00260] | +0.10746 [+0.04396, +0.11093] |
| duration_hazard - fixed_workload | 513 | 513 | 3 | +0.04774 [+0.00532, +0.04983] | 1.64 | +0.00174 [-0.00312, +0.00193] | +0.09576 [+0.08710, +0.10650] |
| ii2_robust_duration - fixed_workload | 513 | 513 | 3 | +0.07235 [-0.05616, +0.08404] | 2.48 | +0.00271 [-0.00825, +0.00370] | +0.10539 [+0.01271, +0.11627] |
| retained_recent_workload - fixed_workload | 513 | 513 | 3 | +0.00000 [-0.00000, +0.00000] | 0.00 | -0.00005 [-0.00033, +0.00000] | +0.00000 [+0.00000, +0.00000] |
| retained_hmm_current - fixed_workload | 513 | 513 | 3 | +0.13116 [+0.02767, +0.17601] | 4.50 | +0.00147 [+0.00003, +0.00316] | +0.18595 [-0.59844, +0.23319] |

## By block

### diagnostic_repeat

| Arm | Cases | Outcomes | Weeks | FPTS CRPS | Mean Brier | FPTS cov50 | FPTS cov80 | Min med MAE | Min cov50 | Min cov80 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fixed_workload | 513 | 513 | 3 | 2.9176 | 0.10270 | 0.4951 | 0.8090 | 4.9332 | 0.5458 | 0.8168 |
| constant_hazard | 513 | 513 | 3 | 2.9695 | 0.10481 | 0.5010 | 0.8246 | 5.0407 | 0.5556 | 0.8187 |
| duration_hazard | 513 | 513 | 3 | 2.9654 | 0.10444 | 0.5029 | 0.8168 | 5.0290 | 0.5536 | 0.8168 |
| ii2_robust_duration | 513 | 513 | 3 | 2.9900 | 0.10542 | 0.4776 | 0.8226 | 5.0386 | 0.5673 | 0.8343 |
| retained_recent_workload | 513 | 513 | 3 | 2.9176 | 0.10265 | 0.4951 | 0.8070 | 4.9332 | 0.5458 | 0.8168 |
| retained_hmm_current | 513 | 513 | 3 | 3.0488 | 0.10417 | 0.4074 | 0.7096 | 5.1192 | 0.3177 | 0.5595 |

- constant_hazard - fixed_workload: n=513, outcomes=513; FPTS CRPS Δ +0.05184 [-0.02455, +0.05956]; relative 1.78%
- duration_hazard - fixed_workload: n=513, outcomes=513; FPTS CRPS Δ +0.04774 [+0.00532, +0.04983]; relative 1.64%
- ii2_robust_duration - fixed_workload: n=513, outcomes=513; FPTS CRPS Δ +0.07235 [-0.05616, +0.08404]; relative 2.48%
- retained_recent_workload - fixed_workload: n=513, outcomes=513; FPTS CRPS Δ +0.00000 [-0.00000, +0.00000]; relative 0.00%
- retained_hmm_current - fixed_workload: n=513, outcomes=513; FPTS CRPS Δ +0.13116 [+0.02767, +0.17601]; relative 4.50%
