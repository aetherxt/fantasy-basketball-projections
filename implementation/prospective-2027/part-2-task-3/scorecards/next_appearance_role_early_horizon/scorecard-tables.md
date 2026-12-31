# Prospective-2027 retrospective/diagnostic scorecard

**Retrospective/diagnostic only; `activationAllowed=false`.** Inspected Task 2 blocks are labelled development/diagnostic.

- Cases: 368 (173 authoritative played; 368 distinct outcomes; 3 ISO weeks)
- Arms: fixed_workload, constant_hazard, duration_hazard, ii2_robust_duration, retained_recent_workload, retained_hmm_current; control: fixed_workload
- Draw count: 320; bootstrap: 2,000 week-block replicates, seed 20261220

## Coverage (full eligible cohort)

| Arm | Cases | Auth played | Forecast available | Release-eligible | Issued | Fallback | Official zero | Diagnostic | Abstained | Error | Missing | Verified DNP | Pending | Missing outcome | Unverified |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fixed_workload | 368 | 173 | 100.00% | 0.00% | 0 | 0 | 0 | 368 | 0 | 0 | 0 | 30 | 0 | 0 | 165 |
| constant_hazard | 368 | 173 | 100.00% | 0.00% | 0 | 0 | 0 | 368 | 0 | 0 | 0 | 30 | 0 | 0 | 165 |
| duration_hazard | 368 | 173 | 100.00% | 0.00% | 0 | 0 | 0 | 368 | 0 | 0 | 0 | 30 | 0 | 0 | 165 |
| ii2_robust_duration | 368 | 173 | 100.00% | 0.00% | 0 | 0 | 0 | 368 | 0 | 0 | 0 | 30 | 0 | 0 | 165 |
| retained_recent_workload | 368 | 173 | 100.00% | 0.00% | 0 | 0 | 0 | 368 | 0 | 0 | 0 | 30 | 0 | 0 | 165 |
| retained_hmm_current | 368 | 173 | 100.00% | 0.00% | 0 | 0 | 0 | 368 | 0 | 0 | 0 | 30 | 0 | 0 | 165 |

## Matched performance on authoritative played outcomes

| Arm | Set | Cases | Outcomes | Weeks | FPTS CRPS | FPTS med MAE | FPTS cov50 | FPTS cov80 | FPTS w80 | Mean Brier | Min med MAE | Min cov50 | Min cov80 | Min w80 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fixed_workload | common | 173 | 173 | 3 | 3.0595 | 4.4087 | 0.4682 | 0.7977 | 14.3501 | 0.11382 | 4.5263 | 0.5723 | 0.8555 | 17.0306 |
| fixed_workload | standalone | 173 | 173 | 3 | 3.0595 | 4.4087 | 0.4682 | 0.7977 | 14.3501 | 0.11382 | 4.5263 | 0.5723 | 0.8555 | 17.0306 |
| constant_hazard | common | 173 | 173 | 3 | 3.0812 | 4.4510 | 0.4509 | 0.8266 | 14.5760 | 0.11510 | 4.6693 | 0.5434 | 0.8613 | 17.5806 |
| constant_hazard | standalone | 173 | 173 | 3 | 3.0812 | 4.4510 | 0.4509 | 0.8266 | 14.5760 | 0.11510 | 4.6693 | 0.5434 | 0.8613 | 17.5806 |
| duration_hazard | common | 173 | 173 | 3 | 3.0862 | 4.4259 | 0.4566 | 0.8092 | 14.5648 | 0.11436 | 4.6693 | 0.5434 | 0.8555 | 17.5827 |
| duration_hazard | standalone | 173 | 173 | 3 | 3.0862 | 4.4259 | 0.4566 | 0.8092 | 14.5648 | 0.11436 | 4.6693 | 0.5434 | 0.8555 | 17.5827 |
| ii2_robust_duration | common | 173 | 173 | 3 | 3.0811 | 4.4133 | 0.4335 | 0.8150 | 14.5340 | 0.11450 | 4.6941 | 0.5491 | 0.8844 | 17.8402 |
| ii2_robust_duration | standalone | 173 | 173 | 3 | 3.0811 | 4.4133 | 0.4335 | 0.8150 | 14.5340 | 0.11450 | 4.6941 | 0.5491 | 0.8844 | 17.8402 |
| retained_recent_workload | common | 173 | 173 | 3 | 3.0595 | 4.4087 | 0.4682 | 0.7919 | 14.3501 | 0.11373 | 4.5263 | 0.5723 | 0.8555 | 17.0306 |
| retained_recent_workload | standalone | 173 | 173 | 3 | 3.0595 | 4.4087 | 0.4682 | 0.7919 | 14.3501 | 0.11373 | 4.5263 | 0.5723 | 0.8555 | 17.0306 |
| retained_hmm_current | common | 173 | 173 | 3 | 3.2976 | 4.6672 | 0.3815 | 0.6532 | 12.1797 | 0.11867 | 5.3352 | 0.3295 | 0.5723 | 9.3320 |
| retained_hmm_current | standalone | 173 | 173 | 3 | 3.2976 | 4.6672 | 0.3815 | 0.6532 | 12.1797 | 0.11867 | 5.3352 | 0.3295 | 0.5723 | 9.3320 |

## Paired contrasts (left minus right; negative is better)

| Contrast | Cases | Outcomes | Weeks | FPTS CRPS Δ (95% week CI) | Relative CRPS % | Mean Brier Δ | Minutes MAE Δ |
|---|---:|---:|---:|---|---:|---:|---:|
| constant_hazard - fixed_workload | 173 | 173 | 3 | +0.02173 [-0.00852, +0.05252] | 0.71 | +0.00128 [-0.00008, +0.00260] | +0.14308 [+0.03389, +0.24925] |
| duration_hazard - fixed_workload | 173 | 173 | 3 | +0.02666 [+0.00451, +0.06081] | 0.87 | +0.00054 [-0.00040, +0.00248] | +0.14308 [+0.02882, +0.26102] |
| ii2_robust_duration - fixed_workload | 173 | 173 | 3 | +0.02161 [+0.00013, +0.03763] | 0.71 | +0.00069 [-0.00010, +0.00142] | +0.16782 [-0.04944, +0.29259] |
| retained_recent_workload - fixed_workload | 173 | 173 | 3 | -0.00000 [-0.00000, +0.00000] | -0.00 | -0.00008 [-0.00011, -0.00006] | +0.00000 [+0.00000, +0.00000] |
| retained_hmm_current - fixed_workload | 173 | 173 | 3 | +0.23805 [-0.06651, +0.27530] | 7.78 | +0.00485 [-0.00305, +0.00514] | +0.80891 [+0.01028, +0.92950] |

## By block

### diagnostic_repeat

| Arm | Cases | Outcomes | Weeks | FPTS CRPS | Mean Brier | FPTS cov50 | FPTS cov80 | Min med MAE | Min cov50 | Min cov80 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fixed_workload | 173 | 173 | 3 | 3.0595 | 0.11382 | 0.4682 | 0.7977 | 4.5263 | 0.5723 | 0.8555 |
| constant_hazard | 173 | 173 | 3 | 3.0812 | 0.11510 | 0.4509 | 0.8266 | 4.6693 | 0.5434 | 0.8613 |
| duration_hazard | 173 | 173 | 3 | 3.0862 | 0.11436 | 0.4566 | 0.8092 | 4.6693 | 0.5434 | 0.8555 |
| ii2_robust_duration | 173 | 173 | 3 | 3.0811 | 0.11450 | 0.4335 | 0.8150 | 4.6941 | 0.5491 | 0.8844 |
| retained_recent_workload | 173 | 173 | 3 | 3.0595 | 0.11373 | 0.4682 | 0.7919 | 4.5263 | 0.5723 | 0.8555 |
| retained_hmm_current | 173 | 173 | 3 | 3.2976 | 0.11867 | 0.3815 | 0.6532 | 5.3352 | 0.3295 | 0.5723 |

- constant_hazard - fixed_workload: n=173, outcomes=173; FPTS CRPS Δ +0.02173 [-0.00852, +0.05252]; relative 0.71%
- duration_hazard - fixed_workload: n=173, outcomes=173; FPTS CRPS Δ +0.02666 [+0.00451, +0.06081]; relative 0.87%
- ii2_robust_duration - fixed_workload: n=173, outcomes=173; FPTS CRPS Δ +0.02161 [+0.00013, +0.03763]; relative 0.71%
- retained_recent_workload - fixed_workload: n=173, outcomes=173; FPTS CRPS Δ -0.00000 [-0.00000, +0.00000]; relative -0.00%
- retained_hmm_current - fixed_workload: n=173, outcomes=173; FPTS CRPS Δ +0.23805 [-0.06651, +0.27530]; relative 7.78%
