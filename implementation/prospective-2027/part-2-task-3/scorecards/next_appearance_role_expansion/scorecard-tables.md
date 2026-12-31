# Prospective-2027 retrospective/diagnostic scorecard

**Retrospective/diagnostic only; `activationAllowed=false`.** Inspected Task 2 blocks are labelled development/diagnostic.

- Cases: 455 (203 authoritative played; 455 distinct outcomes; 3 ISO weeks)
- Arms: fixed_workload, constant_hazard, duration_hazard, ii2_robust_duration, retained_recent_workload, retained_hmm_current; control: fixed_workload
- Draw count: 320; bootstrap: 2,000 week-block replicates, seed 20261220

## Coverage (full eligible cohort)

| Arm | Cases | Auth played | Forecast available | Release-eligible | Issued | Fallback | Official zero | Diagnostic | Abstained | Error | Missing | Verified DNP | Pending | Missing outcome | Unverified |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fixed_workload | 455 | 203 | 100.00% | 0.00% | 0 | 0 | 0 | 455 | 0 | 0 | 0 | 54 | 0 | 0 | 198 |
| constant_hazard | 455 | 203 | 100.00% | 0.00% | 0 | 0 | 0 | 455 | 0 | 0 | 0 | 54 | 0 | 0 | 198 |
| duration_hazard | 455 | 203 | 100.00% | 0.00% | 0 | 0 | 0 | 455 | 0 | 0 | 0 | 54 | 0 | 0 | 198 |
| ii2_robust_duration | 455 | 203 | 100.00% | 0.00% | 0 | 0 | 0 | 455 | 0 | 0 | 0 | 54 | 0 | 0 | 198 |
| retained_recent_workload | 455 | 203 | 100.00% | 0.00% | 0 | 0 | 0 | 455 | 0 | 0 | 0 | 54 | 0 | 0 | 198 |
| retained_hmm_current | 455 | 203 | 100.00% | 0.00% | 0 | 0 | 0 | 455 | 0 | 0 | 0 | 54 | 0 | 0 | 198 |

## Matched performance on authoritative played outcomes

| Arm | Set | Cases | Outcomes | Weeks | FPTS CRPS | FPTS med MAE | FPTS cov50 | FPTS cov80 | FPTS w80 | Mean Brier | Min med MAE | Min cov50 | Min cov80 | Min w80 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fixed_workload | common | 203 | 203 | 3 | 2.7589 | 3.8717 | 0.5074 | 0.8177 | 13.5938 | 0.09707 | 5.0562 | 0.5172 | 0.8030 | 16.7414 |
| fixed_workload | standalone | 203 | 203 | 3 | 2.7589 | 3.8717 | 0.5074 | 0.8177 | 13.5938 | 0.09707 | 5.0562 | 0.5172 | 0.8030 | 16.7414 |
| constant_hazard | common | 203 | 203 | 3 | 2.8241 | 3.9734 | 0.5222 | 0.8424 | 13.7922 | 0.09927 | 5.1552 | 0.5369 | 0.8079 | 17.9537 |
| constant_hazard | standalone | 203 | 203 | 3 | 2.8241 | 3.9734 | 0.5222 | 0.8424 | 13.7922 | 0.09927 | 5.1552 | 0.5369 | 0.8079 | 17.9537 |
| duration_hazard | common | 203 | 203 | 3 | 2.8212 | 3.9659 | 0.5271 | 0.8276 | 13.8156 | 0.09900 | 5.1625 | 0.5369 | 0.8030 | 17.9510 |
| duration_hazard | standalone | 203 | 203 | 3 | 2.8212 | 3.9659 | 0.5271 | 0.8276 | 13.8156 | 0.09900 | 5.1625 | 0.5369 | 0.8030 | 17.9510 |
| ii2_robust_duration | common | 203 | 203 | 3 | 2.8138 | 3.9752 | 0.5172 | 0.8374 | 13.9889 | 0.09929 | 5.0656 | 0.5517 | 0.8424 | 18.4473 |
| ii2_robust_duration | standalone | 203 | 203 | 3 | 2.8138 | 3.9752 | 0.5172 | 0.8374 | 13.9889 | 0.09929 | 5.0656 | 0.5517 | 0.8424 | 18.4473 |
| retained_recent_workload | common | 203 | 203 | 3 | 2.7589 | 3.8717 | 0.5074 | 0.8177 | 13.5938 | 0.09713 | 5.0562 | 0.5172 | 0.8030 | 16.7414 |
| retained_recent_workload | standalone | 203 | 203 | 3 | 2.7589 | 3.8717 | 0.5074 | 0.8177 | 13.5938 | 0.09713 | 5.0562 | 0.5172 | 0.8030 | 16.7414 |
| retained_hmm_current | common | 203 | 203 | 3 | 2.9090 | 4.0467 | 0.4286 | 0.7094 | 11.7125 | 0.09774 | 5.2768 | 0.3251 | 0.5517 | 9.6808 |
| retained_hmm_current | standalone | 203 | 203 | 3 | 2.9090 | 4.0467 | 0.4286 | 0.7094 | 11.7125 | 0.09774 | 5.2768 | 0.3251 | 0.5517 | 9.6808 |

## Paired contrasts (left minus right; negative is better)

| Contrast | Cases | Outcomes | Weeks | FPTS CRPS Δ (95% week CI) | Relative CRPS % | Mean Brier Δ | Minutes MAE Δ |
|---|---:|---:|---:|---|---:|---:|---:|
| constant_hazard - fixed_workload | 203 | 203 | 3 | +0.06527 [+0.03496, +0.12080] | 2.37 | +0.00220 [+0.00111, +0.00315] | +0.09893 [+0.02428, +0.42190] |
| duration_hazard - fixed_workload | 203 | 203 | 3 | +0.06230 [+0.02380, +0.18257] | 2.26 | +0.00192 [+0.00036, +0.00391] | +0.10632 [+0.03564, +0.42190] |
| ii2_robust_duration - fixed_workload | 203 | 203 | 3 | +0.05488 [+0.03834, +0.18613] | 1.99 | +0.00221 [+0.00092, +0.00233] | +0.00936 [-0.03108, +0.49333] |
| retained_recent_workload - fixed_workload | 203 | 203 | 3 | -0.00000 [-0.00000, +0.00000] | -0.00 | +0.00005 [-0.00022, +0.00012] | +0.00000 [+0.00000, +0.00000] |
| retained_hmm_current - fixed_workload | 203 | 203 | 3 | +0.15017 [+0.08339, +0.23644] | 5.44 | +0.00067 [-0.00113, +0.00282] | +0.22062 [+0.15083, +0.91548] |

## By block

### diagnostic_repeat

| Arm | Cases | Outcomes | Weeks | FPTS CRPS | Mean Brier | FPTS cov50 | FPTS cov80 | Min med MAE | Min cov50 | Min cov80 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fixed_workload | 203 | 203 | 3 | 2.7589 | 0.09707 | 0.5074 | 0.8177 | 5.0562 | 0.5172 | 0.8030 |
| constant_hazard | 203 | 203 | 3 | 2.8241 | 0.09927 | 0.5222 | 0.8424 | 5.1552 | 0.5369 | 0.8079 |
| duration_hazard | 203 | 203 | 3 | 2.8212 | 0.09900 | 0.5271 | 0.8276 | 5.1625 | 0.5369 | 0.8030 |
| ii2_robust_duration | 203 | 203 | 3 | 2.8138 | 0.09929 | 0.5172 | 0.8374 | 5.0656 | 0.5517 | 0.8424 |
| retained_recent_workload | 203 | 203 | 3 | 2.7589 | 0.09713 | 0.5074 | 0.8177 | 5.0562 | 0.5172 | 0.8030 |
| retained_hmm_current | 203 | 203 | 3 | 2.9090 | 0.09774 | 0.4286 | 0.7094 | 5.2768 | 0.3251 | 0.5517 |

- constant_hazard - fixed_workload: n=203, outcomes=203; FPTS CRPS Δ +0.06527 [+0.03496, +0.12080]; relative 2.37%
- duration_hazard - fixed_workload: n=203, outcomes=203; FPTS CRPS Δ +0.06230 [+0.02380, +0.18257]; relative 2.26%
- ii2_robust_duration - fixed_workload: n=203, outcomes=203; FPTS CRPS Δ +0.05488 [+0.03834, +0.18613]; relative 1.99%
- retained_recent_workload - fixed_workload: n=203, outcomes=203; FPTS CRPS Δ -0.00000 [-0.00000, +0.00000]; relative -0.00%
- retained_hmm_current - fixed_workload: n=203, outcomes=203; FPTS CRPS Δ +0.15017 [+0.08339, +0.23644]; relative 5.44%
