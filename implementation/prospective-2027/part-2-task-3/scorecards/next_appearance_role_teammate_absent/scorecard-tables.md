# Prospective-2027 retrospective/diagnostic scorecard

**Retrospective/diagnostic only; `activationAllowed=false`.** Inspected Task 2 blocks are labelled development/diagnostic.

- Cases: 105 (30 authoritative played; 105 distinct outcomes; 3 ISO weeks)
- Arms: fixed_workload, constant_hazard, duration_hazard, ii2_robust_duration, retained_recent_workload, retained_hmm_current; control: fixed_workload
- Draw count: 320; bootstrap: 2,000 week-block replicates, seed 20261220

## Coverage (full eligible cohort)

| Arm | Cases | Auth played | Forecast available | Release-eligible | Issued | Fallback | Official zero | Diagnostic | Abstained | Error | Missing | Verified DNP | Pending | Missing outcome | Unverified |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fixed_workload | 105 | 30 | 100.00% | 0.00% | 0 | 0 | 0 | 105 | 0 | 0 | 0 | 21 | 0 | 0 | 54 |
| constant_hazard | 105 | 30 | 100.00% | 0.00% | 0 | 0 | 0 | 105 | 0 | 0 | 0 | 21 | 0 | 0 | 54 |
| duration_hazard | 105 | 30 | 100.00% | 0.00% | 0 | 0 | 0 | 105 | 0 | 0 | 0 | 21 | 0 | 0 | 54 |
| ii2_robust_duration | 105 | 30 | 100.00% | 0.00% | 0 | 0 | 0 | 105 | 0 | 0 | 0 | 21 | 0 | 0 | 54 |
| retained_recent_workload | 105 | 30 | 100.00% | 0.00% | 0 | 0 | 0 | 105 | 0 | 0 | 0 | 21 | 0 | 0 | 54 |
| retained_hmm_current | 105 | 30 | 100.00% | 0.00% | 0 | 0 | 0 | 105 | 0 | 0 | 0 | 21 | 0 | 0 | 54 |

## Matched performance on authoritative played outcomes

| Arm | Set | Cases | Outcomes | Weeks | FPTS CRPS | FPTS med MAE | FPTS cov50 | FPTS cov80 | FPTS w80 | Mean Brier | Min med MAE | Min cov50 | Min cov80 | Min w80 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fixed_workload | common | 30 | 30 | 2 | 3.3627 | 4.9825 | 0.3333 | 0.7333 | 13.7733 | 0.12823 | 4.5636 | 0.5000 | 0.9000 | 17.1967 |
| fixed_workload | standalone | 30 | 30 | 2 | 3.3627 | 4.9825 | 0.3333 | 0.7333 | 13.7733 | 0.12823 | 4.5636 | 0.5000 | 0.9000 | 17.1967 |
| constant_hazard | common | 30 | 30 | 2 | 3.3991 | 5.0450 | 0.4000 | 0.7667 | 13.9207 | 0.12920 | 4.9521 | 0.5000 | 0.9000 | 18.4567 |
| constant_hazard | standalone | 30 | 30 | 2 | 3.3991 | 5.0450 | 0.4000 | 0.7667 | 13.9207 | 0.12920 | 4.9521 | 0.5000 | 0.9000 | 18.4567 |
| duration_hazard | common | 30 | 30 | 2 | 3.3641 | 5.0517 | 0.4000 | 0.7333 | 13.9592 | 0.12623 | 4.9437 | 0.5000 | 0.9000 | 18.4250 |
| duration_hazard | standalone | 30 | 30 | 2 | 3.3641 | 5.0517 | 0.4000 | 0.7333 | 13.9592 | 0.12623 | 4.9437 | 0.5000 | 0.9000 | 18.4250 |
| ii2_robust_duration | common | 30 | 30 | 2 | 3.3992 | 5.0883 | 0.4000 | 0.7667 | 14.6303 | 0.12792 | 4.9754 | 0.5000 | 0.9333 | 19.3467 |
| ii2_robust_duration | standalone | 30 | 30 | 2 | 3.3992 | 5.0883 | 0.4000 | 0.7667 | 14.6303 | 0.12792 | 4.9754 | 0.5000 | 0.9333 | 19.3467 |
| retained_recent_workload | common | 30 | 30 | 2 | 3.3627 | 4.9825 | 0.3333 | 0.7333 | 13.7733 | 0.12793 | 4.5636 | 0.5000 | 0.9000 | 17.1967 |
| retained_recent_workload | standalone | 30 | 30 | 2 | 3.3627 | 4.9825 | 0.3333 | 0.7333 | 13.7733 | 0.12793 | 4.5636 | 0.5000 | 0.9000 | 17.1967 |
| retained_hmm_current | common | 30 | 30 | 2 | 3.6922 | 5.1100 | 0.3667 | 0.6667 | 11.2090 | 0.14030 | 5.0799 | 0.4000 | 0.5667 | 10.0878 |
| retained_hmm_current | standalone | 30 | 30 | 2 | 3.6922 | 5.1100 | 0.3667 | 0.6667 | 11.2090 | 0.14030 | 5.0799 | 0.4000 | 0.5667 | 10.0878 |

## Paired contrasts (left minus right; negative is better)

| Contrast | Cases | Outcomes | Weeks | FPTS CRPS Δ (95% week CI) | Relative CRPS % | Mean Brier Δ | Minutes MAE Δ |
|---|---:|---:|---:|---|---:|---:|---:|
| constant_hazard - fixed_workload | 30 | 30 | 2 | +0.03634 [+0.03498, +0.03753] | 1.08 | +0.00096 [-0.00014, +0.00223] | +0.38844 [+0.20313, +0.60024] |
| duration_hazard - fixed_workload | 30 | 30 | 2 | +0.00140 [-0.00646, +0.00827] | 0.04 | -0.00200 [-0.00404, +0.00033] | +0.38011 [+0.18750, +0.60024] |
| ii2_robust_duration - fixed_workload | 30 | 30 | 2 | +0.03645 [-0.03057, +0.11305] | 1.08 | -0.00031 [-0.00456, +0.00455] | +0.41178 [+0.12188, +0.74310] |
| retained_recent_workload - fixed_workload | 30 | 30 | 2 | +0.00000 [+0.00000, +0.00000] | 0.00 | -0.00030 [-0.00035, -0.00025] | +0.00000 [+0.00000, +0.00000] |
| retained_hmm_current - fixed_workload | 30 | 30 | 2 | +0.32947 [-0.03317, +0.64678] | 9.80 | +0.01206 [+0.00521, +0.01806] | +0.51633 [+0.27000, +0.79786] |

## By block

### diagnostic_repeat

| Arm | Cases | Outcomes | Weeks | FPTS CRPS | Mean Brier | FPTS cov50 | FPTS cov80 | Min med MAE | Min cov50 | Min cov80 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fixed_workload | 30 | 30 | 2 | 3.3627 | 0.12823 | 0.3333 | 0.7333 | 4.5636 | 0.5000 | 0.9000 |
| constant_hazard | 30 | 30 | 2 | 3.3991 | 0.12920 | 0.4000 | 0.7667 | 4.9521 | 0.5000 | 0.9000 |
| duration_hazard | 30 | 30 | 2 | 3.3641 | 0.12623 | 0.4000 | 0.7333 | 4.9437 | 0.5000 | 0.9000 |
| ii2_robust_duration | 30 | 30 | 2 | 3.3992 | 0.12792 | 0.4000 | 0.7667 | 4.9754 | 0.5000 | 0.9333 |
| retained_recent_workload | 30 | 30 | 2 | 3.3627 | 0.12793 | 0.3333 | 0.7333 | 4.5636 | 0.5000 | 0.9000 |
| retained_hmm_current | 30 | 30 | 2 | 3.6922 | 0.14030 | 0.3667 | 0.6667 | 5.0799 | 0.4000 | 0.5667 |

- constant_hazard - fixed_workload: n=30, outcomes=30; FPTS CRPS Δ +0.03634 [+0.03498, +0.03753]; relative 1.08%
- duration_hazard - fixed_workload: n=30, outcomes=30; FPTS CRPS Δ +0.00140 [-0.00646, +0.00827]; relative 0.04%
- ii2_robust_duration - fixed_workload: n=30, outcomes=30; FPTS CRPS Δ +0.03645 [-0.03057, +0.11305]; relative 1.08%
- retained_recent_workload - fixed_workload: n=30, outcomes=30; FPTS CRPS Δ +0.00000 [+0.00000, +0.00000]; relative 0.00%
- retained_hmm_current - fixed_workload: n=30, outcomes=30; FPTS CRPS Δ +0.32947 [-0.03317, +0.64678]; relative 9.80%
