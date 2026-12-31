# Prospective-2027 retrospective/diagnostic scorecard

**Retrospective/diagnostic only; `activationAllowed=false`.** Inspected Task 2 blocks are labelled development/diagnostic.

- Cases: 1,200 (1,200 authoritative played; 1,067 distinct outcomes; 24 ISO weeks)
- Arms: pooled_prior, recent_workload, sequence; control: recent_workload
- Draw count: 320; bootstrap: 2,000 week-block replicates, seed 20261220

## Coverage (full eligible cohort)

| Arm | Cases | Auth played | Forecast available | Release-eligible | Issued | Fallback | Official zero | Diagnostic | Abstained | Error | Missing | Verified DNP | Pending | Missing outcome | Unverified |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| pooled_prior | 1,200 | 1,200 | 100.00% | 0.00% | 0 | 0 | 0 | 1,200 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| recent_workload | 1,200 | 1,200 | 100.00% | 0.00% | 0 | 0 | 0 | 1,200 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| sequence | 1,200 | 1,200 | 100.00% | 0.00% | 0 | 0 | 0 | 1,200 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

## Matched performance on authoritative played outcomes

| Arm | Set | Cases | Outcomes | Weeks | FPTS CRPS | FPTS med MAE | FPTS cov50 | FPTS cov80 | FPTS w80 | Mean Brier | Min med MAE | Min cov50 | Min cov80 | Min w80 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| pooled_prior | common | 1,200 | 1,067 | 24 | 4.0082 | 5.6621 | 0.4550 | 0.7300 | 18.1076 | 0.13299 | 6.7377 | 0.4200 | 0.7225 | 18.7330 |
| pooled_prior | standalone | 1,200 | 1,067 | 24 | 4.0082 | 5.6621 | 0.4550 | 0.7300 | 18.1076 | 0.13299 | 6.7377 | 0.4200 | 0.7225 | 18.7330 |
| recent_workload | common | 1,200 | 1,067 | 24 | 3.3223 | 4.6783 | 0.4767 | 0.7708 | 15.2376 | 0.10702 | 6.2650 | 0.4783 | 0.7750 | 18.6384 |
| recent_workload | standalone | 1,200 | 1,067 | 24 | 3.3223 | 4.6783 | 0.4767 | 0.7708 | 15.2376 | 0.10702 | 6.2650 | 0.4783 | 0.7750 | 18.6384 |
| sequence | common | 1,200 | 1,067 | 24 | 3.1247 | 4.4574 | 0.4692 | 0.7842 | 14.5542 | 0.10172 | 6.0184 | 0.3967 | 0.6942 | 16.3018 |
| sequence | standalone | 1,200 | 1,067 | 24 | 3.1247 | 4.4574 | 0.4692 | 0.7842 | 14.5542 | 0.10172 | 6.0184 | 0.3967 | 0.6942 | 16.3018 |

## Paired contrasts (left minus right; negative is better)

| Contrast | Cases | Outcomes | Weeks | FPTS CRPS Δ (95% week CI) | Relative CRPS % | Mean Brier Δ | Minutes MAE Δ |
|---|---:|---:|---:|---|---:|---:|---:|
| sequence - recent_workload | 1,200 | 1,067 | 24 | -0.19766 [-0.27733, -0.12052] | -5.95 | -0.00530 [-0.00814, -0.00266] | -0.24663 [-0.60352, +0.09709] |
| pooled_prior - recent_workload | 1,200 | 1,067 | 24 | +0.68593 [+0.48743, +0.89901] | 20.65 | +0.02597 [+0.01682, +0.03575] | +0.47276 [+0.07312, +0.84776] |

## By block

### confirmation

| Arm | Cases | Outcomes | Weeks | FPTS CRPS | Mean Brier | FPTS cov50 | FPTS cov80 | Min med MAE | Min cov50 | Min cov80 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| pooled_prior | 571 | 523 | 13 | 3.5492 | 0.12468 | 0.4536 | 0.7776 | 6.1940 | 0.4116 | 0.7320 |
| recent_workload | 571 | 523 | 13 | 3.1434 | 0.10840 | 0.4781 | 0.8091 | 5.7204 | 0.4694 | 0.7828 |
| sequence | 571 | 523 | 13 | 2.9406 | 0.10257 | 0.4921 | 0.8406 | 5.7364 | 0.3958 | 0.6935 |

- sequence - recent_workload: n=571, outcomes=523; FPTS CRPS Δ -0.20280 [-0.31007, -0.09516]; relative -6.45%
- pooled_prior - recent_workload: n=571, outcomes=523; FPTS CRPS Δ +0.40580 [+0.27260, +0.51745]; relative 12.91%

### diagnostic_repeat

| Arm | Cases | Outcomes | Weeks | FPTS CRPS | Mean Brier | FPTS cov50 | FPTS cov80 | Min med MAE | Min cov50 | Min cov80 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| pooled_prior | 92 | 87 | 3 | 3.6531 | 0.11752 | 0.3913 | 0.7065 | 6.2735 | 0.3804 | 0.7391 |
| recent_workload | 92 | 87 | 3 | 3.3603 | 0.11524 | 0.4239 | 0.7391 | 6.0928 | 0.4674 | 0.7935 |
| sequence | 92 | 87 | 3 | 3.2029 | 0.11088 | 0.4239 | 0.7935 | 5.4897 | 0.3478 | 0.7500 |

- sequence - recent_workload: n=92, outcomes=87; FPTS CRPS Δ -0.15740 [-0.27478, -0.06717]; relative -4.68%
- pooled_prior - recent_workload: n=92, outcomes=87; FPTS CRPS Δ +0.29281 [-0.15660, +0.43425]; relative 8.71%

### final_validation

| Arm | Cases | Outcomes | Weeks | FPTS CRPS | Mean Brier | FPTS cov50 | FPTS cov80 | Min med MAE | Min cov50 | Min cov80 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| pooled_prior | 537 | 457 | 9 | 4.5572 | 0.14447 | 0.4674 | 0.6834 | 7.3954 | 0.4358 | 0.7095 |
| recent_workload | 537 | 457 | 9 | 3.5060 | 0.10413 | 0.4842 | 0.7356 | 6.8736 | 0.4898 | 0.7635 |
| sequence | 537 | 457 | 9 | 3.3070 | 0.09923 | 0.4525 | 0.7225 | 6.4088 | 0.4060 | 0.6853 |

- sequence - recent_workload: n=537, outcomes=457; FPTS CRPS Δ -0.19909 [-0.34246, -0.06240]; relative -5.68%
- pooled_prior - recent_workload: n=537, outcomes=457; FPTS CRPS Δ +1.05114 [+0.74377, +1.32339]; relative 29.98%
