# Prospective-2027 retrospective/diagnostic scorecard

**Retrospective/diagnostic only; `activationAllowed=false`.** Inspected Task 2 blocks are labelled development/diagnostic.

- Cases: 1,258 (478 authoritative played; 1,258 distinct outcomes; 2 ISO weeks)
- Arms: recent_workload, recent_workload_rebuilt, robust_workload; control: recent_workload
- Draw count: 320; bootstrap: 2,000 week-block replicates, seed 20261220

## Coverage (full eligible cohort)

| Arm | Cases | Auth played | Forecast available | Release-eligible | Issued | Fallback | Official zero | Diagnostic | Abstained | Error | Missing | Verified DNP | Pending | Missing outcome | Unverified |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| recent_workload | 1,258 | 478 | 100.00% | 0.00% | 0 | 0 | 0 | 1,258 | 0 | 0 | 0 | 196 | 0 | 0 | 584 |
| recent_workload_rebuilt | 1,258 | 478 | 100.00% | 0.00% | 0 | 0 | 0 | 1,258 | 0 | 0 | 0 | 196 | 0 | 0 | 584 |
| robust_workload | 1,258 | 478 | 100.00% | 0.00% | 0 | 0 | 0 | 1,258 | 0 | 0 | 0 | 196 | 0 | 0 | 584 |

## Matched performance on authoritative played outcomes

| Arm | Set | Cases | Outcomes | Weeks | FPTS CRPS | FPTS med MAE | FPTS cov50 | FPTS cov80 | FPTS w80 | Mean Brier | Min med MAE | Min cov50 | Min cov80 | Min w80 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| recent_workload | common | 478 | 478 | 2 | 2.9738 | 4.1981 | 0.4916 | 0.7824 | 13.9905 | 0.10520 | 4.6872 | 0.5586 | 0.8180 | 15.8026 |
| recent_workload | standalone | 478 | 478 | 2 | 2.9738 | 4.1981 | 0.4916 | 0.7824 | 13.9905 | 0.10520 | 4.6872 | 0.5586 | 0.8180 | 15.8026 |
| recent_workload_rebuilt | common | 478 | 478 | 2 | 2.9738 | 4.1981 | 0.4916 | 0.7824 | 13.9905 | 0.10517 | 4.6872 | 0.5586 | 0.8180 | 15.8026 |
| recent_workload_rebuilt | standalone | 478 | 478 | 2 | 2.9738 | 4.1981 | 0.4916 | 0.7824 | 13.9905 | 0.10517 | 4.6872 | 0.5586 | 0.8180 | 15.8026 |
| robust_workload | common | 478 | 478 | 2 | 2.9834 | 4.2277 | 0.5021 | 0.7971 | 13.9407 | 0.10508 | 4.7575 | 0.5669 | 0.8159 | 16.0047 |
| robust_workload | standalone | 478 | 478 | 2 | 2.9834 | 4.2277 | 0.5021 | 0.7971 | 13.9407 | 0.10508 | 4.7575 | 0.5669 | 0.8159 | 16.0047 |

## Paired contrasts (left minus right; negative is better)

| Contrast | Cases | Outcomes | Weeks | FPTS CRPS Δ (95% week CI) | Relative CRPS % | Mean Brier Δ | Minutes MAE Δ |
|---|---:|---:|---:|---|---:|---:|---:|
| recent_workload_rebuilt - recent_workload | 478 | 478 | 2 | -0.00000 [-0.00000, +0.00000] | -0.00 | -0.00003 [-0.00004, -0.00002] | +0.00000 [+0.00000, +0.00000] |
| robust_workload - recent_workload | 478 | 478 | 2 | +0.00957 [-0.02447, +0.02836] | 0.32 | -0.00012 [-0.00085, +0.00029] | +0.07029 [+0.03475, +0.13469] |

## By block

### confirmation

| Arm | Cases | Outcomes | Weeks | FPTS CRPS | Mean Brier | FPTS cov50 | FPTS cov80 | Min med MAE | Min cov50 | Min cov80 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| recent_workload | 170 | 170 | 1 | 3.0985 | 0.11962 | 0.5176 | 0.7647 | 4.4404 | 0.5647 | 0.8176 |
| recent_workload_rebuilt | 170 | 170 | 1 | 3.0985 | 0.11960 | 0.5176 | 0.7647 | 4.4404 | 0.5647 | 0.8176 |
| robust_workload | 170 | 170 | 1 | 3.0740 | 0.11877 | 0.5412 | 0.7706 | 4.5751 | 0.5765 | 0.8118 |

- recent_workload_rebuilt - recent_workload: n=170, outcomes=170; FPTS CRPS Δ -0.00000 [-0.00000, -0.00000]; relative -0.00%
- robust_workload - recent_workload: n=170, outcomes=170; FPTS CRPS Δ -0.02447 [-0.02447, -0.02447]; relative -0.79%

### diagnostic_repeat

| Arm | Cases | Outcomes | Weeks | FPTS CRPS | Mean Brier | FPTS cov50 | FPTS cov80 | Min med MAE | Min cov50 | Min cov80 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| recent_workload | 308 | 308 | 1 | 2.9051 | 0.09724 | 0.4773 | 0.7922 | 4.8235 | 0.5552 | 0.8182 |
| recent_workload_rebuilt | 308 | 308 | 1 | 2.9051 | 0.09720 | 0.4773 | 0.7922 | 4.8235 | 0.5552 | 0.8182 |
| robust_workload | 308 | 308 | 1 | 2.9334 | 0.09752 | 0.4805 | 0.8117 | 4.8582 | 0.5617 | 0.8182 |

- recent_workload_rebuilt - recent_workload: n=308, outcomes=308; FPTS CRPS Δ +0.00000 [+0.00000, +0.00000]; relative 0.00%
- robust_workload - recent_workload: n=308, outcomes=308; FPTS CRPS Δ +0.02836 [+0.02836, +0.02836]; relative 0.98%
