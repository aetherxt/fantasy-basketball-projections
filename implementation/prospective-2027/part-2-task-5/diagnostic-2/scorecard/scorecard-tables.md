# Prospective-2027 retrospective/diagnostic scorecard

**Retrospective/diagnostic only; `activationAllowed=false`.** Inspected Task 2 blocks are labelled development/diagnostic.

- Cases: 338 (217 authoritative played; 338 distinct outcomes; 2 ISO weeks)
- Arms: independent_exposure, feasible_rotation; control: independent_exposure
- Draw count: 320; bootstrap: 2,000 week-block replicates, seed 20261220

## Coverage (full eligible cohort)

| Arm | Cases | Auth played | Forecast available | Release-eligible | Issued | Fallback | Official zero | Diagnostic | Abstained | Error | Missing | Verified DNP | Pending | Missing outcome | Unverified |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| independent_exposure | 338 | 217 | 100.00% | 0.00% | 0 | 0 | 0 | 338 | 0 | 0 | 0 | 42 | 0 | 0 | 79 |
| feasible_rotation | 338 | 217 | 100.00% | 0.00% | 0 | 0 | 0 | 338 | 0 | 0 | 0 | 42 | 0 | 0 | 79 |

## Matched performance on authoritative played outcomes

| Arm | Set | Cases | Outcomes | Weeks | FPTS CRPS | FPTS med MAE | FPTS cov50 | FPTS cov80 | FPTS w80 | Mean Brier | Min med MAE | Min cov50 | Min cov80 | Min w80 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| independent_exposure | common | 217 | 217 | 2 | 2.7263 | 3.7400 | 0.4885 | 0.7972 | 12.4956 | 0.09249 | 4.3262 | 0.4055 | 0.6452 | 10.6135 |
| independent_exposure | standalone | 217 | 217 | 2 | 2.7263 | 3.7400 | 0.4885 | 0.7972 | 12.4956 | 0.09249 | 4.3262 | 0.4055 | 0.6452 | 10.6135 |
| feasible_rotation | common | 217 | 217 | 2 | 2.9833 | 4.2096 | 0.5668 | 0.8203 | 14.0773 | 0.09615 | 5.0251 | 0.4700 | 0.7696 | 15.4849 |
| feasible_rotation | standalone | 217 | 217 | 2 | 2.9833 | 4.2096 | 0.5668 | 0.8203 | 14.0773 | 0.09615 | 5.0251 | 0.4700 | 0.7696 | 15.4849 |

## Paired contrasts (left minus right; negative is better)

| Contrast | Cases | Outcomes | Weeks | FPTS CRPS Δ (95% week CI) | Relative CRPS % | Mean Brier Δ | Minutes MAE Δ |
|---|---:|---:|---:|---|---:|---:|---:|
| feasible_rotation - independent_exposure | 217 | 217 | 2 | +0.25702 [+0.22275, +0.26549] | 9.43 | +0.00365 [+0.00155, +0.00417] | +0.69886 [+0.67685, +0.78794] |

## By block

### development

| Arm | Cases | Outcomes | Weeks | FPTS CRPS | Mean Brier | FPTS cov50 | FPTS cov80 | Min med MAE | Min cov50 | Min cov80 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| independent_exposure | 217 | 217 | 2 | 2.7263 | 0.09249 | 0.4885 | 0.7972 | 4.3262 | 0.4055 | 0.6452 |
| feasible_rotation | 217 | 217 | 2 | 2.9833 | 0.09615 | 0.5668 | 0.8203 | 5.0251 | 0.4700 | 0.7696 |

- feasible_rotation - independent_exposure: n=217, outcomes=217; FPTS CRPS Δ +0.25702 [+0.22275, +0.26549]; relative 9.43%
