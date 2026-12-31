# Prospective-2027 retrospective/diagnostic scorecard

**Retrospective/diagnostic only; `activationAllowed=false`.** Inspected Task 2 blocks are labelled development/diagnostic.

- Cases: 338 (259 authoritative played; 338 distinct outcomes; 2 ISO weeks)
- Arms: independent_exposure, feasible_rotation; control: independent_exposure
- Draw count: 320; bootstrap: 2,000 week-block replicates, seed 20261220

## Coverage (full eligible cohort)

| Arm | Cases | Auth played | Forecast available | Release-eligible | Issued | Fallback | Official zero | Diagnostic | Abstained | Error | Missing | Verified DNP | Pending | Missing outcome | Unverified |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| independent_exposure | 338 | 259 | 100.00% | 0.00% | 0 | 0 | 0 | 338 | 0 | 0 | 0 | 0 | 0 | 0 | 79 |
| feasible_rotation | 338 | 259 | 100.00% | 0.00% | 0 | 0 | 0 | 338 | 0 | 0 | 0 | 0 | 0 | 0 | 79 |

## Matched performance on authoritative played outcomes

| Arm | Set | Cases | Outcomes | Weeks | FPTS CRPS | FPTS med MAE | FPTS cov50 | FPTS cov80 | FPTS w80 | Mean Brier | Min med MAE | Min cov50 | Min cov80 | Min w80 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| independent_exposure | common | 259 | 259 | 2 | 2.5999 | 3.5701 | 0.4556 | 0.7645 | 11.3977 | 0.07825 | 4.7538 | 0.3629 | 0.5637 | 10.3209 |
| independent_exposure | standalone | 259 | 259 | 2 | 2.5999 | 3.5701 | 0.4556 | 0.7645 | 11.3977 | 0.07825 | 4.7538 | 0.3629 | 0.5637 | 10.3209 |
| feasible_rotation | common | 259 | 259 | 2 | 2.7218 | 3.8573 | 0.5869 | 0.8340 | 12.8507 | 0.08088 | 5.0999 | 0.4788 | 0.7838 | 14.7410 |
| feasible_rotation | standalone | 259 | 259 | 2 | 2.7218 | 3.8573 | 0.5869 | 0.8340 | 12.8507 | 0.08088 | 5.0999 | 0.4788 | 0.7838 | 14.7410 |

## Paired contrasts (left minus right; negative is better)

| Contrast | Cases | Outcomes | Weeks | FPTS CRPS Δ (95% week CI) | Relative CRPS % | Mean Brier Δ | Minutes MAE Δ |
|---|---:|---:|---:|---|---:|---:|---:|
| feasible_rotation - independent_exposure | 259 | 259 | 2 | +0.12196 [+0.07225, +0.13444] | 4.69 | +0.00263 [+0.00107, +0.00302] | +0.34615 [+0.33909, +0.34792] |

## By block

### development

| Arm | Cases | Outcomes | Weeks | FPTS CRPS | Mean Brier | FPTS cov50 | FPTS cov80 | Min med MAE | Min cov50 | Min cov80 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| independent_exposure | 259 | 259 | 2 | 2.5999 | 0.07825 | 0.4556 | 0.7645 | 4.7538 | 0.3629 | 0.5637 |
| feasible_rotation | 259 | 259 | 2 | 2.7218 | 0.08088 | 0.5869 | 0.8340 | 5.0999 | 0.4788 | 0.7838 |

- feasible_rotation - independent_exposure: n=259, outcomes=259; FPTS CRPS Δ +0.12196 [+0.07225, +0.13444]; relative 4.69%
