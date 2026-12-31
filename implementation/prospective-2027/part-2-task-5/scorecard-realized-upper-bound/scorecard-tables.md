# Prospective-2027 retrospective/diagnostic scorecard

**Retrospective/diagnostic only; `activationAllowed=false`.** Inspected Task 2 blocks are labelled development/diagnostic.

- Cases: 338 (217 authoritative played; 338 distinct outcomes; 2 ISO weeks)
- Arms: feasible_rotation, realized_lineup_oracle; control: feasible_rotation
- Draw count: 320; bootstrap: 2,000 week-block replicates, seed 20261220

## Coverage (full eligible cohort)

| Arm | Cases | Auth played | Forecast available | Release-eligible | Issued | Fallback | Official zero | Diagnostic | Abstained | Error | Missing | Verified DNP | Pending | Missing outcome | Unverified |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| feasible_rotation | 338 | 217 | 100.00% | 0.00% | 0 | 0 | 0 | 338 | 0 | 0 | 0 | 42 | 0 | 0 | 79 |
| realized_lineup_oracle | 338 | 217 | 100.00% | 0.00% | 0 | 0 | 0 | 282 | 56 | 0 | 0 | 42 | 0 | 0 | 79 |

## Matched performance on authoritative played outcomes

| Arm | Set | Cases | Outcomes | Weeks | FPTS CRPS | FPTS med MAE | FPTS cov50 | FPTS cov80 | FPTS w80 | Mean Brier | Min med MAE | Min cov50 | Min cov80 | Min w80 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| feasible_rotation | common | 217 | 217 | 2 | 2.9779 | 4.2006 | 0.5622 | 0.8203 | 14.1512 | 0.09594 | 5.0093 | 0.4747 | 0.7788 | 15.5977 |
| feasible_rotation | standalone | 217 | 217 | 2 | 2.9779 | 4.2006 | 0.5622 | 0.8203 | 14.1512 | 0.09594 | 5.0093 | 0.4747 | 0.7788 | 15.5977 |
| realized_lineup_oracle | common | 217 | 217 | 2 | 2.2150 | 3.0119 | 0.5899 | 0.8571 | 11.4394 | 0.08023 | 0.0000 | 0.3594 | 0.3594 | 0.0000 |
| realized_lineup_oracle | standalone | 217 | 217 | 2 | 2.2150 | 3.0119 | 0.5899 | 0.8571 | 11.4394 | 0.08023 | 0.0000 | 0.3594 | 0.3594 | 0.0000 |

## Paired contrasts (left minus right; negative is better)

| Contrast | Cases | Outcomes | Weeks | FPTS CRPS Δ (95% week CI) | Relative CRPS % | Mean Brier Δ | Minutes MAE Δ |
|---|---:|---:|---:|---|---:|---:|---:|
| realized_lineup_oracle - feasible_rotation | 217 | 217 | 2 | -0.76285 [-0.91900, -0.72426] | -25.62 | -0.01571 [-0.02069, -0.01448] | -5.00930 [-5.41088, -4.91006] |

## By block

### development

| Arm | Cases | Outcomes | Weeks | FPTS CRPS | Mean Brier | FPTS cov50 | FPTS cov80 | Min med MAE | Min cov50 | Min cov80 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| feasible_rotation | 217 | 217 | 2 | 2.9779 | 0.09594 | 0.5622 | 0.8203 | 5.0093 | 0.4747 | 0.7788 |
| realized_lineup_oracle | 217 | 217 | 2 | 2.2150 | 0.08023 | 0.5899 | 0.8571 | 0.0000 | 0.3594 | 0.3594 |

- realized_lineup_oracle - feasible_rotation: n=217, outcomes=217; FPTS CRPS Δ -0.76285 [-0.91900, -0.72426]; relative -25.62%
