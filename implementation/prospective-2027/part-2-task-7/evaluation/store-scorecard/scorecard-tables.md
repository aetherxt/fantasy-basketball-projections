# Prospective-2027 retrospective/diagnostic scorecard

**Retrospective/diagnostic only; `activationAllowed=false`.** Inspected Task 2 blocks are labelled development/diagnostic.

- Cases: 2,499 (2,499 authoritative played; 833 distinct outcomes; 9 ISO weeks)
- Arms: adaptive_mixture, best_fixed_component, frozen_mixture, simple_average_mixture; control: best_fixed_component
- Draw count: 320; bootstrap: 2,000 week-block replicates, seed 20261220

## Coverage (full eligible cohort)

| Arm | Cases | Auth played | Forecast available | Release-eligible | Issued | Fallback | Official zero | Diagnostic | Abstained | Error | Missing | Verified DNP | Pending | Missing outcome | Unverified |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| adaptive_mixture | 2,499 | 2,499 | 100.00% | 0.00% | 0 | 0 | 0 | 2,499 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| best_fixed_component | 2,499 | 2,499 | 100.00% | 0.00% | 0 | 0 | 0 | 2,499 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| frozen_mixture | 2,499 | 2,499 | 100.00% | 0.00% | 0 | 0 | 0 | 2,499 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| simple_average_mixture | 2,499 | 2,499 | 100.00% | 0.00% | 0 | 0 | 0 | 2,499 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

## Matched performance on authoritative played outcomes

| Arm | Set | Cases | Outcomes | Weeks | FPTS CRPS | FPTS med MAE | FPTS cov50 | FPTS cov80 | FPTS w80 | Mean Brier | Min med MAE | Min cov50 | Min cov80 | Min w80 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| adaptive_mixture | common | 2,499 | 833 | 9 | 3.1890 | 4.4938 | 0.4814 | 0.7759 | 13.9520 | 0.11772 | 5.0427 | 0.4702 | 0.7939 | 15.4434 |
| adaptive_mixture | standalone | 2,499 | 833 | 9 | 3.1890 | 4.4938 | 0.4814 | 0.7759 | 13.9520 | 0.11772 | 5.0427 | 0.4702 | 0.7939 | 15.4434 |
| best_fixed_component | common | 2,499 | 833 | 9 | 3.2019 | 4.5052 | 0.5058 | 0.7975 | 15.3084 | 0.11717 | 5.0853 | 0.5586 | 0.8331 | 18.0746 |
| best_fixed_component | standalone | 2,499 | 833 | 9 | 3.2019 | 4.5052 | 0.5058 | 0.7975 | 15.3084 | 0.11717 | 5.0853 | 0.5586 | 0.8331 | 18.0746 |
| frozen_mixture | common | 2,499 | 833 | 9 | 3.1931 | 4.5019 | 0.4810 | 0.7731 | 13.8974 | 0.11811 | 5.0434 | 0.4642 | 0.7871 | 15.3761 |
| frozen_mixture | standalone | 2,499 | 833 | 9 | 3.1931 | 4.5019 | 0.4810 | 0.7731 | 13.8974 | 0.11811 | 5.0434 | 0.4642 | 0.7871 | 15.3761 |
| simple_average_mixture | common | 2,499 | 833 | 9 | 3.2126 | 4.5355 | 0.4738 | 0.7639 | 14.2291 | 0.11851 | 5.0789 | 0.4594 | 0.7791 | 15.6582 |
| simple_average_mixture | standalone | 2,499 | 833 | 9 | 3.2126 | 4.5355 | 0.4738 | 0.7639 | 14.2291 | 0.11851 | 5.0789 | 0.4594 | 0.7791 | 15.6582 |

## Paired contrasts (left minus right; negative is better)

| Contrast | Cases | Outcomes | Weeks | FPTS CRPS Δ (95% week CI) | Relative CRPS % | Mean Brier Δ | Minutes MAE Δ |
|---|---:|---:|---:|---|---:|---:|---:|
| simple_average_mixture - best_fixed_component | 2,499 | 833 | 9 | +0.01069 [-0.01426, +0.03483] | 0.33 | +0.00134 [+0.00005, +0.00284] | -0.00638 [-0.06727, +0.05722] |
| frozen_mixture - best_fixed_component | 2,499 | 833 | 9 | -0.00882 [-0.04060, +0.02462] | -0.28 | +0.00094 [-0.00021, +0.00220] | -0.04188 [-0.10190, +0.02729] |
| adaptive_mixture - best_fixed_component | 2,499 | 833 | 9 | -0.01289 [-0.03830, +0.01619] | -0.40 | +0.00055 [-0.00035, +0.00144] | -0.04254 [-0.10438, +0.03782] |

## By block

### final_validation

| Arm | Cases | Outcomes | Weeks | FPTS CRPS | Mean Brier | FPTS cov50 | FPTS cov80 | Min med MAE | Min cov50 | Min cov80 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| adaptive_mixture | 2,499 | 833 | 9 | 3.1890 | 0.11772 | 0.4814 | 0.7759 | 5.0427 | 0.4702 | 0.7939 |
| best_fixed_component | 2,499 | 833 | 9 | 3.2019 | 0.11717 | 0.5058 | 0.7975 | 5.0853 | 0.5586 | 0.8331 |
| frozen_mixture | 2,499 | 833 | 9 | 3.1931 | 0.11811 | 0.4810 | 0.7731 | 5.0434 | 0.4642 | 0.7871 |
| simple_average_mixture | 2,499 | 833 | 9 | 3.2126 | 0.11851 | 0.4738 | 0.7639 | 5.0789 | 0.4594 | 0.7791 |

- simple_average_mixture - best_fixed_component: n=2,499, outcomes=833; FPTS CRPS Δ +0.01069 [-0.01426, +0.03483]; relative 0.33%
- frozen_mixture - best_fixed_component: n=2,499, outcomes=833; FPTS CRPS Δ -0.00882 [-0.04060, +0.02462]; relative -0.28%
- adaptive_mixture - best_fixed_component: n=2,499, outcomes=833; FPTS CRPS Δ -0.01289 [-0.03830, +0.01619]; relative -0.40%
