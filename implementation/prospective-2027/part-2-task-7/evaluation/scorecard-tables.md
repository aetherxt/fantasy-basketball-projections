# Prospective-2027 retrospective/diagnostic scorecard

**Retrospective/diagnostic only; `activationAllowed=false`.** Inspected Task 2 blocks are labelled development/diagnostic.

- Cases: 2,499 (2,499 authoritative played; 833 distinct outcomes; 9 ISO weeks)
- Arms: best_fixed_component, simple_average_mixture, frozen_mixture, adaptive_mixture, hmm_current, hmm_dispersion, hmm_role_off, online_update, pooled_fixed, recent_workload; control: best_fixed_component
- Draw count: 320; bootstrap: 2,000 week-block replicates, seed 20261220

## Coverage (full eligible cohort)

| Arm | Cases | Auth played | Forecast available | Release-eligible | Issued | Fallback | Official zero | Diagnostic | Abstained | Error | Missing | Verified DNP | Pending | Missing outcome | Unverified |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| best_fixed_component | 2,499 | 2,499 | 100.00% | 0.00% | 0 | 0 | 0 | 2,499 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| simple_average_mixture | 2,499 | 2,499 | 100.00% | 0.00% | 0 | 0 | 0 | 2,499 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| frozen_mixture | 2,499 | 2,499 | 100.00% | 0.00% | 0 | 0 | 0 | 2,499 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| adaptive_mixture | 2,499 | 2,499 | 100.00% | 0.00% | 0 | 0 | 0 | 2,499 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| hmm_current | 2,499 | 2,499 | 100.00% | 0.00% | 0 | 0 | 0 | 2,499 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| hmm_dispersion | 2,499 | 2,499 | 100.00% | 0.00% | 0 | 0 | 0 | 2,499 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| hmm_role_off | 2,499 | 2,499 | 100.00% | 0.00% | 0 | 0 | 0 | 2,499 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| online_update | 2,499 | 2,499 | 100.00% | 0.00% | 0 | 0 | 0 | 2,499 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| pooled_fixed | 2,499 | 2,499 | 100.00% | 0.00% | 0 | 0 | 0 | 2,499 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| recent_workload | 2,499 | 2,499 | 100.00% | 0.00% | 0 | 0 | 0 | 2,499 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

## Matched performance on authoritative played outcomes

| Arm | Set | Cases | Outcomes | Weeks | FPTS CRPS | FPTS med MAE | FPTS cov50 | FPTS cov80 | FPTS w80 | Mean Brier | Min med MAE | Min cov50 | Min cov80 | Min w80 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| best_fixed_component | common | 2,499 | 833 | 9 | 3.2019 | 4.5052 | 0.5046 | 0.7971 | 15.3084 | 0.11718 | 5.0853 | 0.5586 | 0.8331 | 18.0746 |
| best_fixed_component | standalone | 2,499 | 833 | 9 | 3.2019 | 4.5052 | 0.5046 | 0.7971 | 15.3084 | 0.11718 | 5.0853 | 0.5586 | 0.8331 | 18.0746 |
| simple_average_mixture | common | 2,499 | 833 | 9 | 3.2126 | 4.5355 | 0.4730 | 0.7635 | 14.2291 | 0.11854 | 5.0789 | 0.4594 | 0.7791 | 15.6582 |
| simple_average_mixture | standalone | 2,499 | 833 | 9 | 3.2126 | 4.5355 | 0.4730 | 0.7635 | 14.2291 | 0.11854 | 5.0789 | 0.4594 | 0.7791 | 15.6582 |
| frozen_mixture | common | 2,499 | 833 | 9 | 3.1931 | 4.5019 | 0.4798 | 0.7731 | 13.8974 | 0.11813 | 5.0434 | 0.4638 | 0.7871 | 15.3761 |
| frozen_mixture | standalone | 2,499 | 833 | 9 | 3.1931 | 4.5019 | 0.4798 | 0.7731 | 13.8974 | 0.11813 | 5.0434 | 0.4638 | 0.7871 | 15.3761 |
| adaptive_mixture | common | 2,499 | 833 | 9 | 3.1890 | 4.4938 | 0.4794 | 0.7755 | 13.9520 | 0.11775 | 5.0427 | 0.4702 | 0.7939 | 15.4434 |
| adaptive_mixture | standalone | 2,499 | 833 | 9 | 3.1890 | 4.4938 | 0.4794 | 0.7755 | 13.9520 | 0.11775 | 5.0427 | 0.4702 | 0.7939 | 15.4434 |
| hmm_current | common | 2,499 | 833 | 9 | 3.3357 | 4.6510 | 0.3890 | 0.6567 | 11.5671 | 0.12241 | 5.2040 | 0.2849 | 0.5126 | 9.0178 |
| hmm_current | standalone | 2,499 | 833 | 9 | 3.3357 | 4.6510 | 0.3890 | 0.6567 | 11.5671 | 0.12241 | 5.2040 | 0.2849 | 0.5126 | 9.0178 |
| hmm_dispersion | common | 2,499 | 833 | 9 | 3.3418 | 4.6593 | 0.4282 | 0.7079 | 12.7837 | 0.12318 | 5.2040 | 0.4202 | 0.6747 | 13.4836 |
| hmm_dispersion | standalone | 2,499 | 833 | 9 | 3.3418 | 4.6593 | 0.4282 | 0.7079 | 12.7837 | 0.12318 | 5.2040 | 0.4202 | 0.6747 | 13.4836 |
| hmm_role_off | common | 2,499 | 833 | 9 | 3.2834 | 4.5646 | 0.4254 | 0.6999 | 11.9965 | 0.12107 | 5.1898 | 0.3445 | 0.6190 | 11.2735 |
| hmm_role_off | standalone | 2,499 | 833 | 9 | 3.2834 | 4.5646 | 0.4254 | 0.6999 | 11.9965 | 0.12107 | 5.1898 | 0.3445 | 0.6190 | 11.2735 |
| online_update | common | 2,499 | 833 | 9 | 3.2581 | 4.5860 | 0.4966 | 0.7903 | 15.2122 | 0.11905 | 5.3005 | 0.5374 | 0.8215 | 18.0992 |
| online_update | standalone | 2,499 | 833 | 9 | 3.2581 | 4.5860 | 0.4966 | 0.7903 | 15.2122 | 0.11905 | 5.3005 | 0.5374 | 0.8215 | 18.0992 |
| pooled_fixed | common | 2,499 | 833 | 9 | 3.5715 | 5.0865 | 0.4586 | 0.7695 | 16.3883 | 0.12918 | 6.0072 | 0.4870 | 0.7875 | 18.6521 |
| pooled_fixed | standalone | 2,499 | 833 | 9 | 3.5715 | 5.0865 | 0.4586 | 0.7695 | 16.3883 | 0.12918 | 6.0072 | 0.4870 | 0.7875 | 18.6521 |
| recent_workload | common | 2,499 | 833 | 9 | 3.2019 | 4.5052 | 0.5046 | 0.7971 | 15.3084 | 0.11718 | 5.0853 | 0.5586 | 0.8331 | 18.0746 |
| recent_workload | standalone | 2,499 | 833 | 9 | 3.2019 | 4.5052 | 0.5046 | 0.7971 | 15.3084 | 0.11718 | 5.0853 | 0.5586 | 0.8331 | 18.0746 |

## Paired contrasts (left minus right; negative is better)

| Contrast | Cases | Outcomes | Weeks | FPTS CRPS Δ (95% week CI) | Relative CRPS % | Mean Brier Δ | Minutes MAE Δ |
|---|---:|---:|---:|---|---:|---:|---:|
| simple_average_mixture - best_fixed_component | 2,499 | 833 | 9 | +0.01069 [-0.01426, +0.03483] | 0.33 | +0.00136 [+0.00009, +0.00285] | -0.00638 [-0.06727, +0.05722] |
| frozen_mixture - best_fixed_component | 2,499 | 833 | 9 | -0.00882 [-0.04060, +0.02462] | -0.28 | +0.00095 [-0.00020, +0.00221] | -0.04188 [-0.10190, +0.02729] |
| adaptive_mixture - best_fixed_component | 2,499 | 833 | 9 | -0.01289 [-0.03830, +0.01619] | -0.40 | +0.00057 [-0.00033, +0.00146] | -0.04254 [-0.10438, +0.03782] |
| hmm_current - best_fixed_component | 2,499 | 833 | 9 | +0.13380 [+0.04454, +0.22001] | 4.18 | +0.00523 [+0.00225, +0.00844] | +0.11878 [+0.02360, +0.23784] |
| hmm_dispersion - best_fixed_component | 2,499 | 833 | 9 | +0.13994 [+0.03407, +0.24058] | 4.37 | +0.00600 [+0.00217, +0.01102] | +0.11878 [+0.02360, +0.23784] |
| hmm_role_off - best_fixed_component | 2,499 | 833 | 9 | +0.08153 [+0.02120, +0.14330] | 2.55 | +0.00388 [+0.00139, +0.00657] | +0.10449 [-0.00863, +0.23490] |
| online_update - best_fixed_component | 2,499 | 833 | 9 | +0.05619 [+0.01571, +0.11538] | 1.75 | +0.00187 [+0.00057, +0.00360] | +0.21526 [+0.06408, +0.37123] |
| pooled_fixed - best_fixed_component | 2,499 | 833 | 9 | +0.36963 [+0.24985, +0.45706] | 11.54 | +0.01200 [+0.00733, +0.01510] | +0.92192 [+0.66372, +1.16513] |
| recent_workload - best_fixed_component | 2,499 | 833 | 9 | +0.00000 [+0.00000, +0.00000] | 0.00 | +0.00000 [+0.00000, +0.00000] | +0.00000 [+0.00000, +0.00000] |
| adaptive_mixture - frozen_mixture | 2,499 | 833 | 9 | -0.00407 [-0.01212, +0.00349] | -0.13 | -0.00038 [-0.00079, -0.00003] | -0.00066 [-0.01794, +0.01985] |
| simple_average_mixture - frozen_mixture | 2,499 | 833 | 9 | +0.01951 [+0.00280, +0.03343] | 0.61 | +0.00041 [-0.00023, +0.00111] | +0.03550 [-0.04574, +0.10225] |

## By block

### final_validation

| Arm | Cases | Outcomes | Weeks | FPTS CRPS | Mean Brier | FPTS cov50 | FPTS cov80 | Min med MAE | Min cov50 | Min cov80 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| best_fixed_component | 2,499 | 833 | 9 | 3.2019 | 0.11718 | 0.5046 | 0.7971 | 5.0853 | 0.5586 | 0.8331 |
| simple_average_mixture | 2,499 | 833 | 9 | 3.2126 | 0.11854 | 0.4730 | 0.7635 | 5.0789 | 0.4594 | 0.7791 |
| frozen_mixture | 2,499 | 833 | 9 | 3.1931 | 0.11813 | 0.4798 | 0.7731 | 5.0434 | 0.4638 | 0.7871 |
| adaptive_mixture | 2,499 | 833 | 9 | 3.1890 | 0.11775 | 0.4794 | 0.7755 | 5.0427 | 0.4702 | 0.7939 |
| hmm_current | 2,499 | 833 | 9 | 3.3357 | 0.12241 | 0.3890 | 0.6567 | 5.2040 | 0.2849 | 0.5126 |
| hmm_dispersion | 2,499 | 833 | 9 | 3.3418 | 0.12318 | 0.4282 | 0.7079 | 5.2040 | 0.4202 | 0.6747 |
| hmm_role_off | 2,499 | 833 | 9 | 3.2834 | 0.12107 | 0.4254 | 0.6999 | 5.1898 | 0.3445 | 0.6190 |
| online_update | 2,499 | 833 | 9 | 3.2581 | 0.11905 | 0.4966 | 0.7903 | 5.3005 | 0.5374 | 0.8215 |
| pooled_fixed | 2,499 | 833 | 9 | 3.5715 | 0.12918 | 0.4586 | 0.7695 | 6.0072 | 0.4870 | 0.7875 |
| recent_workload | 2,499 | 833 | 9 | 3.2019 | 0.11718 | 0.5046 | 0.7971 | 5.0853 | 0.5586 | 0.8331 |

- simple_average_mixture - best_fixed_component: n=2,499, outcomes=833; FPTS CRPS Δ +0.01069 [-0.01426, +0.03483]; relative 0.33%
- frozen_mixture - best_fixed_component: n=2,499, outcomes=833; FPTS CRPS Δ -0.00882 [-0.04060, +0.02462]; relative -0.28%
- adaptive_mixture - best_fixed_component: n=2,499, outcomes=833; FPTS CRPS Δ -0.01289 [-0.03830, +0.01619]; relative -0.40%
- hmm_current - best_fixed_component: n=2,499, outcomes=833; FPTS CRPS Δ +0.13380 [+0.04454, +0.22001]; relative 4.18%
- hmm_dispersion - best_fixed_component: n=2,499, outcomes=833; FPTS CRPS Δ +0.13994 [+0.03407, +0.24058]; relative 4.37%
- hmm_role_off - best_fixed_component: n=2,499, outcomes=833; FPTS CRPS Δ +0.08153 [+0.02120, +0.14330]; relative 2.55%
- online_update - best_fixed_component: n=2,499, outcomes=833; FPTS CRPS Δ +0.05619 [+0.01571, +0.11538]; relative 1.75%
- pooled_fixed - best_fixed_component: n=2,499, outcomes=833; FPTS CRPS Δ +0.36963 [+0.24985, +0.45706]; relative 11.54%
- recent_workload - best_fixed_component: n=2,499, outcomes=833; FPTS CRPS Δ +0.00000 [+0.00000, +0.00000]; relative 0.00%
