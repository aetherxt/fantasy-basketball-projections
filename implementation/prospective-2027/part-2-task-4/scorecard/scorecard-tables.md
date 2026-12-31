# Prospective-2027 retrospective/diagnostic scorecard

**Retrospective/diagnostic only; `activationAllowed=false`.** Inspected Task 2 blocks are labelled development/diagnostic.

- Cases: 960 (960 authoritative played; 320 distinct outcomes; 3 ISO weeks)
- Arms: partially_pooled, partially_pooled_rest_gap, pooled, raw, task2_dispersion_1p5; control: raw
- Draw count: 320; bootstrap: 2,000 week-block replicates, seed 20261220

## Coverage (full eligible cohort)

| Arm | Cases | Auth played | Forecast available | Release-eligible | Issued | Fallback | Official zero | Diagnostic | Abstained | Error | Missing | Verified DNP | Pending | Missing outcome | Unverified |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| partially_pooled | 960 | 960 | 100.00% | 0.00% | 0 | 0 | 0 | 960 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| partially_pooled_rest_gap | 960 | 960 | 100.00% | 0.00% | 0 | 0 | 0 | 960 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| pooled | 960 | 960 | 100.00% | 0.00% | 0 | 0 | 0 | 960 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| raw | 960 | 960 | 100.00% | 0.00% | 0 | 0 | 0 | 960 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| task2_dispersion_1p5 | 960 | 960 | 100.00% | 0.00% | 0 | 0 | 0 | 960 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

## Matched performance on authoritative played outcomes

| Arm | Set | Cases | Outcomes | Weeks | FPTS CRPS | FPTS med MAE | FPTS cov50 | FPTS cov80 | FPTS w80 | Mean Brier | Min med MAE | Min cov50 | Min cov80 | Min w80 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| partially_pooled | common | 960 | 320 | 3 | 2.9706 | 4.2386 | 0.4677 | 0.7792 | 13.1161 | 0.10664 | 4.8526 | 0.4500 | 0.7250 | 13.4734 |
| partially_pooled | standalone | 960 | 320 | 3 | 2.9706 | 4.2386 | 0.4677 | 0.7792 | 13.1161 | 0.10664 | 4.8526 | 0.4500 | 0.7250 | 13.4734 |
| partially_pooled_rest_gap | common | 960 | 320 | 3 | 2.9647 | 4.2402 | 0.4656 | 0.7750 | 13.0873 | 0.10646 | 4.8526 | 0.4510 | 0.7219 | 13.4557 |
| partially_pooled_rest_gap | standalone | 960 | 320 | 3 | 2.9647 | 4.2402 | 0.4656 | 0.7750 | 13.0873 | 0.10646 | 4.8526 | 0.4510 | 0.7219 | 13.4557 |
| pooled | common | 960 | 320 | 3 | 2.9691 | 4.2584 | 0.4750 | 0.7865 | 13.2509 | 0.10664 | 4.8526 | 0.4573 | 0.7427 | 13.9142 |
| pooled | standalone | 960 | 320 | 3 | 2.9691 | 4.2584 | 0.4750 | 0.7865 | 13.2509 | 0.10664 | 4.8526 | 0.4573 | 0.7427 | 13.9142 |
| raw | common | 960 | 320 | 3 | 2.9795 | 4.2400 | 0.4281 | 0.7333 | 12.0466 | 0.10666 | 4.8526 | 0.3115 | 0.5792 | 9.0043 |
| raw | standalone | 960 | 320 | 3 | 2.9795 | 4.2400 | 0.4281 | 0.7333 | 12.0466 | 0.10666 | 4.8526 | 0.3115 | 0.5792 | 9.0043 |
| task2_dispersion_1p5 | common | 960 | 320 | 3 | 2.9707 | 4.2518 | 0.4740 | 0.7781 | 13.0978 | 0.10663 | 4.8526 | 0.4458 | 0.7313 | 13.4749 |
| task2_dispersion_1p5 | standalone | 960 | 320 | 3 | 2.9707 | 4.2518 | 0.4740 | 0.7781 | 13.0978 | 0.10663 | 4.8526 | 0.4458 | 0.7313 | 13.4749 |

## Paired contrasts (left minus right; negative is better)

| Contrast | Cases | Outcomes | Weeks | FPTS CRPS Δ (95% week CI) | Relative CRPS % | Mean Brier Δ | Minutes MAE Δ |
|---|---:|---:|---:|---|---:|---:|---:|
| pooled - raw | 960 | 320 | 3 | -0.01036 [-0.02431, -0.00956] | -0.35 | -0.00001 [-0.00032, +0.00027] | -0.00000 [-0.00000, +0.00000] |
| partially_pooled - raw | 960 | 320 | 3 | -0.00886 [-0.01399, -0.00517] | -0.30 | -0.00002 [-0.00066, +0.00098] | -0.00000 [-0.00000, +0.00000] |
| partially_pooled_rest_gap - raw | 960 | 320 | 3 | -0.01472 [-0.02301, -0.01322] | -0.49 | -0.00020 [-0.00062, +0.00048] | -0.00000 [-0.00000, +0.00000] |
| task2_dispersion_1p5 - raw | 960 | 320 | 3 | -0.00878 [-0.01560, -0.00324] | -0.29 | -0.00003 [-0.00028, +0.00016] | -0.00000 [-0.00000, +0.00000] |

## By block

### diagnostic_repeat

| Arm | Cases | Outcomes | Weeks | FPTS CRPS | Mean Brier | FPTS cov50 | FPTS cov80 | Min med MAE | Min cov50 | Min cov80 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| partially_pooled | 960 | 320 | 3 | 2.9706 | 0.10664 | 0.4677 | 0.7792 | 4.8526 | 0.4500 | 0.7250 |
| partially_pooled_rest_gap | 960 | 320 | 3 | 2.9647 | 0.10646 | 0.4656 | 0.7750 | 4.8526 | 0.4510 | 0.7219 |
| pooled | 960 | 320 | 3 | 2.9691 | 0.10664 | 0.4750 | 0.7865 | 4.8526 | 0.4573 | 0.7427 |
| raw | 960 | 320 | 3 | 2.9795 | 0.10666 | 0.4281 | 0.7333 | 4.8526 | 0.3115 | 0.5792 |
| task2_dispersion_1p5 | 960 | 320 | 3 | 2.9707 | 0.10663 | 0.4740 | 0.7781 | 4.8526 | 0.4458 | 0.7313 |

- pooled - raw: n=960, outcomes=320; FPTS CRPS Δ -0.01036 [-0.02431, -0.00956]; relative -0.35%
- partially_pooled - raw: n=960, outcomes=320; FPTS CRPS Δ -0.00886 [-0.01399, -0.00517]; relative -0.30%
- partially_pooled_rest_gap - raw: n=960, outcomes=320; FPTS CRPS Δ -0.01472 [-0.02301, -0.01322]; relative -0.49%
- task2_dispersion_1p5 - raw: n=960, outcomes=320; FPTS CRPS Δ -0.00878 [-0.01560, -0.00324]; relative -0.29%
