# Prospective-2027 retrospective/diagnostic scorecard

**Retrospective/diagnostic only; `activationAllowed=false`.** Inspected Task 2 blocks are labelled development/diagnostic.

- Cases: 960 (960 authoritative played; 320 distinct outcomes; 2 ISO weeks)
- Arms: partially_pooled, partially_pooled_rest_gap, pooled, raw, task2_dispersion_1p5; control: raw
- Draw count: 320; bootstrap: 2,000 week-block replicates, seed 20261220

## Coverage (full eligible cohort)

| Arm | Cases | Auth played | Forecast available | Release-eligible | Issued | Fallback | Official zero | Diagnostic | Abstained | Error | Missing | Verified DNP | Pending | Missing outcome | Unverified |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| partially_pooled | 960 | 960 | 99.17% | 0.00% | 0 | 0 | 0 | 952 | 8 | 0 | 0 | 0 | 0 | 0 | 0 |
| partially_pooled_rest_gap | 960 | 960 | 99.17% | 0.00% | 0 | 0 | 0 | 952 | 8 | 0 | 0 | 0 | 0 | 0 | 0 |
| pooled | 960 | 960 | 99.17% | 0.00% | 0 | 0 | 0 | 952 | 8 | 0 | 0 | 0 | 0 | 0 | 0 |
| raw | 960 | 960 | 99.17% | 0.00% | 0 | 0 | 0 | 952 | 8 | 0 | 0 | 0 | 0 | 0 | 0 |
| task2_dispersion_1p5 | 960 | 960 | 99.17% | 0.00% | 0 | 0 | 0 | 952 | 8 | 0 | 0 | 0 | 0 | 0 | 0 |

## Matched performance on authoritative played outcomes

| Arm | Set | Cases | Outcomes | Weeks | FPTS CRPS | FPTS med MAE | FPTS cov50 | FPTS cov80 | FPTS w80 | Mean Brier | Min med MAE | Min cov50 | Min cov80 | Min w80 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| partially_pooled | common | 952 | 320 | 2 | 3.5120 | 4.9728 | 0.3676 | 0.7006 | 12.8783 | 0.13131 | 6.3726 | 0.3666 | 0.6429 | 14.7868 |
| partially_pooled | standalone | 952 | 320 | 2 | 3.5120 | 4.9728 | 0.3676 | 0.7006 | 12.8783 | 0.13131 | 6.3726 | 0.3666 | 0.6429 | 14.7868 |
| partially_pooled_rest_gap | common | 952 | 320 | 2 | 3.5112 | 4.9719 | 0.3676 | 0.7027 | 12.8694 | 0.13103 | 6.3726 | 0.3666 | 0.6429 | 14.8139 |
| partially_pooled_rest_gap | standalone | 952 | 320 | 2 | 3.5112 | 4.9719 | 0.3676 | 0.7027 | 12.8694 | 0.13103 | 6.3726 | 0.3666 | 0.6429 | 14.8139 |
| pooled | common | 952 | 320 | 2 | 3.5130 | 4.9791 | 0.3624 | 0.7006 | 12.9646 | 0.13130 | 6.3726 | 0.3771 | 0.6471 | 15.2432 |
| pooled | standalone | 952 | 320 | 2 | 3.5130 | 4.9791 | 0.3624 | 0.7006 | 12.9646 | 0.13130 | 6.3726 | 0.3771 | 0.6471 | 15.2432 |
| raw | common | 952 | 320 | 2 | 3.5220 | 4.9369 | 0.3235 | 0.6345 | 11.5106 | 0.13197 | 6.3726 | 0.2616 | 0.4590 | 9.8517 |
| raw | standalone | 952 | 320 | 2 | 3.5220 | 4.9369 | 0.3235 | 0.6345 | 11.5106 | 0.13197 | 6.3726 | 0.2616 | 0.4590 | 9.8517 |
| task2_dispersion_1p5 | common | 952 | 320 | 2 | 3.5174 | 4.9783 | 0.3613 | 0.6943 | 12.8307 | 0.13137 | 6.3726 | 0.3624 | 0.6408 | 14.7581 |
| task2_dispersion_1p5 | standalone | 952 | 320 | 2 | 3.5174 | 4.9783 | 0.3613 | 0.6943 | 12.8307 | 0.13137 | 6.3726 | 0.3624 | 0.6408 | 14.7581 |

## Paired contrasts (left minus right; negative is better)

| Contrast | Cases | Outcomes | Weeks | FPTS CRPS Δ (95% week CI) | Relative CRPS % | Mean Brier Δ | Minutes MAE Δ |
|---|---:|---:|---:|---|---:|---:|---:|
| pooled - raw | 952 | 320 | 2 | -0.00898 [-0.01142, +0.00733] | -0.25 | -0.00067 [-0.00073, -0.00022] | -0.00000 [-0.00000, +0.00000] |
| partially_pooled - raw | 952 | 320 | 2 | -0.00992 [-0.01217, +0.00513] | -0.28 | -0.00065 [-0.00092, -0.00061] | +0.00000 [+0.00000, +0.00000] |
| partially_pooled_rest_gap - raw | 952 | 320 | 2 | -0.01077 [-0.01096, -0.00953] | -0.31 | -0.00093 [-0.00254, -0.00069] | +0.00000 [+0.00000, +0.00000] |
| task2_dispersion_1p5 - raw | 952 | 320 | 2 | -0.00458 [-0.00553, +0.00180] | -0.13 | -0.00060 [-0.00072, -0.00058] | +0.00000 [+0.00000, +0.00000] |

## By block

### confirmation

| Arm | Cases | Outcomes | Weeks | FPTS CRPS | Mean Brier | FPTS cov50 | FPTS cov80 | Min med MAE | Min cov50 | Min cov80 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| partially_pooled | 952 | 320 | 2 | 3.5120 | 0.13131 | 0.3676 | 0.7006 | 6.3726 | 0.3666 | 0.6429 |
| partially_pooled_rest_gap | 952 | 320 | 2 | 3.5112 | 0.13103 | 0.3676 | 0.7027 | 6.3726 | 0.3666 | 0.6429 |
| pooled | 952 | 320 | 2 | 3.5130 | 0.13130 | 0.3624 | 0.7006 | 6.3726 | 0.3771 | 0.6471 |
| raw | 952 | 320 | 2 | 3.5220 | 0.13197 | 0.3235 | 0.6345 | 6.3726 | 0.2616 | 0.4590 |
| task2_dispersion_1p5 | 952 | 320 | 2 | 3.5174 | 0.13137 | 0.3613 | 0.6943 | 6.3726 | 0.3624 | 0.6408 |

- pooled - raw: n=952, outcomes=320; FPTS CRPS Δ -0.00898 [-0.01142, +0.00733]; relative -0.25%
- partially_pooled - raw: n=952, outcomes=320; FPTS CRPS Δ -0.00992 [-0.01217, +0.00513]; relative -0.28%
- partially_pooled_rest_gap - raw: n=952, outcomes=320; FPTS CRPS Δ -0.01077 [-0.01096, -0.00953]; relative -0.31%
- task2_dispersion_1p5 - raw: n=952, outcomes=320; FPTS CRPS Δ -0.00458 [-0.00553, +0.00180]; relative -0.13%
