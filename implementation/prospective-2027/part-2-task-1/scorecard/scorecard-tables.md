# Prospective-2027 retrospective/diagnostic scorecard

**Retrospective/diagnostic only; `activationAllowed=false`.** Inspected Task 2 blocks are labelled development/diagnostic.

- Cases: 1,500 (550 authoritative played; 1,500 distinct outcomes; 11 ISO weeks)
- Arms: broad_pool, stratified_prior; control: broad_pool
- Draw count: 320; bootstrap: 2,000 week-block replicates, seed 20261220

## Coverage (full eligible cohort)

| Arm | Cases | Auth played | Forecast available | Release-eligible | Issued | Fallback | Official zero | Diagnostic | Abstained | Error | Missing | Verified DNP | Pending | Missing outcome | Unverified |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| broad_pool | 1,500 | 550 | 100.00% | 0.00% | 0 | 0 | 0 | 1,500 | 0 | 0 | 0 | 415 | 0 | 0 | 535 |
| stratified_prior | 1,500 | 550 | 100.00% | 0.00% | 0 | 0 | 0 | 1,500 | 0 | 0 | 0 | 415 | 0 | 0 | 535 |

## Matched performance on authoritative played outcomes

| Arm | Set | Cases | Outcomes | Weeks | FPTS CRPS | FPTS med MAE | FPTS cov50 | FPTS cov80 | FPTS w80 | Mean Brier | Min med MAE | Min cov50 | Min cov80 | Min w80 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| broad_pool | common | 550 | 550 | 11 | 3.1890 | 4.5261 | 0.4800 | 0.7582 | 14.5849 | 0.09927 | 5.8642 | 0.4709 | 0.7509 | 17.6515 |
| broad_pool | standalone | 550 | 550 | 11 | 3.1890 | 4.5261 | 0.4800 | 0.7582 | 14.5849 | 0.09927 | 5.8642 | 0.4709 | 0.7509 | 17.6515 |
| stratified_prior | common | 550 | 550 | 11 | 3.1733 | 4.5105 | 0.4818 | 0.7673 | 14.4843 | 0.09898 | 5.8480 | 0.4709 | 0.7618 | 17.6364 |
| stratified_prior | standalone | 550 | 550 | 11 | 3.1733 | 4.5105 | 0.4818 | 0.7673 | 14.4843 | 0.09898 | 5.8480 | 0.4709 | 0.7618 | 17.6364 |

## Paired contrasts (left minus right; negative is better)

| Contrast | Cases | Outcomes | Weeks | FPTS CRPS Δ (95% week CI) | Relative CRPS % | Mean Brier Δ | Minutes MAE Δ |
|---|---:|---:|---:|---|---:|---:|---:|
| stratified_prior - broad_pool | 550 | 550 | 11 | -0.01562 [-0.03673, +0.02977] | -0.49 | -0.00028 [-0.00102, +0.00147] | -0.01612 [-0.07277, +0.08425] |

## By block

### diagnostic_repeat

| Arm | Cases | Outcomes | Weeks | FPTS CRPS | Mean Brier | FPTS cov50 | FPTS cov80 | Min med MAE | Min cov50 | Min cov80 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| broad_pool | 288 | 288 | 3 | 3.0340 | 0.10203 | 0.4896 | 0.7743 | 5.2293 | 0.5104 | 0.7847 |
| stratified_prior | 288 | 288 | 3 | 2.9924 | 0.10083 | 0.4896 | 0.7986 | 5.1553 | 0.5174 | 0.8021 |

- stratified_prior - broad_pool: n=288, outcomes=288; FPTS CRPS Δ -0.04160 [-0.05073, +0.02716]; relative -1.37%

### final_validation

| Arm | Cases | Outcomes | Weeks | FPTS CRPS | Mean Brier | FPTS cov50 | FPTS cov80 | Min med MAE | Min cov50 | Min cov80 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| broad_pool | 262 | 262 | 9 | 3.3593 | 0.09623 | 0.4695 | 0.7405 | 6.5620 | 0.4275 | 0.7137 |
| stratified_prior | 262 | 262 | 9 | 3.3723 | 0.09695 | 0.4733 | 0.7328 | 6.6095 | 0.4198 | 0.7176 |

- stratified_prior - broad_pool: n=262, outcomes=262; FPTS CRPS Δ +0.01293 [-0.01417, +0.05038]; relative 0.39%
