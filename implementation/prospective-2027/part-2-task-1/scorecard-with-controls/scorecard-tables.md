# Prospective-2027 retrospective/diagnostic scorecard

**Retrospective/diagnostic only; `activationAllowed=false`.** Inspected Task 2 blocks are labelled development/diagnostic.

- Cases: 1,500 (550 authoritative played; 1,500 distinct outcomes; 11 ISO weeks)
- Arms: broad_pool, stratified_prior, online_update, pooled_fixed, recent_workload; control: broad_pool
- Draw count: 320; bootstrap: 2,000 week-block replicates, seed 20261220

## Coverage (full eligible cohort)

| Arm | Cases | Auth played | Forecast available | Release-eligible | Issued | Fallback | Official zero | Diagnostic | Abstained | Error | Missing | Verified DNP | Pending | Missing outcome | Unverified |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| broad_pool | 1,500 | 550 | 100.00% | 0.00% | 0 | 0 | 0 | 1,500 | 0 | 0 | 0 | 415 | 0 | 0 | 535 |
| stratified_prior | 1,500 | 550 | 100.00% | 0.00% | 0 | 0 | 0 | 1,500 | 0 | 0 | 0 | 415 | 0 | 0 | 535 |
| online_update | 1,500 | 550 | 100.00% | 0.00% | 0 | 0 | 0 | 1,500 | 0 | 0 | 0 | 415 | 0 | 0 | 535 |
| pooled_fixed | 1,500 | 550 | 100.00% | 0.00% | 0 | 0 | 0 | 1,500 | 0 | 0 | 0 | 415 | 0 | 0 | 535 |
| recent_workload | 1,500 | 550 | 100.00% | 0.00% | 0 | 0 | 0 | 1,500 | 0 | 0 | 0 | 415 | 0 | 0 | 535 |

## Matched performance on authoritative played outcomes

| Arm | Set | Cases | Outcomes | Weeks | FPTS CRPS | FPTS med MAE | FPTS cov50 | FPTS cov80 | FPTS w80 | Mean Brier | Min med MAE | Min cov50 | Min cov80 | Min w80 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| broad_pool | common | 550 | 550 | 11 | 3.1890 | 4.5261 | 0.4800 | 0.7582 | 14.5849 | 0.09927 | 5.8642 | 0.4709 | 0.7509 | 17.6515 |
| broad_pool | standalone | 550 | 550 | 11 | 3.1890 | 4.5261 | 0.4800 | 0.7582 | 14.5849 | 0.09927 | 5.8642 | 0.4709 | 0.7509 | 17.6515 |
| stratified_prior | common | 550 | 550 | 11 | 3.1733 | 4.5105 | 0.4818 | 0.7673 | 14.4843 | 0.09898 | 5.8480 | 0.4709 | 0.7618 | 17.6364 |
| stratified_prior | standalone | 550 | 550 | 11 | 3.1733 | 4.5105 | 0.4818 | 0.7673 | 14.4843 | 0.09898 | 5.8480 | 0.4709 | 0.7618 | 17.6364 |
| online_update | common | 550 | 550 | 11 | 3.1890 | 4.5261 | 0.4745 | 0.7582 | 14.5849 | 0.09923 | 5.8642 | 0.4709 | 0.7509 | 17.6515 |
| online_update | standalone | 550 | 550 | 11 | 3.1890 | 4.5261 | 0.4745 | 0.7582 | 14.5849 | 0.09923 | 5.8642 | 0.4709 | 0.7509 | 17.6515 |
| pooled_fixed | common | 550 | 550 | 11 | 3.9884 | 5.6697 | 0.4291 | 0.7200 | 17.7811 | 0.12791 | 6.8834 | 0.4091 | 0.7164 | 18.8130 |
| pooled_fixed | standalone | 550 | 550 | 11 | 3.9884 | 5.6697 | 0.4291 | 0.7200 | 17.7811 | 0.12791 | 6.8834 | 0.4091 | 0.7164 | 18.8130 |
| recent_workload | common | 550 | 550 | 11 | 3.0345 | 4.2942 | 0.4636 | 0.7727 | 14.0504 | 0.09224 | 5.6687 | 0.5164 | 0.7727 | 17.6856 |
| recent_workload | standalone | 550 | 550 | 11 | 3.0345 | 4.2942 | 0.4636 | 0.7727 | 14.0504 | 0.09224 | 5.6687 | 0.5164 | 0.7727 | 17.6856 |

## Paired contrasts (left minus right; negative is better)

| Contrast | Cases | Outcomes | Weeks | FPTS CRPS Δ (95% week CI) | Relative CRPS % | Mean Brier Δ | Minutes MAE Δ |
|---|---:|---:|---:|---|---:|---:|---:|
| stratified_prior - broad_pool | 550 | 550 | 11 | -0.01562 [-0.03673, +0.02977] | -0.49 | -0.00028 [-0.00102, +0.00147] | -0.01612 [-0.07277, +0.08425] |
| pooled_fixed - broad_pool | 550 | 550 | 11 | +0.79947 [+0.35759, +1.58583] | 25.07 | +0.02865 [+0.01325, +0.05701] | +1.01923 [+0.60064, +1.81123] |
| recent_workload - broad_pool | 550 | 550 | 11 | -0.15443 [-0.42959, -0.04132] | -4.84 | -0.00703 [-0.01983, -0.00190] | -0.19544 [-0.34087, -0.04377] |
| online_update - broad_pool | 550 | 550 | 11 | +0.00000 [-0.00000, +0.00000] | 0.00 | -0.00003 [-0.00011, +0.00005] | +0.00000 [+0.00000, +0.00000] |

## By block

### diagnostic_repeat

| Arm | Cases | Outcomes | Weeks | FPTS CRPS | Mean Brier | FPTS cov50 | FPTS cov80 | Min med MAE | Min cov50 | Min cov80 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| broad_pool | 288 | 288 | 3 | 3.0340 | 0.10203 | 0.4896 | 0.7743 | 5.2293 | 0.5104 | 0.7847 |
| stratified_prior | 288 | 288 | 3 | 2.9924 | 0.10083 | 0.4896 | 0.7986 | 5.1553 | 0.5174 | 0.8021 |
| online_update | 288 | 288 | 3 | 3.0340 | 0.10194 | 0.4792 | 0.7743 | 5.2293 | 0.5104 | 0.7847 |
| pooled_fixed | 288 | 288 | 3 | 3.2802 | 0.11212 | 0.4583 | 0.7708 | 5.6749 | 0.4653 | 0.7812 |
| recent_workload | 288 | 288 | 3 | 3.0009 | 0.10064 | 0.4549 | 0.7986 | 5.0549 | 0.5625 | 0.8125 |

- stratified_prior - broad_pool: n=288, outcomes=288; FPTS CRPS Δ -0.04160 [-0.05073, +0.02716]; relative -1.37%
- pooled_fixed - broad_pool: n=288, outcomes=288; FPTS CRPS Δ +0.24617 [-0.19722, +0.30874]; relative 8.11%
- recent_workload - broad_pool: n=288, outcomes=288; FPTS CRPS Δ -0.03305 [-0.07175, -0.01226]; relative -1.09%
- online_update - broad_pool: n=288, outcomes=288; FPTS CRPS Δ +0.00000 [+0.00000, +0.00000]; relative 0.00%

### final_validation

| Arm | Cases | Outcomes | Weeks | FPTS CRPS | Mean Brier | FPTS cov50 | FPTS cov80 | Min med MAE | Min cov50 | Min cov80 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| broad_pool | 262 | 262 | 9 | 3.3593 | 0.09623 | 0.4695 | 0.7405 | 6.5620 | 0.4275 | 0.7137 |
| stratified_prior | 262 | 262 | 9 | 3.3723 | 0.09695 | 0.4733 | 0.7328 | 6.6095 | 0.4198 | 0.7176 |
| online_update | 262 | 262 | 9 | 3.3593 | 0.09626 | 0.4695 | 0.7405 | 6.5620 | 0.4275 | 0.7137 |
| pooled_fixed | 262 | 262 | 9 | 4.7670 | 0.14527 | 0.3969 | 0.6641 | 8.2117 | 0.3473 | 0.6450 |
| recent_workload | 262 | 262 | 9 | 3.0715 | 0.08300 | 0.4733 | 0.7443 | 6.3434 | 0.4656 | 0.7290 |

- stratified_prior - broad_pool: n=262, outcomes=262; FPTS CRPS Δ +0.01293 [-0.01417, +0.05038]; relative 0.39%
- pooled_fixed - broad_pool: n=262, outcomes=262; FPTS CRPS Δ +1.40768 [+0.66416, +1.97651]; relative 41.90%
- recent_workload - broad_pool: n=262, outcomes=262; FPTS CRPS Δ -0.28786 [-0.64244, -0.05689]; relative -8.57%
- online_update - broad_pool: n=262, outcomes=262; FPTS CRPS Δ +0.00000 [-0.00000, +0.00000]; relative 0.00%
