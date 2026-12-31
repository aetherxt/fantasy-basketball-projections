# Prospective-2027 retrospective/diagnostic scorecard

**Retrospective/diagnostic only; `activationAllowed=false`.** Inspected Task 2 blocks are labelled development/diagnostic.

- Cases: 382 (177 authoritative played; 382 distinct outcomes; 3 ISO weeks)
- Arms: fixed_workload, constant_hazard, duration_hazard, ii2_robust_duration, retained_recent_workload, retained_hmm_current; control: fixed_workload
- Draw count: 320; bootstrap: 2,000 week-block replicates, seed 20261220

## Coverage (full eligible cohort)

| Arm | Cases | Auth played | Forecast available | Release-eligible | Issued | Fallback | Official zero | Diagnostic | Abstained | Error | Missing | Verified DNP | Pending | Missing outcome | Unverified |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fixed_workload | 382 | 177 | 100.00% | 0.00% | 0 | 0 | 0 | 382 | 0 | 0 | 0 | 32 | 0 | 0 | 173 |
| constant_hazard | 382 | 177 | 100.00% | 0.00% | 0 | 0 | 0 | 382 | 0 | 0 | 0 | 32 | 0 | 0 | 173 |
| duration_hazard | 382 | 177 | 100.00% | 0.00% | 0 | 0 | 0 | 382 | 0 | 0 | 0 | 32 | 0 | 0 | 173 |
| ii2_robust_duration | 382 | 177 | 100.00% | 0.00% | 0 | 0 | 0 | 382 | 0 | 0 | 0 | 32 | 0 | 0 | 173 |
| retained_recent_workload | 382 | 177 | 100.00% | 0.00% | 0 | 0 | 0 | 382 | 0 | 0 | 0 | 32 | 0 | 0 | 173 |
| retained_hmm_current | 382 | 177 | 100.00% | 0.00% | 0 | 0 | 0 | 382 | 0 | 0 | 0 | 32 | 0 | 0 | 173 |

## Matched performance on authoritative played outcomes

| Arm | Set | Cases | Outcomes | Weeks | FPTS CRPS | FPTS med MAE | FPTS cov50 | FPTS cov80 | FPTS w80 | Mean Brier | Min med MAE | Min cov50 | Min cov80 | Min w80 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fixed_workload | common | 177 | 177 | 3 | 2.4417 | 3.3708 | 0.5706 | 0.8983 | 14.2306 | 0.08918 | 4.7346 | 0.5706 | 0.8475 | 16.9616 |
| fixed_workload | standalone | 177 | 177 | 3 | 2.4417 | 3.3708 | 0.5706 | 0.8983 | 14.2306 | 0.08918 | 4.7346 | 0.5706 | 0.8475 | 16.9616 |
| constant_hazard | common | 177 | 177 | 3 | 2.5507 | 3.4996 | 0.6215 | 0.9040 | 15.0876 | 0.09362 | 4.8326 | 0.5989 | 0.8418 | 19.0006 |
| constant_hazard | standalone | 177 | 177 | 3 | 2.5507 | 3.4996 | 0.6215 | 0.9040 | 15.0876 | 0.09362 | 4.8326 | 0.5989 | 0.8418 | 19.0006 |
| duration_hazard | common | 177 | 177 | 3 | 2.5507 | 3.4996 | 0.6215 | 0.9040 | 15.0876 | 0.09362 | 4.8326 | 0.5989 | 0.8418 | 19.0006 |
| duration_hazard | standalone | 177 | 177 | 3 | 2.5507 | 3.4996 | 0.6215 | 0.9040 | 15.0876 | 0.09362 | 4.8326 | 0.5989 | 0.8418 | 19.0006 |
| ii2_robust_duration | common | 177 | 177 | 3 | 2.5812 | 3.5831 | 0.6045 | 0.9040 | 15.2269 | 0.09529 | 4.8160 | 0.6158 | 0.8588 | 19.5065 |
| ii2_robust_duration | standalone | 177 | 177 | 3 | 2.5812 | 3.5831 | 0.6045 | 0.9040 | 15.2269 | 0.09529 | 4.8160 | 0.6158 | 0.8588 | 19.5065 |
| retained_recent_workload | common | 177 | 177 | 3 | 2.4417 | 3.3708 | 0.5706 | 0.8927 | 14.2306 | 0.08926 | 4.7346 | 0.5706 | 0.8475 | 16.9616 |
| retained_recent_workload | standalone | 177 | 177 | 3 | 2.4417 | 3.3708 | 0.5706 | 0.8927 | 14.2306 | 0.08926 | 4.7346 | 0.5706 | 0.8475 | 16.9616 |
| retained_hmm_current | common | 177 | 177 | 3 | 2.4837 | 3.4805 | 0.5028 | 0.8136 | 12.5042 | 0.08773 | 4.7352 | 0.3390 | 0.6045 | 9.5010 |
| retained_hmm_current | standalone | 177 | 177 | 3 | 2.4837 | 3.4805 | 0.5028 | 0.8136 | 12.5042 | 0.08773 | 4.7352 | 0.3390 | 0.6045 | 9.5010 |

## Paired contrasts (left minus right; negative is better)

| Contrast | Cases | Outcomes | Weeks | FPTS CRPS Δ (95% week CI) | Relative CRPS % | Mean Brier Δ | Minutes MAE Δ |
|---|---:|---:|---:|---|---:|---:|---:|
| constant_hazard - fixed_workload | 177 | 177 | 3 | +0.10901 [+0.09585, +0.30649] | 4.46 | +0.00444 [+0.00237, +0.00471] | +0.09806 [+0.00939, +1.16667] |
| duration_hazard - fixed_workload | 177 | 177 | 3 | +0.10901 [+0.09585, +0.30649] | 4.46 | +0.00444 [+0.00237, +0.00471] | +0.09806 [+0.00939, +1.16667] |
| ii2_robust_duration - fixed_workload | 177 | 177 | 3 | +0.13952 [+0.13075, +0.45359] | 5.71 | +0.00611 [+0.00477, +0.00797] | +0.08149 [+0.03991, +1.50000] |
| retained_recent_workload - fixed_workload | 177 | 177 | 3 | +0.00000 [+0.00000, +0.00000] | 0.00 | +0.00007 [+0.00005, +0.00077] | +0.00000 [+0.00000, +0.00000] |
| retained_hmm_current - fixed_workload | 177 | 177 | 3 | +0.04195 [+0.02673, +0.35458] | 1.72 | -0.00145 [-0.00834, +0.00180] | +0.00067 [-0.28358, +0.95778] |

## By block

### diagnostic_repeat

| Arm | Cases | Outcomes | Weeks | FPTS CRPS | Mean Brier | FPTS cov50 | FPTS cov80 | Min med MAE | Min cov50 | Min cov80 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fixed_workload | 177 | 177 | 3 | 2.4417 | 0.08918 | 0.5706 | 0.8983 | 4.7346 | 0.5706 | 0.8475 |
| constant_hazard | 177 | 177 | 3 | 2.5507 | 0.09362 | 0.6215 | 0.9040 | 4.8326 | 0.5989 | 0.8418 |
| duration_hazard | 177 | 177 | 3 | 2.5507 | 0.09362 | 0.6215 | 0.9040 | 4.8326 | 0.5989 | 0.8418 |
| ii2_robust_duration | 177 | 177 | 3 | 2.5812 | 0.09529 | 0.6045 | 0.9040 | 4.8160 | 0.6158 | 0.8588 |
| retained_recent_workload | 177 | 177 | 3 | 2.4417 | 0.08926 | 0.5706 | 0.8927 | 4.7346 | 0.5706 | 0.8475 |
| retained_hmm_current | 177 | 177 | 3 | 2.4837 | 0.08773 | 0.5028 | 0.8136 | 4.7352 | 0.3390 | 0.6045 |

- constant_hazard - fixed_workload: n=177, outcomes=177; FPTS CRPS Δ +0.10901 [+0.09585, +0.30649]; relative 4.46%
- duration_hazard - fixed_workload: n=177, outcomes=177; FPTS CRPS Δ +0.10901 [+0.09585, +0.30649]; relative 4.46%
- ii2_robust_duration - fixed_workload: n=177, outcomes=177; FPTS CRPS Δ +0.13952 [+0.13075, +0.45359]; relative 5.71%
- retained_recent_workload - fixed_workload: n=177, outcomes=177; FPTS CRPS Δ +0.00000 [+0.00000, +0.00000]; relative 0.00%
- retained_hmm_current - fixed_workload: n=177, outcomes=177; FPTS CRPS Δ +0.04195 [+0.02673, +0.35458]; relative 1.72%
