# Part II task 6 — Boosted non-shooting count heads

**Report timestamp:** 2026-12-20T13:51:11Z (`20261220-135111`)
**Track copy:** `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-track-p2-t6-20261220-073300`
**Status:** Implemented, tested, exported and evaluated as experimental/inactive. No default forecast, API, service, migration, plan file, shared handoff file, frozen baseline, integration copy, other track, main copy or database was modified. No raw PBP data or large draw arrays are retained.

## 1. Scope and environment

Delivered the independent Part II task 6 non-shooting count heads (OREB, DREB,
AST, STL, BLK, TOV) with:

- Six separate exposure-weighted HistGradientBoosting Poisson rate heads using
  only pregame predictors, zero counts retained, and a role-pooled Gamma-Poisson
  prior fallback for completely zero targets / missing features / tuned
  fallback.
- Stat-specific Gamma-Poisson (NB2) dispersion selected on development folds
  from the task 5 candidate grid `{2, 5, 10, 25, 100, inf}` with role-history
  group estimates shrunk toward the pooled shape.
- Optional separately labelled verified-opportunity denominator heads
  (rebound chances, potential assists, opposing live-ball turnovers, opposing
  near-rim attempts) with per-minute fallback; realized target-game
  opportunities are never predictors or inference inputs.
- Shared sampled exposure minutes from the task 4 contract/fixtures across all
  heads, deterministic stat-specific draw streams, nonnegative integer draws,
  `reb = oreb + dreb`, aligned scenario IDs, and metadata for denominator,
  dispersion, coverage, fallback and provenance.
- Evaluation against training-only role-pooled Gamma-Poisson and historical
  count baselines on count CRPS/log score, bias, conditional expected count and
  separate P(1+)/P(2+) calibration for steals and blocks, with paired
  week-block and date block bootstrap.
- Compact model artifacts and deterministic fixture predictions for tasks 7/8.

Environment: pinned interpreter
`/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python`
(Python 3.14.10, NumPy 2.5.5, SciPy 1.18.1, scikit-learn 1.10.0, PyArrow 26.0.1)
with `OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2`.
All work was confined to the track copy and `/tmp/opencode/p2-t6-*` (removed
before completion).

## 2. Algorithm and settings

### 2.1 Feature and training rows

- Feature level `full`, 283 pregame columns, feature version
  `pit-ml-features-1`, column SHA-256
  `f611dd0990e71aca77ea0bc86e6b3c210278b19075e5d95e17d3ab60972113ef`.
- Training split from the frozen shared `full_prepared` dataset: 96,501 cases,
  32,167 outcomes, 79,947 played rows with `playedVerified=true`, positive
  minutes and valid canonical box score; training cutoff `2026-04-12`.
- 2025-26 rows carrying `coverage.status=fallback` but
  `usableForPlayedModeling=true` were retained for training, per the shared
  coverage addendum; no training refresh or database access occurred.
- Per stat target = observed count / actual positive minutes, sample weight =
  actual positive minutes × shared `caseWeight` (sum 1 per outcome). Zeros are
  included in both target and weight.
- HGB defaults: `loss="poisson"`, `learning_rate=0.05`, `max_iter=200`,
  `max_leaf_nodes=15`, `min_samples_leaf=80`, `l2_regularization=1.0`,
  `early_stopping=false`, `max_bins=255`, seed 20261220.

### 2.2 Role-pooled prior and opportunity heads

- `RolePooledGammaPoisson` prior: Gamma shape 3, prior exposure 180 minutes,
  role-shrunk mean rate per minute; used for zero target, missing case
  features, or per-stat development fallback.
- Optional opportunity heads are fitted only when verified training
  denominators exist for at least 8 played rows and positive events: Poisson
  HGB for events per verified opportunity exposure plus a Poisson HGB
  denominator-rate model (Gamma shape 25 denominator forecast times sampled
  minutes) or pregame opportunity feature scaling (`per100 × minutes / 48`).
  If no forecastable exposure exists, that stat falls back to per-minute.
  Outcomes are read only from training targets; the public case record and
  inference path never read target-game opportunity fields.
- The frozen real dataset has `opportunity_available=0` / no verified
  opportunity denominators, so all six real heads are per-minute and report
  `denominator=per_minute`, `opportunityAvailable=false`. Opportunity heads and
  denominator distributions are exercised and verified in offline tests.

### 2.3 Dispersion, streams and exposure contract

- NB2/Gamma-Poisson dispersion grid `{2, 5, 10, 25, 100, inf}`; group labels
  are `role:history` with four observed groups; group log-score profiles are
  shrunk toward pooled with weight 200 and minimum group weight 60. Selection
  uses the weighted exposure-mixture predictive count log score on development
  out-of-fold folds 5-6.
- Per-stat boosted-vs-role-pooled fallback uses the same development mixture
  count log score (lower negative log score / higher log score wins).
- Stat streams (explicit stat-distinct maps, never enumerated): candidate
  `STAT_STREAM_TAGS` = 601-606, role baseline `BASELINE_ROLE_STREAM_TAGS` =
  701-706, historical baseline `BASELINE_HIST_STREAM_TAGS` = 801-806,
  opportunity denominator `OPPORTUNITY_DENOM_STREAM_TAGS` = 901-906, and
  exposure stand-in stream tag 950. Adding/removing a head cannot change an
  unrelated head's draws (tested).
- Exposure: every case must use a validated exposure fixture or the explicit
  deterministic task 6 pregame-feature stand-in
  `generated_pregame_exposure_fallback` (source flag
  `generated_pregame_exposure_fallback_not_task4`, fallback flags true; it is
  **not** task 4 output). Explicit exposures are validated against case
  identity (`caseId`/`outcomeId`/`playerId`/`gameId`/`origin`) and draw count;
  a single fixture or `exposureByCaseId` mapping is supported. Evaluation
  refuses to mix an explicit exposure fixture with fallback unless explicitly
  allowed; the CLI does not allow mixing. Every forecast uses sampled exposure
  minutes, never realized target minutes. The task 4 adapter is the validated
  `exposureByCaseId` mapping path; task 4 was not yet available.

### 2.4 Outputs

- Owned fields OREB/DREB/AST/STL/BLK/TOV, plus `reb = oreb + dreb` computed
  once; all 16 canonical box-score fields are present in `boxScoreDraws`
  (non-owned fields are zero placeholders for standalone contract validation
  and must be replaced by task 7 shooting/donor logic). Aliases are resolved
  once; caller base fields cannot inject owned count/rebound aliases.
- Component output conforms to the shared exposure/component contract
  (`OUTPUT_KIND=rescoreable_box`, contract version `part2-task1-artifact-1`,
  `validate_candidate_interface`/`validate_candidate_output` pass), with
  `countMetadata` for denominator, dispersion, coverage, fallback, opportunity
  and provenance.

## 3. Tuning and final fit

Tuning used shared rolling folds 1-4 for HGB settings and folds 5-6 for
dispersion and fallback; reserved diagnostic was never used.

| Fold | Training played rows | Validation played rows |
| --- | ---: | ---: |
| 1 | 32,520 | 13,494 |
| 2 | 46,014 | 10,926 |
| 3 | 56,940 | 13,989 |
| 4 | 70,929 | 9,018 |
| 5 (dev) | 79,947 | 4,593 |
| 6 (dev) | 84,540 | 15,591 |

HGB grid results (mean negative validation count log score, lower better):

| max_leaf_nodes | min_samples_leaf | Mean negative log score | Selected |
| ---: | ---: | ---: | --- |
| 15 | 40 | 1.447972 | |
| 31 | 40 | 1.451974 | |
| 15 | 80 | **1.447609** | yes |
| 31 | 80 | 1.450882 | |

Development folds 5-6 fallback comparison (mixture count log score; higher is
better; all six selected `boosted_poisson`):

| Stat | Boosted | Role-pooled | Selected |
| --- | ---: | ---: | --- |
| oreb | 1.324918 | 1.495720 | boosted_poisson |
| dreb | 1.974556 | 2.132003 | boosted_poisson |
| ast | 1.802382 | 2.020979 | boosted_poisson |
| stl | 1.125538 | 1.144863 | boosted_poisson |
| blk | 0.807765 | 0.895509 | boosted_poisson |
| tov | 1.405497 | 1.469489 | boosted_poisson |

Dispersion grid selection (pooled shape and role-history group shapes;
`inf` = Poisson limit):

| Stat | Pooled | Group shapes | Log-score loss by shape (2 / 5 / 10 / 25 / 100 / inf) |
| --- | ---: | --- | --- |
| oreb | 5 | all 5 except zero-history 2 | 1.33735 / 1.32541 / 1.32605 / 1.32879 / 1.33117 / 1.33217 |
| dreb | 10 | all 10 except zero-history 5 | 2.03681 / 1.98380 / 1.97538 / 1.97716 / 1.98178 / 1.98417 |
| ast | 10 | established/developing 10, sparse 5, zero 2 | 1.84362 / 1.80832 / 1.80555 / 1.81027 / 1.81611 / 1.81887 |
| stl | 10 | established/developing 10, sparse/zero 5 | 1.13468 / 1.12606 / 1.12568 / 1.12653 / 1.12737 / 1.12772 |
| blk | 5 | all 5 | 0.81081 / 0.80777 / 0.80810 / 0.80887 / 0.80947 / 0.80971 |
| tov | 100 | developing inf, established 100, sparse 10, zero 5 | 1.44370 / 1.41485 / 1.40868 / 1.40691 / 1.40689 / 1.40705 |

Final fit on the training split only (96,501 cases, 79,947 played rows,
cutoff 2026-04-12): all six heads fitted (zero-target stats: none), per-stat
training count sums OREB 83,967; DREB 239,049; AST 197,346; STL 62,139; BLK
35,724; TOV 101,808; weighted count sums 27,989 / 79,683 / 65,782 / 20,713 /
11,908 / 33,936. Model artifact `model/` is 1.6 MB; arrays contain only HGB
tree internals and role-prior tables.

## 4. Evaluation protocol and coverage

Both evaluations used 320 exposure draws, exact exposure-mixture log score for
candidate and role-pooled baseline, empirical pmf (1e-6 floor) for the
historical baseline, empirical CRPS from identical draws for all three models,
analytic exposure-mixture P(1+)/P(2+) for candidate/role and empirical pmf for
historical, and 1,000 paired week-block/date bootstrap replicates with seed
20261220. Baselines were fitted on the training split only.

- **Development:** 25,047 split cases; 20,184 played rows (6,728 distinct
  outcomes); excluded 4,863 non-played cases, 0 missing outcomes, 0
  status-override cases; coverage status counts fallback 1,534 / usable
  18,650; `usableForPlayedModeling` false 408 / true 19,776. Development was
  used for settings/dispersion/fallback selection, so these results are
  **non-confirmatory**.
- **Reserved diagnostic:** 6,090 split cases; 5,121 played rows (1,707
  distinct outcomes); excluded 969 non-played cases, 0 missing outcomes, 0
  status-override cases; coverage fallback 98 / usable 5,023; usable false 26
  / true 5,095. This split is **diagnostic only, not an untouched holdout; no
  promotion claim**.
- All real-data exposures were the deterministic pregame-feature task 6
  stand-in (task 4 real exposure not available); source counts
  `generated_pregame_exposure_fallback` = 20,184 / 5,121. No optional
  opportunity denominators existed, so `opportunityUsedCount=0` and
  denominator `per_minute` for all rows.

### 4.1 Development metrics (non-confirmatory)

| Stat | N | Obs | Pred C/R/H | Bias C | CRPS C/R/H | Log C/R/H | ΔCRPS vs role 95% CI | ΔLog vs role 95% CI | ΔCRPS vs hist 95% CI | ΔLog vs hist 95% CI |
| --- | ---: | ---: | --- | ---: | --- | --- | --- | --- | --- | --- |
| oreb | 20184 | 1.0782 | 1.0702 / 1.0463 / 1.0639 | -0.0080 | 0.58492 / 0.68224 / 0.66578 | -1.32390 / -1.49374 / -1.42816 | -0.10869..-0.08522 | +0.14951..+0.18871 | -0.09101..-0.06989 | +0.09360..+0.11467 |
| dreb | 20184 | 2.8588 | 3.1386 / 2.9818 / 2.9717 | +0.2798 | 1.10670 / 1.25965 / 1.24248 | -1.97880 / -2.12713 / -2.07324 | -0.17063..-0.12988 | +0.13034..+0.16411 | -0.15322..-0.11293 | +0.07600..+0.10872 |
| ast | 20184 | 2.3753 | 2.5615 / 2.4639 / 2.4521 | +0.1862 | 0.97048 / 1.17310 / 1.13172 | -1.80119 / -2.01642 / -1.91776 | -0.21673..-0.18221 | +0.19981..+0.22822 | -0.17820..-0.13674 | +0.09544..+0.13359 |
| stl | 20184 | 0.7384 | 0.7738 / 0.7738 / 0.7746 | +0.0354 | 0.44860 / 0.45938 / 0.45886 | -1.12439 / -1.14367 / -1.14071 | -0.01363..-0.00841 | +0.01555..+0.02434 | -0.01380..-0.00768 | +0.01235..+0.02243 |
| blk | 20184 | 0.4398 | 0.4827 / 0.4467 / 0.4531 | +0.0429 | 0.29964 / 0.33420 / 0.33133 | -0.80934 / -0.89456 / -0.87542 | -0.03999..-0.02920 | +0.07531..+0.09630 | -0.03744..-0.02629 | +0.05732..+0.07568 |
| tov | 20184 | 1.2933 | 1.3103 / 1.2632 / 1.2522 | +0.0170 | 0.61442 / 0.66439 / 0.66181 | -1.40230 / -1.46801 / -1.45907 | -0.05338..-0.04692 | +0.06153..+0.07026 | -0.05096..-0.04398 | +0.05263..+0.06206 |

Aggregate across six stats (development): mean CRPS candidate 0.670793 vs
role-pooled 0.762159 vs historical 0.748662; mean log score candidate
-1.406654 vs role-pooled -1.523921 vs historical -1.482395. Candidate is lower
CRPS and higher log score on 6/6 stats vs each baseline. Steals/blocks P(1+)
and P(2+) calibration:

| Stat | P1+ obs/pred/bias | P1+ Brier | P2+ obs/pred/bias | P2+ Brier |
| --- | --- | ---: | --- | ---: |
| stl | 0.475 / 0.490 / +0.0152 | 0.2309 | 0.180 / 0.190 / +0.0103 | 0.1386 |
| blk | 0.308 / 0.323 / +0.0147 | 0.1878 | 0.092 / 0.102 / +0.0097 | 0.0743 |

### 4.2 Reserved diagnostic metrics (diagnostic only; no claim)

| Stat | N | Obs | Pred C/R/H | Bias C | CRPS C/R/H | Log C/R/H | ΔCRPS vs role 95% CI | ΔLog vs role 95% CI | ΔCRPS vs hist 95% CI | ΔLog vs hist 95% CI |
| --- | ---: | ---: | --- | ---: | --- | --- | --- | --- | --- | --- |
| oreb | 5121 | 1.0674 | 1.0628 / 1.0503 / 1.0681 | -0.0046 | 0.57574 / 0.68575 / 0.67087 | -1.29451 / -1.48733 / -1.41103 | -0.11351..-0.10725 | +0.15435..+0.21551 | -0.10195..-0.08707 | +0.10724..+0.12707 |
| dreb | 5121 | 2.8916 | 3.0328 / 2.9942 / 2.9831 | +0.1412 | 1.07663 / 1.25059 / 1.23247 | -1.96538 / -2.11625 / -2.07102 | -0.18592..-0.16365 | +0.14952..+0.15188 | -0.17550..-0.14063 | +0.09170..+0.11364 |
| ast | 5121 | 2.4071 | 2.5285 / 2.4747 / 2.4508 | +0.1214 | 0.93383 / 1.15379 / 1.11186 | -1.76805 / -1.99654 / -1.89853 | -0.24554..-0.20148 | +0.20063..+0.25095 | -0.20049..-0.15762 | +0.11849..+0.14611 |
| stl | 5121 | 0.7516 | 0.7710 / 0.7768 / 0.7784 | +0.0194 | 0.45572 / 0.46220 / 0.46189 | -1.13742 / -1.15064 / -1.14629 | -0.01083..-0.00077 | +0.00527..+0.02128 | -0.01118..-0.00074 | +0.00082..+0.01499 |
| blk | 5121 | 0.4528 | 0.4578 / 0.4486 / 0.4542 | +0.0050 | 0.30720 / 0.33228 / 0.33173 | -0.83109 / -0.89567 / -0.88694 | -0.02904..-0.01254 | +0.05864..+0.07227 | -0.02804..-0.00734 | +0.04332..+0.06185 |
| tov | 5121 | 1.3204 | 1.2752 / 1.2676 / 1.2556 | -0.0453 | 0.60533 / 0.64982 / 0.65013 | -1.40053 / -1.45909 / -1.45787 | -0.05160..-0.03631 | +0.04810..+0.06617 | -0.05257..-0.03638 | +0.04284..+0.07218 |

Aggregate across six stats (reserved diagnostic): mean CRPS candidate
0.659074 vs role-pooled 0.755740 vs historical 0.743160; mean log score
candidate -1.399499 vs role-pooled -1.517586 vs historical -1.478613.
Candidate is lower CRPS and higher log score on 6/6 stats vs each baseline.
Steals/blocks calibration:

| Stat | P1+ obs/pred/bias | P1+ Brier | P2+ obs/pred/bias | P2+ Brier |
| --- | --- | ---: | --- | ---: |
| stl | 0.483 / 0.491 / +0.0080 | 0.2316 | 0.185 / 0.189 / +0.0041 | 0.1437 |
| blk | 0.325 / 0.314 / -0.0110 | 0.1958 | 0.091 / 0.095 / +0.0040 | 0.0752 |

Calibration details (all stats): development intercepts 0.018-0.177 and
slopes 0.815-0.963; reserved intercepts -0.191 to +0.105 and slopes
0.763-1.030. Conditional expected-count tables (5 quantile bins and 5 fixed
mean bins) and full P1+/P2+ reliability bins are in each evaluation JSON.
Subgroup results (role, history, lead, coverage status, usable flag) are also
in the JSONs: candidate beats the role baseline on CRPS and log score in every
non-empty subgroup in both splits (6/6 stats for established/developing and
all lead bands); in the small `zero_history` / `unknown_zero_history` cohort
(408 dev rows, 26 reserved) candidate beats role on 4/6 stats, log score beats
historical on 6/6 but CRPS is +0.00118 worse than historical in development
(-0.04996 mean CRPS better in diagnostic); `sparse_1_4` is 5/6 vs role in development
and 4/6 in diagnostic. No post-hoc recalibration was applied.

Bootstrap note: all 6/6 week-block 95% bootstrap intervals exclude zero in
both splits against both baselines for both CRPS and log score. In the
secondary date-block bootstrap on reserved diagnostic, three steals intervals
(CRPS vs role, CRPS and log score vs historical) cross zero slightly; report
this uncertainty honestly. Candidate positive bias for DREB/AST in development
is also reported rather than hidden.

## 5. Audit evidence

All audits were exercised by 24 new offline tests in
`fantasy_projections/test_ml_counts.py` (all passing) and by fixture outputs:

| Audit | Evidence |
| --- | --- |
| Zero count / zero target | Completely zero target stat switches to `role_pooled_prior`, metadata fallback reason `zero_training_target_role_pooled_prior`, positive bounded prior counts (test). |
| Very low mean / near-zero exposure | NB2/Poisson utilities and gamma-Poisson draws with means `0`, `1e-12`, negative/NaN/Inf guards; 1e-6-minute exposure yields nonnegative integer zeros (tests). |
| All-zero history / thin rookie or new-team cohort | Missing/zero minute history uses deterministic exposure minimum and unseen role/history falls back to pooled prior with valid contract output; role-pooled prior positive for sparse roles (tests). |
| Missing opportunity data | Real dataset has no verified denominators; per-minute denominator and `opportunityUsed=false`, `opportunityAvailable=false`, valid contract output (eval coverage + tests). |
| Verified opportunity denominators | Synthetic verified rebound chances/potential assists/opposing live-ball turnovers/near-rim attempts fit separate opportunity heads; exposure-mixture denominator distribution and fallback to pregame feature per100 scaling or per-minute are tested. |
| Exposure cap and overtime | Optional exposure fixture with 47.5 regulation + 5 OT = 52.5 minutes validated; generated stand-in clamps regulation to 48 minutes and adds bounded OT, all flagged fallback. |
| Very large counts | Synthetic 10-185 count targets and 1e18 conditional mean guard remain nonnegative int64 within capped mean; no overflow; artifact predictions bounded. |
| Target-game opportunity changes | Adding/changing `opportunityExposure`/box score on the public case or evaluation outcome leaves identical draws; opportunity fields never enter feature matrix (test). |
| Identical seeds / deterministic streams | Repeated identical case/rebalance seed snapshots reproduce every stat draw; different seeds change draws; removing AST head leaves all unrelated heads bit-identical; explicit distinct stream tags per stat/baseline/denominator. |
| No subtraction/recombination of rebounds | Owned heads are exactly six counts; no `reb`/`trb` head; `reb` equals `oreb+dreb` once; base fields containing count/reb aliases rejected; aliases resolved once (`tpm` -> `fg3m`). |
| Alternative exposures not mixed | Identity-mismatched exposure raises; duplicate case exposures rejected; single explicit fixture refuses uncovered cases; explicit fixture used only for matching case; evaluation generated fallback path labeled. |
| Every forecast uses generated minutes | Changing realized/actual target minutes in the case does not change output; output minutes match exposure fixture/stand-in; fixture 900003 uses shared exposure fixture, other 14 fixture cases use generated stand-in with explicit flags. |
| Official Doubtful/Out zero | Fixture case `2027-01-14T12:00:00+00:00|2027-01-15|900005|0022700104` is flagged `statusOverrideHandledBySharedReplayAdapter`; shared replay `_override_output` is unchanged and covered by baseline tests; count component predicts conditional played counts only. |
| Contract/artifact roundtrip/tamper | Shared `validate_candidate_interface`, `fit_candidate_shared`, `validate_exposure_fixture`, `validate_candidate_output`, `validate_component_output` pass; artifact save/load reproduces draws; payload tamper rejected; strict JSON validation passes. |
| Batch vs production draws | Vectorized evaluation batch path produces bit-identical draws/means to production per-case path for candidate, role baseline and historical baseline (tests). |

Fixture component validation: 15/15 cases valid (`hasBoxScoreDraws=true`,
`rescored=false`), all 16 box fields present, `reb=oreb+dreb`, shared
exposure case only `2027-01-13T12:00:00+00:00|2027-01-14|900003|0022700103`.
Fixture predictions rerun byte-identically (SHA-256
`0b5a7a2de2de3e5ea39e747ab409219bb89a172d705a6f2fdc2ff255142dc9ff`).

## 6. Commands and results

All commands below were run from the track copy with the pinned interpreter
and thread caps (`OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2`).

```bash
# Pinned interpreter
PY=/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python
DATASET=/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-p2-shared-20261220-073300/dataset/full_prepared

# Targeted tests
$PY -m unittest fantasy_projections.test_ml_counts -v
# -> Ran 24 tests ... OK

# Tuning (folds 1-4 HGB; folds 5-6 dispersion/fallback)
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
PYTHONPATH=. $PY -m fantasy_projections ml tune-counts \
  --input "$DATASET" \
  --output implementation/part-2-task-6-count-heads-artifacts/tuning.json \
  --feature-level full --scoring primary --seed 20261220 \
  --tuning-folds 1,2,3,4 --dev-folds 5,6 --dev-exposure-samples 32 --progress

# Final fit on training split only
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
PYTHONPATH=. $PY -m fantasy_projections ml fit-counts \
  --input "$DATASET" \
  --artifact-dir implementation/part-2-task-6-count-heads-artifacts/model \
  --tuning implementation/part-2-task-6-count-heads-artifacts/tuning.json \
  --output implementation/part-2-task-6-count-heads-artifacts/fit_summary.json \
  --feature-level full --scoring primary --seed 20261220 --progress

# Evaluations (training-only baselines inside driver)
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
PYTHONPATH=. $PY -m fantasy_projections ml evaluate-counts \
  --input "$DATASET" --model-artifact implementation/part-2-task-6-count-heads-artifacts/model \
  --split development --training-split training --scoring primary \
  --draw-count 320 --bootstrap-replicates 1000 \
  --output implementation/part-2-task-6-count-heads-artifacts/evaluation_development.json --progress

OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
PYTHONPATH=. $PY -m fantasy_projections ml evaluate-counts \
  --input "$DATASET" --model-artifact implementation/part-2-task-6-count-heads-artifacts/model \
  --split reserved_diagnostic --training-split training --scoring primary \
  --draw-count 320 --bootstrap-replicates 1000 \
  --output implementation/part-2-task-6-count-heads-artifacts/evaluation_reserved_diagnostic.json --progress

# Deterministic fixture predictions (15 fixture_primary cases, shared exposure fixture)
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
PYTHONPATH=. $PY -m fantasy_projections ml predict-counts-fixture \
  --input fantasy_projections/fixtures/part2_task1/datasets/fixture_primary \
  --model-artifact implementation/part-2-task-6-count-heads-artifacts/model \
  --exposure fantasy_projections/fixtures/part2_task1/exposure_fixture.json \
  --draw-count 320 --scoring primary \
  --output implementation/part-2-task-6-count-heads-artifacts/fixture_predictions.json \
  --summary-output implementation/part-2-task-6-count-heads-artifacts/fixture_summary.json

# Full suite (324 baseline + 24 new = 348 tests)
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
$PY -m unittest \
  fantasy_projections.test_projections fantasy_projections.test_form \
  fantasy_projections.test_replay_origin fantasy_projections.test_thresholds \
  fantasy_projections.test_advanced_stats fantasy_projections.test_lead_calibration \
  fantasy_projections.test_form_replay fantasy_projections.test_ml_features \
  fantasy_projections.test_ml_replay fantasy_projections.test_ml_counts
# -> Ran 348 tests in 28.493s ... OK

# Compile, strict JSON validation (parse_constant rejects NaN/Infinity), DB hash check
$PY -m py_compile fantasy_projections/ml_counts.py \
  fantasy_projections/test_ml_counts.py fantasy_projections/__main__.py
# -> PY_COMPILE_OK
sha256sum data/player-projections.sqlite3
# -> 773fa1f4f08cc8210842f5dff3a146994655d67ce6ea27f05dbd2e26f06bcfde
```

All 8 artifact JSON files passed strict validation (no `NaN`/`Infinity`
tokens); `model/arrays.npz` has 6 stat model arrays totaling 3,892,560 bytes,
no raw rows. `ml_features.py` and `ml_replay.py` hashes match the shared
handoff copies (`55189f...` and `c1209b...` respectively). Temporary
`/tmp/opencode/p2-t6-probe` scratch was removed.

## 7. Artifacts and hashes

Artifacts live under
`implementation/part-2-task-6-count-heads-artifacts/` (4.1 MB total; README
there documents handoff usage):

| Path | SHA-256 |
| --- | --- |
| `tuning.json` | `cc156a0acf5b360ac98e093e29f89b5fef06d4e97bb64b83c4d2726a2f3a0679` |
| `fit_summary.json` | `20f5a24562aea7ccaccbba96dbe48f6cdc6cce5e27e92a4ad0ac5f3fe649e3b0` |
| `model/artifact_manifest.json` | `1e1636109689b7bfb3db7c5117446471d8b5567467f20b954d5b24f2cbdcc2a6` |
| `model/payload.json` | `f0f07bd735ea4089a0a9babc749cee125b04d4f6b133c325207bf05c1810a7ce` |
| `model/arrays.npz` | `8915010d501c94f1312ef4cf37f14427d32df665cb8b546f366b38838f189a22` |
| `evaluation_development.json` | `5c6d1f9886557ac6b69c4ea3a00d0a894b2bd83a38c57929c7c2e259832f7ac8` |
| `evaluation_reserved_diagnostic.json` | `773a0e5e63110dd994e6cb08ae2a58577d56cb69d6700ee14726aec97516478a` |
| `fixture_predictions.json` | `0b5a7a2de2de3e5ea39e747ab409219bb89a172d705a6f2fdc2ff255142dc9ff` |
| `fixture_summary.json` | `54954a9c7c330955a3089f5e660d5af6c5e04cabbcdc224fe05edf4f2627aef4` |

Model manifest `manifestSha256`: `5ad644e32910fe5fe5bb851ab637f72a4fd213cceacda9344b848efcdc0740a2`;
fixture payload hash `casesPayloadSha256`:
`b6b6718fe1fb64b7f6502b7fa40460e44748a8b9d7ab690da7d51bbc1aaea8ad`.
Load via `CountHeadModel.load_artifact(path, read_only=True)`.

## 8. Integration handoff

### New/changed files

- **New:** `fantasy_projections/ml_counts.py` (4,292 lines; SHA-256
  `28456d70a890fa1c373dbd83498604db8f1921ece6e8e51c102d91c1b429d0aa`) —
  self-contained task 6 implementation, independent of task 5, using shared
  `ml_features`/`ml_replay`/`model` without modifying them.
- **New:** `fantasy_projections/test_ml_counts.py` (1,471 lines; SHA-256
  `922d921c0cb447ecc6a0d2bcedb947762e966e73ac0666c743fcc589fe7dbd7f`) —
  24 offline audit/contract/CLI tests.
- **Modified (additive only):** `fantasy_projections/__main__.py` — added four
  `ml` subparsers (`tune-counts`, `fit-counts`, `evaluate-counts`,
  `predict-counts-fixture`) and dispatch to `ml_counts.cli_command` for those
  actions, leaving all existing commands/default behavior and the existing
  `ml_replay.cli_command` path unchanged. Exact diff is 89 lines against the
  shared `code/__main__.py` (shown in the track copy diff record; flags:
  `--input`, `--output`, `--feature-level`, `--scoring`, `--seed`,
  `--tuning-folds`, `--dev-folds`, `--dev-exposure-samples`, `--hgb-grid`,
  `--max-iter`, `--max-leaf-nodes`, `--min-samples-leaf`, `--artifact-dir`,
  `--training-split`, `--tuning`, `--model-artifact`, `--split`,
  `--draw-count`, `--bootstrap-replicates`, `--exposure`,
  `--summary-output`, `--progress`).
- **Artifacts/report:** `implementation/part-2-task-6-count-heads-artifacts/`
  (including `README.md`) and this report.
- **Shared patches required:** none. `ml_features.py` and `ml_replay.py` are
  byte-identical to the shared handoff copies. Shared exposure regressions
  with task 4 should validate `validate_exposure_for_case` identity and
  `exposureByCaseId` mapping once the real task 4 output arrives.

### For tasks 7/8

- Use `CountHeadModel.load_artifact(...)` and either `predict(case, draw_count,
  seed, metadata={"exposure": fixture})` or `predict_counts(case, exposure,
  seed)`. Pass task 4 samples as an explicit validated fixture/mapping; never
  mix alternative exposure fixtures or substitute fallback silently.
- `fixture_predictions.json` contains full 15-case `boxScoreDraws` for
  component-level development; non-count fields are zero placeholders and must
  be filled by task 7 donor shooting/discipline logic while preserving
  `reb = oreb + dreb` and the official status-zero override outside the
  played-game simulator (case 900005 origin 2027-01-14 is flagged).
- No fouls/technical/flagrant modeling was added; those remain task 7 donor
  logic. No shooting-specific code or independent minutes sampler was added.
- Re-evaluate with task 4's real exposure output before any confirmatory or
  integration claim; the current real-data evaluations use the explicitly
  flagged pregame exposure stand-in.

## 9. Blockers and remaining work

1. **Task 4 real exposure head integration pending:** task 4 was not yet
   available in this track; fixture validation used the shared exposure
   fixture, and real-split evaluation/fixture fallback used the deterministic
   task 6 pregame exposure stand-in flagged
   `generated_pregame_exposure_fallback_not_task4`. The adapter is ready
   (`normalize_exposure_source`, `validate_exposure_for_case`,
   `exposureByCaseId`), but final evaluation with task 4 minutes is required.
2. **Opportunity denominators absent in the frozen real dataset:** all
   optional opportunity features/denominators are unavailable
   (`opportunity_available=0`); real heads therefore use per-minute fallback
   and report `opportunityUsed=0`. Opportunity-head code paths are validated
   only on synthetic verified denominators and will activate if future
   point-in-time denominators are supplied.
3. **Coverage/claim caveats:** 2025-26 training rows are retained despite
   `coverage.status=fallback` because `usableForPlayedModeling=true`; canonical
   scoring weights have `strictPointInTime=false` fallback. Development was
   used for selection (non-confirmatory) and reserved diagnostic is not an
   untouched holdout (diagnostic only, no claim). Head accuracy is necessary
   evidence only; tasks 7/8 decide full-game effect and no production default
   was activated.
4. **Observed limitations to monitor:** small positive DREB/AST bias in
   development and mixed historical-baseline CRPS in the tiny zero-history
   subgroup; steals shows slight date-block bootstrap uncertainty in the
   diagnostic split. No post-hoc recalibration was applied.
