# Part II task 4 — boosted minutes distribution head

- **Report UTC timestamp:** `2026-12-20T15:17:43Z` (`20261220-151743`)
- **Plan entry:** [Next improvements — Part II task 4](../plan/next-model-improvements-legacy.md#4-boosted-minutes-distribution-head)
- **Track copy:** `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-track-p2-t4-20261220-073300`
- **Shared read-only handoff:** `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-p2-shared-20261220-073300`
- **Frozen shared predeclaration:** `predeclaration/part-2-task-1-shared-feature-replay-predeclaration-20261220-090328.json` (SHA-256 `36b2f48646a7d747ab3252c66d40ad7082d69005849086870d3996d51831e177`) and `contract/` manifest from the shared handoff.
- **Status:** completed experimental implementation, tuning, fit, development replay, deterministic exposure fixtures and audit-case verification for Part II task 4. Candidate `boosted_minutes_distribution_head` / `part2-task4-minutes-1` is **experimental and inactive**; default forecast selection and all released behavior are unchanged. The plan file was not edited and task 4 was not marked complete (integration owner owns plan status). Main, shared handoff, frozen baselines, integration copy, other tracks, parent shared inputs and the track database were not modified.
- **Track database:** `data/player-projections.sqlite3` — SHA-256 `773fa1f4f08cc8210842f5dff3a146994655d67ce6ea27f05dbd2e26f06bcfde`, `77225984` bytes, verified unchanged after all runs. Read-only queries only; no refresh, migration or write.

## Outcome

Part II task 4 delivers an owned, reusable play-conditioned regulation-minute quantile head in `fantasy_projections/ml_minutes.py`, its tests in `fantasy_projections/test_ml_minutes.py`, additive experimental `ml minutes-*` CLI wiring in the track copy's `fantasy_projections/__main__.py` (provided as an explicit shared-file patch), compact fitted artifacts, deterministic shared exposure fixtures for tasks 5–6, and full development-replay/strata/paired-bootstrap evidence.

Key results:

- Target extraction reconciled `34914 / 35084` played appearances (`99.5155%`) as verified regulation minutes; `170` fallback rows are explicitly marked; `42546` total appearance rows and `7462` non-played appearances are never zero-filled as played statistics.
- Tuning selected the initial HGB settings `(max_leaf_nodes=15, min_samples_leaf=40)` with equal-fold weighted pinball loss `1.8036130216051058` (`byRows 1.7825407143373913`) over `79911` rows / `26637` verified outcomes.
- The development replay (320 draws, 1000 bootstrap replicates, seed `20261220`) evaluated `20184` played cases / `6728` distinct outcomes with zero candidate exposure fallbacks and zero status-override cases. Overall whole-game metrics: CRPS `3.9045`, median MAE `5.5038`, mean MAE `5.5683`, pinball50 `3.7761`, 80% coverage `0.7858` (width `17.5715`), lower/upper tail coverage `0.9244` / `0.9408`, P(minutes≥25) `0.4357`, P(minutes≥30) `0.2372`. Overall regulation metrics (19779 cases): CRPS `3.8365`, median MAE `5.4134`, pinball50 `3.7264`, 80% coverage `0.7925`.
- Candidate whole-game CRPS improves over all three paired comparators (`baseline_role_state 4.5526`, `current_minutes_donor 4.2905`, `role_average_regression 4.0401`), with paired week-block and date-block 95% CRPS-difference intervals below zero for all three.
- The fixture package exports 20 validated deterministic exposures (`shared-exposure-1`, 320 draws each), including unfitted/whole-game/all-missing-feature fallbacks, a documented 18-minute cap, multi-overtime, and 48-regulation-minute hard scenarios. `audit.json` passes all 13 audit scenarios on a real base case and the post-hoc appearance audit context.
- Tests: targeted `17/17` pass (`12.455s`); full explicit-module suite `341` tests pass (`31.203s`) using the pinned shared ML interpreter.

This is development evidence only. No untouched/reserved holdout confirmation has been run; `reserved_diagnostic` is explicitly rejected by `minutes-replay`. Task 7 must evaluate downstream coherent fantasy outcomes and task 8 owns the paired predictive gate before any activation decision.

## Scope, frozen contract and environment

- **Frozen data source:** shared `dataset/full_prepared` prepared from the pinned track baseline snapshot; canonical primary scoring `37f110a6426b573b` with `scoringSource=canonical_primary_weights_non_strict_fallback` and scoring weights `strictPointInTime=false` fallback. Optional Part I tables remain empty; `role_events=0`, `future_injuries=[]`, no target-game actual starter/margin/minutes, box score, later injury or outcome is accepted at prediction/origin.
- **Frozen splits:** training `2025-10-21..2026-09-30` (`trainingCutoff=2026-09-30`), development `2026-10-01..2026-11-30` used for the reported replay, reserved diagnostic `2026-12-01..2026-12-15` is NOT an untouched holdout and is rejected by the task-4 replay CLI. No tuning used development or reserved outcomes.
- **Coverage policy:** shared case coverage rows with `usableForPlayedModeling=true` remain usable; shared `caseCoverageStatus=fallback` labels are preserved as a stratum. Candidate exposure fallback is separate and was `0` in this development replay. The two pinned thresholds are 25 and 30 minutes (`thresholds=[25.0, 30.0]`).
- **Pinned interpreter:** `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python` — Python `3.14.10`, NumPy `2.5.5`, SciPy `1.18.1`, scikit-learn `1.10.0`, PyArrow `26.0.1`. All commands set `OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2`; HGB work stays single-process with `n_jobs<=2`.
- **Shared modules:** `ml_features.py` and `ml_replay.py` in the track are byte-identical to the shared handoff (`55189f7457d74649fd1386714dbe478124bdce50db3086129aaa0246ba1ec15c` and `c1209b1471742ac9d835505ced6f2372ffe8bad6908ef0c6b3e285100e9c4d7a`); only owned `ml_minutes.py`, owned `test_ml_minutes.py`, additive CLI wiring in track `__main__.py`, track artifacts and this report were added.
- **Preserved behaviors:** Doubtful/Out official zero rule still bypasses every candidate (override cases rejected by `predict_exposure` and excluded from played-minute metrics); Lock-In strict `>` comparison, Sleeper bonuses, refresh-on-request, pruning off default, default model selection, API/schema/service behavior and raw-PBP handling were not changed. Raw play-by-play and raw draw arrays are not persisted; only compact summaries/fixtures/artifacts are retained.

## Deliverables and source hashes

| File | Lines | SHA-256 |
| --- | ---: | --- |
| `fantasy_projections/ml_minutes.py` | 5380 | `ff419882df722fe7bd0badad55f62864499741a284a917aa988baee762909f05` |
| `fantasy_projections/test_ml_minutes.py` | 1054 | `5e8702c906393a7e397d30b35a409a0f7988e01946d09fa711e3d55e8103c804` |
| `fantasy_projections/__main__.py` (track copy; shared base `d17dc526bda9d7f51a7b787325dfa2ca2e38917996877103c0d49b37337fa49c`) | 675 | `bb67caca5b1b302b46e9eb3cdbbe006a7bb4a56435505363c9a4e0748e5ad065` |
| `implementation/artifacts/part-2-task-4-minutes/main_py_shared_handoff.diff` | 90 | `267d361d53571fbf4eccceade35060f8793e289b21b51d0a355a3c0469bcc3ab` |

`ml_minutes.py` owns target extraction, origin-validated documented caps and post-hoc appearance audit context, HGB quantile-head fitting/serialization, monotone crossing-safe inverse-CDF sampling, historical overtime donor and rotation/period-profile mechanism, play-conditioned shared exposure contract, fallback modes, comparators, tuning, replay metrics/strata/paired bootstrap, fixtures and audit cases, and `cli_command`. The additive `minutes-*` CLI parser/dispatch is isolated in the handoff diff shown in the artifact and in the shared-file section below.

## Algorithm and implementation details

### Regulation-minute target extraction

- Builds one target record per appearance using reconciled quarter stints from the read-only baseline DB; verified positive regulation minutes are summed from reconciled quarter stints and reconciled against whole-game minutes with tolerance `0.05` minutes (34 non-identical rows, max absolute difference `0.0283333` minutes).
- Verified regulation target counts: `34914` of `35084` played appearances (`0.9951544864`); `170` fallback rows (`missing_quarter=158`, `nonpositive_regulation_minutes=12`) retain the whole-game value and explicit fallback target type rather than being silently zero-filled. Verified regulation values span `0.0016667..48.0` (mean `22.0628`, median `23.1667`).
- Overtime is whole-game minus verified regulation: `876` rows with overtime (`2.509%`), `90` rows with more than 5 overtime minutes, maximum `10.0`; `7` verified rows are exactly 48 regulation minutes. `6443` early-exit-unconfirmed rows are flagged audit-only and never used as prediction inputs.
- Whole-game values include overtime (`max 52.3`, mean `22.1671`); all statistics stay in temporary scratch or the compressed durable target artifact (`minutes_targets.json.gz`), no database writes.

### Play-conditioned boosted quantile head

- Pooled HGB `HistGradientBoostingRegressor(loss="quantile")` multi-quantile head on the frozen `core_plus` feature schema (`262` columns, feature version `pit-ml-features-1`). Initial HGB settings: `learning_rate=0.05`, `max_iter=200`, `l2_regularization=1.0`, `random_state=20261220`, `early_stopping=False`, initial `max_leaf_nodes=15`, `min_samples_leaf=40`.
- Reduced quantile grid `(.05,.10,.25,.50,.75,.90,.95)`. Raw predictions are monotone-rearranged (sorted quantiles) before sampling; inverse CDF uses linear interpolation between grid probabilities and flat-hold outside the grid, then clamps to positive appearance minimum `0.001` and regulation maximum `48.0` minutes. A genuine small positive appearance remains represented; zero exposure is never assigned to a played appearance, and DNP/non-played/override appearances never enter the played-minute distribution.
- Tuning protocol: tune subset `(.10,.25,.50,.75,.90)`, configs `(max_leaf_nodes,min_samples_leaf)` in `(15,40),(15,80),(31,40),(31,80)`, equal-fold weighted mean pinball loss on earlier rolling folds 1–4 inside the training split (`ml_features.ROLLING_FOLDS`), monotone-clamped validation quantiles, no development/reserved outcomes. Selected `(15,40)` identical to initial settings; full tuning evidence is in `tuning.json`.
- Fit/training uses supplied training split cases/outcomes (`96501` cases / `32167` outcomes), played outcomes `26649`, verified outcomes `26637`, excludes `12` fallback-target outcomes (`36` rows) and `16554` non-played rows; `79911` rows used with sample-weight sum `26637` (one total weight per distinct outcome across origins), `trainingCutoff=2026-09-30`. Whole-game target fallback mode is supported and marked for dataset/fallback scenarios; the verified-regulation fit does not train on fallback-target outcomes.
- Feature-gap notes recorded in the artifact: the frozen schema has no short-game, teammate, cap or restriction history column. Documented caps are applied post-head to exposure draws from origin-valid provenance; short-game cohorts use the post-hoc appearance audit plus the documented pregame proxy `trend_minutes_l3_minus_l8 <= -4`; teammate signals are unavailable and reported as a gap.

### Overtime, caps, period profiles and shared exposure

- **Overtime mechanism:** historical pregame-conditioned OT donor built from strictly earlier verified training targets (`targetDate < case origin UTC date`, no same-day or future outcomes). Artifact donor evidence has `593` aggregate date×stratum rows, `26637` games, `676` games with positive OT and `676` positive OT values (max `10.0`, default prior pool `[5.0]`, default rate `0.025`, shrinkage prior games `20`, min stratum games `20`). At prediction the stratum OT rate is smoothed toward the strictly-earlier pooled rate and positive OT lengths are sampled from earlier stratum positives when at least 3 exist, otherwise earlier pooled positives, otherwise the prior pool; OT draws are sampled in a separate deterministic stream after regulation/whole-game uniforms. `gameMinutes = regulationMinutes + overtimeMinutes` exactly; whole-game-only fallback paths clamp OT within whole-game limits and flag the fallback basis.
- **Period profiles:** historical verified regulation quarter shares are serialized by the seven pregame strata (`roleBucket|minutesBand`, including `unknown_zero_history|unknown`) plus a pooled shape (`~[0.25,0.25,0.25,0.25]`). When a shape is requested, each draw's regulation minutes are distributed with capped proportional water-fill so each quarter is within `[0,12.0]` minutes, any leftover float residual is corrected deterministically, and `q1+q2+q3+q4+overtime = gameMinutes`. Replay summaries keep profiles optional (`periodProfilesInReplay=false`); the fixture package includes profiles.
- **Documented caps:** caps are resolved from origin-validated `role_events` (empty in this snapshot) or caller-supplied known caps with conservative timestamp rules: date-only `knownFrom` is end of UTC day, date-only origin is start of UTC day, future `known_after_origin` events are ignored, never capped at zero (`floor=min(0.001,cap)`). Applied caps reduce regulation then remaining overtime within the total cap and annotate `documented_cap_applied` source flags plus `capAssumption` (`documented_minutes_cap_known_at_origin_assumption` or caller-supplied assumption). The `documented_cap_18` fixture demonstrates `165/320` capped draws and max game `18.0`.
- **Override/fallback behavior:** Doubtful/Out status-override cases are rejected by `predict_exposure` and never receive played-minute draws; official status-zero output stays outside candidates. Unfitted/static fallback, whole-game fallback, all-missing-feature pooled fallback and zero-history fallback quantiles are explicit and flagged in `coverage`, `fallbackFlags`, `sourceFlags` and `provenance`; fallback evidence and reasons are retained per draw.
- **Shared exposure output:** `shared-exposure-1` fixture fields are `gameMinutes`, `regulationMinutes`, `overtimeMinutes`, optional `periodProfiles` in order `[q1Minutes,q2Minutes,q3Minutes,q4Minutes,overtimeMinutes]`, `scenarioIds` (`<caseId>::draw::0000..`), `fallbackFlags`, `sourceFlags`, deterministic PCG64 seed, and provenance (target mode, training cutoff, origin context, quantities/bounds, OT donor status, cap record, period shape, RNG sequence). `predict` returns both `minute_draws` and `minutesDraws` with the same aligned exposure. Every replay and fixture exposure is validated with `ml_replay.validate_exposure_fixture(..., expected_draw_count=...)`; the artifact loads read-only and inference never writes to the artifact.
- **Comparators:** standalone `baseline_role_state` (role-state HMM baseline features/distribution), `current_minutes_donor` (strictly-earlier recency-weighted historical donor) and simple `role_average_regression` are fitted in the same pipeline and share the same exposure interface/evaluation cohort. `role_state` predictions remain features and a standalone comparator; target actual start/margin/minutes are not inputs.

## Exact commands, timings and results

All commands were run from the track copy. `$PY` is the pinned interpreter above; `$SHARED` is `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-p2-shared-20261220-073300`.

```bash
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
PY=/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python
SHARED=/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-p2-shared-20261220-073300
TRACK=/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-track-p2-t4-20261220-073300
cd "$TRACK"

# Targets extracted from the read-only track DB (compact durable copy in artifacts; temp file cleaned)
"$PY" -m fantasy_projections ml minutes-extract-targets \
  --db data/player-projections.sqlite3 \
  --targets-output /tmp/opencode/p2-t4-work/targets.json.gz \
  --output implementation/artifacts/part-2-task-4-minutes/targets_summary.json
cp /tmp/opencode/p2-t4-work/targets.json.gz implementation/artifacts/part-2-task-4-minutes/minutes_targets.json.gz

# Tuning (~10m39s shell wall; recorded elapsedSeconds=589.2252 including 4-fold HGB fits)
"$PY" -m fantasy_projections ml minutes-tune \
  --input "$SHARED/dataset/full_prepared" \
  --targets /tmp/opencode/p2-t4-work/targets.json.gz \
  --output implementation/artifacts/part-2-task-4-minutes/tuning.json

# Final fit (~2m10s)
"$PY" -m fantasy_projections ml minutes-fit \
  --input "$SHARED/dataset/full_prepared" \
  --targets implementation/artifacts/part-2-task-4-minutes/minutes_targets.json.gz \
  --tuning implementation/artifacts/part-2-task-4-minutes/tuning.json \
  --artifact implementation/artifacts/part-2-task-4-minutes/head_artifact \
  --summary-output implementation/artifacts/part-2-task-4-minutes/fit_summary.json

# Development replay (~1m55s)
"$PY" -m fantasy_projections ml minutes-replay \
  --input "$SHARED/dataset/full_prepared" \
  --artifact implementation/artifacts/part-2-task-4-minutes/head_artifact \
  --targets implementation/artifacts/part-2-task-4-minutes/minutes_targets.json.gz \
  --split development --draw-count 320 --bootstrap-replicates 1000 --scoring primary \
  --output implementation/artifacts/part-2-task-4-minutes/replay.json

# Deterministic shared exposure fixture package for tasks 5-6 (short)
"$PY" -m fantasy_projections ml minutes-export-fixtures \
  --artifact implementation/artifacts/part-2-task-4-minutes/head_artifact \
  --draw-count 320 \
  --output implementation/artifacts/part-2-task-4-minutes/minutes_exposure_fixtures.json \
  --summary-output implementation/artifacts/part-2-task-4-minutes/fixtures_summary.json \
  --manifest-output implementation/artifacts/part-2-task-4-minutes/fixtures_manifest.json

# Audit cases and post-hoc appearance audit context (short)
"$PY" -m fantasy_projections ml minutes-audit-cases \
  --artifact implementation/artifacts/part-2-task-4-minutes/head_artifact \
  --targets implementation/artifacts/part-2-task-4-minutes/minutes_targets.json.gz \
  --input "$SHARED/dataset/full_prepared" \
  --output implementation/artifacts/part-2-task-4-minutes/audit.json

# Tests (fresh final verification)
"$PY" -m unittest fantasy_projections.test_ml_minutes -q
# Ran 17 tests in 12.455s — OK
mods=$(ls fantasy_projections/test_*.py | sed 's#/#.#g; s#\.py$##' | tr '\n' ' ')
"$PY" -m unittest $mods
# Ran 341 tests in 31.203s — OK
"$PY" -m py_compile fantasy_projections/ml_minutes.py fantasy_projections/test_ml_minutes.py fantasy_projections/__main__.py
```

`unittest discover -s fantasy_projections` was not used because this namespace-package layout requires explicit module names; the explicit module list above is the full-suite command. `tuning.json` and `targets_summary.json` retain the temporary target path in provenance; the durable canonical target artifact `minutes_targets.json.gz` has identical SHA-256 `0d88e03163ace7de19a72100b870f59a2beb69675572a3e91c36dbc3daef5152` and is what fit/replay/audit record in `targetSource`. No temp scratch remains after cleanup.

## Target extraction summary

- Total appearance rows `42546`; non-played appearances `7462` (never modeled as zeros); played appearances `35084`.
- Verified regulation rows `34914` (`0.9951544864` coverage); fallback rows `170` (`missing_quarter=158`, `nonpositive_regulation_minutes=12`), target mode `verified_regulation_minutes`, `datasetFallback=false`, `coverageThreshold=0.8`, `minimumRows=200`.
- Reconciliation: `nonIdenticalRows=34`, `minDiff=-0.0166667`, `maxDiff=maxAbsDiff=0.0283333`, `toleranceMinutes=0.05`.
- Hard cases: `overtimeRows=876`, `multiOvertimeRowsGt5Min=90`, `maxOvertimeMinutes=10.0`, `regulationExactly48Rows=7`, `quarterRowsWithRegulationZero=12`, `earlyExitUnconfirmedRows=6443` (audit-only).
- Verified regulation distribution: min `0.0016667`, p05 `3.4275`, p25 `14.95875`, median `23.1667`, mean `22.0628`, p75 `30.2096`, p95 `36.8740`, max `48.0`.
- Whole-game distribution: min `0.0016667`, median `23.2117`, mean `22.1671`, max `52.3`.
- Overtime: rate `0.0250902`, positive OT quantiles `[0.13, 3.7417, 5.0, 5.0, 9.9963]`, max `10.0`.

## Tuning evidence

Mode `verified_regulation_minutes`; rows `79911`; outcomes `26637`; recorded `elapsedSeconds=589.2252`. Selection metric: equal-fold weighted mean pinball loss over folds 1–4 on tuning quantiles `.10/.25/.50/.75/.90`.

| maxLeafNodes | minSamplesLeaf | meanPinballByFold | meanPinballByRows | meanPinballUnweighted | selected |
| --- | --- | --- | --- | --- | --- |
| 15 | 40 | 1.803613 | 1.782541 | 1.803613 | yes |
| 15 | 80 | 1.803845 | 1.783233 | 1.803845 | no |
| 31 | 40 | 1.816211 | 1.795996 | 1.816211 | no |
| 31 | 80 | 1.811933 | 1.791546 | 1.811933 | no |

Selected config per fold:

| fold | trainEnd | valStart | valEnd | trainOutcomes | valOutcomes | weightedPinball | rawCrossings | rawCrossingRows | fitPredictSec |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 2025-12-31 | 2026-01-01 | 2026-01-28 | 10832 | 4497 | 1.67301 | 117 | 110 | 22.13 |
| 2 | 2026-01-28 | 2026-01-29 | 2026-02-25 | 15329 | 3640 | 1.77267 | 101 | 101 | 29.09 |
| 3 | 2026-02-25 | 2026-02-26 | 2026-03-25 | 18969 | 4662 | 1.73193 | 23 | 23 | 33.47 |
| 4 | 2026-03-25 | 2026-03-26 | 2026-04-30 | 23631 | 3006 | 2.03684 | 12 | 12 | 39.43 |

Per-quantile weighted pinball pooled across folds (selected config): q10 `1.11906`, q25 `2.02981`, q50 `2.58147`, q75 `2.10264`, q90 `1.18508`. Raw crossings at validation are counted before monotone rearrangement; rearrangement is always applied for exposure sampling.

## Fit summary

- Candidate `boosted_minutes_distribution_head` / `part2-task4-minutes-1`; training cutoff `2026-09-30`; feature level `core_plus` (`262` columns); scoring version `37f110a6426b573b`; target source `implementation/artifacts/part-2-task-4-minutes/minutes_targets.json.gz`.
- Training split cases supplied `96501`; outcomes supplied `32167`; played outcomes `26649`; verified outcomes `26637`; fallback target outcomes `12`; rows excluded fallback target `36`; non-played rows excluded `16554`; missing-outcome/zero-weight rows `0`; rows used `79911`; sample weight sum `26637.0`; verified regulation coverage among played `0.9995497017`.
- Head settings: `learning_rate=0.05`, `max_iter=200`, `l2_regularization=1.0`, `max_leaf_nodes=15`, `min_samples_leaf=40`, `random_state=20261220`, `early_stopping=False`; quantiles `[0.05,0.1,0.25,0.5,0.75,0.9,0.95]`.
- Artifact manifest SHA-256 `a771f5ff1873905e4b819b759b0c44dc9c287f3dbac7e751c5bedfb220d9c317` (manifest contract `part2-task1-artifact-1`, read-only load); files: `arrays.npz` `548927` bytes `fe680b79...`, `payload.json` `16584` bytes `3d45ae02...`, `artifact_manifest.json` `900` bytes `050cc1b0...`.

## Development replay evidence

Counts (`evaluationSplit=development`, `drawCount=320`, `bootstrapReplicates=1000`, `bootstrapSeed=20261220`, scoring `37f110a6426b573b`, target source `minutes_targets.json.gz`):

- Selected cases `25047` / distinct outcomes `8349`; played evaluated cases `20184` / distinct outcomes `6728`; excluded non-played `4863` cases / `1621` outcomes; excluded status-override `0`; missing outcomes `0`; candidate fallback exposure `0`; usable exposure cases `20184`; regulation-target cases `19779`; whole-game-only cases `405`.
- Replay kept `periodProfilesInReplay=false`, `roleEventCapEvents=0`; post-hoc appearance audit context covers `35084` outcomes. `caseCoverageStatus=fallback` (1534 cases) comes from shared source case coverage labels, distinct from candidate exposure fallback (`fallbackExposure=usable` for all 20184).
- Weights: canonical per-case weights (one total outcome weight spread across origins) sum to `6728.00` overall; each lead bucket has weight `2242.67`; strata weights reflect canonical weights.

### Overall candidate metrics (all 7 pinball quantiles, coverage, width, tail coverage and ≥25/≥30 probabilities)

Lower tail coverage is `P(actual >= q05)`; upper tail coverage is `P(actual <= q95)`. Tail misses are the complements. Brier scores use `P(draw>=threshold)` against `1[actual>=threshold]`. CRPS and pinball use 320 draws per case with weighted metric averages.

| bucket | cases | weight | crps | medianMae | meanMae | pin05 | pin10 | pin25 | pin50 | pin75 | pin90 | pin95 | cov50 | w50 | cov80 | w80 | cov90 | w90 | missLow05 | missUp95 | covLow05 | covUp95 | P>=25 | P>=30 | Brier>=25 | Brier>=30 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Candidate whole game | 20184 | 6728.00 | 3.9045 | 5.5038 | 5.5683 | 4.1100 | 4.0729 | 3.9616 | 3.7761 | 3.5907 | 3.4794 | 3.4423 | 0.4982 | 9.6338 | 0.7858 | 17.5715 | 0.8652 | 21.5261 | 0.0756 | 0.0592 | 0.9244 | 0.9408 | 0.4357 | 0.2372 | 0.1420 | 0.1218 |
| Candidate regulation | 19779 | 6593.00 | 3.8365 | 5.4134 | 5.4815 | 4.0640 | 4.0265 | 3.9139 | 3.7264 | 3.5388 | 3.4263 | 3.3888 | 0.5024 | 9.5817 | 0.7925 | 17.4894 | 0.8742 | 21.4946 | 0.0746 | 0.0513 | 0.9254 | 0.9487 | 0.4320 | 0.2326 | 0.1414 | 0.1207 |

Interpretation: whole-game prediction adds the separate historical OT component, so game CRPS/MAE are slightly worse than regulation metrics; overall coverage80 is slightly below nominal (`0.7858` game, `0.7925` regulation). Development evidence is descriptive and not a task-8 activation gate.

### Comparators (same matched cases, 320 draws, same scoring/outcome weights)

Whole game:

| bucket | cases | weight | crps | medianMae | meanMae | pin05 | pin10 | pin25 | pin50 | pin75 | pin90 | pin95 | cov50 | w50 | cov80 | w80 | cov90 | w90 | covLow05 | covUp95 | P>=25 | P>=30 | Brier>=25 | Brier>=30 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| candidate | 20184 | 6728.00 | 3.9045 | 5.5038 | 5.5683 | 4.1100 | 4.0729 | 3.9616 | 3.7761 | 3.5907 | 3.4794 | 3.4423 | 0.4982 | 9.6338 | 0.7858 | 17.5715 | 0.8652 | 21.5261 | 0.9244 | 0.9408 | 0.4357 | 0.2372 | 0.1420 | 0.1218 |
| baseline_role_state | 20184 | 6728.00 | 4.5526 | 6.1019 | 6.1347 | 4.2351 | 4.1954 | 4.0762 | 3.8775 | 3.6788 | 3.5596 | 3.5199 | 0.4738 | 9.9958 | 0.6563 | 15.8652 | 0.6661 | 16.2458 | 0.8181 | 0.8480 | 0.4172 | 0.2321 | 0.1622 | 0.1395 |
| current_minutes_donor | 20184 | 6728.00 | 4.2905 | 6.0690 | 6.0849 | 4.5710 | 4.5256 | 4.3896 | 4.1628 | 3.9360 | 3.8000 | 3.7546 | 0.4824 | 9.9147 | 0.7736 | 18.0771 | 0.8742 | 23.0507 | 0.9142 | 0.9599 | 0.4492 | 0.2565 | 0.1553 | 0.1285 |
| role_average_regression | 20184 | 6728.00 | 4.0401 | 5.6260 | 5.6188 | 3.7277 | 3.7296 | 3.7351 | 3.7444 | 3.7536 | 3.7592 | 3.7610 | 0.4809 | 8.6351 | 0.7696 | 16.5633 | 0.8668 | 21.1282 | 0.9325 | 0.9343 | 0.3753 | 0.2024 | 0.1435 | 0.1261 |

Regulation subset (19779 cases):

| bucket | cases | weight | crps | medianMae | meanMae | pin05 | pin10 | pin25 | pin50 | pin75 | pin90 | pin95 | cov50 | w50 | cov80 | w80 | cov90 | w90 | covLow05 | covUp95 | P>=25 | P>=30 | Brier>=25 | Brier>=30 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| candidate | 19779 | 6593.00 | 3.8365 | 5.4134 | 5.4815 | 4.0640 | 4.0265 | 3.9139 | 3.7264 | 3.5388 | 3.4263 | 3.3888 | 0.5024 | 9.5817 | 0.7925 | 17.4894 | 0.8742 | 21.4946 | 0.9254 | 0.9487 | 0.4320 | 0.2326 | 0.1414 | 0.1207 |
| baseline_role_state | 19779 | 6593.00 | 4.4984 | 6.0270 | 6.0568 | 4.1968 | 4.1566 | 4.0357 | 3.8343 | 3.6329 | 3.5120 | 3.4717 | 0.4792 | 9.9823 | 0.6634 | 15.8509 | 0.6738 | 16.2480 | 0.8174 | 0.8565 | 0.4135 | 0.2274 | 0.1622 | 0.1388 |
| current_minutes_donor | 19779 | 6593.00 | 4.2262 | 5.9802 | 5.9973 | 4.5280 | 4.4822 | 4.3451 | 4.1164 | 3.8878 | 3.7506 | 3.7049 | 0.4888 | 9.8722 | 0.7768 | 17.9672 | 0.8787 | 22.9071 | 0.9152 | 0.9634 | 0.4458 | 0.2519 | 0.1546 | 0.1274 |
| role_average_regression | 19779 | 6593.00 | 3.9813 | 5.5435 | 5.5371 | 3.6916 | 3.6927 | 3.6960 | 3.7015 | 3.7070 | 3.7104 | 3.7115 | 0.4848 | 8.5749 | 0.7734 | 16.4495 | 0.8709 | 21.0806 | 0.9330 | 0.9379 | 0.3714 | 0.1981 | 0.1432 | 0.1250 |

The comparator spread is informative: `role_average_regression` has tighter intervals and slightly better 80% coverage on whole game (`0.7696`) but worse CRPS (`4.0401` vs `3.9045`) and lower P(≥25)/P(≥30) resolution; `current_minutes_donor` has wider 80% intervals (`18.0771`) and worse CRPS; `baseline_role_state` is substantially under-covered (`0.6563`) and has the worst CRPS.

### Paired block bootstrap (candidate minus comparator; 1000 replicates, seed 20261220)

Negative CRPS/MAE/Brier differences favor candidate; positive coverage differences favor candidate. `weekBlockBootstrap` uses 7 NBA week blocks; `dateBootstrap` uses 40 date blocks.

| comparator | block | blocks | metric | observedDiff | bootMean | ciLow95 | ciHigh95 |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| baseline_role_state | weekBlockBootstrap | 7 | game_crps | -0.648060 | -0.646843 | -0.759320 | -0.522390 |
| baseline_role_state | weekBlockBootstrap | 7 | game_medianMae | -0.598080 | -0.595576 | -0.795807 | -0.372803 |
| baseline_role_state | weekBlockBootstrap | 7 | game_coverage80 | 0.129459 | 0.128851 | 0.090153 | 0.162841 |
| baseline_role_state | weekBlockBootstrap | 7 | game_brierGe30 | -0.017679 | -0.017495 | -0.024412 | -0.009394 |
| baseline_role_state | weekBlockBootstrap | 7 | regulation_crps | -0.648627 | -0.647418 | -0.758907 | -0.520291 |
| baseline_role_state | dateBootstrap | 40 | game_crps | -0.648060 | -0.650218 | -0.719201 | -0.583039 |
| baseline_role_state | dateBootstrap | 40 | game_medianMae | -0.598080 | -0.601771 | -0.718473 | -0.491957 |
| baseline_role_state | dateBootstrap | 40 | game_coverage80 | 0.129459 | 0.130114 | 0.112941 | 0.146817 |
| baseline_role_state | dateBootstrap | 40 | game_brierGe30 | -0.017679 | -0.017747 | -0.021556 | -0.013768 |
| baseline_role_state | dateBootstrap | 40 | regulation_crps | -0.648627 | -0.650477 | -0.716654 | -0.581653 |
| current_minutes_donor | weekBlockBootstrap | 7 | game_crps | -0.385955 | -0.382868 | -0.449956 | -0.273746 |
| current_minutes_donor | weekBlockBootstrap | 7 | game_medianMae | -0.565154 | -0.558890 | -0.679169 | -0.356287 |
| current_minutes_donor | weekBlockBootstrap | 7 | game_coverage80 | 0.012138 | 0.011955 | 0.002034 | 0.019455 |
| current_minutes_donor | weekBlockBootstrap | 7 | game_brierGe30 | -0.006690 | -0.006588 | -0.009150 | -0.003733 |
| current_minutes_donor | weekBlockBootstrap | 7 | regulation_crps | -0.381832 | -0.378581 | -0.447447 | -0.267609 |
| current_minutes_donor | dateBootstrap | 40 | game_crps | -0.385955 | -0.387356 | -0.441228 | -0.335030 |
| current_minutes_donor | dateBootstrap | 40 | game_medianMae | -0.565154 | -0.568114 | -0.664013 | -0.472625 |
| current_minutes_donor | dateBootstrap | 40 | game_coverage80 | 0.012138 | 0.012259 | 0.005984 | 0.019486 |
| current_minutes_donor | dateBootstrap | 40 | game_brierGe30 | -0.006690 | -0.006633 | -0.009493 | -0.003755 |
| current_minutes_donor | dateBootstrap | 40 | regulation_crps | -0.381832 | -0.382889 | -0.435625 | -0.332938 |
| role_average_regression | weekBlockBootstrap | 7 | game_crps | -0.135611 | -0.143873 | -0.374021 | -0.007113 |
| role_average_regression | weekBlockBootstrap | 7 | game_medianMae | -0.122151 | -0.131401 | -0.369695 | -0.001501 |
| role_average_regression | weekBlockBootstrap | 7 | game_coverage80 | 0.016151 | 0.017568 | -0.006383 | 0.053543 |
| role_average_regression | weekBlockBootstrap | 7 | game_brierGe30 | -0.004261 | -0.004442 | -0.009705 | -0.001185 |
| role_average_regression | weekBlockBootstrap | 7 | regulation_crps | -0.141921 | -0.150230 | -0.379613 | -0.016177 |
| role_average_regression | dateBootstrap | 40 | game_crps | -0.135611 | -0.133518 | -0.232140 | -0.053921 |
| role_average_regression | dateBootstrap | 40 | game_medianMae | -0.122151 | -0.120674 | -0.233654 | -0.031892 |
| role_average_regression | dateBootstrap | 40 | game_coverage80 | 0.016151 | 0.015809 | 0.001899 | 0.033334 |
| role_average_regression | dateBootstrap | 40 | game_brierGe30 | -0.004261 | -0.004232 | -0.006524 | -0.002188 |
| role_average_regression | dateBootstrap | 40 | regulation_crps | -0.141921 | -0.139732 | -0.239535 | -0.058629 |

All paired CRPS intervals (both block schemes) have upper endpoints below zero; Brier≥30 intervals are also below zero for all comparators. Coverage80 vs `role_average_regression` crosses zero under the 7-week block bootstrap while date-block CI is positive. These are development diagnostics, not the frozen task-8 gate.

### Strata metrics: whole-game candidate (cases, CRPS, MAE, pinball50, coverage, width, tail coverage, P≥25/P≥30, Brier)

| field | label | cases | weight | crps | medianMae | meanMae | pin50 | cov80 | w80 | lowTailCov05 | upTailCov95 | P>=25 | P>=30 | Brier>=25 | Brier>=30 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| actualStarter | bench | 11094 | 3698.00 | 4.2643 | 5.9657 | 6.0846 | 4.1670 | 0.7920 | 19.6345 | 0.8801 | 0.9859 | 0.2619 | 0.0964 | 0.1185 | 0.0362 |
| actualStarter | starter | 9090 | 3030.00 | 3.4653 | 4.9401 | 4.9382 | 3.2992 | 0.7782 | 15.0538 | 0.9785 | 0.8857 | 0.6478 | 0.4091 | 0.1706 | 0.2262 |
| caseCoverageStatus | fallback | 1534 | 511.33 | 5.3494 | 7.6360 | 7.8049 | 4.8632 | 0.6851 | 20.8094 | 0.8625 | 0.9452 | 0.2626 | 0.1171 | 0.1482 | 0.1012 |
| caseCoverageStatus | usable | 18650 | 6216.67 | 3.7857 | 5.3285 | 5.3844 | 3.6867 | 0.7940 | 17.3052 | 0.9295 | 0.9404 | 0.4499 | 0.2471 | 0.1415 | 0.1235 |
| earlyHistory | early_history | 1618 | 539.33 | 4.3700 | 6.2253 | 6.4291 | 4.2758 | 0.7553 | 20.2875 | 0.8980 | 0.9530 | 0.2417 | 0.1269 | 0.0985 | 0.0667 |
| earlyHistory | not_early_history | 18566 | 6188.67 | 3.8639 | 5.4409 | 5.4933 | 3.7326 | 0.7884 | 17.3349 | 0.9267 | 0.9397 | 0.4526 | 0.2469 | 0.1458 | 0.1266 |
| fallbackExposure | usable | 20184 | 6728.00 | 3.9045 | 5.5038 | 5.5683 | 3.7761 | 0.7858 | 17.5715 | 0.9244 | 0.9408 | 0.4357 | 0.2372 | 0.1420 | 0.1218 |
| historyBucket | developing_5_19 | 1927 | 642.33 | 3.9887 | 5.5650 | 5.7220 | 3.8284 | 0.7717 | 17.6848 | 0.9216 | 0.9372 | 0.3423 | 0.1758 | 0.1221 | 0.0941 |
| historyBucket | established_20_plus | 17140 | 5713.33 | 3.8427 | 5.4164 | 5.4604 | 3.7183 | 0.7897 | 17.3010 | 0.9272 | 0.9399 | 0.4597 | 0.2518 | 0.1470 | 0.1284 |
| historyBucket | sparse_1_4 | 709 | 236.33 | 3.7834 | 5.2584 | 5.3778 | 3.6694 | 0.7941 | 17.4943 | 0.9196 | 0.9563 | 0.2091 | 0.1074 | 0.0695 | 0.0487 |
| historyBucket | zero | 408 | 136.00 | 6.3128 | 9.3130 | 9.7087 | 6.1424 | 0.6716 | 28.5351 | 0.8284 | 0.9681 | 0.2618 | 0.1415 | 0.1510 | 0.1047 |
| leadBucket | lead_0_48h | 6728 | 2242.67 | 3.7103 | 5.2173 | 5.3041 | 3.6479 | 0.8005 | 17.3155 | 0.9282 | 0.9489 | 0.4476 | 0.2486 | 0.1340 | 0.1148 |
| leadBucket | lead_120h_plus | 6728 | 2242.67 | 4.1267 | 5.8368 | 5.8742 | 3.9209 | 0.7695 | 17.8394 | 0.9206 | 0.9322 | 0.4220 | 0.2243 | 0.1520 | 0.1297 |
| leadBucket | lead_48_120h | 6728 | 2242.67 | 3.8766 | 5.4574 | 5.5268 | 3.7597 | 0.7873 | 17.5598 | 0.9245 | 0.9413 | 0.4374 | 0.2388 | 0.1399 | 0.1209 |
| roleBucket | starter | 19776 | 6592.00 | 3.8548 | 5.4252 | 5.4829 | 3.7273 | 0.7881 | 17.3454 | 0.9264 | 0.9402 | 0.4393 | 0.2392 | 0.1418 | 0.1222 |
| roleBucket | unknown_zero_history | 408 | 136.00 | 6.3128 | 9.3130 | 9.7087 | 6.1424 | 0.6716 | 28.5351 | 0.8284 | 0.9681 | 0.2618 | 0.1415 | 0.1510 | 0.1047 |
| roleChange | no_role_change_proxy | 15224 | 5074.67 | 3.8880 | 5.5000 | 5.5667 | 3.7839 | 0.7911 | 17.6999 | 0.9300 | 0.9409 | 0.4546 | 0.2547 | 0.1434 | 0.1286 |
| roleChange | role_change_proxy | 4960 | 1653.33 | 3.9553 | 5.5157 | 5.5735 | 3.7522 | 0.7694 | 17.1777 | 0.9073 | 0.9405 | 0.3775 | 0.1838 | 0.1377 | 0.1010 |
| roleChangedAudit | no_role_change_audit | 18393 | 6131.00 | 3.8040 | 5.3571 | 5.4387 | 3.7196 | 0.7927 | 17.5210 | 0.9254 | 0.9450 | 0.4448 | 0.2466 | 0.1326 | 0.1198 |
| roleChangedAudit | role_changed_audit | 1791 | 597.00 | 4.9371 | 7.0105 | 6.9000 | 4.3566 | 0.7141 | 18.0911 | 0.9146 | 0.8973 | 0.3421 | 0.1406 | 0.2386 | 0.1420 |
| shortGameAudit | no_short_game_audit | 19755 | 6585.00 | 3.7515 | 5.3081 | 5.3780 | 3.7003 | 0.8005 | 17.5834 | 0.9388 | 0.9395 | 0.4339 | 0.2364 | 0.1384 | 0.1220 |
| shortGameAudit | short_game_audit | 429 | 143.00 | 10.9497 | 14.5146 | 14.3334 | 7.2696 | 0.1096 | 17.0261 | 0.2634 | 1.0000 | 0.5193 | 0.2767 | 0.3083 | 0.1119 |
| shortGameProxy | no_short_game_proxy | 17503 | 5834.33 | 3.7504 | 5.2744 | 5.3262 | 3.6461 | 0.7948 | 17.0826 | 0.9345 | 0.9374 | 0.4570 | 0.2537 | 0.1437 | 0.1276 |
| shortGameProxy | short_game_proxy | 2273 | 757.67 | 4.6590 | 6.5864 | 6.6897 | 4.3526 | 0.7365 | 19.3688 | 0.8645 | 0.9617 | 0.3027 | 0.1274 | 0.1269 | 0.0804 |
| shortGameProxy | unknown | 408 | 136.00 | 6.3128 | 9.3130 | 9.7087 | 6.1424 | 0.6716 | 28.5351 | 0.8284 | 0.9681 | 0.2618 | 0.1415 | 0.1510 | 0.1047 |
| targetMode | verified_regulation | 19779 | 6593.00 | 3.8995 | 5.4945 | 5.5580 | 3.7732 | 0.7863 | 17.5674 | 0.9247 | 0.9407 | 0.4362 | 0.2377 | 0.1417 | 0.1214 |
| targetMode | whole_game_fallback | 405 | 135.00 | 4.1474 | 5.9579 | 6.0716 | 3.9177 | 0.7605 | 17.7719 | 0.9111 | 0.9432 | 0.4078 | 0.2171 | 0.1569 | 0.1404 |
| usableForPlayedModeling | not_usable | 408 | 136.00 | 6.3128 | 9.3130 | 9.7087 | 6.1424 | 0.6716 | 28.5351 | 0.8284 | 0.9681 | 0.2618 | 0.1415 | 0.1510 | 0.1047 |
| usableForPlayedModeling | usable | 19776 | 6592.00 | 3.8548 | 5.4252 | 5.4829 | 3.7273 | 0.7881 | 17.3454 | 0.9264 | 0.9402 | 0.4393 | 0.2392 | 0.1418 | 0.1222 |
| zeroHistory | has_history | 19776 | 6592.00 | 3.8548 | 5.4252 | 5.4829 | 3.7273 | 0.7881 | 17.3454 | 0.9264 | 0.9402 | 0.4393 | 0.2392 | 0.1418 | 0.1222 |
| zeroHistory | zero_history | 408 | 136.00 | 6.3128 | 9.3130 | 9.7087 | 6.1424 | 0.6716 | 28.5351 | 0.8284 | 0.9681 | 0.2618 | 0.1415 | 0.1510 | 0.1047 |

### Focus cohort regulation metrics (MAE, pinball 05/50/95, CRPS, coverage/width, tails, P≥25/≥30, Briers)

| field | label | cases | weight | crps | medianMae | meanMae | pin05 | pin50 | pin95 | cov50 | cov80 | w50 | w80 | lowTailCov05 | upTailCov95 | P>=25 | P>=30 | Brier>=25 | Brier>=30 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| earlyHistory | early_history | 1580 | 526.67 | 4.3075 | 6.1428 | 6.3331 | 4.6522 | 4.2299 | 3.8076 | 0.5082 | 0.7620 | 11.3219 | 20.1738 | 0.9000 | 0.9563 | 0.2407 | 0.1253 | 0.0956 | 0.0686 |
| earlyHistory | not_early_history | 18199 | 6066.33 | 3.7956 | 5.3501 | 5.4076 | 4.0129 | 3.6827 | 3.3524 | 0.5018 | 0.7951 | 9.4306 | 17.2564 | 0.9276 | 0.9481 | 0.4486 | 0.2420 | 0.1454 | 0.1253 |
| roleChange | role_change_proxy | 4873 | 1624.33 | 3.9087 | 5.4614 | 5.5157 | 4.2659 | 3.7145 | 3.1631 | 0.5075 | 0.7757 | 9.4239 | 17.0902 | 0.9070 | 0.9471 | 0.3747 | 0.1804 | 0.1364 | 0.0990 |
| roleChange | no_role_change_proxy | 14906 | 4968.67 | 3.8129 | 5.3977 | 5.4704 | 3.9980 | 3.7302 | 3.4625 | 0.5007 | 0.7979 | 9.6333 | 17.6200 | 0.9314 | 0.9493 | 0.4508 | 0.2497 | 0.1431 | 0.1278 |
| shortGameProxy | short_game_proxy | 2231 | 743.67 | 4.6441 | 6.5660 | 6.6720 | 5.4825 | 4.3365 | 3.1906 | 0.4639 | 0.7418 | 11.1879 | 19.3172 | 0.8637 | 0.9632 | 0.2992 | 0.1239 | 0.1262 | 0.0793 |
| shortGameProxy | no_short_game_proxy | 17150 | 5716.67 | 3.6754 | 5.1752 | 5.2315 | 3.8091 | 3.5923 | 3.3755 | 0.5089 | 0.8016 | 9.1789 | 17.0010 | 0.9357 | 0.9465 | 0.4534 | 0.2490 | 0.1433 | 0.1264 |
| shortGameProxy | unknown | 398 | 132.67 | 6.2502 | 9.2190 | 9.5830 | 7.0970 | 6.0830 | 5.0690 | 0.4347 | 0.6809 | 17.9342 | 28.2911 | 0.8291 | 0.9648 | 0.2552 | 0.1351 | 0.1476 | 0.1070 |
| shortGameAudit | short_game_audit | 423 | 141.00 | 10.9142 | 14.4584 | 14.2733 | 13.6567 | 7.2337 | 0.8107 | 0.0260 | 0.1182 | 9.3172 | 16.9112 | 0.2671 | 1.0000 | 0.5167 | 0.2727 | 0.3052 | 0.1091 |
| shortGameAudit | no_short_game_audit | 19356 | 6452.00 | 3.6818 | 5.2158 | 5.2894 | 3.8543 | 3.6497 | 3.4451 | 0.5128 | 0.8072 | 9.5875 | 17.5021 | 0.9398 | 0.9476 | 0.4302 | 0.2318 | 0.1379 | 0.1210 |
| roleChangedAudit | role_changed_audit | 1752 | 584.00 | 4.8487 | 6.8966 | 6.7838 | 4.1674 | 4.3014 | 4.4355 | 0.4218 | 0.7169 | 10.0516 | 18.0178 | 0.9229 | 0.8995 | 0.3370 | 0.1362 | 0.2377 | 0.1428 |
| roleChangedAudit | no_role_change_audit | 18027 | 6009.00 | 3.7381 | 5.2693 | 5.3550 | 4.0539 | 3.6705 | 3.2870 | 0.5102 | 0.7998 | 9.5360 | 17.4381 | 0.9257 | 0.9535 | 0.4413 | 0.2420 | 0.1321 | 0.1186 |
| zeroHistory | zero_history | 398 | 132.67 | 6.2502 | 9.2190 | 9.5830 | 7.0970 | 6.0830 | 5.0690 | 0.4347 | 0.6809 | 17.9342 | 28.2911 | 0.8291 | 0.9648 | 0.2552 | 0.1351 | 0.1476 | 0.1070 |
| zeroHistory | has_history | 19381 | 6460.33 | 3.7869 | 5.3353 | 5.3973 | 4.0017 | 3.6780 | 3.3543 | 0.5037 | 0.7947 | 9.4102 | 17.2676 | 0.9274 | 0.9484 | 0.4357 | 0.2346 | 0.1413 | 0.1210 |
| historyBucket | established_20_plus | 16796 | 5598.67 | 3.7715 | 5.3214 | 5.3709 | 3.9870 | 3.6673 | 3.3476 | 0.5030 | 0.7968 | 9.4025 | 17.2286 | 0.9281 | 0.9490 | 0.4556 | 0.2467 | 0.1467 | 0.1268 |
| historyBucket | developing_5_19 | 1897 | 632.33 | 3.9521 | 5.5231 | 5.6755 | 4.1716 | 3.7915 | 3.4114 | 0.5013 | 0.7760 | 9.7006 | 17.5453 | 0.9236 | 0.9383 | 0.3409 | 0.1735 | 0.1215 | 0.0949 |
| historyBucket | sparse_1_4 | 688 | 229.33 | 3.7097 | 5.1549 | 5.2760 | 3.8925 | 3.6252 | 3.3580 | 0.5276 | 0.7965 | 8.7969 | 17.4543 | 0.9215 | 0.9608 | 0.2100 | 0.1077 | 0.0645 | 0.0505 |
| historyBucket | zero | 398 | 132.67 | 6.2502 | 9.2190 | 9.5830 | 7.0970 | 6.0830 | 5.0690 | 0.4347 | 0.6809 | 17.9342 | 28.2911 | 0.8291 | 0.9648 | 0.2552 | 0.1351 | 0.1476 | 0.1070 |
| actualStarter | starter | 8910 | 2970.00 | 3.3575 | 4.8016 | 4.8132 | 2.1534 | 3.2218 | 4.2902 | 0.4714 | 0.7887 | 7.7389 | 14.9573 | 0.9789 | 0.9019 | 0.6432 | 0.4023 | 0.1715 | 0.2254 |
| actualStarter | bench | 10869 | 3623.00 | 4.2292 | 5.9150 | 6.0294 | 5.6302 | 4.1400 | 2.6498 | 0.5277 | 0.7956 | 11.0923 | 19.5652 | 0.8816 | 0.9871 | 0.2589 | 0.0935 | 0.1168 | 0.0349 |
| leadBucket | lead_0_48h | 6593 | 2197.67 | 3.6480 | 5.1354 | 5.2262 | 4.0482 | 3.6018 | 3.1554 | 0.5172 | 0.8080 | 9.3432 | 17.2462 | 0.9292 | 0.9562 | 0.4440 | 0.2438 | 0.1338 | 0.1138 |
| leadBucket | lead_48_120h | 6593 | 2197.67 | 3.8093 | 5.3676 | 5.4412 | 4.0565 | 3.7101 | 3.3637 | 0.5022 | 0.7943 | 9.5595 | 17.4747 | 0.9257 | 0.9498 | 0.4338 | 0.2343 | 0.1394 | 0.1197 |
| leadBucket | lead_120h_plus | 6593 | 2197.67 | 4.0522 | 5.7372 | 5.7772 | 4.0873 | 3.8672 | 3.6472 | 0.4876 | 0.7751 | 9.8425 | 17.7474 | 0.9214 | 0.9402 | 0.4184 | 0.2198 | 0.1511 | 0.1286 |

Cohort reading (descriptive; task 8 owns subgroup gates): early-history (`1580` regulation cases), role-change proxy (`4873`), short-game proxy (`2231`) and post-hoc role-change audit (`1752`) all have worse CRPS/MAE and lower coverage than their complements; P(≥25) drops from `0.4486` to `0.2407` in early history, from `0.4508` to `0.3747` in role-change proxy and from `0.4534` to `0.2992` in short-game proxy. The post-hoc short-game audit cohort (`423` regulation cases) is severely over-predicted (CRPS `10.9142`, median MAE `14.4584`, 80% coverage `0.1182`, lower-tail coverage `0.2671`) because the frozen feature schema has no short-game signal; this is a documented feature/data gap rather than something the head can fix with current columns. Zero-history cases (`398`) also have degraded coverage (`0.6809`) and larger widths (`28.2911`); lead-time degradation is monotone (`CRPS 3.6480 -> 3.8093 -> 4.0522` from 0–48h to 120h+).

## Deterministic exposure fixtures for tasks 5–6

- Package: `implementation/artifacts/part-2-task-4-minutes/minutes_exposure_fixtures.json` — `5210285` bytes, SHA-256 `965a4d242c25b68c5a123075a3c83e064469460d0a801e7968f1782416682be5`; `fixtureVersion=part2-task4-minutes-fixture-1`, `contractVersion=shared-exposure-1`, `scenarioCount=20`, `allValid=true`, 320 draws each. Manifest: `implementation/artifacts/part-2-task-4-minutes/fixtures_manifest.json` (SHA-256 `24a8b993f2eb928660bfd1be1bb11295d702362412a373c28f5dcbf540d83148`); summary: `fixtures_summary.json` (SHA-256 `97236dc3fb60a41af4a45336e17d2915f0ece065178743790347946a0372f060`).
- Source fixture package: shared `fixtures/part2_task1/feature_fixture.json` SHA-256 `039776cfe7d5c98c3eb0d70b0632813caa57bfdd9657368f64029d14030b643`; `14` eligible fixture cases exported; `1` Doubtful/Out status-override case was rejected/not sampled (`2027-01-14T12:00:00+00:00|2027-01-15|900005|0022700104`). Six synthetic contract scenarios are added: `unfitted_static_fallback`, `whole_game_minutes_fallback`, `all_missing_features_pooled_fallback`, `documented_cap_18`, `multi_overtime`, `regulation_48_minutes`.
- Every exported fixture was validated with `validate_exposure_fixture(..., expected_draw_count=320)`; exact total-minute identity (`regulation+overtime=game`), nonnegative minutes, bounds, profile sums, source/fallback flags, scenario IDs and deterministic seeds are present. All real candidate fixtures use `verified_regulation`; synthetic hard exposures are contract fixtures, not fitted claims (`multi_overtime` max regulation+OT `58.0` with one draw OT `10.0`, `regulation_48_minutes` reaches `48.0` with zero OT).

| label | kind | basis | draws | fallback | meanGame | minGame | maxGame | maxOT | periodProfiles | capApplied | otStatus |
| --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: | --- | ---: | --- |
| fixture_case_1 | candidate_predicted_exposure | verified_regulation | 320 | no | 18.629 | 8.9657 | 34.004 | 5.000 | yes | 0 | pooled_earlier_missing_stratum |
| fixture_case_2 | candidate_predicted_exposure | verified_regulation | 320 | no | 19.092 | 8.9657 | 34.004 | 10.000 | yes | 0 | pooled_earlier_missing_stratum |
| fixture_case_3 | candidate_predicted_exposure | verified_regulation | 320 | no | 19.070 | 8.9657 | 34.004 | 10.000 | yes | 0 | pooled_earlier_missing_stratum |
| fixture_case_4 | candidate_predicted_exposure | verified_regulation | 320 | no | 13.348 | 4.2174 | 33.042 | 10.000 | yes | 0 | pooled_earlier_missing_stratum |
| fixture_case_5 | candidate_predicted_exposure | verified_regulation | 320 | no | 13.830 | 4.2174 | 25.727 | 5.000 | yes | 0 | pooled_earlier_missing_stratum |
| fixture_case_6 | candidate_predicted_exposure | verified_regulation | 320 | no | 14.124 | 4.2174 | 25.727 | 10.000 | yes | 0 | pooled_earlier_missing_stratum |
| fixture_case_7 | candidate_predicted_exposure | verified_regulation | 320 | no | 32.487 | 19.6827 | 47.358 | 10.000 | yes | 0 | stratum_pregame_earlier |
| fixture_case_8 | candidate_predicted_exposure | verified_regulation | 320 | no | 31.908 | 19.6827 | 44.772 | 10.000 | yes | 0 | stratum_pregame_earlier |
| fixture_case_9 | candidate_predicted_exposure | verified_regulation | 320 | no | 33.377 | 23.2764 | 46.606 | 10.000 | yes | 0 | stratum_pregame_earlier |
| fixture_case_10 | candidate_predicted_exposure | verified_regulation | 320 | no | 32.870 | 24.6746 | 42.392 | 9.735 | yes | 0 | stratum_pregame_earlier |
| fixture_case_11 | candidate_predicted_exposure | verified_regulation | 320 | no | 32.695 | 24.6746 | 45.929 | 10.000 | yes | 0 | stratum_pregame_earlier |
| fixture_case_12 | candidate_predicted_exposure | verified_regulation | 320 | no | 32.668 | 24.6746 | 42.544 | 10.000 | yes | 0 | stratum_pregame_earlier |
| fixture_case_14 | candidate_predicted_exposure | verified_regulation | 320 | no | 21.577 | 12.4465 | 30.931 | 5.000 | yes | 0 | pooled_earlier_missing_stratum |
| fixture_case_15 | candidate_predicted_exposure | verified_regulation | 320 | no | 20.845 | 12.4465 | 35.931 | 6.288 | yes | 0 | pooled_earlier_missing_stratum |
| unfitted_static_fallback | explicit_fallback | verified_regulation | 320 | yes | 16.315 | 0.5000 | 37.625 | 5.000 | yes | 0 | whole_game_fallback_prior |
| whole_game_minutes_fallback | explicit_fallback | whole_game_limit | 320 | yes | 16.190 | 0.5000 | 36.000 | 5.000 | yes | 0 | whole_game_fallback_prior |
| all_missing_features_pooled_fallback | explicit_fallback | verified_regulation | 320 | yes | 21.769 | 3.5000 | 45.519 | 10.000 | yes | 0 | pooled_earlier_missing_stratum |
| documented_cap_18 | documented_cap | verified_regulation | 320 | no | 16.100 | 8.9657 | 18.000 | 5.000 | yes | 165 | pooled_earlier_missing_stratum |
| multi_overtime | synthetic_hard_exposure | synthetic_verified_regulation | 320 | no | 44.087 | 30.0000 | 58.000 | 10.000 | yes | n/a | n/a |
| regulation_48_minutes | synthetic_hard_exposure | synthetic_verified_regulation | 320 | no | 40.175 | 32.0000 | 48.000 | 0.000 | yes | n/a | n/a |

Notes: `fixtures_manifest.json` records the exact labels, seeds, per-period order, contract and assumptions; `fixtures_summary.json` reports compact per-scenario metadata without raw draw arrays (`rawArraysRetainedInSummary=false`). `documented_cap_18` applies the caller-supplied cap assumption to `165` draws and caps game minutes at `18.0`. Synthetic hard exposures have no real donor/cap status (`n/a`).

## Audit-case evidence

`audit.json` (`allPassed=true`) used real base case `2026-10-21T12:00:00+00:00|2026-10-24|1631095|0022600107`, outcome `2026-10-24|0022600107|1631095`, seed `14481561759095459944`. Key evidence:

| scenario | passed | observed evidence |
| --- | --- | --- |
| no_or_partial_quarter_coverage | yes | coverage `0.9951545`, fallback rows `170` (`missing_quarter=158`, `nonpositive_regulation_minutes=12`), partial quarter rows `0`, target mode verified regulation |
| early_exit_without_confirmed_reason | yes | `6443` unconfirmed early-exit rows flagged audit-only; never a prediction input |
| regulation_48_and_multi_overtime_observed | yes | overtime rows `876`, multi-OT `>5min` `90`, max OT `10.0`, regulation exactly 48 `7`, reconciliation max abs diff `0.028333` tolerance `0.05` |
| quantile_crossing_monotone_rearrangement | yes | 3 crossings from raw `[30,5,20,10,25,15,40]` rearranged to `[5,10,15,20,25,30,40]`; inverse CDF linear between grid, flat hold outside |
| regulation_bounds_positive_and_profile_sum | yes | base draw regulation/game min `13.9344`, max `38.4123`, period limit `12.0`, profiles aligned |
| regulation_48_clamp_and_period_limits | yes | clamped quantiles `[48.0, 0.001, 48.0]`; quarter rows `[12,12,12,12]`, `[0.00025]*4`, `[6,6,6,6]`; period max `12.0` |
| documented_cap_origin_validated | yes | valid cap applied to `30` draws, max game after cap `18.0`; future cap ignored (`known_after_origin=1`) |
| date_only_vs_verified_context | yes | date-only knownFrom conservatively end of UTC day, date-only origin start of UTC day; date-only event not applied, verified event applied |
| target_minutes_starter_later_injury_non_leakage | yes | base and mutated target-actual/starter/box/later-injury digests identical (`b2a7e33d...`); only pregame features/identity accepted at origin |
| zero_history_missing_features_explicit_fallback | yes | all missing-feature draws fallback; pooled fallback quantiles `[3.5,6.2,15.1683,23.3167,30.1667,34.8333,36.9433]`; reason `all_missing_features_pooled_fallback`; source flags `all_missing_features_pooled_fallback` + `ot_donor_earlier` |
| doubtful_out_override_rejects_exposure_and_keeps_official_zero | yes | candidate exposure rejected for override case; official Doubtful/Out zero rule bypasses candidates |
| multi_overtime_exposure_component | yes | OT component separate; max OT `10.0`; `35` draws with OT `>5min`; max total including OT `58.0` |
| posthoc_appearance_audit_cohorts | yes | audit context `35084` outcomes; role changes `3017` (`starter->bench 1488`, `bench->starter 1529`); short games `639` of eligible `14396`; multi-OT `91`; audit-only never used as features/origin inputs |

The audit confirms: no/partial quarter coverage, early exit, 48-minute regulation, multi-OT, crossing, positive/profile bounds, documented cap provenance, conservative date-only timestamp rules, target/later-injury non-leakage, zero-history/missing-feature fallback, override rejection, separate OT component and post-hoc cohort labeling. The frozen feature schema gap for short-game/teammate/cap/restriction history is explicitly recorded in `audit.json` and artifact metadata.

## Tests

`fantasy_projections/test_ml_minutes.py` adds 17 unit/integration tests, all passing in the final fresh run (`Ran 17 tests in 12.455s — OK`), covering:

`test_extract_and_summarize_regulation_targets`, `test_dataset_whole_game_fallback_and_attach`, `test_find_applicable_cap_origin_rules`, `test_resolve_caller_supplied_caps_and_invalid`, `test_crossing_monotone_clamp_and_interpolation`, `test_regulation_quarter_rescaling_bounds_and_sum`, `test_compute_minutes_metrics_and_thresholds`, `test_exposure_contract_bounds_profiles_and_determinism`, `test_caps_non_leakage_and_target_mutation`, `test_fallback_modes_and_override_rejection`, `test_role_history_short_game_and_strata_labels`, `test_artifact_roundtrip_serialized_head_and_read_only`, `test_comparators_shared_interface_and_fit_candidate`, `test_tuning_protocol_small_rolling_folds`, `test_fixture_package_audit_and_compressed_export`, `test_replay_metrics_strata_and_paired_bootstrap`, `test_cli_help_and_end_to_end_minutes_commands`.

The full explicit-module suite passes `341` tests in `31.203s` (`OK`), including all existing baseline/service/API/Lock-In/Sleeper tests and the shared Part II task-1 tests; `py_compile` passes for `ml_minutes.py`, `test_ml_minutes.py` and `__main__.py`; strict JSON parsing and artifact hash checks passed for all artifacts; DB hash remains `773fa1f4...` (`77225984` bytes).

## Artifacts and retention

All paths are relative to the track copy. Compact artifacts total ~7.5 MB; no raw draws, training DBs or raw play-by-play are retained.

| Artifact | Bytes | SHA-256 |
| --- | ---: | --- |
| `implementation/artifacts/part-2-task-4-minutes/targets_summary.json` | 2134 | `da3c0a10e2f1d32aaf642cf17dac3c185af6fcd505b83b6c1710cad798a419c9` |
| `implementation/artifacts/part-2-task-4-minutes/minutes_targets.json.gz` | 1902354 | `0d88e03163ace7de19a72100b870f59a2beb69675572a3e91c36dbc3daef5152` |
| `implementation/artifacts/part-2-task-4-minutes/tuning.json` | 35629 | `d9b6c0b3962803cbd709246e7c9ab303eff77644a51ef6e1c01486cbc4f4b5be` |
| `implementation/artifacts/part-2-task-4-minutes/fit_summary.json` | 5267 | `27bcc126b9f62f189efe0e6c0065de45e03a25dd7f23186fb1e60109e0869acf` |
| `implementation/artifacts/part-2-task-4-minutes/head_artifact/arrays.npz` | 548927 | `fe680b79e14c957e5298ba42636ee8b47b009f549dc64e7d4fce20ee555b4dd7` |
| `implementation/artifacts/part-2-task-4-minutes/head_artifact/payload.json` | 16584 | `3d45ae02859990cacab7b1d010ef64957cd94016a590cc6c061eed38a9d23427` |
| `implementation/artifacts/part-2-task-4-minutes/head_artifact/artifact_manifest.json` | 900 | `050cc1b0534981831d3f5638af7b57ae96b0295d2aa8ba76246da3628c1413d1` (internal `manifestSha256` `a771f5ff1873905e4b819b759b0c44dc9c287f3dbac7e751c5bedfb220d9c317`) |
| `implementation/artifacts/part-2-task-4-minutes/replay.json` | 577282 | `78be86e7cedf8a524263846e13e80588e9783d224baab069b96df3fc15ce69dc` |
| `implementation/artifacts/part-2-task-4-minutes/minutes_exposure_fixtures.json` | 5210285 | `965a4d242c25b68c5a123075a3c83e064469460d0a801e7968f1782416682be5` |
| `implementation/artifacts/part-2-task-4-minutes/fixtures_summary.json` | 12855 | `97236dc3fb60a41af4a45336e17d2915f0ece065178743790347946a0372f060` |
| `implementation/artifacts/part-2-task-4-minutes/fixtures_manifest.json` | 2121 | `24a8b993f2eb928660bfd1be1bb11295d702362412a373c28f5dcbf540d83148` |
| `implementation/artifacts/part-2-task-4-minutes/audit.json` | 9580 | `20b0a741f406d1efeb58e575fe1d293a7568c789ff482927d3de52a4fa688503` |
| `implementation/artifacts/part-2-task-4-minutes/main_py_shared_handoff.diff` | 5714 | `267d361d53571fbf4eccceade35060f8793e289b21b51d0a355a3c0469bcc3ab` |

## Shared-file handoff and tasks 5–8 integration

- **Owned files to merge:** `fantasy_projections/ml_minutes.py`, `fantasy_projections/test_ml_minutes.py`, compact artifacts under `implementation/artifacts/part-2-task-4-minutes/`, and this report. `ml_features.py` and `ml_replay.py` are untouched relative to shared handoff.
- **Shared-file patch:** apply `implementation/artifacts/part-2-task-4-minutes/main_py_shared_handoff.diff` to the integration copy's `fantasy_projections/__main__.py`. It adds only the six experimental `minutes-*` subparsers (`minutes-extract-targets`, `minutes-tune`, `minutes-fit`, `minutes-replay`, `minutes-export-fixtures`, `minutes-audit-cases`) and a lazy dispatch branch before the existing `ml_replay` branch; existing commands and default behavior are unchanged. Track `__main__.py` differs from shared base `d17dc526...` only by that diff.
- **Tasks 5–6 handoff:** consume `implementation/artifacts/part-2-task-4-minutes/minutes_exposure_fixtures.json` (contract `shared-exposure-1`, fixture version `part2-task4-minutes-fixture-1`, manifest `fixtures_manifest.json`), or regenerate with the `minutes-export-fixtures` command above. Each scenario provides aligned `gameMinutes`, `regulationMinutes`, `overtimeMinutes`, optional `periodProfiles` `[q1,q2,q3,q4,overtime]`, 320 deterministic `scenarioIds`, `fallbackFlags`, `sourceFlags` and provenance. Tasks 5–6 must share the same sampled exposure across all stat heads and preserve fallback/cap/OT flags; `all_missing_features_pooled_fallback`, `whole_game_minutes_fallback`, `unfitted_static_fallback`, `documented_cap_18`, `multi_overtime` and `regulation_48_minutes` are contract tests for those paths. Real-head integration also loads `head_artifact` via `load_minutes_artifact(path, read_only=True)` and uses `predict_exposure` / `predict` (`minute_draws`/`minutesDraws`).
- **Task 7 handoff:** compose minutes exposure from this head (or fixture exposures while wiring) on one aligned player-game draw with tasks 5–6; preserve total-minute identity, optional period shapes and fallback provenance; evaluate the downstream coherent fantasy outcome rather than selecting on aggregate minutes MAE alone. Task 7 waits for all three real heads before predictive evaluation.
- **Task 8 / release gate:** development replay is diagnostic only; no untouched/reserved holdout confirmation has been opened. Task 8 must use the frozen paired predictive gate (minimum matched outcomes/weeks, 2,000 paired week-block bootstrap replicates, CRPS upper 95% bound below zero, Brier/coverage criteria), plus subgroup minima, before any activation. No candidate promotion, default change or plan update is made here.

## Blockers, gaps and remaining work

- **Feature-schema coverage gaps:** frozen `pit-ml-features-1` has no short-game, teammate, cap or restriction history columns; short-game cohorts rely on post-hoc appearance audit (`639` short-game outcomes of `14396` eligible in the 35,084-outcome audit context) and pregame proxy `trend_minutes_l3_minus_l8 <= -4`; teammate signals are unavailable; caps are post-head caller/origin-validated with explicit assumption/provenance. The poor short-game-audit cohort metrics (coverage80 `0.1182`, CRPS `10.9142`) and zero-history/early-history/role-change gaps are explicit and should inform future feature work; `role_events=0` means no real documented caps were available in this snapshot.
- **Fallback coverage:** extraction marks `170` fallback rows; among them `12` fallback-target outcomes (`36` rows) are excluded from the verified-regulation HGB fit per target policy, and `405` development evaluated cases lacked verified regulation targets and were graded on whole-game minutes only (excluded from regulation metrics). Candidate exposure fallback was zero in this replay because the fitted regulation head produced draws for all played cases; fallback behavior is covered by explicit fixture/audit modes and consumer tests.
- **Downstream evidence pending:** task 4 completion establishes the exposure head and development evidence, not downstream fantasy gains. Task 7 coherent-outcome evaluation and task 8 matched out-of-fold ensemble/confirmation (with genuine untouched holdout if available; reserved diagnostic is rejected for task-4 replay and is not a holdout) remain outstanding. Candidate stays experimental/inactive until those gates pass.
- **No blockers to integration of this task's owned code/artifacts.** Integration owner should apply the shared patch, copy compact artifacts, rerun the full suite and task-4 tests/replay checks, and keep default selection, Doubtful/Out zero, Lock-In `>`, Sleeper bonuses, refresh-on-request and pruning-off behavior unchanged. Temporary `/tmp/opencode/p2-t4-*` scratch (including tables helper/output) was removed after report generation; track DB hash was re-verified unchanged.
