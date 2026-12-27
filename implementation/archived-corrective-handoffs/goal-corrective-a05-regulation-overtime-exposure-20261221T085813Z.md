# Goal Corrective A05 — Regulation, overtime and coherent exposure

- **Assignment:** corrective goal **A05** in [`plan/corrective-audit/minutes-and-overtime.md`](../../../../plan/corrective-audit/minutes-and-overtime.md).
- **Track (only writable area):** `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-a05-20261221-022627`
- **Baseline (read-only):** `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-20261221-022627`
- **Report UTC:** `2026-12-21T08:58:13Z` (`20261221T085813Z`)
- **Pinned Python:** `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python` (Python 3.14.10, numpy 2.5.5), with `OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 JOBLIB_NUM_THREADS=2`.
- **Status:** A05 scope implemented, tested and published in the isolated track. No merge, activation, default change, refresh or production write was performed. Baseline, main, shared dataset and plan were left read-only/unchanged; temporary work under `/tmp/opencode` was removed before handoff.

## 1. Scope, owned files and preserved boundaries

Owned/implemented in the isolated track:

- `fantasy_projections/ml_minutes.py`: physically valid regulation/overtime exposure, compatible overtime support and labeled regulation-limited truncation for whole-game fallback, bounded quarter-shape normalization/allocation, physical exposure validation, fixture/audit/replay integration.
- `fantasy_projections/ml_components_real.py`: aligned real-exposure validation seam (`validate_real_exposure`), validation in both real minutes adapters (`RealMinutesHead`, `RealBaselineExposureProvider`), and pre-call physical validation plus output length alignment in `RealShootingHead`/`RealCountsHead`.
- `fantasy_projections/test_ml_minutes.py`: added `RegulationOvertimeExposureTest` (9 tests) covering the A05 acceptance scenarios.
- `fantasy_projections/test_ml_components_real.py`: added real seam/alignment tests and read-only artifact-root resolution.
- `implementation/goal-corrective-a05-patch-20261221T085813Z.diff`: unified patch against the read-only baseline (only the four changed source/test files; excludes `implementation/`, `data/`, `__pycache__/`, `*.pyc`, `artifacts/` and baseline harness metadata).

Explicitly preserved:

- No change to `ml_replay.py`, `ml_components.py`, `ml_shooting.py`, `ml_counts.py`, production CLI/default paths, activation flags, schemas, migrations, OpenAPI, README/usage, `plan/`, main or baseline.
- Existing `MinutesDistributionCandidate`/`MinutesBoostedCandidate`/`CurrentMinutesDonorCandidate` APIs, context/status-override rules, documented-cap origin semantics, deterministic RNG/scenario IDs, candidate/module versions (`part2-task4-minutes-1`, `part2-task4-minutes-comparator-1`) and learned-head artifact contract are unchanged.
- Ordinary verified-regulation exposure behavior is unchanged; whole-game fallback now always emits a physically valid exposure and never lets an impossible profile reach downstream heads.

## 2. Baseline identity and exact baseline reproduction

Baseline identity verified unchanged after all work:

| Item | Value |
| --- | --- |
| Baseline `MANIFEST.sha256` check | **124/124 OK** (`sha256sum -c MANIFEST.sha256`, exit 0) |
| Baseline DB raw SHA-256 / size | `28b9d07a1a2c5fe6a1c858c5ba2374b116fd650cbea5a48286b108bc3926a1c7` / `77,225,984` bytes (`0444`, read-only) |
| Main DB raw SHA-256 / size (unchanged) | `9db32d971b175486f56f3b6ee711ff2df8b60e0a9b5e7d18ce0d271f95474a03` / `77,225,984` bytes |
| Track `data` symlink target | `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-20261221-022627/data` (read-only baseline) |
| `plan/next-model-improvements.md` raw SHA-256 | `86fe91861cd497ee8506f9a6596d7b1ae4d01ccf3920c11ff7f44eab3f678688` (identical in main and track) |
| `plan/corrective-audit/minutes-and-overtime.md` raw SHA-256 | `60da3122f522d710b34bf98eefbad42a4e5f73a6c558865e6fcfe745febabd0b` (identical in main and track) |
| Track source hashes | `ml_minutes.py` `39cc0736055eecff3dbd509504200eb880879a44eddc960888443eedd606265a`; `ml_components_real.py` `1c511ff68b6cdacbe242ec3cf7498d95392cb788e626197f9b561413f92b8c8f`; `test_ml_minutes.py` `352bc303d9ff4bf212dea77e8325c9a71b2d071564b4af0a3b06b21c9bf46118`; `test_ml_components_real.py` `409e8f2547d9bda240981a0044c9b2b30a6a23854b362225288e26c09762f1a4` |

Direct baseline reproduction (imported from the read-only baseline package; no writes):

```text
_quarter_profiles([49.0], [0.0], [0.25]*4)
  -> ValueError: unable to rescale regulation quarter profile within bounds
rescale_regulation_quarters_batch([49.0], [0.25]*4)
  -> returned [[12., 12., 12., 12.]] (silently summed to 48 while requested 49)
whole-game candidate with whole draw 49.0 and sampled OT 0.0
  -> ValueError: unable to rescale regulation quarter profile within bounds
```

This reproduces the audit finding: the old capped allocation could return a 48-minute quarter profile for a 49-minute regulation request, and `_quarter_profiles` then raised the exact error seen in the 27 omitted task-7 cases.

Restored-dataset baseline/provider context confirmed before implementation:

- Shared dataset: `fantasy-projections-p2-shared-20261220-073300/dataset/full_prepared`; `121,548` cases (`96,501` training / `25,047` development), `42,546` outcomes, `32,167` training outcomes; zero outcomes carry `minutesTarget`; maximum observed minutes `52.3` with 4 played outcomes >48.
- Task-4 learned artifact (`part2-task4-minutes-1`): `targetMode=verified_regulation_minutes`, `datasetFallback=false`, 262 feature columns, `period_shapes.pooledRows=26637`, `trainingCutoff=2026-09-30`.
- Fitted baseline/current-minutes donor provider on the restored training split: `target_mode=whole_game_minutes_fallback`, `datasetFallback=true`, `fallback_reason=insufficient_verified_regulation_coverage`, `donor_arrays.rowCount=26649`, `default_ot_pool=(5.0,)`, `period_shapes.pooledRows=0`; its whole-game fallback previously sampled the static prior `(5.0,)` with no verified observed overtime component, so every predicted whole draw above 48 could become an impossible regulation draw.

Prior task-7 shooting-only and non-shooting-only artifacts both had `1241` scored cases, `27` excluded cases with the single reason `invalid_output:ValueError: unable to rescale regulation quarter profile within bounds`, CRPS `3.574514066906777` and `3.6739981590105533` respectively. The 27 case IDs and identities were preserved exactly on the restored dataset and are listed in Appendix A.

## 3. Implementation

### 3.1 Physical exposure contract and whole-game fallback (`ml_minutes.py`)

Added `validate_minutes_exposure(exposure, ...)`, which wraps the shared `ml_replay.validate_exposure_fixture` contract and additionally enforces:

- every draw has finite `0 < regulationMinutes <= 48`, `overtimeMinutes >= 0`, positive `gameMinutes`, and `game == regulation + overtime` within tolerance;
- for every total above 48, `overtimeMinutes >= gameMinutes - 48`;
- when `periodProfiles` is present, each profile has five finite nonnegative values: the four regulation quarters are each in `[0, 12]`, their sum equals `regulationMinutes`, and the fifth column equals `overtimeMinutes`;
- `periodProfiles` alignment when required, with explicit `physicalBoundsValid`, `regulationMaxMinutesObserved`, `overtimeMaxMinutesObserved`, `maxTotalMinutesObserved`, `allTotalsAbove48HaveCompatibleOvertime`, `periodProfilesWithinBounds` and `regulationQuarterSumAligned` report fields.

`predict_exposure` now ends by calling `validate_minutes_exposure` for every returned fixture; `validate_minutes_output`, `_build_manual_scenario_exposure`, `build_minutes_fixture_package` and `summarize_minutes_fixture_package` use the same validator. `summarize_minutes_fixture_package` also reports `physicalBoundsValid` and `wholeGameTruncatedDraws`.

Whole-game fallback policy (`target_mode=whole_game_minutes_fallback`, basis `whole_game_limit`):

1. **Verified regulation branch** (`verified_regulation_minutes`): unchanged — regulation is clipped positive/≤48 and overtime is added independently from the resolved donor; totals remain `regulation + overtime`.
2. **Whole-game draw ≤ 48:** sampled donor/prior overtime is clipped to the remaining positive-regulation headroom (`whole - MIN_POSITIVE_MINUTES`), regulation stays positive, and the total equals the whole draw (`regulation + overtime == whole`).
3. **Whole-game draw > 48:** the draw requires compatible observed/credible overtime support from the pregame donor context:
   - support is considered only when `observedSupport` and `credibleSupport` are true; static prior pools, origin fallback and `static_prior_fallback_pool*` sources never count as observed support;
   - candidate support values are strictly earlier positive OT minutes (`poolSource`/`supportPoolSource` in `stratum_earlier_positive_ot_minutes` or `pooled_earlier_positive_ot_minutes`, resolved through `_resolve_ot_donor` strictly before the case origin UTC date), filtered to `OT >= whole - 48` and `OT <= whole - MIN_POSITIVE_MINUTES`;
   - compatible values are selected deterministically using an explicit extra RNG stage `whole_game_compatible_overtime_choices_above_48` (listed in `provenance.rngSequence`), with `regulation = whole - chosen_ot` (bounded to `(0, 48]`) and `game == regulation + overtime == whole`;
   - pooled earlier support is used only when the stratum subset has no compatible value.
4. **Unsupported whole-game draw > 48:** the draw is explicitly truncated to `regulation=48`, `overtime=0`, `game=48`, with `sourceFlags` containing `whole_game_truncated_to_48_regulation_fallback`, `fallbackFlags[i]=true`, and recorded `provenance.wholeGameFallback` fields (`rawDrawsAbove48`, `truncatedDraws`, `truncatedDrawIndices`, `truncatedFromMinutes`, `regulationLimitedFallbackApplied`, `fallbackGameMinutes=48`, `fallbackOvertimeMinutes=0`, `overtimeSupportAvailable`, `observedSupport`, `credibleSupport`, support pool sizes/source/min/max and truncation rule).

Provenance also records `atOrBelow48Draws`, `atOrBelow48OvertimeDraws`, `compatibleOvertimeSupportDraws`, `pooledFallbackOvertimeSupportDraws`, `compatibleSupportSource`, and the whole-game RNG sequence stages. For backward compatibility with injected/minimal donor dicts that predate explicit support flags, inference treats non-prior observed sources (`stratum_earlier...`/`pooled_earlier...` or non-prior `ot_donor_*` source flags) as observed only when not marked origin/static fallback; explicit flags take precedence.

`_resolve_ot_donor` keeps the strictly-earlier rule (`targetDate < case origin UTC date`) and now allows an injected/fitted observed earlier OT donor in whole-game mode when `ot_donor_available` is true, while returning the labeled prior fallback when no verified/earlier OT donor exists. No later/same-day donor can be used. The learned head and historical donor provider both use the same `_set_common_state`/OT-donor path and the same `predict_exposure` contracts.

### 3.2 Quarter shape normalization, bounded allocation and cap invariants

- Added `EQUAL_QUARTER_SHAPE`, `_normalize_quarter_shape` and explicit shape provenance. Missing, malformed, non-finite, negative, wrong-length or all-zero shapes normalize to equal quarters with explicit fallback source/reason (`shape_absent_or_no_verified_shape_rows`, `zero_sum_weights`, `nonfinite_or_negative_weight`, `expected_four_weights_got_N`, `shape_mapping_missing_quarter_keys`, `shape_not_numeric`); valid shapes with multiple zero weights are retained with `zeroWeightPeriods` recorded and capped water-fill redistributes surplus capacity.
- `rescale_regulation_quarters_batch` now implements capped proportional water-fill plus deterministic residual reconciliation, rejects regulation above total period capacity (`4 * period_max`) instead of silently truncating, and guarantees each period lies in `[0, period_max]` and rows sum to the requested regulation minutes.
- `_quarter_profiles` validates input dimensions/finiteness/nonnegativity and regulation `<= 48`, delegates to the bounded allocator, reconciles any tiny residual, and rejects impossible profiles rather than emitting bad quarters.
- `_resolve_period_shape` normalizes shapes before use, caches by `(stratum, shape, source, assumption)`, and exposes `periodShape` provenance (`source`, `shape`, `stratumKey`, `assumption`, `fallbackApplied`, `fallbackReason`, `zeroWeightPeriods`, `periodOrder`, `periodMaxMinutes`, `rescaledRegulationQuarters`). Optional `include_period_profiles=False` omits profiles without losing total invariants.
- Documented cap behavior is preserved: origin-valid cap clips total exposure (regulation first, then remaining overtime headroom), keeps positivity (including caps below the normal positive floor), updates `gameMinutes = regulation + overtime`, and appends `|documented_cap_applied` only to actually capped draws. Cap provenance records `capAppliedToDraws`/`capDrawCount`/assumption as before.

### 3.3 Real-component seam and downstream protection (`ml_components_real.py`)

- Added `validate_real_exposure(exposure, case, *, label="minutes", draw_count=None, seed=None)` returning `(unchanged_exposure, report)`; it validates the shared contract, physical bounds via `ml_minutes.validate_minutes_exposure`, requested draw count, optional seed, case identity fields, and attaches `adapterLabel` to the report for tracing.
- Wrapped both `RealMinutesHead.predict_exposure` and `RealBaselineExposureProvider.predict_exposure` with this seam. The validated exposure object is returned unmodified, preserving paired scenario IDs/digests.
- `RealShootingHead.predict_fragment` and `RealCountsHead.predict_fragment` validate the exposure before invoking the fitted task-5/task-6 models (impossible exposure raises before any model call) and verify every returned field has length equal to the exposure `drawCount`.
- `test_ml_components_real.py` resolves read-only fitted artifacts from `PART2_REAL_HEADS_ARTIFACT_ROOT`, then local default, then the main repo read-only artifacts path, skipping only if none exist; this keeps the isolated track testable without copying fitted artifacts.

## 4. Shared A16a exposure contract seam and own fixture

The shared A16a scoring/exposure fixture/manifest directories were empty at implementation time (`.../fantasy-projections-p2-shared-20261220-073300/{contract,fixtures}` had no published fixture; A16a track had no implementation artifacts), so this track did not modify `ml_replay.py` or any shared contract file and implemented against the existing `MLReplay` `shared-exposure-1` contract plus the A05 physical rules.

Own contract fixture/scenarios are deterministic and generated from the existing candidate/audit paths (`build_minutes_fixture_package`, `run_audit_cases`, and `RegulationOvertimeExposureTest`), with `EXPOSURE_CONTRACT_VERSION="shared-exposure-1"`, `EXPOSURE_RNG_STREAM="part2-task4-minutes-exposure-1"`, deterministic seeds and `caseId::draw::NNNN` scenario IDs. They exercise normal, whole-game fallback/truncation, required multi-OT support, exact/near-48, very short, cap, and zero/partial-invalid quarter-shape scenarios.

Integration seam for A16a/A09a/A09d:

1. Use `ml_minutes.validate_minutes_exposure` (or `ml_components_real.validate_real_exposure` for real adapters) in addition to `ml_replay.validate_exposure_fixture` whenever consuming exposure fixtures; the shared validator alone does **not** assert `regulation <= 48`, quarter `<= 12`, regulation-quarter sum, OT column alignment, or `OT >= total - 48`.
2. Preserve the shared required fields and deterministic replay metadata; the A05 validator accepts both the raw fixture and `{"exposure": fixture}` wrapper and returns `exposure` unchanged.
3. Expected shared additions if the A16a contract manifest is updated: document/assert `0 < regulationMinutes <= 48`, `overtimeMinutes >= 0`, `gameMinutes == regulationMinutes + overtimeMinutes`, `overtimeMinutes >= gameMinutes - 48` for totals > 48, optional `periodProfiles` bounds `[0,12]` per regulation quarter plus exact quarter sum/OT alignment, and the whole-game fallback provenance/flag names recorded above. No shared-file patch is supplied by A05 beyond this documented seam.

## 5. Verification

### 5.1 Direct and scenario verification

`py_compile` on the four changed Python files: **OK**.

Targeted modules (`PYTHONPATH=. .../python -m unittest fantasy_projections.test_ml_minutes fantasy_projections.test_ml_components_real -v`): **Ran 35 tests in 8.330s — OK** (9 new `RegulationOvertimeExposureTest` tests + 3 new real-component seam/alignment tests; all existing tests pass). The exact scenarios and assertions covered:

| Requirement | Verified behavior/result |
| --- | --- |
| Direct 49 min / 0 OT quarter profile | Baseline raises exact `ValueError`; new direct `_quarter_profiles([49],[0],equal)` and `rescale_regulation_quarters_batch([49],...)` raise `ValueError` (no silent 48 sum). |
| Whole-game 49 with zero sampled OT, no observed support | Truncated to `game=48`, `regulation=48`, `overtime=0`; `truncatedDraws=1`, `truncatedFromMinutes=[49]`, fallback flag + truncation source flag recorded; physical validator passes. |
| 48 exactly / near-48 precision | `48.0` -> `48=48+0`, quarters `[12,12,12,12]`; `47.999999999999` preserved; `48.00000000000001` treated above 48 and truncated to 48; 2500-draw invariants pass. |
| 55 in compatible multiple OT | With observed earlier support `(5, 10)`, 55 requires `OT >= 7`, only 10 is compatible -> `55 = 45 + 10`, quarters sum 45, OT profile 10; 58 -> `48 + 10`; 59 requiring `OT >= 11` truncates to 48+0 when unsupported. |
| Very short appearance | `0.001` -> positive `regulation=game=0.001`, OT 0; with 100% sampled prior/donor OT, short draws remain positive and identities hold. |
| Zero/partial/invalid quarter shape | Missing, zero-sum, negative, short, NaN and partial mapping shapes normalize to equal `[0.25]*4` with explicit fallback reason/source; valid multiple-zero shapes `[0.6,0,0.4,0]` and `[0,0,0.5,0.5]` retain zero-weight provenance `[1,3]`/`[0,1]` while quarters stay `[0,12]` and sum to regulation. Omitted profiles validate totals (`periodProfiles=null`). |
| Strict cap | Cap 18 caps total exposure to ≤18 with `capAppliedToDraws>0` and cap flags; cap 0.5 stays positive and ≤0.5; origin-valid/ future-ignored cap semantics preserved. |
| No earlier donors | Same-day/future donor aggregate is ignored -> prior/no-earlier status, `observedSupport=false`, >48 draws truncate to 48; moving donor to strictly earlier date yields observed support and a valid 55-minute draw with 10 OT. |
| Earlier observed support inference | Minimal legacy donor dict with non-prior donor source flag supports 55/10; static prior pool source never qualifies even with legacy source flag. |
| Thousands of draws | 2,500 whole-game draws (random 0.05..60 plus special 49/48/55/58/59/0.001/near-48): all regulation in `(0,48]`, OT≥0, total identity, `OT >= total-48` above 48, all quarter profiles finite/nonnegative/≤12 and sum to regulation; RNG/digest repeat deterministically, different seed differs. |
| Real downstream alignment | 2,500 real fitted-head draws: shooting fragment and counts fragment pass shared validation, all fields aligned to `drawCount`, exposure unmodified/digest preserved, scenario ID pattern preserved; impossible exposure rejected before shooting/counts model calls (stub call counts 0). |
| Learned and historical providers | Both `MinutesBoostedCandidate` and `CurrentMinutesDonorCandidate` fitted on restored-style whole-game outcomes (`target_mode=whole_game_minutes_fallback`) produce 64 valid/invariant-checked draws, max total ≤48, truncation provenance/count recorded and deterministic digest; `RealBaselineExposureProvider` synthetic fit test passes the same seam. |
| Deterministic paired streams / scenario IDs | Repeated calls with same case/draw_count/seed produce identical digest and scenario IDs; high-level default cap/replay/existing contract tests pass; extra RNG stage is explicit in provenance. |

### 5.2 Full test suite

Command used the merge-report 17-module explicit list (unittest discovery is not used because the package directory is not an importable discovery start), cwd track root, `PYTHONPATH=.`, pinned venv/env:

- In the pristine isolated track (empty `implementation/`), **484/485 passed; 1 failure** in `test_form_replay.ReplayRunnerTest.test_run_replay_short_circuits_unavailable_holdout_without_fitting` because the frozen `implementation/part-1-task-1-predeclaration-20261219-180746.md` is absent from the track copy (`sha256Matches=false`). Reproduced identically against the read-only baseline (single test failure) — pre-existing isolated-copy environment gap, unrelated to A05.
- With the frozen Part I predeclaration staged temporarily into the track `implementation/` only for the run (copied read-only from main; SHA-256 `4d7474c54149644c774c82daab94b85c2b4b54edc0a7379677e3cbc163f5c966`, removed afterward): **Ran 485 tests in 40.066s — OK**.

### 5.3 Task-7 real-head ablation rerun and 27-case resolution

Reran the production evaluator logic via a temporary copy of `/home/aether/Documents/fantasy/fantasy-projections/implementation/scripts/eval_task7_real_heads.py` whose only change was repointing its `ROOT` constant to the A05 track (all evaluation/scoring/cohort logic unchanged), invoked by a thin wrapper that preloaded the track `ml_minutes.py` and supplied explicit read-only shared-dataset, main fitted-artifact and task-2 reference paths; output/temp only under `/tmp/opencode/a05-task7`. Final run exit 0 (`elapsedTotalSeconds=275.841`), `drawCount=320`, cohort **1268 cases / 1268 distinct outcomes / 7 week blocks**, dataset manifest SHA-256 `a8614d05e43d4a95332182bb51cdac117fd35ba358cc35909cef03026843eb5b`, scoring version `37f110a6426b573b`.

All five arms scored the full 1268-case cohort with `excludedPredictionCases=0` and `excludedReasons={}`; the prior 27 cases are all present, identity/order identical to the prior cohort, and both affected ablations now have finite score draws for all 27 (no missing/excluded identities).

| Arm | Prior scored/excluded | Prior CRPS | New common-1241 CRPS | New all-1268 CRPS | New all Brier / cov50 / cov80 |
| --- | --- | --- | --- | --- | --- |
| `independent_heads__shooting_only` | 1241 / 27 | 3.5745140669 | 3.5745140169 (1241) | **3.5924106322** (1268) | 0.1188956873 / 0.442429 / 0.712145 |
| `independent_heads__non_shooting_only` | 1241 / 27 | 3.6739981590 | 3.6739989373 (1241) | **3.6905265501** (1268) | 0.1246408765 / 0.462934 / 0.742902 |
| `independent_heads__combined` (unchanged, all 1268) | 1268 / 0 | 3.2680320490 | — | 3.2680320490 | 0.1091312810 / 0.459779 / 0.745268 |
| `independent_heads__minutes_only` (unchanged, all 1268) | 1268 / 0 | 3.8397653631 | — | 3.8397653631 | 0.1326037251 / 0.459779 / 0.769716 |
| `residual_dependence__combined` (unchanged, all 1268) | 1268 / 0 | 3.2697379289 | — | 3.2697379289 | 0.1091244574 / 0.458202 / 0.740536 |
| `recent_empirical_baseline` (reference) | 1268 / 0 | 3.381064 | — | 3.381064 | 0.112349 / 0.4409 / 0.7319 |

Interpretation:

- Both previously failing ablations now resolve the **exact 27 `invalid_output:ValueError: unable to rescale regulation quarter profile within bounds` exclusions** as usable scored cases (0 excluded, 0 fallback). Common-case metrics for the original 1241 cases are essentially reproduced (shooting-only CRPS delta `-5.0e-8`; non-shooting-only `+7.8e-7`, attributable to the intentional >48 physical fallback on rare draws that previously passed only via the unverified static OT prior); all-eligible metrics are the new full 1268-case numbers above.
- Unrelated arms (`combined`, `minutes_only`, `residual_dependence__combined`) are numerically identical to the baseline artifacts. Task-7 source/head versions and candidate identities are unchanged; the gate/selection result remains `independent_heads__combined`, `activationAllowed=false`, `defaultForecastChanged=false`, and the same blockers (7 week blocks < 8; confirmation/holdout blocks pending; no activation). No default or activation change was made.

## 6. Patch apply, cleanup and handoff

- Patch: `implementation/goal-corrective-a05-patch-20261221T085813Z.diff`, 1,862 lines / 94,855 bytes, SHA-256 `af303ae447dddac16fae6c32bfa262d004a4b810928df459e218c4b143480722`.
- Patch apply check in `/tmp/opencode/a05-apply-check` (baseline source copy made writable only in temp): `patch -p1 --dry-run` and `patch -p1` cleanly patched all four files; `cmp` confirmed byte-identical to track; `py_compile` OK; `test_ml_minutes` + `test_ml_components_real` in the applied copy (with read-only artifacts env pointing at main) **Ran 35 tests — OK**.
- Temporary directories/files (`/tmp/opencode/a05-*`) used for reproduction, task-7 output/logs, patch apply check and test logs were removed before handoff. No DB copy was needed or created.
- Reproduce verification from the track root:

```bash
PY=/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 JOBLIB_NUM_THREADS=2
cd /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-a05-20261221-022627
PYTHONPATH=. "$PY" -m unittest fantasy_projections.test_ml_minutes fantasy_projections.test_ml_components_real -v
```

## Appendix A — exact prior 27 omitted task-7 cases (all now scored; identities unchanged)

All 27 are played-verified development cohort cases (23 players, 23 games; target dates 2026-10-23..2026-11-30; actual minutes 0.975..42.335). The reconstructed cohort set/order (`1268` IDs) matches the prior cohort exactly, and all 27 appear in the new shooting-only/non-shooting-only score-draw archives.

```text
caseId                                                              | outcomeId                       | actualMinutes
2026-10-22T12:00:00+00:00|2026-10-23|1628404|0022600008             | 2026-10-23|0022600008|1628404 | 36.0266666667
2026-10-22T12:00:00+00:00|2026-10-23|1642860|0022600097             | 2026-10-23|0022600097|1642860 | 0.975
2026-10-22T12:00:00+00:00|2026-10-23|1630581|0022600099             | 2026-10-23|0022600099|1630581 | 24.5666666667
2026-10-25T12:00:00+00:00|2026-10-26|1629639|0022600123             | 2026-10-26|0022600123|1629639 | 32.465
2026-10-25T12:00:00+00:00|2026-10-26|1631172|0022600123             | 2026-10-26|0022600123|1631172 | 2.8333333333
2026-10-25T12:00:00+00:00|2026-10-26|1641718|0022600126             | 2026-10-26|0022600126|1641718 | 32.8833333333
2026-10-28T12:00:00+00:00|2026-10-29|1628378|0022600144             | 2026-10-29|0022600144|1628378 | 33.0333333333
2026-10-28T12:00:00+00:00|2026-10-29|201935|0022600144              | 2026-10-29|0022600144|201935  | 36.4166666667
2026-10-31T12:00:00+00:00|2026-11-01|1628369|0022600154             | 2026-11-01|0022600154|1628369 | 34.4016666667
2026-10-31T12:00:00+00:00|2026-11-01|1630202|0022600154             | 2026-11-01|0022600154|1630202 | 26.9516666667
2026-10-31T12:00:00+00:00|2026-11-01|1642865|0022600156             | 2026-11-01|0022600156|1642865 | 33.9
2026-11-04T12:00:00+00:00|2026-11-05|1628415|0022600187             | 2026-11-05|0022600187|1628415 | 29.0366666667
2026-11-07T12:00:00+00:00|2026-11-08|1630581|0022600196             | 2026-11-08|0022600196|1630581 | 33.5333333333
2026-11-07T12:00:00+00:00|2026-11-08|1629631|0022600202             | 2026-11-08|0022600202|1629631 | 31.1666666667
2026-11-13T12:00:00+00:00|2026-11-14|1630163|0022600235             | 2026-11-14|0022600235|1630163 | 29.8466666667
2026-11-16T12:00:00+00:00|2026-11-17|1629029|0022600256             | 2026-11-17|0022600256|1629029 | 42.335
2026-11-19T12:00:00+00:00|2026-11-20|1631217|0022600043             | 2026-11-20|0022600043|1631217 | 30.4
2026-11-19T12:00:00+00:00|2026-11-20|1629614|0022600045             | 2026-11-20|0022600045|1629614 | 25.7166666667
2026-11-19T12:00:00+00:00|2026-11-20|1630595|0022600046             | 2026-11-20|0022600046|1630595 | 35.7333333333
2026-11-22T12:00:00+00:00|2026-11-23|1631217|0022600287             | 2026-11-23|0022600287|1631217 | 35.2
2026-11-22T12:00:00+00:00|2026-11-23|203944|0022600291              | 2026-11-23|0022600291|203944  | 34.6
2026-11-22T12:00:00+00:00|2026-11-23|1627832|0022600294             | 2026-11-23|0022600294|1627832 | 30.6333333333
2026-11-22T12:00:00+00:00|2026-11-23|1629631|0022600296             | 2026-11-23|0022600296|1629631 | 38.3833333333
2026-11-26T12:00:00+00:00|2026-11-27|1630559|0022600071             | 2026-11-27|0022600071|1630559 | 36.15
2026-11-29T12:00:00+00:00|2026-11-30|1631217|0022600312             | 2026-11-30|0022600312|1631217 | 29.7833333333
2026-11-29T12:00:00+00:00|2026-11-30|1643407|0022600312             | 2026-11-30|0022600312|1643407 | 33.4183333333
2026-11-29T12:00:00+00:00|2026-11-30|1627734|0022600318             | 2026-11-30|0022600318|1627734 | 15.7833333333
```
