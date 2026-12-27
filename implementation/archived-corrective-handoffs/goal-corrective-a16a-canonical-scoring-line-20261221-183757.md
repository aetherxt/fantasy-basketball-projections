# A16a — Canonical scoring line and box validation

- **Generated (UTC):** `2026-12-21T18:37:57Z` (`20261221-183757`)
- **Assignment:** corrective goal **A16a — Canonical scoring line and box validation** in [`plan/corrective-audit/scoring-line-integrity.md`](../../../../plan/corrective-audit/scoring-line-integrity.md)
- **Track (only writable area):** `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-a16a-20261221-022627`
- **Baseline (read-only):** `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-20261221-022627` (`runStamp=20261221-022627`, frozen `2026-12-21T02:26:27.950870+00:00`)
- **Baseline DB hash:** `28b9d07a1a2c5fe6a1c858c5ba2374b116fd650cbea5a48286b108bc3926a1c7` (`77225984` bytes; verified unchanged before/after with unchanged mtime `2026-12-21 10:26:27.700438271 +0800`)
- **Key baseline source hashes:** `model.py` `ef1b976c736509ac9b35c01447e59f2429df45bec36db2f585e7b3c753c5583b`, `ml_features.py` `55189f7457d74649fd1386714dbe478124bdce50db3086129aaa0246ba1ec15c`, `ml_replay.py` `fb7d4c3c85d98e634f91445fe5d3d999988eaa35104ddb7f7062e0bd2483d440` (`model.py` unchanged in track)
- **Pinned Python:** `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python` with `OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2`
- **Unified patch against baseline (git binary-capable unified diff):** `implementation/goal-corrective-a16a-patch-20261221-183757.diff` (`19687` lines, `688777` bytes, SHA-256 `c30884e6eee403010c4316a1ebbe862df43ce065c68cae292e82be1dadb6c8b8`)
- **Fixture generator:** `implementation/goal-corrective-a16a-fixture-generator-20261221-170145.py`
- **No merge, no activation:** experimental candidates remain inactive; the released scorer/default forecast rules and versions are unchanged.

## Scope delivered

1. **Central canonical scoring-line contract** — new `fantasy_projections/scoring_line.py` importing only `model` (default/released forecast path never imports experimental modules or `scoring_line`).
2. **Minute-aware actual outcome reconstruction** in `ml_features.py`: `outcome_line_for_scoring`, `outcome_scoring_line`, `score_outcome`, `build_outcome_record` and fixture package validation/builder now use the central contract and preserve missing fields/minutes semantics.
3. **Three canonical league configurations** in `ml_replay.CANONICAL_LEAGUES`: existing `primary_sleeper` (`37f110a6426b573b`) and `alternate_weighted` (`4effbd2a355f2e82`) unchanged; new synthetic `minute_weighted` (`part2-task1-minute-weighted`, `cda6783d3aec2c7e`) with weights copied verbatim from shared A17a `alternate_minute_weighted`. Added `MINUTE_LEAGUE`, `MINUTE_WEIGHTS`, `MINUTE_SCORING_VERSION`, `canonical_league_for_scoring_label` (`minute`/`minute_weighted`), fixture `fixture_minute` league/dataset, and CLI `--scoring minute|minute_weighted`.
4. **Validator applied along regular paths, not just fixture construction:**
   - `ml_features.py`: outcome record/line/value scoring, missing discipline preserved as `None`, missing required minutes explicit unavailable (`None`) under minute rules.
   - `ml_replay.py`: `validate_exposure_fixture`, `validate_component_output`/`resolve_component_fields`, `validate_candidate_output`, `_baseline_predict`, `RecentEmpiricalBaseline` score cache (skips invalid lines and missing-minute rows for minute rules), `freeze_thresholds`, `run_replay` actual/prediction scoring; score-only restrictions and rescore rules.
   - `ml_forest.py`: donor validation (`validate_outcome_donor`), donor pool `poolMinutes`, donor-indexed line reconstruction, version-keyed `_pool_scoring_cache`, export/load with float64 `lineMinutes` and stored primary/alternate/minute line scores; `verify_development_export` centrally validates/rescores every exported line/draw under all three configs.
   - `ml_components.py`: composer output exposure/minutes pairing, central box validation/rescore, export validation under all three fixture leagues (`fixture_primary`, `fixture_alternate`, `fixture_minute`), `requiresMinutes` manifest metadata.
   - `ml_direct.py`: minute-aware training targets (`score_outcome`), missing-minute/invalid target exclusions, score-only output no-rescore restriction, development export minute actuals/no raw box lines/minutes.
   - `ml_ensemble.py`: component validation/rescore with aligned per-draw minutes, mixture sampling pairs each draw with the same component's minutes (never mean/other component), score-only never exposes/invents minutes/boxes and cannot be rescored, outcome actual scoring uses `outcomeMinutes` under minute rules, calibration metadata versions.
   - `ml_shooting.py` / `ml_counts.py`: minute-aware head outputs carry aligned `minutesDraws` and centrally rescored `scoreDraws`; fitted artifact legacy read-only versions accepted/restored.
   - `ml_components_real.py`: real-head/export path stores float64 aligned minutes and centrally validated/rescored draws; manifest `rescoreVerification` records supported configs and cache invalidation.
5. **Published fixture** for A05/A03a/A16b with README/SHA256SUMS in track and shared package, plus package copy for portable tests.

## Central contract field names, functions and validators

Module: `fantasy_projections.scoring_line` (public API in `__all__`).

**Constants:** `MIN_POSITIVE_MINUTES=0.001`, `REGULATION_MAX_MINUTES=48.0`, `PERIOD_MAX_MINUTES=12.0`, `MAX_WHOLE_GAME_FALLBACK_MINUTES=60.0`, `RECONCILIATION_TOLERANCE_MINUTES=0.05`, `COUNT_FIELDS` (16 `model.COUNTS`), `ALIASES` (`tpm->fg3m`, `tpa->fg3a`, `to->tov`, `trb->reb`), `DERIVED_FIELDS=("reb","fgmi","ftmi","dd","td","bonus_pt_40p","bonus_pt_50p","bonus_ast_15p","bonus_reb_20p")`, `ALLOWED_SCORING_FIELDS`, `PERIOD_PROFILE_KEYS=("q1Minutes","q2Minutes","q3Minutes","q4Minutes","overtimeMinutes")`.

**Canonical count fields (16):** `pts, fgm, fga, fg3m, fg3a, ftm, fta, oreb, dreb, ast, stl, blk, tov, pf, tf, ff`.

**Typed error:** `ScoringLineError(ValueError)` with `.code`. Representative codes: `minutes_in_count_line`, `invalid_count:<field>`, `unsupported_scoring_field`, `conflicting_alias_values`, `missing_required_scoring_fields`, `makes_exceed_attempts`, `three_point_fields_exceed_totals`, `two_point_makes_exceed_attempts`, `points_identity_failed`, `rebound_identity_failed`, `fgmi_identity_failed`, `ftmi_identity_failed`, `derived_field_mismatch`, `derived_field_dependency_missing`, `invalid_minutes`, `negative_minutes`, `nonpositive_minutes`, `nonfinite_minutes`, `minutes_exceed_cap`, `invalid_minutes_array`, `minutes_length_mismatch`, `missing_minutes`, `invalid_box_array`, `invalid_scoring_line`, `exposure_identity_failed`, `exposure_length_mismatch`, `period_exceeds_cap`, `period_profile_regulation_mismatch`, `period_profile_overtime_mismatch`, `period_profile_total_mismatch`.

**Functions:**
- `validate_minutes_value(value, *, label="minutes", allow_zero=True, max_value=MAX_WHOLE_GAME_FALLBACK_MINUTES, positive_minimum=None)` — finite real number (rejects bool/string/NaN/inf), nonnegative or positive per flag, no rounding, cap enforced.
- `validate_minutes_array(values, *, label="minutes", length=None, allow_zero=True, max_value=MAX_WHOLE_GAME_FALLBACK_MINUTES)` — aligned 1D float64 array, rejects booleans/object invalid/length mismatch/negative/non-finite/cap.
- `validate_scoring_line(line, *, require_complete=True, context="scoring line")` — rejects `min` in integer counts, unsupported fields, non-integer/negative/bool/non-finite counts, conflicting aliases; validates `FGM<=FGA`, `3PM<=3PA`, `FGM<=FTA`(FTM<=FTA), `3PM<=FGM`, `3PA<=FGA`, `FGM-3PM<=FGA-3PA`, points identity `pts = 2*fgm + fg3m + ftm`, supplied `reb=oreb+dreb`, `fgmi=fga-fgm`, `ftmi=fta-ftm`, `dd`/`td`, bonuses; returns canonical counts only (omits verified derived fields so released scorer recomputes them). `require_complete=False` returns only supplied canonical counts and never zero-fills missing fields.
- `resolve_box_arrays(box_score_draws, *, context="box score draws", require_complete=True)` — vectorized aligned canonical arrays, alias conflict rejection, `min` rejected, all physical/points/rebound/miss/derived identities across N draws; returns `{drawCount, fields, canonicalFields}`.
- `validate_exposure_arrays(game_minutes, regulation_minutes, overtime_minutes, *, period_profiles=None, tolerance=1e-6, profile_tolerance=1e-6, max_game_minutes=60.0, max_regulation_minutes=48.0, max_period_minutes=12.0)` — positive total/regulation, nonnegative overtime, aligned lengths, `game = regulation + overtime <= 60`, regulation `<=48`, optional five-period profiles each quarter in `[0,12]` reconciled with regulation/overtime/total; overtime preserved. Also used by `ml_replay.validate_exposure_fixture`.
- `requires_minutes(weights)` — True iff active scoring config includes `min`.
- `scoring_line_for_minutes(counts, minutes, *, require_positive=False, missing_ok=False)` — validates canonical counts then attaches validated fractional `min`; missing minutes raises `missing_minutes` unless `missing_ok`.
- `score_scoring_line(line, weights, *, minutes=None, context="scoring line")` — validates counts, requires/attaches minutes for minute configs, calls released `model.score` (preserves exact Decimal `ROUND_HALF_UP` and negative scores/bonuses).
- `score_box_arrays(box_fields, weights, *, minutes=None, context="box draws")` — validates aligned complete box arrays; non-minute integer-cent rules use exact int64-cent fast path matching `model.score`; minute/non-cent rules score every draw with `model.score` and that draw's own float minutes (never mean/rounded); missing minutes for minute rule raises `missing_minutes`; misaligned/mixed minutes reject.

**Outcome semantics (`ml_features`):**
- `build_outcome_record` preserves supplied values only (missing discipline/other fields remain `None`, never zero-filled); invalid supplied counts raise `ScoringLineError`; positive fractional minutes preserved verbatim.
- `outcome_line_for_scoring(outcome)` returns complete 16-count canonical line or `None`; rejects `min` inside `boxScore`, aliases/conflicts/invalid identities.
- `outcome_scoring_line(outcome, weights)` returns scorer-ready line with `min` only for minute rules; missing minutes under minute rule gives `None`; under non-minute rules returns counts without inventing `min`.
- `score_outcome(outcome, weights)` returns exact minute-aware score under minute rules, released counts-only score under non-minute rules, and `None` for unavailable/incomplete/missing-minute cases.

## Before/after reproduction

Synthetic row with coherent 10-point line (`fgm=4, fga=8, fg3m=1, fg3a=2, ftm=1, fta=2, oreb=1, dreb=3, ast=2, stl=1, blk=0, tov=1, pf=2, tf=0, ff=0`) and `min=32.5`, weights `{"min": 1.0, "pts": 1.0}`:

| Path | Result |
| --- | --- |
| Baseline `ml_features.score_outcome` (counts-only reconstruction) | `10.0` (bug, reproduced by `model.score(boxScore, {"min":1,"pts":1})` = `10.0`) |
| Released `model.score({**counts, "min": 32.5}, {"min":1,"pts":1})` | `42.5` |
| Corrected `ml_features.score_outcome(outcome, {"min":1,"pts":1})` | **`42.5` exactly** |
| Same row under canonical configs | primary `10.5`, alternate `21.9`, minute_weighted `48.8` |
| Impossible spec line `FGM=5 FGA=5 3PM=0 3PA=4 PTS=10` | rejected with `ScoringLineError.code == "two_point_makes_exceed_attempts"` |
| Duplicate/inconsistent derived/alias fields | rejected (`conflicting_alias_values`, `rebound_identity_failed`, `fgmi_identity_failed`, `ftmi_identity_failed`, `derived_field_mismatch`) |
| Decimal precision cases | `{min:0.1,pts:1}` at 32.25 min → `13.23` ROUND_HALF_UP; negative `{min:0.1,to:-1}` at 3.25 min → `-0.68` |
| Strict tie threshold 22.0 with draws `[22,22,22.01,22]` actual `22.0` | strict beat probability `0.25`, strict Brier `0.0625`; exact `22.0` does not beat `22.0` |

## Version / compatibility changes (cache invalidation)

- `ml_features`: `CONTRACT_VERSION=part2-task1-shared-contract-2`, `DATASET_VERSION=part2-task1-feature-dataset-2`, `OUTCOME_VERSION=part2-task1-outcome-record-2`, `FIXTURE_VERSION=part2-task1-fixture-2`; `FEATURE_VERSION` unchanged `pit-ml-features-1`.
- `ml_replay`: `REPLAY_VERSION=part2-task1-ml-replay-2`, `SPLIT_MANIFEST_VERSION=part2-task1-split-manifest-2`, `OUTPUT_CONTRACT_VERSION=part2-task1-candidate-output-2`, `ARTIFACT_CONTRACT_VERSION=part2-task1-artifact-2`; wire contracts `EXPOSURE_CONTRACT_VERSION=shared-exposure-1` and `COMPONENT_CONTRACT_VERSION=shared-component-1` unchanged; `LEGACY_ARTIFACT_CONTRACT_VERSIONS=("part2-task1-artifact-1",)` accepted read-only without rewriting manifests.
- `ml_forest`: six versions bumped to `-2` (`FOREST_CANDIDATE_VERSION`, `RAW_CANDIDATE_VERSION`, `BLEND_CANDIDATE_VERSION`, `FOREST_ARTIFACT_VERSION`, `FOREST_EXPORT_VERSION`, `RAW_SIMULATOR_VERSION`, `SYNTHETIC_AUDIT_VERSION` all `part2-task3-...-2`); in-memory donor score cache keyed by scoring version and cleared when pool replaced.
- `ml_components`: `COMPOSER_VERSION=part2-task7-components-2`, `CANDIDATE_VERSION=part2-task7-mock-fixture-2`, `PREDICTIONS_EXPORT_VERSION=part2-task7-fixture-predictions-2`; `HEAD_ADAPTER_CONTRACT=part2-task7-head-adapter-1`, `DEPENDENCE_CONTRACT=part2-task7-dependence-1` unchanged.
- `ml_direct`: candidate `part2-task2-direct-quantile-2`, schema `...artifact-2`, tuning `...tuning-2`, OOF `part2-task2-oof-2`, development export `part2-task2-development-score-draws-2`.
- `ml_ensemble`: `ENSEMBLE_VERSION=part2-task8-ensemble-2`, `WEIGHT_METADATA_VERSION=part2-task8-ensemble-weights-2`, `CALIBRATION_METADATA_VERSION=part2-task8-calibration-2`, `ENSEMBLE_INPUT_CONTRACT_VERSION=part2-task8-ensemble-input-2`, `SYNTHETIC_FIXTURE_VERSION=part2-task8-synthetic-fixture-2`, `BUNDLE_VERSION=part2-task8-component-bundle-2`.
- `ml_shooting`: `SHOOTING_VERSION/CANDIDATE_VERSION=part2-task5-shooting-2`, `ARTIFACT_VERSION=part2-task5-shooting-artifact-2`; `STREAM_VERSION=part2-task5-shooting-1` pinned; legacy `LEGACY_SHOOTING_VERSIONS=("part2-task5-shooting-1",)`, `LEGACY_ARTIFACT_VERSIONS=("part2-task5-shooting-artifact-1",)` loaded read-only.
- `ml_counts`: `MODULE_VERSION=part2-task6-ml-counts-2`, `CANDIDATE_VERSION=part2-task6-counts-2`; `ARTIFACT_KIND=part2-task6-count-head-artifact-1` unchanged; legacy `("part2-task6-ml-counts-1",)` / `("part2-task6-counts-1",)` loaded read-only; tuning/evaluation/fit-summary/fixture-predictions versions bumped `-2`.
- `ml_components_real`: `REAL_HEADS_MODULE_VERSION/CANDIDATE_VERSION=part2-task7-real-heads-2`, `REAL_HEADS_DEV_CANDIDATE_VERSION=part2-task7-real-heads-dev-2`, `REAL_EXPORT_VERSION=part2-task7-real-head-predictions-2`.
- Old cached scored arrays / count-only exports must be regenerated under these versions; legacy fitted artifacts are readable but not silently rescored with stale scores.

## Fixture publication

**Canonical scoring-line fixture** (`fixtureVersion=a16a-canonical-scoring-line-fixture-1`, synthetic-only labels, `notRealEvidence: true`):

- SHA-256: `4a8d93806a9e5cdf6e14ec7012858e946f8363afaa0ac308dbcf7361a73c2ad8` (identical bytes at all three locations)
- Track implementation package: `implementation/fixtures/a16a/canonical_scoring_line_fixture.json` + `README.md` + `SHA256SUMS` (verified `sha256sum -c SHA256SUMS`).
- Package copy (included in patch/tests): `fantasy_projections/fixtures/a16a/canonical_scoring_line_fixture.json`.
- Shared handoff copy: `../fantasy-projections-goal-corrective-shared-20261221-022627/fixtures/a16a/canonical_scoring_line_fixture.json` + `README.md` + `SHA256SUMS` (verified `sha256sum -c SHA256SUMS`; shared root README/SHA256SUMS untouched).
- Contents: 3 canonical scoring configs (`primary`, `alternate`, `minute_weighted` with `requiresMinutes` flags), probe configs (`{"min":1,"pts":1}`, decimal half-up, negative-minute), explicit defect reproduction block, 7 canonical complete lines paired with fractional minutes (32.5 defect, 32.25 precision, 40-pt triple-double bonuses/dd/td, 50-pt bonus, negative line, 53.5-minute overtime, zero-count 18.5-minute), accepted alias/derived example + 13 derived/alias rejection examples, 15 scalar rejection cases (including impossible two-point line), valid/invalid exposure bounds and five-period profiles, 4-draw whole-box aligned rescore arrays for all configs/probe, conditional-exposure 20/35-minute example, decimal half-up cases and strict tie block.

**Regenerated Part II task 1 fixture package** (3 leagues, `fixtureVersion=part2-task1-fixture-2`):

- `feature_fixture.json` SHA-256 `0a1460096e468e691182be6d6437fb939775abbb65312dc0c08143df34fd8aee`
- `feature_schema.json` SHA-256 `115f8a1bce441a985274b30082c0a36b3eaecc40890050878a0ab4162e223271`
- `exposure_fixture.json` SHA-256 `69ea41f1fe19a35fe5112c668f8cc3862226f1a9348fdfa9e762f8b6cce8cd7c` (unchanged)
- `component_output_example.json` SHA-256 `641f7a69693646460018809d3207e4c512d972457853ed27dc51cba992d00f69` (unchanged)
- `datasets/fixture_primary/`: cases `c5b66cd7...`, features `aaf7439c...`, manifest `4a22692d...`, outcomes `66b2d0e7...`
- `datasets/fixture_alternate/`: cases `47dd4d6c...`, features `aaf7439c...`, manifest `3cbf1001...`, outcomes `b4048855...`
- `datasets/fixture_minute/` (new): cases `cfaa33fa...`, features `aaf7439c...`, manifest `1328ffe4...`, outcomes `78c24892...`
- `README.md`/`SHA256SUMS` updated; `fixture_minute` league id `part2-task1-minute-weighted`, scoringVersion `cda6783d3aec2c7e`, weights equal shared A17a `alternate_minute_weighted` and `ml_replay.MINUTE_WEIGHTS`.

## Acceptance coverage (`fantasy_projections/test_ml_scoring_line.py`, 22 tests)

- **Central contract/fixture (4):** fixture hashes/checksums and every canonical/probe expected score recomputed through `score_scoring_line`/`model.score`; defect 42.5 exact; whole-line identities, two-point inequality, alias conflict, fractional/negative/bool/nonfinite counts, partial no-zero-fill, derived fields, minutes separate, box resolution; minutes validation, exposure bounds/profiles, `validate_exposure_fixture`, whole-box rescore fast path vs Decimal minute path, missing/misaligned minutes.
- **Features/fixture package (2):** outcome line/minute pairing, missing discipline preserved `None`, missing minutes unavailable under minute rule but counts-only non-minute, invalid rows typed rejection; 3-league fixture validation/datasets, A17a minute-weight equality, version bumps.
- **Replay/comparator (6):** canonical leagues/labels; candidate/component output validation, rescore under primary/minute with `allow_rescore`, wrong local scores, missing minutes, direct score-only restrictions, baseline box/score paths; `RecentEmpiricalBaseline` skips invalid/missing-minute outcomes under minute rule, explicit `None` fallback, non-minute compatibility, minute-aware `freeze_thresholds`; common `run_replay` actual-vs-candidate consistency (actual 48.8 vs candidate 0 → CRPS 48.8; matching → 0; missing-minute actual excluded), strict threshold Brier; legacy artifact read-only compatibility; released default path isolation (subprocess no experimental imports/sklearn), scorer versions/rules unchanged, existing primary/alternate parity, forecast calibration rank-index alignment with paired minutes, minute forecast parity.
- **Forest (2):** donor validator rejection reasons (impossible line, missing minutes, incomplete discipline; unverified discipline tagged not zero-filled), fractional pool minutes, version-keyed score cache/clear/roundtrip; development export lineMinutes float64 fractional preserved, `lineScoresMinute` exact, independent rescore of exported line table and every exported draw under all 3 configs, alignment with candidate donor indexing and cases sorted order.
- **Components (2):** conditional exposure from minutes head vs baseline exposure provider under minute weights (35 vs 20 minutes; scores rescored with own minutes, not other component); predictions export all 3 leagues independently rescored from boxes+minutes under all 3 configs and active-config parity.
- **Ensemble (2):** rescoreable box mixture with A 20-min/B 35-min draws keeps per-draw component minutes/boxes/scores aligned, rejects mean/no-minutes, validation/rescore under primary, calibration indices re-order aligned arrays; score-only minute bundle uses outcome minute actual 48.8, no box/minutes, rejects rescore/invented minutes, missing-minute component raises typed `missing_minutes`.
- **Direct (2):** minute-aware training array y exact `score_outcome` (including 32.5-minute defect), missing-minute/invalid box exclusions, tiny fit score-only output no box/minutes, rescore rejection; development export minute actual cents and sentinel for missing minute, no box/minute arrays, raw draws match candidate.
- **Heads/real export (2):** shooting and counts head minute outputs with aligned fractional minutes and central rescore; optional real-head export independent rescore of exported lineTable/draws with aligned minutes under all 3 configs and primary manifest line scores (passes when root artifacts available; skips cleanly when absent).

## Exact commands and results

All commands run from the track root with pinned Python and thread limits:

```bash
# Generate and self-check fixture
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
  /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python \
  implementation/goal-corrective-a16a-fixture-generator-20261221-170145.py
# -> fixture sha256: 4a8d93806a9e5cdf6e14ec7012858e946f8363afaa0ac308dbcf7361a73c2ad8
(cd implementation/fixtures/a16a && sha256sum -c SHA256SUMS)            # README.md: OK; canonical_scoring_line_fixture.json: OK
(cd ../fantasy-projections-goal-corrective-shared-20261221-022627/fixtures/a16a && sha256sum -c SHA256SUMS)  # both OK

# Compile changed/new source, tests and generator
/.../.venv/bin/python -m py_compile fantasy_projections/scoring_line.py \
  fantasy_projections/ml_features.py fantasy_projections/ml_replay.py \
  fantasy_projections/ml_forest.py fantasy_projections/ml_components.py \
  fantasy_projections/ml_components_real.py fantasy_projections/ml_direct.py \
  fantasy_projections/ml_ensemble.py fantasy_projections/ml_shooting.py \
  fantasy_projections/ml_counts.py fantasy_projections/__main__.py \
  fantasy_projections/test_ml_scoring_line.py fantasy_projections/test_ml_features.py \
  fantasy_projections/test_ml_replay.py fantasy_projections/test_ml_components.py \
  fantasy_projections/test_ml_components_real.py fantasy_projections/test_ml_direct.py
# -> PY_COMPILE_OK

# New targeted acceptance module
/.../.venv/bin/python -m unittest fantasy_projections.test_ml_scoring_line
# -> Ran 22 tests in 1.644s — OK

# Full suite (all modules in package)
/.../.venv/bin/python -m unittest fantasy_projections.test_advanced_stats \
  fantasy_projections.test_form fantasy_projections.test_form_replay \
  fantasy_projections.test_lead_calibration fantasy_projections.test_ml_components \
  fantasy_projections.test_ml_components_real fantasy_projections.test_ml_counts \
  fantasy_projections.test_ml_direct fantasy_projections.test_ml_ensemble \
  fantasy_projections.test_ml_features fantasy_projections.test_ml_forest \
  fantasy_projections.test_ml_minutes fantasy_projections.test_ml_replay \
  fantasy_projections.test_ml_scoring_line fantasy_projections.test_ml_shooting \
  fantasy_projections.test_projections fantasy_projections.test_replay_origin \
  fantasy_projections.test_thresholds
# -> Ran 495 tests in 47.878s — 494 pass, 1 failure:
#    test_form_replay.ReplayRunnerTest.test_run_replay_short_circuits_unavailable_holdout_without_fitting
#    assertion report["predeclaration"]["sha256Matches"] is False because
#    PREDECLARATION_PATH implementation/part-1-task-1-predeclaration-20261219-180746.md
#    is absent from both frozen baseline and track implementation directories.
#    Reproduced identically on untouched baseline (same one test FAILS, 0.023s),
#    so it is an environment/baseline packaging omission, not an A16a regression.

# Baseline DB unchanged check
sha256sum data/player-projections.sqlite3
# -> 28b9d07a1a2c5fe6a1c858c5ba2374b116fd650cbea5a48286b108bc3926a1c7
stat -c '%y %s' data/player-projections.sqlite3
# -> 2026-12-21 10:26:27.700438271 +0800 77225984

# Patch generated via temporary baseline-relative git repo in /tmp/opencode/a16a-patch-work:
#   copied baseline fantasy_projections only, initial commit; replaced with track
#   fantasy_projections excluding __pycache__; added implementation/fixtures/a16a;
#   git diff --cached --binary > patch (excludes implementation/data/__pycache__/artifacts)
# Patch verification in fresh baseline copy /tmp/opencode/a16a-apply-check:
git apply --check implementation/goal-corrective-a16a-patch-20261221-183757.diff  # APPLY_OK
git apply implementation/goal-corrective-a16a-patch-20261221-183757.diff
PYTHONPATH=/tmp/opencode/a16a-apply-check /.../.venv/bin/python -m unittest \
  fantasy_projections.test_ml_scoring_line                                # Ran 22 tests OK (1 skipped optional real-head artifacts)
PYTHONPATH=/tmp/opencode/a16a-apply-check /.../.venv/bin/python -m unittest \
  fantasy_projections.test_ml_features fantasy_projections.test_ml_replay # Ran 40 tests OK
```

Also verified no writes outside the assigned track, shared `fixtures/a16a/` and `/tmp/opencode/a16a-*`; baseline DB hash/mtime unchanged; shared root README/SHA256SUMS not edited by this track; `/tmp/opencode/a16a-*` temporary work/log directories cleaned after verification.

## Coverage, limitations and blockers

- **A17 discipline semantics:** missing discipline/other count fields are preserved as `None` by `build_outcome_record`, never zero-filled; scoring partial lines returns explicit unavailable (`None`), with `score_outcome` raising only for malformed supplied counts/minute values. No evidential classifier is duplicated here (A17a owns it).
- **Scorer rules unchanged:** `model.py` hash unchanged (`ef1b976c...`), `VERSION=quarter-role-closing-6`, `SIMULATION_SEED_VERSION=quarter-conditional-3`; primary/alternate scoring outputs and hashes unchanged; minute terms use existing released Decimal scorer behavior (not a new rule definition).
- **Real-head artifacts:** track-local `implementation/artifacts/part2` is absent by design; the optional real export test resolves root artifacts read-only from the repo when present and skips otherwise. Legacy fitted artifact loaders (`ml_replay`, `ml_shooting`, `ml_counts`) accept legacy versions read-only and preserve payload versions; cache invalidation is by version bump/regeneration, not automatic re-scoring of old exports.
- **Full-suite exception:** one pre-existing `test_form_replay` failure due the frozen baseline omitting `implementation/part-1-task-1-predeclaration-20261219-180746.md` (reproduced on untouched baseline). No A16a/ml/default-forecast tests fail.
- **A16b dependency:** A07–A10 fitting/export remains blocked until the corrected experimental scoring adapters (A16b) integrate these contracts; this assignment made no fold fits, exported no fitted candidates from real heads, activated no candidate and performed no merge.
- **Fixture scope:** all fixture rows/cases are synthetic contract data; only league scoring configuration metadata is real/canonical (primary Sleeper weights; minute weights verbatim from shared A17a). Do not import into production evidence or count toward coverage/release gates.

## Apply / integration instructions

1. From the baseline root (read-only reference), verify and apply the patch with git binary support:

   ```bash
   git apply --check /path/to/implementation/goal-corrective-a16a-patch-20261221-183757.diff
   git apply /path/to/implementation/goal-corrective-a16a-patch-20261221-183757.diff
   ```

   (Use `git apply` rather than plain patch for the regenerated gzip/npz fixture binary hunks.) The patch includes `fantasy_projections/` changes/tests/fixture package plus `implementation/fixtures/a16a/` fixture publication; it excludes `implementation/data/`, `__pycache__/` and `artifacts/`.

2. Verify fixture checksums:

   ```bash
   (cd implementation/fixtures/a16a && sha256sum -c SHA256SUMS)
   (cd fantasy_projections/fixtures/part2_task1 && sha256sum -c SHA256SUMS)
   ```

3. Run targeted and integration checks with the pinned venv and thread limits:

   ```bash
   export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
   /.../.venv/bin/python -m unittest fantasy_projections.test_ml_scoring_line
   /.../.venv/bin/python -m unittest fantasy_projections.test_ml_features \
     fantasy_projections.test_ml_replay fantasy_projections.test_ml_forest \
     fantasy_projections.test_ml_components fantasy_projections.test_ml_direct \
     fantasy_projections.test_ml_ensemble fantasy_projections.test_ml_shooting \
     fantasy_projections.test_ml_counts fantasy_projections.test_ml_components_real
   ```

4. For A16b adapters: import `scoring_line` from the shared package; use `mf.outcome_line_for_scoring`/`outcome_scoring_line`/`score_outcome` for actual targets, `sl.resolve_box_arrays` + `sl.score_box_arrays(..., minutes=aligned_minutes)` for whole draws, and `sl.validate_exposure_arrays`/`validate_exposure_fixture` for exposure; never place `min` inside integer count dicts/arrays, never average or round minutes, never invent minutes for direct score-only outputs, and reject rescoring of score-only outputs under different weights. Use `mr.CANONICAL_LEAGUES`/`MINUTE_WEIGHTS` or `fixture_minute` for minute-rule validation; regenerate any count-only caches/artifacts under the bumped versions.
