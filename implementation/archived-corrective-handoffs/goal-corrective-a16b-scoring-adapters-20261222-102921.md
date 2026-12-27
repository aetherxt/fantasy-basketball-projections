# A16b — Experimental scoring adapters — implementation report

- **Assignment:** A16b — Experimental scoring adapters (`plan/corrective-audit/scoring-line-integrity.md`).
- **Track (only writable area):** `fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-a16b-20261221-022627`.
- **Frozen baseline (read-only):** `fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-20261221-022627` (`runStamp=20261221-022627`, `frozenAtUtc=2026-12-21T02:26:27.950870+00:00`).
- **Baseline DB:** SHA-256 `28b9d07a1a2c5fe6a1c858c5ba2374b116fd650cbea5a48286b108bc3926a1c7`, size `77225984`, mtime `2026-12-21 10:26:27.700438271 +0800`; verified unchanged before/after all work. Main raw DB SHA-256 `9db32d971b175486f56f3b6ee711ff2df8b60e0a9b5e7d18ce0d271f95474a03` unchanged.
- **Generated (UTC):** `2026-12-22T10:29:21Z` (`20261222-102921`).
- **Status:** Complete for the A16b slice. Canonical scoring-line/whole-draw validation and aligned fractional minutes are wired through the A03 provider/rescore/export adapter, replay baseline/comparator scoring, forest export line-key alignment, and new composer/real-head/forest/ensemble import/rescore adapters. No scoring rule definitions, default forecast behavior or DB schema changed; no fold fitting/refit, winner selection or activation performed.
- **Unified owned-slice patch:** `implementation/goal-corrective-a16b-patch-20261222-102921.diff`
  - 6 owned files (`4` modified, `2` new); 2,306 lines / 120,234 bytes; SHA-256 `4ad1e000aaebe9383f4b48dea77272514f4cb69d1e074de77ca3e43b19fea892`.
  - Apply base: frozen baseline with dependencies integrated in required order **A01a → A16a → A03a → A03b (excluding model.py; A03a model.py supersedes provisional A03b model) → A04a**. The patch contains only the A16b slice relative to that dependency-integrated tree (not dependency edits). `git apply --check`/`git apply` passed both on the dependency-integrated tree and on dependency-integrated + A04b patch; result matched the track's owned files byte-for-byte.
  - Track `fantasy_projections/` contains the dependency-integrated source plus this owned slice for test execution only (same handoff model as A04b); the patch excludes `implementation/`, `data/`, `__pycache__/`, artifacts and dependencies.
- **New acceptance tests:** `fantasy_projections/test_ml_scoring_adapters.py` (11 tests; SHA-256 `c895caf45d14c16960d9b9b9a52f7f294593a60eb86576f675bc208a19f3e939`).

## 1. Changed files, adapters and functions

| File | Change | SHA-256 |
| --- | --- | --- |
| `fantasy_projections/ml_scoring_adapters.py` (new, 547 lines) | A16b export/import/rescore adapters: `validate_and_rescore_draws`, `verify_components_predictions_export` / `load_components_predictions_export`, `verify_forest_development_export`, `verify_real_heads_predictions_export` / `load_real_heads_predictions_export`, `rescore_ensemble_case_output`, `verify_ensemble_case_output` | `75307e03229ef55e3758b7db2ed19f012d391eb89367fa9d166a7921243042cb` |
| `fantasy_projections/replay_origin.py` (+200/−43) | A03b provider/export/rescore adapters delegate to A16a `scoring_line`: `_scoring_line_module`, `_normalize_pe_complete_fields`, `_normalize_minutes`, `rescore_complete_lines`, `rescore_provider_output`, `validate_provider_output`, `ReleasedProductionComparatorProvider.predict` (A03a export schema + canonical validation gating and metadata propagation), `validate_comparator_export` (canonical line/minutes/stored-score and alternate-scoring rescore consistency) | `38f06490b75c2d0749c007ad28e23a8dc11a44396bae18bf2d156475bfcfe97f` |
| `fantasy_projections/ml_replay.py` (+149/−37) | Legacy artifact version policy reconciled across A01a/A16a/A04b; `_released_reference_predict` uses canonical whole-box + aligned minutes `score_box_arrays`, requires production A03a schema/canonical validation metadata, rejects invalid/missing minutes explicitly; `_baseline_predict` restores `providerFields`, `configuration`, `rescoringAvailable`, `rescoredWithMinutes`, `rescoreSource`, structured unavailable handling, canonical box/minutes rescore | `0a4c6e1954188a390164d9cfcf92d9824d6c0ab1e65d226618c44f4998a6b3eb` |
| `fantasy_projections/ml_forest.py` (+3/−1) | `export_development_fold_lines` `intern_line` dedup key uses exact `float(minutes)` instead of `round(..., 6)` so distinct fractional donor exposures are never merged | `18146b20f1669ff3b94bef21cd0dd557cbd5be74888d803e709cd4c36fe4dbcc` |
| `fantasy_projections/test_ml_prediction_contract.py` (+15/−9) | Dependency alignment only (A04a test data vs A16a strict validator): pass `minutes` to `make_outcome` rather than placing it in `boxScore`; coherent points/shooting lines; dynamic `mc.COMPOSER_VERSION` expectations | `7442f1cb10c4eb51fb3ab4ff8d67ddf232040314ac5ac1840b760c4ec8182638` |
| `fantasy_projections/test_ml_scoring_adapters.py` (new, 1000 lines) | 11 acceptance tests covering all A16b requirements | `c895caf45d14c16960d9b9b9a52f7f294593a60eb86576f675bc208a19f3e939` |

### Adapter behavior

- **Direct outcome/training target:** relies on A16a `ml_features`/`ml_direct` canonical contracts (unchanged here): complete 16-count line plus separate fractional minutes; `score_outcome` returns exactly `42.5` for the 32.5-minute 10-point row under `{"min":1,"pts":1}` (and `48.8` under canonical minute-weighted rules), missing minutes explicitly unavailable under minute rules, score-only outputs never invent minutes/boxes and reject rescore under different weights. Training-label builder target verified at `42.5`; missing-minute rows counted `missing_minutes`.
- **A03b provider/export/replay:** `_normalize_pe_complete_fields` delegates to `scoring_line.resolve_box_arrays` (aliases/conflicts, nonnegative integral counts, two-point inequality, points/rebound/miss/derived identities, `min` rejected inside counts). `_normalize_minutes` delegates to `validate_minutes_array` with minute-required configs raising typed `missing_minutes`. `rescore_complete_lines` delegates to `score_box_arrays` with each draw's aligned minutes (exact Decimal/half-up/negative/bonus behavior). `validate_provider_output` rejects `canonicalValidationValid=False`, unsupported export schema, score-only invented minutes, and verifies stored scores canonically. Production provider requires A03a `exportSchemaVersion="a03a-released-score-export-2"` and `lineValidation.valid is True` (missing counts keep priority reason `MISSING_REQUIRED_COUNT_EVIDENCE`), propagates validation/schema metadata into coverage/flags/lineEvidence; legacy/invalid exports become explicit unavailable. `validate_comparator_export` verifies stored scores vs canonical rescore and alternate-scoring entries vs canonical alternate rescore; score-only views omit boxes/minutes.
- **Baseline/replay scoring:** `_released_reference_predict` validates provider lines/minutes canonically, uses `score_box_arrays`, requires production schema/canonical flags, rejects score-only invented minutes/mismatch. `_baseline_predict` restores provider/baseline compatibility metadata lost in the rough dependency union (`providerFields`, `configuration`, `rescoringAvailable`, `rescoredWithMinutes`, `rescoreSource`), handles structured unavailable/excluded baseline output explicitly, and validates/rescores complete lines with their own minutes (missing minutes for minute rules raise `missing_minutes`).
- **Forest:** A16a dependency already wires donor validation, `poolMinutes`, version-keyed score cache, donor-indexed reconstruction, float64 `lineMinutes`, stored primary/alternate/minute line scores and `verify_development_export`. A16b fixes export line dedup to preserve exact fractional minutes and adds adapter version/verification wrapper.
- **Composer/real-head/ensemble:** A16a dependency already pairs count arrays with aligned fractional minutes through composer/head/ensemble sampling and export validation. A16b adds import/verify/rescore adapters for fixture-composer and real-head exports (hash/file checks, version rejection, all-draw complete-line validation, independent rescore under primary/alternate/minute configs with exact per-draw minutes, override-row coherence, line-score verification) and ensemble output rescore that rejects score-only rescore/invented minutes while preserving calibration-index alignment.
- **No version constants changed in this slice** because dependencies already bumped all affected compatibility versions (enforced by our adapters): `ml_replay` `part2-task1-ml-replay-2` / `...candidate-output-2` / `...artifact-2`; direct `part2-task2-direct-quantile-2` / `...artifact-2`; forest `part2-task3-...-2` including `development-lines-export-2`; composer `part2-task7-components-2` / `...fixture-predictions-2`; real-head `part2-task7-real-heads-2` / `...real-head-predictions-2`; shooting `part2-task5-shooting-2` / `...artifact-2`; counts `part2-task6-ml-counts-2` / `...counts-2`; ensemble `part2-task8-ensemble-2` / weights/calibration/input/bundle `-2`; A03a export schema `a03a-released-score-export-2`. A03b wire contract stays `released-comparator-provider-1` / `released-comparator-export-1` / `released-score-lines-1`. Old export/cache versions (`...predictions-1`, `...real-head-predictions-1`, `...development-lines-export-1`, authoritative legacy `part2-task1-artifact-1`, provisional A03b research schema) are rejected with re-export/unavailable messaging.

## 2. Before/after reproduction

| Path | Before (baseline / rough dependency union) | After (A16b integrated) |
| --- | --- | --- |
| Direct outcome 32.5-min, 10-pt row under `{"min":1,"pts":1}` | counts-only `10.0` in baseline `ml_features.score_outcome` (A16a fixed contract) | `42.5` exact in `score_outcome` and `_collect_training_arrays` target `y[0]`; missing minutes → explicit unavailable / `missing_minutes`; canonical minute rule `48.8` |
| A03b provider complete lines with impossible `FGM=5,FGA=5,3PM=0,3PA=4,PTS=10` | `_normalize_pe_complete_fields` accepted it (no two-point inequality/minutes cap/derived checks) | rejected via `scoring_line.resolve_box_arrays` (`two_point_makes_exceed_attempts`); production provider exports unavailable `INVALID_COMPLETE_LINE_EVIDENCE` |
| Provider minute rule with missing `minutesDraws` | `rescore_complete_lines`/`rescore_provider_output` scored counts only | raises `missing_minutes`; provider path becomes `released_provider_missing_minutes`, explicit unavailable/fallback failure |
| Production provider consuming provisional/legacy research export | accepted lines without A03a validation schema/flags | refused `UNSUPPORTED_RESEARCH_EXPORT_SCHEMA_VERSION` / `CANONICAL_LINE_VALIDATION_FAILED`; A03a-valid export exports canonical flags and rescoring metadata |
| `_baseline_predict` released-provider/box path | missing `rescoringAvailable`, `rescoredWithMinutes`, `providerFields`, `configuration` (A03a/A03b tests failed) | fields restored; baseline coverage `providerCaseCounts`/rescoring counters correct; exact canonical rescore incl. minutes |
| Forest export same counts, minutes `20.0` vs `20.0000004` | rounded dedup key merged them | exact float key keeps 2 lines, float64 exact minutes, `maxMinuteLineScoreDiff=0.0`, minute rescore exact |
| Composer/real-head export import/rescore | no adapter verification/rescore API | `verify_*`/`load_*` validates hashes/version/lines/minutes and independently rescores every draw under primary/alternate/minute configs; legacy versions rejected |
| Legacy artifact load (A01a/A16a/A04b conflict) | A01a rejected all v1; A16a tests/real-head artifacts needed read-only load | authoritative/tampered v1 rejected with re-export note; intact-hash non-authoritative or no-fitManifest legacy v1 readable read-only for adapter identification/rescore, never origin-validated; real legacy head artifacts load and rescorer/export tests pass |
| Default/released forecast | unchanged | A03a fixture normal forecast canonical SHA-256 `9e6fa04adc69891cf48b08515694e8a008c791e1f436668857f9fc53a90a62a4` identical with/without research export; `model.VERSION=quarter-role-closing-6`, scoring versions unchanged; `model.py` untouched by A16b |

## 3. Tests, commands and results

All commands use `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python` with `OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2`, `PYTHONDONTWRITEBYTECODE=1`, focused on synthetic fixtures/temp directories; baseline DB untouched.

```bash
# py_compile (changed/new modules)
python -m py_compile fantasy_projections/ml_scoring_adapters.py \
  fantasy_projections/test_ml_scoring_adapters.py fantasy_projections/replay_origin.py \
  fantasy_projections/ml_replay.py fantasy_projections/ml_forest.py \
  fantasy_projections/test_ml_prediction_contract.py
# -> PY_COMPILE_OK

# A16b acceptance module (track)
python -m unittest fantasy_projections.test_ml_scoring_adapters -v
# -> Ran 11 tests in ~0.3s — OK

# Targeted integrated suites (track)
python -m unittest fantasy_projections.test_ml_scoring_adapters \
  fantasy_projections.test_ml_scoring_line fantasy_projections.test_released_score_export_a03a \
  fantasy_projections.test_replay_origin_a03b fantasy_projections.test_ml_prediction_contract \
  fantasy_projections.test_ml_replay fantasy_projections.test_ml_forest \
  fantasy_projections.test_ml_components fantasy_projections.test_ml_components_real \
  fantasy_projections.test_ml_direct fantasy_projections.test_ml_ensemble
# -> Ran 205 tests in 19.481s — OK

# Full suite (23 explicit test modules + pit_cutoff contract fixture test), track
# modules: test_advanced_stats test_form test_form_replay test_lead_calibration
# test_ml_components test_ml_components_real test_ml_counts test_ml_direct
# test_ml_ensemble test_ml_features test_ml_forest test_ml_minutes
# test_ml_prediction_contract test_ml_replay test_ml_scoring_adapters
# test_ml_scoring_line test_ml_shooting test_pit_cutoff_fixture test_projections
# test_released_score_export_a03a test_replay_origin test_replay_origin_a03b
# test_thresholds + fantasy_projections.fixtures.pit_cutoff.test_contract
python -m unittest $(ls fantasy_projections/test_*.py | sed 's#/#.#g; s#\.py$##') \
  fantasy_projections.fixtures.pit_cutoff.test_contract
# -> Ran 603 tests in 55.859s — 602 OK, 1 failure:
#    test_form_replay.ReplayRunnerTest.test_run_replay_short_circuits_unavailable_holdout_without_fitting
#    (pre-existing: frozen baseline omits implementation/part-1-task-1-predeclaration-20261219-180746.md)
#    All A16b/A16a/A03a/A03b/A04a/A04b target tests, real-head artifact tests and pit_cutoff contract tests pass.

# Fresh patch-apply check (dependency-integrated base + owned patch), full suite
python -m unittest $(ls fantasy_projections/test_*.py | sed 's#/#.#g; s#\.py$##') \
  fantasy_projections.fixtures.pit_cutoff.test_contract
# -> Ran 597 tests in 60.868s — 1 same pre-existing failure, 2 skipped (root real-head artifacts not on /tmp path)

# Patch apply checks
# dependency-integrated base:
git apply --check goal-corrective-a16b-patch-20261222-102921.diff && git apply ...
# -> APPLY_DEPBASE_OK; all 6 owned files byte-identical to track
# dependency-integrated base + A04b patch:
git apply A04b patch && git apply --check / git apply A16b patch -> A04B_PLUS_A16B_APPLY_OK
# targeted on dependency+A04b+A16b: Ran 108 tests in 3.952s — OK (skipped=1)
```

Fixture/source hashes used: A16a canonical fixture `4a8d93806a9e5cdf6e14ec7012858e946f8363afaa0ac308dbcf7361a73c2ad8` (package copy identical); A03a export fixture `d18a9410d2b444b1b1a8ed8d9d7c7743489bdf9717dbc4f51363d5c79fe911b1`; A03b provider fixture `ada4f0aa7be521baaaa257d47ca963e3c24f6b1e21accb808015b76a32c56b80`; all synthetic-only/not real evidence. A16b adds no fixture files and does not edit shared/fixture packages.

## 4. Remaining blockers and limitations

- **Pre-existing full-suite failure:** `test_form_replay.ReplayRunnerTest.test_run_replay_short_circuits_unavailable_holdout_without_fitting` (`predeclaration.sha256Matches=False`) reproduces on untouched baseline because frozen baseline omits `implementation/part-1-task-1-predeclaration-20261219-180746.md`; unrelated to A16b.
- **Real comparator package:** still blocked pending A01b final dataset/case freeze and A02a–A02b evidence; A03a/A03b remain reference-adapter complete for synthetic/fixture cases. No real-data comparison, winner selection or activation performed.
- **Dependency integration seam:** dependency patches A01a/A16a/A03a/A03b/A04a do not merge silently against each other (different snapshots); our patch base is the reconciled dependency-integrated tree described below. The test-data/version/legacy collisions documented by A04b §6 are resolved in this slice (legacy v1 read-only policy, `_baseline_predict` metadata restoration, coherent A04a test fixtures, dynamic composer version expectations).
- **A04b coordination:** A04b's patch modifies `ml_forest.py`, `ml_components.py`, `ml_components_real.py`, `ml_shooting.py`, `ml_counts.py`, `ml_ensemble.py`; A16b modifies only the `intern_line` exact-minutes key in `ml_forest.py` in a non-overlapping region and no A04b-owned source files. A04b does not include `test_ml_prediction_contract.py` in its patch, so our dependency-alignment hunks apply cleanly after A04b. Verified `git apply` + targeted tests on dependency base + A04b + A16b. A04b track contains manually reconciled copies of dependency-test files for its own execution; coordinator should apply owned patches to dependency-integrated base, not copy whole tracks over each other.
- **No fitting/activation:** no fold fits/refits were added; only tiny synthetic/fake head exports in tests. A07–A10 may fit/export only against these corrected versions/adapters.

## 5. Apply / integration instructions

1. Start from frozen baseline and integrate dependency patches in order: **A01a → A16a → A03a (model.py supersedes A03b provisional model.py; include its A03a tests/fixtures) → A03b excluding `fantasy_projections/model.py` → A04a**. Dependency patch hashes: A01a `249400a3...` (see track), A16a `c30884e6eee403010c4316a1ebbe862df43ce065c68cae292e82be1dadb6c8b8`, A03a `cb66dff3ce5fbfc43d31382855990d17433f58d079d997ce3f19fd0680fdda83`, A04a `0f1b67a4ddf5c0f4c6aaba804d846a93c8867dda0db3f25efec8c75070ae4fe7`, A03b `276e2f7d57b70b82da52af5141e28ad7e7673e14e66b0523c4611031b499a573`.
2. Reconcile dependency-test merge collisions if not already resolved: coherent A04a `test_ml_prediction_contract.py` fixtures (included in our patch), legacy v1 read-only policy (included in our `ml_replay.py` hunk), and A03b baseline metadata fields (included in our `ml_replay.py` hunk).
3. Optionally apply A04b `goal-corrective-a04b-patch-20261222-051526.diff` on the dependency-integrated tree (verified compatible with our patch in either order for source hunks; our patch's `test_ml_prediction_contract.py` alignment is required if A04b's patch alone leaves A04a tests failing).
4. Apply the A16b patch from the repository root (git binary-capable `git apply` recommended):
   ```bash
   git apply --check /path/to/implementation/goal-corrective-a16b-patch-20261222-102921.diff
   git apply /path/to/implementation/goal-corrective-a16b-patch-20261222-102921.diff
   ```
5. Re-run targeted and full suite commands from §3 with pinned venv and thread caps; verify `/tmp/opencode/a16b-*` cleanup and baseline DB SHA-256 unchanged.

All `/tmp/opencode/a16b-*` scratch directories/logs and `/tmp/opencode/a04b-revert.log` were removed after verification. No writes occurred to main, baseline, other tracks, shared contract/fixture directories, plan, or data; baseline DB hash/mtime/size unchanged.
