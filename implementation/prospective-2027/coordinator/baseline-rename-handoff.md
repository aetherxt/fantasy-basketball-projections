# Baseline rename migration handoff (Checkpoint 0)

Owner: `baseline-fix` (shared task `task-1`)
Scope: migrate live tests, live model code and live docs from the pre-rename package
name `fantasy_projections` to the current `model/` package, and repair the baseline
smoke/full suites without rewriting frozen/historical evidence or fixture bytes.

Related history:

- `f4b94e4` renamed `fantasy_projections/` -> `model/` and migrated only part of the
  live tree.
- `d84d5e8` is the Task 2 source commit recorded for historical verification of the
  Task 2 scripts and `implementation/evaluation-run-20261230/online-role-updates/source-hashes.json`.
  Those hashes describe the bytes at `d84d5e8`; they are not rewritten here.

## Outcome summary

| Check | Result |
| --- | --- |
| Baseline smoke set (before changes) | `Ran 142 tests in 197.253s`; `FAILED (failures=6, errors=4)` |
| Smoke set (after changes) | `Ran 163 tests in 219.657s`; `OK` (exit 0) |
| Focused fixtures/prospective | `model.test_fixture_integrity model.test_prospective_capture`: `Ran 65 tests in 16.396s`; `OK` |
| A03a released export | `model.test_released_score_export_a03a`: `Ran 14 tests in 0.789s`; `OK` |
| Fixture integrity CLI | `python -m model.fixture_integrity verify-a09c` exit 0; `verify` exit 0 |
| Full package-qualified suite (100 modules present at run start) | `Ran 2208 tests in 3012.604s`; `FAILED (failures=9, errors=2, skipped=5)`; all 11 are pre-existing non-rename failures (evidence below) |
| New modules added concurrently (`online_predict_timing`, `prospective_contract`, `prospective_eval`) | run separately: `4 tests OK` and `36 tests in 11.169s OK` |

All 10 baseline smoke failures were rename-caused (`No module named fantasy_projections`
from subprocess/importlib calls, plus the frozen implementation scripts that the
prospective-capture test imports). None were non-rename defects.

## Changed files and nature of edits

### 1. Broken compatibility symlinks (2)

- `tests/fixtures`: `../fantasy_projections/fixtures` -> `../model/fixtures`
- `tests/openapi.json`: `../fantasy_projections/openapi.json` -> `../model/openapi.json`

Both links were dangling after `f4b94e4`.

### 2. Tests (`tests/**`, 59 tracked test modules)

Replaced all `fantasy_projections` references with `model` (226 occurrences across 59
files): package imports, `from .` imports unchanged, subprocess
`[sys.executable, "-m", "model", ...]` invocations, `__import__("model....")`
/`importlib.import_module("model....")`, `mock.patch("model....")` targets,
`ROOT / "model"` paths, `sys.modules` lazy-import probes, and docstring paths.
Files changed:

```
tests/test_advanced_stats.py tests/test_api_contract.py tests/test_b07_finalization_idempotence.py
tests/test_c04_weekly_gate_binding.py tests/test_c05_decision_evidence_asof.py
tests/test_c15a_history_participation.py tests/test_c16c_replay_scoring_evidence.py
tests/test_closing_evidence.py tests/test_composer_evidence.py tests/test_discipline_and_starters.py
tests/test_evaluation_provenance.py tests/test_feature_revisions.py tests/test_final_coverage.py
tests/test_fixture_integrity.py tests/test_form.py tests/test_historical_opportunities.py
tests/test_history_aggregates_c15b.py tests/test_history_window.py tests/test_import_integrity.py
tests/test_lead_calibration.py tests/test_lock_in_evidence.py tests/test_ml_components_a09d.py
tests/test_ml_components.py tests/test_ml_core_source_completeness.py tests/test_ml_corrected_dataset.py
tests/test_ml_counts_oof.py tests/test_ml_counts.py tests/test_ml_direct_oof.py tests/test_ml_direct.py
tests/test_ml_ensemble.py tests/test_ml_forest_oof.py tests/test_ml_forest.py tests/test_ml_minutes_oof.py
tests/test_ml_minutes.py tests/test_ml_origin_universe.py tests/test_ml_replay.py
tests/test_ml_replay_runner.py tests/test_ml_scoring_line.py tests/test_ml_shooting_oof.py
tests/test_ml_shooting.py tests/test_model_readiness.py tests/test_online_cohorts.py
tests/test_opportunity_and_matchup_rates.py tests/test_periods.py tests/test_projections.py
tests/test_prospective_capture.py tests/test_publication_and_source_timing.py
tests/test_released_score_export_a03a.py tests/test_replay_context.py tests/test_replay_origin.py
tests/test_retention_utc.py tests/test_role_evidence.py tests/test_saved_forecast_reads.py
tests/test_schedule_import.py tests/test_scoring_inputs.py tests/test_source_coverage.py
tests/test_thresholds.py tests/test_training_source_provenance.py tests/test_weekly_grade_revision.py
```

Notable semantic points inside the mechanical rename:

- `tests/test_fixture_integrity.py`: `A09C_SOURCE`, synthetic source-manifest paths,
  `--changed-file` C07 manifest paths and CLI module names now use `model`/`model/`.
  The two frozen pit-contract test classes are loaded through a small helper
  (`_load_frozen_contract_tests`) that temporarily aliases the legacy top-level
  package name to the live `model` modules for the duration of the import, then
  removes the alias. Frozen bytes are not edited.
- `tests/test_released_score_export_a03a.py`: the embedded lazy-import probe now
  imports `model` and asserts `model.scoring_line` is loaded while `model.ml_*`
  modules stay lazy.
- `tests/test_prospective_capture.py`: the synthetic dirty critical path is now
  `" M model/model.py"`.
- `tests/test_ml_*`: lazy-import `-c` probes and `sys.modules` checks now use
  `model.*` module names.
- `tests/test_online_cohorts.py` and `tests/test_ml_shooting_oof.py`: docstring
  paths only.
- `tests/test_api_contract.py`: one rename edit (`["model", "leagues", *args]`);
  it also carries pre-existing uncommitted dashboard changes from the shared tree.
- `tests/test_injury_report_history.py` was not edited by this task (pre-existing
  uncommitted changes only).

### 3. Live model code (`model/*.py`, 28 non-test files)

Replaced 101 old-name references in live code; `fantasy_projections` now appears in
non-test `model/*.py` only in the deliberate frozen/compatibility spots listed
below. Changed files:

```
model/absence_pilot.py model/advanced_stats.py model/advanced_validation.py model/checksums.py
model/final_resolution.py model/fixture_integrity.py model/form_replay.py model/form_validation.py
model/grading_evidence.py model/input_retention.py model/joint_validation.py model/lead_calibration.py
model/ml_components_a09d.py model/ml_prediction_contract.py model/ml_replay.py model/ml_replay_runner.py
model/ml_scoring_adapters.py model/ml_shooting.py model/opportunity_validation.py model/profile_donors.py
model/readiness.py model/replay_targets.py model/role_validation.py model/schedule.py
model/scoring_line.py model/short_game.py model/thin_history.py model/weekly_validation.py
```

Categories of edits:

- **Runtime imports / module lookup**: `model/readiness.py` `_auto_provider` now
  imports `model.<module>` (all 10 `CONTRACT_SPECS` modules resolve); emitted
  readiness metadata/entrypoints/commands now use `model.*`; `model/advanced_validation.py`
  and `model/joint_validation.py` `__import__("model....")` calls updated.
- **Argparse prog strings and command examples**: `absence_pilot`, `advanced_stats`,
  `advanced_validation`, `checksums`, `fixture_integrity`, `form_replay`,
  `form_validation`, `joint_validation`, `opportunity_validation`, `role_validation`,
  `schedule`, `source_coverage` (not edited; see below), `short_game`, `thin_history`,
  `weekly_validation`; `ml_shooting`, `ml_replay`, `ml_components_a09d` command
  strings/metadata; `input_retention` registration id.
- **Module docstrings / `:mod:` references**: `final_resolution`, `grading_evidence`,
  `lead_calibration`, `ml_prediction_contract`, `ml_replay_runner`, `ml_scoring_adapters`,
  `profile_donors`, `replay_targets`, `scoring_line`, plus docstrings in the files above.
- **Fixture path resolution**: `model/fixture_integrity.py` (see next section).
- **Not edited**: `model/model.py` (one preserved frozen-contract literal; see below),
  `model/source_coverage.py` (protected uncommitted dashboard file; stale metadata
  only, see remaining issues), `model/service.py`, `model/__main__.py`,
  `model/sources.py`, `model/openapi.json` (no old-name references in the latter four;
  they carry pre-existing uncommitted dashboard changes and were left untouched).

### 4. Stale implementation scripts (`implementation/scripts/*.py`, 18 files)

Authorized by the lead as rename-only edits because tests execute these scripts.
All 124 old-name occurrences across the 18 files were live package imports,
`ROOT / "fantasy_projections/..."` hashing paths, venv/package invocation strings,
`-m fantasy_projections` commands, `importlib.import_module(...)` calls, or module
identifiers. No historical fixture/evidence path literals needed preserving; every
old occurrence was migrated to `model`. `eval_online_20261230_predict.py` (owned by
`i1-erratum`) and all Task 2 evidence/reports/manifests/scorecards were not touched.

Before/after SHA-256 (raw bytes):

| Script | Before (`d84d5e8` bytes; see note) | After |
| --- | --- | --- |
| `eval_capture_dryrun_20261228.py` | `2743bec8b8c3ce3a176d83154d85ab6de208c006b3616d079761bb22eaf2162a` | `1910009de0633a00697f21114598cab160d15f5ef84ce57aad9062f121e06abe` |
| `eval_cohort_1268_arms_v2.py` | `6cdf54f57a459222f6c6e08c9b6dd5528cae539e67a76bfec30f51f5d67bdc46` | `56d092c2fedb2fa0c07bddc2605048b57830b10772fb440e31882f1fd1f427ed` |
| `eval_common_scorecard_v2.py` | `7e8f1dc5b22ac99991334e81ebfd131a346502b37f0a93c32b9b961cacb0200e` | `68ce064aba4ddf7dca26c72766cf712f532c9149e1bb666118c91b46f0ca57d4` |
| `eval_dec16_29_build_composed.py` | `b12dc4c1598ce6aeffe4d5b859910ff209f84da1a7ecdc4d243c1f810c28a288` | `5c1fc5e1d9176cfa2459029e58402a45e9061ee45ae26cf3fe92aa9bb1f28ce4` |
| `eval_dec16_29_component_fit.py` | `0de696efa29fff372e9c9e18d9174f0cabc784aa9ad5aa5f9eb8f9223de7e838` | `dd1148dfb7a409ee26aa94603c2e3369313a9ef8e7601f4ce0bb4e6257d63487` |
| `eval_dec16_29_final_fit.py` | `e50ec66694554d81813ba1c12756e2217c22e4b889d8b22bce68c99c8233902e` | `b6bf1b1234b72ddc24e8089d808a41f4bc4e2741d7d99c1b89bbae21d39c50ce` |
| `eval_dec16_29_grade.py` | `4c06086f76a0bf4da6be00587c5b64c9e393e7f991d5e243fb9ce8b5250c9e56` | `459f5b8495815674f9d6b34e74f438597041c33421831e788acef742663b0797` |
| `eval_dec16_29_predict_challengers.py` | `5eef9b584ac55d95d6f6eddea22f181da834664d9f5d0b03b11720f7abf3c60c` | `005ea50a08bc6ddd830484676456729bc07efd20fdc80e42f7f68f540205171a` |
| `eval_dec16_29_predict_released.py` | `0e1ba6d33e89acc7eb1a6f06f472c184938c42cedfa9d5b54196702522692cb7` | `3ee6a4be93c027a6b482ef1e6f6339a4103b666b3fae3bb7dc0478b78d0d2a17` |
| `eval_minutes_oof_v2.py` | `9cd7a631feda75c5cd62d1d850fee8a249d67a2ab30159fd8255ee44f18ebfa0` | `97ffd569af1029cc8d3680c00f16bfc1f545c1247b2de6fa6724a07b6d6bdfcd` |
| `eval_released_comparator_1268.py` | `e643788f475ada27c6866dc499231523304a8de36e3e782ad3a12fc30848c1d9` | `4d42e7ec26eef6ffedbfca6c231eeefd72544c2cda43866a20b0934a9571b530` |
| `eval_shooting_oof_v2.py` | `c25b842eca78d75ef452629e7730a8e8ccb6f40382660610b6f724a65af88d9c` | `bb6044ee07dc213d7a676eaf8898e0d1cef8737d64bfa61650933bb0df378d3c` |
| `eval_task7_real_heads.py` | `237b573bf291b14acbb73aaf989d8ca01b85ecfd691d156479f67eb278c0dfdc` | `e8dd5d942c7f8fb15ade50173314b3c1e74d86bf13fda5bfe1e4585e323387d9` |
| `eval_task8_real_components.py` | `20bdf859d9cc82a1862d0ef8c021577f5050ee18d2e93ff568ae1d10ef9e9d2d` | `eb0b9485aabd0ebee7964847384e6cab50ad218956922e3dec060fdb02904e36` |
| `stage2_live_capture_20261228.py` | `d61bf1079823c36eec4f55a36ddaf4d40a730937f94dc4c7f6b6aa3282bc068d` | `514f961ad1afc1cc963c6170c30be2da579e36ff996382a1717d300f5addb73e` |
| `stage2_live_preflight_20261228.py` | `7a539f1c772f5ce394f95b8b8ce6bd9e479d076e3357a43c42c0c02528e6bc0a` | `be45978575fec11f82958a08bc9d295fe330ff965ae697412048776b0b7af2f4` |
| `stage2_origin_source_adapter_20261228.py` | `9601faa0aa9dab8eaa15e260e8d89d47eee63cb3ed7f46aa67f3c057f888c382` | `28d27d6a869755411c4bec3626beb81edfb92a1d647f3071a1fdcf883eb460ce` |
| `stage2_serving_adapters_20261228.py` | `62b1dd067457a0b6199dcc8b794335091ca4dfa4d220acb2663da9ebafeaa0c7` | `9927aab3755917241ea110ec2f2df00e272b74814d9e0d0ff79052a47c2a7dd5` |

`stage2_live_preflight_20261228.py` also updates the frozen-runner guard:

- `EXPECTED_RUNNER_SHA256`: `d61bf107...068d` -> `514f961a...b73e` (new
  `stage2_live_capture_20261228.py` bytes).
- Why: `evaluate_preflight` compares the live runner SHA against this constant;
  updating it keeps the preflight `runner_sha_matches_frozen` check coherent with
  the migrated runner. Historical verification of the original bytes remains
  available at Git commit `d84d5e8`.
- Other guard constants were left unchanged: `EXPECTED_CANDIDATE_MANIFEST_SHA256`
  (`ec1b28cc...53e5`), `EXPECTED_STAGE2_PACKAGE_MANIFEST_SHA256`
  (`f56e2f99...3b2e`), `EXPECTED_MAIN_DB_SHA256` (`3b8ae181...6693`); their
  target artifacts were not edited.

Task 2 `source-hashes.json` compatibility note: two non-script Task 2 entries
changed bytes because they are live docs/tests that contained the old package
name. They now differ from the historical hashes recorded in
`implementation/evaluation-run-20261230/online-role-updates/source-hashes.json`
(which must stay at `d84d5e8` bytes):

| Entry | Recorded (`d84d5e8`) | Current |
| --- | --- | --- |
| `test_online_cohorts` (`tests/test_online_cohorts.py`) | `fd67efe56002b8978eecb830f3ef458907fa5c787c3894140accb0a25e64982e` | `26f992b1348fba54a7f860530505aab6412c715eece5a36bd7011c5ba33daed2` |
| `plan_model_experiments` (`plan/model-experiments.md`) | `d6f6200550106d7aaf0f09e879a126c502d290fae568f8717c87310cd3f172c0` | `4c92866a985fe903dc0e32669746d89cf4316d83d82e19f0ed563115a9c8d38b` |

(The other Task 2 hashed files under `tests/test_online_*.py`,
`model/online_*.py`, and `eval_online_20261230_*.py` still match their recorded
hashes; `eval_online_20261230_predict.py` is owned by `i1-erratum`.)

### 5. Live docs (6 files; 105 occurrences in `HEAD`; `usage.md` had one
occurrence already migrated by a pre-existing uncommitted dashboard edit, so
104 old tokens remained in the working tree)

- `tests/README.md` (7): current `model/.venv/bin/python`, `model.test_*`,
  `model/test_*.py` compatibility links, `model/fixtures/` symlink target and
  canonical fixture location.
- `plan/runbook.md` (57): live run commands `python3 -m model ...`, validation
  commands, `model/fixtures/...` paths, checksum CLI examples (`$PY -m model.checksums`),
  pinned venv path `model/.venv/bin/python`, test commands `model.test_*`.
- `usage.md` (26 in `HEAD`, 25 replaced in the working tree): CLI/API examples,
  `model/fixtures/...` paths, checksum CLI and pinned venv path.
- `plan/directory.md` (7): package directory/table, OpenAPI link, `.venv`,
  `subagent_work` path.
- `plan/workflow.md` (5): file-organization rule, fixture-integrity command, `.venv`
  and `subagent_work` paths.
- `plan/model-experiments.md` (3): source links under `../model/`.
- `README.md` had no old-name references and was not changed.
- Historical numbers/hashes inside storage/checksum prose (bytes, digests, snapshot
  timestamps) were preserved verbatim; only the stale path tokens were updated.

### 6. New handoff

- `implementation/prospective-2027/coordinator/baseline-rename-handoff.md` (this file).

## Deliberately preserved old-name occurrences

Frozen bytes, historical evidence and compatibility mapping were not rewritten:

1. **`model/model.py:595` — `"validator": "fantasy_projections.scoring_line"`**
   Preserved as a frozen-contract literal. `model/fixtures/a03a/released_score_export_fixture.json`
   (checksummed) records expected `lineValidation.validator` with the pre-rename
   name, and `tests/test_released_score_export_a03a.py` compares the complete
   research export, its `lineValidation` block and canonical hashes against that
   fixture. Changing this string breaks the frozen A03a contract; the test passes
   with the literal preserved.
2. **`model/fixture_integrity.py`**
   - `LEGACY_FIXTURE_ROOT_REL = "fantasy_projections/fixtures"` plus
     `_resolve_recorded_fixture_path` map a frozen manifest's recorded legacy
     prefix to `model/fixtures/...` only for digest verification; the manifest
     bytes and listed digests are never rewritten.
   - `_classify_sha256sums` treats both `model/fixtures/` and the legacy prefix as
     `active_fixture`; live scan roots and CLI paths use `model/fixtures`.
3. **`tests/test_fixture_integrity.py`** `_load_frozen_contract_tests` maps the
   legacy top-level package name to `model` only while importing the frozen
   `model/fixtures/pit_cutoff/test_contract.py` and
   `model/fixtures/pit_revision/test_contract.py` modules, then removes the alias.
4. **Frozen fixtures under `model/fixtures/**`** (25 files still contain old-name
   strings; no bytes or `SHA256SUMS` changed):
   - `a03a/export_manifest.json` (`modelExportFixture.path`,
     `validator`, historical command fields), `a03a/released_score_export_fixture.json`
     (expected validator), `a09d/contract.json` (expected commands/fixturePath),
     `goal_corrective_a09a/contract.json` (module/loader ids),
     `a11c/readiness_summary.json` (historical readiness output),
     `a16a/canonical_scoring_line_fixture.json` (`module`),
     `part2_task5/shooting_fixture_summary.json` (`output`).
   - `pit_cutoff/test_contract.py`, `pit_revision/test_contract.py` (legacy
     imports/docstrings; frozen and still self-verify their own `SHA256SUMS`).
   - README/handoff docs in fixture packages (`a02b`, `a03a`, `a07_direct_oof`,
     `a09b`, `a09c`, `a09d`, `a11c`, `a16a`, `a19b`, `c12`, `goal_corrective_a12b`,
     `part2_task1`, `part2_task5`, `pit_cutoff`, `pit_revision`, `task5`).
   Rationale: these are checksummed frozen bytes/expected data; per task rules
   they are never silently rewritten.
5. **`model/source_coverage.py`** (13 old-name occurrences; protected file with
   pre-existing uncommitted dashboard changes): manifest `module`/`commands`/`tests`
   metadata and `argparse prog` still say `fantasy_projections`. No runtime import
   or path resolution breaks; tests do not assert the old names. Left to the
   dashboard owner (see remaining issues).
6. **`BASELINE_PATH.txt`**: retains
   `fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-d-20261225-181422`
   as a historical reference; no live code reads it.
7. **`.gitignore`** (out of this task's write scope): lines 19-20 still ignore
   `/fantasy_projections/subagent_work/*` instead of `/model/subagent_work/*`.
   Currently `model/subagent_work/` only contains tracked README/symlinks so no
   untracked leakage occurs, but the rule is stale.
8. **Historical data/evidence outside write scope** (not modified):
   - `data/eval/**` (83 files, historical manifests/captures/scorecards),
   - `implementation/**` other than the 18 authorized scripts (evaluation-run
     reports, fixtures, artifacts, and the frozen
     `implementation/part-1-task-5-replay-audit-predeclaration-20261220-043607.json`
     whose old-name/checksum content is preserved and verified via its
     canonical sidecar),
   - `research-notes/**`, `plan/corrective-audit/**`,
     `plan/next-model-improvements-legacy.md`, `plan/tasks.md`, `plan/plan.md`.
   `plan/tasks.md` and `plan/plan.md` are owned by the lead and were not edited.

## Fixture-integrity and checksum handling

- Live scan roots and reports now use `model/fixtures` (`A09C_REL_DIR`,
  `_SHA_SCAN_ROOTS`, task11a and a03a manifest locations, policy strings,
  `prog="python -m model.fixture_integrity"`).
- **A03a frozen manifest path**: `model/fixtures/a03a/export_manifest.json`
  records `modelExportFixture.path = "fantasy_projections/fixtures/a03a/released_score_export_fixture.json"`.
  `_verify_json_fixture_manifests` now resolves that recorded prefix through
  `_resolve_recorded_fixture_path` to
  `model/fixtures/a03a/released_score_export_fixture.json`, verifies the recorded
  digest against the frozen bytes, and reports `path` (recorded) plus
  `resolvedRelativePath`. The manifest and fixture bytes are unchanged.
- **A09c**: verified with the deterministic builder; persisted bytes equal
  builder output; `SHA256SUMS` unchanged.
- **Pit contract fixtures**: frozen bytes unchanged; `sha256sum -c` passes for both
  `model/fixtures/pit_cutoff/SHA256SUMS` and `model/fixtures/pit_revision/SHA256SUMS`;
  their tests run via the temporary old-name alias described above.
- **Project verification result** (`model/.venv/bin/python -m model.fixture_integrity verify`,
  exit 0): `ok=True`, 18 `SHA256SUMS` manifests / 87 entries verified, 2 canonical/raw
  sidecars verified, 2 JSON manifests ok, 3 historical source-manifest exclusions.
  The 18 manifests are the 16 `model/fixtures/**/SHA256SUMS` files (live fixtures
  newly discovered after the scan-root migration) plus
  `implementation/fixtures/a06a_portable_replay_bundle` and
  `implementation/fixtures/a16a`; no root-relative manifest was present in this
  checkout. A03a manifest entry status `ok` (recorded legacy path resolved to
  `model/fixtures/a03a/released_score_export_fixture.json`, digest matches).

## Exact commands run

```sh
# Baseline smoke (before changes):
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python -m unittest \
  model.test_online_role_eval model.test_online_cohorts model.test_online_grade \
  model.test_prospective_capture model.test_weekly_release \
  model.test_api_contract model.test_saved_forecast_reads
# -> Ran 142 tests in 197.253s; FAILED (failures=6, errors=4)
#    ERROR test_prospective_capture: import eval_capture_dryrun_20261228 ->
#      ModuleNotFoundError: No module named 'fantasy_projections'
#    ERROR/FAIL D09/D16 in test_saved_forecast_reads: subprocess/importlib old name

# Smoke (after changes):
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python -m unittest \
  model.test_online_role_eval model.test_online_cohorts model.test_online_grade \
  model.test_prospective_capture model.test_weekly_release \
  model.test_api_contract model.test_saved_forecast_reads
# -> Ran 163 tests in 219.657s; OK

# Focused:
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python -m unittest \
  model.test_fixture_integrity model.test_prospective_capture
# -> Ran 65 tests in 16.396s; OK

PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python -m unittest \
  model.test_released_score_export_a03a
# -> Ran 14 tests in 0.789s; OK

# New modules added concurrently (not in the 100-module run below):
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python -m unittest \
  model.test_online_predict_timing
# -> Ran 4 tests in 0.017s; OK
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python -m unittest \
  model.test_prospective_contract model.test_prospective_eval
# -> Ran 36 tests in 11.169s; OK

# Fixture integrity:
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python -m model.fixture_integrity verify-a09c
# -> exit 0
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python -m model.fixture_integrity verify
# -> exit 0, ok=True, 18 SHA256SUMS manifests / 87 verified entries, 2 sidecars, 2 JSON manifests ok
(cd model/fixtures/pit_cutoff && sha256sum -c SHA256SUMS)   # all OK
(cd model/fixtures/pit_revision && sha256sum -c SHA256SUMS) # all OK

# Full package-qualified suite (expanded 100 modules present at start of run):
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python -m unittest \
  $(printf '%s\n' model/test_*.py | sed 's/\.py$//;s@/@.@g')
```

## Full suite verification

Command (expanded to the 100 `model/test_*.py` links present at run start):

```sh
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python -m unittest \
  $(printf '%s\n' model/test_*.py | sed 's/\.py$//;s@/@.@g')
```

- Start `2026-12-30T17:35:38Z`, end `2026-12-30T18:26:01Z`.
- **Result: `Ran 2208 tests in 3012.604s`; `FAILED (failures=9, errors=2, skipped=5)`; EXIT:1.**
- Output file: `/tmp/full-suite-after.txt` (scratch; counts and tracebacks recorded here).
- The run predates the lead's `30e2a02` commit adding
  `tests/test_prospective_contract.py`, `tests/test_prospective_eval.py` and
  `tests/test_online_predict_timing.py`; those three modules were run separately
  after the full run and pass (`36 tests OK`, `4 tests OK`). `model/test_*.py`
  had 103 links after the commit. No `test_episode_grade.py` link existed at the
  time of this handoff.

### Failures and errors (all pre-existing, non-rename)

| # | Kind | Test | First error line |
| --- | --- | --- | --- |
| 1 | ERROR | `model.test_d12_publication_availability.LegacyAndSourceObservationTest.test_live_backdated_refresh_uses_actual_source_observation_times` | `StopIteration` raised at `tests/test_d12_publication_availability.py:43` (`next_time`) through `service.clock_now` (`model/service.py:70`) during retry refresh |
| 2 | ERROR | `model.test_d12_publication_availability.PublicationTimingContractTest.test_public_refresh_separates_timestamps_and_retries_idempotently` | Same `StopIteration` at `tests/test_d12_publication_availability.py:43` |
| 3 | FAIL | `model.test_d01b_calibration_serving.D01bRefreshServingTest.test_stale_valid_artifact_replaced_only_by_eligible_success` | `AssertionError: Lists differ: ['2026-12-10T18:00:00+00:00', '2026-12-10T18:00:00.000001+00:00'] != ['2026-12-10T18:00:00+00:00']` |
| 4 | FAIL | `...D49RefreshRetryIdempotencyTest.test_fresh_deployable_fit_identical_retry_is_idempotent` | `AssertionError: '2026-12-10T18:00:00.000001+00:00' != '2026-12-10T18:00:00+00:00'` |
| 5 | FAIL | `...D49RefreshRetryIdempotencyTest.test_fresh_deployable_fit_with_approximation_labels_retries_idempotently` | same `+000001` issuedAt assertion |
| 6 | FAIL | `...D49RefreshRetryIdempotencyTest.test_non_deployable_fit_stays_fail_closed_and_retries_idempotently` | same `+000001` issuedAt assertion |
| 7 | FAIL | `...D50LegacyCacheConversionRetryTest.test_legacy_cache_conversion_first_refresh_and_identical_retry` | same `+000001` issuedAt assertion |
| 8 | FAIL | `...D50LegacyCacheConversionRetryTest.test_legacy_cache_conversion_keeps_explicit_availability_and_retrospective_label` | same `+000001` issuedAt assertion |
| 9 | FAIL | `model.test_form_replay.ReplayRunnerTest.test_run_replay_short_circuits_unavailable_holdout_without_fitting` | `self.assertTrue(report["predeclaration"]["sha256Matches"])` -> `AssertionError: False is not true` |
| 10 | FAIL | `model.test_model_readiness.ReadinessReportTest.test_baseline_restored_copy_readiness_smoke` | `AssertionError: 'NO_SCORECARD_RECORDS' not found in [...]` |
| 11 | FAIL | `model.test_revision_store.SourceRevisionTest.test_same_second_refresh_conflict_allocates_identity_and_keeps_decisions` | `AssertionError: '2026-12-10T18:00:00.000001+00:00' != '2026-12-10T18:00:00+00:00'` |

Evidence that these pre-date the rename migration:

- A clean detached worktree at the baseline commit (`d84d5e8`, via
  `git worktree add --detach /tmp/fp-head-baseline d84d5e8`) with only a
  temporary `fantasy_projections -> model` symlink (so the pre-rename imports
  in the old test tree load) was run for the four affected modules:
  `model.test_d12_publication_availability model.test_d01b_calibration_serving
  model.test_form_replay model.test_revision_store` ->
  `Ran 75 tests in 10.245s; FAILED (failures=8, errors=3)`.
  That reproduces the same d12 StopIteration errors (2), d01b failures (6),
  form_replay failure (1) and revision_store failure (1). The extra d12 error
  in the clean worktree (`test_restored_legacy_database_reads_stay_compatible_and_unpromoted`,
  `IndexError: 4`) is because the ignored `data/backups` baseline is absent
  there; in the working tree that test is skipped/passes and is not in the
  failure list. The temporary worktree was removed afterwards.
- **D01b/revision_store root cause** (renamed-neutral): instrumenting
  `service._refresh_build` and `revision_store.publication_digest` on
  `test_fresh_deployable_fit_identical_retry_is_idempotent` shows the retry
  build differs from the first build in
  `sources.recentFinals.backlog.byPriorityClass` (`missing_official_final` on
  first build vs `recent_roster` on retry; plus in-memory `np.float64` vs
  re-read `float` CDF values). The backlog key difference changes
  `publication_digest`, so `_refresh` treats the identical retry as a
  publication conflict and allocates the next microsecond identity
  (`18:00:00.000001`), which all seven issuedAt/snapshot-list assertions
  report. No package-name logic is involved.
- **form_replay root cause**: `PREDECLARATION_PATH`/`PREDECLARATION_SHA256`
  (`model/form_replay.py:39-40`) point at
  `implementation/part-1-task-1-predeclaration-20261219-180746.md`, which was
  deleted in commit `757abe2` (`git log --diff-filter=D -- ...`); the file is
  absent at `f4b94e4`, `d84d5e8` and `HEAD`, so `sha256Matches` is False.
- **readiness root cause (data drift, not code)**: the test restores
  `data/player-projections.sqlite3` and expects no scorecard records
  (`model/readiness.py:1546` only adds `NO_SCORECARD_RECORDS` when
  `recordCount == 0`). The retained main DB at run time had mtime
  `2026-12-30 22:46` local and contains `scorecard_records=462`,
  `scorecard_inputs=1136` (latest snapshot issued
  `2026-12-30T14:16:22.963343+00:00`), so the blocker list legitimately omits
  `NO_SCORECARD_RECORDS`. The DB was not modified by this task.

## Known remaining issues / dependencies

- `model/source_coverage.py` still emits legacy `fantasy_projections` module names,
  probe/import/lookup/test commands, `model/source_coverage.py` test path and
  `prog="python3 -m fantasy_projections.source_coverage"` in its coverage manifest.
  The file carries uncommitted dashboard changes and has no runtime break from the
  old name; it needs a follow-up rename by the dashboard owner (or explicit
  authorization). Its tests do not assert the old strings.
- `.gitignore` stale `/fantasy_projections/subagent_work/*` rules (out of scope).
- The new prospective files created concurrently by other agents
  (`model/prospective_contract.py`, `model/prospective_eval.py`,
  `model/fixtures/prospective-2027/`, `tests/test_online_predict_timing.py`) were
  not authored or migrated here; `test_online_predict_timing` was run separately
  and passes. Final integration should rerun the full suite after those land.
- Task 2 `source-hashes.json` still records the `d84d5e8` bytes for
  `tests/test_online_cohorts.py` and `plan/model-experiments.md`; the erratum/merge
  log should cite the original commit/hashes for those two entries (table above).
- Frozen A03a fixture intentionally retains pre-rename validator/path strings;
  future fixture regeneration must not rewrite them without updating the frozen
  A03a evidence contract.
- Pre-existing non-rename failures from the full-suite run (detailed above):
  `test_d01b_calibration_serving` (6), `test_d12_publication_availability` (2
  errors), `test_revision_store` (1), `test_form_replay` (1),
  `test_model_readiness.test_baseline_restored_copy_readiness_smoke` (1, main
  DB drift). They are outside the rename migration; no tests were deleted or
  masked. Fixing them needs separate decisions on the refresh retry backlog
  state, the deleted Part I task-1 predeclaration, the D12 fake-clock iterator,
  and the retained main DB contents.
- Note: the full-suite run was against the 100 modules present at
  `2026-12-30T17:35:38Z`; `test_online_predict_timing`, `test_prospective_contract`
  and `test_prospective_eval` were added during the run/commit `30e2a02` and
  were run separately (all pass). Re-run the complete `model/test_*.py` list at
  final integration.
