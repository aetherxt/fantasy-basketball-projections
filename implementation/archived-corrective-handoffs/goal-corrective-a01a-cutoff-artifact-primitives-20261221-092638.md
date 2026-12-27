# A01a — Cutoff and artifact primitives (durable handoff report)

- **Assignment:** A01a — Cutoff and artifact primitives (`plan/corrective-audit/origin-cutoffs-and-partitions.md#subagent-assignments`)
- **Status:** Complete — implementation, producer/consumer fixture contract, publication, patch and verification delivered.
- **Completed at (UTC):** 2026-12-21T09:26:38Z (`20261221-092638`; final verification after this timestamp is recorded below)
- **Track root:** `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-a01a-20261221-022627`
- **Unified source patch:** `implementation/goal-corrective-a01a-patch-20261221-092638.diff`
- **Shared publication:** `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-goal-corrective-shared-20261221-022627`

All fixtures and synthetic bundles in this work are **synthetic contract data only**. No model was chosen or activated, no production default changed, no real-evidence sample was counted, and no fitted model was trained or written.

---

## 1. Scope delivered

A01a required shared UTC pregame origin, availability, identity and artifact-cutoff primitives, shared fit-artifact validation, an origin parameter on the ensemble validator, versioned contract/fixture publication and tests, and durable report/patch handoff. Delivered:

1. **Shared cutoff/origin/availability/identity primitives** in `replay_origin.py`:
   - UTC canonicalization of origins and timestamps (including explicit UTC offsets).
   - Inclusive date-only `YYYY-MM-DD` cutoff resolution to an exclusive next-midnight UTC boundary; full timestamps resolve to an exact UTC instant.
   - Strict `boundary < origin` eligibility, so same-day date-only cutoffs at a noon origin, midnight-boundary equality and timestamp equality (in any UTC offset spelling) are all rejected.
   - Shared information-cutoff validation retaining target-date, evaluation-start and rolling-fold constraints.
   - Shared fit-artifact cutoff validation for every fitted-artifact role, including both estimator and calibration cutoffs.
   - Canonical case/outcome identity helpers and availability/provenance normalization with conservative date-level handling and later-correction invariance.
2. **Versioned fit manifest and placeholder primitives** in `replay_origin.py`:
   - `pit-fit-manifest-1` builder/validator with fit-information cutoff, boundary/semantics/date-only/latest-included-date, maximum input availability and provenance/evidence quality, training outcome IDs and date range, model/calibration/preprocessing versions, fit type (retrospective reconstruction vs contemporaneous saved artifact), separate actual execution timestamp, emitted inputs and authoritativeness.
   - Authoritative evidence requires explicit timestamps from recorded observation or verified publication/source artifact; date-only availability is conservatively resolved and labelled `date_level_approximation`, non-authoritative.
   - Placeholder non-point-in-time manifests are schema-validated for read-only fixture loads but cannot claim resolved bounds, input availability, outcomes, inputs, fit type, calibration/artifact cutoffs or authoritativeness, and fail every origin/target/fold/outcome/authoritative check.
3. **Shared artifact contract v2** in `ml_replay.py`:
   - `save_artifact` / `load_artifact` / `validate_artifact_origin` / `_validate_artifact_fit_consistency` embed and validate the fit manifest in `part2-task1-artifact-2` artifacts.
   - Contemporaneous fit artifacts require `availableAt`; `fit_manifest=` cannot be combined with duplicate fit metadata arguments; placeholder artifacts remain hash-verifiable only for originless fixture loads; origin-aware validation rejects them.
   - Legacy `part2-task1-artifact-1` manifests are rejected with a refit/re-export instruction.
4. **Ensemble validator origin requirement and bundle integration** in `ml_ensemble.py`:
   - `validate_cutoff(training_cutoff, target_date, *, origin, fold=None, evaluation_start=None, context="case", calibration_cutoff=None)` now requires keyword-only `origin` and delegates cutoff validation to the shared `replay_origin.validate_information_cutoff`, while retaining target-date, evaluation-start and fold-window/train-end constraints.
   - Bundle normalization validates embedded `fitManifest`s, top-level and nested `artifactCutoffs` across all artifact roles, calibration cutoff sources, evaluated-outcome/training-outcome overlap, repeated-lead distinct cases per origin, and per-case origin in fold-cohort validation.
   - Synthetic bundle builder propagates fold/cutoff/calibration/fit-manifest metadata for tests without touching production defaults.
5. **Versioned contract/fixture package** under `fantasy_projections/fixtures/pit_cutoff/`:
   - `contract.json` (`pit-cutoff-1` / `pit-cutoff-fixture-1`), `fixtures.json`, self-contained producer/consumer `test_contract.py`, `README.md`, `SHA256SUMS`.
   - Published into shared `contract/`, `fixtures/a01a/`, `manifest/` with root `README.md` and `SHA256SUMS`; existing other-track `fixtures/a17a/` and `fixtures/a18a/` were preserved untouched and checksum-verified.
6. **Tests and handoff artifacts**:
   - New `PointInTimeCutoffContractTest`, `PointInTimeArtifactContractTest`, `EnsembleContractTests` contract tests and top-level `test_pit_cutoff_fixture.py` discovery entry point.
   - Unified source diff patch verified by applying to a clean temporary copy of baseline.
   - This report and shared publication manifest.

---

## 2. Baseline and read-only verification

| Item | Value |
| --- | --- |
| Baseline root | `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-20261221-022627` |
| `runStamp` / `frozenAtUtc` | `20261221-022627` / `2026-12-21T02:26:27.950870+00:00` |
| `BASELINE.json` SHA-256 | `e07b5ce853b1218a3401e028777a3eeeb2229dedcb03ffd9f2ab563bef60ae1a` |
| `MANIFEST.sha256` SHA-256 | `05a1100e64d639bfb805c05d0f00ef6da3c65a05b1153af01002c823c3d9092f` |
| Baseline DB | `.../baseline.../data/player-projections.sqlite3` |
| Baseline DB size / SHA-256 | `77,225,984` bytes / `28b9d07a1a2c5fe6a1c858c5ba2374b116fd650cbea5a48286b108bc3926a1c7` |
| DB integrity recorded in `BASELINE.json` | `ok` (24 tables, 10 snapshots) |
| Track `data` symlink | `data -> .../fantasy-projections-baseline-goal-corrective-20261221-022627/data` (symbolic link `0777`, read-only target) |
| Track DB read-only recheck | SHA-256 unchanged at `28b9d07a1a2c5fe6a1c858c5ba2374b116fd650cbea5a48286b108bc3926a1c7` |

Unchanged baseline files compared to track: `plan/` (no diff), `README.md`, `usage.md`, `requirements.txt` (no diff). Source diff is confined to the 14 files listed below under `fantasy_projections/`. No writes were made to main, baseline, other tracks, shared dataset or plan files. Temporary probe/apply-check files were created only under `/tmp/opencode/a01a-*` and were cleaned after verification. Note: four main-backup SQLite `-wal`/`-shm` sidecars outside the allowed roots have mtimes at 11:53 local time, hours before this track's implementation/test runs; A01a did not open or write them.

---

## 3. Files, functions and schemas changed

### 3.1 Source and tests (14 files in patch)

| File | Diff | SHA-256 | Key changes |
| --- | --- | --- | --- |
| `fantasy_projections/replay_origin.py` | +1265 / -29 | `552abb31b020cecc841b2efbd75fc83f10725ab14ad8219d26290017a45e0b89` | Constants `CUTOFF_CONTRACT_VERSION="pit-cutoff-1"`, `FIT_MANIFEST_VERSION="pit-fit-manifest-1"`, `FIT_MANIFEST_PLACEHOLDER_STATUS`, `FIT_TYPES`, `FIT_ARTIFACT_ROLES`, `PLACEHOLDER_FIT_CUTOFF_SENTINELS`, `AUTHORITATIVE_INPUT_EVIDENCE_QUALITIES`, `INPUT_EVIDENCE_QUALITIES`; `canonical_timestamp`, `canonical_origin`, `resolve_cutoff`, `normalize_cutoff`, `is_placeholder_cutoff`, `cutoff_precedes_origin`, `validate_available_by_origin`, `case_id`, `canonical_identity`, `normalize_input_provenance`, `validate_information_cutoff`, `validate_artifact_cutoffs`, `make_fit_manifest`, `make_placeholder_fit_manifest`, `_validate_placeholder_fit_manifest`, `validate_fit_manifest`, `evaluate_artifact_eligibility`, plus updated artifact envelope/eligibility/selection helpers using the shared contract. Preserves existing `ORIGIN_VERSION="origin-evidence-1"`, `ARTIFACT_SCHEMA_VERSION=1` and `KNOWN_FIT_KINDS`. |
| `fantasy_projections/ml_replay.py` | +330 / -10 | `ad705e5b755472d5c38a49bd9210b4d44a8ebb48e934de9b038592c64543fb98` | `ARTIFACT_CONTRACT_VERSION="part2-task1-artifact-2"`, `LEGACY_ARTIFACT_CONTRACT_VERSIONS=("part2-task1-artifact-1",)`; `save_artifact` single fit-arg validation/placeholder support and embedded `fitManifest` + top-level fields; `load_artifact` hash verification and origin-aware rejection of placeholders/expired cutoffs; `validate_artifact_origin`; `_validate_artifact_fit_consistency` checking manifest version, source/quality, outcome IDs/date range, cutoff trio, feature version and artifact cutoffs. |
| `fantasy_projections/ml_ensemble.py` | +184 / -47 | `62daa3b90e1fbdfa8f0e44a1a8c011f3da32bea9eb66e318e3283ac1ed18600b` | `validate_cutoff` origin-required delegation to shared validator retaining fold/evaluation/target constraints; `_collect_calibration_cutoffs`, `_validate_bundle_fit_manifests`, `_validate_bundle_artifact_cutoffs`, updated `normalize_component_bundle`, `_validate_fold_cohort`, `make_synthetic_bundle`; origin/cutoff normalization and evaluated-outcome/training-outcome overlap rejection. |
| `fantasy_projections/ml_components.py` | +1 / -1 | `891f3db38ada9d6f16cfe132b99881dbbec428e5930f9c4a71c6e9a048967e4b` | Export README references `mr.ARTIFACT_CONTRACT_VERSION` instead of hard-coded v1. |
| `fantasy_projections/ml_components_real.py` | +2 / -2 | `4154655cff03596ad10fff51ad63054fb48a596e427ca2c2e67fc9e13e53ede5` | Export README references `mr.ARTIFACT_CONTRACT_VERSION` instead of hard-coded v1; no behavior change. |
| `fantasy_projections/test_replay_origin.py` | +369 / -0 | `ab42c3ec4a6c90d981fe04e759d172b37243124369ddb5545bb2efcd5f544852` | `PointInTimeCutoffContractTest` covering cutoffs/boundaries/offsets, date-only conservative bounds, ensemble cuts, calibration/all artifact roles, fit manifests/provenance/date-only/overlap/later-correction invariance, repeated-lead origins. |
| `fantasy_projections/test_ml_replay.py` | +349 / -0 | `aebe20a4a5abedb0dd15ce811ee400b031674c4176c5d7f21b9aa3dc08321940` | `PointInTimeArtifactContractTest` covering v2 fitManifest roundtrip/origin/availability/role+calibration cutoffs/outcome overlap/consistency tamper/legacy rejection, `save_artifact` fit-argument conflicts and contemporaneous/offset cutoffs, placeholder save/load/legacy rejection. |
| `fantasy_projections/test_ml_ensemble.py` | +245 / -5 | `9327817b9f7030e4dab7d5df83a8a4df7023f95e46e54047bb89269c72cfec31` | Synthetic cutoffs updated to strictly precede earliest origins; new tests for origin-required `validate_cutoff`, date-only/midnight/equality/offset cases, target/evaluation/fold constraints, calibration cutoffs, embedded fit manifests and outcome overlap, bundle/record `artifactCutoffs` roles, repeated-lead distinct cases, fold-cohort origin checks, target mutation invariants. |
| `fantasy_projections/test_pit_cutoff_fixture.py` | +20 / -0 | `17f7154a9cd717f8185f77466ff1a1a8ef85b1cd960543290a2cb76be2c6bd06` | Top-level unittest re-export of fixture `PitCutoffContractTest` for `test_*.py` discovery. |
| `fantasy_projections/fixtures/pit_cutoff/contract.json` | +236 / -0 | `12f3f272e61f5f38ea2a7d9936b9dc9eaefce6850fd2db96167bb20f393ca583` | Versioned contract constants, schema field lists, semantics, rules R1–R14. |
| `fantasy_projections/fixtures/pit_cutoff/fixtures.json` | +2618 / -0 | `7e73d6d4b469f7d7d4f95c165bdc90a0c0ba866ad3167e33cc0473ce2de3582b` | Declarative resolve/information/ensemble/input/fit-manifest/placeholder/artifact/identity/availability/repeated-lead cases and rejection mutations. |
| `fantasy_projections/fixtures/pit_cutoff/test_contract.py` | +583 / -0 | `4bbabe6523615c3d557b9ec24a9239fb109b988782ff3b8dbc0741a175773e9a` | Self-contained producer/consumer tests importing shared modules, asserting contract constants/schema match, exercising all JSON cases and verifying package `SHA256SUMS`. |
| `fantasy_projections/fixtures/pit_cutoff/README.md` | +104 / -0 | `0c5023afd5e66e0a89a9671609823cd8555bebf75901df19930e1cbbc7a3bebb` | Shared rules, fixture inventory, synthetic-only caveat, consumer handoff. |
| `fantasy_projections/fixtures/pit_cutoff/SHA256SUMS` | +4 / -0 | `83425eae86ff1d53b1bd54413b712a1ea968dfd9a36b1e0c3a6259eab6bbafeb` | Hashes for the other four files in the fixture package. |

Unified patch: `implementation/goal-corrective-a01a-patch-20261221-092638.diff`
- SHA-256: `249400a35d3a03e9767030e73f191b4eb507a8189ab0ef2803a8b578b7be5a94`
- Size: `294,572` bytes / `6,803` lines
- Excluded: `__pycache__`, `.pyc`, implementation artifacts, shared publication copies, temp files.
- Apply check: applied with `patch -p1` to a clean writable copy of baseline `fantasy_projections/`; `diff -rq --exclude='__pycache__'` against the track tree reported **no differences**.

### 3.2 Schema / version summary

- `ORIGIN_VERSION = "origin-evidence-1"` (preserved)
- `ARTIFACT_SCHEMA_VERSION = 1` (preserved envelope schema)
- `CUTOFF_CONTRACT_VERSION = "pit-cutoff-1"`
- `FIT_MANIFEST_VERSION = "pit-fit-manifest-1"`
- `ARTIFACT_CONTRACT_VERSION = "part2-task1-artifact-2"`
- `LEGACY_ARTIFACT_CONTRACT_VERSIONS = ("part2-task1-artifact-1",)`
- `FIT_MANIFEST_PLACEHOLDER_STATUS = "placeholder_non_point_in_time"`
- `FIT_TYPES = ("retrospective_reconstruction", "contemporaneous_saved_artifact")`
- `FIT_ARTIFACT_ROLES = ("component", "calibration_transform", "threshold_grid", "feature_imputer", "dispersion_reference", "donor_reference", "ensemble_weights", "preprocessing")`
- `PLACEHOLDER_FIT_CUTOFF_SENTINELS = ("unspecified", "unfitted", "fixture_mock_no_training_split")`
- `AUTHORITATIVE_INPUT_EVIDENCE_QUALITIES = ("recorded_observation", "verified_publication", "verified_source_artifact")`
- `INPUT_EVIDENCE_QUALITIES` adds `"derived_conservative_bound"`, `"date_level_approximation"`, `"unknown"`

### 3.3 Core rules implemented

1. `resolve_cutoff("YYYY-MM-DD")` → `value="YYYY-MM-DD"`, `boundary=next day 00:00:00+00:00`, `dateOnly=True`, `semantics="date_only_inclusive_end_of_utc_day"`, `latestIncludedDate=<date>`, `latestAllowedInputAvailability=boundary − 1 microsecond`.
2. Full timestamp → canonical UTC ISO instant, `dateOnly=False`, `boundary=instant`, `semantics="exact_timestamp_strictly_before_origin"`.
3. Eligibility is `boundary < origin` strictly. Same-day date-only cutoff at noon origin, midnight boundary equality, and timestamp equal to origin (including equivalent UTC-offset spellings) are rejected.
4. `validate_information_cutoff` is the single shared validator used by `ml_ensemble.validate_cutoff`; `validate_artifact_cutoffs` applies the same rule across every fitted-artifact role. Estimator and calibration artifact cutoffs must both strictly precede origin.
5. Input availability:
   - `validate_available_by_origin` resolves date-only timestamps conservatively to the end-of-UTC-day boundary and rejects same-day noon origins.
   - `normalize_input_provenance` is idempotent for already-normalized date-level entries, labels approximation, marks non-authoritative when appropriate.
   - Authoritative input quality requires an explicit timestamp and one of the verified/recorded qualities.
6. Fit manifest:
   - Required fields include `fitManifestVersion`, `cutoffContractVersion`, fit cutoff resolution fields (`fitInformationCutoff`, `trainingCutoff`, `trainingCutoffDateOnly`, `trainingCutoffBoundary`, `trainingCutoffSemantics`, `trainingCutoffLatestIncludedDate`), `maxInputAvailability`, source/evidence quality, `trainingOutcomeIds`, `trainingOutcomeDateRange`, `modelVersion`, `calibrationVersion`, `preprocessingVersion`, `fitType`, `retrospective`, `executionTimestamp`, `inputs`, `authoritative`; optional `featureVersion`, calibration cutoff trio and `artifactCutoffs`.
   - Validator checks provenance consistency, computed-vs-supplied source consistency, authoritativeness, outcome overlap with evaluated outcomes, and origin checks for max input, calibration and all artifact roles.
   - Date-only `maxInputAvailability` is resolved conservatively, defaults source to `supplied_date_only_conservative_bound`, always normalizes quality to `date_level_approximation`, rejects authoritative quality claims in both producer and validator, and validation output preserves that quality.
   - `executionTimestamp` is the actual run/export timestamp and remains separate from `fitInformationCutoff`.
7. Placeholder manifests:
   - Must carry all placeholder schema fields, `cutoffContractVersion="pit-cutoff-1"`, a sentinel cutoff and exact placeholder semantics.
   - Validator rejects any resolved bounds, availability, evidence quality, outcomes, outcome dates, inputs, fit type, calibration cutoff, artifact cutoffs or authoritative claim.
   - `validate_fit_manifest(..., allow_placeholder=True)` is only permitted without origin/target/fold/evaluation-start/outcomes/`require_authoritative`.
8. Artifact persistence:
   - v2 artifacts embed `fitManifest` and top-level fit/cutoff fields; load hash-verifies content and validates origin when requested.
   - `fit_manifest=` cannot be combined with fit metadata args; contemporaneous fit artifacts require `availableAt`; placeholder `fit_manifest` must be placeholder status.
   - Originless `load_artifact` can hash-verify placeholder fixture artifacts; `load_artifact(..., origin=...)` or `validate_artifact_origin` rejects them as non-point-in-time evidence.
   - Legacy v1 artifacts are rejected with an instruction to refit/re-export under `part2-task1-artifact-2`.
9. Ensemble integration:
   - `validate_cutoff` requires origin (missing/blank raises `"<context>: origin is required"`), canonicalizes and delegates to the shared validator, and keeps target-date, evaluation-block-start and fold validationStart/validationEnd/trainEnd checks additional to origin eligibility.
   - Bundle/record/case/prediction calibration cutoffs are collected, validated individually and against origin; embedded `fitManifest`s and top-level `artifactCutoffs` are validated, unknown roles rejected; evaluated outcomes may not appear in training outcomes; fold cohort cases require origin; repeated lead origins produce distinct `caseId`s for the same `outcomeId` and a static fit cutoff must strictly precede the earliest lead origin.
10. Revision/correction semantics:
   - Later corrected appearances may enter later fits/grading but do not alter earlier fit labels/features/predictions; fixture tests cover correction invariance, repeated leads, target outcome mutation/overlap and authoritative-claim rejection.

---

## 4. Published contract, fixtures and manifest

Shared root: `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-goal-corrective-shared-20261221-022627`

| Shared path | SHA-256 | Bytes |
| --- | --- | --- |
| `contract/pit-cutoff-contract-1.json` | `12f3f272e61f5f38ea2a7d9936b9dc9eaefce6850fd2db96167bb20f393ca583` | 10,216 |
| `fixtures/a01a/contract.json` | `12f3f272e61f5f38ea2a7d9936b9dc9eaefce6850fd2db96167bb20f393ca583` | 10,216 |
| `fixtures/a01a/fixtures.json` | `7e73d6d4b469f7d7d4f95c165bdc90a0c0ba866ad3167e33cc0473ce2de3582b` | 71,672 |
| `fixtures/a01a/test_contract.py` | `4bbabe6523615c3d557b9ec24a9239fb109b988782ff3b8dbc0741a175773e9a` | 27,624 |
| `fixtures/a01a/README.md` | `0c5023afd5e66e0a89a9671609823cd8555bebf75901df19930e1cbbc7a3bebb` | 5,865 |
| `fixtures/a01a/SHA256SUMS` | `83425eae86ff1d53b1bd54413b712a1ea968dfd9a36b1e0c3a6259eab6bbafeb` | 319 |
| `manifest/a01a-pit-cutoff-manifest.json` | `671de7a6428843707cff98436e591d0e362a65ac962fcba08f373909bde3ae08` | — |
| `README.md` (shared root) | `29db2ce6e08f34d681b4748cb64d3dfdd8bd7c9e313641f4768eeeae3d890b6c` | — |
| `SHA256SUMS` (shared root) | `4918e3e4d87fd8823a3fd9fe503f9308f85aa5abaf06c80069fd7879959174b5` | 16 entries |

Shared publication also retains other tracks' immutable packages `fixtures/a17a/` and `fixtures/a18a/`; both were left untouched and all their files passed the root `sha256sum -c SHA256SUMS`. No shared pre-existing file was overwritten.

Manifest `manifest/a01a-pit-cutoff-manifest.json` records owner assignment, synthetic/not-real-evidence flags, versions, published file hashes/sizes, shared primitive/persistence/ensemble producer seams, consumer handoff notes for A01b/A01c/A12a/A13a, verification commands and track report/patch paths.

---

## 5. Exact verification commands and results

All Python commands used the pinned venv and thread caps:

```bash
PY=/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
cd /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-a01a-20261221-022627
```

### 5.1 Fixture package and checksum tests

```bash
cd fantasy_projections/fixtures/pit_cutoff && sha256sum -c SHA256SUMS
# README.md: OK
# contract.json: OK
# fixtures.json: OK
# test_contract.py: OK

cd <track> && "$PY" -m unittest fantasy_projections.fixtures.pit_cutoff.test_contract -v
# Ran 14 tests in 0.010s — OK
```

### 5.2 Focused integrated A01a tests

```bash
"$PY" -m unittest \
  fantasy_projections.test_replay_origin.PointInTimeCutoffContractTest \
  fantasy_projections.test_ml_replay.PointInTimeArtifactContractTest \
  fantasy_projections.test_ml_ensemble.EnsembleContractTests -q
# Ran 13 tests in 0.039s — OK
```

### 5.3 Targeted module suite (final code)

```bash
"$PY" -m unittest \
  fantasy_projections.test_pit_cutoff_fixture \
  fantasy_projections.fixtures.pit_cutoff.test_contract \
  fantasy_projections.test_replay_origin \
  fantasy_projections.test_ml_replay \
  fantasy_projections.test_ml_ensemble \
  fantasy_projections.test_ml_components \
  fantasy_projections.test_ml_shooting -q
# Ran 141 tests in 9.392s — OK
```

### 5.4 Full suite

```bash
"$PY" -m unittest \
  fantasy_projections.test_advanced_stats \
  fantasy_projections.test_form \
  fantasy_projections.test_form_replay \
  fantasy_projections.test_lead_calibration \
  fantasy_projections.test_ml_components \
  fantasy_projections.test_ml_components_real \
  fantasy_projections.test_ml_counts \
  fantasy_projections.test_ml_direct \
  fantasy_projections.test_ml_ensemble \
  fantasy_projections.test_ml_features \
  fantasy_projections.test_ml_forest \
  fantasy_projections.test_ml_minutes \
  fantasy_projections.test_ml_replay \
  fantasy_projections.test_ml_shooting \
  fantasy_projections.test_pit_cutoff_fixture \
  fantasy_projections.test_projections \
  fantasy_projections.test_replay_origin \
  fantasy_projections.test_thresholds -q
# Ran 489 tests in 41.436s
# FAILED (failures=1, errors=1)
```

Both reported items are pre-existing baseline/environment outcomes not caused by A01a:

1. `FAIL test_form_replay.ReplayRunnerTest.test_run_replay_short_circuits_unavailable_holdout_without_fitting` — assertion `report["predeclaration"]["sha256Matches"]` is `False`; `form_replay.py` / `test_form_replay.py` were not modified by A01a.
2. `ERROR setUpClass test_ml_components_real.RealComponentsIntegrationTests` — `ml_components_real.load_real_heads()` raises `FileNotFoundError` because the baseline/track copy does not include the copied Part II fitted head artifacts under `implementation/artifacts/part2/task4-minutes/head_artifact`, `task5-shooting/training_split` and `task6-counts/model`. A01a made only a documentation-string change in `ml_components_real.py`; no model artifact was created or modified.

All other 487 tests passed, including the 14 fixture contract tests and the new A01a tests.

### 5.5 Syntax, patch and integrity checks

```bash
"$PY" -m py_compile \
  fantasy_projections/replay_origin.py fantasy_projections/ml_replay.py \
  fantasy_projections/ml_ensemble.py fantasy_projections/ml_components.py \
  fantasy_projections/ml_components_real.py fantasy_projections/test_replay_origin.py \
  fantasy_projections/test_ml_replay.py fantasy_projections/test_ml_ensemble.py \
  fantasy_projections/test_pit_cutoff_fixture.py \
  fantasy_projections/fixtures/pit_cutoff/test_contract.py
# PY_COMPILE_OK
```

```bash
# Apply patch to clean writable copy of baseline fantasy_projections/
patch -p1 -d "$TMP" < implementation/goal-corrective-a01a-patch-20261221-092638.diff
# PATCH_APPLIED
diff -rq --exclude='__pycache__' "$TMP/fantasy_projections" fantasy_projections
# APPLIED_MATCHES_TRACK
```

```bash
cd "$SHARED" && sha256sum -c SHA256SUMS
# 16 files: all OK (README, contract, fixtures/a01a/* incl. package SHA256SUMS,
# fixtures/a17a/*, fixtures/a18a/*, manifest)
```

Final baseline/integrity checks:

```bash
readlink data
# /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-20261221-022627/data
sha256sum .../baseline.../data/player-projections.sqlite3
# 28b9d07a1a2c5fe6a1c858c5ba2374b116fd650cbea5a48286b108bc3926a1c7 (unchanged)
sha256sum .../baseline.../BASELINE.json
# e07b5ce853b1218a3401e028777a3eeeb2229dedcb03ffd9f2ab563bef60ae1a (unchanged)
```

`/tmp/opencode/a01a-*` temporary logs/directories were removed after verification; `/tmp/opencode` contains no A01a residue.

---

## 6. Limitations, blockers and handoff notes

### Limitations / blockers

- No real models were fit, chosen or activated; no production defaults or gates were changed. All contract fixtures and synthetic bundle tests are diagnostic/synthetic only.
- Full-suite residual failures are baseline/environment issues: the pre-existing `test_form_replay` predeclaration hash mismatch and missing copied Part II fitted head artifacts for `test_ml_components_real`. They do not block A01a code/contract delivery; the real-components integration test requires those baseline artifacts in an environment that supplies them.
- Placeholder artifacts deliberately remain non-point-in-time; they are hash-verifiable read-only fixtures only and are rejected by origin-aware validation. Existing mock/fixture components using `"fixture_mock_no_training_split"`/`"unspecified"` were kept loadable only for legacy fixture tests and must not be treated as evidence.
- Date-only availability/cutoffs are conservative diagnostic inputs and cannot be promoted to authoritative evidence; authoritative claims require explicit timestamps with recorded or verified provenance.
- The shared publication root may later receive additional track packages; consumers must pin hashes and never overwrite existing files (this publication preserved `fixtures/a17a/` and `fixtures/a18a/`).

### Downstream handoff

- **A01b (revision-aware dataset and split builder):** use `replay_origin.resolve_cutoff`, `validate_information_cutoff`, `validate_available_by_origin`, `normalize_input_provenance`, `canonical_identity`, `make_fit_manifest`/`validate_fit_manifest` for the revision-aware dataset, lead eligibility, outcome-deduplicated chronological splits and corrected manifest. Keep date-level approximations in a separately tagged diagnostic cohort; never invent authoritative timestamps. Later corrections may enter later fits/grading but must not retroactively alter earlier fit labels/features/predictions.
- **A01c (consumer time validation):** require every fitted component, calibration transform, threshold grid, imputer, dispersion/donor reference, ensemble weight and preprocessing artifact plus embedded `fitManifest` to pass `validate_information_cutoff`, `validate_fit_manifest` and `validate_artifact_origin` at the case UTC pregame origin. Require both estimator and calibration cutoffs and assert no evaluated outcome appears in `trainingOutcomeIds`. Legacy `part2-task1-artifact-1` artifacts must be refit/re-exported under `part2-task1-artifact-2`; placeholder artifacts must not reach prediction.
- **A12a/A13a (revision/archive work):** known-from provenance must come from recorded observation or independently verified publication/source artifact; date-only known-from is a conservative end-of-UTC-day diagnostic approximation only. Keep corrected appearances as revisions that can be used by later fits/grading without changing earlier evidence, and keep `executionTimestamp` separate from `fitInformationCutoff`.
- **Integration:** reuse shared `pit-cutoff-1` contract/fixtures from the shared publication; do not duplicate cutoff logic in consumer modules. Align with A01b/A01c changes via shared seams and re-run the fixture/contract tests after any merge.

---

## 7. Apply instructions

From a writable project root containing `fantasy_projections/` (never apply directly to the frozen baseline):

```bash
cd /path/to/writable/project-root
patch --dry-run -p1 < /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-a01a-20261221-022627/implementation/goal-corrective-a01a-patch-20261221-092638.diff
patch -p1 < /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-a01a-20261221-022627/implementation/goal-corrective-a01a-patch-20261221-092638.diff
```

The patch applies with `-p1` to paths `a/fantasy_projections/...` / `b/fantasy_projections/...` and contains only the 14 source/test/fixture files listed in §3.1. It does not touch `data/`, databases, production defaults, models, plan files or implementation artifacts.

After applying, verify:

```bash
PY=/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
"$PY" -m unittest fantasy_projections.fixtures.pit_cutoff.test_contract -v
(cd fantasy_projections/fixtures/pit_cutoff && sha256sum -c SHA256SUMS)
"$PY" -m unittest \
  fantasy_projections.test_pit_cutoff_fixture \
  fantasy_projections.fixtures.pit_cutoff.test_contract \
  fantasy_projections.test_replay_origin \
  fantasy_projections.test_ml_replay \
  fantasy_projections.test_ml_ensemble \
  fantasy_projections.test_ml_components \
  fantasy_projections.test_ml_shooting -q
```

For shared contract/fixture reuse, copy files from the shared publication by pinned SHA-256 (see §4 and `manifest/a01a-pit-cutoff-manifest.json`), verify with `sha256sum -c SHA256SUMS` inside the shared root and inside `fixtures/a01a`, and do not modify other tracks' packages.
