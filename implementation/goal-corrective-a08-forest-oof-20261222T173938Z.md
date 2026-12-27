# Corrective goal — A08 forest OOF fitting/export

- **Assignment:** A08 — Forest OOF fitting/export (see [plan brief](../../plan/corrective-audit/forest-model-oof.md))
- **Report UTC stamp:** `20261222T173938Z`
- **Run stamp / track:** `fantasy-projections-track-goal-corrective-a08-20261221-022627` (isolated track)
- **Frozen integration source (READ-ONLY):** `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-track-merge-goal-corrective-20261221-022627`
  - Source manifest `implementation/integration-source-manifest-20261222T132741Z.json` verified (`sourceTreeHash=1162d4f84a34a7f002d748fbe95eab47df82f779afda7e621c203090c12f8be8`; raw manifest check OK)
  - Checkpoint-3 freeze manifest `implementation/goal-corrective-checkpoint3-20261222T132741Z/freeze-manifest.json` SHA-256 `934231d22fdacb2d44dd5cd709554c6a578698679404e7b9d4d951fc019ae9fa`
- **Pinned environment:** `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python`; thread caps `OMP/OPENBLAS/MKL/NUMEXPR_NUM_THREADS=2`; external pycache under `/tmp/opencode/a08-pycache`
- **Baseline DB (read-only symlink):** SHA-256 `28b9d07a1a2c5fe6a1c858c5ba2374b116fd650cbea5a48286b108bc3926a1c7` (unchanged; baseline `MANIFEST.sha256` verified)
- **Status:** implementation, focused tests, bounded synthetic-fixture integration artifacts, and source patch complete. **Real candidate exports are explicitly blocked** under checkpoint-3 authorization (no authoritative frozen dataset/revision evidence, no genuine released comparator package, no genuine baseline fit manifests). Candidate remains experimental/inactive; defaults/scoring/constraints unchanged.

## 1. Scope and contracts used

Implemented the corrective A08 slice on the frozen checkpoint-3 contracts without changing production defaults, scoring, fallback, constraints, service, API or migrations:

- A01b/A01c corrected dataset/split/fit-manifest/cutoff primitives: `mr.CORRECTED_SPLIT_MANIFEST_VERSION` (`pit-ml-split-manifest-2`), as-of `mf.build_training_label_snapshot` / revision-store labels, per-case `inputProvenance` validation, corrected fit manifests (`mr.build_corrected_fit_manifest`) with strict `fitInformationCutoff` and `maxInputAvailability` before origins.
- A01a/A01b manifest/cutoff validation (`mr.validate_corrected_case_artifacts`, `replay.validate_fit_manifest`, `replay.validate_information_cutoff`), feature contract `FEATURE_VERSION=pit-ml-features-2`, `FEATURE_CONTRACT_VERSION=origin-only-feature-contract-1`, 283 feature columns, artifact contract `part2-task1-artifact-2`.
- A03a/A03b released comparator contract: grading accepts/validates an A03b provider (via `replay.build_comparator_export`) or `released-comparator-export-1` path/mapping, with production/fixture-stub classification preserved honestly.
- A04a/A04b fallback contract: canonical statuses/fallback metadata preserved per row and validated in exports/A10 package; thin-support and zero-donor raw fallback remain explicit, unavailable cases never invent draws.
- A06a/A06b portable run/manifest conventions: run manifest records code/contract versions, corrected/dataset manifest hashes, artifact/export file hashes, self canonical hash; artifacts use deterministic gzip/JSON/NPZ and raw SHA-256 maps. **Integration note:** A06a `ml_replay_runner.ARTIFACT_CONTRACT_VERSION` still declares `part2-task1-artifact-1` while frozen current contract is `part2-task1-artifact-2`; coordinator should reconcile before a portable real A06a preflight over these exports.
- A10a validator contract: forest component bundle and optional complete `a10-input-package.json` validated through `ml_ensemble_evidence.validate_ensemble_package` for fold 1-4 + development OOF evidence, preserving rescoreable-box representation, per-block fit-manifest hashes/cutoffs, fallback metadata and outcome evidence.
- A16a/A16b canonical scoring/minutes: all exported draws use complete coherent 16-field observed lines plus aligned float64 minutes; exact stored primary/alternate/minute line scores and arbitrary rescoring verified through `scoring_line.score_box_arrays` / `model.score` (including bonuses, negatives, fractional minutes, strict ties).
- A17a/A17b evidence classifier: training label snapshot/outcome eligibility uses shared classification; unverified required discipline never silently relabeled authoritative; missing required donor fields rejected not zero-filled.

## 2. Changed files, functions and CLI

Focused source patch (against frozen integration source): `implementation/goal-corrective-a08-patch-20261222T173938Z.diff` (SHA-256 `ba56e2906f2bb13f795e06a78b140575140e93ec4076175aeb2304e1485864de`, 4,996 lines; `patch --dry-run -p1` clean against integration). Only source/tests are included; artifacts/reports/data/caches excluded.

- `fantasy_projections/ml_forest.py`
  - `ForestDonorCandidate.fit(...)`: additive `fit_manifest`, `fit_manifest_builder`, `enforce_origin_before_cutoff`; strict rejection of training case origins at/after cutoff, case feature input availability after artifact cutoff, and donor outcome `revisionKnownFrom` after artifact cutoff; exact fit-manifest training-outcome membership check; partition provenance now includes training case/outcome/growth/donor hashes, growth/donor date hashes, fit cutoff/boundary/latest-included date, fit manifest source/hash and strict-origin flag.
  - `verify_development_export(...)`: unchanged core line/draw/scoring verification plus lazy hook to `ml_forest_oof.verify_oof_export_extensions` for corrected OOF metadata/cutoff/cohort checks.
  - `cli_command(...)`: lazy dispatch for `forest-oof*` actions to `ml_forest_oof.cli_command`; existing forest actions unchanged.
- `fantasy_projections/ml_forest_oof.py` (new, additive experimental module)
  - `validate_corrected_forest_manifest`, `_validate_block_cutoff`, `_validate_block_validation_entries`, `describe_target_block`
  - `prepare_block_training_context`, `_prepare_training_snapshot`, `_select_training_cases`, `_make_fit_manifest_builder`, `fit_context_candidate`, `build_validation_cases`, `validate_cases_with_fit`
  - `tune_forest_on_earlier_folds`, `select_frozen_config_for_block` (re-evaluates the existing `ff.TUNING_GRID` default on strictly earlier corrected rolling folds; freezes per-target selection; fold 1 emits explicit `no_earlier_eligible_validation_folds_for_tuning` blocker and uses predeclared default config)
  - `export_corrected_forest_oof` (compact globally unique sampled complete-line table + per-case `drawLineIndex`, exact primary/alternate/minute line scores, aligned minutes, discipline flag, override zero line, enriched case metadata with fallback provenance/support/counts, cohort stream with explicit excluded rows, full/common cohort coverage, deterministic gzip/NPZ, stored-sample re-simulation verification per block)
  - `verify_oof_export_extensions` (row fit-manifest hashes/cutoffs, origin/max-input availability strictly before origin, disjoint fit/evaluated outcomes, earlier-fold window/canonical fold checks, no fold 1-4 later-pool rows, fallback metadata, draw/index bounds, cohort consistency)
  - `grade_forest_oof_export`, `_load_released_export_for_grading`, grading/stat/rare-stat accumulators (matched exact common case IDs; FPTS CRPS/Brier/coverage/width/pinball + paired week/date bootstrap; marginal count/rare-stat diagnostics when complete lines available; fixture-stub classification explicit)
  - `build_forest_a10_package` (writes `forest-component-bundle.json`, `forest-a10-package-manifest.json`; writes/validates complete `a10-input-package.json` only when released comparator export + baseline fit manifests are available or explicitly synthetic fixture)
  - `cli_command` for `forest-oof`, `forest-oof-grade`, `forest-oof-package`
- `fantasy_projections/__main__.py`: additive experimental `ml forest-oof`, `forest-oof-grade`, `forest-oof-package` subparsers (no default/production path changes).
- `fantasy_projections/test_ml_forest_oof.py` (new): 10 focused acceptance tests using synthetic corrected fixture + revision store.

## 3. Verification commands and results

All commands run from the isolated track with pinned venv and external pycache.

- **Targeted new tests:** `PY -m unittest -v fantasy_projections.test_ml_forest_oof` → **10 tests OK** (25.37 s)
  - Covers corrected manifest rejection; honest earlier-fold membership/cutoffs/no-later-pool; earlier-fold-only tuning freeze; compact unique line table/index bounds/alternate rescore/custom bonuses/ties; cutoff rejection/tamper; fixed-timestamp exact reproducibility; thin/zero-donor fallback + official zero override + missing-feature fallback provenance; released fixture comparator grading + marginal/rare diagnostics; A10 component + fully validated synthetic fixture package; bounded CLI run.
- **Targeted existing integration tests:** `PY -m unittest -v fantasy_projections.test_ml_forest fantasy_projections.test_ml_scoring_adapters fantasy_projections.test_ml_scoring_line` → **53 tests OK (skipped=1)** (13.49 s; skip is the pre-existing stale legacy real-head artifact skip).
- **Compile:** `py_compile` of all `128` Python files in track (source/tests/artifacts script) → **OK**; `122` top-level `fantasy_projections/*.py` compile OK.
- **Synthetic fixture reproduction script:** `PY implementation/artifacts/a08-forest-oof-20261223/reproduce_synthetic_fixture.py` → 154 cases, 24 unique lines, 16 draws/case, A10 package valid.
- **Full merged suite:** `PY -m unittest $(ls fantasy_projections/test_*.py | sed 's#/#.#g; s#\.py$##')` → **988 tests in 677.493 s — OK (skipped=2; both pre-existing stale legacy real-head artifact skips)**; durable log `implementation/artifacts/a08-forest-oof-20261223/full-regression-test.log` SHA-256 `9fbe2be62d18a747c436a44e06747b70160b27dc4f97f8340eefeafc6ccc2e46`. The same full suite was also 978 tests OK (2 skipped) at the frozen integration checkpoint; this track adds the 10 A08 tests and changes no other test expectations.
- **Preservation:** integration source manifest verified unchanged; baseline DB SHA-256 unchanged `28b9d07a...6a1c7`; baseline `MANIFEST.sha256` OK; main/shared/plan/integration/data untouched; track `data` symlink unchanged.

## 4. Synthetic fixture integration artifacts (NOT REAL EVIDENCE)

Artifact root: `implementation/artifacts/a08-forest-oof-20261223/` (`SHA256SUMS` verified; 37 files). Everything under `synthetic_fixture/` is explicitly labelled `evidenceKind=synthetic_fixture`, `syntheticOnly=true`, `notRealEvidence=true`, `authoritativePointInTime=false`; it is bounded contract/smoke evidence only and must never count toward real coverage, performance or release gates.

Key paths / hashes (full list in `SHA256SUMS` and blocker JSON):

| Artifact | Path (relative to artifact root) | SHA-256 |
| --- | --- | --- |
| Real blocker / expected inputs | `real-input-blocker-and-expected-inputs.json` | `5db737c509320182efd8f31c952ffbaab72e93ae19967299d7b9b3f9938c8fee` |
| Reproduce script | `reproduce_synthetic_fixture.py` | `d6f111b4d7ccbccabb67e2059d28146820d79942595822302ef00419fa67eed9` |
| Artifact `SHA256SUMS` | `SHA256SUMS` | `2989a4517f77d2793fc7c730840c3a7993b26c6e4c3b031f829ba0c0b555ba3f` |
| Full merged test log | `full-regression-test.log` | `9fbe2be62d18a747c436a44e06747b70160b27dc4f97f8340eefeafc6ccc2e46` |
| Synthetic corrected manifest | `synthetic_fixture/corrected-split-manifest.json` | `e4eb87653871f7cc6ef70dbcb920eb15460cdbf44246d2825ee70ef0663b8288` |
| Synthetic run manifest | `synthetic_fixture/run-manifest.json` | `3a05bab2a6492d18a5339700e02dce2265e07a8853d6d8f2625efb0f56ad725f` |
| Synthetic export manifest | `synthetic_fixture/export/manifest.json` | `317a9ce3af2b7e3caeafee77c393c3a3f2c7a4eaa28d89908fbff19bb118cf44` |
| Synthetic export manifest canonical hash | in manifest `manifestSha256` | `c975b3999891f7f4f12b6c5f31f68ff72319535fb732acd70681b3b0bb39dd68` |
| Synthetic development lines | `synthetic_fixture/export/development_lines.npz` | `475489c28a4f1d715388f845be79868683d465faefe12c7b44d47a490c9c335d` |
| Synthetic cases metadata | `synthetic_fixture/export/cases.jsonl.gz` | `4087b6d1f42dbee58381a3fdb98b9ea16e3fe4a3226ca79b3c0f589c03b15543` |
| Synthetic cohort metadata | `synthetic_fixture/export/cohort.jsonl.gz` | `41f7e689693f92010b3d545e4bf6e07f9e9606a473be5511db321441b611dcfb` |
| Synthetic grading report | `synthetic_fixture/grading.json` | `6e190a2522f02f317cd4093c624f61eaed1140e009e8c91a924e98c3cbb82756` |
| Synthetic A10 package manifest | `synthetic_fixture/a10/forest-a10-package-manifest.json` | `5bc31c3380bc224a772a9edfbbe0ca74e36b2f0d9691f78464fd36145a51cf2a` |
| Synthetic A10 validated package | `synthetic_fixture/a10/a10-input-package.json` | `79f2d577514737d6de5b75bb996150cef7c40ac15183104bf1ff6e292dd8fce9` |

Synthetic per-fold run facts (from `synthetic_fixture/run-manifest.json`):

| Block | Fit cutoff | Fit ID | Training outcomes / cases | Growth / donor dates | Donor outcomes | Validation cases / outcomes | Tuning selection |
| --- | --- | --- | --- | --- | --- | --- | --- |
| fold_1 | `2025-12-29T11:59:59.999999+00:00` | `57c635758154f3b2609a0003832edec8` | 72 / 216 | 4 / 2 | 24 | 28 / 24 | predeclared default (10/40); blocker `no_earlier_eligible_validation_folds_for_tuning` |
| fold_2 | `2026-01-28T23:59:59.999999+00:00` | `b2e8f62f80b8369065fb9d58cace7cb7` | 96 / 244 | 6 / 2 | 24 | 28 / 24 | grid-selected on `[1]` (8/25) |
| fold_3 | `2026-02-25T23:59:59.999999+00:00` | `7814f2682ea55f80b8f65783fd34f16f` | 120 / 272 | 8 / 2 | 24 | 28 / 24 | grid-selected on `[1,2]` (8/25) |
| fold_4 | `2026-03-25T23:59:59.999999+00:00` | `d5d54f161c73139e01be3ac500926fb4` | 144 / 300 | 9 / 3 | 36 | 28 / 24 | grid-selected on `[1,2,3]` (8/25) |
| split_development | `2026-09-28T11:59:59.999999+00:00` | `56579b556308c06fd55839bc5de91dbb` | 192 / 400 | 12 / 4 | 48 | 42 / 36 | grid-selected on `[1,2,3,4]` (8/25) |

Synthetic coverage / verification: full/common cohort 154/154 cases (132 outcomes), exported available 154, excluded 0, unique sampled complete lines 24, all-block stored-sample verification on every exported row (`storedSampleValidation.totalChecked=154`, all valid), all row cutoffs strictly before origin and fit manifests disjoint from evaluated outcomes, no earlier-fold later-pool rows. Synthetic fixture-stub grading matched 154/154 cases, non-production fixture class; synthetic metrics are fixture smoke values only and are not predictive evidence. Synthetic A10 package validated (`validate_ensemble_package` valid) with forest + fixture-stub released baseline; component-only build also writes explicit blocker when no released comparator is supplied.

## 5. Real evidence blockers and expected inputs

Exact machine-readable blockers and reproducible expected commands/inputs are in `implementation/artifacts/a08-forest-oof-20261223/real-input-blocker-and-expected-inputs.json` (SHA-256 above). Summary:

- **Blocked by checkpoint-3 freeze (must remain explicit):**
  - No authoritative historical origin roster/schedule revisions; restored baseline snapshot cutoff `2026-12-17T10:27:02+00:00` / dataThrough `2026-12-15`; A12b 127,638-case/42,546-outcome matrix is retrospective diagnostic fallback only (NOT PIT) and full files are absent.
  - No historical closing vintages, advanced/opportunity rows, dated injury archive, final status/posted-total/nba_final_box evidence; 13,456/35,084 played baseline rows provisional-only under active weights (21,628 authoritative scorable).
  - No genuine released comparator package (no authoritative real case/split manifest and no verified production reference matching current model/scoring); fixture-stub comparator is non-production only.
  - No current-contract fitted head artifacts / genuine A03b/A10 baseline fit manifests; final candidate fitting/activation on unfrozen/non-authoritative evidence is not authorized.
- **Exact expected inputs once authoritative evidence is available:** corrected dataset directory (`pit-ml-features-2`, `origin-only-feature-contract-1`, `pit-ml-feature-dataset-2`, 283 columns SHA `f4c64fb0...c7246d`) with per-case `inputProvenance`, authoritative outcome revision store rows/DB; frozen corrected split manifest `pit-ml-split-manifest-2` with membership entries and all six rolling folds/static cutoffs; genuine A03b `released-comparator-export-1` with complete lines + aligned minutes for the common cases; genuine baseline component fit manifests for complete A10 packaging.
- **Reproduce real run once authorized:**
  ```bash
  PY -m fantasy_projections ml forest-oof \
    --input <frozen_corrected_dataset_dir> \
    --corrected-manifest <frozen_corrected_split_manifest.json> \
    --revision-db <read_only_db_copy.sqlite3> \
    --artifact-dir <out/a08/artifacts> --output-dir <out/a08/export> \
    --run-manifest <out/a08/run-manifest.json> \
    --folds 1,2,3,4 --splits development \
    --draw-count 320 --tuning-draw-count 160 \
    --evidence-kind real --require-authoritative \
    --released-export <frozen_released_comparator_export.json> \
    --grade-output <out/a08/grading.json> \
    --a10-output-dir <out/a08/a10> --output <out/a08/run-summary.json>
  PY -m fantasy_projections ml forest-oof-package \
    --input <frozen_corrected_dataset_dir> --export-dir <out/a08/export> \
    --output-dir <out/a08/a10> \
    --released-export <frozen_released_comparator_export.json> --evidence-kind real
  ```
  The real runner fails closed if the corrected manifest, authoritative inputs, fit manifests or origins are missing/leaking.

## 6. Limitations / A10 handoff

- Real coverage/performance/gate status is **blocked** as above; only synthetic fixture smoke artifacts exist. No real fold 1-4/development export or real grading was produced, per authorization.
- Fold 1 has no earlier fold evidence for tuning; it explicitly records a blocker and uses the predeclared starting-spec default config. Later folds freeze settings only from strictly earlier corrected rolling folds; development uses folds 1-4 only.
- A10 complete real input package requires a genuine released comparator export and genuine released-baseline fit manifests; the forest component bundle + handoff manifest are always written and preserve representation (`rescoreable_box`), component id `task3_forest_box`, per-block fit manifest hashes/cutoffs, and artifact hashes.
- Apply integration source patch `implementation/goal-corrective-a08-patch-20261222T173938Z.diff` to the frozen integration copy (or coordinator's next integration workspace). Do not copy track artifacts into source; artifact hashes/paths are listed above and in `implementation/artifacts/a08-forest-oof-20261223/SHA256SUMS`. Coordinator/A10 should consume `forest-component-bundle.json` + `forest-a10-package-manifest.json` for merging with A03/A07/A09d, and reconcile A06a's stale artifact-version constant before portable real preflight.
