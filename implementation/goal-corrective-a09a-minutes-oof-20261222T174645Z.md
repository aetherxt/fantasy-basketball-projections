# Goal Corrective A09a — Corrected minutes/overtime OOF artifacts and shared exposure fixtures

- **Assignment:** corrective goal **A09a — Minutes and exposure OOF** in [`plan/corrective-audit/component-heads-and-composer.md`](../../../../plan/corrective-audit/component-heads-and-composer.md), with assignment A05 physical exposure invariants and checkpoint-3 freeze authorization.
- **Track (only writable area):** `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-a09a-20261221-022627`
- **Frozen integration source (read-only):** `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-track-merge-goal-corrective-20261221-022627` (`sourceTreeHash=1162d4f84a34a7f002d748fbe95eab47df82f779afda7e621c203090c12f8be8`, manifest raw SHA-256 `c38fded880a34820906b9a3c1630a084a5ade4e8cb433bd927fd28e8f41902f4`)
- **Baseline (read-only):** `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-20261221-022627`
- **Report UTC:** `2026-12-22T17:46:45Z` (`20261222T174645Z`)
- **Status:** A09a source/tests/production interface/normal CLI and deterministic **synthetic-only** fixture artifacts implemented and verified in the isolated track. **Real fold OOF artifacts are explicitly blocked** by checkpoint-3 evidence gaps (no authoritative frozen corrected dataset, no authoritative historical origin roster/schedule revisions, no current-contract fitted heads); no real OOF, calibration, release-gate or predictive-performance claim is made. No merge, activation, default/scoring/constraint/refresh/retention change or production DB write was performed.

## 1. Scope and preserved boundaries

Implemented in the isolated track:

- `fantasy_projections/ml_minutes_oof.py` (new): corrected earlier-only fold fitting/export runner, artifact loader/verifier, production inference adapter, deterministic shared seeded exposure fixture builder, clearly labeled synthetic fixture dataset/bundle generator, and additive CLI dispatcher.
- `fantasy_projections/test_ml_minutes_oof.py` (new): 11 focused tests covering membership/cutoff/tuning/evidence/artifact/fixture/CLI behavior.
- `fantasy_projections/ml_minutes.py` (minimal patch):
  - lazy dispatch of `minutes-oof-*` commands to `ml_minutes_oof` (default/legacy minutes commands unchanged);
  - minimal bounded-water-fill fix in `rescale_regulation_quarters_batch` (`x = np.where(free, x + new_free, x)`) so uncapped proportional allocations are preserved when redistributing residual capacity; necessary so valid multiple-zero-weight shapes keep zero-weight periods exactly zero when the positive weights have enough capacity (e.g. regulation 24 with shape `[0.6, 0, 0.4, 0]` -> `[12, 0, 12, 0]`); bounds/sum invariants unchanged and all existing A05/A16 tests pass.
- `fantasy_projections/__main__.py`: additive parser entries for `minutes-oof-fit`, `minutes-oof-export-fixtures`, `minutes-oof-verify`, `minutes-oof-build-synthetic-fixture` (lazy imports preserved; production CLI defaults unchanged).
- `fantasy_projections/fixtures/goal_corrective_a09a/{contract.json,README.md,SHA256SUMS}`: compact contract metadata only (no weights/rows; not real evidence).
- Handoff artifacts (outside source patch): `implementation/fixtures/a09a_minutes_oof_synthetic_bundle/` (35 files + `SHA256SUMS`, 5,035,385 bytes, bytes-identical across two independent full builds) and `implementation/goal-corrective-a09a-artifact-hashes-20261222T174645Z.json`.

Preserved:

- All frozen contracts: `FEATURE_VERSION=pit-ml-features-2`, `FEATURE_CONTRACT_VERSION=origin-only-feature-contract-1`, `DATASET_VERSION=part2-task1-feature-dataset-2`, `SPLIT_MANIFEST_VERSION=part2-task1-split-manifest-2`, `ARTIFACT_CONTRACT_VERSION=part2-task1-artifact-2`, `CUTOFF_CONTRACT_VERSION=pit-cutoff-1`, `FIT_MANIFEST_VERSION=pit-fit-manifest-1`, `EXPOSURE_CONTRACT_VERSION=shared-exposure-1`, `CONTRACT_VERSION=shared-prediction-outcome-1`, `CLASSIFIER_VERSION=result-evidence-1`, 283 feature columns.
- Legacy `ml_minutes` candidate/version (`part2-task4-minutes-1`), legacy `minutes-fit`/`minutes-replay`/`minutes-export-fixtures` behavior and all default forecasting/scoring paths.
- A05 physical exposure invariants (`0 < regulation <= 48`, `overtime >= 0`, `game = regulation + overtime`, `OT >= game - 48` above 48, quarter profiles `[0,12]` summing to regulation, OT column aligned, cap/documented cap semantics, whole-game 49 truncation, deterministic paired streams/scenario IDs); A16a/b canonical scoring-line/minutes contract; A17a/b evidence classifier; A06a/b hash-listed portable artifact/checksum conventions; A10a fit-manifest cutoff/role validation (`artifactCutoffs` includes `component`, `calibration_transform`, `donor_reference`, `preprocessing`; top-level cutoff consistency).
- Checkpoint-3 authorization: no final candidate was fitted on unfrozen/non-authoritative data; no authoritative historical origins/schedule revisions exist (`schedule_revisions=0`, `team_game_revisions=0`, `role_events=0`, `opportunity_features=0`, `player_advanced_features=0`, `team_game_availability=0`); A12b real rows remain diagnostic retrospective fallback only and absent; legacy v1 artifacts/later folds are never reused.

## 2. Implementation details

### 2.1 Corrected fold membership, cutoffs, and earlier-only tuning

- `load_corrected_manifest` validates `pit-ml-split-manifest-2`, feature version and schema hash.
- `resolve_artifact_blocks` supports rolling folds (`fold_1..fold_6`), corrected split artifacts (e.g. `split_development`) and optional predeclared refit periods.
- `extract_fold_training_membership`:
  - requires a non-placeholder validated corrected `fitManifest` whose cutoff is strictly before the block's earliest validation origin (and within rolling fold `trainEnd`/`validationStart`);
  - uses `trainingOutcomeIds` from the corrected manifest and, when supplied, an as-of-cutoff `training_label_snapshot` (equality required) or builds one read-only from a revision store; without either, uses outcomes only after rejecting labels/revisions/targets unavailable after the cutoff;
  - rejects training/validation outcome overlap (`same-block fit`), target dates after cutoff, targets/revisions known after cutoff, and case origins at/after cutoff;
  - validates case input provenance with A01b/A01c rules (leakage/non-authoritative/missing excluded or rejected under authoritative mode);
  - classifies outcomes through A17a/A17b `grading_evidence.ml_outcome_classification`: only verified-played, regular-season, complete authoritative scoring evidence enters authoritative training rows (under active primary `tf/ff` weights provisional unverified-discipline outcomes are excluded with structured reason); zero-discipline weight configurations allow them;
  - weights each outcome's included origins to sum to 1.
- `tune_minutes_head_earlier` uses the original task-4 quantile/design (`[0.10,0.25,0.50,0.75,0.90]`, grid `15/31 x 40/80`, HGB lr=.05 max_iter=200 l2=1 seed=20261220 early_stopping=False; equal-fold weighted pinball selection). Only strictly earlier corrected rolling folds are eligible; validation labels for tuning must have been available at the current artifact's static fit cutoff. Current/later folds are explicitly recorded in `excludedTuningBlocks`. Fold 1 has no earlier block and explicitly keeps the original base settings (`default_base_settings_no_earlier_tuning_blocks`); no same-block tuning occurs. Wall-clock timing is stripped from persisted tuning records so artifacts are byte-reproducible.
- Fit/export `fit_minutes_fold_artifact` / `fit_minutes_oof_bundle` carries:
  - fit cutoff/boundary/latest included date, feature cutoff, max input availability/source/quality, `artifactCutoffs`, calibration cutoff, `modelVersion`, `calibrationVersion=minutes-uncalibrated-identity-1`, `preprocessingVersion=pit-minutes-preprocessing-1`, feature/target/exposure versions;
  - exact used training outcomes/date range/training cases/evidence counts/case exclusions, target mode (`verified_regulation_minutes` preferred; whole-game fallback when coverage/min rows insufficient), HGB seed, default draw count;
  - shape provenance (`periodShapeVersion`, pooled/stratum shares, row counts, source/assumption, period bounds, fallback policy), OT donor aggregate metadata, exposure sampling RNG stream/seed policy/scenario-ID rule, tuning metadata (full in payload, compact in bundle index);
  - `validationCoverage` on the fold validation cases using evidence validation + `_predict_quantiles` only (labels never used for fit/tuning; `usedForFit=false`).
- `fit_minutes_oof_bundle` records per-fold fitted/blocked status, counts, artifact/fixture hashes, evidence labels and explicit blockers; a blocked fold (no eligible rows/cutoff rejection) is preserved with reason rather than substituted from later data.

### 2.2 Artifact format, production interface, and version/cutoff rejection

- Artifacts use `mr.save_artifact` (`part2-task1-artifact-2`) with `fitManifest` + flat node arrays (`payload.json`/`arrays.npz`/`artifact_manifest.json`), self-hash integrity, raw-file SHA-256 `files`, bundle `SHA256SUMS`.
- A09a-specific fields: `artifactKind=minutes-oof-fold`, `minutesOOFVersion=pit-minutes-oof-1`, `minutesOOFArtifactVersion=pit-minutes-oof-artifact-1`, `blockId`, `fold`/`foldLabel`/`foldInfo`, `evidenceKind` (`real_oof` or `synthetic_fixture_not_real_oof`), `syntheticOnly`, `notRealEvidence`, `fitCutoffs`, `exposureContractVersion`/`exposureFixtureVersion=pit-minutes-oof-exposure-1`, `shapeProvenance`, `trainingMembership`, `tuning`, `validationCoverage`, `oofProvenance`.
- Production inference interface for A09d:
  - `load_minutes_fold_artifact(path, *, allow_synthetic_fixture=False, origin=..., target_date=..., fold=..., evaluation_start=..., evaluated_outcome_ids=..., require_authoritative=...)` -> `MinutesOOFHead`.
  - Default loader rejects synthetic fixture bundles, legacy contract versions, placeholder manifests, wrong artifact kind/module/artifact versions, wrong fold, inconsistent synthetic labels, missing required cutoff roles, missing shape provenance, hash tampering, origin/cutoff leakage, max-input availability leakage, and evaluated-outcome overlap.
  - `MinutesOOFHead` exposes `.predict_exposure(case, draw_count, seed, cap_events=..., known_caps=..., include_period_profiles=True)` (validated with `validate_minutes_exposure` + seed/identity), `.predict(...)` (adds/validates `predictionOutcome` usable/fallback/excluded status + fallback metadata + evidence status + `minutesValidation`; official status-zero remains outside played exposure via `StatusOverrideError` and is handled by composer), `.validate_output(...)`, and candidate attributes/`__getattr__` delegation so it can be wrapped directly by A09d/`ml_components_real.RealMinutesHead`.
  - `verify_minutes_oof_bundle(root, require_real=False)` verifies `SHA256SUMS`, manifest/artifact/fixture hashes, versions, synthetic/real labels, loader checks, required exposure scenario coverage, per-draw alignment/physical bounds; `--require-real` rejects the synthetic bundle.
- CLI (additive, inactive; no production default changes):
  - `python -m fantasy_projections ml minutes-oof-fit --input <dataset_dir> [--manifest <corrected_manifest.json>] [--db <readonly_db>] [--targets <targets.json>] --artifact-root <dir> [--folds 1,2,...] [--include-splits development] [--include-refit-periods] [--scoring primary|alternate|minute|minute_weighted] [--fixture-draw-count N] [--default-draw-count N] [--synthetic-fixture] [--skip-fixtures] [--execution-timestamp ...] [--coverage-threshold 0.80] [--minimum-rows 200] [--tuning-max-iter N] [--tuning-configs L:M,...] [--tuning-quantiles q,...] [--allow-non-authoritative] [--fail-fast] [--output summary.json]`
  - `minutes-oof-export-fixtures --artifact-root <dir> --input <dataset_dir> [--manifest <corrected_manifest.json>] [--folds ...] [--include-splits ...] [--fixture-draw-count N] [--allow-synthetic-fixture] [--output ...]`
  - `minutes-oof-verify --artifact-root <dir> [--require-real] [--output ...]`
  - `minutes-oof-build-synthetic-fixture --output <fresh_dir> [--fixture-draw-count 16] [--folds ...] [--include-splits development] [--execution-timestamp ...] [--minimum-rows 1] [--coverage-threshold 0.80] [--tuning-max-iter N] [--tuning-configs L:M,...] [--tuning-quantiles q,...]` (defaults use original full HGB/tuning design; fixture-bundle command in report used full defaults except `--fixture-draw-count 8`).

### 2.3 Shared seeded exposure fixtures per fold

`build_fold_exposure_fixtures` emits a deterministic JSON package per artifact/fold (`fixtureVersion=pit-minutes-oof-exposure-1`) with 14 scenarios and shared fold seeds (`foldSeedBase 20261220 + foldIndex*1000` + deterministic scenario offset), PCG64 stream, unique `{caseId}::draw::{i:04d}` IDs, and aligned `gameMinutes`/`regulationMinutes`/`overtimeMinutes`/`scenarioIds`/`fallbackFlags`/`sourceFlags`/`periodProfiles`:

1. `fold_validation_case_1`, `fold_validation_case_2` (candidate-predicted from fold candidates on validation-window cases);
2. `sparse_player` (zero-history/sparse player case);
3. `short_game_proxy` (documented `trend_minutes_l3_minus_l8=-6` short-game proxy);
4. `documented_cap_18` and `documented_tiny_cap_0_5` (caller cap assumption + cap provenance, strictly capped positive draws);
5. `all_missing_features_fallback` (explicit pooled fallback, fallback flags);
6. synthetic hard scenarios: `multi_overtime_55` (55=45+10, 58=48+10), `regulation_48_exact`, `whole_game_49_truncated_fallback` (49 with zero OT -> 48+0, fallback flags + truncation provenance), `very_short_appearance` (0.001 min), `partial_shape_fallback` (equal-quarter fallback provenance), `multiple_zero_weight_shape` (`[0.6,0,0.4,0]` with zeroWeightPeriods `[1,3]`), `no_earlier_donor_truncated_49` (no earlier OT support -> labelled 48 fallback).

Each scenario records an alignment/physical validation report; all exposures validate under `ml_minutes.validate_minutes_exposure` and pass `ml_replay.component_output_contract_example`/`validate_component_output` per-draw alignment in tests.

## 3. Commands and verification results

Pinned Python: `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python` (Python 3.14.10, numpy 2.5.5) with `OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2`.

### 3.1 Targeted tests

```bash
cd /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-a09a-20261221-022627
PYTHONPATH=. "$PY" -m unittest fantasy_projections.test_ml_minutes_oof -v
```

Result: **Ran 11 tests in 29.9s — OK**. Coverage includes earlier-only membership/tuning, later-outcome mutation invariance, cutoff/same-block target/revision rejection, A17a provisional/DNP/unknown classifier and synthetic label guards, blocked-fold reporting, 49/48/55/short/partial/no-donor/multiple-zero-weight/quarter invariant checks, cap/tiny-cap/sparse/short scenarios, exact per-draw alignment/scenario IDs, downstream component alignment, 1200-draw invariants, deterministic repeated fixtures/seeds, read-only load, tamper/version/legacy/wrong-fold/cutoff-role/evidence-label rejection, `verify` valid/tampered/require-real behavior, usable/fallback/excluded statuses and official override rejection, and normal CLI fit/verify/export/synthetic-builder flow.

Existing affected dependency modules:

```bash
PYTHONPATH=. "$PY" -m unittest fantasy_projections.test_ml_minutes fantasy_projections.test_ml_components_real fantasy_projections.test_ml_corrected_dataset
```

Result: **Ran 47 tests in 23.487s — OK (skipped=1)** (the skip is the pre-existing optional stale-legacy-artifact integration test).

### 3.2 Full merged suite, compile, patch apply check

```bash
PYTHONPATH=. FANTASY_PROJECTIONS_BASELINE_DB=<baseline>/data/player-projections.sqlite3 \
  "$PY" -m unittest $(ls fantasy_projections/test_*.py | sed 's#/#.#g; s#\.py$##')
```

Result: **Ran 989 tests in 623.999s — OK (skipped=2)** (50 existing test modules + new `test_ml_minutes_oof`; skips are the two pre-existing optional stale legacy artifact tests). Saved log: `implementation/goal-corrective-a09a-full-suite-20261222T174645Z.log`.

- `py_compile` of all 122 top-level track Python modules (including new module/tests) with external cache prefix: **OK**.
- Patch apply check in `/tmp/opencode/a09a-apply-check` copy of integration `fantasy_projections`: `patch -p1 --dry-run` and `patch -p1` clean, `cmp` byte-identical for all seven patched/new source/test/fixture files, `py_compile` of patched files **OK**. Temp copy removed.

### 3.3 Deterministic synthetic-only fixture bundle

```bash
PYTHONPATH=. "$PY" -m fantasy_projections ml minutes-oof-build-synthetic-fixture \
  --output /tmp/opencode/a09a-final-full --fixture-draw-count 8
```

Result: exit 0; **62.033s**; 7 artifact blocks fitted, 0 blocked (fold_1..fold_6 + split_development); 98 exposure scenarios (14 x 7) validated. Bundle moved to `implementation/fixtures/a09a_minutes_oof_synthetic_bundle/`; 36 files / 5,035,385 bytes; `minutes-oof-manifest.json` raw SHA-256 `4c7e85e425e208cb4a3fd2f8e6c284a125b8e1a3244af75a4e8128539d6f0463`; `SHA256SUMS` SHA-256 `3f9ed100eaae2d50bf44458c802c4d73b9c1506520d9f93703f08b8caa822943`; `README.md` SHA-256 `ddeeabe4b6ba705e1f569515e8ec08006aadcd34e4dfdc5e25b9ca3c783518c7`.

Reproducibility: a second independent full build to another fresh path produced **byte-identical** output (`diff -qr` empty; identical `manifestFileSha256=4c7e85...` and `SHA256SUMS` SHA-256). `verify_minutes_oof_bundle` result: `valid=true`, `fittedCount=7`, `blockedCount=0`, `fixtureCount=7`, `exposuresValidated=98`, `syntheticOnly=true`, `sha256sums.verifiedFileCount=35`. `ml minutes-oof-verify --require-real` correctly exits non-zero (`synthetic fixture bundle rejected by require_real verification`). `(cd implementation/fixtures/a09a_minutes_oof_synthetic_bundle && sha256sum -c SHA256SUMS)` and `(cd fantasy_projections/fixtures/goal_corrective_a09a && sha256sum -c SHA256SUMS)` both **OK**.

### 3.4 Restored temp DB probe and baseline preservation

- Baseline DB raw SHA-256 before/after all work: `28b9d07a1a2c5fe6a1c858c5ba2374b116fd650cbea5a48286b108bc3926a1c7` (unchanged; `data` symlink read-only).
- Main DB raw SHA-256 unchanged: `9db32d971b175486f56f3b6ee711ff2df8b60e0a9b5e7d18ce0d271f95474a03`.
- Temp copy `/tmp/opencode/a09a-probe/player-projections.sqlite3` (hash identical before/after probe): `ml minutes-extract-targets` read-only probe succeeded (3.447s): 42,546 appearance rows, 7,462 non-played, 35,084 played, 34,914 verified regulation targets (99.52%), 170 fallback rows (158 missing quarter, 12 nonpositive regulation), 876 OT rows, 90 multi-OT (>5 min), max OT 10.0; table counts `schedule_revisions=0`, `team_game_revisions=0`, `role_events=0`, `opportunity_features=0`, `player_advanced_features=0`, `team_game_availability=0`. This probe only confirms legacy target extraction on the restored copy; it does **not** supply authoritative point-in-time origins/roster/schedule revisions and was not used to fit any artifact. Temp probe removed.

## 4. Fixture/artifact paths, hashes, and per-fold coverage

All artifacts below are **synthetic-only** (`syntheticOnly=true`, `notRealEvidence=true`, `evidenceKind=synthetic_fixture_not_real_oof`) and must not count as real evidence/OOF. Complete per-file list/hashes is in `implementation/goal-corrective-a09a-artifact-hashes-20261222T174645Z.json`.

Bundle root: `implementation/fixtures/a09a_minutes_oof_synthetic_bundle/` (`minutes-oof-manifest.json`, `SHA256SUMS`, `README.md`, `corrected_manifest.json`, `dataset/`, `artifacts/fold_1..6` + `artifacts/split_development`, `fixtures/fold_1..6_exposures.json` + `fixtures/split_development_exposures.json`).

| Block | Fit cutoff (UTC) | Target mode | Train outcomes / cases | Tuning status (earlier blocks) | Validation cases / outcomes / accepted | Artifact manifest SHA-256 (prefix/full in JSON) | Fixture SHA-256 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `fold_1` | `2025-12-31T23:59:59.999999+00:00` | verified_regulation_minutes | 16 / 48 | `default_base_settings_no_earlier_tuning_blocks` (none) | 24 / 8 / 24 (usable 24) | `3192d268...` / full in JSON | `e19884ba9ce62026f1f0f8919ed2583517321de1b9113e2f1cf76efe82de98b0` |
| `fold_2` | `2026-01-28T23:59:59.999999+00:00` | verified_regulation_minutes | 24 / 72 | `selected_on_earlier_folds` ([1]) | 24 / 8 / 24 (usable 24) | `5cb16fb1...` | `acaefce35dfd07ce5ff17d263164c8edc5e67c09bb593b17b7d938b0b4a16409` |
| `fold_3` | `2026-02-25T23:59:59.999999+00:00` | verified_regulation_minutes | 32 / 96 | `selected_on_earlier_folds` ([1,2]) | 24 / 8 / 24 (usable 24) | `b75caf3e...` | `45caca9e1dea5f1fa6a6cd354058ad50dc9e105e539339b97b3174f3af61f2a5` |
| `fold_4` | `2026-03-25T23:59:59.999999+00:00` | verified_regulation_minutes | 40 / 120 | `selected_on_earlier_folds` ([1,2,3]) | 36 / 12 / 36 (usable 36) | `a21da1ee...` | `d71683b7d88c2900bd19f454346e9857c2086e0b752d685e1d021c00a91bd4e5` |
| `fold_5` | `2026-09-30T23:59:59.999999+00:00` | verified_regulation_minutes | 76 / 228 | `selected_on_earlier_folds` ([1,2,3,4]) | 24 / 8 / 24 (usable 24) | `ec4ce929...` | `7d3848fb59020d1b30f33ea09e879433a1b1bcf4e9f3c788543fcdf4e5730042` |
| `fold_6` | `2026-10-28T23:59:59.999999+00:00` | verified_regulation_minutes | 84 / 252 | `selected_on_earlier_folds` ([1,2,3,4,5]) | 36 / 12 / 36 (usable 36) | `b02fc6e5...` | `a0450640763b25d01972c90b5f3c1ed4009ff54ead948286145d32235b0d8eaf` |
| `split_development` | `2026-10-01T11:59:59.999999+00:00` | verified_regulation_minutes | 76 / 228 | `selected_on_earlier_folds` ([1,2,3,4]) | 96 / 32 / 96 (usable 96) | `6e0255a9...` | `e550fbcf91e16d71d5559e8d108fd0a6b7cf76ec9e2ad390088692eba1cdab4a` |

Totals: 7 artifacts, 14 scenarios/fold (98 exposures), training outcomes 348 / cases 1044, validation outcomes 88 / cases 264 / evidence-accepted 264, shape provenance `training_verified_regulation_quarter_stints`, pooled rows per fold 16/24/32/40/76/84/76, 3 strata each. Dataset: 324 cases / 108 outcomes (`dataset/manifest.json` SHA-256 `4b7ccea456d8c3a2fa8a8d586b77fc90825f682839aaa8cf99a41cbd0b81384b`, `cases.jsonl.gz` `f68af875ae3db47299d4fb07b2d9641695e8c83796ba04d54ec7c4c5a988c3af`, `outcomes.jsonl.gz` `d6bf338596650013951042a125daf4f33176c74c60f12233cd146896b014aa4c`, `features.npz` `da97b72fa603f0a1edea6ef1ec5bd9176a7792b22103156c3fe1ab8a7febc99e`; `corrected_manifest.json` SHA-256 `a935188b6282b180e8ea1f3ebb3483540dca79f4b68c482edffdead87be80b1e`).

## 5. Real-data coverage status and explicit blockers

**No real fold OOF artifact or real exposure fixture was produced.** Per checkpoint-3 freeze (`implementation/merge-checkpoint-20261222T132741Z.md`, `freeze-manifest.json`, `membership.json`, state note):

1. **No authoritative frozen corrected dataset directory** (cases/outcomes/features + `pit-ml-split-manifest-2`) is present in integration. A12b's 127,638 cases / 42,546 outcomes are diagnostic retrospective fallback only (`fallback=127638`; schedule unavailable/unknown identity; not PIT) and full files are absent; all final candidate fitting on unfrozen/non-authoritative data is unauthorized.
2. **No authoritative historical origin roster/schedule revisions** (`schedule_revisions=0`, `team_game_revisions=0`; no historical closing vintages, advanced/opportunity evidence, dated injury archive, final status/posted totals) and 13,456/35,084 verified-played rows are provisional-only under active scoring weights (unverified required discipline; 21,628 authoritative scorable).
3. **No current-contract fitted minutes (or shooting/count/head) artifacts**; legacy `pit-ml-features-1` heads are rejected. Real released comparator and prospective confirmation/untouched-holdout inputs are also blocked.
4. Synthetic fixture artifacts are explicitly labeled and rejected by the production loader/`--require-real`; they are not claimed as real OOF, calibrated predictions, matched metrics, or release-gate evidence.

### Expected inputs and exact commands once frozen evidence exists

Expected inputs:
- Authorized frozen corrected dataset directory from A01b (`cases.jsonl.gz`, `outcomes.jsonl.gz`, `features.npz`, `manifest.json`) built with `--require-authoritative` and corrected split manifest (`rollingFolds`, `fitManifest` blocks with membership entries, `splits.development`);
- Verified regulation/overtime targets keyed by `outcomeId` with `targetType=verified_regulation_minutes`, `quarterMinutes`/`quarterSeconds`, `overtimeMinutes`, `wholeGameMinutes`, and `knownFrom` at/before each fold cutoff (current `minutes-extract-targets` output can seed this after authoritative revision-aware extraction; targets whose availability exceeds a fold cutoff are rejected by the runner);
- Optionally a read-only restored DB copy (`--db`) for as-of-cutoff revision-store snapshots; or explicit training-label snapshots.

Commands (run with pinned venv, thread caps, `PYTHONPATH=.`; use fresh output dirs):

```bash
# 1. Build/verify the authorized frozen corrected dataset (once source evidence is frozen)
"$PY" -m fantasy_projections ml build-corrected-features \
  --db <frozen_restored_readonly_copy.sqlite3> --start <YYYY-MM-DD> --end <YYYY-MM-DD> \
  --require-authoritative --include-outcome-ids --output <frozen_corrected_dataset_dir>

# 2. Fit earlier-only fold artifacts + shared exposure fixtures (no --synthetic-fixture)
"$PY" -m fantasy_projections ml minutes-oof-fit \
  --input <frozen_corrected_dataset_dir> \
  --manifest <frozen_corrected_dataset_dir>/manifest.json \
  --db <frozen_restored_readonly_copy.sqlite3> \
  --targets <frozen_verified_regulation_targets.json> \
  --artifact-root <real_oof_artifact_root> \
  --folds 1,2,3,4,5,6 --include-splits development \
  --fixture-draw-count 320 --default-draw-count 320 \
  --execution-timestamp <UTC> --output <fit_summary.json>

# 3. Re-export fixtures if needed, then require-real verification
"$PY" -m fantasy_projections ml minutes-oof-export-fixtures \
  --artifact-root <real_oof_artifact_root> \
  --input <frozen_corrected_dataset_dir> \
  --manifest <frozen_corrected_dataset_dir>/manifest.json \
  --folds 1,2,3,4,5,6 --include-splits development --fixture-draw-count 320
"$PY" -m fantasy_projections ml minutes-oof-verify \
  --artifact-root <real_oof_artifact_root> --require-real --output <verify.json>
```

If a fold has no genuine earlier coverage, the bundle records that fold as `blocked` with reason/blocker instead of substituting later folds; report usable/fallback/excluded cohorts separately. No real performance numbers can be reported until these inputs exist.

## 6. Integration and handoff instructions

- **Coordinator:** apply `implementation/goal-corrective-a09a-patch-20261222T174645Z.diff` (apply against frozen integration source; dry-run then `patch -p1`; touches only `fantasy_projections/__main__.py`, `fantasy_projections/ml_minutes.py`, new `fantasy_projections/ml_minutes_oof.py`, new `fantasy_projections/test_ml_minutes_oof.py`, and `fantasy_projections/fixtures/goal_corrective_a09a/*`). Copy/hand-off `implementation/fixtures/a09a_minutes_oof_synthetic_bundle/` separately as clearly synthetic-only fixtures (excluded from source patch); verify with `sha256sum -c SHA256SUMS`. No other files/dirs in integration were modified.
- **A09d:** consume real fold artifacts via `from fantasy_projections import ml_minutes_oof as mo`; `head = mo.load_minutes_fold_artifact(artifact_dir)` (default rejects synthetic; pass `allow_synthetic_fixture=True` only for fixture tests); bundle lookup: read `minutes-oof-manifest.json`, use `folds[blockId]["artifactDir"]`; `MinutesOOFHead` exposes `predict_exposure`/`predict`/`validate_output`, preserves paired scenario IDs/digests, validates shared exposure/A05 bounds/caps/quarters/OT, and reports canonical `predictionOutcome` usable/fallback/excluded statuses plus evidence/fit cutoff metadata; it is directly compatible with `ml_components_real.RealMinutesHead`/existing candidate interfaces. Use its common exposure fixture packages for shooting/count heads and verify all downstream lengths equal `drawCount`.
- **A10a/b:** artifact fit manifests include `fitManifestVersion=pit-fit-manifest-1`, `artifactCutoffs` roles (`component`, `calibration_transform`, `donor_reference`, `preprocessing`), `calibrationInformationCutoff`, top-level `trainingCutoff`/`maxInputAvailability`/`modelVersion`/`calibrationVersion`/`preprocessingVersion`, and no placeholder/legacy markers; synthetic artifacts must be labeled `evidenceKind=synthetic_fixture_not_real_oof` in ensemble packages and will fail `require_authoritative`/real gates. Synthetic-only artifacts must never be used for final OOF/ensemble validation.

## 7. Limitations and non-claims

- Real OOF performance, calibration, matched real-head comparisons, shot/count composition metrics, beat/threshold results and release-gate pass are **not** produced or claimed; checkpoint-3 blockers remain explicit.
- Synthetic fixture artifact counts/metrics/tuning values are contract-test outputs from deterministic synthetic records, not estimates of real player behavior.
- `minutes-extract-targets` probe on the restored copy is legacy current-row extraction (34,914 verified regulation rows) and is not authoritative point-in-time evidence; no real artifact was fitted from it.
- The water-fill precision fix in `rescale_regulation_quarters_batch` is included to preserve zero-weight periods under capped allocation; it keeps all bounds/sum invariants and passes existing A05/A16 tests, but integration owners should review it as a shared `ml_minutes.py` change (the rest of A05 behavior is unchanged).
