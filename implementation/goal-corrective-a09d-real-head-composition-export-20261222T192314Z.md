# Goal-corrective A09d — Real-head composition/export (durable handoff)

- **Assignment:** corrective goal **A09d — Real-head composition/export** in [`plan/corrective-audit/component-heads-and-composer.md`](../../../../plan/corrective-audit/component-heads-and-composer.md), row A09d.
- **Track (only writable workspace):** `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-a09d-20261221-022627`
- **Frozen integration source (READ-ONLY, cloned):** `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-track-merge-goal-corrective-20261221-022627` — `sourceTreeHash=1162d4f84a34a7f002d748fbe95eab47df82f779afda7e621c203090c12f8be8`; integration source manifest raw SHA-256 `c38fded880a34820906b9a3c1630a084a5ade4e8cb433bd927fd28e8f41902f4` verified OK.
- **Baseline DB (read-only symlink):** SHA-256 `28b9d07a1a2c5fe6a1c858c5ba2374b116fd650cbea5a48286b108bc3926a1c7` (unchanged before/after; baseline `MANIFEST.sha256` 124/124 OK). Main raw DB SHA-256 unchanged `9db32d971b175486f56f3b6ee711ff2df8b60e0a9b5e7d18ce0d271f95474a03`.
- **Pinned Python:** `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python`; thread caps `OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2`; external caches under `/tmp/opencode/a09d-pycache`.
- **Handoff UTC stamp:** `2026-12-22T19:23:14Z` (`20261222T192314Z`).
- **Status:** A09d implementation, tests, focused patch, synthetic-only matched fixture bundle and synthetic-only full composition/export artifacts complete. **No real OOF artifact/export was produced:** checkpoint-3 authorization and evidence gaps keep authoritative real heads/dataset/released comparator blocked. No arm was selected using validation outcomes, no candidate was activated, and default forecast/scoring/constraint/refresh/retention behaviour was not changed. All synthetic artifacts are explicitly labelled non-authoritative and are rejected as authoritative.

## 1. Scope, dependency base and preserved contracts

A09d owns real-head adapters, common exposure, whole-line/scoring validation, predeclared composition/ablation/dependence arms, the common predeclared case manifest, and fixed-cohort reviewer exports including per-case distribution evidence for A10.

The track was cloned from the frozen checkpoint-3 integration copy and the following completed dependency patches were applied (in this order) solely to provide the real fold artifact APIs/contracts for A09d implementation and tests; they are **not** included in the A09d patch and must be merged first by the integration coordinator:

| Order | Dependency patch (in its source track `implementation/`) | SHA-256 |
| ---: | --- | --- |
| 1 | `fantasy-projections-track-goal-corrective-a09a-20261221-022627/implementation/goal-corrective-a09a-patch-20261222T174645Z.diff` | `0d1b81c19401393a783cb526cea82b9ff09bbb4306c192654ea0d6e94946cb61` |
| 2 | `fantasy-projections-track-goal-corrective-a09b-20261221-022627/implementation/goal-corrective-a09b-patch-20261222T175919Z.diff` | `02bf28cc8f1dc58f9ca49ce45fb61a89fadb9c80c2c1e8fa80698d1e88169671` |
| 3 | `fantasy-projections-track-goal-corrective-a09c-20261221-022627/implementation/goal-corrective-a09c-patch-20261222T175429Z.diff` | `63556eb53a7d0390c20212e104d95f081cce8b594df0b6791de6d6bd58996bec` |
| 4 | `fantasy-projections-track-goal-corrective-a08-20261221-022627/implementation/goal-corrective-a08-patch-20261222T173938Z.diff` | `ba56e2906f2bb13f795e06a78b140575140e93ec4076175aeb2304e1485864de` |
| 5 | **A09d focused patch** (this handoff) `goal-corrective-a09d-patch-20261222T192314Z.diff` | `ca8499c0f82a0a0edf353e7c7872ca83dc18856087f3a5de1f32751d8a3052df` |

**A07 seam:** A07 may still be running and was not waited for or depended on. A09d's common case manifest is a shared contract (`goal-corrective-a09d-common-case-manifest-1`) covering `fold_1..fold_6` + `split_development`, broad enough for A07/A08 earlier-fold + corrected development work; A09d does not compose the forest/direct heads. A08 was applied only to verify the common dependency base; A09d source imports only A09a/A09b/A09c + shared A05/A16/A17/A03/A04/A10-inert contracts.

Frozen contracts respected: `FEATURE_VERSION=pit-ml-features-2`, `FEATURE_CONTRACT_VERSION=origin-only-feature-contract-1`, 283 columns (`featureColumnsSha256=f4c64fb0c4049f254058c0ae9035266ad4698026638968f4c6d232be87c7246d`), `CONTRACT_VERSION=part2-task1-shared-contract-2`, `DATASET_VERSION=part2-task1-feature-dataset-2`, `OUTCOME_VERSION=part2-task1-outcome-record-2`, `SPLIT_MANIFEST_VERSION=pit-ml-split-manifest-2` / `part2-task1-split-manifest-2`, `ARTIFACT_CONTRACT_VERSION=part2-task1-artifact-2`, `FIT_MANIFEST_VERSION=pit-fit-manifest-1`, `CUTOFF_CONTRACT_VERSION=pit-cutoff-1`, `EXPOSURE_CONTRACT_VERSION=shared-exposure-1`, `COMPONENT_CONTRACT_VERSION=shared-component-1`, `PREDICTION_CONTRACT_VERSION=shared-prediction-outcome-1`, A16a canonical scoring line (`model.score`, Decimal ROUND_HALF_UP, bonuses/negatives, per-draw float64 minutes), A17a/b evidence classifier, A04a/b prediction outcome/fallback contract. Defaults unchanged: `model.VERSION=quarter-role-closing-6`, strict Lock-In `FPTS > scoreToBeat`, Sleeper bonuses, joint disabled, retention pruning off default, refresh-on-request, experimental candidates inactive.

## 2. Changed files, functions and CLI (A09d focused patch only)

| File | Change | SHA-256 |
| --- | --- | --- |
| `fantasy_projections/ml_components_a09d.py` (new, 6,214 lines) | A09d composition/export implementation | `079fcf185201cbcc1ba49f22696c66d057e222bb5e3ba11f8c2c1e5486f1f9e3` |
| `fantasy_projections/test_ml_components_a09d.py` (new, 1,200 lines) | 12 acceptance tests (synthetic fixtures built in temp; synthetic-only) | `88acd08261260e019b3a2479f8d6ad6962732450900386e3f7c7070efe054e24` |
| `fantasy_projections/__main__.py` (+73 lines) | Additive lazy `a09d-common-manifest`, `a09d-compose`, `a09d-verify`, `a09d-real-blockers` parsers/dispatch; default CLI unchanged | `2aea6e0c969ca0a17a33320366f3463cabe75baa1ad7ac74ef4bd5e8eae84b7c` |
| `fantasy_projections/fixtures/a09d/contract.json` | Compact synthetic-only contract metadata (arms, scoring configs, versions, blockers, expected real commands) | `497c3af23715ae113d6c323bc3ef6212b11f6da36df8b91433eebd67d1dca49b` |
| `fantasy_projections/fixtures/a09d/README.md` | Synthetic-only warning/handoff note | `b37adea3bc35486db795cd44dd4ce57e9fca6e792bd99afe4dff79950eb8b9c2` |
| `fantasy_projections/fixtures/a09d/SHA256SUMS` | Checksums for fixture package | `b1ea0620e906b929157f30fce28701b542f9ef372f8dc85eed80ce8db1176881` |

Focused patch: `implementation/goal-corrective-a09d-patch-20261222T192314Z.diff` — 400,078 bytes, 7,772 lines / 6 files, SHA-256 `ca8499c0f82a0a0edf353e7c7872ca83dc18856087f3a5de1f32751d8a3052df`; excludes implementation reports/artifacts/data/caches and dependency patches. Verified applying cleanly to a fresh frozen-integration copy + dependency patches in order A09a→A09b→A09c→A08; all 6 files byte-identical to track, `py_compile` OK.

### Key functions/APIs (`ml_components_a09d`)

- **Common manifest:** `build_common_case_manifest`, `verify_common_case_manifest`, `case_manifest_lookup`, `_select_block_cases`. Predeclared before outcomes (function accepts no outcomes/actuals); deterministic date/role stratified selection (`targetDate`, `roleBucket`, seeded `sha256(seed|caseId)`); blocks `fold_1..fold_6` + `split_development`; records full eligible vs selected counts, periods/weeks, role/lead strata, explicit `selectionUsesOutcomes=false`, `stale1268IntersectionUsed=false`, canonical case IDs and manifest SHA-256. Optional bounded caps (`max_dates_per_block`, `max_cases_per_date_role`, `max_cases_per_block`) recorded in the manifest.
- **Real fold-head loading/validation:** `load_a09d_fold_heads`, `validate_fold_head_membership`, `validate_case_fold_evidence`, `_artifact_identity`, `_authority_check`. Loads A09a `MinutesOOFHead` / A09b `ShootingHeads` / A09c `FoldCountHeadModel` per fold with manifest/hash/version/fold checks, verifies per-head fit manifest cutoffs/max input availability/evaluated-outcome overlap, rejects synthetic artifacts by default and always when `require_authoritative=True`, preserves missing fold/head artifacts explicitly (never substitutes later folds), records full artifact identities (artifact manifest file/canonical SHA, fit manifest SHA, cutoff, max input availability, training outcome IDs hash/count, evidence kind/synthetic labels, files).
- **Adapters/exposure:** `A09dMinutesAdapter`, `A09dShootingAdapter`, `A09dCountsAdapter`, `A09dBaselineExposureProvider`, `mcr_validate_exposure` (A05/A16a seam via `ml_components_real.validate_real_exposure`). Enforces shared exposure identity/seed/draw count, A05 physical bounds, aligned minutes, shooting/count length/null/negative checks, exact points identity, explicit excluded/missing failure propagation.
- **Strictly-earlier donor/baseline exposure:** `build_fold_donor_pool` (from fold training outcome membership only; strict `revisionKnownFrom < origin` else `targetDate < origin`; `sameFoldValidationOutcomesUsed=false`), `fit_fold_baseline_exposure_provider` (fold-specific `CurrentMinutesDonorCandidate` on strictly earlier training rows; no validation outcome leakage).
- **Prior residual dependence rows:** `build_earlier_oof_residual_rows` — one deterministic row per earlier-fold outcome from `outOfFold=True` independent combined predictions; requires actual known timestamp `<` current fold earliest origin (or target date strictly earlier when timestamp absent); excludes current/later folds; records source folds, row hash, max target/known timestamps, exclusion counts and strict rule.
- **Composition arms:** `build_a09d_fold_candidates`, `run_a09d_composition`, `_predict_case_arm`. Builds per-fold `mc.ComponentsCandidate`s for all predeclared arms: `independent_heads__minutes_only`, `independent_heads__shooting_only`, `independent_heads__non_shooting_only`, `independent_heads__combined`, `residual_dependence__donor_rank__combined`, `residual_dependence__oof_residual_rank__combined`; uses A09a/A09b/A09c fold artifacts + donor discipline/other fields; handles official status-zero coherent zero lines and explicit empirical-donor fallback; validates complete coherent 16-field lines + aligned float64 minutes + exact primary/alternate/minute-weighted canonical rescoring; records per-case status/fallback reason/metadata/seed/provenance/cutoff validation/artifact identities/dependence/donor/exposure/distribution summaries.
- **Predeclared arm export (no selection):** `ARM_SELECTION_POLICY`, `_predict_arm`/`export_a09d_result`, `_export_baseline_comparator`, `load_a09d_arm_export`. Exports every arm separately with compact arrays/indexed lines (`predictions.npz`: `lineTable` int16, `drawLineIndex` int32, `scoreDrawsPrimary`/`scoreDrawsAlternate`/`minutesDraws` float64, status/seed/weight/override/availability arrays, line scores), deterministic gzip `cases.jsonl.gz` with canonical case IDs, per-case distribution summaries and fit artifact identities/cutoff validation; exports released baseline predictions in `baseline_released/` when available; supports reconstructing full per-case draws for A10 via `load_a09d_arm_export`.
- **Verification:** `verify_a09d_export` — checksum/file/manifest verification; canonical case identity/order; complete coherent line identities (`pts`, shooting attempts/makes, rebound components `reb=oreb+dreb`); independent primary/alternate/minute-weighted canonical rescore exactness; status/fallback/official-zero coherence; per-case cutoff validation & fit artifact identities; strict-earlier dependence rows; per-case distribution evidence; baseline comparator coherence; rejects synthetic as authoritative; rejects non-production comparator when required; rejects arm selection/activation claims.
- **Synthetic fixture/comparator helpers:** `build_synthetic_matched_head_bundle`, `build_synthetic_released_comparator_export` (A03b fixture-stub provider, complete coherent synthetic lines+minutes, primary+alternate rescore, always `fixture_stub_non_production`), `load_released_comparator_export` (A03b `released-comparator-export-1` loader/rescore; complete-line or score-only handling).
- **Metrics:** `evaluate_a09d_metrics`, `_evaluate_scoring_config`, per-stat/rare-event accumulators. Matched canonical-case fantasy/beat/component metrics under primary/alternate/minute-weighted schemes; strict `>` threshold rule; paired week-block bootstrap vs released baseline; per-stat `minutes, pts, reb, fgm, fga, fg3m, fg3a, ftm, fta, fgmi, oreb, dreb, ast, stl, blk, tov, pf, tf, ff` means/bias/MAE/draw CRPS/coverage/width/P(1+)/P(2+)/Brier/rare-event calibration; diagnostics clearly marked `diagnosticOnly`.
- **Real blocker probe:** `probe_real_evidence_blockers`, `expected_real_commands` — read-only DB/root/comparator checks, no fitting/writes, emits explicit blockers, expected inputs and exact real commands.
- **CLI (additive/experimental; lazy imports):**
  - `python -m fantasy_projections ml a09d-common-manifest --input <dataset> [--manifest <corrected_manifest>] --output <json> [--seed] [--max-dates-per-block] [--max-cases-per-date-role] [--max-cases-per-block] [--evidence-kind] [--synthetic-fixture] [--generated-at-utc]`
  - `python -m fantasy_projections ml a09d-compose --input <dataset> [--manifest] --minutes-root --shooting-root --counts-root [--released-export] --output-dir <dir> [--blocks] [--arms] [--draw-count] [--min-oof-rows] [--min-donor-rows] [--shrinkage] [--eig-floor] [--fallback-mode] [--seed] [--max-...] [--evidence-kind] [--synthetic-fixture] [--allow-synthetic-fixture] [--require-authoritative] [--require-production-comparator] [--auto-synthetic-comparator] [--overwrite] [--generated-at-utc] [--execution-timestamp] [--output <summary.json>]`
  - `python -m fantasy_projections ml a09d-verify --export-dir <dir> [--require-real] [--require-authoritative] [--require-production-comparator] [--output <json>]`
  - `python -m fantasy_projections ml a09d-real-blockers [--db <readonly_copy>] [--minutes-root] [--shooting-root] [--counts-root] [--released-export] [--common-manifest] [--output <json>]`

## 3. Commands and verification results

All commands run from the A09d track root with pinned venv/thread caps and external cache unless noted.

### 3.1 Targeted tests

```bash
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
PYTHONDONTWRITEBYTECODE=1 PYTHONPYCACHEPREFIX=/tmp/opencode/a09d-pycache PYTHONPATH=. \
"$PY" -m unittest fantasy_projections.test_ml_components_a09d -v
```

Result: **Ran 12 tests in 108.220s — OK** (all synthetic fixtures built in a temp dir; temp cleaned by test teardown; log `implementation/goal-corrective-a09d-targeted-tests-20261222T192314Z.log`). Tests cover: predeclared common manifest / bounded date-role sampling / determinism / tamper & outcome-leak rejection; fold artifact loaders/authority rejection/fold membership/cutoff/no-later artifacts; adapters/A05 exposure validation/alignment/identity rejection/seed; all-arm coherence/exact scoring identities/dependence unavailability reasons; no later outcome/access & strictly earlier donors/residual rows; strictly earlier residual dependence application & default-min-row unavailability; official status-zero + explicit empirical fallback coherence; full export/verify/A10 materialization/both scoring schemes/deterministic repeat/tamper/authority & comparator rejection/CLI verify; strict tie Brier & per-stat metrics; former-27 exposure failure-mode recheck via A05/A16a fixture; CLI common manifest/blocker probe/missing fold excluded-not-OOF; CLI verify missing dir.

Targeted dependency/core regression suite:

```bash
"$PY" -m unittest fantasy_projections.test_ml_minutes_oof fantasy_projections.test_ml_shooting_oof \
  fantasy_projections.test_ml_counts_oof fantasy_projections.test_ml_forest_oof \
  fantasy_projections.test_ml_components fantasy_projections.test_ml_components_real \
  fantasy_projections.test_ml_scoring_line fantasy_projections.test_ml_scoring_adapters \
  fantasy_projections.test_ml_prediction_contract fantasy_projections.test_ml_replay \
  fantasy_projections.test_ml_minutes fantasy_projections.test_ml_shooting \
  fantasy_projections.test_ml_counts fantasy_projections.test_ml_forest \
  fantasy_projections.test_replay_origin_a03b fantasy_projections.test_released_score_export_a03a -q
```

Result: **Ran 307 tests in 280.460s — OK (skipped=2)** (the 2 skips are the pre-existing optional stale legacy real-head artifact tests).

### 3.2 Full merged suite, compile, patch apply check

```bash
PYTHONPATH=. FANTASY_PROJECTIONS_BASELINE_DB=<baseline>/data/player-projections.sqlite3 \
"$PY" -m unittest $(ls fantasy_projections/test_*.py | sed 's#/#.#g; s#\.py$##')
```

Result: **Ran 1054 tests in 817.312s — OK (skipped=2)** (0 failures/errors; the 2 skips are the pre-existing optional stale legacy `pit-ml-features-1` real-head artifact tests). Saved log: `implementation/goal-corrective-a09d-full-suite-20261222T192314Z.log` (SHA-256 `29d38c450bba03f28d748a396c4b2569008e40086269372e5d1329fb4fd7c139`).

- `py_compile` of all top-level track Python modules with external cache prefix: **OK** (`PYC_ALL_OK`); no `__pycache__`/`.pyc`/`.rej`/`.orig` left in track.
- Patch apply check in `/tmp/opencode/a09d-applycheck`: fresh copy of frozen integration `fantasy_projections` + dependency patches A09a/A09b/A09c/A08 + `goal-corrective-a09d-patch-20261222T192314Z.diff` applied with `patch -p1 --forward` (`APPLY_OK`); all 6 own files byte-identical to track; `py_compile` of patched files **OK**.
- Preservation: baseline DB SHA-256 `28b9d07a…6a1c7` unchanged; baseline `MANIFEST.sha256` 124/124 OK; main DB `9db32d97…4a03` unchanged; integration source manifest SHA-256 verified unchanged (read-only); track `data` symlink unchanged; no main/integration/shared/plan/other-track writes.

### 3.3 Synthetic-only fixture and export commands/results

```bash
# 1) Synthetic matched A09a/A09b/A09c bundle (clearly synthetic; not real OOF)
"$PY" - <<'PY'
from fantasy_projections import ml_components_a09d as a09d
a09d.build_synthetic_matched_head_bundle(
    "implementation/fixtures/a09d_synthetic_bundle",
    draw_count=8, minutes_draw_count=8,
    execution_timestamp="2026-12-22T13:27:41+00:00",
    generated_at_utc="2026-12-22T13:27:41+00:00",
    overwrite=True, fast=True, tuning_configs=((15, 40),), minimum_rows=1)
PY
# Result: exit 0 (20.6s); 7 minutes artifacts + 6 shooting + 6 counts on the same
# 324-case/108-outcome synthetic dataset; bundle 83 files, 8,980,151 bytes;
# fixture_summary.json SHA-256 7de43a08...; SHA256SUMS verified OK.

# 2) Full synthetic composition/export (all predeclared arms; 6 folds + development)
"$PY" -m fantasy_projections ml a09d-compose \
  --input implementation/fixtures/a09d_synthetic_bundle/dataset \
  --manifest implementation/fixtures/a09d_synthetic_bundle/corrected_manifest.json \
  --minutes-root implementation/fixtures/a09d_synthetic_bundle/minutes \
  --shooting-root implementation/fixtures/a09d_synthetic_bundle/shooting \
  --counts-root implementation/fixtures/a09d_synthetic_bundle/counts \
  --output-dir implementation/artifacts/a09d_synthetic_export \
  --draw-count 8 --synthetic-fixture --min-oof-rows 30 \
  --generated-at-utc 2026-12-22T13:27:41+00:00 \
  --execution-timestamp 2026-12-22T13:27:41+00:00 --overwrite \
  --output implementation/artifacts/a09d_synthetic_export_summary.json
# Result: exit 0 (50.5s); export_manifest.json SHA-256 2661526e...;
# SHA256SUMS verified via internal verify + CLI; 31 files, 10,842,654 bytes.

# 3) Verify synthetic export (internal and CLI) — also --require-real rejection
"$PY" -m fantasy_projections ml a09d-verify \
  --export-dir implementation/artifacts/a09d_synthetic_export
# Result: valid=true; 204 cases/204 exported, 6 arms, drawCount=8;
# baseline comparator status 204 scored; synthetic-only true, authoritative false.
# `a09d-verify --require-real` exits non-zero with synthetic_artifact_rejected.

# 4) Read-only real blocker probe on a temp baseline DB copy + synthetic roots
#    (copy hash 28b9d07a... verified equal before/after, temp copy deleted)
"$PY" -m fantasy_projections ml a09d-real-blockers \
  --db /tmp/opencode/a09d-probe/player-projections.sqlite3 \
  --minutes-root implementation/fixtures/a09d_synthetic_bundle/minutes \
  --shooting-root implementation/fixtures/a09d_synthetic_bundle/shooting \
  --counts-root implementation/fixtures/a09d_synthetic_bundle/counts \
  --output implementation/artifacts/a09d_real_blocker_probe.json

# 5) Former-27 exposure failure-mode recheck via A05/A16a fixture (synthetic only)
"$PY" implementation/a09d_former27_recheck.py
# Result: 27 synthetic cases x 2 affected ablations (shooting_only,
# non_shooting_only) = 54 predictions, all status usable; excluded=0,
# invalidOutput=0, unableToRescale=0, exposureBoundsValid=54; allValid=true;
# evidence JSON SHA-256 3984fb4d...
```

Synthetic export contents (all explicitly `synthetic_fixture_only_not_real_oof`, `authoritative=false`, `diagnosticOnly=true`):
- Root `implementation/artifacts/a09d_synthetic_export/`: `export_manifest.json` (`2661526e9608f768a9a4ee36c6682a0619ac2ce6a666484b92cdf7df9df3cdf4`), `common_case_manifest.json` (`89dcc80386dfaabc75e67e7f7cac2eb93f6265735eda547b3646d2b93f878897`), `SHA256SUMS` (`e8578672ce2afb68ec66d0cf8f8eb82ae003fb6ebbafb5471f62bb5c9c3c2621`), `arms/<armId>/{arm_manifest.json,predictions.npz,cases.jsonl.gz,SHA256SUMS}` for all 6 arms, `baseline_released/{comparator_manifest.json,predictions.npz,cases.jsonl.gz,SHA256SUMS}` (`comparator_manifest.json` `3926d5e3b1aaf8000bbe7a0d47558693a792db0fe94eb6c7fe029b32021f1334`).
- Per-arm `arm_manifest.json` SHA-256: `independent_heads__combined` `6d93d1b2…a9335`; `independent_heads__minutes_only` `587e8a9d…1232`; `independent_heads__non_shooting_only` `0a82c2fe…67ca`; `independent_heads__shooting_only` `183e2167…2229`; `residual_dependence__donor_rank__combined` `08316fcb…6b1b1`; `residual_dependence__oof_residual_rank__combined` `1fa08037…0b72` (full hashes in artifact-hashes JSON).
- Summary/evidence: `implementation/artifacts/a09d_synthetic_export_summary.json` (`a2a448c3…b04f`), `a09d_former27_exposure_recheck.json` (`3984fb4d…6dcc`), `a09d_real_blocker_probe.json` (`88f43c4f…ae03`). Full artifact file/hash inventory: `implementation/artifacts/a09d-artifact-hashes-20261222T192314Z.json`.

## 4. Cohort, component/arm coverage and synthetic diagnostic metrics

### 4.1 Common manifest and cohort

- Synthetic common manifest: `manifestVersion=goal-corrective-a09d-common-case-manifest-1`; SHA-256 `89dcc80386dfaabc75e67e7f7cac2eb93f6265735eda547b3646d2b93f878897`; `selectionUsesOutcomes=false`, `stale1268IntersectionUsed=false`; selected **204 unique cases / 68 distinct outcomes / 17 represented weeks / period 2026-01-08..2026-12-15** across blocks `fold_1..fold_6` + `split_development` (full eligible = selected for synthetic fixture: fold_1 24, fold_2 24, fold_3 24, fold_4 36, fold_5 24, fold_6 36, split_development 96; overlaps between fold_5/6 and development preserve unique row export).
- Predeclared head artifact availability: folds 1–6 complete for minutes (A09a), shooting (A09b), counts (A09c); `split_development` has A09a minutes only — A09b/A09c lack split_development block artifacts, recorded explicitly as `missing_shooting_fold_artifact`/`missing_counts_fold_artifact`; the 36 development cases outside rolling fold windows (target dates 2026-12-03/10/15) are **excluded** with `missing_fold_head_artifact` (no substitution from later folds, not labeled OOF). Folds 1–6: 168 usable cases per arm; split_development overlay: 60 usable (covered by earlier fold 5/6 artifacts fit strictly before origins) + 36 excluded.
- Fold membership validation for folds 1–6: every head fit cutoff strictly before validation window and earliest validation origin; max input availability strictly before earliest origin; training outcome IDs disjoint from validation outcomes (overlap 0); fit/artifact manifest identities hashed.

### 4.2 Arms and dependence

All 6 predeclared arms exported separately; `armSelection.selectedArm=null`, `selectionPerformed=false`, `selectionUsesValidationOutcomes=false`. No arm selection was made from validation outcomes.

- Dependence prior OOF residual rows (independent-combined earlier-fold predictions + actuals known strictly before current fold earliest origin; one deterministic row/outcome): fold_1 0 rows; fold_2 8 (source fold 1); fold_3 16 (folds 1–2); fold_4 24 (folds 1–3); fold_5 36 (folds 1–4); fold_6 44 (folds 1–5). `outOfFold=true`, source folds strictly earlier, max known timestamps strictly before each current fold earliest origin (e.g. fold_5 max 2026-05-01 < earliest fold-5 origin 2026-09-24; fold_6 max 2026-10-23 < 2026-10-29).
- With default `min_oof_rows=30`: `residual_dependence__oof_residual_rank__combined` retains the independent reference with reason `INSUFFICIENT_RESIDUAL_RANK_COVERAGE` on folds 1–4 (~0/8/16/24 rows), and applies the earlier-residual-rank copula on folds 5–6 (36/44 rows). `residual_dependence__donor_rank__combined` is unavailable on this synthetic fixture with explicit reason `ZERO_VARIANCE_IN_STRATUM:reb` and retains the independent arm (no fabricated dependence).
- Fallback/rejection coherence: missing heads → `excluded` with reason code, no draws; synthetic artifacts rejected as authoritative; official Out/Doubtful override produces coherent all-zero lines/minutes/scores (`official_status_zero`, rowStatus 3); empirical-donor fallback carries explicit `fallbackMetadata`/reason (rowStatus 1).

### 4.3 Synthetic diagnostic metrics (NOT predictive or real evidence)

Synthetic fixture-stub released comparator (`fixture_stub_non_production`, `productionComparator=false`) provides complete synthetic lines/minutes for the same 204 cases; both scoring schemes (and minute-weighted rescoring) are validated. Matched scored cases per arm = 168 (36 excluded for missing split_development heads); paired week-block comparisons use the exact same matched cases and both schemes. Synthetic numbers are contract smoke values only, never predictive/gate evidence:

| Arm (synthetic diagnostic) | Primary CRPS | Primary strict-beat Brier | Primary cov50 / cov80 | Alternate CRPS | Alternate Brier |
| --- | ---: | ---: | --- | ---: | ---: |
| `independent_heads__minutes_only` | 2.730450 | 0.178385 | 0.3393 / 0.6190 | 4.653088 | 0.000000 |
| `independent_heads__shooting_only` | 2.909263 | 0.183245 | 0.4107 / 0.7500 | 5.028599 | 0.005022 |
| `independent_heads__non_shooting_only` | 2.968192 | 0.197405 | 0.3810 / 0.6726 | 5.247600 | 0.010161 |
| `independent_heads__combined` | 3.412584 | 0.210031 | 0.5357 / 0.7857 | 6.256948 | 0.035854 |
| `residual_dependence__donor_rank__combined` | 3.412584 | 0.210031 | 0.5357 / 0.7857 | 6.256948 | 0.035854 |
| `residual_dependence__oof_residual_rank__combined` | 3.430455 | 0.215053 | 0.5357 / 0.7738 | 6.255831 | 0.033110 |
| synthetic released comparator baseline | 3.040499 | 0.199219 | 0.4464 / 0.7321 | 5.611161 | 0.004883 |

Per-stat component diagnostics (actual/predicted mean, bias, MAE, draw CRPS, coverage/width 50/80, P(1+)/P(2+) calibration and rare-event Brier) are present in each arm manifest `metrics.<scheme>.arm.perStatMetrics` for all 19 stats including minutes, points, shooting (`fgm,fga,fg3m,fg3a,ftm,fta`), separate rebounds (`oreb,dreb,reb`), `ast,stl,blk,tov,pf,tf,ff`. Strict tie rule verified (`FPTS > threshold`; exact ties do not beat).

## 5. Real-data coverage status and exact blockers

**No real fold OOF artifact, real composed export or production comparator grade was produced.** The read-only baseline DB probe (`implementation/artifacts/a09d_real_blocker_probe.json`) on a temp copy (hash `28b9d07a…` identical before/after) recorded `appearances=42546`, `appearance_revisions=70010`, `team_games=3224`, `schedule_revisions=0`, `team_game_revisions=0`, `opportunity_features=0`, `snapshots=10`; loading synthetic roots with `require_authoritative=True` was rejected (`synthetic_artifact_rejected`). Blockers recorded:

1. No authoritative frozen corrected dataset directory (A12b 127,638-case/42,546-outcome files absent; all fallback retrospective diagnostic, not PIT).
2. No authoritative historical origin roster/schedule revisions (`schedule_revisions=0`, `team_game_revisions=0`), closing vintages, advanced/opportunity/injury archive, final status/posted-total/nba_final_box evidence; 13,456/35,084 verified-played rows provisional-only under active weights.
3. No current-contract real A09a/A09b/A09c fold artifacts (and A09b/A09c no `split_development` block artifacts in synthetic fixture); legacy `pit-ml-features-1` artifacts rejected.
4. No genuine released whole-line comparator package / verified production reference; synthetic fixture-stub comparator is non-production and fails production comparator gate by construction.
5. A07 may still be running; no A07/A10 integration/activation was attempted. No final fitting/activation on unfrozen/non-authoritative evidence is authorized by checkpoint 3.

Exact expected real commands (`expectedRealCommands` in export manifest and `contract.json`): build frozen corrected dataset (`build-corrected-features --require-authoritative`), fit A09a (`minutes-oof-fit`), fit A09b (`shooting-fold-oof`), fit A09c (`fit-counts-oof`), build verified released comparator export (A03a/A03b), build common manifest (`a09d-common-manifest`), compose real heads (`a09d-compose --evidence-kind real_oof` without synthetic flags), verify (`a09d-verify --require-real --require-production-comparator`).

## 6. Limitations and non-claims

- All synthetic counts/metrics/distributions are contract fixture smoke outputs from deterministic synthetic records; they are **not** real OOF, calibration, predictive performance, release-gate evidence or model-selection evidence.
- Synthetic fixture bundle uses tiny HGB settings and is not tuned; dependence donor-rank is explicitly unavailable on the synthetic fixture due constant synthetic rebound channel variance; OOF residual dependence is applied only from fold 5 onward under default `min_oof_rows=30` with explicit unavailable reasons earlier.
- A09b/A09c provide rolling fold artifacts only; no split_development-specific artifact exists, so December development cases are recorded missing/excluded rather than substituted; folds 5/6 provide earlier-fitted OOF predictions for Oct/Nov development dates.
- Former-27 recheck is a synthetic A05/A16a-fixture failure-mode recheck (27 synthetic cases × 2 affected ablations); real historical 27 cases are absent and no real-data claim is made.
- No arm was selected, no default changed, no candidate activated, no release-gate pass claimed; A10/reviewer owns real comparison/selection/activation.

## 7. Apply/integration instructions and A10 reviewer handoff

1. Coordinator applies dependency patches in order to the frozen integration source (or next integration workspace): A09a `goal-corrective-a09a-patch-20261222T174645Z.diff` → A09b `goal-corrective-a09b-patch-20261222T175919Z.diff` → A09c `goal-corrective-a09c-patch-20261222T175429Z.diff` → A08 `goal-corrective-a08-patch-20261222T173938Z.diff` (A07 pending, not required by A09d), then A09d `goal-corrective-a09d-patch-20261222T192314Z.diff` via `patch -p1`/`git apply`. Verified clean on fresh copy; only 6 A09d files.
2. Copy/exclude separately (not in source patch): durable synthetic artifacts `implementation/fixtures/a09d_synthetic_bundle/` (83 files, 8,980,151 bytes), `implementation/artifacts/a09d_synthetic_export/` (31 files, 10,842,654 bytes), summary/evidence JSONs, artifact-hashes JSON, and track-only repro script `implementation/a09d_former27_recheck.py`. Verify checksums with `sha256sum -c SHA256SUMS`; these are synthetic-only fixtures.
3. Rerun `test_ml_components_a09d`, targeted dependency suites and full merged suite with pinned venv/thread caps; keep synthetic artifacts rejected as authoritative.
4. **A10a/A10b reviewer handoff:** consume `export_manifest.json` (arm summaries, comparator identity/classification/blockers, cutoff validation, per-case distribution evidence) and `arms/<armId>/arm_manifest.json` (`metrics`, `artifactIdentities`, `cutoffValidation`, `armSelection`, `rescoreVerification`, `arrayKeys`). Compact full distributions are in `arms/<armId>/predictions.npz` (`lineTable` + `drawLineIndex` + aligned `minutesDraws` + exact `scoreDrawsPrimary`/`scoreDrawsAlternate`); reconstruct per-case `boxScoreDraws`/`minutesDraws`/`scoreDraws` via `ml_components_a09d.load_a09d_arm_export(export_dir, arm_id)`. Per-case metadata/distribution summaries are in `cases.jsonl.gz`; baseline comparator distributions in `baseline_released/`. Export arms are predeclared and separate; reviewer owns any arm selection/ensemble fitting; `verify_a09d_export` enforces coherence and rejects synthetic authority/production-comparator claims. All exported fit identities/cutoffs/scoring/donor/dependence source hashes are in `export_manifest["artifactIdentities"]` and each arm manifest; no raw draws appear in JSON manifests.

## 8. Cleanup

Temporary `/tmp/opencode/a09d-*` work/patch/probe/apply-check/cache directories are removed after verification; baseline DB/manifest, main DB, integration source, shared/plan directories and other tracks were not written. Track `data` symlink untouched.
