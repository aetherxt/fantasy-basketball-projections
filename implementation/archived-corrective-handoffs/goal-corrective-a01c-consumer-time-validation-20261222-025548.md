# Corrective goal A01c — Consumer time validation

- Assignment: **A01c — Consumer time validation** (own model-specific prediction/replay/ensemble fit-cutoff guards; require every accepted fitted artifact and input availability to precede forecast origin).
- Track: `fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-a01c-20261221-022627`
- UTC handoff stamp: `2026-12-22T02:55:48Z`
- Prerequisite: **A01a — Cutoff and artifact primitives** (`goal-corrective-a01a-patch-20261221-092638.diff`, SHA-256 `249400a35d3a03e9767030e73f191b4eb507a8189ab0ef2803a8b578b7be5a94`). Apply order is **baseline → A01a → A01c**.
- Patch: `goal-corrective-a01c-patch-20261222-025548.diff` (17 files, 346,392 bytes, SHA-256 `8e013333e42b0e8112642ad32cea9e7ac7450e9d7487671bc807cd0326616616`).
- Baseline DB: `subagent_work/fantasy-projections-baseline-goal-corrective-20261221-022627/data/player-projections.sqlite3`, SHA-256 `28b9d07a1a2c5fe6a1c858c5ba2374b116fd650cbea5a48286b108bc3926a1c7`, 77,225,984 bytes. Verified unchanged before/after audit and after patch verification.
- No default forecast, activation, real fitting/export, league scoring, Lock-In/Doubtful-Out zero rule, refresh-on-request, pruning-off or raw-PBP temporary-only behavior was changed. All candidate paths remain experimental/inactive.

## 1. Scope and implementation summary

A01c is a consumer-side layer on top of shared A01a `pit-cutoff-1` primitives in `replay_origin.py`. `replay_origin.py` itself was not modified by A01c. Changed files are exactly:

```
fantasy_projections/ml_replay.py
fantasy_projections/ml_direct.py
fantasy_projections/ml_ensemble.py
fantasy_projections/ml_forest.py
fantasy_projections/ml_minutes.py
fantasy_projections/ml_shooting.py
fantasy_projections/ml_counts.py
fantasy_projections/ml_components.py
fantasy_projections/ml_components_real.py
fantasy_projections/test_ml_replay.py
fantasy_projections/test_ml_direct.py
fantasy_projections/test_ml_ensemble.py
fantasy_projections/test_ml_forest.py
fantasy_projections/test_ml_minutes.py
fantasy_projections/test_ml_shooting.py
fantasy_projections/test_ml_counts.py
fantasy_projections/test_ml_components.py
```

### 1.1 Shared consumer evidence seam (`ml_replay.py`)

- Added `ConsumerEvidenceError(ValueError)` with `.reason`, `.details`, `.to_dict()`, `classify_consumer_evidence_error`, `_consumer_origin`, `_cutoff_reason`, `_validate_consumer_cutoff`, `calibration_evidence_cutoff`, `_all_calibration_cutoffs`, `validate_consumer_evidence`, `validate_prediction_output_evidence`, `candidate_fit_evidence`, `validate_candidate_fit_evidence`, `_is_excluded_output`, `_structured_excluded_reason`, `make_consumer_fit_manifest`, and `make_model_excluded_output`.
- `validate_consumer_evidence` delegates cutoff/fold/target/evaluation-start checks to A01a `replay.validate_information_cutoff`, fit-manifest schema/cutoff/input-availability/outcome-overlap checks to `replay.validate_fit_manifest`, artifact role cutoffs to `replay.validate_artifact_cutoffs`, and artifact availability to `replay.validate_available_by_origin` (`availableAt <= origin` allowed; fit `maxInputAvailability` and prediction input availabilities strictly `< origin`).
- Structured reason codes include: `missing_origin`, `invalid_origin`, `missing_cutoff`, `unresolvable_cutoff`, `placeholder_cutoff`, `placeholder_artifact`, `legacy_artifact`, `fit_cutoff_not_before_origin`, `calibration_cutoff_not_before_origin`, `artifact_cutoff_not_before_origin`, `input_availability_not_before_origin`, `artifact_availability_after_origin`, `fit_outcome_overlap`, `missing_fit_evidence`, `invalid_fit_manifest`, `target_date_violation`, `fold_violation`, `evaluation_start_violation`, `invalid_evidence`.
- `validate_candidate_output` now:
  - accepts valid structured excluded outputs (`coverage.status=excluded` / explicit excluded flags, structured reason, zero predictive draws);
  - rejects excluded outputs that carry score/box/minutes draws;
  - validates non-excluded outputs' cutoff/fit-manifest/calibration/artifact/input-availability evidence against case origin and evaluated outcome ID;
  - raises structured `ConsumerEvidenceError` reason codes for cutoff-invalid outputs and leaves rule-based official status-zero override outputs exempt;
  - returns `excluded`, `available`, `excludedReason`, `evidence` alongside existing validation fields.
- `_prediction_status_from_output` prioritizes excluded over fallback; valid fallback remains scored, cutoff-invalid fallback becomes excluded/no-draws.
- `run_replay` independently validates candidate-level fit evidence for every accepted usable/fallback row against **every evaluated outcome ID** (preventing repeated-lead/cross-fold outcome duplication), records structured excluded reasons and a `fitEvidence` summary (`candidateEvidencePresent`, `trainingCutoff`, `fitManifestSha256`, `validatedCases`, `rejectedCases`, `rejectionReasons`), and never persists raw temp draws for excluded cases.
- `RecentEmpiricalBaseline.predict` now requires `origin` and uses `replay.known_date_bound(origin, targetDate, policy="strict")` rather than target-date or `knownDateBound` fallback.
- `EmpiricalBaselineCandidate` requires a resolvable non-placeholder fit cutoff, rejects training outcomes after cutoff, persists a fit manifest with outcome IDs/date range/execution timestamp, validates evidence before prediction (`evaluated_outcome_ids=[case outcomeId]`), and returns structured excluded outputs for unfitted/empty-fit/evidence-invalid candidates.

### 1.2 Direct quantile candidate (`ml_direct.py`)

- Preserves full timestamp cutoffs (no `[:10]` truncation) and rejects missing/placeholder/unresolvable training cutoffs and training cases/outcomes after cutoff.
- Builds and persists a fit manifest at fit time (`trainingOutcomeIds` from eligible rows, eligible date range, model/preprocessing/calibration versions, actual execution timestamp); `fit_summary` and artifact payload include the manifest/hash.
- PIT calibration blocks carry `calibrationVersion`, `calibrationOutcomeIds`, `calibrationOutcomeIdsSha256`, `calibrationOutcomeDateRange`, and resolved `calibrationInformationCutoff`/boundary/semantics/dateOnly/latest-included date. `_validate_calibration_block` requires a non-placeholder calibration cutoff and validates its boundary/hash metadata.
- `set_calibration` rebuilds the fit manifest with estimator + calibration cutoffs. `save` requires the fit manifest and calibrated cutoff. `from_artifact` / `load_candidate` forwards `origin`, `target_date`, `fold`, `evaluation_start`, `evaluated_outcome_ids`, `require_authoritative` to shared artifact load; rejects missing/placeholder/legacy fit manifests and calibration-cutoff disagreement.
- Prediction validates estimator + calibration evidence before scoring and returns structured excluded/no-draw output for cutoff/evidence failures, unfitted and empty-fit states. Feature/override fallback paths remain explicit fallback with valid fit evidence.
- `export_development_score_draws` validates fold candidate cutoffs/calibration evidence, handles excluded rows as status code 3 with zero arrays/no invented draws, and records calibration cutoff in the export artifact fit manifest.

### 1.3 Distribution ensemble (`ml_ensemble.py`)

- `validate_cutoff` requires origin, rejects placeholder estimator/calibration cutoffs, delegates to `replay.validate_information_cutoff` (date-only boundary, exact equality, UTC offsets, target/fold/evaluation constraints).
- Added component/prediction evidence helpers (`_component_evidence_for_case`, `_component_info_for_case`, `_ensemble_evidence`, `_ensemble_excluded_output`). `validate_component_prediction` preserves structured excluded reasons.
- `sample_ensemble_case` and `sample_weekly_path`:
  - validate the ensemble weight vector's own training cutoff/fit manifest/calibration/artifact/availability strictly before case origin; invalid ensemble evidence produces structured excluded output with no draws;
  - validate each component's origin/cutoff/fit manifest/calibration/artifact/input availability before sampling; cutoff-invalid components become structured excluded components with no draws (recording `componentEvidenceErrors`), valid fallback components remain scored through the predeclared fallback policy; no effective component yields excluded/no-draws;
  - preserve official status-zero override output.
- `fit_ensemble_weights` records `trainingCutoff`, `fitInformationCutoff`, and a fit manifest (used outcome IDs/date range, component cutoff max, execution timestamp) in weight metadata.
- `save_ensemble_metadata` requires a resolvable non-placeholder fit cutoff, embeds the fit manifest, and rejects mismatched manifest/cutoff. `load_ensemble_metadata` validates origin when supplied, rejects legacy contract artifacts, missing/placeholder fit manifests, payload/manifest mismatch and raw draws. Pipeline metadata save uses the fit cutoff computed by `fit_ensemble_weights`.

### 1.4 Forest/raw simulator (`ml_forest.py`)

- Raw simulator date cutoff now uses strict origin `known_date_bound(origin, targetDate, policy="strict")`; same-date/future outcomes are excluded and origin is required.
- Forest and recency-role fits require explicit resolvable non-placeholder training cutoff, reject training cases/outcomes after cutoff, build fit manifests (eligible outcome IDs/date range/versions/execution timestamp), include them in fit summaries/artifacts, and enforce them on prediction/simulation.
- Cutoff-invalid simulations return structured excluded results with zero draws and reason code; valid thin-support/zero-donor fallback remains scored.
- `ForestDonorCandidate.save` requires fit manifest; `load` forwards origin validation and rejects missing/placeholder fit manifests and legacy artifacts.
- Tuning evaluation skips excluded predictions instead of expecting `scoreDraws`; synthetic audit scenarios updated for strict origin/cutoff and unavailable-after-cutoff behavior.

### 1.5 Minutes distribution (`ml_minutes.py`)

- `_set_common_state` enforces an explicit resolvable non-placeholder training cutoff, rejects training cases/outcomes after cutoff, normalizes full timestamp cutoffs, and builds a fit manifest (used outcome IDs/date range, versions, execution timestamp). All four candidate subclasses share this state.
- `predict_exposure` validates consumer evidence (origin/cutoff/fit manifest/evaluated outcome/artifact availability) before sampling; `predict` catches evidence failures and returns a structured excluded output with `minutesDraws=None`, `exposure=None` and no draws. Fixture audit-only unfitted static fallback remains opt-in via `allow_unfitted_fixture=True`; consumer prediction default fails closed.
- `validate_minutes_output` validates non-excluded output evidence and accepts structured excluded outputs with no draws/exposure.
- `save_minutes_artifact`/serialization require and persist fit manifest; `load_minutes_artifact`/`_candidate_from_payload` validate manifest/placeholder/legacy/cutoff consistency and forward origin validation.
- `run_minutes_replay` validates main and paired candidate fit evidence against every evaluated outcome ID, returns structured excluded counts/reasons, and never grades cutoff-invalid predictions.

### 1.6 Shooting heads (`ml_shooting.py`)

- `fit` validates explicit resolvable non-placeholder training cutoff and matched training cases/outcomes dates before fitting; `_fit_observations` builds fit manifest with eligible observation outcome IDs/date range and execution timestamp.
- `predict` validates evidence after the official status-zero override branch and returns structured excluded/no-draw outputs for stale/placeholder/evidence-invalid candidates; official status-zero override still returns zero box/score/minutes lines (including unfitted override behavior preserved).
- `save_shooting_artifact` requires/persists fit manifest, preserves hashed `models.pkl`; `load_shooting_artifact` forwards origin validation and rejects missing/placeholder/legacy/mismatched artifacts.
- Fit-final candidate passes its derived cutoff through the same validation; CLI/evaluate paths remain unchanged in behavior.

### 1.7 Count heads (`ml_counts.py`)

- `CountHeadModel.fit` requires explicit resolvable non-placeholder training cutoff, rejects training cases/matched outcomes after cutoff, builds fit manifest with used outcome IDs/date range, and records tuning dispersion cutoff (`artifactCutoffs.dispersion_reference` = max development-fold validation end) when tuning metadata carries fold dates.
- Added `_validate_prediction_evidence` and structured excluded component output; `predict_counts` and `predict` fail closed to excluded/no-draw outputs for stale/placeholder/evidence-invalid candidates. Prediction outputs include fit manifest.
- `save_artifact`/`load_artifact` require/persist fit manifest, forward origin validation, reject placeholder/legacy/mismatched artifacts.
- `run_fixture_predictions` independently validates candidate evidence against all evaluated outcome IDs, records excluded case entries with structured evidence errors, and handles excluded rows without inventing count summaries. `evaluate_count_heads` validates candidate fit evidence and both role/historical baseline cutoffs per row against all evaluated outcomes, excludes invalid rows with `fitEvidenceExcludedCases`/`fitEvidenceExcludedReasons` counts, and raises when no accepted rows remain.
- Test corpora were updated to strict chronological origins/cutoffs (future prediction copies; synthetic pre-cutoff training); CLI `fit-counts`/`predict-counts-fixture`/`evaluate-counts` tests use synthetic pre-cutoff training data.

### 1.8 Coherent component composer (`ml_components.py`)

- Added fit manifest state and helpers (`_build_fit_manifest`, `_validate_prediction_evidence`, `_excluded_output`). Constructor builds an explicit simulated fixture fit manifest for valid cutoff; `fixture_mock_no_training_split`/`unspecified`/None remain rejected (`placeholder_cutoff`/`missing_fit_evidence`).
- `fit` validates resolver cutoff and training case/outcome dates, persists outcome IDs/date range/execution timestamp; prediction validates evidence against case origin/evaluated outcome and returns structured excluded/no-draw outputs for placeholder/missing/stale/overlap cases. Finalized outputs include fit manifest and pass shared output validation.
- `FIXTURE_TRAINING_CUTOFF` is now explicit simulated cutoff `2027-01-02` (strictly before earliest fixture origin 2027-01-03T12:00Z, fixtures remain labelled `evidence_kind="fixture_mock"` non-real). Placeholder sentinel inputs still fail closed.
- Existing donor/OOF dependence guards preserved; all fixture composition/ablation/replay/export tests continue to pass.

### 1.9 Real-head integration (`ml_components_real.py`)

- `load_real_heads` forwards origin validation args to minutes/shooting/counts loaders, rejects missing/placeholder head cutoffs, selects conservative latest head cutoff by resolved boundary, and records per-head fit-manifest SHA-256 provenance.
- `build_real_components_candidate` fails closed without a resolvable non-placeholder cutoff from caller or heads, rejects a combined cutoff earlier than any head cutoff, and aggregates all head fit-manifest training outcome IDs/date range into the composer fit manifest so cross-lead/cross-fold evaluated outcomes cannot hide in any head artifact.
- `RealCountsHead` raises structured `COUNTS_EXCLUDED` component unavailable on excluded counts results.
- `export_real_predictions_artifacts` fails closed on excluded/evidence-invalid case outputs instead of exporting invented draws and embeds/validates the composer fit manifest in `candidate_fit`.

## 2. Acceptance tests added (A01c ownership)

Targeted owned suite: **216 tests OK** in dev tree and again on a fresh baseline→A01a→A01c patch application copy.

New/updated acceptance coverage includes:

- `test_ml_replay.ConsumerEvidenceTimeValidationTest`:
  - October 29 target with October 24 vs October 29 origins and October 28 fit: reject first (`fit_cutoff_not_before_origin`), accept second only with all input availabilities strictly before origin;
  - exact timestamp equality, UTC-offset spelling equality/acceptance, date-only end-of-UTC-day boundary, `artifactAvailableAt == origin` allowed vs after-origin rejected;
  - calibration cutoff and secondary `artifactCutoffs` after/equal origin rejected;
  - placeholder cutoff/manifests, legacy/placeholder model artifact handling, outcome overlap, target-date violation, fold leakage;
  - structured excluded outputs valid with no draws, non-excluded missing/placeholder cutoff failure, excluded+predictive-draws rejected;
  - `run_replay` candidate fit-evidence assertion against every evaluated outcome ID, repeated lead origins, cross-fold outcome duplication, fit availability after/equal origin, valid fallback scored vs cutoff-invalid fallback excluded/no draws;
  - target outcome mutation invariance for earlier fitted labels/predictions.
- `test_ml_ensemble` A01c tests: component/ensemble cutoff matrix, exact/placeholder/after-origin failures, component input availability/calibration cutoff, ensemble weight placeholder/after-origin exclusions, structured component errors, metadata placeholders/legacy/origin loading.
- `test_ml_direct` A01c test: calibrated prediction requires estimator + calibration cutoff, date-only/exact-equality/after-origin rejection, artifact load origin validation, placeholder/legacy rejection, later-correction mutation invariance.
- `test_ml_forest` A01c test: strict origin/date-only boundaries, exact timestamp equality, structured excluded no-draw output, valid fallback scored, artifact load origin validation, placeholder/legacy rejection, outcome mutation invariance.
- `test_ml_minutes` A01c test: stale origin and placeholder/legacy artifact rejection, load origin validation, excluded output no-draw validation, outcome mutation invariance and later-fit visibility.
- `test_ml_shooting` A01c test: stale origin excluded no-draw output, artifact origin/placeholder/legacy rejection, outcome mutation invariance.
- `test_ml_counts` A01c test: stale `predict_counts`/`predict` excluded no draws, evaluation row filtering with structured reasons, artifact origin/placeholder/legacy rejection, outcome mutation invariance, valid missing-feature fallback scored.
- `test_ml_components` A01c test: placeholder/missing cutoff excluded, placeholder manifest rejected, stale origin excluded, same evaluated outcome fit-overlap rejected, deterministic valid predictions, valid empirical donor fallback scored.
- `test_ml_components_real` remains environment-blocked because the integration copy has no copied `implementation/artifacts/part2/task4-6` head artifacts (same as A01a environment residual); module code was compiled and updated for hidden/stub coverage.
- Existing A01a/consumer tests updated where strict UTC semantics correctly changed fixtures: `test_ml_direct` base case origin/target/identity; forest/tuning/export origins and cutoff comparisons; minutes cutoff/fallback expectations; shooting training cutoff/fixture training rows; counts chronological test fixtures; components fixture cutoff/placeholder behavior.

## 3. Real DB audit on restored existing DB

### 3.1 Restored copy and invariant

```bash
mkdir -p /tmp/opencode/a01c-db
cp /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-20261221-022627/data/player-projections.sqlite3 \
   /tmp/opencode/a01c-db/player-projections.sqlite3
sha256sum /tmp/opencode/a01c-db/player-projections.sqlite3
# 28b9d07a1a2c5fe6a1c858c5ba2374b116fd650cbea5a48286b108bc3926a1c7
```

The temp copy hash equaled the frozen baseline DB hash before and after all audit probes and was removed during cleanup. No writes occurred to the baseline DB/symlink.

### 3.2 Normal corrected replay CLI on the restored DB

Read-only bounded feature export (normal `ml build-features` CLI; 2026-04-01..2026-11-30 includes training split + fold-6/development window; 3 origins per outcome, 32,760 cases, 10,920 outcomes):

```bash
cd /tmp/opencode/a01c-dev
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 PYTHONPATH=. \
  /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python \
  -m fantasy_projections ml build-features \
  --db /tmp/opencode/a01c-db/player-projections.sqlite3 \
  --start 2026-04-01 --end 2026-11-30 --scoring primary --origins 3 \
  --output /tmp/opencode/a01c-audit-dataset
```

Normal corrected baseline replay CLI:

```bash
cd /tmp/opencode/a01c-dev
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 PYTHONPATH=. \
  /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python \
  -m fantasy_projections ml replay-baseline \
  --input /tmp/opencode/a01c-audit-dataset --split development --training-split training \
  --draw-count 32 --bootstrap-replicates 50 --scoring primary \
  --output /tmp/opencode/a01c-baseline-replay.json
```

Measured result:

- Dataset: 32,760 cases = 7,713 training + 25,047 development; 10,920 outcomes; training cutoff `2026-04-12`; fit manifest `fitInformationCutoff=2026-04-12`, `trainingOutcomeIds` 2,571, training outcome date range `2026-04-01..2026-04-12`, `maxInputAvailability=2026-04-12T23:59:59.999999+00:00`.
- Candidate: `empirical_recent_scores_baseline` `part2-task1-baseline-1`; evaluation split `development`; draw count 32; bootstrap replicates 50.
- Replay case accounting: evaluation 25,047; usable 19,035; fallback 6,012; excluded 0; scored played 20,184 (usable scored 15,753, fallback scored 4,431); outcome-excluded non-played 4,863; missing outcomes 0; distinct scored outcomes 6,728; score weight sum 6,728.0; fallback reasons `{"declared_fallback": 6012}`; excluded reasons `{}`.
- `fitEvidence`: candidate evidence present; training cutoff `2026-04-12`; `validatedCases=25047`; `rejectedCases=0`; `rejectionReasons={}`.
- Independent per-row assertion over all 25,047 accepted development cases: `maxInputAvailability (2026-04-12T23:59:59.999999+00:00) < origin` for every row; training/evaluation outcome ID overlap count = 0; minimum origin minus max availability = 4,404.0 hours; earliest asserted origin = `2026-10-13T12:00:00+00:00`; zero rejected rows. (Fit manifest execution timestamp is actual execution timestamp and remains separate from simulated cutoff; the manifest SHA-256 varies per run because it includes that actual execution timestamp.)

### 3.3 Fold coverage / origin-cutoff leakage audit

Audited all 42,546 final outcome rows from the restored DB copy over frozen rolling folds using three lead offsets (1, 3, 7 days) and origin = target date − offset at 12:00 UTC; a static artifact cutoff equal to fold `trainEnd` contaminates cases with `origin_date <= trainEnd`.

| Fold | Train end | Validation window | Validation cases | Origins <= trainEnd (contaminated if static cutoff) | Origins > trainEnd | Kept fraction | Case weight on/before cutoff |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 2025-12-31 | 2026-01-01..2026-01-28 | 16,398 | **2,189** | 14,209 | 0.866508 | 729.666667 |
| 2 | 2026-01-28 | 2026-01-29..2026-02-25 | 13,167 | **2,212** | 10,955 | 0.832004 | 737.333333 |
| 3 | 2026-02-25 | 2026-02-26..2026-03-25 | 17,025 | **2,113** | 14,912 | 0.875888 | 704.333333 |
| 4 | 2026-03-25 | 2026-03-26..2026-04-30 | 11,112 | **1,950** | 9,162 | 0.824514 | 650.000000 |
| 5 | 2026-09-30 | 2026-10-01..2026-10-28 | 6,660 | **0** | 6,660 | 1.000000 | 0.000000 |
| 6 | 2026-10-28 | 2026-10-29..2026-11-30 | 18,387 | **2,019** | 16,368 | 0.890194 | 673.000000 |

These counts reproduce the corrective finding exactly (fold 1–4: 2,189 / 2,212 / 2,113 / 1,950; fold 6: 2,019; fold-6 validation cases 18,387). Counts are final-outcome target rows; each row has 3 lead-origin cases (target counts fold1 5,466; fold2 4,389; fold3 5,675; fold4 3,704; fold5 2,220; fold6 6,129). Under a static fold artifact, the contaminated rows must be excluded or origins grouped by predeclared refit periods with an evidence cutoff strictly before each group's earliest origin; the table records the coverage removed by that rule.

### 3.4 Missing/authoritative revision timestamps and repair/mark coverage

- Prepared outcome records: **42,546** total (target dates 2025-10-21..2026-12-15); status counts `{"played": 35,084, "dnp": 5,933, "dnd": 1,080, "inactive": 365, "nwt": 84}`; played 35,084; non-played 7,462.
- `revisionKnownFrom` present on prepared outcome records: **0**; missing on **42,546/42,546** (100%). `mf.load_outcomes`/`build_outcome_record` take the current `appearances` rows (`source=current_appearances_final_rows_grading_only`, `strictPointInTime=false`), used as latest verified grading finals and also feeding training/recent-score reference; they are not authoritative historical revision identities.
- `appearances.known_from`: blank for 7,462 rows (all non-played) and nonblank for 35,084 played rows with only bulk archive-import timestamps: `2026-12-16T11:25:07+00:00` (158) and `2026-12-16T12:30:02+00:00` (34,926); these are after every historical game/origin (max target date 2026-12-15; bulk timestamps 2026-12-16).
- `appearance_coverage`: 42,546 rows; `first_known_from` blank for **42,546**, nonblank **0**.
- `appearance_revisions`: 70,010 rows (34,926 appearances have 2 revisions; 158 have 1); `known_from` blank for **35,084** legacy rows and nonblank for 34,926 rows all at `2026-12-16T11:25:07+00:00`; no authoritative historical observation/publication timestamps exist in this snapshot.
- **Repair/mark coverage:** No authoritative historical revision known-from history exists for any prepared outcome; no timestamps were invented. All prepared outcome labels must be marked non-authoritative / unavailable for an authoritative historical point-in-time fit gate until revision-known-from history is populated from recorded observation or independently verified publication/source artifacts by the data/revision tracks (A01b/A12a/A13a). Latest current appearance rows remain usable for grading only; training-label availability cannot be established from them. Static fold cutoffs additionally mark the contaminated fold cases above (8,464 fold-1..4 + 2,019 fold-6 = **10,483 cases**; 3,494.333333 case weight if uncorrected) as needing exclusion/refit; fold 5 has zero origin-on-or-before-cutoff cases.
- Note A01c owns consumer seams only; `ml_features.py`/data revision repair is A01b/A12/A13 scope and was intentionally not modified here. The audit exposes the unavailable evidence rather than claiming it.

## 4. Verification and test results

All commands used pinned Python:
`/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python`, with `OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2`.

- `py_compile` over all changed source/test modules: **passed**.
- Owned targeted suite (dev tree): **216 tests OK**:
  `test_replay_origin`, `test_pit_cutoff_fixture`, `test_ml_replay`, `test_ml_direct`, `test_ml_ensemble`, `test_ml_forest`, `test_ml_minutes`, `test_ml_shooting`, `test_ml_counts`, `test_ml_components`.
- Fresh patch verification: copied baseline, applied A01a then A01c patch (`PATCH_STATUS=0`); reran the same targeted suite: **216 tests OK**. This also verifies the A01c patch contains only the A01c delta on top of A01a.
- Full suite (all `test_*.py`, discovery equivalent): **500 tests run, 1 failure + 1 error**, both requiring external/environment copies absent from the frozen baseline (same residual class recorded in A01a):
  - `test_form_replay.ReplayRunnerTest.test_run_replay_short_circuits_unavailable_holdout_without_fitting` — predeclaration `sha256Matches` false (environment/path-dependent existing residual, no A01c files involved).
  - `test_ml_components_real.RealComponentsIntegrationTests.setUpClass` — `FileNotFoundError` for missing copied Part II fitted head artifacts at `implementation/artifacts/part2/task4-minutes/head_artifact`, `task5-shooting/training_split`, `task6-counts/model`; no head artifacts exist in the baseline copy. `ml_components_real.py` was py_compile-verified and A01c-guarded; no behavior claim is made for it in this environment.
- Baseline DB SHA-256 remained `28b9d07a1a2c5fe6a1c858c5ba2374b116fd650cbea5a48286b108bc3926a1c7`; track `data` symlink was read-only and never written.
- Temporary `/tmp/opencode/a01c-*` copies (DB copy, audit dataset, logs, dev/verify trees) were cleaned; durable deliverables are only this report and the A01c patch in the track `implementation/` directory. No competing baseline/main/shared files were modified.

## 5. Handoff notes / apply instructions

1. Restore baseline, then apply A01a:
   `patch -p1 < .../fantasy-projections-track-goal-corrective-a01a-20261221-022627/implementation/goal-corrective-a01a-patch-20261221-092638.diff`
2. Apply A01c:
   `patch -p1 < .../fantasy-projections-track-goal-corrective-a01c-20261221-022627/implementation/goal-corrective-a01c-patch-20261222-025548.diff`
3. A01c does not touch `replay_origin.py`, `ml_features.py`, shared `fixtures/`, default model/service/API or activation paths. A01a's `pit-cutoff-1` primitives remain the single shared cutoff/fit-manifest validator.
4. A01b/data revision work should replace the unavailable outcome revision known-from values from verified recorded evidence; until then real-data historical labels must be treated as non-authoritative for point-in-time gates and fold coverage must be reported as above.
5. A01c candidate paths remain experimental/inactive; no real fitting/export or activation was performed.
