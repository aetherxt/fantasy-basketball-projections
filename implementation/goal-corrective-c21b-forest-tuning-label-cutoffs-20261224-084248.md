# Goal Corrective C21b — Forest tuning uses label revisions known at the selecting block cutoff

**Assignment:** C21b (second post-merge corrective goal, run stamp
`20261223-180348`). Brief:
`plan/corrective-second-followup/c21b-forest-tuning-label-cutoffs.md`.
Audit:
`implementation/audit-candidate-training-and-retention-20261223-172815.md#c21ac21b--direct-quantile-and-forest-tuning-use-earlier-target-dates-without-enforcing-outcome-revision-availability-critical-for-chronological-validation`.
Active plan: `plan/next-model-improvements.md`.

**Report timestamp (UTC):** `2026-12-24T08:42:48Z`
**Baseline (read-only):**
`fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-c-20261223-180348`
(baseline DB SHA-256
`0b3f8b7a8205bc03312904da81fcfafc675606450a8d447ca5ff39330f621987`,
main raw DB SHA-256
`a5f342656247c9b13bef61624edf07a6d06453a551af69b5c4ab7b5f8128418e`,
manifest SHA-256
`0d295938a104956e41ee19c0c7dc0aa06992875be6cfeb6d9cd0e7118bc28f05`,
plan SHA-256
`4be4d68565b7d3b95990f45347c1b4dd916f9d2cb600454d2fe325997d0c9ac8`).
**Isolated track (write only):**
`fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-c21b-20261223-180348`
**Shared handoff root:**
`fantasy_projections/subagent_work/fantasy-projections-goal-corrective-c-shared-20261223-180348`
(unique C21b paths: `contract/c21b-*`, `fixtures/c21b/*`,
`manifest/c21b-*`).

**Status:** Implemented and verified in the isolated track against synthetic
contract fixtures and read-only DB copy probes. No main/baseline/plan/shared
existing file was edited; no real candidate was trained, compared or
activated. The released default remains `quarter-role-closing-6`; scoring,
exposure, representation, cutoff contracts and inactive/default behavior are
unchanged. **All C21b fixtures are synthetic contract-only and never count as
real evidence.**

**Focused patch:**
`implementation/goal-corrective-c21b-patch-20261224-084248.diff`
(4 files, 4,798 lines, 241,792 bytes, SHA-256
`16b8935d8109031d8150ce3ad7fdcffbcfaa892228277aeab1e60c18c1aece3f`);
baseline-relative; `patch --dry-run -p1` checked all 4 files cleanly from the
read-only baseline.

## 1. Defect reproduction (before) and correction verification (after)

Probe script was temporary under `/tmp/opencode/c21b-probe/` and cleaned.
It used the baseline/track fixture generator with a fold-1 validation game
target `2026-01-05` (`00226006000` / `906000`) initially scored X (16 points,
known `2026-01-06T12:00:00Z`) and corrected to Y after the fold-2 cutoff
(`2026-01-28T23:59:59.999999Z`) and before the fold-3 cutoff
(`2026-02-25T23:59:59.999999Z`).

**Before (baseline, PYTHONPATH = baseline):**

```
baseline aggregate-only selection ACCEPTED: grid_selected_on_earlier_folds 2 cutoff= None
baseline y47: {"cutoffBoundLedger": null, "fitId": "907eef21658e4398f9671b9cf70199d1", "outcomeId": "2026-01-05|00226006000|906000", "selectedConfig": {"maxDepth": 1, ...}, "selectedWeightedCrps": 3.547092013888888, "selectionSource": "grid_selected_on_earlier_folds", "tuningEvidenceVersion": null}
baseline y12: {"cutoffBoundLedger": null, "fitId": "907eef21658e4398f9671b9cf70199d1", "outcomeId": "2026-01-05|00226006000|906000", "selectedConfig": {"maxDepth": 1, ...}, "selectedWeightedCrps": 2.808550347222223, "selectionSource": "grid_selected_on_earlier_folds", "tuningEvidenceVersion": null}
baseline late Y mutation changed selection/metrics: True
```

Confirmed defects reproduced: (1) `select_frozen_config_for_block` accepted
aggregate `_byConfigFold` metrics with no cutoff or revision ledger; (2) the
late Y correction (known after the fold-2 cutoff) changed the fold-2 earlier
tuning metric (`selectedWeightedCrps` 3.547→2.809) even though the fitted
forecast artifact (`fitId`) was identical.

**After (C21b track, same probe):**

```
baseline aggregate-only selection REJECTED: ValueError select_frozen_config_for_block requires a cutoff-bound prediction/label evidence ledger; aggregate earlier metrics are not accepted
baseline y47: {"cutoffBoundLedger": true, "fitId": "fc0ffb1a02c68df59b9bb629a94b3366", "outcomeId": "2026-01-05|00226006000|906000", "selectedConfig": {"maxDepth": 1, ...}, "selectedWeightedCrps": 2.8002170138888896, "selectionSource": "grid_selected_on_earlier_folds", "tuningEvidenceVersion": "c21b-forest-tuning-label-evidence-1"}
baseline y12: {"cutoffBoundLedger": true, "fitId": "fc0ffb1a02c68df59b9bb629a94b3366", "outcomeId": "2026-01-05|00226006000|906000", "selectedConfig": {"maxDepth": 1, ...}, "selectedWeightedCrps": 2.8002170138888896, "selectionSource": "grid_selected_on_earlier_folds", "tuningEvidenceVersion": "c21b-forest-tuning-label-evidence-1"}
baseline late Y mutation changed selection/metrics: False
```

The corrected path uses the retained X revision at fold-2 cutoff (score
15.15, revision `appearance_revisions:f853...`), ignores the late Y correction
(score 35.25, revision `appearances:1744...`), grades Y only for a later
cutoff (fold-3 selection, score 35.25), carries `cutoffBoundLedger=true`
through the selection/fit manifest, and rejects aggregate metrics without a
bound ledger.

## 2. Implemented correction

### 2.1 `fantasy_projections/ml_forest.py`

- Added `collect_tuning_predictions(candidate, eval_cases, *, draw_count,
  scoring_version, scoring_weights)`: caches label-independent per-case score
  draws with canonical case identity, seed, feature digest, support/status,
  `scoreDrawsDigest`, and capture status. Does not read an outcome map.
- Added `grade_tuning_predictions(rows, labels_by_case, *, thresholds,
  case_weights=None)`: grades cached draws only against pre-resolved eligible
  label records (never reads current/latest outcomes); returns CRPS, strict
  Brier, median MAE, coverage/width, pinball metrics, selected cases/outcomes
  and explicit exclusion reasons.
- Added `normalize_tuning_case_weights(rows, *, case_weights=None)`: normalizes
  repeated-origin case weights to sum to one per outcome over the selected
  valid cohort, preserving relative weights (a surviving single origin becomes
  1.0).
- Refactored `_evaluate_candidate_draws_for_tuning(...)`: collects predictions
  once and grades via cutoff-bound label evidence (`target_cutoff`/
  `revision_store`/`label_evidence`). The legacy no-cutoff development path is
  retained only with explicit diagnostic markers
  (`labelEvidenceMode="legacy_unbound_current_outcomes_diagnostic"`,
  `labelCutoffEnforced=false`, `diagnosticOnly=true`); corrected forest OOF
  never uses unbound current outcomes.

### 2.2 `fantasy_projections/ml_forest_oof.py`

- **Versions/schema:** `OOF_TUNING_VERSION="corrective-c21b-forest-tuning-2"`,
  `OOF_RUNNER_VERSION="corrective-c21b-forest-oof-runner-2"`,
  `OOF_RUN_MANIFEST_VERSION="corrective-c21b-forest-oof-run-manifest-2"`,
  `OOF_EXPORT_EXTENSION_VERSION="corrective-c21b-forest-oof-export-extension-2"`,
  plus `FOREST_TUNING_EVIDENCE_VERSION="c21b-forest-tuning-label-evidence-1"`,
  `FOREST_TUNING_PREDICTION_VERSION="c21b-forest-tuning-prediction-cache-1"`,
  `FOREST_TUNING_LABEL_VERSION="c21b-forest-tuning-label-cutoff-1"`.
- **Evidence disposition:** `forest_evidence_disposition` delegates to C02
  `ml_evidence_kind.inspect_evidence` when present (with source verifier seam)
  and otherwise performs conservative local marker scanning over manifest,
  case/outcome marker projections. Fixture/diagnostic/unspecified data always
  yields `authoritativeEligible=false`, `realEvidenceBound=false`,
  `diagnosticOnly=true`, `notRealEvidence=true`, `activationAllowed=false`.
  Real authority requires `evidenceKind="real"`, no markers/conflict, and
  independently verified source identity; it fails closed on missing
  provenance/verification.
- **Cutoff resolution:** `resolve_block_tuning_cutoff` resolves the explicit
  target block fit cutoff/validation origin through shared
  `replay.resolve_cutoff`, rejects cutoff boundary >= origin or
  `latestIncludedDate >= targetValidationStart`, and derives an exact cutoff
  strictly before earliest origin when omitted (capped to previous UTC day end
  when validation start is supplied).
- **Label adapter:** `resolve_forest_tuning_labels_for_cases` uses frozen
  `ml_features.OutcomeRevisionStore.resolve_as_of` plus shared
  `grading_evidence.ml_outcome_classification`/`is_authoritative_played`/
  `is_provisional_played` scorer semantics, with optional injected
  `label_resolver` (C09/C10a adapter seam) and `completion_check` (C09
  `completion_check_at` seam). It records exact revision IDs/hashes/source/
  known times/known-until, selected/unavailable status, later-correction
  exclusion/retained-prior flags, completion reason and scoring reasons.
  Missing-store corrected labels are excluded with
  `frozen_revision_store_unavailable_for_label_resolution`; unbound outcome
  maps never qualify as authority (C25). Blank/date-only availability is
  diagnostic-only; provisional scoring, pending completion, DNP and corrupt
  evidence are excluded.
- **Prediction cache:** `_prediction_artifact_metadata`, digest payload,
  deterministic persistence under
  `<artifact-dir>/tuning_predictions/fold_<n>/depth<d>_leaf<l>/{metadata.json,
  scoreDraws.npy}` (relative paths), and `_validate_prediction_artifact_metadata`
  (artifact ID/digest, live per-row draw digest match, relative path, file
  size/SHA-256, scoring/feature identity). Prediction cache key is artifact/
  feature/case identity; grade cache key additionally binds cutoff and
  selected label-evidence hash.
- **Earlier-fold tuning:** `tune_forest_on_earlier_folds` now fits each
  config/fold once, stores cached predictions only (`results[*].evaluation =
  null`, `evaluationBoundToCutoff=false`), publishes `cutoffBoundLedger=true`,
  prediction artifacts and cache stats. No unbound aggregate scores are
  computed.
- **Selection:** `select_frozen_config_for_block` requires the cutoff-bound
  prediction/label ledger (rejects aggregate-only `_byConfigFold` objects and
  missing contexts), validates explicit target cutoff/validation origin,
  rejects non-earlier folds/date overlap/evaluated outcome overlap/tampered
  prediction files or digests/wrong scoring or feature identity, resolves
  labels as-of the selecting cutoff, grades only an identical matched case
  cohort across configs with normalized per-outcome weights, reuses the grade
  cache (no refit/sampling), preserves predeclared grid/strict-beat Brier then
  grid-order tie-break/earlier-fold restrictions/default config + precise
  blocker when unsupported, validates real authority, and records full
  selected label/revision/availability/case/outcome/prediction/grade evidence
  plus C21a-compatible aliases.
- **Consumer validation:** `validate_forest_tuning_evidence`,
  `validate_fit_manifest_tuning_evidence` and
  `attach_tuning_selection_to_fit_manifest` validate self-hash, selection ID,
  cutoff/origin, label availability <= cutoff and < origin, revision
  identity/hashes/known times, selected case/outcome equality, repeated-origin
  normalized weight sums, earlier/target outcome and target-date disjointness,
  prediction identity/path/digest and real-authority blockers. Run verification,
  `validate_cases_with_fit`, `verify_oof_export_extensions` and fit artifact
  manifest embedding enforce them; tampering selection or embedded fit-manifest
  selection is rejected.
- **Runner/export/grade wiring:** `run_corrected_forest_oof` computes evidence
  disposition, passes revision store/label resolver/completion hook/
  disposition into tuning, passes explicit target cutoff/validation origin/
  evaluated outcomes/validation window into selection, attaches the exact
  selection ledger to each target fit manifest, persists prediction cache into
  `artifact_dir`, adds `tuning.cutoffBoundSelections`/cache stats/disposition to
  run manifest, and uses `authoritativePointInTime` only for verified real
  evidence. `export_corrected_forest_oof` adds disposition fields/version;
  `grade_forest_oof_export` adds diagnostic/fixture/authority disposition
  fields. Fit manifest aliases include `tuningSelectionId`,
  `tuningInformationCutoff`, `tuningSourceThroughDate`,
  `tuningMaxConsumedLabelAvailableAt`, `tuningSourceLabelEvidenceSha256`,
  `tuningPredictionEvidenceSha256`, `maxConsumedLabelAvailableAt`,
  `tuningSelectionIssuedHistoricalForecast=false`.

### 2.3 Tests

- `fantasy_projections/test_ml_forest_tuning_cutoffs.py` (new, 10 tests):
  aggregate-metrics rejection/missing origin/real-authority refusal; cutoff
  derivation/same-time/target-validation-date/outcome overlap rejection;
  prediction identity/digest/cache-file tamper and wrong scoring identity;
  actual corrected OOF tuning using retained X and later-cutoff Y;
  late-Y mutation invariance for earlier selection/fitId/artifact payload and
  changed later cutoff; X mutation changing earlier label evidence; missing
  timestamps/unbound store/provisional scoring/completion-blocked/no retained
  prior/no-store default blockers; fair paired weighting with different missing
  config predictions and repeated-origin weight normalization; grade cache
  reuse and regrade without refit/sampling (late mutation cache hit, X mutation
  cache miss from cached predictions); manifest records/consumer validation/
  tamper rejection/A10 package consumption.
- `fantasy_projections/test_ml_forest_oof.py` updated the existing tuning
  freeze test to build a cutoff-bound ledger (with two config rows per fold to
  exercise pooled weights), added rejection of legacy aggregate-only tuning and
  same/later folds, and updated the manual export fixture to carry valid
  cutoff-bound selection evidence in its fit manifest.

### 2.4 Preserved contracts / no activation

- No production model formula, scoring weights/version, exposure/playing
  assumption, box representation, release gate, activation, default model,
  refresh behavior, retention or CLI default changed. No DB schema/migration
  or real fit/comparison was run. Candidate remains experimental/inactive.

## 3. Shared contract, fixtures and manifest (published)

| Artifact | Shared relative path | SHA-256 | Bytes |
| --- | --- | --- | --- |
| Contract markdown | `contract/c21b-forest-tuning-label-cutoffs-contract.md` | `7abc96290dff4d8628e56ff1f8efdfd92920be04c9658376e1a850b1290c4aa0` | 21974 |
| Contract JSON | `contract/c21b-forest-tuning-label-cutoffs-contract.json` | `194d6de8fada9fafd764cc6cf50eea55585516be972df5700b2091eb30f3501a` | 11663 |
| Fixture README | `fixtures/c21b/README.md` | `06e73c59512395cbe9c2b2d56dec073375b004be3ff8a00a0c87f322df594a20` | 1826 |
| Contract fixture JSON | `fixtures/c21b/c21b-forest-tuning-label-cutoff-fixture.json` | `4be2e2c67087354dd1cd73784a1c0434c10f4653fb6378eefd047c821c6cb417` | 9694 |
| Shared manifest | `manifest/c21b-forest-tuning-label-cutoffs-manifest-20261224-081626.json` | `b78e59478569de210fc4e032ec548ba246bf84440a32d857e0ddd7c5fe1b325a` | 3086 |
| Manifest sidecar | `manifest/c21b-forest-tuning-label-cutoffs-manifest-20261224-081626.json.sha256` | `51d5eea61cb60fbdcbb1c3b6fa31156c5bebe9eb33ff151032dce2ac4e50735c` | 129 |

All shared C21b files are synthetic/contract-fixture only
(`syntheticOnly=true`, `notRealEvidence=true`, `contractFixtureOnly=true`,
`activationAllowed=false`); no existing shared file was modified or
overwritten.

## 4. Exact verification commands and results

Environment: pinned `fantasy_projections/.venv/bin/python` (Python 3.14.10),
`OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
NUMEXPR_NUM_THREADS=2`, `PYTHONDONTWRITEBYTECODE=1`,
`TMPDIR=/tmp/opencode/c21b-tmp`. Commands run from the isolated track unless
noted.

**`py_compile` (changed/new files):**

```
PYTHONPYCACHEPREFIX=/tmp/opencode/c21b-pycache \
  fantasy_projections/.venv/bin/python -m py_compile \
  fantasy_projections/ml_forest.py fantasy_projections/ml_forest_oof.py \
  fantasy_projections/test_ml_forest_oof.py \
  fantasy_projections/test_ml_forest_tuning_cutoffs.py
# PY_COMPILE_OK
```

**Targeted tests (new + directly changed/affected forest modules):**

```
env -u FANTASY_PROJECTIONS_BASELINE_DB PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 \
  OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  NUMEXPR_NUM_THREADS=2 TMPDIR=/tmp/opencode/c21b-tmp \
  fantasy_projections/.venv/bin/python -m unittest \
  fantasy_projections.test_ml_forest_tuning_cutoffs \
  fantasy_projections.test_ml_forest_oof \
  fantasy_projections.test_ml_forest
# Ran 40 tests in 48.588s — OK
```

**Full suite (all `fantasy_projections/test_*.py` plus fixture contract tests):**

```
cd .../subagent_work/fantasy-projections-track-goal-corrective-c21b-20261223-180348
chmod -R u+w implementation   # private track copy only; baseline/main untouched
env -u FANTASY_PROJECTIONS_BASELINE_DB PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 \
  OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  NUMEXPR_NUM_THREADS=2 TMPDIR=/tmp/opencode/c21b-tmp \
  fantasy_projections/.venv/bin/python -m unittest \
  $(ls fantasy_projections/test_*.py | sed 's#/#.#g; s#\.py$##') \
  fantasy_projections.fixtures.pit_revision.test_contract \
  fantasy_projections.fixtures.pit_cutoff.test_contract
# Ran 1190 tests in 577.124s — OK (skipped=7)
```

Full suite ran in the private track copy after making the track's own
`implementation/` tree user-writable so fixture-copy tests could copy retained
fixture files; the read-only baseline/main trees were never modified. One
unclosed-SQLite `ResourceWarning` was emitted by an existing test path (also
present in baseline/audit runs); no failure/error occurred.

**Baseline/main DB unchanged (before and after):**

```
a5f342656247c9b13bef61624edf07a6d06453a551af69b5c4ab7b5f8128418e  data/player-projections.sqlite3
0b3f8b7a8205bc03312904da81fcfafc675606450a8d447ca5ff39330f621987  .../fantasy-projections-baseline-goal-corrective-c-20261223-180348/data/player-projections.sqlite3
```

**Patch dry-run from read-only baseline:**

```
cd .../fantasy-projections-baseline-goal-corrective-c-20261223-180348
patch --dry-run -p1 < ../fantasy-projections-track-goal-corrective-c21b-20261223-180348/implementation/goal-corrective-c21b-patch-20261224-084248.diff
# checked ml_forest.py, ml_forest_oof.py, test_ml_forest_oof.py and created test_ml_forest_tuning_cutoffs.py cleanly
```

**C02 integration smoke (temporary, no file retained):** copied C02 track's
`ml_evidence_kind.py` temporarily into the track, confirmed
`forest_evidence_disposition` returns `synthetic_fixture` diagnostic/false
authority for marked fixtures, `unverified_real_claim` for unidentified real
claims, and fails closed even with a mock verifier when real provenance binding
is absent; removed the temporary module before patch/full-suite verification.

## 5. Fixture/coverage mapping to brief acceptance points

- Earlier fold game scored X corrected to Y after target block cutoff: actual
  forest OOF fixture covers fold-2 selection using X (revision ID/hash/value/
  known time) and fold-3 selecting cutoff legitimately using Y; late-Y mutation
  leaves fold-2 selection/fitId/payload byte-identical while fold-3 evidence
  changes; X mutation changes fold-2 label evidence.
- Missing label timestamps (blank/date-only), wrong/provisional scoring
  evidence, completion-blocked, unbound outcome map (no frozen store), no
  retained prior revision, and no matched labels -> explicit exclusion reasons
  and predeclared default config + precise blocker.
- Wrong scoring/identity, feature identity, prediction digest/cache path/file
  tamper, aggregate-only tuning object, missing cutoff/validation origin,
  same-time cutoff, target-date/validation/fold overlap, evaluated outcome
  overlap, and real-authority claim on fixture evidence are all rejected.
- Fair paired weighting: two configs with different missing predictions are
  scored only on the common matched cohort; repeated origins normalized to one
  per outcome after label filtering (0.3/0.7 with one excluded -> survivor 1.0);
  pooled weight sum 2.0 over two outcomes.
- Prediction cache keyed to artifact/feature/case identity and grade cache keyed
  additionally to cutoff/label-evidence/cohort: repeated selection reuses grade
  cache; late mutation reuses cache; earlier label mutation regrades from
  cached draws without calling fit or sampler.
- Fit/run/export/grade manifests record selected label revision IDs/hashes/
  known times, selected cases/outcomes, prediction artifact identities/paths/
  digests, max label/input availability, cutoffs/origins and C02 diagnostic
  markers; consumer validation rejects tampered selection/fit evidence; A10
  package builder consumes the augmented fit manifests coherently.

## 6. Limitations, blockers and real evidence

All C21b tests use synthetic contract fixtures; no real model tuning, fit,
comparison, gate or activation was performed. Read-only probe of a temporary
copy of the frozen baseline DB (SHA-256
`0b3f8b7a8205bc03312904da81fcfafc675606450a8d447ca5ff39330f621987`, copy
deleted) found:

- `appearances`: 42,546 rows; 35,084 timestamped rows all observed at
  `2026-12-16T12:30:02+00:00`, remaining blank;
- `appearance_revisions`: 70,010 rows all with
  `known_from=2026-12-16T11:25:07+00:00` and `known_until` up to
  `2026-12-16T12:30:02+00:00` (bulk refresh snapshot, not historical
  origin-known vintages);
- appearance target dates span `2025-10-21..2026-12-15`; zero
  `schedule_revisions`/`matchup_week_boundaries`/`role_events`; no frozen
  origin-universe cases/features/corrected split manifest in the DB.

Therefore genuine historical cutoff-bound forest tuning labels and genuine
frozen origin-universe inputs are unavailable; real authoritative tuning would
fail closed (no eligible labels -> default config + explicit blocker; real
authority also requires independently verified source identity and genuine
recorded revisions). Reviewer real runs remain required; fixture tests establish
only contract behavior.

## 7. Integration / consumer handoff

- **Patch scope:** `fantasy_projections/ml_forest.py`,
  `fantasy_projections/ml_forest_oof.py`,
  `fantasy_projections/test_ml_forest_oof.py`, new
  `fantasy_projections/test_ml_forest_tuning_cutoffs.py`. No DB/schema
  migration; additive manifest fields/version bumps only.
- **C19a (forest canonical training selection):** C19a's in-flight changes in
  `ml_forest_oof.py` own `_classify_forest_case`, `_select_training_cases*`,
  `prepare_block_training_context`, canonical eligibility reports and the main
  fit-manifest builder. Merge by function: keep C19a's canonical training
  selector/manifest fields and, in its manifest builder after canonical
  manifest construction, call
  `attach_tuning_selection_to_fit_manifest(manifest, tuning_selection)`; thread
  `tuning_selection` through `fit_context_candidate`/
  `_make_fit_manifest_builder`. In `run_corrected_forest_oof`, keep C19a's
  `evidence_kind_text`/`effective_synthetic_only`/`real_evidence_requested`
  and add `revisionStore`/`labelResolver`/`completionCheck`/
  `evidenceDisposition` to each context, pass the new tune/select arguments and
  `prediction_cache_root=artifact_dir`, and pass `tuning_selection=selection`
  to target fit calls. C19a training membership remains authoritative for fit
  rows; C21b only governs tuning label/config selection.
- **C21a (direct quantile tuning/PIT):** shared cutoff/revision/prediction/label
  contract; selection ledger publishes C21a-compatible aliases
  (`sourceInformationCutoff*`, `sourceFolds`, `sourceCaseIdsExact`,
  `sourceOutcomeIdsExact`, `sourceLabelEvidenceSha256`,
  `sourceLabelRevisionIds`, `sourceLabelRevisionHashesByOutcome`,
  `maxConsumedLabelAvailableAt`, `weightNormalization`,
  `authoritativeTuningEvidence`, `predictionEvidence*`, `predictionBasis`,
  `issuedHistoricalForecast=false`) and fit-manifest aliases
  (`tuningSelectionId`, `tuningInformationCutoff`, `tuningSourceThroughDate`,
  `tuningMaxConsumedLabelAvailableAt`, `tuningSourceLabelEvidenceSha256`,
  `tuningPredictionEvidenceSha256`, `maxConsumedLabelAvailableAt`). C21a's
  `resolve_earlier_label_for_cutoff` can be injected through C21b's
  `label_resolver` seam.
- **C09/C10a:** inject
  `final_resolution.completion_check_at(db, game_id, player_id, as_of)` as
  `completion_check`; optional
  `label_resolver(row, cutoff_record, revision_store=..., scoring_weights=...)`
  accepts C10a's shared label adapter fields
  (`labelStatus`, `labelEligibility`, `labelRevisionId/Hash`,
  `labelAvailableAt`, `authoritativeFpts`, `completionCheck`,
  `revisionResolution`).
- **C01/C02/C24/C25:** C21b consumes canonical case/scope fields where present,
  propagates C02 evidence disposition/markers to selection/fit/run/export/grade
  outputs, passes case league/season into `resolve_as_of`, and requires frozen
  revision-store binding (unbound outcome maps never qualify as authority).
  C19a/C01 continue to govern training-case source completeness.
- **A10a/A10b/B04:** fit manifests preserve all existing fields/versions and
  add the validated tuning selection ledger/aliases; export verify validates
  them; consumed-input fit ledger/ensemble consumers should preserve additive
  fields and keep C02 fixture rejection. No real release comparison/activation
  claim.

## 8. Cleanup

Temporary `/tmp/opencode/c21b-*` probe DB copies/logs/pycache/probe files were
removed after verification. Baseline/main trees and existing shared files
remain untouched; shared C21b contract/fixtures/manifest and this track
report/patch are retained for integration handoff.
