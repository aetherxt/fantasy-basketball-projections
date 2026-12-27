# C21b — Forest tuning label-cutoff and evidence contract

**Assignment:** C21b (second post-merge corrective goal, run stamp
`20261223-180348`). Brief:
`plan/corrective-second-followup/c21b-forest-tuning-label-cutoffs.md`.

**Contract version:** `c21b-forest-tuning-label-cutoffs-1`
**Tuning evidence version:** `c21b-forest-tuning-label-evidence-1`
**Prediction cache version:** `c21b-forest-tuning-prediction-cache-1`
**Label resolution version:** `c21b-forest-tuning-label-cutoff-1`
**Status:** synthetic contract-only fixture/contract. Never real evidence,
release authority, OOF coverage or activation. No candidate is activated and
the released default (`quarter-role-closing-6`) is unchanged.

## 1. Scope and invariant

Forest tuning previously cached aggregate earlier-fold metrics computed against
the current `context['outcomes']` map and selected configurations by fold
number/target date alone. A late correction to an earlier game could change
hyperparameters/config selection for a later block even though original
pregame predictions never changed. C21b separates cached predictive
distributions from labels and grades earlier predictions for each selecting
block only against outcome revisions known at that block's cutoff.

Invariant: for a selecting block, every earlier tuning label satisfies
`labelRevisionAvailableAt <= resolved cutoff latestAllowedInputAvailability`,
and the resolved cutoff boundary is strictly before the block's earliest
evaluated origin. Fold number or target date alone never establishes
availability. A correction first observed after the cutoff never changes an
earlier selection; the retained earlier revision is selected or the label is
explicitly excluded/default-blocked.

## 2. Public implementation surface

### `fantasy_projections.ml_forest_oof`

- `forest_evidence_disposition(corrected_manifest, outcomes, *, evidence_kind,
  synthetic_only=False, require_authoritative=False, source_verified=False,
  cases=None)` → normalized disposition. Delegates to C02
  `ml_evidence_kind.inspect_evidence` when present (with source verifier seam),
  otherwise conservative local marker scan. Fixture/diagnostic/unspecified
  data always emits `authoritativeEligible=false`, `realEvidenceBound=false`,
  `activationAllowed=false`, `notRealEvidence=true`, `diagnosticOnly=true`.
  Real authority requires `evidenceKind="real"`, no markers/conflict, and
  independently verified source identity.
- `resolve_block_tuning_cutoff(*, target_block_cutoff=None,
  target_validation_origin=None, target_block_id=None,
  target_validation_start=None)` → resolved cutoff with
  `earliestEvaluatedOrigin`, `cutoffStrictlyBeforeEarliestEvaluatedOrigin`.
  Normal corrected OOF calls pass the explicit target block `fitCutoff`
  (`staticFitCutoff`) and `earliestValidationOrigin`. Missing cutoff derives
  an exact instant strictly before earliest origin through
  `replay.resolve_cutoff` (capped to the previous UTC day end when a validation
  start date is supplied). Explicit cutoff equal to/later than origin or with
  `latestIncludedDate >= validationStart` is rejected.
- `resolve_forest_tuning_labels_for_cases(rows_or_cases, *, cutoff,
  revision_store=None, outcomes=None, scoring_weights=None,
  require_authoritative=False, evidence_disposition=None,
  target_validation_origin=None, label_resolver=None, completion_check=None,
  allow_unbound_outcome_diagnostic=False)` → label ledger:
  `labelsByCase`, `selectedCaseIds`, `selectedOutcomeIds`, `revisionIds`,
  `revisionHashes`, `maxLabelAvailability`,
  `maxResolvedLabelAvailability`, `labelEvidenceSha256`, `counts`,
  `revisionResolutionCounts`.
  Resolution uses frozen `ml_features.OutcomeRevisionStore.resolve_as_of`
  (or an injected shared C09/C10a adapter) and shared
  `grading_evidence.ml_outcome_classification` /
  `is_authoritative_played` / `is_provisional_played` scorer semantics.
  `completion_check(game_id, player_id, as_of)` may supply C09 completion
  evidence (`final_resolution.completion_check_at`); blocked labels stay
  pending/unavailable with the completion reason and never contribute a score.
  Missing revision store excludes labels in the corrected path (C25: unbound
  current outcome dicts never supply authority); unbound explicit-time
  diagnostic fallback is internal/opt-in and still non-authoritative.
- `tune_forest_on_earlier_folds(fold_contexts, *, ..., revision_store=None,
  label_resolver=None, completion_check=None, evidence_disposition=None,
  require_authoritative=False, prediction_cache_root=None)` → fits each
  grid config per earlier fold once, collects label-independent score draws
  (`ml_forest.collect_tuning_predictions`) and caches prediction artifact
  identity/digest/path. No aggregate metric is computed here against current
  outcomes; public `results[*].evaluation` is `null` with
  `evaluationBoundToCutoff=false`. Internal caches:
  `_predictionsByConfigFold`, `_gradeCache`, `_selectionCache`, `_cacheStats`.
- `select_frozen_config_for_block(tuning, *, earlier_fold_numbers,
  target_block_id, target_fit_fold, target_block_cutoff=None,
  target_validation_origin=None, target_evaluated_outcome_ids=None,
  target_block_entries=None, target_validation_start=None,
  target_validation_end=None, require_authoritative=False,
  revision_store=None, outcomes=None, label_resolver=None,
  completion_check=None, prediction_artifact_root=None,
  evidence_disposition=None)` → selection ledger. Rejects any tuning object
  lacking the cutoff-bound prediction/label ledger (old `_byConfigFold`
  aggregate-only objects raise `ValueError`). Rejects non-earlier fold numbers,
  missing contexts/predictions, prediction digest/path/identity tampering,
  wrong scoring/feature identity, earlier target-date/fold overlap and
  evaluated outcome overlap. Real authority (`require_authoritative=True`)
  raises unless the ledger disposition is verified real evidence.
- `validate_forest_tuning_evidence(selection, *, target_block_id=None,
  target_fit_fold=None, target_validation_origin=None,
  expected_target_block_cutoff=None, target_evaluated_outcome_ids=None,
  require_authoritative=False, prediction_artifact_root=None,
  expected_sha256=None)` → consumer validation (self-hash, cutoff/origin,
  label availability/cutoff, revision identities, selected case/outcome
  equality, repeated-origin weight sums, disjointness, prediction artifact
  identity/path/digest, real-authority blockers).
- `validate_fit_manifest_tuning_evidence(fit_manifest, *, selection=None,
  prediction_artifact_root=None, target_block_id=None, target_fit_fold=None,
  target_validation_origin=None, target_evaluated_outcome_ids=None,
  require_authoritative=False)` → validates embedded `tuningSelection` and all
  fit-manifest alias fields against the selected ledger.
- `attach_tuning_selection_to_fit_manifest(fit_manifest, selection)` → adds
  `tuningSelection`, `tuningSelectionSha256`, cutoff/origin/label-evidence/
  max-label/authority aliases and `tuningSelectionId` to a fit manifest.

### `fantasy_projections.ml_forest`

- `collect_tuning_predictions(candidate, eval_cases, *, draw_count,
  scoring_version, scoring_weights)` → label-independent rows with canonical
  case identity, seed, feature digest, status/support, `scoreDraws` array
  (internal) and `scoreDrawsDigest`. No outcome map read.
- `grade_tuning_predictions(rows, labels_by_case, *, thresholds,
  case_weights=None)` → grades only pre-resolved eligible labels, never reads
  an outcome map/current score; returns CRPS/strict Brier/MAE/coverage/width/
  pinball metrics plus selected cases/outcomes and exclusion reasons.
- `normalize_tuning_case_weights(rows, *, case_weights=None)` → repeated-origin
  weights normalized to sum to one per outcome over the selected valid cohort
  (relative weights preserved; if one origin is excluded the survivor becomes
  1.0).
- `_evaluate_candidate_draws_for_tuning(...)` retains the legacy diagnostic
  no-cutoff call path only with explicit
  `labelEvidenceMode="legacy_unbound_current_outcomes_diagnostic"`,
  `labelCutoffEnforced=false`, `diagnosticOnly=true`; corrected forest OOF
  always passes cutoff-bound label evidence.

### Prediction / grade caches and identity

Prediction artifact metadata binds:
`predictionContractVersion`, `config`, `configKey` (`[maxDepth,
minSamplesLeaf]`), `fold`, `blockId`, `fitId`, `fitManifestSha256`,
`fitManifestAuthoritative`, `fitMaxInputAvailability`, `fitExecutionTimestamp`,
`trainingCutoff`, `featureVersion`, `scoringVersion`, `scoringWeightsSha256`,
`drawCount`, per-case `caseId/outcomeId/origin/targetDate/gameId/playerId/
caseWeight/seed/featureDigest/status/captureStatus/overrideApplied/
usableForScoring/scoreDrawsDigest`, `predictionDigest`, and
`predictionArtifactId = "c21b-forest-tuning-prediction-cache-1:" +
predictionDigest[:32]`.
Persisted cache root layout is `tuning_predictions/fold_<n>/
depth<maxDepth>_leaf<minSamplesLeaf>/{metadata.json,scoreDraws.npy}` (relative
paths only). Consumers verify file bytes/SHA-256 against the recorded `files`
when a root is supplied and reject tampered live draws/digests/identity.
Grade cache key is `(predictionArtifactId, predictionDigest, configKey, fold,
cutoff, selectedLabelEvidenceSha256, matchedCaseIds, normalizedWeights,
thresholds, scoringVersion, scoringWeightsSha256)`. Regrading a changed cutoff
or changed earlier eligible label recomputes metrics from cached distributions
without refitting trees or re-running the sampler.

## 3. Selection ledger schema

`select_frozen_config_for_block` returns deterministic JSON-safe evidence
(self-hash `tuningEvidenceSha256`, `tuningSelectionId =
"forest-tuning-selection:" + hash[:16]`):

- `tuningEvidenceVersion`, `labelCutoffVersion`, `predictionCacheVersion`,
  `cutoffBoundLedger=true`, `evidenceVersion`, `evidenceKind`, `syntheticOnly`,
  `notRealEvidence`, `fixtureOnly`, `diagnosticOnly`, `authoritativeEligible`,
  `realEvidenceBound`, `activationAllowed=false`,
  `defaultModelUnchanged=true`, `evidenceBlockers`, `evidenceDisposition`.
- `targetBlockId`, `targetFitFold`, `eligibleEarlierFoldNumbers`,
  `targetBlockCutoff*`, `targetValidationOrigin`, `targetValidationStart/End`,
  `cutoffStrictlyBeforeEarliestEvaluatedOrigin`,
  `sourceInformationCutoff*`, `sourceFolds`, `sourceThroughDate`.
- `selectionSource` (`grid_selected_on_earlier_folds` or
  `predeclared_default_no_earlier_evidence`), `selectedConfig`,
  `selectedWeightedCrps`, `selectedWeightedStrictBeatBrier`,
  `selectedGridIndex`, `earlierFoldsUsed`, `perConfigEarlierMetrics`,
  `selectedCaseIds`, `selectedOutcomeIds`, `blocker`.
- `perConfigEarlierMetrics[*]`: config/grid index, earlier folds evaluated,
  `weightSum`, weighted CRPS/Brier, `foldMetrics`, per-fold `foldEvaluations`
  (with prediction artifact, label evidence hash, matched cohort summary,
  grade cache key), exact `selectedCaseIds`/`selectedOutcomeIds` and per-fold
  maps, `matchedCohortByFold`.
- `labelEvidence`: `version`, `cutoff`, `earliestEvaluatedOrigin`,
  `evidenceKind/diagnosticOnly/authoritativeEligible`, `maxLabelAvailability`
  (+ source/quality), `maxInputAvailability` (+ source),
  `selectedLabelEvidenceSha256`, `selectedCaseIds`, `selectedOutcomeIds`,
  `revisionIds`, `revisionHashes`, `revisionIdentities`, `byFold` (matched
  case/outcome IDs, normalized weights, selected label records with
  case/outcome/origin/targetDate/revisionId/revisionHash/revisionSource/
  labelAvailableAt/labelKnownUntil/labelValue/labelStatus/labelEligibility/
  laterCorrectionExcluded/preservesEarlierRevision/normalizedWeight, excluded
  reason counts, label status/eligibility counts, label resolution counts,
  all earlier fold outcome IDs), and `predictionArtifacts`.
- Compatibility aliases matching C21a's vocabulary:
  `sourceCaseIdsExact`, `sourceOutcomeIdsExact`, `sourceCaseCount`,
  `sourceOutcomeCount`, `sourceLabelEvidenceSha256`,
  `sourceLabelRevisionIds`, `sourceLabelRevisionHashesByOutcome`,
  `maxConsumedLabelAvailableAt` (+ source), `weightNormalization`,
  `authoritativeTuningEvidence`, `predictionEvidence` (+ SHA-256),
  `predictionBasis="retrospective_earlier_fold_oof_reconstruction_not_issued_historical_forecast"`,
  `issuedHistoricalForecast=false`.

Fair paired weighting: for each earlier fold, each config starts from its own
captured usable prediction rows; only case IDs that have usable predictions in
every config AND an eligible cutoff-known label enter the common matched
cohort. Cases missing/ineligible in any config are excluded from every config
for that fold with precise reasons. Normalized per-outcome weights are computed
once over that common cohort and used identically for every config; pooled
CRPS/strict Brier use those normalized weights, preserving predeclared grid,
strict-beat Brier tie-break, grid-order tie-break, earlier-fold restriction,
minimum positive weight requirement and predeclared default config with an
explicit blocker when unsupported.

## 4. Label record semantics

Each resolved label records: `caseId`, `outcomeId`, `caseOrigin`, `targetDate`,
`gameId`, `playerId`, cutoff fields, `labelStatus` (`authoritative`,
`provisional`, `legacy_diagnostic`, `pending`, `excluded_nonappearance`,
`unavailable`), `labelEligibility`, `eligibilityReason`, `eligibleForTuning`,
`labelValue`, `labelRevisionId`, `labelRevisionHash`, `labelRevisionSource`,
`labelAvailableAt`/`labelKnownFrom`, `labelKnownUntil`, selection basis,
resolution status, `laterCorrectionExcluded`, `preservesEarlierRevision`,
future/superseded/non-authoritative revision lists, `completionCheck`,
classification summary, `evidenceBasis`, `evidenceKind`,
`authoritativeEligible`.

Key rules:
- Later correction known after cutoff with retained earlier revision:
  selects earlier revision (`laterCorrectionExcluded=true`,
  `preservesEarlierRevision=true`, exact earlier ID/hash/known time/value).
- Later correction only (no earlier retained): `labelStatus=unavailable`,
  `labelEligibility=future_after_fit_cutoff`,
  `eligibilityReason=label_revision_not_known_at_cutoff`; excluded.
- Blank/date-only `known_from`: date-level diagnostic only, never eligible
  authoritative tuning label (`non_authoritative_label_revision_...` or
  `missing_label_timestamp` diagnostic reason).
- Verified provisional scoring (e.g. unverified discipline under nonzero
  `tf`/`ff`): `labelStatus=provisional`,
  `eligibilityReason=provisional_unverified_scoring_evidence`, excluded.
- Completion-blocked: pending/unavailable reason
  `completion_blocked:<reason>`, excluded.
- Missing frozen revision store in corrected path: excluded reason
  `frozen_revision_store_unavailable_for_label_resolution`; selection falls
  back to default with blocker
  `frozen_revision_store_unavailable_for_cutoff_bound_label_evidence`.

## 5. Fit/export/run manifests

- Target fit artifact manifest (and therefore artifact payload `fitId`) embeds
  `tuningSelection` (exact selection ledger), `tuningSelectionSha256`,
  `tuningSelectionId`, `tuningInformationCutoff`, `tuningSourceThroughDate`,
  `tuningMaxConsumedLabelAvailableAt`, `tuningSourceLabelEvidenceSha256`,
  `tuningPredictionEvidenceSha256`, `maxConsumedLabelAvailableAt`,
  `tuningSelectionLabelCutoff`, `tuningSelectionValidationOrigin`,
  `tuningSelectionLabelEvidenceSha256`,
  `tuningSelectionMaxLabelAvailability`,
  `tuningSelectionAuthoritativeEligible`,
  `tuningSelectionDiagnosticOnly`, `tuningSelectionEvidenceKind`,
  `tuningSelectionEvidenceBlockers`,
  `tuningSelectionIssuedHistoricalForecast=false`.
- Run manifest includes `tuning.cutoffBoundSelections`, public tuning
  prediction metadata/cache stats, `evidenceDisposition`, and
  `authoritativePointInTime` only when `require_authoritative` and verified
  real disposition hold.
- Export manifest embeds per-fold `tuningSelection`, `fitManifest` (with exact
  matching tuning evidence), `evidenceDisposition`, `realEvidenceBound`, and
  `verify_oof_export_extensions` validates every fold's tuning evidence, fit
  manifest aliases, cutoff, disjointness and prediction cache identity/path/
  digest. Tampered selection or fit manifest selection is rejected.
- Export/grade/CLI summary paths carry fixture/diagnostic disposition fields;
  fixture-marked data never reports `authoritativePointInTime=true`.

## 6. Shared fixture

`fixtures/c21b/c21b-forest-tuning-label-cutoff-fixture.json` (synthetic
contract fixture; `contractFixtureOnly=true`, `notRealEvidence=true`) records
the correction scenario (fold-1 game target 2026-01-05 initially X known
2026-01-06, corrected to Y known 2026-02-01 after fold-2 cutoff
2026-01-28T23:59:59.999999+00:00 and before fold-3 cutoff
2026-02-25T23:59:59.999999+00:00), mutation expectations, missing timestamp,
provisional discipline, completion-blocked, no-retained-prior, fair paired
missing-case/normalization examples, manifest aliases and authority fields.
`fixtures/c21b/README.md` documents usage and the synthetic-only restriction.
Test implementation: `fantasy_projections/test_ml_forest_tuning_cutoffs.py`.

## 7. Coordination / handoff

- **C19a (forest canonical training selection):** C19a owns
  `_classify_forest_case`, `_select_training_cases*`,
  `prepare_block_training_context`, canonical eligibility reports and fit
  manifest canonical fields in `ml_forest_oof.py`. Merge by function:
  preserve C19a's canonical training case selection and manifest builder
  fields, and inside C19a's manifest builder (after the canonical manifest is
  finalized) call `attach_tuning_selection_to_fit_manifest(manifest,
  tuning_selection)`; pass `tuning_selection` through
  `fit_context_candidate`/`_make_fit_manifest_builder`. In
  `run_corrected_forest_oof`, keep C19a's `evidence_kind_text`/
  `effective_synthetic_only`/`real_evidence_requested` and add
  `revisionStore`/`labelResolver`/`completionCheck`/`evidenceDisposition` to
  each tuning/target context, pass the new
  `tune_forest_on_earlier_folds`/`select_frozen_config_for_block` arguments
  and `prediction_cache_root=artifact_dir`, and keep
  `tuning_selection=selection` on target fits. C19a training selection remains
  authoritative for fit rows; C21b only governs tuning labels/config selection.
  Both use the same canonical case identity and reject fixture/missing-source
  authority.
- **C21a (direct quantile tuning/PIT):** shares the cutoff/label contract:
  cutoff resolved through `replay.resolve_cutoff`, strictly before earliest
  origin; later corrections excluded or earlier precedent retained; labels
  carry revision IDs/hashes/known times; prediction identity separated from
  labels; exact selected cases/outcomes/normalized weights; fit manifest
  aliases (`tuningSelectionId`, `tuningInformationCutoff`,
  `tuningSourceThroughDate`, `tuningMaxConsumedLabelAvailableAt`,
  `tuningSourceLabelEvidenceSha256`, `tuningPredictionEvidenceSha256`,
  `maxConsumedLabelAvailableAt`, `issuedHistoricalForecast=false`). C21a's
  `resolve_earlier_label_for_cutoff` can be injected through C21b's
  `label_resolver` seam or reused to align reason vocabulary when integrating.
- **C09 / C10a:** inject `final_resolution.completion_check_at(db, game,
  player, as_of)` as `completion_check`; optional `label_resolver(row,
  cutoff_record, revision_store=..., scoring_weights=...)` accepts C10a's
  shared target-label adapter (`labelStatus`, `labelEligibility`,
  `labelRevisionId/Hash`, `labelAvailableAt`, `authoritativeFpts`,
  `completionCheck`, `revisionResolution`). C21b uses baseline-compatible
  `grading_evidence.ml_outcome_classification` now and preserves C10a field
  names.
- **C01 / C02 / C24 / C25:** C21b propagates C02 evidence-kind disposition and
  markers everywhere (run/export/grade/fit selection); fixture/diagnostic
  inputs cannot claim real authority. C24 scoped league/season values are
  passed through to `resolve_as_of` when present on cases; C25 requires frozen
  revision-store binding and excludes unbound outcome-map authority. C01
  source-complete cases continue to gate training via C19a; tuning labels are
  graded only for cases whose predictions exist.
- **A10a/A10b/B04 ensemble/fit ledger:** fit manifests keep all existing
  fields/versions and add the tuning selection ledger/aliases; export verify
  validates them; B04 ledger validators should preserve/ignore additive fields
  and continue to reject fixture-marked real evidence via C02. No real fit or
  comparison was run; reviewer real runs remain required.
- **CLI:** existing `ml forest-oof` path passes revision store rows/DB into
  C21b; prediction cache persists under `<artifact-dir>/tuning_predictions/`.
  No candidate activation/default/scoring change.

## 8. Limitations / real evidence blockers

All evidence in this track is synthetic contract fixture data. A read-only
probe of a `/tmp/opencode` copy of the frozen baseline DB (SHA-256
`0b3f8b7a8205bc03312904da81fcfafc675606450a8d447ca5ff39330f621987`)
found 42,546 `appearances` rows (35,084 with timestamps all observed at
`2026-12-16T12:30:02+00:00`, rest blank) and 70,010 `appearance_revisions`
rows all with `known_from=2026-12-16T11:25:07+00:00` and `known_until`
`2026-12-16T11:25:07..12:30:02+00:00` (bulk refresh snapshot, not historical
origin-known vintages); case target dates only span `2025-10-21..2026-12-15`,
and the DB has zero schedule/calendar/role revisions and no frozen
origin-universe cases/features/split-manifest. Thus authoritative historical
cutoff-bound forest tuning labels and genuine real inputs are unavailable; a
real run fails closed (no eligible labels -> predeclared default + explicit
blocker; real authority requires independently verified source identity and
genuine recorded revisions). No real fit, comparison, release gate or
activation claim is made. Genuine frozen origin-universe cases/features,
historical revision vintages and saved component OOF distributions remain
reviewer-prerequisite evidence.
