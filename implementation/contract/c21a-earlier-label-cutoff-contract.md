# C21a — Earlier-known outcome revision and label-cutoff contract

**Contract version:** `c21a-earlier-label-cutoff-1`
**Calibration artifact version:** `direct-pit-calibration-2` (legacy `direct-pit-calibration-1` is diagnostic only)
**Tuning evidence version:** `c21a-tuning-label-evidence-1`
**Label evidence version:** `c21a-calibration-label-evidence-1`
**Status:** synthetic contract-only fixtures; never real evidence, release authority or activation.

## 1. Policy cutoff versus actual consumed-label cutoff

Two distinct times are recorded and must not be conflated:

1. **Policy information cutoff** — `latest_information_cutoff_before_origin(origin)`
   derives the exact final microsecond before the earliest evaluated forecast
   origin (`origin - 1 microsecond`) and resolves it through shared
   `replay_origin.resolve_cutoff` semantics. The resolved boundary must be
   strictly less than the evaluated origin; label availability at exact
   origin equality is ineligible. In direct OOF tuning/PIT blocks this is
   exposed as `sourceInformationCutoff` (tuning) and
   `labelResolutionInformationCutoff` (calibration), with boundary, semantics,
   date-only flag, latest included date and source
   `latest_allowable_information_cutoff_before_earliest_origin`.
2. **Actual maximum consumed label availability** — `maxConsumedLabelAvailableAt`
   is the maximum `labelAvailableAt` among the actual earlier outcome
   revisions selected for that block. For v2 calibration artifacts,
   `calibrationInformationCutoff` records this actual maximum consumed label
   timestamp (and must equal `maxConsumedLabelAvailableAt`); it is never the
   maximum target date and never a later-observed correction. A legacy
   date-only calibration cutoff is marked diagnostic only.

Direct OOF tuning and PIT blocks also preserve the chronological cohort rule:
source target dates must be strictly before the earliest evaluated origin day
(`sourceThroughDate` / `allowedThroughDate`, day before earliest origin) in
addition to passing the actual label-availability cutoff. Later target dates
are excluded explicitly.

## 2. Outcome revision resolution API (`ml_direct_oof`)

`resolve_earlier_label_for_cutoff(record, *, cutoff, revision_store,
scoring_weights, completion_check=None, evaluated_origin=None, league=None,
season=None)` returns a JSON-safe label resolution with:

- identity: `caseId`, `outcomeId`, `gameId`, `playerId`, `targetDate`,
  `origin`, `scoringVersion`;
- cutoff: `informationCutoff`, `informationCutoffBoundary`,
  `informationCutoffSemantics`, `informationCutoffDateOnly`,
  `informationCutoffSource`, `latestAllowedInputAvailability`;
- resolution: `eligible`, `reason`, `labelStatus`, `labelEligibility`,
  `labelAuthority`, `authoritative`, `diagnosticOnly`, `labelRevisionId`,
  `labelRevisionHash`, `labelRevisionSource`, `labelAvailableAt`,
  `labelKnownUntil`, `labelValue`, `resultState`, `gradeAvailability`,
  `scoringEvidenceStatus`, `scoringReason`, `reasons`, `completionCheck`,
  `revisionResolution`, `revisionResolutionStatus`,
  `laterCorrectionExcluded`, `preservesEarlierRevision`,
  `excludedFutureRevisionIds`, `excludedSupersededRevisionIds`.

Rules:

- Resolution uses the frozen `OutcomeRevisionStore.resolve_as_of` as-of
  resolver (`require_authoritative=True`, diagnostic rows excluded) and the
  shared A17b/C09/C10a scoring-evidence classifier
  (`grading_evidence.ml_outcome_classification` / `is_authoritative_played`).
- `completion_check(game, player, as_of)` may supply C09 final-completion
  evidence; `blocksScoring=true` leaves the label pending with the completion
  reason and never uses a score.
- A later correction unknown at the cutoff never substitutes its score. If a
  retained earlier eligible revision exists it is selected with
  `laterCorrectionExcluded=true`, `preservesEarlierRevision=true` and exact
  revision identity; otherwise the label is explicitly unavailable with
  reason `label_known_after_information_cutoff` or
  `earlier_revision_expired_unavailable`.
- Missing `revision_store` gives `missing_frozen_revision_store`; blank or
  date-only observed availability, missing source/revision identity, missing
  authoritative flag, or failing scoring evidence give
  `missing_label_timestamp_or_source_proof` / provisional / pending / scoring
  reasons. Current outcome maps are never consulted.
- Repeated-origin weights for one outcome are normalized after label
  filtering so surviving weights sum to 1.0 per outcome, preserving relative
  weights.

## 3. Prediction identity binding

Earlier OOF records store prediction vectors separately from labels and bind:

- canonical `caseId`, `outcomeId`, `gameId`, `playerId`, `targetDate`,
  `origin`, `fold`, `scoringVersion`;
- `predictionContentSha256` = canonical SHA-256 of
  `{caseId, outcomeId, origin, rawQuantiles, fold, quantileGrid}`
  (`ml_direct.prediction_content_sha256`);
- `predictionSetId` and `predictionSetSha256` (OOF export) or
  `predictionsContentSha256` (tuning cache prediction vectors);
- `rawFitManifestSha256` / `sourceFitManifestSha256`, `modelStateSha256`,
  `candidateId` / `candidateVersion`;
- `predictionBasis` (`retrospective_earlier_fold_oof_reconstruction_not_issued_historical_forecast`),
  `issuedHistoricalForecast=false`, `reconstructionExecutionTimestamp`.
  Retrospective replay execution time is never source information time; a
  candidate prediction is not claimed as an issued historical forecast unless
  a saved artifact availability before origin is separately verified.

Tuning cache fits and stores predictions without labels/outcomes. Any cached
metric or label selection includes the exact cutoff, revision identities and
membership; tampered cached prediction hashes are rejected
(`tuning_prediction_hash_mismatch`).

## 4. Tuning selection evidence

`_select_tuning_for_block` membership includes:

- `evidenceContractVersion`, `evidenceVersion`, `selectionMode`,
  `selectionReason`, `sourceFolds`, `sourceThroughDate`,
  `sourceInformationCutoff*`, `sourceDateRange`, `sourceCaseIdsExact` +
  hash, `sourceOutcomeIdsExact` + hash, `sourceCaseCount`,
  `sourceOutcomeCount`;
- `sourceLabelEvidence` (per case/outcome/fold/origin: label value, revision
  id/hash/source, availability, known-until, selection basis, later
  correction flags), `sourceLabelEvidenceSha256`, `sourceLabelRevisionIds`,
  `sourceLabelRevisionHashesByOutcome`,
  `maxConsumedLabelAvailableAt` + source;
- `predictionEvidence` (per-fold/config `predictionSetId`,
  `predictionsContentSha256`, `fitIdentitySha256`, prediction artifact
  identity/version, `predictionBasis`, `issuedHistoricalForecast=false`,
  `reconstructionExecutionTimestamp`) and `predictionEvidenceSha256`;
- `excludedLabelCounts`, `excludedLabelRecords` + hash,
  `weightNormalization`, `diagnosticOnly`, `syntheticOnly`,
  `notRealEvidence`, `authoritativeTuningEvidence`;
- original tuning quantiles/grid, config rankings, tie-break (smaller leaves
  then smaller min_samples_leaf) and predeclared default fallback.

No eligible earlier labels -> `selectionMode="predeclared_default_no_earlier_tuning_records"`,
`sourceFolds=[]`, explicit reason/excluded reasons and (non-fold-1) export
blocker `earlier_tuning_labels_unavailable`.

## 5. PIT calibration artifact v2 and `fit_pit_calibration`

Strict caller records must contain canonical case/fold/scoring/origin/prediction
binding plus:

- `actual`, `labelValue` (finite, equal);
- `labelRevisionId`, 64-hex `labelRevisionHash`, `labelRevisionSource`;
- exact non-date-only `labelAvailableAt` <= policy cutoff allowed
  availability; optional `labelKnownUntil`;
- `labelStatus="authoritative"`, `labelEligibility="authoritative"`,
  `labelAuthority="authoritative"`, `authoritative=true`,
  `diagnosticOnly=false`;
- `labelResolutionCutoff` equal to the supplied `information_cutoff`;
- `revisionResolution` with `status="resolved"`,
  `selectedRevisionId`/`selectedRevisionHash` matching the label revision,
  future-excluded IDs not containing the selected revision, and
  `laterCorrectionExcluded` only with `preservesEarlierRevision=true`;
- `predictionSetId`, `predictionContentSha256` (recomputed and checked),
  source fit manifest SHA-256, model state SHA-256, `predictionBasis`,
  `issuedHistoricalForecast` (true only with saved forecast availability).

`fit_pit_calibration(records, *, information_cutoff=..., through_date=...,
fit_metadata=..., allow_legacy_diagnostic=False)` never derives a cutoff from
the maximum target date. Missing/invalid caller evidence raises `ValueError`;
`allow_legacy_diagnostic=True` accepts legacy records only as an explicitly
diagnostic map with `legacyDiagnosticRecords=true` and
`authoritativeFitEligible=false`.

V2 block fields include:

- `calibrationVersion="direct-pit-calibration-2"`, `evidenceContractVersion`;
- `calibrationInformationCutoff` (actual max consumed label availability) with
  boundary/semantics/date-only/latest-included/source
  (`actual_max_consumed_label_availability`), plus
  `calibrationInformationCutoffAuthoritative`;
- `labelResolutionInformationCutoff` (exact policy cutoff before earliest
  origin) with boundary/semantics/date-only/latest/source/authoritative;
- `labelEvidence` (`labelRevisions` per case/outcome with revision id/hash/
  source/availability/prediction identity/weight, `labelRevisionsSha256`,
  max consumed label, counts, later-correction preserved counts),
  `labelEvidenceSha256`;
- `predictionEvidence` (reconstruction basis/execution timestamp,
  `issuedHistoricalForecast=false`, prediction set IDs/fit/model hashes,
  membership hash), `predictionEvidenceSha256`;
- `calibrationOutcomeIds` + hash, `sampleCaseCount`, `distinctOutcomeCount`,
  `weightSum`, target date range;
- `calibrationArtifactSha256` frozen hash over the block excluding that
  field; `authoritativeFitEligible`, `diagnosticOnly`, `syntheticOnly`,
  `notRealEvidence`.

`_validate_calibration_block(block, require_authoritative=False)` verifies
cutoffs, evidence hashes, per-record fields, membership/cohort consistency and
artifact hash. Legacy v1/date-only artifacts are returned only with
`diagnosticOnly=true`, `authoritativeFitEligible=false`,
`legacyCalibrationArtifact=true`, `evidenceBlocker` and are rejected when
`require_authoritative=True`. Export loaders reject synthetic
exports/artifacts when `require_authoritative=True`
(`non_authoritative_fit_evidence`).

Calibration none summary (no eligible earlier labels) records
`calibrationInformationCutoff=null`, policy cutoff fields,
`excludedLabelCounts`/records, explicit `reason`, and blockers
(`no_eligible_earlier_known_labels`); export also reports
`earlier_calibration_labels_unavailable` for non-fold-1 blocks.

## 6. Fit manifests and export metadata

Raw/calibrated corrected OOF fit manifests record:

- `tuningSelectionId`, `tuningInformationCutoff`,
  `tuningSourceThroughDate`, `tuningMaxConsumedLabelAvailableAt`,
  `tuningSourceLabelEvidenceSha256`, `tuningPredictionEvidenceSha256`,
  `tuningEvidence` (including per-case `sourceLabelEvidence` and
  `predictionEvidence`);
- calibrated manifests: `calibrationId`, `calibrationArtifactSha256`,
  `calibrationMaxConsumedLabelAvailableAt`,
  `calibrationLabelResolutionInformationCutoff*`,
  `calibrationSourceLabelEvidenceSha256`,
  `calibrationPredictionEvidenceSha256`, `calibrationEvidence` (including
  `labelEvidence.labelRevisions` and `predictionEvidence`);
- `maxConsumedLabelAvailableAt` (max of consumed earlier tuning/calibration
  labels, strictly before block origin), `predictionAvailability`
  (`issuedHistoricalForecast=false`, reconstruction execution timestamp,
  tuning/calibration prediction evidence hashes).

Export payload/sidecar/run manifest bind per-block tuning label/prediction
hashes, calibration label/prediction hashes and artifact hashes, prediction
metadata, and `historicalIssuedForecastClaim=false`. Normal grading fixture
still produces synthetic-only non-authoritative outputs.

## 7. Consumer handoff

- **C21b (forest tuning):** reuse `latest_information_cutoff_before_origin`,
  `resolve_earlier_label_for_cutoff`, prediction-content binding,
  `sourceLabelEvidence`/`predictionEvidence` schema and diagnostic markers;
  cache predictive distributions separately from labels and grade at the
  selecting block's cutoff.
- **C23b (composed residual OOF):** bind residual rows to saved earlier OOF
  prediction identity (`predictionSetId`, content hash, fit manifest/model
  state), resolve actual outcome revisions at current fit cutoff with the same
  policy/actual-label distinction and C09/C10a classifier; reject missing
  timestamps and target/fold overlap; mark fixture residuals diagnostic.
- **C25 (training label source binding):** provide independently verified
  outcome revision source/store (and C09 completion evidence) to
  `revision_store`/`completion_check`; do not rely on current outcome maps or
  fallback dicts. C21a already refuses to resolve labels without a frozen
  revision store.
- **C09/C10a integration:** consume this contract's label resolution fields;
  `completion_check` hook accepts C09 `completion_check_at` output. C10a/C09
  may replace the local classifier adapter with the integrated shared label
  adapter while preserving field names/version.
- **B04 ensemble ledger:** remains downstream; direct OOF exports now carry
  cutoff-bound tuning/calibration evidence and diagnostic/marker fields for
  ensemble intake. Real unchanged authority/activation flags remain false.
- **C02/C07:** fixture marker fields (`syntheticOnly`, `notRealEvidence`,
  `diagnosticOnly`, `evidenceKind`, `fixtureVersion`) propagate through
  tuning/calibration evidence and payload/run manifests; manifest hashes in
  `manifest/c21a-earlier-label-cutoff-manifest-<UTC>.json`.

## 8. Real evidence blocker and fixture

Main/baseline database contains no genuine frozen historical outcome-revision
store with verified discipline/completion evidence for all scorable outcomes;
real export remains blocked (`non_authoritative_or_unfrozen_dataset` /
comparator blocker). All C21a fixtures are synthetic contract-only data under
`fixtures/c21a/`; they never count toward real coverage, OOF folds, release
gates or activation. Exact scenario expectations are in
`fixtures/c21a/c21a-earlier-label-cutoff-fixture.json`; generator
`fixtures/c21a/c21a_fixture_probe.py` uses only in-memory synthetic rows.
