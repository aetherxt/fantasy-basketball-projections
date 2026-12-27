# C23b verified earlier OOF residual/dependence evidence contract

**Assignment:** C23b (second post-merge corrective goal, run stamp
`20261223-180348`). **Status:** contract + synthetic contract fixtures only;
not real OOF evidence and never activation authority. Baseline DB SHA-256
`0b3f8b7a8205bc03312904da81fcfafc675606450a8d447ca5ff39330f621987`.

**Versions / shared C23a coordination:**

- `COMPOSER_EVIDENCE_CONTRACT_VERSION = "c23-composer-earlier-evidence-1"`
- `COMPOSER_CUTOFF_CONTRACT_VERSION = "c23-composer-evidence-cutoff-1"`
  (canonical shared leaf module `ml_composer_evidence.py`, owned by C23a;
  C23b uses it when merged and keeps an equivalent standalone fallback)
- `RESIDUAL_EVIDENCE_VERSION = "c23b-verified-oof-residual-evidence-1"`
- `RESIDUAL_LEDGER_VERSION = "c23b-composed-residual-ledger-1"` (matches
  `ml_composer_evidence.RESIDUAL_LEDGER_VERSION`)
- `RESIDUAL_PREDICTION_PACKAGE_VERSION =
  "c23b-earlier-oof-prediction-package-1"`
- A09d artifact versions: module/candidate `goal-corrective-a09d-composer-2`,
  export `goal-corrective-a09d-export-2`, arm manifest
  `goal-corrective-a09d-arm-manifest-2`, verify
  `goal-corrective-a09d-verify-2`; legacy export-1/arm-manifest-1 remain
  readable only in diagnostic non-authoritative verification.

## 1. Shared C23a/C23b cutoff and evidence rules

1. **Effective fit-information cutoff** is the earliest resolved boundary
   among every selected head's own fit cutoff and its consumed
   `maxInputAvailability` (`_effective_block_cutoff_info`, or
   `mce.combine_source_cutoff_boundaries` when C23a's module is merged). It is
   never a raw maximum-head-cutoff shortcut and must be **strictly before
   every evaluated origin** (`cutoff boundary < origin`; equality rejected).
2. **Availability semantics:** an exact canonical UTC observation timestamp
   is required for real evidence. Availability at the exact cutoff boundary is
   included (inclusive-at-cutoff, matching C10a/C21a/C23a); every evaluated
   origin must be strictly later. Legacy direct calls without an explicit
   cutoff retain strict `< current origin` compatibility. Date-only or missing
   timestamps never establish strict-earlier availability.
3. **Evidence-kind isolation (C02):** explicit synthetic/fixture/mock/stub/
   diagnostic markers classify evidence as non-authoritative. Fixture markers
   always override authority claims and propagate into rows, ledgers, package
   manifests and export manifests. Fixture rows are diagnostic-only
   (`authoritative=False`) and cannot satisfy `require_authoritative=True`.
4. **Earlier target outcome revision:** resolve the actual earlier revision
   as-of the current fit cutoff (frozen revision store/DB/callable/mapping when
   supplied, otherwise a frozen outcome record with explicit source and exact
   timestamp). Later corrected rows are never substituted when an earlier
   eligible revision is preserved; if no earlier eligible revision exists the
   row is excluded with an explicit reason. C09/C10a label status/eligibility
   fields, canonical scoring-line completeness, active-weights authoritative
   played classification, positive validated minutes and source provenance are
   enforced.
5. **Prediction evidence precedes its own evaluated origin:** consumed fit
   evidence (all head cutoffs and max-input availabilities) must be strictly
   before the earlier prediction's own origin; case input provenance consumed
   by the prediction must be available at/before that origin (and by save time
   for an explicit saved forecast). Prediction origin/target/fold/case/outcome
   identity must match the canonical case record and canonical case/split
   manifest.
6. **No evaluated-block overlap:** residual outcome IDs, case IDs and target
   dates must be disjoint from the current evaluated block membership and
   validation window. One deterministic row per outcome is selected
   (lead-offset-1 preference, then origin/case ID) after scope
   (league/season), case-weight and identity validation.
7. **Numerical safety:** raw prediction box channels and aligned minutes are
   validated (finite, nonnegative integral counts, coherent whole-line
   identities when all 16 fields are supplied, or required dependence channels
   + rebound consistency), residual rates are finite and bounded/clamped at
   ±1e6, and missing/date-only/unauthorized rows never enter the fit. Missing
   sufficient real residuals keeps the dependence arm unavailable or on the
   existing independent-reference fallback; valid covariance/coupling methods
   and fallbacks are preserved.

## 2. Public APIs (`ml_components_a09d`, `ml_components`, ensemble evidence)

- `build_earlier_oof_prediction_package(predictions_by_case, cases_by_id, ...)`
  freezes earlier predictions into a hashed package manifest containing
  canonical case/split manifest hash, per-case artifact/fit identity, raw
  prediction box/minutes digest, producer distribution digest, origin,
  feature/scoring/model identity, OOF membership hash, evidence kind and
  fixture markers. Returns `{"predictions", "manifest"}`; raw arrays are not
  duplicated into the manifest/ledger.
- `build_earlier_oof_residual_rows(predictions_by_case, cases_by_id, outcomes,
  *, current_block_id, current_fold_number, current_earliest_origin,
  current_fit_information_cutoff=None, current_block_manifest=None,
  current_block_membership=None, prediction_package_manifest=None,
  outcome_revision_store=None, scoring_weights=None, scoring_version=None,
  feature_version=None, model_version=None, require_authoritative=False,
  evidence_kind=None, synthetic_only=False, league_id=None, season=None)`
  returns `(rows, identity)`. Accepted rows are bound OOF residual records;
  missing/date-only/unbound/fixture-rejected cases are counted in
  `excludedCounts`/`reasonCounts`, and timing-missing diagnostics appear only
  in `identity["diagnosticRows"]` with `authoritative=False`,
  `excludedFromFit=True`, `strictlyEarlierThanCurrentFoldOrigin=False` and an
  explicit `unavailableReason`.
- `validate_dependence_residual_ledger(entry, *, require_authoritative=False,
  current_block_id=None, current_fold=None,
  current_fit_information_cutoff=None, current_block_manifest_sha256=None,
  current_block_membership=None, context=...)` validates row/identity schema,
  version, cutoff containment (inclusive boundary), exact timestamps, row and
  outcome membership hashes, source-fold counts, max input availability,
  evaluated-block disjointness and fixture authority isolation. It is called
  at composed forecast (`run_a09d_composition`), export verification
  (`verify_a09d_export`) and downstream ensemble intake
  (`ml_ensemble_evidence.validate_ensemble_package`). Empty real ledgers are
  valid only as explicitly unavailable non-authoritative scope; a fixture
  ledger or non-empty non-authoritative ledger cannot pass authoritative
  validation.
- `ml_components.estimate_oof_residual_correlation(..., require_authoritative=False)`
  excludes missing/date-only timestamps (no target-date fallback), excludes
  diagnostic/fixture rows in authoritative mode, validates/clamps residual
  rates and records `maxInputAvailability`, `maxKnownTimestampUsed`,
  `authoritativeRows`, `unauthorizedRows`, `missingTimestampRows`,
  `clampedResidualValues`, `fixtureMarker` and `evidenceKind`.
- `ml_ensemble_evidence.validate_ensemble_package` scans any supplied
  dependence/residual ledger in package, component bundle, prediction, record
  or case metadata and fails closed with the shared validator error code.

## 3. Row and ledger schema (compact; raw draws never duplicated)

Row fields include: `recordType=a09d_prior_oof_residual_row`,
`validationVersion`, `ledgerVersion`, `contractVersion`,
`cutoffContractVersion`, `outOfFold=True`, `fold`/`sourceFold`, `blockId`/
`sourceBlockId`, `sourceCaseId`, `outcomeId`, `origin`/`predictionOrigin`,
`targetDate`, `revisionKnownFrom`/`outcomeRevisionKnownFrom`/
`outcomeRevisionAvailableAt`, `outcomeRevisionId`, `outcomeRevisionHash`,
`outcomeRevisionSource`, `outcomeRevisionProvenance`,
`outcomeRevisionAvailabilityQuality`, `outcomeRevisionResolvedFromStore`,
`laterCorrectionExcluded`, `preservesEarlierRevision`,
`outcomeRevisionAuthoritative`, `minutes` (predicted mean), `predicted`,
`actual`, `residualRates`, `actualMinutes`, `clampedResidualRateCount`,
`generatorArmId`/`generatorBlockId`, `predictionArtifactId`,
`predictionPackageSha256`/`predictionPackageVersion`, `producerFitId`,
`producerFitManifestSha256`, `producerArtifactManifestSha256`,
`canonicalCaseManifestSha256`, `rawPredictionDigest`,
`producerDistributionSha256`, `predictionKind`
(`saved_forecast`|`reconstructed_earlier_fold`), `savedAt`,
`fitEvidence`/`fitEvidenceMaxInputAvailability`, `caseInputMaxAvailability`,
`maxInputAvailability`, `scoringVersion`/`scoringWeightsSha256`/
`scoringIdentity`, `featureVersion`, `modelVersion`, `caseWeight`, `league`,
`season`, `evidenceKind`, `syntheticOnly`, `notRealEvidence`,
`diagnosticOnly`, `fixtureMarker`/`fixtureMarkers`, `authoritative`,
`strictlyEarlierThanCurrentFoldOrigin`, `currentFold`, `currentBlockId`,
`currentBlockFitCutoff`/`currentBlockFitCutoffBoundary`,
`currentBlockManifestSha256`.

Identity/ledger fields include the versions above, `blockId`/`currentBlockId`,
`currentFold`, `earliestValidationOrigin`, current fit cutoff value/boundary/
source/inclusive/authoritative/error flags, effective availability boundary,
block manifest digest/summary, scoring/feature/model identity,
`rowCount`/`rowsSha256`, selected/evaluated outcome+case IDs and hashes,
`exact` membership/disjoint counts, `sourceFoldCounts`, `sampleCounts`,
`reasonCounts`/`excludedCounts`, duplicate-outcome counts, `maxTargetDateUsed`,
`maxKnownTimestampUsed`, `maxOutcomeRevisionAvailability`,
`maxInputAvailability`, `allRowsOutOfFold`/
`allRowsStrictlyEarlierThanCurrentOrigin`/`allRowsExactOutcomeObservationTimestamp`,
`strictEarlierClaimAllowed`/`authoritativeStrictEarlierClaim`,
`authoritative`, `fixtureMarker`/`fixtureMarkers`, `syntheticOnly`,
`notRealEvidence`, `diagnosticOnly`, `evidenceKind`, prediction package
sha/version/authoritative, `unavailableReason(s)`, `diagnosticRows` (always
non-authoritative/non-strict), `diagnosticRowCount`/`diagnosticRowsSha256`.

**Dependency fit records** (dependence arm manifests/forecast provenance)
carry ledger sha/version/authoritative/fixture flags, actual maximum input
availability, exact disjoint membership summary, sample/reason counts and
fixture marker. Legacy or incomplete ledgers are diagnostic only.

## 4. Fixtures and manifest

- `fixtures/c23b/c23b-verified-residual-evidence-fixture.json` — synthetic
  contract fixture with the audit missing-timestamp probe, legitimate
  earlier bound structure (synthetic values; not real), fixture-marked
  diagnostic outcome, late-correction earlier-revision store scenario and
  cutoff/origin equality semantics.
- `fixtures/c23b/README.md` — synthetic-only warning.
- `manifest/c23b-residual-evidence-manifest-<UTC>.json[.sha256]` — exact
  file/hash inventory.

## 5. Handoff and blockers

- **C23a:** shared cutoff/evidence contract above; `ml_components_a09d.py`
  and `ml_components.py` contain additive C23a+C23b changes; integration
  coordinator must reconcile each function by hunk (donor selection vs
  residual selection) and preserve both ledgers.
- **C19/C21/C25/C02/C09/C10a/C24:** consume the shared cutoff, label/revision,
  fixture-marker and source/feature identity contracts; C23b persists exact
  revision/outcome hashes and authorship/authority flags.
- **A10 downstream:** validate supplied residual ledgers fail-closed; never
  accept fixture/non-authoritative rows for authoritative packages.
- **Real evidence blocker:** main has no genuine frozen earlier OOF prediction
  packages or verified earlier outcome revision store coverage; CLI
  `a09d-real-blockers` reports `residualEvidenceAvailable=false` and explicit
  blockers. No candidate activation, no default forecast/scoring/refresh/
  retention change, no fixture authority. All synthetic composition/export/CLI
  runs remain diagnostic contract-only.
