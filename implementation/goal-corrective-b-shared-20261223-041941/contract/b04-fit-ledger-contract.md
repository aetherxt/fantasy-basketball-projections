# B04 fit consumed-input ledger contract

**Versions:** ledger `a10b-fit-consumed-input-ledger-1`, contract `a10b-fit-input-ledger-contract-1`, artifact binding `a10b-fit-artifact-binding-1`.

This contract binds ensemble weight/lambda and threshold/calibration artifacts to the actual consumed earlier-fold inputs and to B03 validated case provenance.

## Producer/consumer API

- Producer: `ml_ensemble_fit_ledger.build_fit_consumed_input_ledger`, `attach_fit_ledger_dependencies`, `attach_artifact_binding`; invoked by `ml_ensemble_a10b.fit_weights_on_earlier_folds`, `build_calibration_artifact`, and `run_package_pipeline`.
- Consumer validation: `ml_ensemble_fit_ledger.validate_fit_consumed_input_ledger`, `validate_fit_artifact_ledger`; enforced by `ml_ensemble_evidence.validate_ensemble_weight_artifact` and `validate_ensemble_package`.
- Errors: `ml_ensemble_fit_ledger.FitLedgerError` (`code`, `reason`, `details`) and `EnsembleEvidenceError` in pipeline/consumer paths.

## Required ledger schema

Top-level: `ledgerVersion, ledgerContractVersion, role, evidenceKind, syntheticOnly, notRealEvidence, diagnosticOnly, authoritative, evidenceClass, fitType, historicalRecomputationUtc, recomputationTimeSemantics, fitInformationCutoff, fitInformationCutoffBoundary, fitInformationCutoffSource, fitTargetDateMin, fitTargetDateMax, maxInputAvailability, maxInputAvailabilitySource, maxInputAvailabilityEvidenceQuality, availabilityComplete, missingInputIdentity, missingInputAvailability, nonAuthoritativeInputs, caseFoldMembership, consumedCases, consumedComponents, tuningDependencies, calibrationDependencies, roleMetadata, artifactBindings, consumedInputDigest, ledgerSha256`.

Per consumed case: `caseId, outcomeId, fold, split, origin, targetDate, gameId, playerId, caseWeight, baselineScaleEligible, ledgerRoles, inputProvenanceDigest, inputProvenance, inputProvenanceAuthoritative, caseUniverse, caseUniverseEligible, outcomeEvidence, components, missingInputIdentity, missingInputAvailability, nonAuthoritativeInputs, maxInputAvailability, maxInputAvailabilityEvidenceQuality, availabilityComplete, authoritative, diagnosticOnly`.
Outcome evidence: `revisionId, revisionSource, observedAvailableAt, observations, dateOnly, evidenceQuality, authoritative, declaredAuthoritative, diagnosticOnly, revisionContractVersion`.
Component evidence: `componentId, componentVersion, componentRole, outputKind, bundleVersion, sourceVersions, fitManifestHashes, fitInformationCutoff, fitMaxInputAvailability, fitMaxInputAvailabilitySource, fitMaxInputAvailabilityEvidenceQuality, fitManifestAuthoritative, fitInputs, componentArtifactSha256, declaredPredictiveArtifactSha256`.
Artifact bindings: `{
  "ensemble_weights": [
    "componentIds",
    "baselineComponentId",
    "weights",
    "weightsVector",
    "selectedLambda",
    "selectedLambdaMultiplier",
    "lambdaMultipliers",
    "lambdaScale",
    "lambdaScaleSourceSha256",
    "selectionSha256",
    "fitInformationCutoff",
    "targetDateMax",
    "caseMembershipSha256",
    "consumedInputDigest"
  ],
  "threshold_grid": [
    "thresholdGrid",
    "thresholds",
    "calibrationMode",
    "distributionTransform",
    "trainingOutcomeIds",
    "fitInformationCutoff",
    "targetDateMax",
    "weightFitLedgerSha256",
    "caseMembershipSha256",
    "consumedInputDigest"
  ]
}`.

## Deterministic hashes

- `consumedInputDigest`: sha256(canonical_json(ledger excluding ledgerSha256, consumedInputDigest, artifactBindings, historical recomputation time fields))
- `ledgerSha256`: sha256(canonical_json(ledger excluding ledgerSha256))
- membership: sha256(canonical_json({caseIds, outcomeIds, foldByCase, outcomeByCase, caseWeights}))
- artifact binding payload: sha256(canonical_json(role-specific artifact binding payload))
- component artifact descriptor: sha256(canonical_json(component descriptor with componentVersion/role/outputKind/sourceVersions/fitManifestHashes/fitCutoff))

`historicalRecomputationUtc` records when a retrospective artifact was recomputed. It is never used as information availability; the validator rejects a historical recomputation timestamp that precedes consumed input availability (no backdating). `maxInputAvailability` is computed only from actual observed input/revision/component-fit timestamps; target dates and derived conservative bounds can never authorize real fitting.

## Behavioral rules

1. Real evidence fitting/calibration builds an authoritative complete ledger from B03 validated earlier-fold cases: canonical input provenance and universe eligibility, observed verified outcome revision identity/timestamp (including declared final/discipline/correction observation times), component versions/hashes and fit/input cutoff evidence.
2. Missing input identity/availability blocks real fitting and calibration with explicit errors. Synthetic fixtures remain `syntheticOnly=true`, `diagnosticOnly=true`, `authoritative=false`; synthetic relabel as real fails `synthetic_real_evidence_conflict`. Legacy synthetic diagnostic modes may run with derived bound only when explicitly labelled diagnostic-only.
3. At outer evaluation, actual `maxInputAvailability` and `fitInformationCutoff` boundary must be strictly before earliest evaluated origin; equality fails. Evaluated outcome IDs are disjoint from training/tuning inputs; future correction observations fail.
4. Expanding lambda selection folds 2-4 derive each validation fold's data-dependent CRPS scale only from that fold's earlier training folds; validation-fold targets never enter scale inputs. Fixed predeclared lambda multipliers/optimizer and folds 1-4 are preserved.
5. Calibration uses the same consumed-case restrictions, binds thresholds/provenance and weight-fit ledger dependency, and requires frozen threshold provenance before block start, never evaluation outcomes.
6. Artifacts embed the final ledger and bind `fitLedgerSha256`, `fitLedgerInputDigest`, membership digest and role-specific payload digest; mutating case IDs, component hashes, weights, lambda, thresholds or provenance fails validation. Manifest extra fields carry the same ledger fields.
7. No activation/gate/default/scoring/constraint behavior is changed.

## B03 seam

{
  "upstreamProducer": "B03a/B03b corrected dataset + case manifest + A10a validated cohort cases",
  "expectedValidatedCaseFields": [
    "inputProvenance (B03 canonical provenance with inputs, maxInputAvailability, authoritative/diagnostic flags, revisionDigest)",
    "caseUniverse (forecastOpportunity, authoritativeActivationEligible, diagnosticRetrospective, retrospectiveMatchedCohort, origin identity/matchup certification)",
    "outcomeEvidence revisionId/observedAvailableAt/observations/evidenceQuality/authoritative extracted from verified outcome revision records (or outcome revisionId/revisionKnownFrom/etc on raw records)",
    "components.* fitManifestHashes/fitInformationCutoff/fitMaxInputAvailability/fitManifestAuthoritative/fitInputs/fitManifestSummaries plus componentVersion/componentRole/outputKind/sourceVersions"
  ],
  "packageManifestBinding": "real evidence requires a B03 corrected dataset/split or canonical case manifest; splitManifest and caseManifest hashes are recorded in ledger roleMetadata.caseManifestBindings",
  "provisionalIntegration": "B04 track pipeline accepted a package built by the concurrent B03a track build_real_contract_package helper after removing its stale preconfigured synthetic weights/calibration artifacts; ledger recorded both splitManifest and caseManifest hashes",
  "reconciliationNotes": [
    "B03a and B04 both modify ml_ensemble_evidence.py; merge B03a canonical provenance validation first, then B04 ledger propagation/validation and synthetic-relabel checks",
    "B03a canonical real split/case manifest validation must pass before B04 fit; B04 ledger builder consumes the resulting validated cohort cases",
    "Any B03a field renames should be mapped in ml_ensemble_fit_ledger._validate_case_provenance / _outcome_info_for_case / _build_component_evidence; tests are in test_ml_ensemble_fit_ledger.py"
  ]
}

## B05 seam

{
  "sharedFile": "fantasy_projections/ml_ensemble.py",
  "change": "optional lambda_scale_by_fold mapping on _select_lambda_by_earlier_folds so each expanding validation fold k uses only folds < k for its data-dependent scale; default global lambda_scale behavior preserved for legacy callers",
  "gatePolicyOwner": "B05 owns predeclared split/block gate policy and real activation rules; B04 does not alter activationAllowed, gate thresholds, minima, bootstrap settings or default model",
  "reconciliationPatch": "implementation/goal-corrective-b04-ml_ensemble-focused-20261223-080452.diff (and full patch includes same hunk)"
}

## Run commands

```
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 .venv/bin/python -m unittest fantasy_projections.test_ml_ensemble_fit_ledger fantasy_projections.test_ml_ensemble_evidence fantasy_projections.test_ml_ensemble_a10b fantasy_projections.test_ml_ensemble
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 .venv/bin/python -m unittest $(ls fantasy_projections/test_*.py | sed 's#/#.#g; s#\.py$##')
PYTHONPATH=<track_root> .venv/bin/python -m fantasy_projections ml ensemble-fit --input <real-labelled-package.json> --evidence-kind real --bootstrap-replicates 5
```

Fixtures: `fixtures/b04/b04-fit-ledger-contract-fixture.json`, `fixtures/b04/b04-real-mode-refusal-probe.json`.
