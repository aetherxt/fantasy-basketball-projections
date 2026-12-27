# C02 canonical evidence-kind / fixture-isolation contract

**Versions:** `ml-evidence-kind-1` (validator), `ml-evidence-disposition-1` (disposition).
**Canonical module:** `fantasy_projections/ml_evidence_kind.py` (stdlib-only leaf module; imported by A10a package intake, A10b pipeline/fitter/calibration/gates/weekly gate, B04 fit ledger, ensemble metadata save/load and shared replay/candidate artifact readers).
**Status:** engineering contract; all contract fixtures are synthetic-only, non-authoritative and unable to activate. No CLI flag exposes `contract_fixture` validation mode.

## 1. Single shared classifier API

Imports for C01/C04/C13/C14/C19–C25 consumers:

```python
from fantasy_projections import ml_evidence_kind as mek

disposition = mek.inspect_evidence(
    document,
    requested_evidence_kind="real" | "synthetic_fixture" | "contract_fixture" | None,
    context="...",
    validation_mode="production" | "contract_fixture",
    source_verifier=callable_or_none,
)
mek.collect_evidence_markers(document)          # canonical sorted marker labels
mek.disposition_summary(disposition)           # compact deterministic JSON-safe summary
mek.is_real_evidence_kind(kind) / mek.is_fixture_evidence_kind(kind)
mek.normalize_evidence_kind(kind)
mek.merge_dispositions([...])                  # conservative conjunction across nested documents
```

All existing marker scanners delegate to this module and must not maintain separate allowlists:
`ml_ensemble_evidence._real_evidence_synthetic_markers`, `ml_ensemble_evidence.package_synthetic_markers`,
`ml_ensemble_a10b._package_synthetic_markers`, fit-ledger/builder validators, metadata loaders and
`ml_replay_runner` candidate artifact readers.

## 2. Recognized explicit markers

Markers are recognized at top-level package/artifact, nested `provenance`/`inputProvenance`/
`revisionProvenance`/`sourceProvenance`, `sourceVersions` keys and values, split/case/dataset manifests,
component bundles, per-case records, outcome records, fit manifests, fit ledgers, weights/calibration
artifacts, producer configuration and output artifact flags.

Positive marker keys include (normalized key matching, case/punctuation-insensitive):
- synthetic: `syntheticOnly`, `synthetic`, `syntheticFixture`, `syntheticFixtureOnly`,
  `synthetic_fixture_only_not_real_oof`, `notRealEvidence`, `notRealEvidenceOnly`,
  `nonRealEvidence`, `mockOnly`, `syntheticOrExcluded`, `fixtureMock`.
- contract fixture: `contractFixtureOnly`, `contractFixture`, `contractFixtureMarker`,
  `fixtureContract`, `contractFixtureValidation`, `contractFixtureInput`.
- fixture/stub/diagnostic: `fixtureOnly`, `isFixture`, `fixtureMarked`, `fixtureMarker`,
  `fixtureStub`, `fixtureVersion`, `fixtureOnlyNotRealEvidence`, `diagnosticOnly`,
  `diagnosticFixture`, `diagnosticMode`, `revisionDiagnosticOnly`, `nonProduction`,
  `stubNonProduction`, `fixtureOnly`, `fixture`.
- Known fixture source/provider/builder/version labels containing word tokens
  `synthetic`, `fixture`, `mock` or `stub` (negated tokens such as `non_fixture`,
  `fixture-free`, `not_synthetic` are ignored). Scanned only in identity/source/version
  fields (`source`, `providerKind`, `producer`, `builder`, `componentVersion`,
  `modelVersion`, `candidateVersion`, `revisionSource`, `sourceVersions`, ...).
- `evidenceKind`/`...EvidenceKind` values that are fixture/synthetic/diagnostic labels.
  Descriptive fields `declaredEvidenceKind`/`requestedEvidenceKind` never create a real claim.

Explicit false booleans for positive marker keys (`syntheticOnly=False`,
`contractFixtureOnly=False`, `diagnosticOnly=False`, `synthetic=""`/`False`) and
unrelated narrative text do not create markers; an explicit non-real claim
`realEvidence=False` is a fixture/diagnostic marker.
Normative split-manifest governance flags such as `predeclaration.correctedSplits.development.diagnosticOnly=True`
and `developmentExtension.retrospectiveDevelopmentDiagnosticOnly=True` are not producer fixture markers.

Real claims are explicit `realEvidence=True`, `evidenceKind=real|observed_real|genuine_real`, etc.
A positive fixture/contract/diagnostic marker together with a real claim or real-mode request is a
conflict (`synthetic_real_evidence_conflict`).

## 3. Normalized disposition

Every disposition (and artifact summary) exposes at least:

- `evidenceKind`: `real`, `contract_fixture`, `synthetic_fixture`, `diagnostic_fixture`,
  `unverified_real_claim` or `unspecified`.
- `declaredEvidenceKind`, `requestedEvidenceKind`, `validationMode`.
- `syntheticOnly`, `notRealEvidence`, `fixtureOnly`, `contractFixtureOnly`, `diagnosticOnly`,
  `structuralValidationOnly`.
- `authoritativeEligible`, `realEvidenceBound`, `sourceIdentityVerified`, `activationAllowed=False`,
  `defaultModelUnchanged=True`.
- `realModeRequested`, `markerSet` (categories), `markerNames`/`markers`, `markerCount`,

  `blockerCodes`/`blockers`, `conflict`/`conflictReason`, `sourceVersions`,
  `manifestIdentities`, `sourceIdentityValues`/`sourceIdentities`, `sourceVerification`.

**Invariant:** fixture-marked/diagnostic/structural-only data always has
`authoritativeEligible=False`, `realEvidenceBound=False`, `diagnosticOnly=True`,
`activationAllowed=False`. No contradictory `realEvidenceBound=True` may be emitted for it.

Blocker codes:
- `synthetic_real_evidence_conflict` — fixture/diagnostic markers conflict with real mode/claim.
- `explicit_fixture_or_diagnostic_marker` — fixture marker present in diagnostic mode.
- `independently_verified_source_identity_required` — production real mode has no independently
  verified frozen source identity result.
- `missing_real_provenance_binding` — real mode lacks compatible source/manifest provenance.
- `structural_fixture_validation_only` — explicit non-authoritative contract-fixture mode.
- `fixture_markers_override_source_verifier` — a test-injected verifier returned verified but
  explicit fixture markers still win (authority remains false).
- `source_identity_verifier_error` / `source_identity_verification_conflict` — verifier failure.

## 4. Real-mode rules and source-verifier seam

- Production real mode rejects any fixture-marked/conflicting input with
  `synthetic_real_evidence_conflict` before intake validation/fit/gate (after pure pre-gate
  parameter validation where applicable), including for package, nested manifests, per-case/outcome
  records, bundle `sourceVersions`, fit ledger, weights/calibration artifacts, metadata and weekly events.
- Absent markers are **not** positive proof of real observations. Production real mode requires an
  independently resolving frozen source identity verifier result (`source_verifier` callable) plus
  compatible source/manifest provenance. The default verifier returns unverified with
  `independently_verified_source_identity_required` (fail-closed; current repository has no genuine
  frozen real source identity evidence).
- A package caller's own `evidenceKind="real"`, manifest hashes or self-labelled provenance are
  insufficient. C01's canonical source/feature binding and C08 injury evidence feed actual eligibility;
  B04 exact consumed-input ledger remains required for fit/calibration artifacts.
- Fixture markers always override a verifier's positive result for authority purposes; no runtime
  switch clears markers or creates fake authority. Integration tests may inject a mock verifier only
  to exercise real-only rejection branches and must assert fixture metadata/gate outputs remain non-real.

## 5. `contract_fixture` structural validation mode

`validation_mode="contract_fixture"` is an explicit internal/test-only mode (never a CLI flag or
production bypass) that lets synthetic real-format contract fixtures exercise the normal structural
schema checks (manifest membership/hashes, per-case provenance/universe/source observations, fit
manifest cutoffs, ledger binding, optimization and metric behavior). It always emits:

`evidenceKind="contract_fixture"`, `syntheticOnly=True`, `notRealEvidence=True`, `fixtureOnly=True`,
`contractFixtureOnly=True`, `diagnosticOnly=True`, `structuralValidationOnly=True`,
`authoritativeEligible=False`, `realEvidenceBound=False`, `activationAllowed=False`.

Structural validation is **not** evidence availability: it verifies shape/timestamps/membership/metric
logic only. No real-fit success or activation is asserted from contract fixtures.

## 6. Provenance preservation and stored-metadata consumers

- Structural/fixture inputs keep their original backing manifest and emitted fixture marker in
  derived weight artifacts, calibration artifacts, fit manifests, fit ledgers and compact metadata
  (`provenance`, `sourceVersions`, `backingManifest`, `evidenceDisposition`, `markers`,
  `blockerCodes`, `structuralValidationOnly`).
- `save_ensemble_metadata` refuses real/activation claims on fixture-marked or contradictory data;
  non-real fixture metadata may be saved only with non-authoritative fields.
- `load_ensemble_metadata` and artifact/ledger readers validate persisted metadata and reject old
  contradictory metadata (fixture markers with `evidenceKind=real`, `activationAllowed=True`,
  `authoritativeEligible=True`/`realEvidenceBound=True`, or `require_authoritative=True`), not only
  newly produced inputs.

## 7. Handoff notes

### C01 (source/feature completeness)
Use `ml_evidence_kind.inspect_evidence` / `collect_evidence_markers` for every case/source record and
export; never clear fixture markers with requested evidence kind. Supply C01's independently resolved
frozen source identity through the `source_verifier` seam at A10a/A10b intake. Keep diagnostic/
contract-fixture case validation non-authoritative; real-mode schema checks must still require exact
membership/cutoff and C01 source/feature binding.

### C04 (weekly gate source binding)
- Scan weekly events/decision/forecast/final records with `inspect_evidence`; any explicit fixture/
  diagnostic marker in real mode raises `synthetic_real_evidence_conflict` before grading. Caller-
  asserted bare events, fabricated provider IDs/digests, fake deadlines or fictional game IDs remain
  non-evidence and must not pass real gates.
- Preserve event-level and outcome-level markers in resolved weekly records and gate result metadata
  (`evidenceDisposition`, `markerSet`, `blockers`, `activationAllowed=False` for fixture arithmetic).
- Real weekly evaluation must resolve canonical decision/grade/forecast evidence (C03/C05/C06/C09)
  and independently verified source identity before any real full-evidence pass.
- Shared fixture `fixtures/c02/c02_weekly_fabricated_fixture.json` contains the audit fictional
  three-event fixture marked as contract-fixture provenance for both rejection and diagnostic-arithmetic
  tests; never treat it as real evidence.
