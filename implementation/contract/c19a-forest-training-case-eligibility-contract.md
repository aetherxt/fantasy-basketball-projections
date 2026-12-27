# C19a canonical forest training-case eligibility contract

**Contract version:** `pit-ml-case-eligibility-1` (training membership `pit-ml-case-training-membership-1`; feature-row compatibility `c19a-case-feature-row-compat-1` only when C01 is absent).

**Producer/consumer:** C19a owns the shared classifier and forest fit/export integration:
- `fantasy_projections.ml_replay.classify_case_eligibility(case, ...)` (single canonical resolver; `_classify_case_input` delegates to it),
- `ml_forest_oof._select_training_cases` / `_select_training_cases_detailed`, `prepare_block_training_context`, `_make_fit_manifest_builder`, `export_corrected_forest_oof`, `verify_oof_export_extensions`, `build_forest_a10_package`.

**Classification:** synthetic structural contract only. The shared fixture is never real evidence, training authority, OOF export or activation input. No candidate is active; default model/scoring/exposure/representation/cutoff contracts are unchanged.

## 1. Canonical resolver

`classify_case_eligibility` binds all of the following independently and returns explicit reason groups:
- **identity**: canonical `caseId`/`outcomeId` derived from origin/targetDate/playerId/gameId; `informationCutoff == origin`; optional expected identity match;
- **input provenance and required sources**: C01 `validate_case_input_provenance` when available, with expected identity/case/feature row; compatibility fallback derives required consumed sources (appearances, teamGames, roleEvents, quarterEvidence, closingEvidence, hmm, identityRoster, schedule, scoring, injuries, advancedStats, opportunityFeatures) from feature semantics and rejects missing consumed sources. Legacy/unverified/date-only provenance is diagnostic only;
- **origin universe**: `validate_case_universe`; missing/contradictory universe is `case_universe_invalid`; outcome-derived/retrospective universe is diagnostic only; authoritative requires origin-known certified matchup;
- **frozen feature row/hash**: canonical feature-row digest via C01 `canonical_case_feature_row_digest` when present (else deterministic compatibility digest), validated against declared `featureRowDigest`/`caseFeatureRowDigest`/`featureRow.rowDigest`, expected split-membership digest and feature-row length/column hash;
- **C24 scope**: case `league`/`leagueId`/`season`/`scoringVersion` must agree with expected manifest/run scope, provided scoring weights version, and provenance scoring identity/league/season fields when present;
- **immutable split membership**: expected membership entry identity/feature-row digest; forest manifest validation also verifies `membershipDeclaration.canonicalCaseManifestBinding.featureRowBindingSha256` over cases plus existing input provenance/universe/raw membership hashes when full cases are supplied; duplicate caseId or outcome+origin is refused;
- **earlier outcome revision known by cutoff**: snapshot outcome revision id/authoritative flag and `revisionKnownFrom`/`revisionProvenance.knownFrom|availableAt` must be known by fit-cutoff allowed input availability; non-authoritative/date-only/future labels are rejected (`label_evidence_invalid`);
- **C02 evidence disposition**: `case_evidence_disposition` delegates to `ml_evidence_kind.inspect_evidence` when available (scanning the case payload with stale derived `pointInTime`/`canonical` snapshots excluded), with a local marker fallback. Explicit fixture/synthetic/diagnostic markers cannot qualify authoritative selection; strict real mode with fixture markers raises `synthetic_real_evidence_conflict`. Absent markers are never positive proof of real observations; real mode requires independently verified frozen source identity and fails closed (`independently_verified_source_identity_required`) when unavailable.

Reason groups returned: `inputReasons`, `universeReasons`, `identityReasons`, `featureRowReasons`, `sourceReasons`, `scopeReasons`, `membershipReasons`, `labelReasons`, `evidenceReasons`, `rejectionReasons`, plus `category`, `reason`, `eligibleAuthoritative`, `eligibleDiagnostic`, `structuralEligible`, `evidenceDisposition`, and compact identity/feature/source/scope/membership summaries. Category precedence: missing input provenance, input leakage, identity, universe, input provenance/source, feature row, scope, membership, real-evidence conflict/unverified real, fixture-marked authoritative conflict, authoritative, diagnostic non-authoritative.

## 2. Forest selection, weights and reports

`_select_training_cases_detailed(...)` returns `(selected_cases, exclusions, report)`; `_select_training_cases(...)` preserves the historical `(selected, exclusions)` tuple. Exclusions carry category counts, exact reason codes, and combined `category:reason` entries; the report records counts by input/universe/identity/feature-row/source/scope/membership/label/evidence categories and every reason group.

Selected cases are copied with recomputed origin weights over only approved repeated origins: each outcome's eligible origins sum to total weight 1 (`caseWeight = 1 / eligible_origin_count`), duplicates or invalid origins never inflate weight, and `eligibleOriginsPerOutcome`/`weightSumByOutcome`/`allOutcomeWeightSumsOne` are recorded. Diagnostic inclusion requires explicit `include_diagnostic`; fixture-marked diagnostic runs must use the explicit non-authoritative diagnostic path (`evidence_kind` non-real, `synthetic_only=True`, `require_authoritative=False`, `include_diagnostic=True` where case markers exist).

## 3. Fit manifest / candidate artifact ledger

The forest fit-manifest builder independently reclassifies every used training case before building the manifest (cannot be bypassed by an upstream selector) and refuses canonically ineligible rows in authoritative mode. Every forest fit manifest carries:
- `trainingCaseMembership`: `membershipVersion`, `canonicalEligibilityVersion`, cutoff, `evidenceKind`, `caseCount`, `outcomeCount`, `caseIds/_sha256`, `outcomeIds/_sha256`, `membershipRowsSha256`, exact sorted `rows` (`caseId`, `outcomeId`, `origin`, `targetDate`, `gameId`, `playerId`, `caseWeight`, `featureRowDigest`/contract version, `inputProvenanceDigest/Sha256`, `caseUniverseSha256`, label revision id/known-from/source/provenance hash), and `sourceFitLedger` with source names/count, source revision binding, input/universe binding, feature-row binding and outcome-label-revision binding hashes;
- `canonicalEligibilityReport`: counts by category/input/universe/identity/feature-row/source/scope/membership/label/evidence categories and reason groups, `allCasesAuthoritativeEligible`, `casesSha256` (counts only; per-case classification is in membership rows/export rows, keeping manifests compact);
- `caseEligibilityScope` (`eligibilityContractVersion`, `featureVersion`, `league`, `season`, `scoringVersion`, `fitInformationCutoff`);
- `evidenceDisposition`, `evidenceKind`, `syntheticOnly`, `notRealEvidence`, `diagnosticOnly`, and non-real path adds an explicit non-authoritative `evidence_disposition` marker input and validates `authoritative=false` (fit manifest hash covers all of it). Real mode requires authoritative inputs and fails closed without genuine verified sources.

## 4. Export and downstream consumers

`export_corrected_forest_oof` validates fit manifests/membership before simulation, classifies every validation case with the same resolver, stores compact `canonicalEligibility` per exported case/cohort row plus per-fold report/hash and membership/source ledger; manifest publishes truthful `evidenceKind`/`syntheticOnly`/`notRealEvidence`/`authoritativePointInTime`/`evidenceDisposition` and aggregate `canonicalEligibility`. `verify_oof_export_extensions` verifies per-row canonical caseId/outcomeId/origin/targetDate identity, membership hash/outcome parity, canonical eligibility classification, and refuses real authority claims on fixture/non-real data or non-real claims on authoritative rows. `build_forest_a10_package` propagates `evidenceDisposition`, `canonicalEligibility`, membership hashes and non-real markers into component bundles/package/handoff; fixture data can never qualify as authoritative. Legacy source rows remain diagnostic-only comparison data.

## 5. Handoffs

- **C21b:** consume C19a cutoff/membership/label revision evidence; tune earlier-fold configurations using only actual outcome revisions known before the selecting block cutoff; mutate late labels must not change earlier selection. C19a intentionally does not implement tuning label cutoff policy.
- **C19b:** reuse `classify_case_eligibility` and the same reasons/weights/ledger schema; do not duplicate marker/source allowlists.
- **C25:** fit builder preserves snapshot inputs and membership; C25 owns snapshot revision/source binding and fallback rejection; C19a rejects unbound/non-authoritative labels available to its classifier.
- **Integration:** reconcile C01/C24 provenance identity/scope fields and C19a membership/report fields by function; C02 marker reference remains `ml_evidence_kind`; no main/plan/activation edits.

## 6. Fixtures and manifest

- `fixtures/c19a/c19a-forest-training-case-eligibility-fixture.json` — deterministic synthetic structural contract fixture (audit reproduction, valid origin case, rejection matrix, manifest/consumer handoff).
- `fixtures/c19a/README.md`
- `manifest/c19a-forest-training-case-eligibility-manifest-<UTC>.json` + `.sha256` — hashes and file inventory.

## 7. Blockers / missing real evidence

Baseline/main has no genuine frozen authoritative corrected dataset/case manifest, verified schedule/identity revisions, independently supported source identity evidence, earlier-fold OOF/head/comparator exports or future confirmation/holdout outcomes. Main strict real forest fit/export therefore fails closed with `independently_verified_source_identity_required`; all tests here are synthetic structural/non-authoritative. C21b/C25 and integration remain dependent; real predictive validation and any activation stay with the reviewer.
