# C19a — Enforce canonical forest training-case origin eligibility

**Assignment:** C19a (second post-merge corrective goal)  
**Track:** `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-c19a-20261223-180348`  
**Baseline (read-only):** `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-c-20261223-180348` (DB SHA-256 `0b3f8b7a8205bc03312904da81fcfafc675606450a8d447ca5ff39330f621987`, 306/306 MANIFEST files verified unchanged)  
**Report timestamp (UTC):** 2026-12-24T08:55:00Z  
**Scope:** Canonical case-eligibility resolver, forest training selection/weights/reports, fit-manifest/candidate training membership and source-fit ledger, forest export/A10/verifier eligibility validation, C02 evidence/source preservation, C24 scope checks, focused tests and shared C21b/C19b/C25 contract/fixtures. No DB/schema/migration changes, no model/scoring/exposure/representation/cutoff formula changes, no real fit on non-authoritative data, no fixture authority, no activation/default change, no main/plan/shared-existing edits.

## 1. Baseline reproduction (before)

Exact audit reproduction using `test_ml_corrected_dataset.make_case('2026-10-10','2026-10-10T12:00:00Z','0022600001','p1')`, removing `caseUniverse`/`coverage`, then calling the actual selector:

```
env PYTHONPATH=. ... fantasy_projections/.venv/bin/python /tmp/opencode/c19a-repro.py
```

Before correction:

```
classify: case_universe_invalid missing_case_universe missing_case_universe
selected: 1 exclusions: {}
```

The narrow per-source boolean gating in `ml_forest_oof._select_training_cases` accepted the universe-invalid row and still selected one training row with no exclusions.

After correction:

```
classify: case_universe_invalid missing_case_universe missing_case_universe
selected: 0 exclusions: {'case_universe_invalid': 1, 'case_universe_invalid:missing_case_universe': 1, 'missing_case_universe': 1}
```

## 2. Correction implemented

### 2.1 Shared canonical case classifier (`ml_replay.py`)

Added `classify_case_eligibility(case, ...)` (and kept `_classify_case_input` as a delegating compatibility wrapper) with contract `pit-ml-case-eligibility-1`, binding independently:
- canonical case/outcome identity (`caseId`/`outcomeId` derived from origin/targetDate/player/game, `informationCutoff == origin`, expected identity);
- input provenance and required feature-source completeness (`validate_case_input_provenance` with expected identity/case/feature row; C01 `derive_case_source_requirements` delegated when present; conservative C19a fallback before C01 merge covers appearances/teamGames/roleEvents/quarter/closing/HMM/identityRoster/schedule/scoring/injuries/advanced/opportunity consumed families and rejects missing consumed sources);
- origin-universe eligibility (`validate_case_universe`; missing/contradictory universe `case_universe_invalid`; outcome-derived/retrospective targets diagnostic only; authoritative requires certified origin-known matchup);
- frozen feature-row digest/hash (`canonical_case_feature_row_digest` via C01 when present, else deterministic `c19a-case-feature-row-compat-1`; verifies declared/expected digests, feature row content, vector length, column order/hash and feature version);
- C24 league/season/scoring scope (case `league`/`leagueId`/`season`/`scoringVersion` vs expected manifest/run scope, scoring weights version, provenance scoring/identity scope fields);
- immutable membership entry identity and feature-row digest;
- earlier outcome revision known by fit cutoff (`revisionId`, authoritative flag, `revisionKnownFrom`/`revisionProvenance` vs cutoff allowed input availability; non-authoritative/date-only/future labels rejected with `label_reasons`);
- C02 evidence disposition (`case_evidence_disposition` delegates to `ml_evidence_kind.inspect_evidence` when present on case payload excluding stale derived `pointInTime`/`canonical` snapshots; local marker fallback if module absent). Explicit fixture/synthetic/diagnostic markers cannot be authoritative; strict real mode fails closed with `independently_verified_source_identity_required` or `synthetic_real_evidence_conflict`.

Returned reason groups: `inputReasons`, `universeReasons`, `identityReasons`, `featureRowReasons`, `sourceReasons`, `scopeReasons`, `membershipReasons`, `labelReasons`, `evidenceReasons`, `rejectionReasons`, plus category/authority/disposition/feature/source/scope/membership summaries.

### 2.2 Forest selection, weights and reports (`ml_forest_oof.py`)

- `_select_training_cases_detailed` / `_select_training_cases` now classify every candidate with the shared resolver (including manifest membership index/feature-row digest and scoring scope), report counts by input/universe/identity/feature-row/source/scope/membership/label/evidence reasons, record explicit exclusion category/reason/combined keys, reject duplicate caseId and outcome+origin rows, and enforce strict cutoff origin/input availability and label revision availability.
- Selected cases are copied with recomputed weights over only eligible repeated origins (`caseWeight = 1 / eligible origin count`; one total weight per outcome), with `eligibleOriginsPerOutcome`, `weightSumByOutcome`, `allOutcomeWeightSumsOne` in the report and per-case compact `canonicalEligibility`.
- `prepare_block_training_context` propagates manifest/membership/scope/evidence context and returns `trainingCaseEligibilityReport`.

### 2.3 Fit manifest / candidate artifact ledger

- `_make_fit_manifest_builder` independently reclassifies every used training case (cannot be bypassed by an upstream selector), refuses canonically ineligible authoritative rows with explicit category/reason detail, and records `trainingCaseMembership` (exact case/outcome/identity/feature-row/provenance/universe/label revision rows, `caseIdsSha256`, `outcomeIdsSha256`, `membershipRowsSha256`, `sourceFitLedger` hashes) plus compact `canonicalEligibilityReport` and `caseEligibilityScope` in the fit manifest (embedded in candidate artifact payload/manifest/hash).
- Diagnostic/non-real path adds an explicit non-authoritative `evidence_disposition` input marker and forces/validates `authoritative=false`, `syntheticOnly=true`, `notRealEvidence=true`, `diagnosticOnly=true`, `evidenceKind`/`evidenceDisposition`, preserving truthful C02 markers; real mode requires authoritative inputs and fails closed without genuine verified sources.
- `fit_context_candidate`/`run_corrected_forest_oof` pass evidence/mode context, enforce real strict refusal before fits/exports, and report canonical eligibility/membership/source ledger in block/run manifests.

### 2.4 Export, inference and gate consumers

- `export_corrected_forest_oof` validates fit manifests/membership before simulation, classifies every validation case with the same shared resolver, stores compact `canonicalEligibility` per exported case/cohort row, per-fold reports/hashes and membership/source ledger, and publishes truthful `evidenceKind`/`syntheticOnly`/`notRealEvidence`/`authoritativePointInTime`/`evidenceDisposition` plus aggregate `canonicalEligibility`.
- `verify_oof_export_extensions` verifies canonical per-row identity, membership hash/outcome parity, canonical eligibility classification, truthful non-real vs real authority claims and refuses real claims on fixture/non-real data.
- `validate_corrected_case_artifacts`/`validate_cases_with_fit` use the same shared classifier for inference validation (identity, feature-row hash, source completeness, universe, C24 scope, membership, C02 evidence) and preserve existing cutoff/leakage messages.
- `validate_corrected_forest_manifest` accepts optional cases/outcomes and validates frozen membership/input-provenance-universe and new `featureRowBindingSha256` (over all case rows) when cases are supplied; `build_declared_membership_declaration` adds additive `featureRowBindingSha256` + version.
- `_membership_for_cases` records `caseFeatureRowDigest`/`caseFeatureRowContractVersion` and identity/feature/source reason fields; `build_forest_a10_package` propagates evidence disposition, canonical eligibility, membership hashes and non-real markers into component bundles/package/handoff.

### 2.5 Changed files / functions / schema / API

- `fantasy_projections/ml_replay.py`: `classify_case_eligibility`, `_classify_case_input` wrapper, `case_evidence_disposition`, `canonical_case_feature_row_digest_compat`, `_membership_for_cases`, `build_declared_membership_declaration`, `validate_corrected_split_manifest`, `validate_corrected_case_artifacts`; additive constants `CANONICAL_CASE_ELIGIBILITY_VERSION`, `CASE_FEATURE_ROW_COMPAT_VERSION`, `CASE_TRAINING_MEMBERSHIP_VERSION`; additive manifest fields `featureRowBindingSha256`/version, membership entry digest/contract fields.
- `fantasy_projections/ml_forest_oof.py`: `_manifest_membership_index`, `_manifest_has_membership_entries`, `_fit_manifest_scope`, `_append_classification_reason`, `_classify_forest_case`, `_empty_eligibility_report`, `_select_training_cases_detailed`, `_select_training_cases`, `_eligibility_report_for_cases`, `_training_case_membership`, `_mark_fit_manifest_diagnostic`, `_make_fit_manifest_builder`, `prepare_block_training_context`, `fit_context_candidate`, `_entry_to_case`, `build_validation_cases`, `validate_cases_with_fit`, `validate_corrected_forest_manifest`, `run_corrected_forest_oof`, `export_corrected_forest_oof`, `verify_oof_export_extensions`, `build_forest_a10_package`.
- `fantasy_projections/test_ml_forest_oof.py`: synthetic fixture provenance updated with core source entries and primary `scoringVersion`/`leagueId` so it remains structurally source-complete under C01/C19a.
- New `fantasy_projections/test_ml_forest_case_eligibility_c19a.py` (9 tests).
- No database migrations/schema changes; all new artifact/manifest fields are additive and versioned; legacy source rows remain diagnostic-only comparison.

## 3. Shared contract, fixtures and manifest

Published unique C19a shared artifacts (synthetic structural only, never real evidence/authority):

| Artifact | Shared path | SHA-256 |
| --- | --- | --- |
| Contract markdown | `contract/c19a-forest-training-case-eligibility-contract.md` | `cd51fc4c0b1a9affcd0614760a0cd06c7184f15f09c4d9575e6b898436a974b1` |
| Contract JSON | `contract/c19a-forest-training-case-eligibility-contract.json` | `cc46c719349e1e435fc94e258869ec1dc1a9d59a73630b4bc240ebab124d6d89` |
| Contract fixture | `fixtures/c19a/c19a-forest-training-case-eligibility-fixture.json` | `793477f5e75cd44cd66184379746bda6441050cee277d9d53fa7719e9dfce5c6` |
| Fixture README | `fixtures/c19a/README.md` | `d14695d7229cf8817458266d0de2179fbedb5bccc7dde573a896b888d1fb162d` |
| Shared manifest | `manifest/c19a-forest-training-case-eligibility-manifest-20261224-083000.json` | `2de594e95cf0ca858073b7b561e012c8034359b4eae79f70db0daa94c529359a` |
| Manifest sidecar | `manifest/c19a-forest-training-case-eligibility-manifest-20261224-083000.json.sha256` | `a1fbf311b840fcb0851fb8c4700c03df6eb92b7f7cbc25fd791c2f48ac6437f7` |

Contract/fixture describe API, classification dimensions, reason groups, manifest/membership/source-ledger fields, rejection matrix, C21b/C19b/C25/C01/C02/C24 handoffs and missing-real-evidence blockers.

## 4. Tests and verification

Environment: pinned `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python` (Python 3.14.10), `OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1`.

- `py_compile`: changed/new Python modules/tests → **OK** (`PY_COMPILE_OK`).
- Focused C19a acceptance: `python -m unittest fantasy_projections.test_ml_forest_case_eligibility_c19a` → **Ran 9 tests in 7.829s — OK**. Covers exact audit repro; outcome-derived universe/identity mismatch; scope/feature-row/missing-consumed-source; duplicate origin/weights over eligible repeated origins; stale cutoff and label revision after cutoff; fixture marker/legacy diagnostic paths; independent manifest-builder/inference/membership-binding refusal; normal forest OOF fit/export on synthetic diagnostic cohort (non-real authority, exact training membership/source ledger/verification/A10 handoff); strict real unavailable without genuine sources (no artifacts written).
- Targeted affected modules (100 tests):
  `python -m unittest fantasy_projections.test_ml_forest_case_eligibility_c19a fantasy_projections.test_ml_forest_oof fantasy_projections.test_ml_corrected_dataset fantasy_projections.test_origin_feature_audit fantasy_projections.test_ml_replay fantasy_projections.test_ml_release_gates_b05` → **Ran 100 tests in 114.053s — OK**.
- Integration compatibility overlay in `/tmp/opencode/c19a-integration` (track code + C01 `ml_features.py` + C02 `ml_evidence_kind.py`): focused C19a tests → **Ran 9 tests in 15.927s — OK** (C01 source requirements/feature row digest and C02 marker/disposition delegation verified; temp copy removed after verification).
- Earlier additional targeted run of `test_ml_ensemble_evidence` + `test_ml_components_a09d` → **Ran 44 tests in 146.511s — OK**.
- Full suite final result (all `fantasy_projections/test_*.py` modules + `fantasy_projections.fixtures.pit_revision.test_contract` + `fantasy_projections.fixtures.pit_cutoff.test_contract`):
  `env -u FANTASY_PROJECTIONS_BASELINE_DB PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 python -m unittest $(ls fantasy_projections/test_*.py | sed 's#/#.#g; s#\.py$##') fantasy_projections.fixtures.pit_revision.test_contract fantasy_projections.fixtures.pit_cutoff.test_contract`
  → **Ran 1189 tests in 492.527s — OK (skipped=7), exit 0**. (The first track run had the known 6 `test_ml_replay_runner` `PermissionError` failures copying read-only track `implementation/fixtures/a06a_portable_replay_bundle` files into temp; track-local metadata-only `chmod -R u+w implementation/fixtures` resolved them for this clean final run; not part of patch.)
- Baseline DB before/after: SHA-256 `0b3f8b7a8205bc03312904da81fcfafc675606450a8d447ca5ff39330f621987` unchanged; `sha256sum -c MANIFEST.sha256` in read-only baseline → 306/306 OK.
- Focused patch: `implementation/goal-corrective-c19a-patch-20261224-085116.diff` (SHA-256 `82612cd89360b4e7ab6112669cb46d208e49122ff2db0e07dccd7397a04e63e0`), 4 files (ml_replay.py, ml_forest_oof.py, test_ml_forest_oof.py, new test), verified `patch --dry-run -p1` applies to frozen baseline.

## 5. Limitations and blockers

- All fixtures/tests/artifacts are synthetic structural/contract-only. No genuine frozen authoritative corrected dataset/case manifest, verified schedule/identity revisions, independently supported source identity evidence, earlier-fold OOF/head/comparator exports or future confirmation/holdout outcomes exist on baseline/main. Main strict real forest fit/export is intentionally unavailable and fails closed with `independently_verified_source_identity_required`; no real fit/export or gate claim is made.
- C21b owns actual earlier-fold tuning label-revision/cutoff selection; C19a exposes cutoff/membership/label revision evidence and `labelReasons` and does not change tuning formulas/grid/default selection. C25 owns snapshot revision/source binding and fallback rejection; C19a preserves snapshot inputs and rejects unverifiable labels available to its classifier. Integration must reconcile C01/C24 provenance scope/feature-row hunks with C19a membership/report fields by function.
- Fixture-marked/non-real data cannot qualify as authoritative; explicit diagnostic runs remain truthful non-real and inactive. No candidate activation/default/scoring/exposure/representation/cutoff contract was altered.
- Full suite note: initial track run had 6 `test_ml_replay_runner` `PermissionError` failures copying read-only track `implementation/fixtures/a06a_portable_replay_bundle` files into temp (pre-existing work-area permission issue documented by C01/C02; baseline identical). Track-local `chmod -R u+w implementation/fixtures` (metadata-only, not in patch) was applied for final verification.

## 6. Integration and consumer handoff

- **C01:** C19a delegates complete source requirements/feature-row digest to C01 APIs when present; merge hunks by function: `_membership_for_cases` entry fields `caseFeatureRowDigest`/`caseFeatureRowContractVersion`; `build_declared_membership_declaration` additive `featureRowBindingSha256`; `test_ml_forest_oof.py` fixture hunk needs both C01 core-source additions and C19a `scoringVersion`/`leagueId`.
- **C02:** `case_evidence_disposition` delegates to canonical `ml_evidence_kind.inspect_evidence` on case payload excluding stale derived snapshots; local fallback exists only when module absent. Fit/export/A10 manifests preserve truthful `evidenceDisposition`/`evidenceKind`/markers and non-real authority; fixture-marked cases cannot pass authoritative selection; real mode fails closed.
- **C24:** case scope validation consumes C24 provenance scoring/identity league/season/scoringVersion scope fields; manifest/run scope binds case league/leagueId/season/scoringVersion.
- **C25:** fit manifest builder preserves `trainingCaseMembership`/`sourceFitLedger` and independently refuses bypassed ineligible rows; C25 snapshot source/revision binding and fallback rejection overlay this seam.
- **C19b:** reuse `classify_case_eligibility` and shared reason/membership ledger; do not add separate marker/source allowlists.
- **C21b:** tuning must use selecting block cutoff and actual earlier-known outcome revision IDs/times; consume `trainingCaseMembership` rows (`labelRevisionId`, `labelRevisionKnownFrom`, `labelRevisionProvenanceSha256`), `canonicalEligibilityReport.labelReasons` and cutoff; late label corrections must not change earlier configuration selection. C19a does not implement tuning label selection changes.
- **Reviewer/integration:** no main/plan/shared-existing edits; candidate remains inactive/default unchanged; genuine real evidence remains required for any real fit/comparison/activation. Shared files/modified shared modules require coordinator merge reconciliation with C01/C02/C24/C25 tracks.

## 7. Cleanup

Temporary probes/logs/integration overlay under `/tmp/opencode/c19a-*` and track `__pycache__` removed after verification; track data symlink/DB untouched; baseline read-only copy and DB untouched; no activation or default change.
