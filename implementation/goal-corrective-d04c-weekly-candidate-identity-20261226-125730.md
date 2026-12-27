# D04c — Bind the weekly gate to the same candidate as the game-level gate

- **Assignment:** D04c (corrective goal D; [dispatch brief](goal-corrective-d-dispatch-brief-20261225-181422.md), roadmap [`plan/next-model-improvements.md`](../plan/next-model-improvements.md) lines 45–49).
- **Status:** implementation complete in isolated track; no main source/plan edits; no candidate activation. Synthetic/contract-only fixtures were used.
- **Baseline:** run stamp `20261225-181422`; `fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-d-20261225-181422`; source tree SHA-256 `06697e766a6374be93e3655c5ffb99e4ddad8584ca7fd5cb6f9cc7c8a43f36dd`; plan SHA-256 `6cc08c85175fe881e3dec80a80f9b50f1386d06a0ad0868242137db95885d178`.
- **Midway report (prior cancelled run):** `implementation/goal-corrective-d04c-midway-20261226-031940.md`; its partial track edits (`ml_candidate_identity.py`, `ml_ensemble.py`, `ml_ensemble_a10b.py`) were reviewed, kept coherent and completed with regression tests, one export-binding fix (`row_bound`), and full verification.
- **Track:** `fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-d04c-20261225-181422`.
- **Focused patch:** `implementation/goal-corrective-d04c-patch-20261226-125730.diff` (SHA-256 `17f92fa7c4eaf9f5b7f681d172c041502d31dd5e3addd128dc74c15557450aba`; 4 changed files: 1 new source module `ml_candidate_identity.py`, edits to `ml_ensemble.py` and `ml_ensemble_a10b.py`, and 1 new test module).

## 1. Scope and defect fixed

**Observed before (frozen baseline).** The game-level activation gate and the weekly Lock-In gate had no shared candidate identity. `weekly_gate` resolved a reference manifest's human-readable `candidateId`/`candidateVersion`/`artifactSha256`, but neither `evaluate_weekly_lock_in_events` nor `evaluate_activation_candidate`/`evaluate_candidate_a10b` accepted or compared an expected candidate identity, metadata persistence had no identity binding, and a weekly manifest whose export came from a different fit (same labels, different weights/fit hash/calibration/scoring/version/component set) was treated as a passing weekly result. The baseline probe (synthetic contract-only fixture; manifest candidate/export carry a `candidateIdentity` for a different fit):

```bash
cd <baseline-root>
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. \
/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python \
/tmp/opencode/d04c-probe.py
```

Before (baseline):

```json
{
  "evaluate_activation_candidate_accepts_expected_identity": false,
  "evaluate_candidate_a10b_accepts_expected_identity": false,
  "expected_identity_kw_supported": false,
  "expected_identity_kw_error": "evaluate_weekly_lock_in_events() got an unexpected keyword argument 'expected_candidate_identity'",
  "save_ensemble_metadata_accepts_expected_identity": false,
  "load_ensemble_metadata_accepts_expected_identity": false,
  "other_fit_baseline_weekly": {
    "evaluated": true, "passed": true, "fullEvidencePass": false,
    "candidateIdentityMatched": null, "candidateIdentityStatus": null,
    "candidateIdentityEligibleForRelease": null, "releaseEligible": null
  },
  "legacy_pipeline_candidateIdentitySha256": null,
  "a10b_pipeline_candidateIdentitySha256": null,
  "legacy_pipeline_weekly_binding": {
    "weeklyCandidateIdentityMatched": null,
    "weeklyCandidateIdentityStatus": null,
    "weeklyCandidateIdentityEligibleForRelease": null
  },
  "a10b_pipeline_weekly_binding": {
    "weeklyCandidateIdentityMatched": null,
    "weeklyCandidateIdentityStatus": null,
    "weeklyCandidateIdentityEligibleForRelease": null
  }
}
```

**Expected/after.** The legacy fit pipeline and the A10b fit pipeline derive one canonical `a10b-candidate-identity-1` identity from the same predeclared run (component manifests/versions, weights, calibration configuration, scoring identity, fit hashes, cutoff, model arm) and pass it as `expected_candidate_identity` through the weekly evaluator, both activation evaluators and metadata persistence. The weekly validator/resolver fresh identity (D04b seam, or independent fresh re-resolution of the embedded manifest + export) is compared field-by-field against the trusted game-level identity; equal labels with mismatched weights/fit hash/candidate version/scoring/arm are ineligible, prior frozen fits are classified separately, and caller labels or a digest copied from the summary are never trusted. After (track, same probe):

```json
{
  "evaluate_activation_candidate_accepts_expected_identity": true,
  "evaluate_candidate_a10b_accepts_expected_identity": true,
  "expected_identity_kw_supported": true,
  "save_ensemble_metadata_accepts_expected_identity": true,
  "load_ensemble_metadata_accepts_expected_identity": true,
  "match_weekly": {
    "evaluated": true, "passed": true, "fullEvidencePass": false,
    "candidateIdentityMatched": true, "candidateIdentityStatus": "matched",
    "candidateIdentityEligibleForRelease": true,
    "candidateIdentityFitRelation": "same_fit_exact_identity",
    "releaseEligible": false
  },
  "mismatch_weekly": {
    "evaluated": true, "passed": true, "fullEvidencePass": false,
    "candidateIdentityMatched": false, "candidateIdentityStatus": "mismatch",
    "candidateIdentityEligibleForRelease": false,
    "candidateIdentityFitRelation": "different_fit_ineligible",
    "candidateIdentityMismatchFields": [
      "artifactSha256", "candidateIdentitySha256", "fitIdentitySha256"
    ],
    "releaseEligible": false
  },
  "other_fit_baseline_weekly": {
    "evaluated": true, "passed": true, "fullEvidencePass": false,
    "candidateIdentityMatched": null,
    "candidateIdentityStatus": "missing_expected_identity",
    "candidateIdentityEligibleForRelease": false,
    "candidateIdentityFitRelation": "missing_expected_identity",
    "releaseEligible": false
  },
  "legacy_pipeline_candidateIdentitySha256": "b2e228bd562ef106c80a954816aaab2bf92add73c5d60d33cc78252f270add62",
  "a10b_pipeline_candidateIdentitySha256": "b2e228bd562ef106c80a954816aaab2bf92add73c5d60d33cc78252f270add62",
  "legacy_pipeline_weekly_binding": {
    "weeklyCandidateIdentityMatched": false,
    "weeklyCandidateIdentityStatus": "mismatch",
    "weeklyCandidateIdentityEligibleForRelease": false
  },
  "a10b_pipeline_weekly_binding": {
    "weeklyCandidateIdentityMatched": false,
    "weeklyCandidateIdentityStatus": "mismatch",
    "weeklyCandidateIdentityEligibleForRelease": false
  }
}
```

**Implemented.** (1) New dependency-light module `ml_candidate_identity.py` defines the canonical candidate identity reference shape, normalization/hash derivation, identity builders from A10b and legacy fit artifacts, metadata payload reconstruction/validation, fresh weekly identity resolution (D04b validator seam plus independent manifest/export/row verification), comparison/classification (`prior_frozen_fit_ineligible`, `different_fit_ineligible`, `alternate_arm_ineligible`, `scoring_mismatch_ineligible`, `candidate_label_mismatch_ineligible`, ...) and annotation stripping. (2) `ml_ensemble_a10b.py`: `evaluate_weekly_lock_in_events` accepts `expected_candidate_identity` and annotates the weekly result; `evaluate_candidate_a10b` gates `weekly_full` on identity eligibility and returns additive identity/binding fields with `experimental_ineligible_weekly_candidate_identity` when a full weekly pre-pass belongs to a different candidate; `run_package_pipeline` derives the canonical identity from the fitted artifacts/validated package and passes it to the weekly evaluator, activation evaluator and metadata save. (3) `ml_ensemble.py`: same handoff for `evaluate_activation_candidate` and the legacy `run_package_pipeline` (identity derived via `candidate_identity_from_legacy_fit`), plus `save_ensemble_metadata`/`load_ensemble_metadata(..., expected_candidate_identity=...)` with weekly-summary identity validation, authority-claim rejection and deterministic compact-reference reconstruction. (4) `ml_candidate_identity` export verification requires a strong identity/hash binding field in the export header or at least one row (a non-empty rows list alone does not bind the export; fixed `row_bound` from the prior partial edit).

## 2. Changed files

| Path | Change |
| --- | --- |
| `fantasy_projections/ml_candidate_identity.py` (new, 1938 lines) | Canonical candidate identity reference shape (`a10b-candidate-identity-1`), builders from A10b and legacy fit artifacts, normalization/tamper checks, metadata compact-reference reconstruction, fresh weekly identity resolution (validator seam + independent manifest/export/row proof), comparison/classification and binding result shape; annotation stripping helpers. |
| `fantasy_projections/ml_ensemble_a10b.py` | `_annotate_weekly_candidate_identity`; `evaluate_weekly_lock_in_events(..., expected_candidate_identity=None)`; `evaluate_candidate_a10b(..., expected_candidate_identity=None)` gates `weekly_full` on identity and adds `experimental_ineligible_weekly_candidate_identity`/binding fields; `run_package_pipeline(..., candidate_id/candidate_version/expected_candidate_identity)` derives the canonical identity from validated component manifests/weights/calibration artifacts and passes it to the weekly evaluator, activation evaluator and `save_ensemble_metadata`; metadata payload stores compact identity reference and strips weekly annotation keys from persisted summaries/`gateReport`. |
| `fantasy_projections/ml_ensemble.py` | Same identity handoff in legacy `evaluate_activation_candidate` and `run_package_pipeline`; metadata helpers `_weekly_metadata_authority_claims`, `_validate_weekly_candidate_identity_payload`, `_resolve_metadata_candidate_identity`; `save_ensemble_metadata`/`load_ensemble_metadata` accept `expected_candidate_identity`; additive activation/pipeline/metadata fields; older artifacts without `candidateIdentity` remain readable unbound. |
| `fantasy_projections/test_d04c_weekly_candidate_identity.py` (new, 9 tests) | Focused synthetic/contract-only regression suite: identity reference shape/tamper, exact-match structural inactivity, unbound/tampered export rejection, equal-label mismatches (weights/fit hash/version/scoring/arm/prior fit), fresh resolver vs copied labels/digest (incl. D04b validator seam), both activation evaluators (diagnostic and real-branch prior-fit/identity block), trusted pipelines end-to-end with metadata round-trip, metadata persistence/tamper/legacy artifact cases. |

No fixture files, schema migrations or DB writes were added or changed.

## 3. Implementation contract

**Reference shape (`ml_candidate_identity.py`).**
- `CANDIDATE_IDENTITY_VERSION = "a10b-candidate-identity-1"`, `CANDIDATE_BINDING_CONTRACT_VERSION = "weekly-candidate-binding-1"`, `CANDIDATE_IDENTITY_DIGEST_FIELD = "candidateIdentitySha256"`, `DEFAULT_WEEKLY_PATH_MODEL_VERSION = "weekly-lockin-independent-2"`.
- Canonical identity fields: `identityVersion`, `modelArm`, `candidateId`, `candidateVersion`, `ensembleKind`, `ensembleVersion`, `pipelineVersion`, `leagueId`, `pathModelVersion`, `baselineComponentId`, `componentIds` (sorted), `componentManifests` (sorted by componentId) + `componentManifestsSha256`, `weights` + `weightsSha256`, `calibrationConfiguration` + `calibrationSha256`, `scoringVersion`, `scoringWeights` + `scoringWeightsSha256`, `scoringIdentitySha256`, `fitInformationCutoff`, `fitIdentitySha256`, `fitLedgerSha256`, `fitLedgerInputDigest`, `fitCaseMembershipSha256`, `fitOutcomeIdsSha256`, `fitManifestSha256`, `artifactSha256` (deterministic digest of the identity core), `candidateIdentitySha256` (digest of the full canonical mapping).
- `modelArm`: `ensemble:<ensembleKind>:<ensembleVersion>:<pipelineVersion>:<baselineComponentId>:<sorted componentIds joined by +>`.
- Component manifest entry: `componentId`, `componentVersion`, `componentRole`, `outputKinds` (sorted), `trainingCutoff`, `fitManifestHashes` (sorted 64-hex), `sourceVersions`. A missing `componentVersion` is rejected.
- Calibration configuration: `calibrationMode`, `calibrationMetadataVersion`, `thresholdsByBlock` + `thresholdsByBlockSha256`, `thresholdProvenanceByBlock` + `thresholdProvenanceByBlockSha256`, `distributionTransform`, `calibrationIdentitySha256`, `calibrationFitInformationCutoff`, `calibrationFitLedgerSha256`, `calibrationFitManifestSha256`.
- Cutoffs: date-only `YYYY-MM-DD` inclusive values stay date-only; timezone-qualified timestamps normalize to UTC ISO; naive timestamps are rejected.
- Weights: finite nonnegative floats keyed by exact sorted `componentIds`, sum within `1e-5` of 1; scoring weights finite floats keyed by stat; `normalize_candidate_identity` recomputes all derived hashes and rejects tampered digests, tampered fields and unknown caller fields.
- Comparison result (`compare_candidate_identities`): `matched`, `identityStatus` (`matched`, `mismatch`, `unresolved_weekly_identity`, `expected_identity_invalid`, `resolved_identity_invalid`, `missing_expected_identity`), `mismatchFields`, `ineligibilityClasses`, `fitRelation` (`same_fit_exact_identity`, `prior_frozen_fit_ineligible`, `different_fit_ineligible`, `alternate_arm_ineligible`, `scoring_mismatch_ineligible`, `candidate_label_mismatch_ineligible`, `identity_mismatch_ineligible`, ...), `priorFrozenFit`, `blockers`, `reasons`. A resolved `fitInformationCutoff` strictly earlier than the expected timestamp cutoff classifies as `prior_frozen_fit_ineligible` (`priorFrozenFit=True`); equal labels with different weights/component sets/arm map to `alternate_arm_ineligible`; version/label-only differences map to `candidate_label_mismatch_ineligible`.
- Weekly binding result (`evaluate_weekly_candidate_binding`): `bindingVersion`, `identityVersion`, `expectedCandidateIdentity(+Sha256)`, `resolvedCandidateIdentity(+Sha256/Source/FreshResolution/Errors)`, `candidateIdentityMatched`, `identityStatus`, `mismatchFields`, `ineligibilityClasses`, `fitRelation`, `priorFrozenFit`, `identityEligibleForRelease`, `releaseEligible`, `blockers`, `reasons`.
- Fresh weekly identity (`resolve_fresh_weekly_candidate_identity`): first uses the canonical summary validator's fresh identity (`resolvedCandidateIdentity` / `freshCandidateIdentity` / `resolvedWeeklyCandidateIdentity`, checking `resolvedCandidateIdentitySha256` agreement) — the D04b seam; if absent, independently re-resolves `summary.binding.referenceManifest` (checking `manifestCanonicalSha256`/`manifestSha256`) via `weekly_gate.resolve_reference_manifest` read-only and extracts the manifest candidate's canonical `candidateIdentity`. Top-level summary labels/digests and caller-supplied identity labels are ignored. Every identity must also pass manifest/export/row verification: manifest candidate top-level fields (`candidateId`, `candidateVersion`, `artifactSha256`, `fitInformationCutoff`, `scoringVersion`, `scoringWeights`, `pathModelVersion`) must agree with the identity, declared `forecastExportSha256` must match the actual export, export header/row identity or hash fields (`candidateIdentity`, `candidateIdentitySha256`, `weightsSha256`, `calibrationSha256`, `fitIdentitySha256`, `fitLedgerSha256`, `componentManifestsSha256`) must agree with the identity, and at least one strong identity/hash binding field must appear in the export header or some row (`weekly_export_not_bound_to_candidate_identity` otherwise). `candidateId`/`candidateVersion` equality alone does not prove provenance.
- **Weekly result annotations** (added by `ml_ensemble_a10b.evaluate_weekly_lock_in_events`): `candidateIdentityBinding`, `candidateIdentityEligibleForRelease`, `candidateIdentityStatus`, `candidateIdentityMatched`, `candidateIdentityMismatchFields`, `candidateIdentityBlockers`, `candidateIdentityFitRelation`, `candidateIdentityPriorFrozenFit`, `releaseEligible`. `releaseEligible` is true only for real evidence with full pass and eligible identity. For real evidence with a supplied non-eligible identity, `fullEvidencePass`, `verifiedProspectiveEvidence` and `activationAllowed` are forced false and `candidateIdentityReleaseBlocked=True`. These annotation keys are stripped from persisted metadata summaries and compact `gateReport`/calibration payloads.
- **Activation result fields (both evaluators):** `candidateIdentity`, `candidateIdentitySha256`, `weeklyCandidateIdentityBinding`, `weeklyCandidateIdentityMatched`, `weeklyCandidateIdentityStatus`, `weeklyCandidateIdentityEligibleForRelease`, `weeklyCandidateIdentityMismatchFields`, `weeklyCandidateIdentityBlockers`, `weeklyCandidateIdentityFitRelation`, `weeklyCandidateIdentityPriorFrozenFit`. `weekly_full` requires an eligible identity match; a full weekly pre-pass with non-eligible identity yields `activationStatus = "experimental_ineligible_weekly_candidate_identity"` and `activationAllowed=False`. Omitting `expected_candidate_identity` never grants eligibility (`missing_expected_identity`, `candidateIdentityMatched=None`, `identityEligibleForRelease=False`).
- **Trusted workflows:** `ml_ensemble_a10b.run_package_pipeline` derives the identity with `candidate_identity_from_a10b_artifacts` from the validated package component manifests, weight artifact, calibration artifact, scoring configuration, fit cutoff and fit ledger/manifest hashes; an explicitly supplied `expected_candidate_identity` must equal that derived identity or `ValueError` is raised. Legacy `ml_ensemble.run_package_pipeline` derives it with `candidate_identity_from_legacy_fit` from cohort component manifests, fit weights/fit hashes and the canonical calibration configuration mapping. Both pass it to the weekly evaluator, activation evaluator and `save_ensemble_metadata`.
- **Metadata persistence:** `save_ensemble_metadata`/`load_ensemble_metadata` accept `expected_candidate_identity=None`; persisted `candidateIdentity` is a compact reference (`compactReference`, `identityVersion`, `candidateIdentitySha256`, `candidateId`, `candidateVersion`, optional `pathModelVersion`) deterministically reconstructed from persisted weights/calibration/validation components/fit/cutoff/scoring fields, and any mismatch/tamper raises `ValueError`. Persisted weekly summaries are re-bound to the metadata identity; if any persisted weekly summary cannot be matched and the payload claims weekly/full/activation authority (`activationAllowed`, `savedWeeklyLockInGatePass`, `weeklyLockInFullEvidencePass`, or summary `fullEvidencePass`/`verifiedProspectiveEvidence`), save/load raises `ValueError` containing `weekly_candidate_identity_mismatch`. Non-authority diagnostic payloads are persisted with explicit `weeklyCandidateIdentityBinding`/`weeklyCandidateIdentityMatched`/`weeklyCandidateIdentityStatus`/`weeklyCandidateIdentityEligibleForRelease` fields and forced-inactive flags. Older metadata payloads without `candidateIdentity` remain readable unbound (`loaded.get("candidateIdentity") is None`), but loading them with an expected identity raises (`metadata payload lacks candidateIdentity required by the expected candidate identity`).
- **Compatibility/preservation:** comparator/path/scoring semantics are preserved (`pathModelVersion`, `scoringVersion`, `scoringWeights`, `scoringIdentitySha256` bound in identity; no comparator/scoring logic changed); existing weekly manifests without `candidateIdentity`/strong export binding resolve as before but report unresolved identity and never become identity-eligible; no schema migration was added and no database is written.

## 4. Verification commands and results

All commands were run from the track root `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-d04c-20261225-181422` with the pinned Python and `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.` using `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python`.

**New focused regression tests:**

```bash
... .venv/bin/python -m unittest fantasy_projections.test_d04c_weekly_candidate_identity -v
```

Result: `Ran 9 tests in 22.240s` — **OK** (9/9 passed).

**Closest existing modules (not the full suite):**

```bash
... .venv/bin/python -m unittest \
  fantasy_projections.test_c04_weekly_gate_binding \
  fantasy_projections.test_ml_ensemble_a10b \
  fantasy_projections.test_ml_ensemble_evidence \
  fantasy_projections.test_exact_weekly_probability
```

Result: `Ran 71 tests in 45.625s` — 70 passed, 1 environmental error (`test_exact_weekly_probability.ExactWeeklyProbabilityTest.test_openapi_and_docs_record_path_version_and_convention`: `FileNotFoundError: .../<track>/README.md`). The isolated baseline/track copy contains only the package source (no repository-root `README.md`), so this docs-convention test errors identically on the baseline copy and is unrelated to D04c.

```bash
... .venv/bin/python -m unittest \
  fantasy_projections.test_ml_ensemble \
  fantasy_projections.test_ml_release_gates_b05 \
  fantasy_projections.test_ml_ensemble_fit_ledger \
  fantasy_projections.test_ml_evidence_kind_c02
```

Result: `Ran 57 tests in 121.340s` — **OK** (57/57 passed). Coverage includes weekly reference-manifest binding (`test_c04_weekly_gate_binding`, 14 tests), A10b pipeline/metadata (`test_ml_ensemble_a10b`, 11 tests), legacy ensemble fit/gate/metadata (`test_ml_ensemble`, 18 tests), frozen release gates (`test_ml_release_gates_b05`, 17 tests), fit ledger (`test_ml_ensemble_fit_ledger`, 10 tests), evidence-kind disposition (`test_ml_evidence_kind_c02`, 12 tests), A10a package/evidence validation (`test_ml_ensemble_evidence`, 32 tests) and exact weekly probability (`test_exact_weekly_probability`, 14 tests).

**Static compile check:**

```bash
... .venv/bin/python -m py_compile \
  fantasy_projections/ml_candidate_identity.py \
  fantasy_projections/ml_ensemble.py \
  fantasy_projections/ml_ensemble_a10b.py \
  fantasy_projections/test_d04c_weekly_candidate_identity.py
```

Result: exit 0 (`PY_COMPILE_OK`).

**Defect probe (baseline vs track):** command in §1, run from the frozen baseline root and from the track root. Baseline outputs show the missing keyword/identity handoff (`expected_identity_kw_supported: false`, null pipeline identity/binding fields, weekly evaluation of a different-fit export `evaluated: true, passed: true` with no identity check); track outputs show the canonical digest, matched/mismatched classification and unchanged inactivity of structural fixtures (`fullEvidencePass: false`, `releaseEligible: false`). Probe script and scratch dirs were under `/tmp/opencode/d04c-*` and removed after verification.

**Focused patch generation and verification:**

```bash
python3 fantasy_projections/subagent_work/d-goal-tools/make_patch.py \
  fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-d-20261225-181422 \
  fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-d04c-20261225-181422 \
  implementation/goal-corrective-d04c-patch-20261226-125730.diff
# wrote implementation/goal-corrective-d04c-patch-20261226-125730.diff (193537 bytes); 4 changed files
sha256sum implementation/goal-corrective-d04c-patch-20261226-125730.diff
# 17f92fa7c4eaf9f5b7f681d172c041502d31dd5e3addd128dc74c15557450aba

cp -a <baseline> /tmp/opencode/d04c-applycheck
cd /tmp/opencode/d04c-applycheck
git apply --check <patch>   # APPLY_CHECK_OK (no output, exit 0)
git apply <patch>           # APPLIED
diff -r fantasy_projections <track>/fantasy_projections   # DIFF_R_IDENTICAL (no output, exit 0)
```

Patch manifest: `A fantasy_projections/ml_candidate_identity.py`, `M fantasy_projections/ml_ensemble.py`, `M fantasy_projections/ml_ensemble_a10b.py`, `A fantasy_projections/test_d04c_weekly_candidate_identity.py`.

## 5. Regression coverage

New tests in `fantasy_projections/test_d04c_weekly_candidate_identity.py` (all synthetic/contract-only; positive structural fixtures stay inactive):

1. **`test_candidate_identity_reference_shape_and_tamper`** — ordinary canonical identity shape/hash derivation; each semantic dimension (candidate id/version, weights, fit hash, cutoff, scoring version/weights, pipeline/arm) changes the digest; tampered digest/field/unknown field/missing digest/over-summing weights/missing component version rejected; compact metadata reference round-trips the digest.
2. **`test_weekly_export_binding_exact_match_stays_inactive`** — exact matching weekly manifest/export/rows: fresh resolution matched (`same_fit_exact_identity`), expected/resolved digests and source reported, no errors; `fullEvidencePass=False`, `verifiedProspectiveEvidence=False`, `activationAllowed=False`, `releaseEligible=False`, `diagnosticOnly=True` (positive structural fixture stays inactive). Omitting expected identity yields `missing_expected_identity`/`candidateIdentityMatched=None`/not eligible.
3. **`test_weekly_export_unbound_or_tampered_rejected`** — export/rows with no strong identity/hash binding → `weekly_export_not_bound_to_candidate_identity`; manifest candidate header tamper (`scoringWeights`) → `weekly_manifest_identity_scoringWeights_mismatch`; export hash tamper → `weekly_export_identity_weightsSha256_mismatch`; single-row fit-hash tamper → `weekly_export_row_identity_fitIdentitySha256_mismatch`; reference manifest lacking `candidateIdentity` cannot bind.
4. **`test_equal_labels_mismatched_identity_fields_ineligible`** — equal human-readable IDs (`cand-c04`/`v1`) with mismatched weights (`alternate_arm_ineligible`), fit hash (`different_fit_ineligible`), candidate version (`candidate_label_mismatch_ineligible`), scoring version and scoring weights (`scoring_mismatch_ineligible` with fixtures scored under the resolved scoring config), alternate pipeline/arm (`alternate_arm_ineligible`), and genuine prior frozen fit (earlier timestamp cutoff + fit hash → `prior_frozen_fit_ineligible`, `priorFrozenFit=True`); every mismatch lists the expected fields, keeps `releaseEligible=False` and `activationAllowed=False`; exact matching identity is structurally eligible but inactive.
5. **`test_fresh_resolver_identity_ignores_caller_labels_and_digest`** — caller labels/digests injected into the summary or its binding cannot override fresh re-resolution of the embedded manifest; D04b validator seam: `resolvedCandidateIdentity` returned by `validate_weekly_gate_summary` is authoritative (mismatch blocks even with matching summary; match succeeds even with other summary labels); validator identity with mismatched `resolvedCandidateIdentitySha256` is rejected (`weekly_validator_identity_invalid`); tampered `manifestCanonicalSha256` fails re-resolution (`weekly_summary_manifest_digest_mismatch`).
6. **`test_activation_evaluators_diagnostic_identity_fields`** — both `evaluate_activation_candidate` and `evaluate_candidate_a10b` accept `expected_candidate_identity`, return `candidateIdentity`/digest and binding fields for matched and mismatched weekly results, never allow activation on synthetic evidence (`activationAllowed=False`, `savedWeeklyLockInGatePass=False`), and treat omitted expected identity as ineligible (`missing_expected_identity`, `candidateIdentityMatched=None`).
7. **`test_activation_evaluators_block_real_weekly_identity_mismatch`** — real-evidence branch (mock-patched validator seam returning real full pass for a prior frozen fit identity + test-only source verifier): both evaluators emit `activationStatus="experimental_ineligible_weekly_candidate_identity"`, `activationAllowed=False`, `savedWeeklyLockInGatePass=False`, mismatch fields include `fitInformationCutoff`, relation `prior_frozen_fit_ineligible`, `priorFrozenFit=True`, reason mentions ineligibility.
8. **`test_pipelines_derive_identity_and_bind_weekly_evidence`** — legacy `run_package_pipeline` derives a deterministic identity, passes it to weekly evaluation/activation/metadata; timestamped weekly evidence for a same-day different fit hash is classified mismatch and ineligible (legacy date-only cutoff note in §6); `run_package_pipeline` metadata reloads with `expected_candidate_identity` and shows the mismatch binding. A10b `run_package_pipeline` derives a deterministic identity and binds matching weekly evidence (`matched`, `EligibleForRelease=True`, still `activationAllowed=False`, `savedWeeklyLockInGatePass=False`) and mismatched evidence (`mismatch`, ineligible), with metadata output reloaded against the expected identity for both.
9. **`test_metadata_identity_persistence_tamper_and_legacy_artifact`** — load with exact expected identity returns canonical identity; load with a different canonical identity rejects (`disagrees with expected candidate identity`); malformed expected identity rejects (`identityVersion`); save with mismatched expected identity rejects; save with persisted mismatched weekly summary plus weekly authority claim (`savedWeeklyLockInGatePass=True`) rejects with `weekly_candidate_identity_mismatch`; non-authority diagnostic metadata saves with explicit mismatch binding and forced-inactive flags and reloads consistently; older artifact without `candidateIdentity` remains readable unbound but expected-identity load rejects (`lacks candidateIdentity required`); tampered compact digest rejects with `metadata_candidate_identity_sha_mismatch`; tampered fit identity in weights rejects with `candidate identity` inconsistency.

## 6. Limitations, handoff and merge instructions

**Dependencies on other assignments.**
- **D04b (weekly verification/evaluator, `weekly_gate.py`) — primary dependency.** D04c consumes D04b's fresh resolver identity from `weekly_gate.validate_weekly_gate_summary` (`resolvedCandidateIdentity` + `resolvedCandidateIdentitySha256`, or `freshCandidateIdentity`/`resolvedWeeklyCandidateIdentity`) via `_extract_validator_identity`. When D04b's keys are absent (as in this isolated track) D04c independently re-resolves the summary's embedded canonical `referenceManifest` read-only and verifies manifest/export/row bindings, so the patch is standalone and applies cleanly without D04b. On integration, prefer D04b's fresh identity (validator seam); ensure `validate_weekly_gate_summary` does not raise on diagnostic/synthetic summaries and returns `{"valid": True, ...}` plus the fresh identity keys for resolved summaries.
- **D04a (numeric normalization) — none required**; D04c does not parse metric numerics. D04c's weekly annotations must be stripped/ignored by D04b's summary hashing/metric recomputation; `strip_weekly_identity_annotations` is provided and used in metadata persistence. If D04b hashes/validates the full weekly result dict, annotation keys added by `evaluate_weekly_lock_in_events` must be excluded or ignored there (`WEEKLY_IDENTITY_ANNOTATION_KEYS`).
- **D06 (metadata save/load authority) — shared interface.** D06 owns ensemble metadata save/load authority/independent verification; D04c adds `expected_candidate_identity` parameters, compact `candidateIdentity`, and weekly-summary identity validation (`_weekly_metadata_authority_claims`, `_validate_weekly_candidate_identity_payload`, `_resolve_metadata_candidate_identity`) in `ml_ensemble.py`. Merge D06's authority rules after/reconciled with these helpers so stored `authoritativeEligible`/`sourceIdentityVerified`/`realEvidenceBound` flags are never promoted on failed independent checks, and identity reconstruction failures remain rejections. `ml_candidate_identity.candidate_identity_from_metadata_payload` / `normalize_candidate_identity` are reusable by D06.
- **D02/D01 and other `ml_ensemble*.py` assignments:** only additive fields/kwargs are introduced; no existing keyword semantics changed.

**Shared-file collisions and recommended order.**
- `fantasy_projections/ml_candidate_identity.py` — new file owned by D04c; collision-free unless another assignment creates the same path.
- `fantasy_projections/ml_ensemble_a10b.py` — hunks at: `_annotate_weekly_candidate_identity` + `evaluate_weekly_lock_in_events` (~2919–3165, signature/annotation hooks at reference-manifest, raw-event and legacy return paths); `evaluate_candidate_a10b` (~3746, signature, weekly binding/gating ~3955–4005, status branch ~4095–4110, result fields ~4209–4218); `run_package_pipeline` (~4601, kwargs, identity derivation ~5001–5045, weekly/activation calls ~5055–5088, compact activation keys ~5116–5136, metadata payload ~5215–5224, save call ~5233–5241, return fields ~5275–5285). Potential collisions: D04b weekly consumer edits inside `evaluate_weekly_lock_in_events`/`evaluate_candidate_a10b`; D06 metadata authority in `run_package_pipeline` metadata payload; any other assignment editing `weeklyLockIn` keys in `compact_activation` (note: keep the forbidden-draw-key check intact).
- `fantasy_projections/ml_ensemble.py` — hunks at: `evaluate_activation_candidate` (~5137, signature, weekly binding/gating ~5319–5346, status branch ~5385–5398, result fields ~5483–5492); module wrapper (~5591 strike annotations); metadata helpers + `save_ensemble_metadata`/`load_ensemble_metadata` (~5694–6225); legacy `run_package_pipeline` (~7037, kwargs ~7045, identity derivation ~7260–7345, weekly/activation calls ~7357–7373, payload ~7442–7448, save call ~7454–7460, return fields ~7480–7490, compact summary ~7541–7560). Collisions likely with D06 (metadata save/load/weekly validation) and any other D assignment touching `evaluate_activation_candidate` result/status ordering. Apply D04c hunks at function level after comparing each diff with baseline; do not copy whole track directories.
- `fantasy_projections/weekly_gate.py` — **not edited by D04c**; D04b owns it. D04c reads `WEEKLY_GATE_CONTRACT_VERSION`, `WEEKLY_REFERENCE_MANIFEST_VERSION`, `resolve_reference_manifest`, `validate_weekly_gate_summary`, `sha256_canonical`.
- **Recommended integration order:** D04b → D04c → D06 (or D06 then D04c with function-level reconciliation in `ml_ensemble.py` metadata helpers) → remaining `ml_ensemble*.py` assignments. After each merge rerun D04c tests plus `test_c04_weekly_gate_binding`, `test_ml_ensemble_a10b`, `test_ml_ensemble`, `test_ml_release_gates_b05`, `test_ml_ensemble_fit_ledger`, `test_ml_evidence_kind_c02`.

**Coordinator checks.**
- Run full suite (per brief) plus the focused D04c module; verify the only pre-existing isolated-copy error is the missing root `README.md` docs test.
- Confirm D04b's `validate_weekly_gate_summary` return still lets D04c extract fresh identity keys and that weekly annotations do not leak into persisted metadata/summary hashes (`strip_weekly_identity_annotations`).
- Confirm no candidate is activated (`activationAllowed` stays false for all synthetic/contract fixtures and existing model default `quarter-role-closing-6` unchanged) and no schema migration is required.
- Verify D06 reconciliation: metadata save/load with `expected_candidate_identity`, old artifacts without `candidateIdentity`, tampered digests/weights, and mismatched weekly authority claims behave as in §3/§5.

**Portable reproduction command** (from integrated source root, pinned Python/PYTHONPATH):

```bash
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. <pinned-python> -m unittest \
  fantasy_projections.test_d04c_weekly_candidate_identity -v
```

Expect 9 tests OK; structural positive fixtures report `candidateIdentityMatched=True`/`identityStatus="matched"` with `activationAllowed=False`/`fullEvidencePass=False`/`releaseEligible=False`. For the inline contract probe, run a synthetic weekly manifest whose export carries a canonical identity for a different fit: expect `candidateIdentityStatus="mismatch"`, `identityEligibleForRelease=False`, `releaseEligible=False`; mismatched equal-label identity fields list `weights`/`weightsSha256`/`fitIdentitySha256`/`candidateVersion`/`scoringVersion`/`scoringWeights`/`scoringIdentitySha256` etc.; prior-fit cutoff mismatch reports `prior_frozen_fit_ineligible`.

**Limitations / unresolved.**
- Synthetic/contract-only verification: no genuine real-evidence weekly pass, real source verification, holdout outcome or model activation was exercised; D04c guarantees structural binding and ineligibility, not predictive performance. Positive structural fixtures remain inactive (`activationAllowed=False`, `fullEvidencePass=False`, `releaseEligible=False`).
- Legacy ensemble fit cutoffs are date-only inclusive values (`fitInformationCutoff = "YYYY-MM-DD"`) while canonical weekly reference manifests require timezone-qualified timestamps (`weekly_gate` rejects date-only candidate cutoffs as `candidate_missing_or_invalid_fit_cutoff`). Under exact identity comparison a legacy date-only fit cutoff does not equal a timestamped weekly manifest cutoff (tested as `mismatch`/ineligible, never silently relaxed); A10b fits use timestamp fit cutoffs and bind normally. If a future workflow needs legacy date-only candidates to match weekly evidence, an explicit canonical cutoff-alignment policy is required.
- Weekly export provenance proof trusts declared export/manifest identity fields, declared export hash and strong identity/hash binding fields checked against the canonical identity; it does not independently refit or re-derive forecast draws from component fit artifacts (D04b/C04 canonical resolution handles row/draw evidence for real manifests).
- Older artifacts without `candidateIdentity` remain readable as unbound diagnostic metadata (identity `None`), but expected-identity loads reject them and persisted non-matching weekly authority claims raise on save/load by design.
- The isolated track copy has no repository-root `README.md`, so `test_exact_weekly_probability.test_openapi_and_docs_record_path_version_and_convention` fails with `FileNotFoundError` in both baseline and track copies; it was not modified.

Only this report and the focused patch were written in main `implementation/`; no main source, plan, DB, backup, frozen baseline or other-track edits were made. Temporary scratch paths `/tmp/opencode/d04c-*` (including the fresh apply-check copy) were removed after verification.
