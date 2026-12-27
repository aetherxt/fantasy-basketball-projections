# D06 — Independently verify source identity when saving and loading ensemble metadata

- **Assignment:** D06 ([dispatch brief](goal-corrective-d-dispatch-brief-20261225-181422.md), [roadmap](../plan/next-model-improvements.md#d06--independently-verify-source-identity-when-saving-and-loading-ensemble-metadata), [pre-fix release/replay audit](audit-pre-fix-release-replay-20261225-044641.md)).
- **Status:** implementation complete in isolated track; no main source/plan edits; no candidate activation.
- **Baseline:** run stamp `20261225-181422`; `fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-d-20261225-181422`; source tree SHA-256 `06697e766a6374be93e3655c5ffb99e4ddad8584ca7fd5cb6f9cc7c8a43f36dd`; plan SHA-256 `6cc08c85175fe881e3dec80a80f9b50f1386d06a0ad0868242137db95885d178`; main DB SHA-256 `f548e75e8bcf843764383670bcb01f878059915d5e4576bc40f0d13901cf01b3` and backup SHA-256 `0b3f8b7a8205bc03312904da81fcfafc675606450a8d447ca5ff39330f621987` (both unchanged after run).
- **Track:** `fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-d06-20261225-181422`.
- **Focused patch:** `implementation/goal-corrective-d06-patch-20261226-010431.diff` (SHA-256 `4009b31163cb1a44faace5fa0ea9e763929cb1e347fa857a68dd8c12c97281d5`; 3 changed files, 81,749 bytes, 1,634 diff lines).

## 1. Scope and defect fixed

Before D06, `save_ensemble_metadata` accepted a persisted `evidenceDisposition.authoritativeEligible/sourceIdentityVerified` pair as proof of real authority even when `mek.inspect_evidence` found no independent verifier (`sourceVerification.verified=false`, blocker `independently_verified_source_identity_required`). It also promoted those persisted flags into the saved disposition (`ml_ensemble.py` lines ~5704–5712 and ~5718–5732 in the baseline). `load_ensemble_metadata` had the same two-flag shortcut (~5922–5928), and neither entry point accepted a source verifier or bound the exact schema/cases/fit/export source identity. `ml_ensemble_a10b.run_package_pipeline` did not pass its `source_verifier` through to metadata persistence.

Observed before (baseline) via the public save/load two-flag probe:

```text
PUBLIC_SAVE_LOAD: OK {"authoritativeEligible": true, "blockerCodes": ["independently_verified_source_identity_required"], "realEvidenceBound": true, "sourceIdentityVerified": true, "sourceVerificationVerified": false}
LEGACY_LOAD_REQUIRE_AUTH: OK {"evidenceDisposition": {"authoritativeEligible": true, "realEvidenceBound": null, "sourceIdentityVerified": true}, "topLevel": {"authoritativeEligible": null, "realEvidenceBound": null, "sourceIdentityVerified": null}}
```

Expected/after: the two-flag self-assertion is rejected on save, an old hash-valid unbound artifact claiming authority is rejected on load with `independently_verified_source_identity_required`, stored verification flags are never promoted, and real authority requires a current independent `source_verifier` result over the exact schema/cases/fit/export binding.

Observed after (track):

```text
PUBLIC_SAVE_LOAD: REJECTED independently_verified_source_identity_required: real metadata requires independently verified frozen source identity
LEGACY_LOAD_REQUIRE_AUTH: REJECTED independently_verified_source_identity_required: old unbound ensemble metadata lacks an independently verifiable source identity binding
```

Reproduction command (run from the baseline and track roots with pinned Python; full script is also reproduced inline in §6):

```bash
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. \
/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python \
/tmp/opencode/d06-probe/repro_final.py
```

Implemented:

- `ml_ensemble.py` now builds a canonical source identity binding with four sections — `schema` (metadata/ensemble/gate/split/input versions, scoring version/weights/hash, component IDs, league, evidence kind, validation mode), `cases` (canonical join identity/manifest hashes, case-manifest version/hash/count/membership/cases hashes, split-manifest version/hash/canonical hash/predeclaration/gate fields), `fit` (training/fit cutoff, consumer fit-manifest hash, outcome IDs hash/count/date range, weights and calibration fit-manifest/ledger/input-digest/artifact hashes, component summary hash, baseline/component IDs), and `export` (input source, artifact and producer source versions, pipeline version, candidate ID/version, feature/scoring version), plus `contractVersion`, `scope`, `candidateId`, `candidateVersion`, and `bindingSha256`.
- `save_ensemble_metadata(..., source_verifier=None, validation_mode=None, expected_source_identity=None)` requires a current independent verifier result for real metadata, never consults or promotes persisted authority flags, persists a consistent `evidenceDisposition`, `authoritativeEligible`, `realEvidenceBound`, `sourceIdentityVerified`, `blockerCodes` and `markers`, and embeds the full `sourceIdentity` for real artifacts (compact section-digest record for diagnostic artifacts to preserve the existing compactness bound).
- `load_ensemble_metadata(..., source_verifier=None, expected_source_identity=None)` re-verifies the artifact hash manifest, re-checks fit/case internal hashes, recomputes the source identity and compares it to the persisted record, passes the full binding to the independent verifier, enforces current verification for authoritative access, rejects old unbound authority claims, downgrades non-authority old real diagnostics explicitly to `unverified_real_claim`, normalizes returned verification flags/blockers to the current check, and retains readability of completed synthetic/contract-fixture diagnostics.
- The verifier wrapper requires returned `scope`/`bindingSha256`/candidate/scoring/training-cutoff/component values (when supplied) to match the metadata binding, so a verifier for another candidate/scope cannot qualify this artifact; `expected_source_identity` supports exact digest or subset-map scope checks for D04c coordination.
- `ml_ensemble_a10b.run_package_pipeline` passes its `source_verifier` and `validation_mode` through to `save_ensemble_metadata`, carrying the same verification path from the retained package/fit ledgers into metadata persistence.
- The `ensemble-validate-metadata` CLI output now reports `authoritativeEligible`, `realEvidenceBound`, `sourceIdentityVerified`, `sourceIdentityBindingSha256` and `blockerCodes` in addition to existing fields.

## 2. Changed files

| Path | Change |
| --- | --- |
| `fantasy_projections/ml_ensemble.py` | Add `METADATA_SOURCE_IDENTITY_VERSION`/`SCOPE`/`CANDIDATE_ID`; source-identity build/compact/consistency/verifier-scope helpers; rewrite save/load metadata authority without stored-flag promotion, with `source_verifier`/`validation_mode`/`expected_source_identity`; add CLI diagnostic fields. |
| `fantasy_projections/ml_ensemble_a10b.py` | A10b producer handoff: pass `source_verifier` and `validation_mode` to `save_ensemble_metadata` at `metadata_output`. |
| `fantasy_projections/test_d06_metadata_source_identity.py` | New focused 7-test synthetic/contract-only regression module covering the D06 checklist. |

No database schema, migration, fixture, `openapi.json`, plan, main source, baseline or other-track files were changed.

## 3. Implementation contract

- **Constants:** `METADATA_SOURCE_IDENTITY_VERSION = "ensemble-metadata-source-identity-1"`, `METADATA_SOURCE_IDENTITY_SCOPE = "ensemble_metadata"`, `METADATA_CANDIDATE_ID = "part2-task8_distribution_ensemble"`, candidate version `ENSEMBLE_VERSION`.
- **Persisted `payload["sourceIdentity"]`:**
  - Real metadata: full binding object with `contractVersion`, `scope`, `candidateId`, `candidateVersion`, `schema`, `cases`, `fit`, `export`, and `bindingSha256 = canonical_sha256(binding without bindingSha256)`. Section digests are derivable with `ml_replay.canonical_sha256`.
  - Diagnostic metadata: compact fields `contractVersion`, `scope`, `candidateId`, `candidateVersion`, `schemaSha256`, `casesSha256`, `fitSha256`, `exportSha256`, `bindingSha256` (saved payload stays under the existing compactness guard; load accepts and validates either full or compact form and returns the full recomputed binding in `loaded["sourceIdentity"]`).
- **Verifier interface:** `source_verifier(binding, context=...)` (also supports one-argument callables via the existing C02 convention). The binding keeps all C02-scanned fields (`declaredEvidenceKind`, `requestedEvidenceKind`, `markers`, `sourceIdentities`, `sourceVersions`, `manifestIdentities`, `provenanceBindingPresent`) and adds `scope`/`verificationScope = "ensemble_metadata"`, `artifactKind = "ensemble_metadata"`, `candidateId`, `candidateVersion`, `sourceIdentity`/`metadataSourceIdentity` (full object), `sourceIdentitySha256`/`bindingSha256`, `scoringVersion`, `scoringWeightsSha256`, `componentIds`, `trainingCutoff`. Contexts are `"ensemble metadata save"` and `"ensemble metadata load"`.
- **Return semantics:** verifier must return a mapping (or bool) with `verified: true`. Optional echoed `scope`/`verificationScope`, `bindingSha256`/`sourceIdentitySha256`, `candidateId`, `candidateVersion`, `scoringVersion`, `scoringWeightsSha256`, `componentIds`, `trainingCutoff`, or nested `sourceIdentity.bindingSha256/scope` must match or the result becomes `verified: false` with error code `source_identity_verification_conflict`. Exceptions/non-callables fail closed with `source_identity_verifier_error`. Missing verifier yields `independently_verified_source_identity_required`.
- **Save rules:** real evidence (`evidence_kind` or payload `evidenceKind` normalizes to `real`) in production requires current `meta_disposition["authoritativeEligible"]` and `sourceIdentityVerified` from `mek.inspect_evidence`; fixture/diagnostic markers always conflict (`synthetic_real_evidence_conflict`) and a verifier cannot clear them; `payload_structural`/`contract_fixture` real saves reject for authority; placeholder cutoffs and forged weekly summaries preserve existing rejection precedence. Non-real/fixture metadata remains non-authoritative with `sourceIdentityVerified=false`, `authoritativeEligible=false`, `realEvidenceBound=false`, `activationAllowed=false`. `authoritativeEligible`/`sourceIdentityVerified`/`realEvidenceBound` stored in an incoming payload are overwritten from the current disposition.
- **Load rules:** `mr.load_artifact` hash/manifest checks run first, then weekly metadata validation, then source-identity validation. A present `sourceIdentity` must match its content digest, contract version/scope, and the recomputed schema/cases/fit/export identity; fit ledgers, weight/calibration artifact links, case-count/split-manifest summary links, duplicate identity/validation identity, payload/manifest fitManifest/scoring/cutoff links are checked without trusting stored authority flags. Missing `sourceIdentity` is an old unbound artifact: authority-claiming or `require_authoritative=True` access raises `independently_verified_source_identity_required`; non-authority real old artifacts are returned as an explicit `unverified_real_claim` diagnostic downgrade; non-real fixture diagnostics stay readable. Real artifacts with current verifier success return normalized `real` authoritative flags; failed verification without authority claim normalizes to diagnostic with false flags/blockers; `require_authoritative=True` on any non-real/non-authoritative artifact rejects.
- **Other metadata fields:** `loaded` now also returns `sourceIdentity`, `sourceIdentityVerified`, `authoritativeEligible`, `realEvidenceBound`, and `evidenceDisposition` alongside the existing `manifest`/`payload`/`arrays`. Existing weight/calibration/gate-policy version, placeholder, raw-draw, weekly-validation and origin/cutoff checks are preserved.
- **No schema/migration added.**

## 4. Verification commands and results

All commands used pinned Python `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python` with `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.`.

- Static compile of changed/new files:
  `python -m py_compile fantasy_projections/ml_ensemble.py fantasy_projections/ml_ensemble_a10b.py fantasy_projections/test_d06_metadata_source_identity.py` → `PY_COMPILE_OK`.
- New focused regression module (track):
  `python -m unittest fantasy_projections.test_d06_metadata_source_identity -v` → **7 tests, 7 pass, OK** (13.3 s).
- Closest existing modules (track; final code):
  `python -m unittest fantasy_projections.test_ml_ensemble fantasy_projections.test_ml_ensemble_evidence fantasy_projections.test_ml_ensemble_a10b fantasy_projections.test_ml_ensemble_fit_ledger fantasy_projections.test_ml_evidence_kind_c02 fantasy_projections.test_ml_release_gates_b05 fantasy_projections.test_c04_weekly_gate_binding` → **114 tests, 114 pass, OK** (302.0 s). These cover ensemble metadata/CLI, C02 evidence isolation, B05 release gates, A10b pipeline/ledger and C04 weekly metadata consumers.
- Patch apply verification on fresh baseline copy under `/tmp/opencode/d06-applycheck`:
  `git apply --check implementation/goal-corrective-d06-patch-20261226-010431.diff` → no output, exit 0 (`GIT_APPLY_CHECK_OK`); `git apply ...` → `GIT_APPLY_OK`; `diff -r --exclude=__pycache__ --exclude='*.pyc' /tmp/opencode/d06-applycheck <track>` → `DIFF_MATCH_OK`; new regression module run from the patched copy → **7 tests, 7 pass, OK**.
- Integrity checks: main DB SHA-256 remained `f548e75e8bcf843764383670bcb01f878059915d5e4576bc40f0d13901cf01b3`; backup SHA-256 remained `0b3f8b7a8205bc03312904da81fcfafc675606450a8d447ca5ff39330f621987`; main `fantasy_projections/ml_ensemble.py` and `ml_ensemble_a10b.py` still match the baseline manifest hashes and main has no `test_d06_metadata_source_identity.py`.
- Cleanup: `/tmp/opencode/d06-*` scratch/probe/applycheck directories and track `__pycache__` removed; baseline data symlink untouched.

## 5. Regression coverage

Mapped to the assignment checklist:

- **Two-flag self-assertion via public save/load with `require_authoritative=True`:** public save rejects the self-asserted payload; a hash-valid legacy/raw artifact with the same two-flag disposition rejects on load with `require_authoritative=True` and on default load.
- **Saved artifact without any verifier at reload:** positively saved real metadata rejects with no verifier on both default and authoritative loads; refusal and verifier-exception paths fail closed with the verifier error / `source_identity_verifier_error`.
- **Tampered case/fit/export source:** re-hashed payload tampers in `validation.caseManifest`, `weights.fitLedger`, weight `fitLedgerSha256` link, `source` export identity, `sourceIdentity.schema`, and `sourceIdentity.bindingSha256` all reject with `source_identity_verification_conflict` on authoritative and diagnostic loads; fit ledger/content/artifact/input-digest and case/split-manifest internal link checks are also enforced.
- **Fixtures marked real:** `contractFixtureOnly` payload marker, fixture provenance source and legacy fixture-marked real artifact all reject with `synthetic_real_evidence_conflict` even when a verifier returns `verified=true`.
- **Wrong verifier scope:** returned wrong scope, wrong binding digest, wrong candidate-scope refusal, load with wrong-scope verifier, and mismatched `expected_source_identity` all reject; verifier result scope/candidate/binding echoes must match.
- **Independently validated positive fixture:** scrubbed C02 contract real-shaped package with an independent retained-source verifier (checking schema/cases/fit/export identity, scoring weights/component IDs, case/manifest/split hashes, fit cutoff, weights/calibration fit manifest and ledger hashes, source/source versions) saves and reloads authoritatively with consistent flags/blockers; reload without verifier rejects.
- **Diagnostic readability / old unbound artifacts:** synthetic diagnostic save/load and CLI validation remain readable with false authority fields and a valid binding digest; old unbound non-authority real metadata loads only as an explicit `unverified_real_claim` diagnostic downgrade and rejects `require_authoritative=True`; re-saving after clearing stored flags does not preserve stale verification (no verifier rejects; current verifier recomputes consistent positive flags).
- **A10b producer handoff:** `run_package_pipeline(..., metadata_output=..., source_verifier=...)` forwards the same verifier object and `validation_mode` to `save_ensemble_metadata`, writes a valid full-binding source identity for real metadata / compact record for synthetic diagnostics, and the saved artifact round-trips through `load_ensemble_metadata`.

## 6. Limitations, handoff and merge instructions

- **Dependencies / integration order:** D06 implements the C02 `source_verifier(binding, context=...)` convention and expects D02's source-authority conventions (share before final D06 integration per roadmap merge step 2). D04b owns canonical weekly evaluation; D04c owns weekly-to-activation candidate identity and shared metadata persistence/legacy activation path — finalize D04c at the ensemble handoff **after D06** (roadmap merge step 3). No other D assignment's code is assumed present in this track.
- **Shared-file collision points:**
  - `ml_ensemble.py`: new constants near the top; new helpers immediately before `save_ensemble_metadata`; rewritten `save_ensemble_metadata`/`load_ensemble_metadata` signatures/authority logic; CLI `ensemble-validate-metadata` output additions. D04c should apply its metadata-persistence/candidate-identity edits after D06, pass its expected candidate identity as `expected_source_identity` (subset-map supported) and keep `source_verifier` forwarding; do not reintroduce persisted-flag promotion or overwrite `sourceIdentity`/authority normalization. D04c legacy activation/wrapper hunks outside these functions do not overlap our helper block, except any edit to the legacy pipeline's `save_ensemble_metadata` call at ~line 7761 (left unchanged by D06).
  - `ml_ensemble_a10b.py`: single changed call in `run_package_pipeline`'s `metadata_output` block plus D04c's weekly handoff/identity hunks elsewhere in the same file; reconcile both at `metadata_payload` construction/tests. D04c should ensure any pending-weekly diagnostic metadata does not conflict with real markers (see limitation below).
  - `ml_ensemble_evidence.py` untouched; shared disposition/blocker vocabulary remains C02-owned. D02 changes in `ml_features.py` do not collide.
- **Coordinator checks after merge:** rerun D06 module plus `test_ml_ensemble`, `test_ml_ensemble_evidence`, `test_ml_ensemble_a10b`, `test_ml_ensemble_fit_ledger`, `test_ml_evidence_kind_c02`, `test_ml_release_gates_b05`, `test_c04_weekly_gate_binding`; rerun D04a–D04c metadata reload/mismatched-fit checks; verify metadata consumers/reload tests after D04c; confirm main DB/backup hashes and no candidate activation. No fixture checksum/manifest change was made by D06 (no fixture files changed).
- **Limitations / missing real-data verification:** all tests use synthetic/contract fixtures and test-only independent verifiers; no real authoritative ensemble package or retained production fit ledger was verified and no candidate was fitted or activated. `run_package_pipeline` in production real mode can still reject saving metadata while a pending weekly Lock-In result contains nested `diagnosticOnly`/`notRealEvidence` markers (pre-existing whole-payload fixture-marker scan; D06 did not weaken marker detection). Our positive A10b fixture strips those pending weekly blocks to isolate source identity; D04b/D04c must reconcile weekly real/pending metadata before a genuine real metadata save. The requested `--artifact` CLI validation has no verifier injection flag, so authoritative real metadata validation requires the Python/service API with `source_verifier` (CLI still reads diagnostics and explicitly rejects authority-claiming real artifacts as unverified).
- **Portable reproduction command (inline, no scratch file required):** run from baseline or track root with the pinned Python env prefix above:

```bash
python - <<'PY'
import json, tempfile
from pathlib import Path
from fantasy_projections import ml_ensemble as me
from fantasy_projections import ml_replay as mr

weights = {"pts": 1.0, "reb": 1.0, "ast": 1.0, "stl": 1.0, "blk": 1.0, "to": -1.0}
payload = {"evidenceKind": "real", "activationAllowed": False,
           "evidenceDisposition": {"authoritativeEligible": True,
                                   "sourceIdentityVerified": True}}
with tempfile.TemporaryDirectory() as tmp:
    try:
        me.save_ensemble_metadata(
            Path(tmp) / "meta", payload, scoring_version="league-scoring-1",
            scoring_weights=weights, component_ids=["baseline"],
            training_cutoff="2026-04-30", evidence_kind="real",
            created_utc="2026-12-20T00:00:00Z")
        p = me.load_ensemble_metadata(Path(tmp) / "meta",
                                      require_authoritative=True)["payload"]
        print("PUBLIC_SAVE_LOAD: OK", p["authoritativeEligible"],
              p["realEvidenceBound"], p.get("blockerCodes"))
    except ValueError as error:
        print("PUBLIC_SAVE_LOAD: REJECTED", error)
PY
```

Baseline prints `PUBLIC_SAVE_LOAD: OK True True ['independently_verified_source_identity_required']`; track prints `PUBLIC_SAVE_LOAD: REJECTED independently_verified_source_identity_required: real metadata requires independently verified frozen source identity`.

Only the report and patch were written in main `implementation/`; no main source, plan, DB, baseline or other-track edits were made.
