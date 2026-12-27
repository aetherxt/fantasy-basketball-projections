# C03 — Establish independent external source verification for Lock-In records

**Assignment:** C03 (second post-merge corrective audit, original B06 finding)  
**Track:** `fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-c03-20261223-180348`  
**Baseline (read-only):** `fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-c-20261223-180348`  
**Report timestamp:** `2026-12-23T20:43:27Z` (`20261223-204327` UTC)  
**Status:** implementation complete and fixture-verified on temporary/restored DB copies. Real independent external source evidence remains unavailable (`INDEPENDENT_SOURCE_UNAVAILABLE`); no candidate activated; main/plan/shared existing files untouched; no main merge performed by this subagent.

## Scope

C03 fixes the audit finding that a caller-created inline `sleeper_official_export` object was treated as independently verified external provenance, upgrading a decision to `independently_verified_contemporaneous` and `authoritativeProspectiveEligible=true`. The implementation separates structural export/artifact validation from independent verification provenance, adds a structured verifier interface and configured capture-registry adapter, maintains distinct claim/provider/observation/import/verification timestamps, persists structural/independent verification status and capture proof, adds a conservative append-only migration with exact legacy declaration/classification audit, updates prospective sampling to reload canonical linked records without trusting stored summary booleans, and publishes contract/fixtures/handoff for C04/C05.

Preserved constraints verified by the full suite: strict Lock-In `FPTS > scoreToBeat`, official Doubtful/Out zero, bonus scoring, refresh-on-request, pruning off by default, raw play-by-play temporary-only, no auto-fit, inactive candidates, no default/model/scoring changes, no activation, ordinary local decision recording unchanged.

## Baseline hashes

- Baseline source manifest `MANIFEST.sha256` sha256: `0d295938a104956e41ee19c0c7dc0aa06992875be6cfeb6d9cd0e7118bc28f05`
- Baseline `BASELINE.json` sha256: `879c156bfafc122edc8ee0c9784ab0034d8c2c4bebced3009f99bb2388193522` (from shared manifest; rehashed in C03 manifest)
- Baseline DB `data/player-projections.sqlite3` sha256: `0b3f8b7a8205bc03312904da81fcfafc675606450a8d447ca5ff39330f621987` (unchanged before/after C03 work)
- Key baseline source hashes: `lock_in.py bdd02d175df1530a381a440ede0ca7ba8d38a5ce7e33a706b66b7654fe3badf1`, `lock_in_migrations.py 7d6a2eacaa2f9f5db14c316c27f3c796a947f6ae964bdb8762c0a6fdf10095d7`, `prospective_sample.py 1eafb5f76b694b44fec55ffa539a71e070ea58e7dc3abdb82dcd9f64931bc045`, `__main__.py 8e3a714fd83fa6cb8bb4e3150ebb250502237d14981a5b089fe75e2ff508a71b`, `openapi.json 7fcff71eda154e383029dcab36f47e7e0a74245d0642b58f9e3f55dd51baf5ba`

## Reproduction before/after

Exact audit reproduction on temporary DB using `test_lock_in_evidence.standard_snapshot` and `verified_evidence_payload(sourceEvidenceId='fabricated-inline-export', detail=None)`, import at `2026-12-20T12:05:00+00:00`, record at `2026-12-20T12:10:00+00:00` with `evidence_id`.

**Baseline (reproduced before edits):**

```json
{
  "authoritativeProspectiveEligible": true,
  "evidenceClass": "independently_verified_contemporaneous",
  "importedBlockers": [],
  "importedMethod": "sleeper_decision_export_adapter",
  "importedStatus": "independently_verified",
  "importedVerified": true,
  "prospectiveBlockers": []
}
```

**Track after C03:**

```json
{
  "authoritativeProspectiveEligible": false,
  "evidenceClass": "retrospective_local",
  "importedBlockers": [
    "UNVERIFIED_INLINE_EXPORT",
    "PROVIDER_TIMESTAMP_UNVERIFIED",
    "INDEPENDENT_SOURCE_UNAVAILABLE"
  ],
  "importedMethod": "inline_export_structural_only",
  "importedStatus": "self_reported_unverified",
  "importedVerified": false,
  "prospectiveBlockers": [
    "NOT_CONTEMPORANEOUS",
    "RECORDED_AT_OR_AFTER_RELEVANT_CUTOFF"
  ]
}
```

A truthful pre-tip local record remains `contemporaneous_local` and `prospectiveEligible=true` (local/retrospective evidence), but never `authoritativeVerified`/`authoritativeProspectiveEligible` from a fabricated inline export. The same payload written under a caller-chosen root with matching digest remains structurally valid/self-reported with `CALLER_CHOSEN_ARTIFACT_ROOT_ONLY` + `INDEPENDENT_SOURCE_UNAVAILABLE`; no authority.

## Changed files, functions, schema, migrations, API/CLI

### Code slice

- `fantasy_projections/lock_in.py`
  - Versions bumped: `EVIDENCE_VERSION=lock-in-decision-evidence-3`, `EVIDENCE_RECORD_VERSION=lock-in-evidence-record-3`, `EVIDENCE_VERIFICATION_VERSION=lock-in-evidence-verification-3`; added `CAPTURE_MANIFEST_VERSION=lock-in-capture-manifest-1`, `VERIFIER_VERSION=lock-in-source-verifier-1`, `CAPTURE_REGISTRY_ENV`, `ARTIFACT_ROOTS_ENV`.
  - Structural validation rewrite: `_validate_evidence_export` now validates exact identity/score/game/league/roster/player/week/action/decisionAt/deadline/snapshot/tipoff/retention and reports structural blockers (synthetic, unsupported provider identity, unverified timestamp method) without granting independent authority. Tamper/mismatch/retention/after-tip conflicts still raise explicit codes (`EVIDENCE_ARTIFACT_INVALID`, `EVIDENCE_ARTIFACT_MISMATCH`, `EVIDENCE_ARTIFACT_DIGEST_MISMATCH`, `EVIDENCE_ARTIFACT_UNTRUSTED`, `EVIDENCE_RETENTION_EXPIRED`, `EVIDENCE_CLAIMED_AT_OR_AFTER_TIPOFF`).
  - Added configured capture registry and adapter: `capture_evidence_artifact`, `read_capture_manifest`, `_configured_capture_registry`, `_normalize_capture_id`, `_capture_directory`, `_load_registered_capture`, `_capture_registry_disposition`, `canonical_compare`. Capture ID and manifest `artifactPath` are path-safe; raw artifact content digest/time is capture-controlled; record input never configures registry/verifier or supplies the only expected digest.
  - Structured verifier interface: `verify_evidence_record(record, *, now=None, artifact_roots=None, capture_registry=None, verifier=None)`, `_verify_evidence_declaration` (external callable/object signature `verify(record, *, base, imported_at, artifact_roots, capture_registry) -> dict`), disposition normalizer `_normalize_disposition` with required fields `structurallyValid`, `independentVerified`, `sourceRecordId`, `captureId`, `providerProof`, `artifactDigest`, `publishedAt`, `observedAt`, `verifiedAt`, `method`, `blockers`, `fixtureOnly` plus `metadataVerified`, `structuralStatus`, `verificationStatus`, `verificationResult`, `sourceIdentity`, `captureManifest`.
  - Record configuration keys `captureRegistry`, `captureRegistryPath`, `registryPath`, `registryRoot`, `verifier`, `verifierPath`, `verificationOverride` rejected (`EVIDENCE_RECORD_INVALID`); record-declared `verified`/`verificationStatus`/`independentVerified` ignored.
  - `_normalize_evidence_record`, `import_evidence_batch`, `import_evidence` accept `artifact_roots`/`trusted_artifact_roots`, `capture_registry`, `verifier`; persist new columns and disposition; payload hash is declaration/artifact-identity bound for stable idempotent retries; duplicate artifact digest across different evidence IDs remains a conflict.
  - `_evidence_record_select_sql`/`_evidence_record_dict`/`_evidence_record_summary`/`list_evidence` expose new status/capture/timestamp/disposition fields with conservative legacy defaults (`legacy_unvalidated`, `legacy_downgraded`).
  - `_record_independently_verified` now requires current v3 contract, `structurally_valid`, non-fixture/non-synthetic, disposition `independentVerified=true`/`fixtureOnly=false`/empty blockers, non-structural method, 64-hex digest, `sourceRecordId`, capture ID or provider proof, and empty blockers.
  - `_build_decision_evidence`, `_source_verification`, `_decision_with_evidence`, `_evidence_summary` persist/propagate structural/capture/fixture/disposition fields and expose decision-level `evidenceStructuralStatus`, `evidenceVerificationResult`, `evidenceIndependentVerified`, `evidenceCaptureId`, `evidenceProviderProof`, `evidenceFixtureOnly`, `evidenceProviderPublishedAt`, `evidenceActualObservedAt`, `evidenceVerifiedAt`, `evidenceVerificationDisposition`.
  - Public disposition/status APIs: updated `evidence_record_verification_disposition(decision)` and `decision_evidence_verification_disposition(decision)`; added `independent_source_verification_status()` (reports Sleeper direct retrieval unavailable + `INDEPENDENT_SOURCE_UNAVAILABLE`) and `list_evidence_migration_audit(db, *, decision_id=None, evidence_id=None)`.
  - Methods: unverified inline = `inline_export_structural_only`; unverified caller-root path = `retained_artifact_path_structural_only`; configured registry = `configured_capture_registry_adapter`; claim-only = `claim_only_declaration`; synthetic = `rejected_synthetic_artifact`; legacy v2 downgrade methods `legacy_v2_inline_export_downgraded` / `legacy_v2_retained_artifact_downgraded`.

- `fantasy_projections/lock_in_migrations.py`
  - `SCHEMA_VERSION=4`; versions to record/verification/decision `-3`; migration time parameter `migrate(db, *, now=None)`.
  - Additive columns on `lock_in_evidence_records`: `structural_status`, `verification_result`, `capture_id`, `provider_published_at`, `actual_observed_at`, `fixture_only`, `provider_proof`, `capture_manifest`, `verification_disposition` (all PRAGMA-guarded ALTERs).
  - New append-only `lock_in_evidence_migration_audit` table (`audit_id`, object type/id/revision, previous contract/evidence version/status/method/verified, previous evidence class/authoritative flag, exact `previous_payload` + sha256, previous source identity/digest/blockers, `audit_detail`, `migrated_at`; unique per object/revision/previous contract version).
  - `_migrate_evidence_records`: conservatively downgrades pre-v3 declaration-only and v2 inline/retained records to `legacy_unverified`/`legacy_downgraded`/`legacy_unvalidated` with explicit blockers; exact original payload/declaration retained in audit; payload migration metadata records prior version/status/method/verified and `migratedAt`.
  - `_records_independently_verified`: current v3 non-fixture independent proof check with structural/capture/disposition/digest/source identity/blockers validation.
  - `_downgrade_decision_payload` / `_migrate_decision_evidence`: original decision-evidence revisions are never rewritten; a new conservative downgrade revision is appended at actual migration time (`recorded_at=now`), preserving decision IDs/source-event time/forecast revision/score/odds; original classification and exact original payload retained in history and audit; downgrade payload updates embedded evidence summaries/sources/eligibility and records `migration.{appendOnlyDowngrade, previousEvidenceRevision, previousEvidenceClass, migratedAt, reason, originalRevisionPreserved}`. Idempotent repeated migration.

- `fantasy_projections/prospective_sample.py`
  - `EVIDENCE_VERIFICATION_CONTRACT_VERSION=lock-in-evidence-verification-3`; added new blockers to `SAMPLE_BLOCKERS`.
  - `_linked_evidence_record_status` now reloads new provenance columns and requires current v3 contract, `structurally_valid`, `independently_verified`, verification result/method, capture ID/provider proof, 64-hex digest, source identity, empty blockers, non-fixture/non-synthetic, disposition match; reports fixture-only/synthetic record IDs and rich per-record dispositions.
  - `evaluate_decision_pre_outcome` explicitly rejects independent-class decisions unless canonical linked records verify; never trusts stored summary booleans. Output rows expose structural/verification/capture/fixture fields.

- `fantasy_projections/__main__.py`
  - Added `lock-in import-evidence --capture-registry`; updated `--artifact-root`/import help to state path-only constraint; passes `capture_registry` to `import_evidence_batch`.

- `fantasy_projections/readiness.py`
  - Updated A18a contract expected version to `lock-in-decision-evidence-3`.

- `fantasy_projections/openapi.json`
  - Updated LockInEvidenceRecord/LockInDecisionEvidence/evidence-verification constants to `-3`; documented C03 trust boundary, configured_capture_registry channel, structural/capture/fixture/disposition/provider timestamp fields and updated method descriptions.

- Tests updated/added:
  - Updated `test_lock_in_evidence.py`, `test_prospective_sample.py`, `test_finalization_asof.py`, `test_readiness.py` to remove fake positive authority assertions for synthetic/caller-created inline/path exports and to align schema v4/append-only migration.
  - Added `test_c03_source_verification.py` (9 tests) covering exact fabricated-inline reproduction, caller-root matching digest, path traversal/relative paths/capture ID traversal, mismatched/unknown identities/provider strings/forged server times/record config attempts/after-tip, duplicate digest conflicts/retry/capture conflict, controlled capture fixture metadata verified but fixture-only/synthetic no authority, CLI `--capture-registry` + API agreement, registry tamper/digest/identity/path/future capture/provider-authenticated timestamp/delayed verification/after-tip capture, verifier stub interface/failure modes/synthetic exclusion, old v2 inline+retained append-only migration/audit/C05 history/prospective canonical reload/forged summary booleans.

## Migration and baseline DB verification (on temporary copy only)

Baseline DB copied to `/tmp/opencode/c03-baseline-copy.sqlite3` (copy only; baseline read-only source unchanged). Ran `lock_in_migrations.migrate` twice (`now=2026-12-24T04:00:00+00:00`, then `2026-12-24T04:00:01+00:00`):

```json
{
  "changedExistingTableCounts": {"lock_in_evidence_migration_audit": [null, 0]},
  "firstSchemaVersion": 4,
  "firstVerificationContract": "lock-in-evidence-verification-3",
  "foreignKeyViolations": 0,
  "integrity": "ok",
  "lockInDecisionRows": 0,
  "lockInEvidenceRows": 0,
  "migrationAuditRows": 0,
  "secondEqualsContract": true,
  "tableCount": 75
}
```

Baseline DB sha256 before and after C03 work remained `0b3f8b7a8205bc03312904da81fcfafc675606450a8d447ca5ff39330f621987`. Migration test database in `/tmp/opencode/c03-baseline-copy.sqlite3` is temporary and cleaned.

## Exact commands and results

Pinned Python: `fantasy_projections/.venv/bin/python` (Python 3.14.10); thread env `OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2`.

1. **py_compile** (all 9 changed/new Python modules):
   ```
   python -m py_compile fantasy_projections/lock_in.py fantasy_projections/lock_in_migrations.py fantasy_projections/prospective_sample.py fantasy_projections/__main__.py fantasy_projections/readiness.py fantasy_projections/test_lock_in_evidence.py fantasy_projections/test_prospective_sample.py fantasy_projections/test_finalization_asof.py fantasy_projections/test_readiness.py fantasy_projections/test_c03_source_verification.py
   ```
   Result: `py_compile_ok` (exit 0).

2. **Targeted suite** (123 tests):
   ```
   python -m unittest fantasy_projections.test_c03_source_verification fantasy_projections.test_lock_in_evidence fantasy_projections.test_prospective_sample fantasy_projections.test_finalization_asof fantasy_projections.test_b07_finalization_idempotence fantasy_projections.test_readiness fantasy_projections.test_ml_release_gates_b05 fantasy_projections.test_projections.LockInDecisionTest -q
   ```
   Result: `Ran 123 tests in 96.907s` — **OK** (log sha256 `977b8f7fec21d8bc66e2f53e148438edffaefbc5d0d7183eca94d891e7c7b35b`).

3. **Full suite** (all 61 `fantasy_projections/test_*.py` modules):
   ```
   python -m unittest <all 61 fantasy_projections/test_*.py module names>
   ```
   Result: `Ran 1168 tests in 671.368s` — **OK (skipped=7)** (exit 0; log sha256 `36cc01bb60d6c3fb0e37a6706d5a083dc933f27e6b3b119e7aaa623dbca0998d`). Note: an earlier full run on this track had 6 unrelated `test_ml_replay_runner` failures because the baseline-copied `implementation/` tree was read-only (`shutil.copytree` preserved read-only modes into temp bundles); fixing temp-track directory/file write permissions (matching main tree modes, no source content change) made `test_ml_replay_runner` pass (11 tests OK) and the clean full run above is green.

4. **Baseline copy migration twice** on `/tmp/opencode/c03-baseline-copy.sqlite3`: result above; baseline original DB sha unchanged.

## Fixture, contract, patch and manifest paths/hashes

Shared subdir (`fantasy_projections/subagent_work/fantasy-projections-goal-corrective-c-shared-20261223-180348`):

- `contract/c03-source-verification-contract.json` sha256 `b04d8c9d021f54fcba89775be5e0dd19b2f4f3fe995f4882b1544e883c89e6f7`
- `contract/c03-source-verification-contract.md` sha256 `237246d30af3d50506e9e463e91074403e771e7b68ba119ab2ecb599ffe451b6`
- `fixtures/c03/c03-source-verification-fixtures.json` sha256 `4ea24a5ff92f1224cfab643b3543087d3a33640c61ae2f55245b1007bf55b203`
- `manifest/c03-source-verification-manifest-20261223-204327.json` sha256 `8267a7b014f53757ee2fe184a59bab0fe7331032570ba0fee550145e3da76d97`
- `manifest/c03-source-verification-manifest-20261223-204327.json.sha256` contains `8267a7b014f53757ee2fe184a59bab0fe7331032570ba0fee550145e3da76d97  c03-source-verification-manifest-20261223-204327.json`

Track report/patch:

- Report: `implementation/goal-corrective-c03-independent-source-verification-20261223-204327.md` (this file)
- Focused patch: `implementation/goal-corrective-c03-patch-20261223-204327.diff` — 5942 lines / 306625 bytes, sha256 `3bca30e14d7d60a1f61a2076707071a1e95fd49b3375a24a4aefab68e525cca3`; covers only C03 changed/new source/test slice (11 files), excludes report/shared artifacts/baseline/plan/main/shared existing files.

Fixture contents are explicitly `syntheticOnly=true`, `notRealEvidence=true`, `syntheticRecordsOnly=true`, `notRealGates=true`; controlled capture fixtures are `fixtureOnly=true/synthetic=true`. No fixture supplies real authority or counts toward real samples/gates/activation.

## Limitations and blockers

- **Real independent external source evidence remains unavailable.** The Sleeper API exposes league/roster/matchup state but no authenticated Lock-In decision-record retrieval endpoint or provider-issued export signature, and no genuine independently captured raw decision artifact exists locally. Default disposition for inline/path imports is therefore `self_reported_unverified` with `INDEPENDENT_SOURCE_UNAVAILABLE`; capability API reports this explicitly. Do not invent a provider protocol or treat caller-written export labels/timestamps as proof.
- Controlled capture-registry fixtures establish adapter/interface behavior only (`fixtureOnly=true`, `metadataVerified=true`, persisted `verified=false`, `synthetic=true`); they never count toward real gates. A real capture/proof adapter should only pass `provider_published_at_authenticated=True` with genuine provider proof and non-fixture capture; that path is implemented/validated structurally but not exercised as real authority in tests.
- C03 does not implement C05 as-of query selection or C04 weekly gate binding; it preserves the historic original revision/audit and publishes the consumer contract/fixtures for those assignments.
- C03 does not merge to main, activate any model/candidate, or alter defaults/scoring/odds/retention/refresh/PBP rules. Integration coordinator owns main reconciliation, migrations on restored backups and final checks.

## Integration/consumer handoff (C04/C05)

- **C04:** consume `evidence_record_verification_disposition` / `decision_evidence_verification_disposition` or reload canonical linked evidence records. Only current v3 non-fixture independently verified records satisfy the authority predicate (structurally valid, independentVerified/verified true, current contract, captureId or providerProof, digest 64-hex, sourceRecordId, empty blockers, disposition match, not fixtureOnly/synthetic); reject inline/path/legacy/fixture-only rows from authoritative prospective/weekly gate counts and keep local decisions as local/retrospective analysis. Fixture-only/synthetic records are excluded with explicit blockers.
- **C05:** original decision-evidence revisions remain preserved with original class/status/payload/recorded_at; migration appended a conservative downgrade revision at actual migration time and `lock_in_evidence_migration_audit` retains exact legacy payload/classification. Historic as-of reads can display the labelled original classification; current safety determination must use canonical latest/prospective sampler and explicitly exclude unsupported historic authority. Later recertification is append-only (never mutates prior revisions).
- Shared contract/fixtures/manifest paths and hashes above; tests `fantasy_projections/test_c03_source_verification.py` demonstrate all handoff behaviors.

## Cleanup

Temporary `/tmp/opencode/c03-*` generation/reproduction/migration/copy files and logs are removed after final verification; only the isolated track (source slice, report, patch) and shared contract/fixtures/manifest remain. Baseline, main, plan, other tracks and shared existing files were not modified.
