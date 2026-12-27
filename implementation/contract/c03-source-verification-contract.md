# C03 source verification handoff contract (C04/C05)

**Status:** implementation complete, fixture-verified on temporary DBs; real independent external source evidence remains unavailable. No fixture counts toward real gates or activation. Main/plan were not edited by C03.

Machine-readable contract: `contract/c03-source-verification-contract.json`  
Synthetic contract fixtures: `fixtures/c03/c03-source-verification-fixtures.json`  
Manifest: `manifest/c03-source-verification-manifest-<UTC>.json` (+ `.sha256`)

## Versions and trust boundary

- Decision evidence: `lock-in-decision-evidence-3`
- Evidence record: `lock-in-evidence-record-3`
- Verification contract: `lock-in-evidence-verification-3`
- Capture manifest: `lock-in-capture-manifest-1`
- Verifier: `lock-in-source-verifier-1`
- Lock-In migrations schema: `4`

Structural validation is separate from independent provenance. Existing inline `sleeper_official_export` and caller-root `trusted_retained_artifact` formats still import, but by default are structurally validated self-reported records with `verified=false` and `INDEPENDENT_SOURCE_UNAVAILABLE`. Caller-created export fields, labels, timestamps, roots and digests are not proof. A record cannot configure `captureRegistry`, `registryPath`, `verifier` or similar (raises `EVIDENCE_RECORD_INVALID`), and record-declared `verified`/`verificationStatus` flags are ignored.

There is no actual Sleeper Lock-In decision-record endpoint or provider signature available here. The default capability report (`lock_in.independent_source_verification_status()`) exposes `INDEPENDENT_SOURCE_UNAVAILABLE`; ordinary local decision recording remains unchanged.

Independent verification requires either:

1. an operator-configured capture registry (`capture_registry` API argument or CLI `--capture-registry`, or `FANTASY_PROJECTIONS_EVIDENCE_CAPTURE_REGISTRY`) whose capture operation wrote raw content + manifest with verifier version, provider/source record identity, actual observed time and capture-controlled content digest; or
2. an application-supplied trusted `verifier` callable/object.

A caller-selected artifact root (`artifact_roots` / `trusted_artifact_roots` / `--artifact-root` / `FANTASY_PROJECTIONS_EVIDENCE_ARTIFACT_ROOTS`) is a path constraint only.

## Verifier interface and persisted disposition

`verify(record, *, base, imported_at, artifact_roots, capture_registry) -> dict` must return at least:

`structurallyValid`, `independentVerified`, `sourceRecordId`, `captureId`, `providerProof`, `artifactDigest`, `publishedAt`, `observedAt`, `verifiedAt`, `method`, `blockers`, `fixtureOnly` (plus `metadataVerified`, `structuralStatus`, `verificationStatus`, `verificationResult`, `sourceIdentity`, `captureManifest`, etc.).

Public helpers:

- `lock_in.verify_evidence_record(record, *, now=None, artifact_roots=None, capture_registry=None, verifier=None)`
- `lock_in.import_evidence_batch(db, records, *, now=None, trusted_artifact_roots=None, artifact_roots=None, capture_registry=None, verifier=None)`
- `lock_in.import_evidence(...)`
- `lock_in.capture_evidence_artifact(registry, *, capture_id, content, source, source_record_id, ..., fixture_only=True, ...)`
- `lock_in.evidence_record_verification_disposition(record)`
- `lock_in.decision_evidence_verification_disposition(decision)`
- `lock_in.independent_source_verification_status()`
- `lock_in.list_evidence_migration_audit(db, *, decision_id=None, evidence_id=None)`

Persisted evidence-record columns added: `structural_status`, `verification_result`, `capture_id`, `provider_published_at`, `actual_observed_at`, `fixture_only`, `provider_proof`, `capture_manifest`, `verification_disposition`.

Timestamps kept separate: claimed source time (`claimedSourcePublishedAt`/`observed_at`), actual capture observation (`actualObservedAt`/`observedAt`), authenticated provider publication (`providerPublishedAt`/`publishedAt`), import (`importedAt`), verification (`verifiedAt`), and cutoff-effective `verifiedSourcePublishedAt` (only for verified non-fixture evidence).

Controlled capture fixtures (`fixture_only=True`) can prove matching artifact metadata (`metadataVerified=true`, disposition `independentVerified=true`, `observationAt` from manifest) but persist `verified=false`, `synthetic=true`, `fixtureOnly=true`, status `self_reported_unverified`, result `fixture_only_metadata_verified`, with `FIXTURE_ONLY_NOT_AUTHORITATIVE`/`SYNTHETIC_FIXTURE_MARKER`. They never count toward real gates.

## Migration status and C05 as-of handoff

`lock_in_migrations.migrate(db, now=...)` is schema v4 and idempotent. It:

- preserves decision rows and all original decision-evidence revisions exactly;
- downgrades stored v2 inline records (`legacy_v2_inline_export_downgraded`) and retained-root records (`legacy_v2_retained_artifact_downgraded`) to `legacy_unverified`/`legacy_downgraded`/`legacy_unvalidated` with explicit `LEGACY_*`, `NO_INDEPENDENT_CAPTURE_PROOF`, `INDEPENDENT_SOURCE_UNAVAILABLE` blockers;
- stores exact legacy payloads and original classifications in append-only `lock_in_evidence_migration_audit` (`object_type` `evidence_record` / `decision_evidence`, `previous_payload`, `previous_payload_sha256`, `previous_evidence_class`, `previous_verification_status`, `migrated_at`, etc.);
- appends a conservative downgrade decision-evidence revision at actual migration time (`recorded_at` = migration time, `migration.migratedAt`, `appendOnlyDowngrade=true`, `previousEvidenceRevision`, `previousEvidenceClass`) rather than mutating revision 1. Original revision 1 remains labelled `independently_verified_contemporaneous` with its original `recorded_at`; latest revision is local/self-reported (`contemporaneous_local` or `retrospective_local`) with `authoritative=false`.

**C05:** historic as-of queries can read the preserved original revision/audit as a labelled historical classification, while current safety determination must use the canonical latest revision/prospective sampler and explicitly exclude unsupported historic authority. Later recertification is append-only.

**Prospective sampler:** `prospective_sample._linked_evidence_record_status` reloads canonical `lock_in_evidence_records` rows and ignores old summary booleans. Independent authority requires current v3 contract, `structurally_valid`, `independently_verified`, no blockers, 64-hex digest, source identity `sourceRecordId`, capture ID/provider proof, not fixture/synthetic, and disposition `independentVerified=true`/`fixtureOnly=false`.

## C04 gate handoff

Use `decision_evidence_verification_disposition` / `evidence_record_verification_disposition` (or reload linked records). Only current v3 non-fixture independently verified decisions with `authoritativeVerified=true`, `authoritativeProspectiveEligible=true`, empty verification/prospective blockers, verified snapshot and canonical linked records may count toward authoritative weekly gates or release activation. Inline/path/legacy/fixture-only records stay diagnostic/local; keep real evidence absence explicit (`INDEPENDENT_SOURCE_UNAVAILABLE`). No C03 fixture supplies real authority.

## Fixtures

`fixtures/c03/c03-source-verification-fixtures.json` is explicitly `syntheticOnly=true`, `notRealEvidence=true`, `syntheticRecordsOnly=true`, `notRealGates=true`. It contains:

- exact `fabricated-inline-export` regression record + snapshot metadata + expected unverified disposition/decision;
- caller-root matching-digest non-upgrade case;
- controlled fixture capture registry case (`fixtureOnly=true`, metadata verified, persisted unverified/synthetic);
- verifier stub example disposition (fixture-only);
- v2 inline/retained migration audit/downgrade expectations.
