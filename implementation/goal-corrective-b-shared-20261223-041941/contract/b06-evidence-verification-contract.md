# B06 evidence verification disposition contract (synthetic contract fixture only)

Engineering contract published by assignment B06 for B05/B07 and integration.
All fixtures in `fixtures/b06/` are **synthetic-only** (`syntheticOnly=true`,
`notRealEvidence=true`) and never count as real evidence or release-gate data.

Machine-readable contract: `contract/b06-evidence-verification-contract.json`.

## Verification contract (v2)

- `EVIDENCE_RECORD_VERSION = "lock-in-evidence-record-2"`
- `EVIDENCE_VERIFICATION_VERSION = "lock-in-evidence-verification-2"`
- `EVIDENCE_VERSION = "lock-in-decision-evidence-2"`
- `PROSPECTIVE_ELIGIBILITY_VERSION = "lock-in-prospective-eligibility-2"`
- `PROSPECTIVE_SAMPLE_VERSION = "a18c-prospective-sample-2"`

An imported record is independently verified only when backed by durable
external source material parsed by a supported adapter:

1. `sleeper_official_export` — matching `sleeper-decision-export-1` provider
   export artifact on the record, with stable `recordId == sourceEvidenceId`,
   exact `provider`, `source`, `publishedAt` and supported
   `timestampMethod` (`provider_export_server_timestamp`), exact
   league/roster/player/week/gameIds/action-or-choice/available-score(or
   scoreToBeat), eligibility (+ eligibleGameIds), decisionAt/time and optional
   snapshot binding (`snapshotIssuedAt`/`forecastIds`/`tipoffAt`/retention).
2. `trusted_retained_artifact` — `{path, sha256}` descriptor under configured
   trusted roots (`trusted_artifact_roots`, CLI `--artifact-root`, or
   `FANTASY_PROJECTIONS_EVIDENCE_ARTIFACT_ROOTS`), digest verified from raw
   bytes, UTF-8 JSON parsed and checked with the same export adapter
   (`trusted_artifact_capture_timestamp` or
   `provider_export_retained_timestamp`).

The importer never verifies a source label or the hash of the declaration.
A claim-only record with an allowed source label is stored as
`verified=false`, `verificationStatus=self_reported_unverified`,
`verificationMethod=claim_only_declaration` with blockers including
`NO_BACKING_ARTIFACT`. Unknown channels, unsupported timestamp methods and
synthetic markers stay unverified with explicit blockers; artifact/identity
conflicts, digest mismatches, untrusted paths, future/after-tip timestamps,
retention expiry and duplicate/conflicting revisions are rejected with
explicit error codes.

`claimedSourcePublishedAt` / `observedAt` (claimed source publication time),
`verifiedSourcePublishedAt` (artifact publication only when verified),
`importedAt` (local import observation time) and `verifiedAt` are stored and
returned separately. Verification method, source identity, artifact digest,
pending blockers, synthetic flag and retention expiry are persisted on
`lock_in_evidence_records` (schema v3, additive columns).

## Decision classification and migration

- Verified artifact evidence observed strictly before the relevant cutoff
  (deadline + earliest listed game tipoff) → `independently_verified_contemporaneous`;
  observed at/after cutoff → `independently_verified_retrospective`.
- An application decision recorded before tipoff without independently
  verified source evidence remains `contemporaneous_local` (contemporaneous to
  its own local recording action) and is **not** authoritative.
- A pre-v2 imported declaration is migrated conservatively to
  `legacy_unverified` (`legacy_declaration_only_v1`) with explicit blockers;
  no decision/result rows or evidence revision history are erased. Affected
  persisted `independently_verified_*` decision-evidence revisions are
  downgraded to `contemporaneous_local`/`retrospective_local` with
  `authoritative_verified=0` and `payload.migration` recording the previous
  class. A later genuine verified correction appends a new revision and
  becomes authoritative without rewriting prior rows.
- Snapshot retention/matching is checked (`SNAPSHOT_RETENTION_EXPIRED`,
  `FORECAST_REVISION_EXPIRED`/`SNAPSHOT_UNAVAILABLE_OR_MISMATCH`); decisions
  and saved snapshots remain readable when verification is unavailable.

## Prospective gate and handoff

`prospective_sample` independently re-checks linked `lock_in_evidence_records`
in the DB: only verified current-contract records with artifact digest and
source identity contribute. Claim-only/legacy/synthetic records are reported
with `evidenceRecordVerification` and `evidenceVerificationBlockers`; they
never make a decision `authoritativePreOutcomeEligible`,
`authoritativeProspectiveEligible`, or count in
`authoritativeSample`/`verifiedContemporaneousDecisions` or release gates.

- **B05:** accept saved weekly Lock-In events for activation only when the
  saved decision's `prospectiveSample` shows
  `prospectiveCategory == "independently_verified_contemporaneous"`,
  `authoritativePreOutcomeEligible == true`,
  `evidenceRecordVerification.verifiedRecordIds` non-empty, and no
  `evidenceVerificationBlockers`; use
  `lock_in.decision_evidence_verification_disposition(decision)` for a compact
  disposition. Never accept claim-only/legacy/synthetic/retrospective events.
- **B07:** consume `lock_in.decision_evidence_verification_disposition(decision)`
  / the decision's `evidence` and `evidenceVerification*` fields; preserve
  original claim/actual record times, append-only revision history and
  historical as-of result payloads. Historical reclassification does not
  rewrite decision rows.

Fixtures and hashes: see `manifest/b06-evidence-verification-manifest-*.json`.
