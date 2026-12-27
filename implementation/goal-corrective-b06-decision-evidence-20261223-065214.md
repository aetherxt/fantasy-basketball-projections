# Goal Corrective B06 — Validate independently verified contemporaneous Lock-In evidence

- **Assignment:** B06 — Validate independently verified contemporaneous Lock-In evidence (audit finding B06; original A18a/c).
- **Status:** Engineering implementation complete for the assigned scope; no model activation, no main source edits, no production/main database writes.
- **Report UTC:** `2026-12-23T06:52:14Z` (`20261223-065214`).
- **Baseline (read-only):** `fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-b-20261223-041941`
- **Track:** `fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-b06-20261223-041941`
- **Shared artifacts (synthetic contract/fixtures only):**
  - `fantasy_projections/subagent_work/fantasy-projections-goal-corrective-b-shared-20261223-041941/contract/b06-evidence-verification-contract.json`
  - `fantasy_projections/subagent_work/fantasy-projections-goal-corrective-b-shared-20261223-041941/contract/b06-evidence-verification-contract.md`
  - `fantasy_projections/subagent_work/fantasy-projections-goal-corrective-b-shared-20261223-041941/fixtures/b06/`
  - `fantasy_projections/subagent_work/fantasy-projections-goal-corrective-b-shared-20261223-041941/manifest/b06-evidence-verification-manifest-20261223-063135.json`
  - `fantasy_projections/subagent_work/fantasy-projections-goal-corrective-b-shared-20261223-041941/manifest/b06-handoff-20261223-065214.json`
- **Focused patch:** `implementation/goal-corrective-b06-patch-20261223-065214.diff` (4,491 lines; SHA-256 `651d6581e42b5d9610f7516239074272e05e00615d07fac2b3dde472a9de8b25`; applies cleanly to the baseline with `patch --dry-run -p1`).
- **Baseline/main DB integrity:** baseline DB SHA-256 `f98529d907c76bb13e90ce779d888662f7f18790eb7927477d831fdbcaeefff7` and main DB SHA-256 `cf735fab082458ae36fab7c4fb4e422d3219eb929bae6722f10d113312b62d31` still match `BASELINE.json`; only `/tmp/opencode/b06-*` temporary copies were touched and removed.

## 1. Defect reproduction and result

Audit defect reproduced with the exact requested fixture functions:

```python
imported = lock_in.import_evidence(
    db, evidence_payload(sourceEvidenceId="unverified-manual-claim", detail=None),
    now="2026-12-20T12:05:00+00:00")
decision = record_decision(
    db, now="2026-12-20T12:10:00+00:00", evidence_id=imported["evidenceId"])
```

Before B06, the declaration-only record was stored with `verified=True` and the
decision became `independently_verified_contemporaneous` /
`authoritativeProspectiveEligible=True` with no blockers. After B06 the
reproduction output is:

```json
{
  "imported": {
    "evidenceId": "sleeper_verified:unverified-manual-claim",
    "verified": false,
    "verificationStatus": "self_reported_unverified",
    "verificationMethod": "claim_only_declaration",
    "verificationBlockers": ["NO_BACKING_ARTIFACT"],
    "artifactDigest": null,
    "claimedSourcePublishedAt": "2026-12-10T12:02:00+00:00",
    "verifiedSourcePublishedAt": null,
    "importedAt": "2026-12-20T12:05:00+00:00"
  },
  "decision": {
    "evidenceClass": "retrospective_local",
    "timingClass": "retrospective",
    "verificationStatus": "self_reported_unverified",
    "authoritativeVerified": false,
    "authoritativeProspectiveEligible": false,
    "evidenceVerificationBlockers": ["NO_BACKING_ARTIFACT"],
    "prospectiveBlockers": [
      "NOT_CONTEMPORANEOUS",
      "RECORDED_AT_OR_AFTER_RELEVANT_CUTOFF"
    ]
  },
  "prospectiveSample": {
    "verifiedContemporaneous": 0,
    "authoritativeWeeklyEvents": 0,
    "sufficient": false
  }
}
```

Permanently asserted by
`test_lock_in_evidence.LockInDecisionEvidenceTest.test_unverified_manual_claim_reproduction_not_authoritative`.

## 2. Verification contract implemented

Versioned in `lock_in.py`:

- `EVIDENCE_RECORD_VERSION = "lock-in-evidence-record-2"`
- `EVIDENCE_VERIFICATION_VERSION = "lock-in-evidence-verification-2"`
- `EVIDENCE_VERSION = "lock-in-decision-evidence-2"`
- `PROSPECTIVE_ELIGIBILITY_VERSION = "lock-in-prospective-eligibility-2"`
- `prospective_sample.PROSPECTIVE_SAMPLE_VERSION = "a18c-prospective-sample-2"`
- `prospective_sample.PROSPECTIVE_CONTRACT_VERSION = "lock-in-prospective-sample-2"`

### Supported channels and backing artifacts

`_normalize_evidence_record` now only records a declaration plus a conservative
verification disposition. Independent verification requires a backing artifact
parsed by a supported adapter:

1. **`sleeper_official_export`** (`sleeper_decision_export_adapter`): inline
   `sleeper-decision-export-1` export object with `provider`, `exportKind`,
   `exportVersion`, `source`, stable `recordId == sourceEvidenceId`,
   `publishedAt`, supported `timestampMethod`
   (`provider_export_server_timestamp`), `decisionAt`, exact
   league/roster/player/week/gameIds/action-or-choice/available-score(or
   scoreToBeat), exact eligibility (`eligible=true`, `eligibleGameIds`), and
   optional snapshot binding (`snapshotIssuedAt`, `forecastIds`, `tipoffAt`,
   retention expiry).
2. **`trusted_retained_artifact`** (`trusted_retained_artifact_adapter`):
   `artifact={path, sha256}` descriptor resolved strictly inside configured
   trusted roots (`trusted_artifact_roots`, CLI repeatable `--artifact-root`,
   or `FANTASY_PROJECTIONS_EVIDENCE_ARTIFACT_ROOTS`), raw-byte SHA-256
   verified, UTF-8 JSON parsed, then checked with the same export adapter
   (`trusted_artifact_capture_timestamp` / `provider_export_retained_timestamp`).

The importer never verifies a source label or the hash of the declaration:
`payloadHash` remains declaration content identity, while `artifactDigest` is
the independent backing-content digest. Claim-only records with an allowed
source label are stored for diagnostics as `verified=false`,
`verificationStatus=self_reported_unverified`,
`verificationMethod=claim_only_declaration`, blockers
`["NO_BACKING_ARTIFACT"]`; unknown channels (`UNSUPPORTED_EVIDENCE_CHANNEL`),
unsupported timestamp methods (`UNVERIFIED_TIMESTAMP_METHOD`), and
synthetic-labelled artifacts (`SYNTHETIC_ARTIFACT`) stay unverified with
explicit blockers. Artifact/identity/choice/score/snapshot conflicts
(`EVIDENCE_ARTIFACT_MISMATCH`), digest mismatches
(`EVIDENCE_ARTIFACT_DIGEST_MISMATCH`), paths outside trusted roots or missing
roots (`EVIDENCE_ARTIFACT_UNTRUSTED`), malformed exports
(`EVIDENCE_ARTIFACT_INVALID`), after-tip claimed decisions
(`EVIDENCE_CLAIMED_AT_OR_AFTER_TIPOFF`), future publication/observation times
(`EVIDENCE_OBSERVED_IN_FUTURE`), retention expiry
(`EVIDENCE_RETENTION_EXPIRED`), duplicate/conflicting immutable revisions and
artifact-digest reuse (`EvidenceRecordConflict`/`EVIDENCE_RECORD_CONFLICT`) are
rejected.

### Timestamp and provenance separation

Persisted on `lock_in_evidence_records` (schema v3 additive columns) and
returned by `list_evidence`/`import_evidence`:

`evidence_version`, `verification_contract_version`, `verification_status`,
`verification_method`, `source_identity`, `artifact_digest`,
`verification_blockers`, `claimed_source_published_at`,
`verified_source_published_at`, `verified_at`, `synthetic`,
`retention_expires_at`, with `observed_at`/`imported_at` preserved separately.
`claimedSourcePublishedAt`/`observedAt` is the claimed/verified source
publication time, `verifiedSourcePublishedAt` is populated only from a verified
artifact, `importedAt` is the local importer observation time, and `verifiedAt`
is importer verification time. `sourceIdentity` carries provider/channel,
export kind/version, stable `sourceRecordId`, timestamp method, source
published timestamp and artifact digest/path.

## 3. Decision classification, prospective gate and migration

- `_build_decision_evidence` verifies fields only from records passing the
  current backing-artifact contract (`_record_independently_verified`); source
  labels and claim-only records yield `self_reported_unverified`, never
  `independently_verified`. Local decisions recorded by the application before
  tipoff remain `contemporaneous_local` (distinguished from independent source
  verification), preserve decisions/snapshots, and never count as authoritative.
- Linked evidence matching validates exact league/roster/player/week/gameIds/
  decision time/deadline/score/action/season/matchup plus optional referenced
  snapshot (`snapshotIssuedAt`, `forecastIds`) and earliest tipoff checks.
- Snapshot retention is checked during attach (`SNAPSHOT_RETENTION_EXPIRED`)
  and in the prospective gate (`FORECAST_REVISION_EXPIRED` /
  `SNAPSHOT_UNAVAILABLE_OR_MISMATCH`); expired snapshots leave decisions and
  history readable but non-authoritative.
- `prospective_sample` independently reloads linked `lock_in_evidence_records`
  from the DB (`_linked_evidence_record_status`) and requires verified
  current-contract artifact provenance with digest/source identity and no
  blockers; claim-only/legacy/synthetic records are reported in
  `evidenceRecordVerification`/`evidenceVerificationBlockers` and never enter
  `authoritativeSample`, `verifiedContemporaneousDecisions`, or release gates.
  A later genuine verified correction attached alongside an earlier claim-only
  link can restore authoritative status while retaining all prior revisions.
- **Conservative migration (schema v3, `lock_in_migrations.py`):** pre-v3
  evidence rows are reclassified `legacy_unverified` with
  `verification_method=legacy_declaration_only_v1`, `verified=0`, explicit
  `LEGACY_DECLARATION_ONLY_UNVERIFIED`/`NO_BACKING_ARTIFACT` blockers and
  persisted legacy source identity; affected persisted
  `independently_verified_*` decision-evidence revisions are downgraded to
  `contemporaneous_local`/`retrospective_local` with `authoritative_verified=0`
  and `payload.migration.previousEvidenceClass`. Decision rows, result rows,
  append-only evidence revisions and historical payloads are preserved.
  Migration is idempotent on repeated runs and on older schemas lacking the new
  columns (read fallback also treats missing columns conservatively).

Public disposition helpers for handoff:
`lock_in.evidence_record_verification_disposition(record)` and
`lock_in.decision_evidence_verification_disposition(decision)`;
`prospective_sample.public_decision_sample`/`form_replay.prospective_report`
expose `evidenceRecordVerification`, `evidenceVerificationMethod`,
`evidenceSourceIdentity`, `evidenceArtifactDigest`,
`evidenceVerificationBlockers` and `independentSourceVerified`.

## 4. Changed files and schema

- `fantasy_projections/lock_in.py` — verification contract/channels/adapters,
  normalization, import persistence, match/snapshot checks, evidence
  classification/disposition, public helpers.
- `fantasy_projections/lock_in_migrations.py` — schema v3 additive columns,
  conservative idempotent migration of old evidence and decision-evidence
  revisions.
- `fantasy_projections/prospective_sample.py` — DB-backed linked-record
  verification, authoritative gate hardening, version/count fields, public
  sample annotations.
- `fantasy_projections/form_replay.py` — prospective result/gate fields for
  verification disposition.
- `fantasy_projections/readiness.py` — readiness consumer fields/counts and
  contract metadata.
- `fantasy_projections/__main__.py` — `lock-in import-evidence --artifact-root`
  (repeatable) and verified/unverified import counts.
- `fantasy_projections/openapi.json` — evidence record v2/channel/artifact/
  verification fields and decision evidence version.
- Tests:
  - `fantasy_projections/test_lock_in_evidence.py` — updated genuine fixtures
    plus B06 tests (audit reproduction, claim-only pre-tip preservation,
    verified provider export/snapshot binding, wrong identity/choice/score/
    snapshot, later genuine vs late assertion, after-tip/future/retention/
    expired snapshot, synthetic/unknown-channel/bad-timestamp/batch conflicts,
    trusted retained artifact tamper/root boundary, conservative legacy
    migration + correction history, CLI claim-only/retained import).
  - `fantasy_projections/test_prospective_sample.py` — verified provider
    fixtures plus claim-only never-counts and later verified correction/B05
    gate test.
  - `fantasy_projections/test_finalization_asof.py` — genuine provider export
    fixture for evidence observation cutoff test.

No changes to default model/activation flags, Lock-In strict `>` rule, official
Doubtful/Out zero, Sleeper bonuses, refresh-on-request, pruning default/off or
raw-PBP temporary-only behavior.

## 5. Validation and results

All commands from the isolated track with the pinned interpreter
(`/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python`)
and thread env `OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2`.

- `python -m py_compile` on all changed Python modules/tests: **pass**.
- `python -m unittest fantasy_projections.test_lock_in_evidence fantasy_projections.test_prospective_sample fantasy_projections.test_finalization_asof`: **51 run, 51 pass**.
- `python -m unittest fantasy_projections.test_projections`: **131 run, 131 pass**.
- `python -m unittest fantasy_projections.test_readiness fantasy_projections.test_grading_consumers`: **29 run, 29 pass**.
- Shared synthetic fixture/contract hashes recorded in
  `shared/manifest/b06-evidence-verification-manifest-20261223-063135.json`;
  all fixtures are explicitly `syntheticOnly=true`, `notRealEvidence=true`.
- Full track suite (`python -m unittest <all test_*.py modules>`): **1076 run,
  1070 pass, 7 skipped, 6 errors/failures** — all 6 failures are in
  `test_ml_replay_runner` because the track's read-only `implementation/fixtures/a06a_portable_replay_bundle`
  is copied with read-only modes into `TemporaryDirectory`, so test writes
  under `/tmp/a06a-*` get `PermissionError`. The exact baseline worktree
  reproduces the same failure (`test_main_vs_integration_layout_pathbase_and_project_root`
  baseline run: 1 error, same `PermissionError`), so these are environmental
  read-only baseline-copy failures unrelated to B06; the remaining 1070 tests
  pass.
- Restored-baseline migration probe on `/tmp/opencode/b06-migration-probe.sqlite3`
  copy of baseline DB (chmod writable copy only): `PRAGMA quick_check=ok`,
  `foreign_key_check=0`, `lock_in_evidence_records` new columns present,
  second `service.connect` migration idempotent; temp copy removed; baseline DB
  SHA-256 unchanged.
- Patch `patch --dry-run -p1` against baseline: **pass**.

## 6. Handoff / blockers

- **B05:** consume saved Lock-In events only when
  `prospectiveSample.prospectiveCategory == "independently_verified_contemporaneous"`,
  `authoritativePreOutcomeEligible == true`,
  `evidenceRecordVerification.verifiedRecordIds` non-empty, and
  `evidenceVerificationBlockers == []` (or use
  `lock_in.decision_evidence_verification_disposition`/published contract).
  Claim-only, legacy, synthetic, retrospective events remain ineligible for
  activation. Contract/fixtures published to shared dir above; seam documented
  in contract `handoff.B05`.
- **B07:** consume `lock_in.decision_evidence_verification_disposition` /
  decision evidence fields; preserve original claim/record times and append-only
  evidence history; migration only downgrades pre-v2 declarations and never
  rewrites decision rows or historical as-of payloads; later verified
  corrections append as latest authoritative revision. No B07 track files were
  edited.
- **Remaining data blocker (not engineering):** the shared provider-export
  fixture only exercises the verification path; it is synthetic and never
  counts as real evidence. Main/production still lacks genuine independently
  verified contemporaneous Lock-In decisions/artifacts, so the real prospective
  sample/release gate remains unpopulated and all candidates stay inactive.
