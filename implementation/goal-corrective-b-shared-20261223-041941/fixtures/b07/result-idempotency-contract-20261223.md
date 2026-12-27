# B07 result cutoff / idempotency contract (synthetic contract fixture only)

Engineering contract published by assignment **B07** for integration, B02/B06
consumers and B05 gate handoff. All fixture data in `fixtures/b07/` is
**synthetic-only** and never counts as real evidence, release-gate data or
prospective sample.

Machine-readable contract:
`fixtures/b07/result-idempotency-contract-20261223.json`.

## Defect corrected

After a Dec 12 grade (20 points) and Dec 13 official correction (25 points),
repeated `finalize(now=Dec12)` compared only against the global latest result
and appended duplicate historical rows with invented microsecond `recordedAt`
timestamps (four rows instead of two). B07 separates the historical evidence
cutoff from the true execution/recording time, deduplicates by canonical
decision + grade/evidence revision, makes exact repeats idempotent even after
later corrections, and orders/supersedes results by evidence cutoff.

## Row schema and migration (result schema v1)

Existing `lock_in_decision_results` keeps its original
`PRIMARY KEY(decision_id, recorded_at)` and all existing rows unchanged.
Additive columns only:

| Column | Meaning |
| --- | --- |
| `finalization_cutoff` | UTC evidence cutoff used to resolve the grade |
| `result_identity` | `b07-result-idempotency-1:<sha256>` canonical decision + grade/evidence revision key |
| `result_mode` | `current`, `historical_replay`, or `legacy_unknown` |
| `cutoff_source` | `requested`, `execution_time_default`, or `legacy_*` inference |
| `result_revision` | append-only ordinal for new rows |

A partial unique index `lock_in_decision_results_identity` on
`(decision_id, result_identity) WHERE result_identity IS NOT NULL` provides
deterministic concurrent conflict handling.

`lock_in_decision_result_audit` (append-only) records legacy duplicate rows
(`corrupted_duplicate_historical_replay` when the duplicate differs from its
original only by an invented microsecond offset, otherwise
`duplicate_canonical_result_retained`). Original corrupted rows are **retained
in place**, never silently deleted.

`lock_in_migrations.ensure_result_schema(db)` is idempotent and additive.
The isolated B07 patch leaves legacy `SCHEMA_VERSION` unchanged (`2`);
coordinator integration with B06 schema v3 should keep the higher schema
version and call `ensure_result_schema(db)` from the merged `migrate(db)`
(plus commit). Result schema version remains `1` independently.

## Cutoff vs execution time

- `now=` is the historical **evidence cutoff**. `now=None` defaults the
  cutoff to the real execution time captured before resolution.
- New rows store the **true UTC wall-clock execution/recording time** in
  `recorded_at`; it is never derived from the cutoff and no microsecond
  timestamp is manufactured for historical replay.
- Returned views expose `finalizationCutoff` / `evidenceCutoff`,
  `requestedCutoff` / `evaluatedCutoff`, `finalizationCutoffSource`,
  `recordedAt`, `executedAt` (`null` legacy/read-only), `recordedTimeSemantics`,
  `computedAt`, `resultIdentity`, `resultMode`, `resultRevision`.
- Legacy rows expose inferred cutoff (`legacy_recorded_at_inferred`),
  `recordedTimeSemantics=legacy_recorded_at`, `executedAt=null`, original
  `recordedAt` untouched.
- Equivalent UTC representations (`Z`, `+00:00`, offset) normalize to one
  microsecond-precision UTC cutoff.

## Dedup, replay and ordering

1. Result identity is the canonical decision + grade/evidence revision with
   applicable cutoff semantics. Record metadata, additive coverage,
   B02 `availabilityUntil`/interval-end closure metadata, and legacy A18b
   additive keys (only when comparing a pre-A18b stored row) are excluded.
2. Dedup searches the **whole stored history**. Any exact repeat returns the
   matching stored row with `appended=false, changed=false, persisted=true`,
   `historicalReplay=true` when the requested cutoff is earlier than the
   latest stored cutoff, and the original stored `recordedAt`.
3. Out-of-order historical replay with no matching stored row is **read-only by
   default**: `appended=false, persisted=false, resultMode=as_of_read_only,
   recordedAt=null, computedAt=<real time>, finalizationCutoff=<requested>`.
   With `persist_replay=True` it appends **at most one** distinct
   `resultMode=historical_replay` row at the true execution time.
4. Ordering is by effective `finalizationCutoff` ascending, then new
   `resultRevision` / legacy `recordedAt`, then execution time. `latestResult`
   is the last entry, so a later-recorded historical replay never replaces a
   later authoritative current grade.
5. `list_decisions(..., as_of=ISO)` filters by effective cutoff and labels
   `authoritativeAsOf`, `hiddenFutureResultCount`, `totalResultCount`.

## API / CLI

- `lock_in.finalize(db, decision_id, *, now=None, resolver=None, persist_replay=False)`
- `lock_in.grade_as_of(db, decision_id, *, now=None, resolver=None)` —
  read-only as-of grade labelled `gradeMode=as_of_read_only`, `persisted=false`,
  `recordedAt=null`, `finalizationCutoff`, `computedAt`, optional stored-match
  metadata.
- `lock_in.list_decisions(..., as_of=None)`
- `lock_in.result_audit(db, *, decision_id=None)`
- CLI: `lock-in finalize --decision-id ID [--as-of ISO] [--persist-replay]`,
  `lock-in grade-as-of --decision-id ID [--as-of ISO]`,
  `lock-in list ... [--as-of ISO]`.

## B02 / B06 / B05 handoff

- **B02:** lock-in resolution consumes `final_resolution.final_completion_at`
  backed by chronological final-coverage revisions. Identical final re-fetch
  keeps original availability; a real correction resolves differently at later
  cutoffs; plain completion interval closure (`availabilityUntil`) does not
  make an exact earlier replay look like a new grade. Fixture
  `test_b07_finalization_idempotence.test_b02_repeated_identical_final_fixture_integration`
  runs the Dec 2 / Dec 4 identical / Dec 5 correction contract and skips with
  an explicit reason only while B02 is absent.
- **B06:** finalize/grade_as_of consume B06 decision evidence fields and
  optional `lock_in.decision_evidence_verification_disposition(decision)`,
  additively expose `evidenceVerificationDisposition` and verification fields,
  and include enriched `decisionEvidence` in canonical identity so evidence
  revisions/reclassification append a distinct result revision without
  rewriting prior rows. Claim-only assertions remain unverified under B06.
- **B05:** immutable result/evidence cutoff history and disposition fields are
  available for gate consumers; B07 changes no gate criteria or activation.
- **B08:** no injury/refresh behavior changed; `retention.py` pending-decision
  latest-result selection prefers `finalization_cutoff` when present and falls
  back to legacy `recorded_at`.

## Preserved invariants

Strict `FPTS > scoreToBeat` (ties/losses do not beat), official Doubtful/Out
zero, Sleeper bonuses, refresh-on-request, pruning off by default, raw PBP
temporary-only, default model/released forecast unchanged, experimental
candidates inactive. Pending, expired-snapshot, verified-DNP-clears-grade,
unknown/corrupt, provisional-discipline, unavailable-scoring, changed-boundary
and disputed/reschedule semantics are preserved; all writes are transactional
with deterministic conflict handling.
