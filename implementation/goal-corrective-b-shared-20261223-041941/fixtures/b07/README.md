# B07 shared fixtures and contract (synthetic-only)

Assignment B07 — historical decision finalization idempotence, cutoff/recording
separation and duplicate audit. Everything here is engineering contract /
synthetic fixture material; **no record is real evidence or release-gate data**.

## Files

| File | Purpose |
| --- | --- |
| `result-idempotency-contract-20261223.json` | Machine-readable result/cutoff/idempotency schema, API/CLI, ordering, transaction, B02/B06 handoff contract |
| `result-idempotency-contract-20261223.md` | Human-readable contract summary |
| `audit-repro-historical-replay-20261223.json` | Audit defect fixture: Dec 12 grade 20, Dec 13 correction 25, repeated Dec 12 finalize |
| `legacy-corrupted-duplicates-20261223.json` | Legacy corrupted duplicate row retention + audit + later dedup fixture |
| `replay-modes-concurrency-edges-20261223.json` | Read-only vs persisted replay, strict tie/loss, UTC equivalence, DNP clear/restore, pending/scoring/expired, concurrency, B06 evidence revision, B02 repeated-final handoff |
| `SHA256SUMS` | Checksums for these shared fixture files |

## Implementation / patch

Focused source patch and report are in the B07 track's `implementation/`
directory:

- `implementation/goal-corrective-b07-historical-finalization-idempotence-<UTC>.md`
- `implementation/goal-corrective-b07-patch-<UTC>.diff`

Tests added: `fantasy_projections/test_b07_finalization_idempotence.py`
(10 tests: audit repro, read-only/persisted replay, strict tie/loss/UTC,
DNP clear/restore, pending/unknown/scoring/expired, legacy duplicate audit,
concurrency/retry, B06 evidence revision, CLI current/as-of, B02 integration).

## Integration notes for the coordinator

- B07 `lock_in_migrations.ensure_result_schema(db)` is additive/idempotent.
  B06's schema v3 and B07's result schema v1 touch the same module; keep the
  higher migration schema version, call both B06 evidence migration and
  `ensure_result_schema(db)` from `migrate(db)`, and retain both return
  metadata key sets.
- `lock_in.py` / `__main__.py` both have additive B06 and B07 hunks; B07's
  hunk replaces the finalize/result-writing block and adds `grade_as_of`,
  `result_audit`, `as_of` list filtering and finalize/grade-as-of CLI flags.
  B06's evidence/verification changes are in the import/classification half;
  a dry-run merge was verified against the B06/B02 tracks during B07
  development (all B07 + B06 lock-in/finalization/prospective tests passed).
- B02 `final_resolution.final_completion_at` / `final_coverage.resolve_at`
  contract is consumed unchanged. `verifiedCompletion.availabilityUntil`
  interval closure is excluded from canonical result identity so exact
  historical replay remains idempotent after later corrections.
- No model activation, scoring-rule change, refresh behavior change, pruning
  default change or production database migration was performed in B07; all
  write probes used temporary copies under `/tmp/opencode/`.
