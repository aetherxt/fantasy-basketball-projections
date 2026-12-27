# C09 — Shared canonical final completion / grade label contract

Assignment: **C09** (second post-merge corrective goal), run stamp
`20261223-180348`. Contract version: `c09-final-completion-grading-1`.
Machine-readable companion: `contract/c09-final-completion-grading-contract.json`.

## Scope and baseline

Baseline DB SHA-256:
`0b3f8b7a8205bc03312904da81fcfafc675606450a8d447ca5ff39330f621987`;
main raw DB SHA-256:
`a5f342656247c9b13bef61624edf07a6d06453a551af69b5c4ab7b5f8128418e`;
plan SHA-256:
`4be4d68565b7d3b95990f45347c1b4dd916f9d2cb600454d2fe325997d0c9ac8`.
All fixtures are **synthetic temp-SQLite contract only** and never count as
real evidence. No scoring/default/activation change; strict Lock-In
`FPTS > scoreToBeat`, Sleeper bonuses, official Doubtful/Out zero,
refresh-on-request, pruning off by default and raw-PBP temp-only remain
unchanged.

## Public helpers (`fantasy_projections.final_resolution`)

1. `resolve_completion_for_grading(db, game_id, player_id, as_of, *, allow_failed_refetch_fallback=True)`
   – canonical B02 completion selection with explicit state labels and
   surface reason/revision. Returns top-level `completionState`,
   `blockKind` (`none`/`pending`/`unavailable`), `reason`,
   `eligibleForGrading`, `legacy`/`legacyAbsent`/`legacyCoverage`,
   `failedRefetchFallback`, `completion` (B02 as-of fields),
   `verifiedCompletion` (Lock-In-compatible keys plus C09 additive labels)
   and `surfaceRevision` (`stateRevision`, `coverageRevision`,
   `finalRevision`, `availabilityFrom`, `failedAttemptStateRevision`).
2. `completion_check_at(db, game_id, player_id, as_of, *)`
   – compact consumer hook normalized for C10a/C13/C15/C16/C04/C05:
   `blocksScoring`, `eligibleForGrading`, `blockKind`, `completionState`,
   `reason`, `checked`, `present`, `verifiedFinal`, `legacy`,
   `legacyAbsent`, `legacyCoverage`, `finalKnownFrom`, `finalKnownAt`-style
   `knownAtCutoff`/`futureKnown`, `finalSource`, `finalRevision`,
   `coverageStatus`, `playerCoverage`, `stateRevision`, `availability*`,
   `failedRefetchFallback`, `surfaceRevision`.
   Consumers must gate on `eligibleForGrading`/`blockKind`; `blocksScoring`
   preserves the underlying B02 resolver flag exactly.
3. `resolve_grading_evidence_at(db, *, game_ids=None, requested_game_id=None, resolved_game_id=None, player_id, as_of, scoring_weights=None, allow_failed_refetch_fallback=True, schedule_resolution=None)`
   – canonical requested/rescheduled game and player, as-of appearance
   revision (`resolve_appearance_at`), completion selection, coverage /
   appearance mismatch detection, shared A17a/A17b classification and grade
   labels. Returns `gradingAllowed`, `blockKind`, `reason`, `resultState`,
   `gradeAvailability`, `gradeStatus`, `scoringEvidenceStatus`,
   `scoringEvidenceReason`, `authoritativeFpts`, `provisionalFpts`,
   `computedFpts`, `classification`, `evidence`, `appearance` (including
   `revisionId`, `bodySha256`, `rawBodySha256`, `knownFrom`, `resolutionStatus`),
   `verifiedCompletion`, `mismatch`, `surfaceRevision`.

## Completion state mapping

| State | blockKind | reason | Eligibility / scorecard classification |
| --- | --- | --- | --- |
| `complete` | `none` | `null` | eligible; classifier decides authoritative/provisional/DNP |
| `complete_failed_refetch_fallback` | `none` | `null` | eligible using earlier still-valid verified state; failed attempt recorded in `failedRefetchFallback` |
| `complete_legacy` | `none` | `null` | eligible with explicit legacy completion |
| `absent_legacy` | `none` | `null` | eligible with explicit legacy absence (`legacyAbsent=true`) using valid appearance evidence (also applied to an unobserved future non-final placeholder state) |
| `pending_completion` | `pending` | `verified_completion_not_yet_observed` | not eligible; `resultState=missing_final`, `gradeAvailability=pending_missing_final`; never grade future final |
| `pending_player_coverage` | `pending` | `verified_final_missing_player_status` | not eligible; pending with exact state/final revision |
| `pending_other` | `pending` | resolver reason | not eligible; pending |
| `stale` | `unavailable` | `verified_final_stale` | not eligible; unavailable; prior current grade invalidated in audit |
| `incomplete` | `unavailable` | `verified_final_incomplete` | not eligible; unavailable |
| `failed` | `unavailable` | `verified_final_failed` | not eligible only when no earlier verified state exists |
| `not_final` | `unavailable` | `verified_final_not_complete` | postponed/cancelled/scheduled/unknown coverage |
| `unverified` | `unavailable` | `verified_final_unverified` | explicit non-legacy unverified final |
| `legacy_unverified` | `unavailable` | `verified_final_legacy_unverified` | legacy coverage row not verified |

Coverage/appearance mismatch reasons (`blockKind=pending`,
retry when reconciled, exact evidence in `mismatch`):
`coverage_appearance_revision_mismatch` (appearance `knownFrom` later than
verified completion `finalKnownFrom`),
`coverage_appearance_status_mismatch` (coverage canonical status disagrees
with appearance classification), `coverage_appearance_missing` (verified
player coverage says available but no appearance revision is observable at
cutoff).

## Time semantics

- `asOf` / `evaluationCutoff` binds appearance revision, B02 completion
  state and actual schedule identity (inclusive availability). Default for
  current scoring is the actual evaluation clock.
- `recordedAt` / `evaluationExecutedAt` records true wall-clock execution
  time; it is never backdated to a historical cutoff.
- `scorecard()` and `evaluate()` are read-only historical views by default
  (`readOnly=true`, `historicalView=true` when cutoff precedes execution) and
  never write scorecard/grid/audit rows. `update_scorecard()` persists grades
  and audit history; `as_of` (or the existing `now` seam) selects evidence
  while true execution time is stored in records/audit.
- CLI: `scorecard`/`evaluate --as-of <ISO>`; HTTP API:
  `/api/v1/leagues/{league}/scorecard?asOf=<ISO>` and `/evaluation?asOf=<ISO>`.

## Scorecard / evaluation integration

- `_resolve_revision_outcome` uses `resolve_grading_evidence_at` before any
  authoritative grade. Completion-blocked outcomes never write a current
  `scorecard_records` row; pending finals increment `pendingFinalsExcluded`,
  explicit unavailable coverage increments `unavailable*` / invalidates
  current records, and prior grades remain only in append-only
  `scorecard_grade_audit` (`removed_unknown_evidence` for pending/mismatch,
  `invalidated_completion_evidence` / `unavailable_completion_evidence` for
  explicit stale/incomplete/failed/unverified coverage).
- New additive report fields in scorecard/evaluate/update: `completionBlocked`,
  `completionBlockedByReason`, `completionBlockedRevisions`,
  `pendingCompletionByReason` (and update-line
  `pendingCompletion`/`pendingCompletionRevisions`), with exact
  `verifiedCompletion`/state/final revisions.
- Threshold grid reconstruction (`_grid_for`) resolves each historical
  appearance as-of the grid cutoff through the same contract and excludes
  completion-blocked rows. Retention protection (`retention.run_maintenance`)
  uses the same selection so draws for blocked/mismatched finals remain
  protected.
- Existing result hash semantics are preserved: `result_hash` is the SHA-256
  of the selected stored appearance body blob (the historical revision at an
  as-of cutoff), while `appearance.bodySha256` exposes the semantic digest and
  `appearance.revisionId` the A13a revision ID.
- Date filters remain applied after schedule resolution and revision
  selection; resolved game identity records the requested game ID in saved
  columns while appearance/completion lookup follows verified rescheduled
  game IDs.

## Consumer handoff

- **C04**: resolve weekly event final/grade eligibility through
  `resolve_grading_evidence_at` / `completion_check_at`; exclude
  blocked/stale/mismatch outcomes from authoritative decisions, preserve exact
  state/final revisions and DNP-vs-missing distinction.
- **C05** (coordination handshake): share the two-time contract (`asOf`
  evidence cutoff vs true execution `recordedAt`, read-only historical view
  default) and use `completion_check_at` for historical decision grading.
  C05 keeps ownership of `lock_in.py` and result ordering/dedup; C09 does not
  edit `lock_in.py`. Where Lock-In needs the explicit stale/disputed/mismatch
  distinction, call `completion_check_at`/`resolve_grading_evidence_at`
  instead of relying only on `blocksScoring=false`.
- **C10a**: use `completion_check_at` (or `completion_check` hook) and
  `resolve_grading_evidence_at` for label pending/completion eligibility;
  authoritative labels require `eligibleForGrading` and verified
  played/scoring evidence; completion-blocked labels stay pending and are
  never backdated.
- **C13**: bind fit-case outcome eligibility and timing through
  `completion_check_at` at exact fit cutoff; record exact state/final
  revisions for stale/incomplete/mismatch exclusions.
- **C15a/C15b**: consume shared completion eligibility/appearance provenance
  for participation vs score availability; blocked/mismatched rows stay
  pending/missing_outcome with null minutes/FPTS, never DNP or zero.
- **C16a/b/c**: use `resolve_grading_evidence_at`/`completion_check_at` for
  replay label eligibility and score evidence; preserve pending/unavailable,
  DNP, provisional and authoritative cohorts and cutoff-specific metrics.

## Limitations / real evidence

Main has zero final-coverage rows and no genuine official final/archive
refresh was performed; all behavior here is synthetic/fixture-proven only.
No real predictive validation, release gate or activation claim is made.
Genuine final coverage remains required for real evidence runs.
