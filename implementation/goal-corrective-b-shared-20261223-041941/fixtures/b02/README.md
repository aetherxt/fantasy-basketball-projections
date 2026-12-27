# B02 shared fixtures and contract — historical final completion

Synthetic-only engineering contract/fixture handoff for B02 (Version official
final completeness and historical reads). **No record here is real coverage,
prospective evidence, or release-gate data.** No model activation, scoring
change, default change, pruning default change or raw PBP retention change is
authorized or implied.

## Files

| File | Purpose |
| --- | --- |
| `b02_completion_history_contract.json` | Machine-readable schema/migration/resolver/consumer contract, interval and conflict rules, B07/B05 handoff |
| `b02_completion_timeline_fixture.json` | Dec 2 apply, Dec 3 read, Dec 4 identical re-fetch, Dec 5 played→DNP correction, Dec 6 read; exact state revisions, intervals, completion and history lookup outputs |
| `b02_legacy_migration_fixture.json` | Conservative v1→v2 legacy migration rows, backfill flags/availability basis, resolver expectations, repeat migration counts |
| `b02_edge_cases_fixture.json` | Partial player coverage, canceled/postponed/rescheduled/unknown/stale states, same-timestamp conflict, archive identical retry |

Manifest: `manifest/b02-final-completion-history-manifest-<UTC>.json` (+
`.sha256`) under the shared root.

## Schema / migration (v2)

- Contract `b02-final-coverage-history-2`, schema version `2`, migration name
  `b02_final_coverage_history`.
- Adds `final_game_coverage_revisions` and
  `final_player_coverage_revisions` with half-open
  `[available_from, available_until)` intervals, deterministic `state_revision`
  and material `state_digest`, observed source ID/digest, completeness fields,
  `change_reason`/`change_details`, and explicit `legacy` /
  `availability_known` / `availability_basis` flags.
- Adds `final_coverage_conflicts` for rejected same-timestamp/out-of-order
  coverage states.
- Existing `final_game_coverage`, `final_player_coverage`,
  `final_source_observations` and `final_retry_backlog` shapes/APIs are
  preserved. Existing v1 rows are backfilled once; repeated migration is a
  no-op and never duplicates states.
- First verified availability (`final_known_from`, `available_from`,
  `final_source_observations.known_from`) is separate from freshness/attempt
  bookkeeping (`final_observed_at`, `last_success_at`, `last_attempt_at`,
  `attempts`, observation `observed_at`).
- An identical verified final + per-player manifest updates freshness/attempt
  counters only: original interval, `final_known_from`, completion revision and
  payload hash are preserved. A material correction closes the predecessor
  interval and appends game plus changed per-player state revisions; stale,
  incomplete, failed and corrected DNP states remain in history. Re-verifying
  the same verified state after a stale/failed interval appends a new interval
  but restores the original first `final_known_from`.
- Conflicting verified state at an existing availability instant raises
  `FinalCoverageError(code='final_coverage_same_timestamp_conflict')`, records
  `final_coverage_conflicts`, and leaves the previous state/current row intact.

## As-of resolver (B07 / B05)

`fantasy_projections.final_coverage.FinalCoverageResolver(db)`:

- `resolve_game(game_id, as_of)` — game coverage state known at `as_of`.
- `resolve_player(game_id, player_id, as_of)` — player completion state known
  at `as_of`.
- `resolve_players(game_id, as_of)` — map of player states known at `as_of`.
- `resolve(game_id, player_id, as_of)` — combined completion with
  `blocksScoring` / `completionReason` / `playerCoverage`.

Module wrappers: `resolve_at`, `resolve_game_coverage_at`,
`resolve_player_coverage_at`, `coverage_history` (raw interval audit).
Legacy-compatible seam retained:
`final_resolution.final_completion_at(db, game_id, player_id, as_of)`.

Rules:

- Select only state with `available_from <= as_of < available_until` (open
  interval when `available_until` is null). Never substitute a later completion
  for an earlier pending observation. No state known by `as_of` but a future
  verified state exists → earlier cutoff blocks with
  `verified_completion_not_yet_observed`; history consumers skip future states.
- Verified state requires `verified_final=1 and stale=0` and a known completion
  timestamp `<= as_of`; a missing/unavailable required player at `as_of` blocks
  with `verified_final_missing_player_status`.
- As-of output hides future interval closure (`availabilityUntil=null`); raw
  interval closure remains available through `coverage_history`.
- Minimal/legacy schemas without revision tables fall back conservatively to
  the current row and report `legacy=true` / explicit unknown availability.
- B07 consumes `final_resolution.final_completion_at` /
  `final_coverage.resolve_at` unchanged; identity fields include
  `stateRevision`/`coverageRevision`, `finalKnownFrom`, `finalSource`,
  `finalRevision`, `availabilityFrom/availabilityKnown/availabilityBasis`,
  `legacy`, `verifiedFinal`, `blocksScoring` and `playerCoverage`.
  `verifiedCompletion.availabilityUntil` is null in as-of output and must not
  make exact historical replay non-idempotent.
- B05 weekly event export can include the `verifiedCompletion` provenance
  mapping above: verified final grading with canonical grade/result/evidence
  revision, `verifiedFinal=true`, `gradeStatus=graded`; DNP resolves
  `status=dnp`, `resultState=verified_dnp`, `realizedFpts=null`, `beat=null`
  (never a fabricated zero).

## Consumer behavior

- `history_window._final_coverage_lookup(db, as_of, game_ids)` uses the shared
  resolver and returns only `knownAtCutoff` states with per-player states and
  `completionPending`.
- `history_window.resolve_history_window` applies that as-of evidence to
  appearance and team-game windows: completion pending, unavailable player
  status, partial player coverage or coverage/status conflict downgrades to
  `missing_outcome` with null minutes/FPTS (never zero); stale coverage publishes
  `FINAL_COVERAGE_STALE`; canceled/postponed/scheduled/in-progress/unknown
  coverage excludes team games when verified schedule context is absent; entries
  expose `finalCoverage`/`playerFinalCoverage` and the window/source exposes a
  `finalCoverage` summary.
- `service.player_history`, `model.history` and
  `thresholds.history_statistics(..., db=db)` share the same resolution.
- `scorecard` remains stable across identical final re-fetch and removes the
  record/audits nonappearance on a verified DNP correction.

## Integration notes

- B01 owns observation-time appearance/team reconciliation and predecessor
  provenance in `service.py`/`revision_store.py`/`final_coverage.py`; B02 owns
  final-coverage schema v2, revision writers/resolver and history consumers.
  Reconcile B02's `final_coverage.py` hunks after B01's `reconcile_row` /
  `apply_official_final` provenance hooks rather than overwriting them.
- B08 owns live injury/report disposition only; `service.py` has no B02 source
  change (B02 changes `final_coverage.py`, `final_resolution.py`,
  `history_window.py`, `thresholds.py`, `model.py` and tests).
- Run `final_coverage.migrate(db)` twice on a restored copy; verify existing
  rows/snapshots, `PRAGMA quick_check` and `foreign_key_check` (B02 verified on
  a byte copy of the frozen baseline DB; baseline hash unchanged).
