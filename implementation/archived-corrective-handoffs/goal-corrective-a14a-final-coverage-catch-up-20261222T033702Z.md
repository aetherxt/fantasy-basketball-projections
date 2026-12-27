# A14a — Final coverage and catch-up

- Track: `fantasy_projections-track-goal-corrective-a14a-20261221-022627`
- Report timestamp: `2026-12-22T03:37:02Z`
- Contract: `a14a-final-coverage-1`
- Schema version: `1` (`a14a_final_coverage`)
- Patch: `implementation/goal-corrective-a14a-patch-20261222T033702Z.diff`
- Baseline DB: `.../fantasy-projections-baseline-goal-corrective-20261221-022627/data/player-projections.sqlite3` (unchanged SHA-256 `28b9d07a1a2c5fe6a1c858c5ba2374b116fd650cbea5a48286b108bc3926a1c7`, 77,225,984 bytes)

## What changed

A14a adds an owned final-coverage module plus the minimal refresh/archive/CLI seams:

- **`fantasy_projections/final_coverage.py` (new)**
  - Idempotent migration for four compact tables, called from `service.connect()`:
    - `final_game_coverage` — stable game identity/schedule revision/status, `verified_final`, `box_complete`, `dnp_status_complete`, `player_coverage_complete` tracked separately; required/available/missing player IDs; per-source final revision/knownFrom/observedAt/payload hash; unresolved reasons; optional period/closing/discipline/team evidence status and gaps; stale/previous-attempt state.
    - `final_player_coverage` — per-player documented status/result state (`result_evidence.classify_result` + `map_source_status`), box completeness, optional evidence status, unresolved reason, evidence fingerprint, observation/known-from provenance.
    - `final_source_observations` — provider/source revision, observation/availability timestamps, required/available/missing partitions, attempt count, failure error/details and last-success provenance for official finals and archive seasons.
    - `final_retry_backlog` — persistent pending/resolved/postponed/cancelled/not-due state, priority/priority class, attempt counter, first-pending/last-attempt/last-error, required/available players and resolution.
  - Coverage completeness is never inferred from the existence of one appearance row. A verified final/archive source observation is required in addition to complete box and documented player/DNP coverage.
  - Schedule assessment scans every game in the latest schedule (no two-day/12-game missing-final window): postponed and cancelled games are recorded distinctly; past-due games without a verified final become pending `missing_final`; final-schedule games without a verified official final become pending `missing_official_final`; changed date/team identity marks stale; previous failures stay retryable.
  - Priority order: saved Lock-In decision games (400), recent roster/snapshot games (300), missing official final (240), past-due missing final (230), stale/changed (220), previous failure (200), other coverage gap (180).
  - Official final validation requires final `gameStatus=3`, matching game/team identity, both team status rosters present/non-empty, every player status documented (`played=1` or `played=0` via A17a `map_source_status`), complete/reconcilable box counts via A17a `sources.final_box_records`, and no omission of previously required players. A malformed/incomplete status roster or missing counts is rejected atomically and leaves prior good rows untouched.
  - Official final rows are reconciled against any existing richer row before writing: A02a `periods.merge_archive_row` preserves compatible quarter/period evidence; closing is preserved for a box-only provider when still compatible with authoritative totals; discipline `tf`/`ff` is preserved when compatible. Only groups contradicted by new authoritative totals are invalidated (recorded in `evidence_summary.reconciliation` and optional gaps).
  - Official final writes go through A13a's revision-aware `service._save_appearances`/`revision_store.save_appearances` inside a unit savepoint; appearance data, coverage, player rows, source observation and backlog resolution commit/roll back together. Failure provenance and pending state are recorded outside the rolled-back unit.
  - Archive imports validate rows before writing, update coverage/player rows/source observation in the same season savepoint, qualify success as `partial` when a required partition (`player_game_logs` or `team_game_logs`) is missing, and persist failure provenance outside the rolled-back archive unit. Historical archive skip now requires a settled (`ok`) archive observation; current-season archive behavior is unchanged.
  - Bounded catch-up (default `batch_limit=12`) processes pending games by priority and persists truthful counts when more remain. Complete official-final games can be re-validated (bounded recheck) when no required backlog is pending and the refresh origin has advanced; same-origin retry is a no-op. `mark_stale` / `force_games` explicitly requests re-verification.
  - Reconciliation hook in `service._save_appearances` applies the same group reconciliation to archive/other box-only updates (preserving compatible period/closing/discipline evidence; invalidating when an archive event stream contradicts old closing evidence).

- **`fantasy_projections/service.py` (A14a slice)**
  - Imports `final_coverage`; `connect()` runs `final_coverage.migrate(db)`.
  - `_import_archive` validates rows, runs data+coverage+observation inside a savepoint, records success/partial/failure provenance, and adds `sourceRevision`/`finalCoverage` to stored archive metadata.
  - `_catch_up_finals` is now a coverage-aware wrapper over `final_coverage.catch_up_finals`; `_refresh_focus_players` supplies roster priority IDs.
  - Explicit refresh passes all parsed schedule games and the schedule revision to catch-up; offline returns `status="saved"` after syncing coverage with no network calls.
  - Snapshot completeness requires no pending final backlog.
  - New read/repair APIs: `service.final_coverage_audit(db, game=None, now=None)`, `service.mark_final_coverage_stale(db, game_ids, reason=..., now=...)`.

- **`fantasy_projections/__main__.py`**
  - New `final-coverage-audit [--game GAME]` CLI command exposing coverage counts, unresolved/optional-gap counts, source observations and pending backlog items.

- **`fantasy_projections/test_final_coverage.py` (new, 17 tests)**
  - Covers all required acceptance cases: one-player-known final; two-team incomplete status roster; final older than two days; missing past-due results; backlog over 12 with priority/bounded batches; official correction after initial final with old revision preserved; missing box vs optional unverified discipline; verified DNP vs absent row; archive richer PBP compatible preservation and conflicting invalidation; archive box-only preservation of period/closing; failure after a stage wrote with rollback/retry for official final and archive; partial batch success; archive partial partition; postponed/rescheduled; schedule change/stale re-verification; migration preservation; CLI/audit; and controlled official-shape catch-up through the ordinary explicit `service.refresh` entry point.

## Tests and verification

All commands were run with the pinned venv `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python` and `OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2` in the isolated integrated dependency copy (A13a + A02a + A17a composed + A14a).

- `py_compile`: A14a/track files and integrated service/sources/final_coverage passed.
- Dependency regression tests (`test_revision_store`, `test_periods`, `test_result_evidence`): **45 passed**.
- A14a acceptance tests (`test_final_coverage`): **17 passed**.
- Full suite (21 test modules): **529 tests**, only the two pre-existing baseline failures remained:
  - `test_form_replay.ReplayRunnerTest.test_run_replay_short_circuits_unavailable_holdout_without_fitting` (baseline predeclaration fixture SHA mismatch)
  - `test_ml_components_real.RealComponentsIntegrationTests.setUpClass` (missing copied Part II fitted head artifacts in baseline)
- Patch applicability: `git apply --check` against a fresh read-only baseline copy passed cleanly.

## Restored-DB demonstration and coverage/backlog report

Using a writable restored copy of the baseline DB (42,546 appearance rows and 10 snapshots preserved; migration idempotent):

- **Controlled official-shape catch-up through ordinary explicit refresh:** ran `service.refresh(...)` in the integrated tree with controlled schedule/box-score responses and restored DB league inputs, and also ran the normal refresh catch-up entry point (`service._catch_up_finals`) directly against the full restored copy. The controlled response was built from the existing archived rows for real completed game `0022600367` (26 players: 22 played, 4 documented DNP/DND; no fabricated stats), using the exact endpoint `/liveData/boxscore/boxscore_0022600367.json`.
  - Request log: schedule endpoint + `boxscore_0022600367.json`.
  - Result: `recentFinals.status="ok"`, `games=1`, `requested=1`, `processed=1`, `pendingAfter=0`; snapshot saved.
  - Target coverage: `coverage_status="complete"`, `verified_final=1`, `box_complete=1`, `dnp_status_complete=1`, required/available players all 26, `final_source="nba_final_box"`, `final_revision="nba_final_box:fa2c34d7895d8b79"`, `final_known_from="2026-12-22T12:00:00+00:00"`, optional gaps `period:missing`, `closing:missing`, `discipline:unverified` (box-only source).
  - Source observation: `status="ok"`, `row_count=26`, `attempts=1`, observed/known/available timestamps all `2026-12-22T12:00:00+00:00`, payload hash `fa2c34d7895d8b79b4845b39907a55dc09deff5d3a21d29ee37d0389694263a1`.
- **Real source reachability:** direct HTTP attempts to `cdn.nba.com` schedule and box-score endpoints returned **HTTP 403 Forbidden** in this environment; those real remote sources are unreachable here. No real remote finals or injury-report editions were imported or invented.
- **Honest full-cached-schedule offline assessment of the restored DB** (`1230` scheduled games):
  - Coverage: `1 complete`, `433 incomplete`, `796 scheduled/not due`.
  - Persistent pending backlog: `433` (`381` `missing_official_final`, `52` past-due `missing_final`; `52` also lack schedule team identity in the cached schedule); `796 notDue`; `1 resolved`; oldest pending date `2026-10-20`; all 433 pending prioritized as `recent_roster` by the latest snapshot/roster context.
  - Unresolved reasons: `missing_final: 52`, `missing_official_final: 381`, `missing_team_identity: 52`.
  - Optional gaps recorded separately: `closing:missing: 434`, `period:partial: 375`, `period:missing: 59`, `discipline:unverified: 151`, `discipline:missing: 52`, `team:missing: 52`.
  - Observations: 1 ok official-final unit after controlled catch-up.
  - Recheck pending: 1 complete official-final game awaiting future-origin bounded revalidation.

## Handoff, apply order and integration seams

Dependencies are read-only and are **not** included in this track/patch:

1. Apply **A13a** (`revision_store.py`, appearance/team revision writer, refresh savepoint/deferred commit).
2. Apply **A02a** (`periods.py`, period audit/backfill, archive period metadata and savepoint merge; resolve its service.py conflict with A13a as in the dependency-composed tree).
3. Apply **A17a** (`result_evidence.py`, shared classifier, `sources.final_box_records`/`load_archive` status seams; sources import both `periods` and `result_evidence`).
4. Apply this **A14a patch** (baseline-relative; files: `fantasy_projections/final_coverage.py`, `fantasy_projections/test_final_coverage.py`, `fantasy_projections/service.py`, `fantasy_projections/__main__.py`). Because `service.py` is edited by several tracks, merge the A14a `service.py` hunks onto the dependency-composed `service.py` rather than blindly overwriting:
   - Keep A13a/A02a `_save_appearances`/`_savepoint`/revision writer, and keep the A14a `final_coverage.reconcile_row` hook before writing (period/closing/discipline group preservation/invalidation).
   - In `_import_archive`, keep A02a period metadata + A13a season savepoint/commit suppression, and wrap validation, `final_coverage.record_archive_success`/`record_archive_failure`, and source/coverage metadata inside the same season savepoint.
   - Keep A14a `final_coverage` import/migration in `connect()`, `_refresh_focus_players`, `_catch_up_finals` wrapper, `_refresh_build` schedule/revision/focus plumbing and backlog-aware state completeness, and audit/repair wrappers.
   - In `sources.py`, retain both A02a `periods` and A17a `result_evidence` imports (A14a consumes `sources.final_box_records` and classifier mapping).
   - In `__main__.py`, retain A02a `period-audit` and A14a `final-coverage-audit` commands side by side if both are present.
- Expected runtime APIs: `final_coverage.migrate`, `sync_schedule_coverage`, `catch_up_finals`, `apply_official_final`, `record_game_failure`, `validate_archive_rows`, `record_archive_success`, `record_archive_failure`, `archive_source_settled`, `mark_stale`, `audit`; service wrappers `final_coverage_audit`, `mark_final_coverage_stale`.
- Manual refresh only; no activation, scoring/default changes, Lock-In strictness changes, or retention pruning changes were made. Raw PBP remains temp-only; only compact normalized rows/evidence are persisted.
- Temporary work trees and demo DBs were removed after verification; the baseline DB was not modified.
