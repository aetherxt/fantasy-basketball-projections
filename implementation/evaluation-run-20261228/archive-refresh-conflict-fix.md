# Archive/final-coverage refresh conflict fix (2026-12-28)

**Status:** code fix committed (`a745c60`); targeted regression tests pass and
the full live-source preparation refresh completed successfully from an
isolated main-DB copy. The subsequent rehearsal-only serving smoke is recorded
in the live readiness report. No official capture was published and no protected
target-game outcome was inspected.

## Symptom

Two live-refresh rehearsals from a fresh copy of the main DB failed before
reaching serving with:

```text
FinalCoverageError: Conflicting verified coverage state for game 0022600001
at 2026-12-28T08:25:10.222724+00:00
```

The failure was a same-observation-instant conflict between a verified archive
final and a subsequent schedule sync. It was not a database corruption and the
main DB was never written.

## Root causes

Several latent defects combined in the empty-final-coverage rebuild path:

1. **Wrong write order / missing schedule identity on archive finals.**
   Archive import ran before schedule coverage was established. The archive
   final was recorded without the schedule's tipoff, week and status fields;
   catch-up `sync_schedule_coverage` then attempted to add those fields at the
   same observation instant and was correctly rejected as a same-timestamp
   change to a verified final.
2. **Season-label mismatch between schedule revisions and archive partitions.**
   Schedule revisions use the season start year (`2026` for 2026-27), while
   archive partitions and final-coverage season labels use the end year
   (`2027`). Coverage lookup by archive season could therefore mistake the
   current schedule for the previous season's schedule and create phantom
   verified finals for current games (and could fail to see the current
   schedule for the current archive partition). The fix maps end year to
   start year for lookup and filters regular-season `002YY` game ids to the
   archive season end year.
3. **Non-idempotent schedule normalization.** `catch_up_finals` normalizes
   schedule games and then `sync_schedule_coverage` normalizes them again. The
   second pass looked only for `statusText` and dropped an existing normalized
   `status_text`, so a verified archive final with `schedule_status_text
   ="Final"` conflicted with a catch-up sync row whose status text became
   `null`. This was the exact remaining difference observed in the offline
   production-path reproduction (`changed: ["schedule_status_text"]`).
4. **Schedule sync recomputed verified finals at the same instant.** Even with
   schedule metadata present, `sync_schedule_coverage` re-evaluated row coverage
   for already-verified finals. For a missing-player archive final this
   produced different unresolved reasons (team-coverage reasons instead of
   `missing_player_coverage`) and a same-instant conflict. Verified, non-stale
   finals now preserve their player-coverage state and only update schedule
   metadata; archive-complete and archive-missing-player paths also populate
   schedule metadata directly from the schedule.

## Code changes

- `fantasy_projections/service.py`
  - Syncs schedule coverage before archive import.
  - Uses the coverage season end year consistently for the current refresh.
  - Computes focus players once and uses that result for the pre-sync and
    catch-up sync.
- `fantasy_projections/final_coverage.py`
  - `normalize_schedule_game` accepts `status_text` as well as `statusText`.
  - `_archive_record_coverage_games` maps archive end-year seasons to schedule
    start-year revisions and filters `002YY` regular-season ids to the archive
    season.
  - Archive complete and missing-player-coverage paths derive tipoff, week,
    status, schedule state and schedule status text from the schedule when it
    is available, with existing-coverage fallback.
  - `sync_schedule_coverage` preserves verified, non-stale final player
    coverage and only refreshes schedule metadata; backlog state is kept
    consistent with the preserved coverage.
- Tests in `tests/test_final_coverage.py` and
  `tests/test_import_integrity.py` cover:
  - same-instant pre-sync -> archive -> schedule rebuild,
  - archive season isolation from the current schedule,
  - missing-player archive final preservation under same-instant sync,
  - double-normalized schedule status text, and
  - the normal explicit-refresh retry transaction boundary.

## Verification performed

- `python -m unittest` over final-coverage, archive chronology, import
  integrity, team participation, injury source, cutoff snapshot, final
  completion, finalization idempotence and observation chronology modules:
  **141 tests passed** (44.5s).
- Full 2026-27 archive import plus catch-up sync in an isolated transaction
  preserved `0022600001` schedule metadata and completed the sync without a
  conflict after the status-text/idempotence fix.
- Full live-source preparation refresh (`stage2_live_capture_20261228.py
  --mode prepare`) completed on 2026-12-28: main DB hash unchanged
  (`3b8ae1819d50515bc90b14da9da36d4eda9c64871c50eab850010fc5bb916693`),
  19 source fetches with 0 failures, both archive seasons `ok`, schedule
  revision `sched-2026-0e33a8afb90ed274`, 2,460 final-coverage games and
  44,971 appearances through 2026-12-27. The working DB was promoted to
  `data/eval/prospective-2027/working/coverage.sqlite3` with hash
  `9cd9dbbe5f66c17cf4d864934373d351e85f40a314ae7a785fb298a27e7eff67`.
  Refresh elapsed time was 3,033.131 s (50.5 min), including both full archive
  partitions and model/feature fitting; this timing is used in the live
  readiness/scheduled-operation decision.

## Data/outcome boundary

The diagnostics printed only coverage/timing metadata. No target-game score,
final or protected outcome value was printed, selected, stored in a capture
manifest or used for grading.
