# Part I task 3 — Count complete team schedules in player lookups

Track copy: `/home/aether/Documents/fantasy/fantasy-projections-track-p1-t3-20261219-173500`  
Date (UTC): `2026-12-20T04:21:52Z`

## Scope and reproduction

Previously `service.week_counts` derived "scheduled" games from the player's saved forecasts and results, so a snapshot containing one represented game could set `teamScheduledOneGame: true` and `scheduleVerified: true` even when the team had unrepresented games. `player_history` did not load stored schedule/boundary revisions, and the refresh writer did not persist a compact full-week schedule copy. A synthetic one-forecast snapshot reproduced the false one-game flag before the change.

The task implementation lives only in this track copy. The main project, the frozen baseline, shared parent data, and plan/completion markers were not modified. The track database was read only; all tests, probes, and refresh smoke checks used temporary databases under `/tmp/opencode/p1-t3-*`, which were removed before completion.

## Implementation contracts

### Shared resolver (`fantasy_projections/player_schedule.py`, new)

- Resolves the selected league/season schedule and boundary revisions as of each snapshot's `issuedAt`, with this precedence: explicit `schedule_override` fixture, stored schedule revisions known at the cutoff, compact snapshot `weekSchedule`, then an explicit coverage gap (`SCHEDULE_NOT_AVAILABLE`, `SCHEDULE_REVISION_NOT_KNOWN_AT_CUTOFF`, or legacy `SCHEDULE_WEEK_COUNTS_NOT_SAVED`).
- Uses NBA game IDs as the key throughout and deduplicates rescheduled/duplicate game IDs, exposing `duplicateGameIds` and `DUPLICATE_GAME_ID_DEDUPED` coverage gaps.
- Derives verified team-membership spells from observed appearance/DNP team rows and documented/derived trade events known by the cutoff, splitting verified intervals at trades. Pre-observation or teamless rows use an explicitly provisional last-played-team or snapshot-team proxy (`verified: false`, `proxyBasis`); a proxy never produces a verified scheduled count or a true `teamScheduledOneGame`.
- Resolves every team game in each week, including games with no player result or forecast, and returns separate counts and game-ID sets for:
  - verified full-week scheduled team games (`scheduled`, `scheduledGameIds`, `verifiedScheduledGameIds`) plus separate `provisionalScheduled` / `provisionalScheduledGameIds` / `ambiguousGameIds`;
  - completed team games, played appearances, verified DNPs, missing completed player outcomes, unknown outcomes;
  - qualifying appearances and restricted appearances;
  - scheduled future games, in-progress/unresolved/tipoff-unknown games;
  - forecast games and usable eligible forecasts.
- Keeps verified counts and `teamScheduledOneGame` nullable when schedule coverage, week assignment, or roster membership is incomplete/provisional. Distinguishes a true one-game team week (`teamScheduledOneGame`), one qualifying appearance (`singleQualifyingAppearance`, also `tentative`), and one remaining eligible forecast (`oneEligibleGameRemaining`).
- Postponement hardening: a postponed game without a verified actual tipoff is `unresolved` even if a stale scheduled tipoff exists, and its week assignment is labelled provisional.
- Supplies `weekly_high_resolution`, `schedule_info_for_week`, and `build_snapshot_week_schedule` for the saved compact `player-week-schedule-1` payload (`boundaries`, `weekStarts`, full `teamWeeks`, aliases, duplicate IDs, coverage, per-player membership/trade/restriction evidence, and schema version).

### Shared weekly eligibility (`fantasy_projections/player_outputs.py`)

- Added shared `weekly_floor_details` and `weekly_appearance_eligibility` used by both week counts and weekly highs.
- Floor is computed from unrestricted played appearances strictly before the week starts (up to 20 prior appearances, 60% of median minutes bounded 10–20; no prior appearances gives the 10-minute floor). Same-week rows never bootstrap the floor; exact tipoffs/week assignment disambiguate local-date games across custom boundaries.
- Documented timestamped minutes restrictions known at the snapshot/revision cutoff exclude qualifying appearances even when the cap is above the numeric floor, and are excluded from the prior-minutes reference.
- `build_weekly_highs` now propagates resolver scheduled counts/game-ID sets/`teamScheduledOneGame`/coverage gaps, incomplete reasons and week completeness, excludes weeks whose `finalHighMayChange` is true, and keeps one qualifying appearance tentative.

### Service, history, REST and CLI wiring

- `fantasy_projections/service.py`
  - `week_counts`, `player_view`, and `roster_view` accept `db`/schedule context and return resolver-backed `weekCounts` plus `weekScheduleCoverage`; date-filtered `player_view` selections change only returned `games`/`results`, never full-week scheduled counts or eligible-forecast totals.
  - `player_history` resolves the shared bundle at `issuedAt`, forwards resolver `weekInfo`/`weekSchedule`/coverage/row weeks/game times to `model.history`, and returns `weekCounts` plus `weekScheduleCoverage` alongside existing fields.
  - Snapshot writer persists compact `weekSchedule` plus additive `season`, `scheduleKnownFrom`, and `boundaryRevisionId` fields; saved result rows also retain `team`/`reason` for point-in-time membership evidence. `public_meta` exposes the additive fields.
  - `_refresh` response calls `roster_view(payload, db=db)`.
- `fantasy_projections/model.py`
  - `history` uses resolved row week mappings when available, forwards shared floor/eligibility/schedule/completeness inputs to weekly highs, reports `excludedIncompleteWeeks` for current and final-high-changing weeks, and retains existing direct-call compatibility.
- `fantasy_projections/__main__.py`
  - REST roster/player projection lookups and CLI `projections`, `player-lookup` (including single `--name` match), and `player-history` now pass the selected database to the shared resolver while preserving existing output shapes and defaults.
- `fantasy_projections/openapi.json`
  - Additive nullable schemas for resolver `weekCounts`, `weekScheduleCoverage`, history `weekCounts`/`weekScheduleCoverage`, weekly-high schedule/game-ID/floor/incomplete fields, and `excludedIncompleteWeeks`.

### Fixture

- Added `fantasy_projections/fixtures/task3/schedule.json`: season 2026, league `1`, version `task3-schedule-fixture-2026-12-24`, four verified Sleeper-calendar boundaries (weeks 8–11), 25 game entries covering DEN/BOS/PHX/LAL/LAC/GSW/MIA/SAC/BKN tasks, including a duplicate game ID `0022600901` and a postponed game `0022600913` with a stale scheduled tipoff. `schedule.import_contract_schedule` imports it on a temporary DB.

### Tests

- `fantasy_projections/test_projections.py`
  - Added `PlayerScheduleCountsTest` (7 tests) covering:
    - integration fixture through normal CLI and REST endpoints (`projections`, `player-lookup` including date filtering, `player-history`, roster/player routes), exact game-ID sets against stored revisions, and all three one-game distinctions on the same fixture;
    - three-game DEN week with one played / one verified DNP / one missing outcome; true one-game BOS week with zero qualifying; PHX single qualifying appearance; LAL multi-game week with one remaining eligible forecast;
    - verified midweek trade across GSW→MIA, duplicate reschedule game ID, postponement, cap above numeric floor, incomplete current week, zero qualifying games;
    - custom boundary with two games on the same local date across the boundary and as-of reads before/after a boundary correction via CLI/API;
    - point-in-time late result and minutes-monitoring cutoff;
    - nullable/provisional counts for missing schedule, unverified boundaries, snapshot/last-played proxy membership;
    - compact snapshot `weekSchedule` replay without stored revision rows;
    - legacy no-schedule snapshots and old-shape snapshots with stored revisions known/not-yet-known at `issuedAt`.
  - Updated legacy `test_week_counts_separate_one_game_missed_cap_and_remaining` expectations to the new nullable/no-fabricated-schedule contract.
- `fantasy_projections/test_form.py`
  - Updated `Task6ServiceHistoryTest` fixture dates/game IDs/snapshot revision so week 9 games are completed at issue time and the documented restriction applies on the intended cutoff date while preserving its original assertions.

## Commands and results

From the track root:

```bash
python3 -m py_compile fantasy_projections/*.py
python3 -m json.tool fantasy_projections/openapi.json > /dev/null
python3 -m unittest fantasy_projections.test_projections.PlayerScheduleCountsTest -v
python3 -m unittest fantasy_projections.test_projections fantasy_projections.test_form -q
```

Results:

- `py_compile`: pass.
- `openapi.json` JSON validation: pass.
- `PlayerScheduleCountsTest`: 7 tests OK.
- Full suite: **Ran 125 tests in 2.467s — OK**.

### Temporary-database offline refresh smoke

On a SQLite backup copy of the track DB (`/tmp/opencode/p1-t3-smoke.sqlite3`, removed afterward):

- Pre-refresh old snapshot read: explicit `weekScheduleCoverage` gap (`available: false`, `reason: SCHEDULE_NOT_AVAILABLE`, `sourceKind: stored_schedule_revision`); every week `scheduled`/`teamScheduledOneGame` null, with `coverageGaps`, rather than fabricated one-game flags.
- `service.refresh(db, "1411448359499075584", "aetherxt", offline=True, roster="7", now=2026-12-20T12:00:00+00:00)` succeeded in 400.7s on the copy. It persisted one schedule revision (1,230 games, 30 teams, 485 player memberships) and compact `weekSchedule` (`player-week-schedule-1`, `available: true`, `provisional: true`, `boundaryVerified: false`; no verified Sleeper boundaries exist in this track DB, so verified counts/one-game flags remained null and provisional counts populated separately).
- New snapshot meta: `season: "2026"`, `scheduleVersion: "sched-2026-ca9b5fb076db6065"`, `scheduleKnownFrom: "2026-12-16T12:31:32+00:00"`, `boundaryRevisionId: null`, `currentWeek: 9`.
- Normal `player_view` on the new snapshot reported `weekScheduleCoverage.sourceKind: stored_schedule_revision`, `provisional: true`, `weekCounts` with `scheduled: null`, `provisionalScheduled` populated (e.g. weeks 1–10), `teamScheduledOneGame: null`. `player_history` reported the same coverage and 35 week-count rows (35 excluded/current/historical as applicable); compact context replay reported `sourceKind: snapshot_week_schedule`.
- The original track database was not written. Pruning remained off by default; refresh/odds/forecast behavior was otherwise unchanged.

## Files changed in this track

- `fantasy_projections/player_schedule.py` (new)
- `fantasy_projections/player_outputs.py`
- `fantasy_projections/service.py`
- `fantasy_projections/model.py`
- `fantasy_projections/__main__.py`
- `fantasy_projections/openapi.json`
- `fantasy_projections/fixtures/task3/schedule.json` (new)
- `fantasy_projections/test_projections.py`
- `fantasy_projections/test_form.py`
- `implementation/part-1-task-3-count-complete-team-schedules-20261220-042152.md` (this report)

## Handoff and remaining

- **Task 2 integration:** integrate the adjacent Lock-In track first as planned. This track's `service.py`, `__main__.py`, `openapi.json`, and test files may overlap textually with Task 2; retain both sides' route/API additions and the `db=` forwarding plus resolver wiring here. `player_schedule.py` and `fixtures/task3/schedule.json` are new files with no shared-edit conflict.
- **Main/merge considerations:** no default forecast or odds formula changes, no pruning-default changes, no raw PBP data added, and no schema migrations beyond additive snapshot fields/payload support. Existing snapshots without `weekSchedule` remain readable with explicit coverage gaps; stored revisions are resolved as of `issuedAt` when available.
- **Operational note:** the real track DB has zero stored schedule revisions and zero verified Sleeper matchup boundaries today. After this change, old snapshots expose gaps instead of false flags; future refreshes persist the NBA schedule as provisional week assignments until verified boundaries are imported (Part I task 10). The temporary smoke refresh was intentionally not applied to the track or main database.
- **Blockers:** none for task 3. Verified real-calendar coverage remains the expected task 10 data-population follow-up.
