# Task 5 schedule revisions, matchup-week boundaries and grading time

- Documentation timestamp: `2026-12-19 20:53:40 HKT` (`2026-12-19T12:53:40Z`, run stamp `20261219-125340`)
- Track copy: `/home/aether/Documents/fantasy/fantasy-projections-track-5-20261217-142814`
- Source plan: [Next improvements](../plan/next-model-improvements.md), Task 5 ("Task 5 schedule and grading time"), Task 6 contract in "Task 6 weekly and player outputs", and the shared interface contract. Shared plan and research files were not edited and task 5 was not marked complete.
- Production database: not opened for writes by this task. The track copy's `data/player-projections.sqlite3` remained at SHA-256 `b4a7e6562c7c5332df630e6317abe8f667b0405390c71180073ea0615a5f64ba` (same as the frozen baseline database). All validation used temporary copies under `/tmp/opencode/task-5-*`, which were deleted before returning.
- Tests: `python3 -m unittest fantasy_projections.test_form fantasy_projections.test_projections -q` passes **77 tests** (baseline 67 plus 10 task-5 regressions).

## Summary

Task 5 is implemented in a new task-owned module, `fantasy_projections/schedule.py`, with schemas, parsing, point-in-time lookup, validated matchup-week boundaries, resolver helpers, contract-fixture loading and CLI commands. Shared wiring is present in the track copy and listed below as explicit integration handoffs:

- `schedule_revisions` and `matchup_week_boundaries` are created idempotently by `schedule.migrate(db)`; `service.connect()` calls it and running the migration twice is a no-op.
- NBA schedules are parsed without losing leading-zero `gameId` values, scheduled tipoffs, status or postponement markers. Postponed games are retained rather than dropped. A verified actual start is populated only from an explicit official-record field/source; otherwise `verifiedTipoff` is `null`.
- Revisions are point-in-time: forecasts resolve the newest NBA schedule and boundary revision with `knownFrom <= cutoff`, while grading resolves the actual date/week/tipoff from the newest official record while retaining the saved snapshot assignment in `savedDate`/`savedWeek`/`savedTipoff`.
- Matchup-week boundaries validate positive unique weeks, timezone-qualified UTC-normalized timestamps, start `<` end, start-inclusive/end-exclusive intervals, contiguous intervals (no gaps or overlaps), league/season consistency and verified-source rules. Synthetic/fallback/unverified boundaries stay provisional and `weekAssignmentVerified: false`.
- New snapshots carry `scheduleVersion`; forecast games carry `tipoff`, `weekAssignmentSource` and `weekAssignmentVerified`. Older snapshots remain readable and player lookup defaults missing fields to `saved_snapshot_week`/`false`.
- Grading recalculates lead time from the saved `issuedAt` using the resolved effective tipoff, excludes forecasts issued at or after tipoff, reports scheduled-time fallback as unverified timing, excludes unresolved reschedules, and resolves latest status across dates before scorecard date filters (open to-fix item 4 seam).
- Player lookup adds `weekCounts` helpers for Task 6, distinguishing a team scheduled for one game, one qualifying appearance in a longer schedule, and one eligible forecast remaining. One usable forecast inherits that game's conditional Lock-In probability; week game count does not alter individual game forecasts.
- To-fix items 5 and 6 remain out of scope and unchanged; Task 4 Lock-In persistence, Task 6 `weeklyHighs`/`roleComparison`, Task 7 retention and Task 8 model changes were not implemented.

## Files changed

Task-owned new files:

- `fantasy_projections/schedule.py` — migration, parser, boundary validation/import, revisions, resolver, fixture loader and standalone CLI.
- `fantasy_projections/fixtures/task5/` — synthetic/local fixtures and exact commands:
  - `nba_schedule_raw.json`
  - `nba_schedule_raw_rev2.json`
  - `boundaries_week8_week9.json`
  - `boundaries_shortened_extended.json`
  - `boundaries_2027.json`
  - `nba_schedule_raw_2027.json`
  - `schedule_contract.json`
  - `README.md`

Shared files changed in this track copy (diffs in the integration handoff below):

- `fantasy_projections/service.py` — migration call, schedule integration in refresh, `scheduleVersion`, forecast fields, `week_counts`, `player_view` defaults and `public_meta`.
- `fantasy_projections/scorecard.py` — grading resolver integration, recomputed lead/eligibility, timing-ineligible stale record clearing, status/date resolution seam, persisted input re-resolution.
- `fantasy_projections/evaluation.py` — reports `unverifiedTimingExcluded`.
- `fantasy_projections/model.py` — optional `weekAssignmentSource`/`weekAssignmentVerified` defaults and scheduled-tipoff fallback.
- `fantasy_projections/__main__.py` — `schedule` CLI subcommands and `GET /api/v1/leagues/{leagueId}/schedule`.
- `fantasy_projections/openapi.json` — schedule endpoint and Forecast/Player/Roster fields.
- `fantasy_projections/test_projections.py` — Task 5 fixture helper and `ScheduleAndGradingTest`.
- `README.md`, `usage.md` — schedule/one-game-week and grading behavior, fixture commands, endpoint usage.
- `implementation/task-5-schedule-grading-20261219-125340.md` — this report.

## Schema and migrations

`fantasy_projections/schedule.py` owns the migration and exposes it as `schedule.migrate(db)`. It is idempotent (`CREATE TABLE/INDEX IF NOT EXISTS`) and is safe on an existing database:

```sql
CREATE TABLE IF NOT EXISTS schedule_revisions (
  revision_id TEXT PRIMARY KEY,
  kind TEXT NOT NULL,
  source TEXT NOT NULL,
  known_from TEXT NOT NULL,
  season TEXT NOT NULL,
  payload_hash TEXT NOT NULL,
  payload BLOB NOT NULL,
  recorded_at TEXT NOT NULL
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS schedule_revisions_lookup
  ON schedule_revisions(kind, season, known_from);
CREATE TABLE IF NOT EXISTS matchup_week_boundaries (
  league TEXT NOT NULL,
  season TEXT NOT NULL,
  week INTEGER NOT NULL CHECK(week > 0),
  start_at TEXT NOT NULL,
  end_at TEXT NOT NULL,
  source TEXT NOT NULL,
  verified INTEGER NOT NULL CHECK(verified IN (0, 1)),
  revision_id TEXT NOT NULL,
  recorded_at TEXT NOT NULL,
  PRIMARY KEY(league, season, revision_id, week)
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS matchup_week_boundaries_lookup
  ON matchup_week_boundaries(league, season, revision_id);
```

- `schedule_revisions.kind` is `nba_schedule` or `sleeper_matchup_boundaries`. `payload` is compressed canonical JSON (gzip, fixed mtime for deterministic content) and `payload_hash` is its SHA-256. Season is the string starting year (`2026`, `2027`, ...); timestamps are UTC-normalized ISO-8601 stored in `known_from`/`recorded_at`.
- `matchup_week_boundaries` keeps history per `revision_id` and preserves unique week numbers per league/season revision (the primary key includes `revision_id`, so a new revision can replace a shortened/extended calendar while history remains readable).
- Boundary validation (`normalize_boundaries`) requires a positive integer week (booleans/floats rejected), unique weeks in the revision, timezone-qualified timestamps normalized to UTC, `startAt < endAt`, contiguous `[startAt, endAt)` intervals, and rejects gaps and overlaps. `week_for_timestamp` uses `start <= timestamp < end`.
- Verified boundaries are only accepted when the row/source is `sleeper_matchup_calendar`; synthetic fixtures, contract fixtures and fallback/transcription sources cannot set `verified: true` (explicit row `verified: false` overrides a CLI `--verified`).
- `OFFICIAL_START_SOURCES = {"nba_official_record", "nba_official_schedule", "nba_official_final"}`. An explicit `verifiedTipoff`/`actualStartUTC`/`verifiedStartUTC` is accepted only from an official source; absent it remains `null`.

## Fixtures and exact commands

All fixture files are synthetic/local. None fabricates a verified actual start, verified boundary or verified Sleeper calendar transcription: boundary rows carry `verified: false` and every `verifiedTipoff` is `null`. Verified-resolution tests inject explicit official-source rows in memory rather than altering fixtures.

| Fixture path (`fantasy_projections/fixtures/task5/`) | Coverage |
| --- | --- |
| `nba_schedule_raw.json` | Leading-zero game IDs and statuses; BOS week 8 has one scheduled game (`0022600801`); MIA–CHI (`0022600805`) is postponed in week 8 with no tipoff; ORL–ATL (`0022600902`) is an unresolved postponed game. |
| `nba_schedule_raw_rev2.json` | Same NBA game IDs; `0022600805` moves to week 9 with scheduled tipoff `2026-12-15T22:00:00Z`; `0022600806` changes tipoff from `2026-12-11T23:00:00Z` to `2026-12-12T00:30:00Z`; actual starts remain null. |
| `boundaries_week8_week9.json` | Explicit unverified Sleeper-calendar-shaped weeks 8–9 (`[2026-12-07, 2026-12-14)` and `[2026-12-14, 2026-12-21)`). |
| `boundaries_shortened_extended.json` | Shortened week 8 and extended week 9 contiguous intervals for assignment regression. |
| `boundaries_2027.json` | Season-rollover boundary fixture for 2027. |
| `nba_schedule_raw_2027.json` | Season-rollover NBA schedule preserving `0022700001`. |
| `schedule_contract.json` | Task 6 contract-shaped schedule (`scheduleVersion`, `knownFrom`, `boundaries`, `games`), unverified synthetic source. |

Exact fixture/import commands (run from the track copy; use a temporary database copy, never production):

```sh
DB=/tmp/opencode/task-5-fixture.sqlite3
cp data/player-projections.sqlite3 "$DB"
python3 -m fantasy_projections.schedule --db "$DB" migrate
python3 -m fantasy_projections.schedule --db "$DB" parse-nba \
  --file fantasy_projections/fixtures/task5/nba_schedule_raw.json
python3 -m fantasy_projections.schedule --db "$DB" validate-boundaries \
  --file fantasy_projections/fixtures/task5/boundaries_shortened_extended.json
python3 -m fantasy_projections.schedule --db "$DB" import-nba \
  --file fantasy_projections/fixtures/task5/nba_schedule_raw.json \
  --known-from 2026-12-01T00:00:00Z
python3 -m fantasy_projections.schedule --db "$DB" import-nba \
  --file fantasy_projections/fixtures/task5/nba_schedule_raw_rev2.json \
  --known-from 2026-12-14T12:00:00Z
python3 -m fantasy_projections.schedule --db "$DB" import-boundaries \
  --file fantasy_projections/fixtures/task5/boundaries_week8_week9.json \
  --league 1411448359499075584 --season 2026 --known-from 2026-12-01T00:00:00Z
python3 -m fantasy_projections.schedule --db "$DB" import-fixture \
  --file fantasy_projections/fixtures/task5/schedule_contract.json \
  --league 1411448359499075584
python3 -m fantasy_projections --db "$DB" schedule show \
  --league 1411448359499075584 --season 2026 --game-id 0022600805
python3 -m fantasy_projections --db "$DB" schedule show \
  --league 1411448359499075584 --season 2026 --cutoff 2026-12-05T00:00:00Z --game-id 0022600805
```

The same commands work under the main CLI (`python3 -m fantasy_projections schedule ...`) and the task-owned standalone CLI (`python3 -m fantasy_projections.schedule ...`; its global `--db` comes before the subcommand). Programmatic loading is `schedule.load_fixture(db, path, league=..., known_from=...)`; boundary-only files require `known_from` (or a `knownFrom` field in the file). Contract-shaped schedules preserve their explicit `scheduleVersion` and `knownFrom`.

For a genuine local transcription of the league's Sleeper matchup calendar, replace the synthetic fixture only with authoritative boundary times and use:

```sh
python3 -m fantasy_projections schedule import-boundaries \
  --file /path/to/local_sleeper_matchup_calendar_boundaries.json \
  --league 1411448359499075584 --season 2026 \
  --known-from 2026-12-01T00:00:00Z \
  --source sleeper_matchup_calendar --verified
```

Do not pass `--verified` or `sleeper_matchup_calendar` for synthetic/fallback rows: explicit row `verified: false` still wins, and verified rows are rejected for other sources.

## Behavior details

### Point-in-time forecast versus grading resolution

- `store_schedule_revision` accepts raw NBA payloads (parsed by `parse_nba_schedule`) or normalized game lists. `revision_id` is deterministic from season/payload hash (`sched-<season>-<hash prefix>`) unless supplied; re-importing identical content is idempotent and conflicting content under the same revision ID is rejected.
- `latest_schedule_revision(db, season=..., cutoff=...)`, `boundary_revision_for_cutoff(...)`, `resolved_schedule_games(...)` and `resolve_game(..., actual=False)` filter `known_from <= cutoff`. `_find_schedule_game` scans revisions newest-known-first for the same NBA game ID, so a confirmed reschedule keeps the game ID while moving date/week/tipoff.
- Refresh (`service.refresh`) stores the parsed official schedule revision with `known_from` equal to the fetch/cache time, looks up boundaries known by `issued`, and applies boundary weeks to forecastable games. Without boundaries it reports `weekAssignmentSource: nba_schedule_week` and `weekAssignmentVerified: false`; unverified boundary assignments report `sleeper_matchup_boundaries_provisional`; only a verified `sleeper_matchup_calendar` boundary can produce `weekAssignmentSource: sleeper_matchup_boundaries` and `weekAssignmentVerified: true`.
- `schedule_state(...)` / the schedule API return revision metadata, boundaries and resolved games; adding `gameId` returns both the point-in-time `resolution` and grading-time `actualResolution`.

### Forecast fields and compatibility

- New snapshots include `scheduleVersion` at snapshot level (and refresh source status). Each forecast game includes `tipoff` (the scheduled time known to the forecast, falling back only if scheduled is absent), `weekAssignmentSource` and `weekAssignmentVerified`. Model base defaults keep `forecast()` callers compatible with `saved_schedule_week`/`false`.
- Historical snapshots are never rewritten. Player lookup reads them as-is and adds defaults only when fields are missing (`tipoff` preserves stored value, `weekAssignmentSource: saved_snapshot_week`, `weekAssignmentVerified: false`). `public_meta` includes `scheduleVersion: null` for older snapshots.

### Grading resolver and open item 4 seam

`resolve_game(..., actual=True)` overlays the latest stored schedule (or `as_of`) and returns:

- `date`, `week`, `weekAssignmentSource`, `weekAssignmentVerified` — resolved actual assignment;
- `scheduledTipoff`, `verifiedTipoff`, `tipoff`, `tipoffSource`, `timingVerified`, `scheduledTimeFallback` — effective grading tipoff (`verified_actual_start`, `scheduled_time_fallback`, `saved_snapshot_fallback` or `missing`);
- `postponed`, `rescheduled`, `rescheduleUnresolved`, `gradingEligible` — unresolved postponement/reschedule (no scheduled tipoff and no verified start) is unverified and excluded; a changed/known scheduled tipoff uses scheduled-time fallback with `timingVerified: false`;
- `savedDate`, `savedWeek`, `savedTipoff` — original snapshot assignment retained for audit.

`scorecard._resolve_grading_revision` calls this resolver for snapshot and persisted revisions, recalculates `leadHours` from the saved `issuedAt`, and excludes revisions with lead `<= 0` (at or after tipoff). `evaluate` reports `unverifiedTimingExcluded`; unresolved timing revisions are not eligible candidates. If a later schedule revision moves actual tipoff earlier than a persisted revision's `issuedAt` or makes it unresolved, `update_scorecard` removes that revision's stale grade while retaining the compact input for a later correction (final-change DNP invalidation remains to-fix item 5 and was not implemented).

For to-fix item 4, `_load_record_bundle` loads played records and excluded inputs across all dates, resolves each excluded input against the latest schedule, selects the latest eligible status revision across dates first, and only then applies `from`/`to` filtering to the selected output. Matching rows are also filtered only after selection. A newer `official_status_zero` on a rescheduled date therefore suppresses an older dated grade for both whole-period and old-date queries; a lead cutoff that intentionally selects an earlier eligible forecast still follows the documented date rule.

### One-game weeks, missed games, minutes cap and Lock-In inheritance

- `service.week_counts(snapshot, pid)` returns per-week `scheduled`, `played`, `missed`, `qualifying`, `forecastGames`, `eligibleForecasts`, `minutesFloor`, `tentative`, `scheduleVerified`, `teamScheduledOneGame`, `singleQualifyingAppearance`, `oneEligibleGameRemaining` and `assignmentSources`.
- `teamScheduledOneGame` means one scheduled team game ID; `singleQualifyingAppearance` means exactly one played appearance meets the minutes floor (and remains `tentative`); `oneEligibleGameRemaining` means exactly one usable `assumes_playing` forecast with draws remains. These are intentionally separate so a longer schedule with one qualifying appearance is not reported as a one-game team week.
- The minutes floor follows the existing weekly rule: stored form `observedMedianMinutes` when present, otherwise 60% of the median played minutes in available results, bounded to 10–20 minutes (default 10). Tests cover a 5-minute non-qualifying game, missed/DNP game, a 45/39/19-minute cap yielding floor 20 and two qualifiers, and weeks with one eligible remaining forecast.
- Existing `comparisons` already gives a one-usable-game week the conditional `pBeatsScoreIfPlays` of that game and ignores unavailable games; regression tests pin that behavior. The week's scheduled game count does not change an individual game forecast. Task 6 can consume `week_counts` and `schedule_state`; Task 6's `weeklyHighs.byQualifyingGames` and `roleComparison` were not added here.

## Integration handoff (shared files)

All diffs below are unified diffs from the frozen baseline `/tmp/fantasy-projections-merge-20261217-142814/baseline` to this track copy. Apply the shared-file patches in the integration copy and reconcile with sibling tracks; do not copy the production database.

### Migration registry and `service.connect()`

Add `from . import schedule as schedule_model`, call `schedule_model.migrate(db)` from `service.connect()` after the base schema/threshold compatibility migrations and before the `appearance_coverage`/commit work (or call `schedule.migrate(db)` from the merged migration registry at that point). The schedule module owns its two tables; no existing `ALTER TABLE` logic changes. If the integration has a migration registry, register `schedule.migrate` there and keep the call idempotent.

### CLI and REST API

Add `schedule` import, `schedule_command`, the `schedule` subparser tree, CLI dispatch and the `GET /api/v1/leagues/{leagueId}/schedule` route as shown in the `__main__.py` diff. The standalone `python3 -m fantasy_projections.schedule` entry point remains available without shared wiring.

### Model and openapi

`model.forecast()` keeps existing keys and adds optional `weekAssignmentSource`/`weekAssignmentVerified` defaults; forecast `tipoff` uses the scheduled time known to the forecast (verified actual starts are resolved separately for grading). Apply the `openapi.json` path and schema additions; JSON was parsed successfully with `openapi: 3.1.0` and the schedule path present.

### Scorecard and evaluation

Reconcile these hunks carefully with Task 4/lock-in and to-fix item 5/6 patches. Task 5 adds the resolver integration, timing eligibility/stale timing-grade cleanup, `unverifiedTimingExcluded`, and the item-4 selection-before-date-filter behavior. It does not clear grades for final-change DNPs (item 5) or change threshold evidence retention/freezing (item 6).

### Tests and fixtures

Copy `fantasy_projections/fixtures/task5/` and the `TASK5_FIXTURES`/`load_task5_fixture` helper plus `ScheduleAndGradingTest` from `test_projections.py` (the class is 10 tests; the full test-file diff is 684 lines because of the added class). The tests use only temporary databases and synthetic fixtures; explicit verified rows are injected in test code. Keep existing tests and response keys unchanged.

### Shared-file diffs

```diff
--- a/fantasy_projections/service.py
+++ b/fantasy_projections/service.py
@@ -13,6 +13,7 @@
 
 from . import closing as closing_model
 from . import form as form_model
+from . import schedule as schedule_model
 from . import sources
 from .model import VERSION, SUPPORTED, comparisons, forecast, history, make_profile, score, scoring_version
 from .context import TeamHistory, teammate_roles
@@ -128,6 +129,7 @@
         db.execute("ALTER TABLE scorecard_thresholds ADD COLUMN incomplete_history INTEGER NOT NULL DEFAULT 0")
     if "missing_evidence" not in threshold_columns:
         db.execute("ALTER TABLE scorecard_thresholds ADD COLUMN missing_evidence TEXT NOT NULL DEFAULT '[]'")
+    schedule_model.migrate(db)
     db.execute("""INSERT OR IGNORE INTO appearance_coverage(game,player,first_known_from)
                   SELECT game,player,MIN(known_from) FROM (
                     SELECT game,player,known_from FROM appearances
@@ -423,23 +425,48 @@
         if offline:
             raise OSError("Offline schedule")
         schedule = sources.http_json(f"{sources.NBA}/staticData/scheduleLeagueV2_1.json")
-        games, teams = sources.timetable(schedule)
+        parsed_schedule = schedule_model.parse_nba_schedule(schedule)
         _put(db, "schedule", [schedule, issued])
+        schedule_known = issued
         source_status["schedule"] = _source("ok", fetchedAt=issued)
     except (OSError, KeyError, ValueError) as error:
         cached_schedule = _get(db, "schedule")
         schedule, time = cached_schedule or [sources.read_json(sources.WORKSPACE_ROOT / "data" / "schedule.json"), None]
-        games, teams = sources.timetable(schedule)
+        parsed_schedule = schedule_model.parse_nba_schedule(schedule)
+        schedule_known = time or issued
         source_status["schedule"] = _source("saved" if offline else "stale", fetchedAt=time, error=str(error))
+    if str(parsed_schedule.get("seasonYear") or "").split("-")[0] != str(settings["season"]):
+        raise ValueError("NBA schedule and Sleeper league are from different seasons")
+    schedule_revision = schedule_model.store_schedule_revision(
+        db, parsed_schedule, source="nba_official_schedule", known_from=schedule_known,
+        season=str(settings["season"]))
+    boundary_revision = schedule_model.boundary_revision_for_cutoff(
+        db, league=league, season=str(settings["season"]), cutoff=issued)
+    boundaries = boundary_revision["boundaries"] if boundary_revision else []
+    parsed_by_id = {str(game["gameId"]): game for game in parsed_schedule["games"]}
+    games = schedule_model.forecastable_games(parsed_schedule)
+    for game in games:
+        raw_game = parsed_by_id.get(game["id"], {})
+        assignment = schedule_model.assign_game_week(raw_game, boundaries)
+        if assignment["week"] is not None:
+            game["week"] = assignment["week"]
+        game["weekAssignmentSource"] = assignment["weekAssignmentSource"]
+        game["weekAssignmentVerified"] = assignment["weekAssignmentVerified"]
+    source_status["schedule"].update({
+        "scheduleVersion": schedule_revision["revisionId"],
+        "boundaryRevisionId": boundary_revision["revisionId"] if boundary_revision else None,
+    })
+    teams = parsed_schedule.get("teams") or {}
     db.commit()
     et_day = now.astimezone(sources.ET).date()
-    previous = [g for g in games if g["date"] <= et_day.isoformat() and g["week"] > 0]
-    if not previous:
-        raise ValueError("No active regular-season matchup week in the schedule")
-    current_week = previous[-1]["week"]
+    current_week = (schedule_model.current_week_for_timestamp(boundaries, issued)
+                    if boundaries else None)
+    if current_week is None:
+        previous = [g for g in games if g["date"] and g["date"] <= et_day.isoformat() and g["week"] > 0]
+        if not previous:
+            raise ValueError("No active regular-season matchup week in the schedule")
+        current_week = previous[-1]["week"]
     current_end_year = int(settings["season"]) + 1
-    if schedule["leagueSchedule"]["seasonYear"].split("-")[0] != str(settings["season"]):
-        raise ValueError("NBA schedule and Sleeper league are from different seasons")
 
     same_day_finals = {g["id"] for g in games if g["date"] == et_day.isoformat()
                        and g["status"] == 3 and ts(g["tipoff"]) < now}
@@ -611,6 +638,9 @@
                                        out[game["id"], person["nbaTeamId"]], histories)
                 if split:
                     row["teammateContext"] = {"observedSplits": split, "appliedToProjection": False}
+            row["weekAssignmentSource"] = game.get("weekAssignmentSource")
+            row["weekAssignmentVerified"] = bool(game.get("weekAssignmentVerified", False))
+            row["tipoff"] = game.get("tipoff") or game.get("verifiedTipoff")
             row["forecastId"] = hashlib.sha256(f"{league}:{pid}:{game['id']}:{issued}:{score_version}".encode()).hexdigest()[:24]
             row["supersedesForecastId"] = old_ids.get((pid, game["id"]))
             row["issuedAt"] = issued
@@ -685,6 +715,7 @@
             db.execute("INSERT OR REPLACE INTO form_states VALUES (?,?,?,?,?)",
                        (str(pid), issued, summary["formVersion"], summary["stateVersion"], pack(summary)))
     payload = {"schemaVersion": 1, "modelVersion": VERSION, "scoringVersion": score_version,
+               "scheduleVersion": schedule_revision["revisionId"],
                "issuedAt": issued, "dataThrough": coverage, "leagueId": league, "leagueName": settings["name"],
                "rosterId": roster, "username": username, "currentWeek": current_week, "sources": source_status,
                "scoringWeights": weights, "scheduleWeeksByDate": {g["date"]: g["week"] for g in games if g["week"]},
@@ -713,22 +744,129 @@
 
 
 def public_meta(value):
-    return {key: value.get(key) for key in ("schemaVersion", "modelVersion", "scoringVersion", "issuedAt", "dataThrough",
+    return {key: value.get(key) for key in ("schemaVersion", "modelVersion", "scoringVersion", "scheduleVersion",
+                                            "issuedAt", "dataThrough",
                                              "leagueId", "leagueName", "rosterId", "currentWeek", "sources", "state",
                                              "validation")}
 
 
+def _qualifying_floor(snapshot_data, pid, results):
+    """Minutes floor used for qualifying weekly appearances, when derivable."""
+    saved_form = (snapshot_data.get("forms") or {}).get(pid)
+    median = None
+    if isinstance(saved_form, dict):
+        minutes = ((saved_form.get("role") or {}).get("minutes") or {})
+        for section in ("current", "baseline"):
+            candidate = (minutes.get(section) or {}).get("observedMedianMinutes")
+            if candidate:
+                median = float(candidate)
+                break
+    if median is None:
+        played = [float(row["minutes"]) for row in results
+                  if row.get("minutes") is not None and float(row["minutes"]) > 0]
+        if played:
+            played.sort()
+            middle = len(played) // 2
+            median = (played[middle] if len(played) % 2 else
+                      (played[middle - 1] + played[middle]) / 2)
+    if median is None:
+        return 10.0
+    return min(20.0, max(10.0, median * .60))
+
+
+def week_counts(snapshot_data, pid):
+    """Per-week scheduled, played and qualifying counts distinguishable by type.
+
+    - ``teamScheduledOneGame``: the player's team has one game scheduled.
+    - ``singleQualifyingAppearance``: one played appearance meets the minutes floor.
+    - ``oneEligibleGameRemaining``: one future usable forecast remains.
+    """
+    games = snapshot_data.get("forecasts", {}).get(pid, [])
+    results = snapshot_data.get("results", {}).get(pid, [])
+    floor = _qualifying_floor(snapshot_data, pid, results)
+    weeks = defaultdict(lambda: {
+        "weeks": set(), "scheduledIds": set(), "playedIds": set(), "missedIds": set(),
+        "qualifyingIds": set(), "eligibleIds": set(), "forecastIds": set(),
+        "sources": set(), "verifiedFlags": [],
+    })
+    for game in games:
+        week = game.get("week")
+        if week is None:
+            continue
+        bucket = weeks[week]
+        game_id = game.get("gameId")
+        if game_id:
+            bucket["scheduledIds"].add(str(game_id))
+            bucket["forecastIds"].add(str(game_id))
+        if game.get("weekAssignmentSource"):
+            bucket["sources"].add(game["weekAssignmentSource"])
+        if "weekAssignmentVerified" in game:
+            bucket["verifiedFlags"].append(bool(game["weekAssignmentVerified"]))
+        if (game.get("forecastBasis") == "assumes_playing"
+                and len(game.get("_draws") or []) > 0):
+            if game_id:
+                bucket["eligibleIds"].add(str(game_id))
+    for result in results:
+        week = result.get("week")
+        if week is None:
+            continue
+        bucket = weeks[week]
+        game_id = result.get("gameId")
+        if game_id:
+            bucket["scheduledIds"].add(str(game_id))
+        minutes = result.get("minutes")
+        if minutes is not None and float(minutes) > 0:
+            if game_id:
+                bucket["playedIds"].add(str(game_id))
+                if float(minutes) >= floor:
+                    bucket["qualifyingIds"].add(str(game_id))
+        else:
+            if game_id:
+                bucket["missedIds"].add(str(game_id))
+    output = []
+    for week in sorted(weeks):
+        bucket = weeks[week]
+        scheduled = len(bucket["scheduledIds"])
+        qualifying = len(bucket["qualifyingIds"])
+        eligible = len(bucket["eligibleIds"])
+        verified = bool(bucket["verifiedFlags"]) and all(bucket["verifiedFlags"])
+        output.append({
+            "week": week,
+            "scheduled": scheduled,
+            "played": len(bucket["playedIds"]),
+            "missed": len(bucket["missedIds"]),
+            "qualifying": qualifying,
+            "forecastGames": len(bucket["forecastIds"]),
+            "eligibleForecasts": eligible,
+            "minutesFloor": round(floor, 2),
+            "tentative": qualifying == 1,
+            "scheduleVerified": verified,
+            "teamScheduledOneGame": scheduled == 1,
+            "singleQualifyingAppearance": qualifying == 1,
+            "oneEligibleGameRemaining": eligible == 1,
+            "assignmentSources": sorted(bucket["sources"]),
+        })
+    return output
+
+
 def player_view(snapshot_data, pid, *, threshold=None, week=None, start=None, end=None, selected_ids=None,
                 include_form=False):
     if pid not in snapshot_data["people"]:
         raise LookupError("NBA player ID not found")
     games = snapshot_data["forecasts"].get(pid, [])
     selection = [g for g in games if (not start or g["date"] >= start) and (not end or g["date"] <= end)]
-    response = {"player": snapshot_data["people"][pid], "games": [
-        {k: v for k, v in game.items() if not k.startswith("_")} for game in selection],
+    public_games = []
+    for game in selection:
+        public_game = {k: v for k, v in game.items() if not k.startswith("_")}
+        public_game.setdefault("tipoff", game.get("tipoff"))
+        public_game.setdefault("weekAssignmentSource", "saved_snapshot_week")
+        public_game.setdefault("weekAssignmentVerified", False)
+        public_games.append(public_game)
+    response = {"player": snapshot_data["people"][pid], "games": public_games,
         "coverage": "available" if selection else "no_upcoming_forecast",
         "results": [g for g in snapshot_data["results"].get(pid, [])
-                    if (not start or g["date"] >= start) and (not end or g["date"] <= end)]}
+                    if (not start or g["date"] >= start) and (not end or g["date"] <= end)],
+        "weekCounts": week_counts(snapshot_data, pid)}
     if include_form and pid in snapshot_data.get("forms", {}):
         saved_form = snapshot_data["forms"][pid]
         form = {**saved_form} if isinstance(saved_form, dict) else saved_form
```

```diff
--- a/fantasy_projections/scorecard.py
+++ b/fantasy_projections/scorecard.py
@@ -17,6 +17,7 @@
 
 import numpy as np
 
+from . import schedule as schedule_model
 from .calibration import score_thresholds
 from .model import score
 from .service import pack, ts, unpack, utc
@@ -96,6 +97,44 @@
         return None
 
 
+def _resolve_grading_revision(db, league, revision, *, cache=None):
+    """Overlay actual schedule date/week and effective grading tipoff."""
+    saved = {
+        "date": revision.get("date"), "week": revision.get("week"),
+        "tipoff": revision.get("tipoff"),
+        "weekAssignmentSource": revision.get("weekAssignmentSource"),
+        "weekAssignmentVerified": revision.get("weekAssignmentVerified"),
+    }
+    key = (str(league), str(revision.get("game")), saved["date"], saved["week"],
+           saved["tipoff"])
+    resolution = cache.get(key) if cache is not None else None
+    if resolution is None:
+        resolution = schedule_model.resolve_game(
+            db, league, revision["game"], cutoff=revision.get("issuedAt"),
+            saved=saved, actual=True)
+        if cache is not None:
+            cache[key] = resolution
+    revision["savedDate"] = revision.get("date")
+    revision["savedWeek"] = revision.get("week")
+    revision["savedTipoff"] = revision.get("tipoff")
+    revision["date"] = resolution.get("date") or revision.get("date")
+    if resolution.get("week") is not None:
+        revision["week"] = resolution["week"]
+    revision["tipoff"] = resolution.get("tipoff") or revision.get("tipoff")
+    revision["weekAssignmentSource"] = resolution.get("weekAssignmentSource")
+    revision["weekAssignmentVerified"] = bool(resolution.get("weekAssignmentVerified", False))
+    revision["tipoffSource"] = resolution.get("tipoffSource")
+    revision["timingVerified"] = bool(resolution.get("timingVerified", False))
+    revision["scheduledTimeFallback"] = bool(resolution.get("scheduledTimeFallback", False))
+    revision["rescheduleUnresolved"] = bool(resolution.get("rescheduleUnresolved", False))
+    revision["gradingEligible"] = bool(resolution.get("gradingEligible", True))
+    revision["scheduleResolution"] = resolution
+    issued = revision.get("issuedAt")
+    lead = _lead_hours(revision.get("tipoff"), issued)
+    revision["leadHours"] = round(lead, 4) if lead is not None else None
+    return revision
+
+
 def _snapshot_revisions(db, league, roster=None):
     """Enumerate every pre-tip forecast revision stored in snapshots."""
     query = "SELECT league,roster,issued,body FROM snapshots WHERE league=?"
@@ -105,6 +144,7 @@
         args.append(str(roster))
     query += " ORDER BY issued DESC"
     revisions = []
+    cache = {}
     for league_id, roster_id, snapshot_issued, body in db.execute(query, args):
         snapshot = unpack(body)
         weights = snapshot.get("scoringWeights") or {}
@@ -119,19 +159,22 @@
                 if not game_id:
                     continue
                 issued = game.get("issuedAt") or snapshot.get("issuedAt") or snapshot_issued
-                lead = _lead_hours(game.get("tipoff"), issued)
-                if lead is None or lead <= 0:
-                    continue
-                revisions.append({
+                revision = {
                     "league": league_id, "roster": str(roster_id), "player": str(pid),
                     "game": str(game_id), "date": game.get("date"), "week": game.get("week"),
                     "scoringVersion": scoring, "modelVersion": model,
                     "scoringWeights": weights, "forecastId": game.get("forecastId"),
-                    "issuedAt": issued, "tipoff": game["tipoff"], "leadHours": round(lead, 4),
+                    "issuedAt": issued, "tipoff": game.get("tipoff"), "leadHours": None,
                     "forecastBasis": game.get("forecastBasis"),
                     "draws": game.get("_draws"), "projectedFpts": game.get("projectedFpts"),
                     "quantiles": None, "source": "snapshot",
-                })
+                    "weekAssignmentSource": game.get("weekAssignmentSource"),
+                    "weekAssignmentVerified": game.get("weekAssignmentVerified", False),
+                }
+                _resolve_grading_revision(db, league_id, revision, cache=cache)
+                if revision.get("leadHours") is None or revision["leadHours"] <= 0:
+                    continue
+                revisions.append(revision)
     return revisions
 
 
@@ -147,23 +190,28 @@
         args.append(str(roster))
     query += " ORDER BY issued_at DESC"
     revisions = []
+    cache = {}
     for values in db.execute(query, args):
         row = dict(zip(columns, values))
         try:
             draws = unpack(row["draws"])
         except (TypeError, ValueError, EOFError):
             continue
-        revisions.append({
+        revision = {
             "league": row["league"], "roster": str(row["roster"]), "player": str(row["player"]),
             "game": str(row["game"]), "date": row["date"], "week": row["week"],
             "scoringVersion": row["scoring_version"], "modelVersion": row["model_version"],
             "scoringWeights": json.loads(row["scoring_weights"]),
             "forecastId": row["forecast_id"], "issuedAt": row["issued_at"],
-            "tipoff": row["tipoff"], "leadHours": float(row["lead_hours"]),
+            "tipoff": row["tipoff"],
+            "leadHours": (float(row["lead_hours"])
+                          if row["lead_hours"] is not None else None),
             "forecastBasis": row["forecast_basis"], "draws": draws,
             "projectedFpts": None, "quantiles": json.loads(row["quantiles"]),
             "source": "input",
-        })
+        }
+        _resolve_grading_revision(db, league, revision, cache=cache)
+        revisions.append(revision)
     return revisions
 
 
@@ -192,6 +240,8 @@
     minimum = 0.0 if min_lead_hours is None else float(min_lead_hours)
     selected = {}
     for revision in revisions:
+        if revision.get("leadHours") is None:
+            continue
         lead = float(revision["leadHours"])
         if lead <= 0 or lead < minimum:
             continue
@@ -210,6 +260,10 @@
 
 def _candidate_from_revision(db, revision, counts):
     counts = counts if counts is not None else {}
+    if not revision.get("gradingEligible", True):
+        if counts is not None:
+            counts["unverifiedTimingExcluded"] = counts.get("unverifiedTimingExcluded", 0) + 1
+        return None
     if revision.get("forecastBasis") == "official_status_zero":
         counts["statusZeroExcluded"] = counts.get("statusZeroExcluded", 0) + 1
         return None
@@ -260,7 +314,8 @@
     """
     revisions = _all_revisions(db, league, roster)
     selected = _select_latest_revision_map(revisions, min_lead_hours)
-    counts = {"unmatchedFinals": 0, "statusZeroExcluded": 0, "nonAppearancesExcluded": 0}
+    counts = {"unmatchedFinals": 0, "statusZeroExcluded": 0, "nonAppearancesExcluded": 0,
+              "unverifiedTimingExcluded": 0}
     candidates = []
     eligible_keys = set()
     for key, revision in selected.items():
@@ -272,7 +327,7 @@
     retained = []
     for revision in revisions:
         key = _revision_key(revision)
-        if key not in eligible_keys:
+        if key not in eligible_keys or revision.get("leadHours") is None:
             continue
         lead = float(revision["leadHours"])
         if lead <= 0 or lead < minimum:
@@ -590,6 +645,18 @@
                          persist=True, now=now)
         thresholds = grid["scores"]
         for revision in group:
+            lead = revision.get("leadHours")
+            if (not revision.get("gradingEligible", True)
+                    or lead is None or float(lead) <= 0):
+                # A schedule revision can move tipoff earlier after an input was
+                # persisted. Keep the input for a future correction, but drop
+                # any stale grade for this timing-ineligible revision.
+                db.execute("""DELETE FROM scorecard_records
+                              WHERE league=? AND roster=? AND player=? AND game=?
+                                AND scoring_version=? AND model_version=? AND issued_at=?""",
+                           (league, revision["roster"], revision["player"], revision["game"],
+                            scoring_version, revision["modelVersion"], revision["issuedAt"]))
+                continue
             final = db.execute("SELECT body FROM appearances WHERE game=? AND player=?",
                                (revision["game"], str(revision["player"]))).fetchone()
             if not final:
@@ -650,19 +717,13 @@
 def _excluded_input_revisions(db, league, roster=None, start=None, end=None,
                               model=None, scoring=None):
     """Persisted non-playing revision markers used to suppress older records."""
-    query = """SELECT roster,player,game,scoring_version,model_version,issued_at,lead_hours,
-                      forecast_basis FROM scorecard_inputs
+    query = """SELECT roster,player,game,date,week,tipoff,scoring_version,model_version,
+                      issued_at,lead_hours,forecast_basis FROM scorecard_inputs
                WHERE league=? AND forecast_basis!='assumes_playing'"""
     args = [league]
     if roster is not None:
         query += " AND roster=?"
         args.append(str(roster))
-    if start is not None:
-        query += " AND date>=?"
-        args.append(start)
-    if end is not None:
-        query += " AND date<=?"
-        args.append(end)
     if model is not None:
         query += " AND model_version=?"
         args.append(model)
@@ -670,14 +731,22 @@
         query += " AND scoring_version=?"
         args.append(scoring)
     revisions = []
+    cache = {}
     for values in db.execute(query, args):
-        roster_id, player, game, scoring_version, model_version, issued_at, lead_hours, basis = values
-        revisions.append({
-            "roster": str(roster_id), "player": str(player), "game": str(game),
+        (roster_id, player, game, day, week, tipoff, scoring_version,
+         model_version, issued_at, lead_hours, basis) = values
+        revision = {
+            "league": league, "roster": str(roster_id), "player": str(player),
+            "game": str(game), "date": day, "week": week,
             "scoringVersion": scoring_version, "modelVersion": model_version,
-            "issuedAt": issued_at, "leadHours": float(lead_hours),
+            "issuedAt": issued_at, "tipoff": tipoff,
+            "leadHours": (float(lead_hours) if lead_hours is not None else None),
             "forecastBasis": basis, "record": None,
-        })
+        }
+        # Resolve the latest schedule as well, so a rescheduled game suppresses
+        # an older record under the same actual-tipoff lead calculation.
+        _resolve_grading_revision(db, league, revision, cache=cache)
+        revisions.append(revision)
     return revisions
 
 
@@ -688,12 +757,6 @@
     if roster is not None:
         query += " AND roster=?"
         args.append(str(roster))
-    if start is not None:
-        query += " AND date>=?"
-        args.append(start)
-    if end is not None:
-        query += " AND date<=?"
-        args.append(end)
     if model is not None:
         query += " AND model_version=?"
         args.append(model)
@@ -712,18 +775,24 @@
         row["leadHours"] = row.pop("lead_hours")
         parsed.append(row)
         revisions.append(_record_revision(row))
+    # Resolve the latest status revision across all dates before applying the
+    # requested date range (to-fix item 4): a newer status exclusion on another
+    # date must suppress the older record even when filtering the old date.
     revisions.extend(_excluded_input_revisions(
-        db, league, roster=roster, start=start, end=end, model=model, scoring=scoring))
-    # Latest eligible revision per player-game/model/scoring decides whether a
-    # record is selected; a newer official status exclusion suppresses it.
+        db, league, roster=roster, model=model, scoring=scoring))
     selected = _select_latest_revision_map(revisions, min_lead_hours)
+
+    def in_range(row):
+        day = str(row.get("date") or "")
+        return ((start is None or day >= start) and (end is None or day <= end))
+
     records = []
     for revision in sorted(selected.values(), key=lambda item: (
             str((item.get("record") or {}).get("date") or ""),
             str(item["game"]), str(item["roster"]), str(item["player"]),
             str(item["modelVersion"]), str(item["scoringVersion"]))):
         row = revision.get("record")
-        if row is not None:
+        if row is not None and in_range(row):
             records.append(row)
     # Retained played revisions remain available for model matching unless
     # the latest eligible revision for that model/player-game was excluded.
@@ -731,8 +800,10 @@
     eligible_keys = {key for key, revision in selected.items()
                      if revision.get("record") is not None}
     matching = [row for row in parsed
-                if row["leadHours"] > 0 and row["leadHours"] >= minimum
-                and _revision_key(_record_revision(row)) in eligible_keys]
+                if row.get("leadHours") is not None and row["leadHours"] > 0
+                and row["leadHours"] >= minimum
+                and _revision_key(_record_revision(row)) in eligible_keys
+                and in_range(row)]
     matching.sort(key=lambda r: (str(r.get("date") or ""), str(r["game"]), str(r["roster"]),
                                  str(r["player"]), str(r["model_version"]),
                                  str(r["scoring_version"]), str(r["issued_at"])))
```

```diff
--- a/fantasy_projections/evaluation.py
+++ b/fantasy_projections/evaluation.py
@@ -150,6 +150,7 @@
         "unmatchedFinals": counts["unmatchedFinals"],
         "statusZeroExcluded": counts["statusZeroExcluded"],
         "nonAppearancesExcluded": counts["nonAppearancesExcluded"],
+        "unverifiedTimingExcluded": counts.get("unverifiedTimingExcluded", 0),
         "models": models,
         "matchedComparisons": matched,
     }
```

```diff
--- a/fantasy_projections/model.py
+++ b/fantasy_projections/model.py
@@ -409,7 +409,10 @@
     status = injury["status"].casefold() if injury else "unknown"
     base = {"playerId": player["id"], "gameId": game["id"], "week": game["week"], "date": game["date"],
             "opponent": game["away"] if player["team"] == game["home"] else game["home"],
-            "tipoff": game["tipoff"], "availability": injury or {"status": "unknown"}}
+            "tipoff": game.get("tipoff") or game.get("verifiedTipoff"),
+            "weekAssignmentSource": game.get("weekAssignmentSource", "saved_schedule_week"),
+            "weekAssignmentVerified": bool(game.get("weekAssignmentVerified", False)),
+            "availability": injury or {"status": "unknown"}}
     if status in {"out", "doubtful"}:
         return {**base, "forecastBasis": "official_status_zero", "projectedFpts": quantiles([0]),
                 "minutesIfPlays": None,
```

```diff
--- a/fantasy_projections/__main__.py
+++ b/fantasy_projections/__main__.py
@@ -13,7 +13,7 @@
 from pathlib import Path
 from urllib.parse import parse_qs, urlsplit
 
-from . import service, sources
+from . import schedule, service, sources
 
 LEAGUE = r"[0-9]{1,32}"
 PID = r"[0-9]{1,16}"
@@ -68,6 +68,57 @@
     return result
 
 
+def schedule_command(db, options):
+    action = options.schedule_action
+    if action == "migrate":
+        schedule.migrate(db)
+        return {"schemaVersion": 1, "tables": [row[0] for row in db.execute(
+            "SELECT name FROM sqlite_master WHERE type='table' AND name IN "
+            "('schedule_revisions','matchup_week_boundaries') ORDER BY name")]}
+    if action == "parse-nba":
+        with options.file.open() as stream:
+            parsed = schedule.parse_nba_schedule(json.load(stream))
+        return {"season": parsed["season"], "games": len(parsed["games"]),
+                "postponed": sum(game["postponed"] for game in parsed["games"]),
+                "verifiedTipoffs": sum(bool(game["verifiedTipoff"])
+                                       for game in parsed["games"]),
+                "gameIds": [game["gameId"] for game in parsed["games"][:5]]}
+    if action == "validate-boundaries":
+        with options.file.open() as stream:
+            payload = json.load(stream)
+        boundaries = payload.get("boundaries") if isinstance(payload, dict) else payload
+        source = payload.get("source") if isinstance(payload, dict) else None
+        rows = schedule.normalize_boundaries(
+            boundaries, league=options.league, season=options.season,
+            default_source=source or "sleeper_matchup_boundaries_transcription")
+        return {"valid": True, "weeks": [row["week"] for row in rows],
+                "boundaries": rows}
+    if action == "import-nba":
+        with options.file.open() as stream:
+            raw = json.load(stream)
+        result = schedule.store_schedule_revision(
+            db, raw, source=options.source, known_from=options.known_from,
+            season=options.season, revision_id=options.revision_id)
+        result.pop("payload", None)
+        return result
+    if action == "import-boundaries":
+        with options.file.open() as stream:
+            payload = json.load(stream)
+        boundaries = payload.get("boundaries") if isinstance(payload, dict) else payload
+        return schedule.import_boundaries(
+            db, league=options.league, season=options.season, boundaries=boundaries,
+            known_from=options.known_from, source=options.source,
+            verified=options.verified, revision_id=options.revision_id)
+    if action == "import-fixture":
+        return schedule.load_fixture(
+            db, options.file, league=options.league, known_from=options.known_from)
+    if action == "show":
+        return schedule.schedule_state(
+            db, league=options.league, season=options.season,
+            cutoff=options.cutoff, game_id=options.game_id)
+    raise ValueError("Unknown schedule command")
+
+
 def handler(db_path):
     class API(BaseHTTPRequestHandler):
         def reply(self, data, status=200):
@@ -138,6 +189,11 @@
                         db, league, roster=option(p, "rosterId"), start=start, end=end,
                         model=option(p, "modelVersion"), scoring=option(p, "scoringVersion"),
                         min_lead_hours=lead_hours(minimum) if minimum is not None else None))
+            if rest == "schedule":
+                with closing(service.connect(db_path)) as db:
+                    return self.reply(schedule.schedule_state(
+                        db, league=league, season=option(p, "season"),
+                        cutoff=option(p, "cutoff"), game_id=option(p, "gameId")))
             roster_path = re.fullmatch(rf"rosters/({ROSTER})/projections", rest)
             player_path = re.fullmatch(rf"players/({PID})/(projections|history)", rest)
             if not roster_path and not player_path and rest != "players/search":
@@ -237,6 +293,43 @@
     event.add_argument("--end-date")
     event.add_argument("--team")
     event.add_argument("--note")
+    schedule_parser = sub.add_parser(
+        "schedule", help="Store and inspect schedule revisions and matchup-week boundaries")
+    schedule_sub = schedule_parser.add_subparsers(dest="schedule_action", required=True)
+    schedule_sub.add_parser("migrate", help="Apply the idempotent schedule migration")
+    schedule_show = schedule_sub.add_parser("show", help="Show stored schedule and boundaries")
+    schedule_show.add_argument("--league")
+    schedule_show.add_argument("--season")
+    schedule_show.add_argument("--cutoff")
+    schedule_show.add_argument("--game-id")
+    schedule_nba = schedule_sub.add_parser("import-nba", help="Import an NBA schedule revision")
+    schedule_nba.add_argument("--file", type=Path, required=True)
+    schedule_nba.add_argument("--known-from", required=True)
+    schedule_nba.add_argument("--source", default="nba_official_schedule")
+    schedule_nba.add_argument("--season")
+    schedule_nba.add_argument("--revision-id")
+    schedule_bound = schedule_sub.add_parser(
+        "import-boundaries", help="Import explicit Sleeper matchup-week boundaries")
+    schedule_bound.add_argument("--file", type=Path, required=True)
+    schedule_bound.add_argument("--league", required=True)
+    schedule_bound.add_argument("--season", required=True)
+    schedule_bound.add_argument("--known-from", required=True)
+    schedule_bound.add_argument("--source", default="sleeper_matchup_boundaries_transcription")
+    schedule_bound.add_argument("--verified", action="store_true",
+                                help="Mark rows verified (requires sleeper_matchup_calendar)")
+    schedule_bound.add_argument("--revision-id")
+    schedule_fixture = schedule_sub.add_parser(
+        "import-fixture", help="Load a Task 6 contract-shaped schedule fixture")
+    schedule_fixture.add_argument("--file", type=Path, required=True)
+    schedule_fixture.add_argument("--league")
+    schedule_fixture.add_argument("--known-from")
+    schedule_parse = schedule_sub.add_parser("parse-nba", help="Parse an NBA schedule file")
+    schedule_parse.add_argument("--file", type=Path, required=True)
+    schedule_validate = schedule_sub.add_parser(
+        "validate-boundaries", help="Validate boundary JSON without storing it")
+    schedule_validate.add_argument("--file", type=Path, required=True)
+    schedule_validate.add_argument("--league")
+    schedule_validate.add_argument("--season")
     options = parser.parse_args()
     if options.action == "serve":
         httpd = ThreadingHTTPServer(("127.0.0.1", options.port), handler(options.db))
@@ -248,6 +341,9 @@
         return
     if options.action == "leagues":
         result = sources.discover(options.username, options.season)
+    elif options.action == "schedule":
+        with closing(service.connect(options.db)) as db:
+            result = schedule_command(db, options)
     elif options.action == "role-event":
         with closing(service.connect(options.db)) as db:
             result = service.add_role_event(
```

```diff
--- a/fantasy_projections/openapi.json
+++ b/fantasy_projections/openapi.json
@@ -579,6 +579,60 @@
           }
         }
       }
+    },
+    "/api/v1/leagues/{leagueId}/schedule": {
+      "get": {
+        "operationId": "getLeagueSchedule",
+        "description": "Point-in-time schedule revisions, matchup-week boundaries and game week assignments. Provisional/unverified boundaries are labelled explicitly.",
+        "parameters": [
+          {
+            "name": "leagueId",
+            "in": "path",
+            "required": true,
+            "schema": {
+              "type": "string",
+              "pattern": "^[0-9]+$"
+            }
+          },
+          {
+            "name": "season",
+            "in": "query",
+            "schema": {
+              "type": "string"
+            }
+          },
+          {
+            "name": "cutoff",
+            "in": "query",
+            "schema": {
+              "type": "string",
+              "format": "date-time"
+            }
+          },
+          {
+            "name": "gameId",
+            "in": "query",
+            "schema": {
+              "type": "string"
+            }
+          }
+        ],
+        "responses": {
+          "200": {
+            "description": "Schedule revisions, validated boundaries and resolved games",
+            "content": {
+              "application/json": {
+                "schema": {
+                  "$ref": "#/components/schemas/Object"
+                }
+              }
+            }
+          },
+          "400": {
+            "description": "Invalid parameters"
+          }
+        }
+      }
     }
   },
   "components": {
@@ -813,6 +867,28 @@
           "gameId": {
             "type": "string"
           },
+          "week": {
+            "type": ["integer", "null"],
+            "minimum": 1,
+            "description": "Resolved matchup week assignment when available; older snapshots preserve their saved week."
+          },
+          "date": {
+            "type": ["string", "null"],
+            "format": "date"
+          },
+          "tipoff": {
+            "type": ["string", "null"],
+            "format": "date-time",
+            "description": "Scheduled tipoff known to the forecast. Grading resolves a verified actual start separately from stored schedule revisions."
+          },
+          "weekAssignmentSource": {
+            "type": "string",
+            "description": "Source of the week assignment (for example sleeper_matchup_boundaries, sleeper_matchup_boundaries_provisional, nba_schedule_week or saved_snapshot_week). Older snapshots default to saved_snapshot_week on read."
+          },
+          "weekAssignmentVerified": {
+            "type": "boolean",
+            "description": "True only when the assigned week came from verified matchup-week boundaries. Older snapshots default to false."
+          },
           "forecastBasis": {
             "enum": [
               "assumes_playing",
@@ -983,6 +1059,30 @@
             "type": "object",
             "description": "Optional role-and-form summary, with baseline/evidence periods, posterior changes, latest-game surprise, conditional full-game FPTS scenarios, and a closing-scoring decomposition (form.closing) when reconciled closing features exist. Present on new player-lookup snapshots; older revisions omit it.",
             "additionalProperties": true
+          },
+          "weekCounts": {
+            "type": "array",
+            "description": "Per-week scheduled, played, missed, qualifying and remaining eligible forecast counts. Separates a team scheduled for one game, one qualifying appearance in a longer schedule, and a week with one eligible game remaining; single-qualifying-appearance weeks remain tentative.",
+            "items": {
+              "type": "object",
+              "required": ["week", "scheduled", "played", "qualifying"],
+              "properties": {
+                "week": {"type": "integer"},
+                "scheduled": {"type": "integer"},
+                "played": {"type": "integer"},
+                "missed": {"type": "integer"},
+                "qualifying": {"type": "integer"},
+                "forecastGames": {"type": "integer"},
+                "eligibleForecasts": {"type": "integer"},
+                "minutesFloor": {"type": "number"},
+                "tentative": {"type": "boolean"},
+                "scheduleVerified": {"type": "boolean"},
+                "teamScheduledOneGame": {"type": "boolean"},
+                "singleQualifyingAppearance": {"type": "boolean"},
+                "oneEligibleGameRemaining": {"type": "boolean"},
+                "assignmentSources": {"type": "array", "items": {"type": "string"}}
+              }
+            }
           }
         }
       },
@@ -1005,6 +1105,13 @@
             "type": "string",
             "format": "date-time"
           },
+          "scheduleVersion": {
+            "type": ["string", "null"],
+            "description": "Schedule revision ID known at refresh time. Null/omitted in older snapshots."
+          },
+          "currentWeek": {
+            "type": ["integer", "null"]
+          },
           "players": {
             "type": "array",
             "items": {
```

````diff
--- a/README.md
+++ b/README.md
@@ -25,11 +25,20 @@
 | `GET /api/v1/leagues/1411448359499075584/players/1627750/history?lastN=10&window=teamGames` | Historical games, DNP labels where verified, and weekly highs |
 | `GET /api/v1/leagues/1411448359499075584/evaluation?rosterId=7&minimumLeadHours=3` | Accuracy of stored pre-tip revisions with at least three hours of lead time |
 | `GET /api/v1/leagues/1411448359499075584/scorecard` | Persistent prospective Lock-In scorecard with strict beat scoring, interval coverage/width and lead-time buckets |
+| `GET /api/v1/leagues/1411448359499075584/schedule?season=2026` | Stored schedule revisions, matchup-week boundaries and resolved game week assignments |
 
 The forecast query accepts `from`, `to`, `asOf`, `week`, `gameIds`, and `scoreToBeat`. Use a comma-separated list of NBA game IDs to limit the score comparison. `asOf` selects from saved forecast revisions within the retention window. History uses the recorded line version known at the selected revision. Score comparisons assume the listed games are eligible and report that assumption. A verified Doubtful or Out designation yields zero FPTS and zero beat probability for that game.
 
 Individual player lookups include an optional top-level `form` object on saved revisions created by a refresh with the form model. It contains baseline and evidence periods with exposure counts, playing-time state probabilities and changes, fast opportunity/production rates, slow shooting/count efficiency, a pregame latest-game surprise breakdown, and conditional scenario FPTS distributions for prior role, current role, and (only when the efficiency gate passes) updated efficiency. The parts stay separate rather than forming a composite score. `form` is explanation-only: it does not alter default forecasts or Lock-In odds. It is updated only on an explicit refresh, older `asOf` snapshots omit it, and roster projections do not embed it. See [Role and form player lookup](implementation/FORM_MODEL.md).
 
+### Schedule revisions and one-game weeks
+
+The idempotent schedule migration owns `schedule_revisions` (source, `knownFrom`, season, revision ID, payload hash and compressed payload) and `matchup_week_boundaries` (league, season, week, start/end timestamps, source, verification status and revision ID). `resolve_game` and refresh lookups choose the newest schedule or boundary revision known by the forecast cutoff. The NBA parser preserves leading-zero `gameId` values, scheduled tipoffs, game status and postponement markers instead of dropping games; a verified actual start is populated only from an official record field and is `null` when only the scheduled time is known. Boundary validation requires positive unique weeks, timezone-qualified UTC-normalized timestamps and contiguous start-inclusive/end-exclusive intervals, rejecting gaps, overlaps and mismatches. Only an explicit local transcription marked `sleeper_matchup_calendar` can be verified; synthetic, imported fallback and provisional boundary weeks stay unverified and are labelled `sleeper_matchup_boundaries_provisional` (or `nba_schedule_week`).
+
+New snapshots carry `scheduleVersion`, and forecast games carry `tipoff`, `weekAssignmentSource` and `weekAssignmentVerified`. Older snapshots remain readable with their saved week/date/tipoff; player lookup defaults missing fields to `saved_snapshot_week`/`false`. Each player lookup also includes `weekCounts`, which separates a team scheduled for one game (`teamScheduledOneGame`), a single qualifying appearance in a longer schedule (`singleQualifyingAppearance`, still tentative) and one eligible forecast remaining (`oneEligibleGameRemaining`), with scheduled/played/missed/qualifying counts and the bounded 60%-of-median 10–20 minute floor. With one usable forecast the weekly Lock-In probability inherits that game's conditional beat probability; the number of scheduled games does not change an individual game forecast.
+
+Grading resolves the actual game date/week and effective tipoff from stored schedule revisions, recalculates pre-tip lead from the saved `issuedAt`, and excludes forecasts issued at or after the resolved tipoff. When only a scheduled time is known it uses that time as a fallback and reports timing as unverified; an unresolved postponement/reschedule is marked `rescheduleUnresolved` and excluded from grading (`unverifiedTimingExcluded`). The scorecard resolves the latest eligible status revision across all dates before applying `from`/`to` date filters, so an updated status on a rescheduled date suppresses an older dated record. Fixture commands and handoff details are in [Task 5 schedule and grading](implementation/task-5-schedule-grading-20261219-125340.md).
+
 The model tests Gamma–Poisson count forecasts for offensive and defensive rebounds, assists, turnovers, blocks, and steals. It verifies play-by-play credits against final box-score totals for each stat. The model estimates rates per minute and pools quarter rates toward the player's full-game rate, with stronger pooling for blocks and steals. Time on the court and a shared pace draw carry through to the full-game totals. A chronological replay compares each stat with the historical game bootstrap. Independent release checks for box-score stats and league fantasy scores mean the two outputs can use different draws. The API reports the active count models in `quarterModeledStats` and `fantasyScoreQuarterModeledStats`, with eligible history in `verifiedQuarterCountGames`. `statsIfPlays.reb` adds offensive and defensive rebounds in each draw before calculating quantiles. `rareEventOddsIfPlays` reports the chances of at least one and at least two blocks or steals.
 
 A fast point-in-time role state (`role-hmm-4`) estimates each player's recent workload and start probability from dated, timestamp-filtered role events and uses them to reweight verified historical donor games faster than the slower shooting and per-minute rate models. Reconciled closing-stint as-of features also let the structured quarter simulator mix pregame close and lopsided branches (`closing-scenario-2`), with overtime handled separately and closing usage learned on its own 21-day elapsed-day clock. Closing scenarios apply only to the structured quarter component; empirical rows in a calibrated blend are unchanged, and an all-empirical blend reports `CLOSING_EMPIRICAL_BLEND_ONLY`. Full-game forecasts expose `roleModel`, `closingScenarios`, `historicalBlendWeight` and diagnostic `reasonCodes`; player lookup adds `form.closing` when reconciled closing features exist. The published model version is `quarter-role-closing-6`. See [Second pass: faster role learning and closing scenarios](implementation/role-closing-first-pass.md).
@@ -45,6 +54,11 @@
 python3 -m fantasy_projections role-event --player 1627750 --type minutes_cap \
   --effective-date 2026-12-18 --known-from 2026-12-17T10:00:00+00:00 \
   --end-date 2026-12-19 --note "documented cap"
+python3 -m fantasy_projections schedule migrate
+python3 -m fantasy_projections schedule import-fixture \
+  --file fantasy_projections/fixtures/task5/schedule_contract.json \
+  --league 1411448359499075584
+python3 -m fantasy_projections schedule show --league 1411448359499075584 --season 2026
 python3 -m fantasy_projections.form_validation --db data/player-projections.sqlite3
 ```
 
@@ -52,13 +66,13 @@
 
 ## Storage and validation
 
-The default database is `fantasy-projections/data/player-projections.sqlite3`. Use the CLI's global `--db` option or `FANTASY_PROJECTIONS_DB` to change it. The job processes raw Parquet in a temporary directory, then keeps compact player-game records, verified quarter aggregates, and compressed forecast snapshots. Snapshots retain the latest 24 revisions per league and roster. Historical archives with validated quarter data are reused from the database. The project reads shared schedule, Sleeper, and player-name inputs from the surrounding Fantasy workspace.
+The default database is `fantasy-projections/data/player-projections.sqlite3`. Use the CLI's global `--db` option or `FANTASY_PROJECTIONS_DB` to change it. The job processes raw Parquet in a temporary directory, then keeps compact player-game records, verified quarter aggregates, compressed forecast snapshots, and schedule revisions with validated matchup-week boundaries. Snapshots retain the latest 24 revisions per league and roster. Historical archives with validated quarter data are reused from the database. The project reads shared schedule, Sleeper, and player-name inputs from the surrounding Fantasy workspace. Never import fixtures into the production database; use a temporary copy and see [Task 5 schedule and grading](implementation/task-5-schedule-grading-20261219-125340.md) for the exact fixture/import commands.
 
 Refresh reports each source's freshness. The archive supplies reconciled quarters and team-level pace and defense. Newly completed games can use official NBA final box scores until the archive catches up on quarter data. If the official schedule or injury index is unavailable, the service can use a saved schedule, a recent official report PDF, or dated report rows from the archive. Missing report coverage is shown as unknown. Use `--offline` with a local archive directory for integration tests. The importer expects `fantasy-{table}-{seasonEndYear}.parquet` files, such as `fantasy-player_game_logs-2027.parquet`. Use `--injury-report FILE` to check a specific official PDF.
 
 Player lookup form state is stored compactly in `form_states` (compressed summary, form version and state hash) and snapshots carry a `forms` mapping; documented dated role inputs live in `role_events` and are entered with the `role-event` CLI. Old form states are pruned once they are older than the earliest retained snapshot. Refresh fits the role HMM and role priors once per cutoff; reads never refit or call the network. The evaluation command `python3 -m fantasy_projections.form_validation` tunes update speeds on the development block, then reports rolling rate scores, role persistence and alert precision/recall, efficiency alerts, latest-game surprise calibration, and next-game/week scenario comparisons against the raw current model.
 
-The retrospective backtest uses rolling forecast dates, played-game histories and fixed league scoring. It reports CRPS, median MAE, IQR coverage and score-threshold Brier score. Beat grading uses the Lock-In rule `FPTS > scoreToBeat` everywhere, and retrospective validation plus direct evaluation test a small league-scaled score grid chosen from earlier data available at the cutoff. It cannot recreate injury and roster reports that were not archived. Prospective evaluation selects the latest eligible pre-tip revision per player-game, roster, model and scoring version from retained snapshots and persisted inputs after applying the lead-time cutoff, then applies that revision's status exclusion. It grades that forecast against a verified result and reports the sample by model version. Requested refreshes persist compact revision inputs and scorecard rows before old snapshots expire, including excluded status revisions with their issue time so a newer `official_status_zero` suppresses older played forecasts before and after expiry. Pending inputs survive until finals arrive, resolved NBA roster IDs are required for grading, threshold grids freeze at the earliest forecast cutoff from history available then including earlier box-score revisions known by the cutoff, and model comparisons search retained eligible revisions for a common issue origin or leads within 24 hours (reporting the lead spread, window and matched counts) while individual summaries keep the latest eligible revision. Scorecard output includes strict beat Brier and reliability, CRPS, 50%/80% interval coverage and width, near-tip/2–4-day/5+-day buckets and week-block bootstrap uncertainty. Prospective figures are sparse until enough live results accumulate. See [First pass: strict Lock-In scoring and the prospective scorecard](implementation/scorecard-first-pass.md).
+The retrospective backtest uses rolling forecast dates, played-game histories and fixed league scoring. It reports CRPS, median MAE, IQR coverage and score-threshold Brier score. Beat grading uses the Lock-In rule `FPTS > scoreToBeat` everywhere, and retrospective validation plus direct evaluation test a small league-scaled score grid chosen from earlier data available at the cutoff. It cannot recreate injury and roster reports that were not archived. Prospective evaluation selects the latest eligible pre-tip revision per player-game, roster, model and scoring version from retained snapshots and persisted inputs after applying the lead-time cutoff, then applies that revision's status exclusion and resolves the actual game date/week and effective tipoff from stored schedule revisions. It grades that forecast against a verified result and reports the sample by model version. Requested refreshes persist compact revision inputs and scorecard rows before old snapshots expire, including excluded status revisions with their issue time so a newer `official_status_zero` suppresses older played forecasts before and after expiry; latest-status selection across rescheduled dates occurs before scorecard `from`/`to` date filtering. Pending inputs survive until finals arrive, resolved NBA roster IDs are required for grading, threshold grids freeze at the earliest forecast cutoff from history available then including earlier box-score revisions known by the cutoff, and model comparisons search retained eligible revisions for a common issue origin or leads within 24 hours (reporting the lead spread, window and matched counts) while individual summaries keep the latest eligible revision. Scorecard output includes strict beat Brier and reliability, CRPS, 50%/80% interval coverage and width, near-tip/2–4-day/5+-day buckets and week-block bootstrap uncertainty. Prospective figures are sparse until enough live results accumulate. See [First pass: strict Lock-In scoring and the prospective scorecard](implementation/scorecard-first-pass.md) and [Task 5 schedule and grading](implementation/task-5-schedule-grading-20261219-125340.md).
 
 ### Joint simulator candidate and opportunity features
 
````

````diff
--- a/usage.md
+++ b/usage.md
@@ -21,6 +21,7 @@
 | Read recent games and weekly highs | `GET /api/v1/leagues/{leagueId}/players/{nbaPlayerId}/history?lastN=10&window=appearances` |
 | Review accuracy of saved forecasts | `GET /api/v1/leagues/{leagueId}/evaluation?rosterId=7&minimumLeadHours=3&threshold=22` |
 | Read the persistent prospective scorecard | `GET /api/v1/leagues/{leagueId}/scorecard?rosterId=7` |
+| Read stored schedule revisions/boundaries and resolved game weeks | `GET /api/v1/leagues/{leagueId}/schedule?season=2026` |
 | Refresh when requested | `POST /api/v1/leagues/{leagueId}/refresh` with JSON `{"username":"USERNAME"}` and optional `rosterId` |
 
 Roster and player projections accept inclusive `from` and `to` dates in `YYYY-MM-DD`. The default window covers the rest of the saved Sleeper week and the next week. With `scoreToBeat`, pass the Sleeper week number as `week` or limit the comparison to a comma-separated list of NBA game IDs in `gameIds`. The returned `games` list respects the date filters. Use `selectedGameIds` to check which games actually entered the comparison.
@@ -53,8 +54,9 @@
 ## Explain the results
 
 - **Game projections.** Report the `projectedFpts.p50` median and `p25`–`p75` middle-50% range in the league's fantasy points. Include the opponent, upcoming tipoff in the user's timezone, and the official status when relevant. `assumes_playing` means the forecast is conditional on play. `official_status_zero` means an official Doubtful or Out status triggered a zero and zero beat odds. `null`, an empty list, or an unresolved player means report the applicable coverage gap.
+- **Schedule and weeks.** Snapshots expose `scheduleVersion`; forecast games expose `tipoff`, `weekAssignmentSource` and `weekAssignmentVerified`. Treat weeks from unverified/provisional or `nba_schedule_week` fallback sources as unverified, and do not describe them as verified Sleeper matchup weeks. Older snapshots preserve their saved week/date and default missing new fields to `saved_snapshot_week`/`false`. `weekCounts` distinguishes `teamScheduledOneGame` (one scheduled team game), `singleQualifyingAppearance` (one qualifying appearance in a longer schedule, still tentative) and `oneEligibleGameRemaining` (one usable forecast left). With one usable forecast, the weekly Lock-In beat probability equals that game's conditional `pBeatsScoreIfPlays`; extra scheduled games do not change an individual game's forecast.
 - **Lock-In.** Use `pBeatsScoreIfPlays` for a single game and `pBeatsScoreIfPlaysSelectedGames` for the chance of at least one strictly better score across the selected games. Ties fail to beat the score. The weekly probability assumes eligible played games are independent and the selected games are played. State the threshold and included games, and flag any `missingGameIds`. Convert probabilities from 0–1 to percentages. Use Sleeper to verify eligibility and deadlines.
-- **Scorecard.** The persistent scorecard reports accuracy after finals arrive, using the same strict `FPTS > scoreToBeat` rule, with beat Brier and reliability, CRPS, 50%/80% coverage and width, lead-time buckets and week-block bootstrap intervals. It excludes official status-zero forecasts and non-appearances, and assumes the player is eligible. Compact pre-tip revisions are persisted before snapshots expire, including excluded status revisions and their issue times; `minimumLeadHours` selects the latest revision meeting the cutoff and then applies its status exclusion, and pending inputs survive until a final arrives. Threshold grids freeze at the earliest forecast cutoff using only historical box-score versions known by then, resolving earlier rows through `appearance_revisions` so later corrections do not rewrite a reconstructed grid; roster grading uses only resolved NBA player IDs. `matchedComparisons` searches retained eligible revisions to compare model versions at the same issue origin or within 24 hours of lead time (preferring a common origin), reporting the lead spread, window and matched counts; individual model summaries keep the latest eligible revision. `recordCount: 0` means no forecast has both a saved pre-tip revision and a verified final yet.
+- **Scorecard.** The persistent scorecard reports accuracy after finals arrive, using the same strict `FPTS > scoreToBeat` rule, with beat Brier and reliability, CRPS, 50%/80% coverage and width, lead-time buckets and week-block bootstrap intervals. It excludes official status-zero forecasts and non-appearances, and assumes the player is eligible. Grading resolves the actual game date/week and effective tipoff from stored schedule revisions, recalculates lead from the saved `issuedAt`, and excludes forecasts issued at or after the resolved tipoff; a scheduled-time fallback is reported as unverified timing, and an unresolved postponement/reschedule is excluded as `unverifiedTimingExcluded`. Compact pre-tip revisions are persisted before snapshots expire, including excluded status revisions and their issue times; `minimumLeadHours` selects the latest revision meeting the cutoff and then applies its status exclusion, and latest-status selection across rescheduled dates happens before `from`/`to` date filters. Pending inputs survive until a final arrives. Threshold grids freeze at the earliest forecast cutoff using only historical box-score versions known by then, resolving earlier rows through `appearance_revisions` so later corrections do not rewrite a reconstructed grid; roster grading uses only resolved NBA player IDs. `matchedComparisons` searches retained eligible revisions to compare model versions at the same issue origin or within 24 hours of lead time (preferring a common origin), reporting the lead spread, window and matched counts; individual model summaries keep the latest eligible revision. `recordCount: 0` means no forecast has both a saved pre-tip revision and a verified final yet.
 - **Role and form.** New player-lookup revisions include an optional `form` object; older `asOf` revisions omit it. Treat playing time (`role.minutes`), opportunity/production rates (`role.opportunities`), persistent efficiency (`efficiency`), and latest-game surprise (`latestGame`) as separate evidence with their own intervals and coverage flags—never combine them into one form score. Check `periods` for baseline/evidence dates, played games, starts, minutes, DNPs, and exposure; check `coverage.status` and `coverage.reasons` for thin inputs (for example, assists/rebounds are production rates rather than verified chances). `role.minutes` reports state probabilities (`reduced`, `typical`, `expanded`), expected/predictive minutes, change interval, and `suspectedChangeDate` when supported. `latestGame` compares the last game with a pregame baseline using point-in-time pregame parameters and expected pace: minutes/attempts tails first, then conversion (`pAtLeastObserved`, `midTailProbability`) given actual attempts (which can change with realized attempts), count tails given actual exposure, and FPTS tail. `scenarios` are conditional on the player appearing and date-filtered lookups return only scenarios for the selected forecast game IDs: compare `priorRoleBaselineConversion`, `currentRoleBaselineConversion`, and `currentRoleUpdatedEfficiency` using `projectedFpts` median and P25–P75 under the same opponent, pace, overtime, and status assumptions. The updated-efficiency scenario substitutes updated conversion only for shot types that pass their own gate (check `updatedEfficiencyGate.shotTypes` and `updatedShotTypes`) and is `null` unless `updatedEfficiencyGate.included` is true; official Doubtful/Out (`official_status_zero`) yields zero scenarios. Form signals are explanation-only and do not change default forecasts or Lock-In odds.
 - **History.** `lastN` accepts 1–100. Use `window=appearances` for the last N times the player played or `window=teamGames` for the last N available team-game records, including DNPs where verified. For weekly highs, distinguish `weeklyHighs.median` from `weeklyHighs.medianTwoPlus` and mention tentative one-qualifying-game weeks. Historical FPTS use the selected revision's league scoring.
 - **Box-score stats.** Where present, `statsIfPlays` contains full-game stat quantiles, and `rareEventOddsIfPlays` contains the chances of at least one and at least two blocks or steals. Saved revisions can use different models or omit newer fields. Box-score and fantasy-score forecasts can use different draws. Use `projectedFpts` directly for fantasy scoring.
@@ -72,6 +74,7 @@
   --player 1627750 --last-n 10 --window teamGames
 python3 -m fantasy_projections player-lookup --league "$league_id" --roster "$roster_id" \
   --player 1627750
+python3 -m fantasy_projections schedule show --league "$league_id" --season 2026
 ```
 
 A documented role input for a future manual refresh is written with `python3 -m fantasy_projections role-event --player 1627750 --type minutes_cap --effective-date 2026-12-18 --known-from 2026-12-17T10:00:00+00:00` (event types and dates are validated; the event stays hidden from forecasts issued before `knownFrom`). Method, validation metrics, and limitations are documented in [FORM_MODEL.md](implementation/FORM_MODEL.md).
````

## Validation

Run from the track copy against temporary copies only. Production database hash was checked before and after validation and remained unchanged.

### Fixture CLI validation on a temp DB copy

Commands run (same sequence as the fixture commands above) on `/tmp/opencode/task-5-validation/fixture/task5.sqlite3`, a copy of `data/player-projections.sqlite3`:

```text
$ python3 -m fantasy_projections.schedule --db "$DB" migrate
{"schemaVersion": 1, "tables": ["matchup_week_boundaries", "schedule_revisions"]}
$ python3 -m fantasy_projections.schedule --db "$DB" migrate
{"schemaVersion": 1, "tables": ["matchup_week_boundaries", "schedule_revisions"]}
$ python3 -m fantasy_projections.schedule --db "$DB" parse-nba --file fantasy_projections/fixtures/task5/nba_schedule_raw.json
{"season": "2026", "games": 7, "postponed": 2, "gameIds": ["0022600805", "0022600902", "0022600801", "0022600803", "0022600804"], "verifiedTipoffs": 0}
$ python3 -m fantasy_projections.schedule --db "$DB" validate-boundaries --file fantasy_projections/fixtures/task5/boundaries_shortened_extended.json
{"valid": true, "weeks": [7, 8, 9], ... "verified": false}
$ python3 -m fantasy_projections.schedule --db "$DB" import-nba ...
{"revisionId": "sched-2026-b24cb359cd8d35c1", ... "knownFrom": "2026-12-01T00:00:00+00:00", "payloadHash": "b24cb359..."}
{"revisionId": "sched-2026-0dc2ebe070bc8877", ... "knownFrom": "2026-12-14T12:00:00+00:00", "payloadHash": "0dc2ebe0..."}
$ python3 -m fantasy_projections.schedule --db "$DB" import-boundaries ...
{"revisionId": "bnd-2026-c0ba3b5494af73b4", ... "verified": false}
$ python3 -m fantasy_projections.schedule --db "$DB" import-fixture ... schedule_contract.json
{"scheduleVersion": "task5-contract-2026-synthetic-r1", "knownFrom": "2026-12-06T12:00:00+00:00", "season": "2026", "games": 3, "boundaries": 2, "boundaryRevisionId": "bnd-2026-6b5327ee6aa43fa8"}
```

`schedule show --cutoff 2026-12-05T00:00:00Z --game-id 0022600805` resolved revision `sched-2026-b24cb359cd8d35c1` with `date: 2026-12-12`, `week: 8`, `postponed: true`, `tipoff: null`, `timingVerified: false`, `rescheduleUnresolved: true`, `gradingEligible: false`, `weekAssignmentSource: nba_schedule_week`, `weekAssignmentVerified: false`; its `actualResolution` resolved revision `sched-2026-0dc2ebe070bc8877` with `date: 2026-12-15`, `week: 9`, `tipoff: 2026-12-15T22:00:00+00:00`, `tipoffSource: scheduled_time_fallback`, `timingVerified: false`, `scheduledTimeFallback: true`, `rescheduleUnresolved: false`, `gradingEligible: true`, `weekAssignmentSource: sleeper_matchup_boundaries_provisional`, `weekAssignmentVerified: false`. A cutoff after the later imports resolved the moved game and boundaries the same way. Database counts after import were 5 schedule revisions, 2 boundary revisions and 4 boundary rows; `PRAGMA integrity_check` returned `ok`.

The real shared NBA schedule was also parsed read-only as a sanity check: season `2026`, 1230 games, 25 NBA weeks, 0 postponed, 0 verified tipoffs, status counts `{1: 867, 3: 363}`, first IDs `0022600001`, `0022600002`, `0022600003` (leading zeros preserved), and 1230 forecastable games.

### Requested offline refresh and existing snapshot validation

A bounded offline refresh was run on a separate temp copy `/tmp/opencode/task-5-validation/refresh.sqlite3` copied from `data/player-projections.sqlite3`:

```sh
time python3 -m fantasy_projections --db "$DB" refresh \
  --league 1411448359499075584 --username aetherxt --roster 7 --offline \
  > /tmp/opencode/task-5-validation/refresh.out.json
```

It completed in `8m12.661s`, produced a 278,966-byte JSON result and raised roster 7 snapshots from 10 to 11 (latest `issued: 2026-12-19T12:48:30+00:00`; existing snapshots remained). The schedule source was `saved` (`fetchedAt: 2026-12-16T12:31:32+00:00`, error `Offline schedule`, `scheduleVersion: sched-2026-ca9b5fb076db6065`, no boundaries imported in this copy). Latest snapshot metadata: `modelVersion: quarter-role-closing-6`, `scoringVersion: 37f110a6426b573b`, `scheduleVersion: sched-2026-ca9b5fb076db6065`, `currentWeek: 9`, `dataThrough: 2026-12-15`. Sample latest forecast for LeBron James (`2544`, game `0022600410`): `week: 10`, `date: 2026-12-21`, `tipoff: 2026-12-22T00:00:00+00:00`, `weekAssignmentSource: nba_schedule_week`, `weekAssignmentVerified: false`, `forecastBasis: assumes_playing`. Oldest snapshot lacked `scheduleVersion` (`publicMeta.scheduleVersion: null`); reading it with `player_view` preserved `week: 9`, `date: 2026-12-17`, `tipoff: 2026-12-18T00:00:00Z` and defaulted `weekAssignmentSource: saved_snapshot_week` and `weekAssignmentVerified: false`.

Player lookup sample (`player-lookup --player 2544 --roster 7`) returned 4 games and 2 `weekCounts`; week 9 reported `scheduled: 1`, `played: 1`, `missed: 0`, `qualifying: 1`, `forecastGames: 0`, `eligibleForecasts: 0`, `minutesFloor: 19.44`, `tentative: true`, `scheduleVerified: false`, `teamScheduledOneGame: true`, `singleQualifyingAppearance: true`, `oneEligibleGameRemaining: false`; week 10 reported 4 eligible forecasts and `teamScheduledOneGame: false`.

Scorecard/evaluation checks on the refreshed copy after the final code changes: `update_scorecard` returned `written: 0`, `scoringVersions: ["37f110a6426b573b"]`, `pendingInputs: 1078` in 3.02s with `PRAGMA integrity_check: ok`; persisted inputs were 1078 `assumes_playing` and 27 `official_status_zero`; `evaluate` returned `unmatchedFinals: 674`, `statusZeroExcluded: 15`, `nonAppearancesExcluded: 0`, `unverifiedTimingExcluded: 0`, `models: []`; `scorecard` returned `recordCount: 0` (no future finals exist in the snapshot data through 2026-12-15). `schedule show` on the refreshed copy returned 1230 games, 0 boundaries, 1 revision and `scheduleVersion: sched-2026-ca9b5fb076db6065`. Production `data/player-projections.sqlite3` hash remained `b4a7e6562c7c5332df630e6317abe8f667b0405390c71180073ea0615a5f64ba`.

### Tests

`python3 -m unittest fantasy_projections.test_form fantasy_projections.test_projections -q` → `Ran 77 tests ... OK` (the only two test modules in the workspace; form tests unchanged at 33, projection/joint/opportunity/task-5 tests account for the rest). New `ScheduleAndGradingTest` cases:

1. `test_schema_migration_is_idempotent_and_boundaries_validate` — migration twice, required columns, UTC normalization, start-inclusive/end-exclusive lookup, rejection of week <= 0, naive timestamps, start >= end, overlaps, gaps, duplicate weeks and synthetic verified rows; verified source acceptance and cutoff visibility.
2. `test_nba_parser_preserves_ids_statuses_and_postponements` — leading-zero IDs, status/postponement retention, rejected synthetic verified tipoff, official verified start, 2027 rollover.
3. `test_point_in_time_revisions_resolve_cross_week_changes_and_rollover` — point-in-time newest-known revisions, cross-week postponement, changed tipoff, unknown actual start fallback, unresolved reschedule exclusion, official verified start overlay, season rollover, shortened/extended week assignment.
4. `test_contract_fixture_import_and_legacy_fallback` — contract loader/idempotency, boundary-only fixture loader, unverified boundary labels, legacy snapshot fallback.
5. `test_grading_recalculates_lead_and_excludes_at_or_after_actual_tipoff` — relocated game date/week, recomputed lead from saved `issuedAt`, lead cutoff/date filters, at-tipoff exclusion in scorecard/evaluation.
6. `test_unresolved_reschedule_is_unverified_and_changed_tipoff_falls_back` — unresolved reschedule excluded and reported, changed scheduled tipoff scored with scheduled-time fallback lead.
7. `test_scorecard_date_filter_resolves_status_exclusion_across_dates` — status exclusion suppresses old dated record before and after snapshot expiry; minimum lead selects earlier eligible forecast.
8. `test_week_counts_separate_one_game_missed_cap_and_remaining` — one-game team week, single qualifying appearance, missed game, capped minutes floor, one eligible remaining forecast, legacy field defaults.
9. `test_one_eligible_game_inherits_single_game_probability` — weekly Lock-In probability inheritance, unavailable game ignored, week games don't alter per-game probability, forecast scheduled tipoff/assignment fields.
10. `test_grading_recalculates_lead_from_official_start_and_clears_stale_grade` — official verified start moves earlier than persisted `issuedAt`, stale grade cleared, later official correction restores grade with lead recalculated from the same saved `issuedAt`.

## Limitations and non-goals

- A verified actual start is only as available as an imported official record; the NBA schedule feed used by refresh has scheduled times and leaves `verifiedTipoff` null. Tests inject official-record starts in temporary databases; no fixture claims a verified actual start.
- Sleeper matchup boundaries are not supplied by saved league settings. No authoritative live Sleeper boundary feed was integrated; imports remain explicit local transcription/API. Provisional/unverified weeks are labelled and never marked verified, so verified Lock-In grading can gate on `weekAssignmentVerified`.
- Task 5 does not implement Task 4's decision log/finalization, Task 6's weekly/player outputs, Task 7 retention/pruning or Task 8 model candidates; it does not fix to-fix items 5 or 6.
- The refreshed copy has no graded future results, so realistic scorecard/evaluation counts are zero/sparse; synthetic tests exercise grading, status exclusion and reschedule paths.
