# Part I task 10 — Populate and verify the actual Sleeper matchup calendar

- **Report creation (UTC):** `2026-12-19T21:11:18Z` (`20261219-211118`)
- **Plan entry:** [Part I task 10](../plan/next-model-improvements-legacy.md#10-populate-and-verify-the-actual-sleeper-matchup-calendar)
- **Work location:** `/home/aether/Documents/fantasy/fantasy-projections-track-p1-t10-20261219-173500`
- **Track DB:** `data/player-projections.sqlite3`, 77,139,968 bytes, SHA-256 `c4e07da2315916bfa9169c382cbb3a67411bc08c8cdb41103fc13c65f0c4571e`, `PRAGMA integrity_check = ok`
- **DB outcome:** **unchanged; zero calendar rows were populated.** `schedule_revisions = 0`, `matchup_week_boundaries = 0`, `snapshots = 10`, `appearances = 42,546`, `team_games = 3,224`, `lock_in_decisions = 0`, `lock_in_decision_results = 0`. Latest snapshot remains league `1411448359499075584`, roster `7`, issued `2026-12-17T10:27:02+00:00`.
- **Main / frozen baseline / shared parent data:** never modified. All source probes were read-only; all audit writes used temporary SQLite databases under `/tmp/opencode/p1-t10-audit/` (removed after this report was written).
- **Tasks marked complete:** none. Plan files were not edited; task 10 remains unchecked.

## 1. Outcome summary

- **No authoritative read-only Sleeper source for matchup-week start/end boundaries was found.** Public Sleeper league, state, matchup, schedule and stats endpoints, the league page, GraphQL probes, and the user's saved local files expose matchup week numbers and game/date listings, but **no authoritative Sleeper league matchup-week start/end timestamps**.
- Because no authoritative boundary evidence exists, the task-10 checklist rule was followed: **retain labelled provisional NBA week numbers, do not fabricate or infer verified boundaries, and do not populate the track or main databases with synthetic fixtures.** Verified real-calendar coverage is therefore **0 boundaries** and `schedule_revisions = 0` / `matchup_week_boundaries = 0`.
- The importer/resolver/service/CLI/API/Lock-In paths were extended and verified for **explicit dated local transcription** of the Sleeper matchup calendar when the user supplies one. The verified-source allowlist remains only `sleeper_matchup_calendar`; the default transcription source (`sleeper_matchup_boundaries_transcription`) stays provisional unless explicitly imported as verified with a real transcription.
- All temporary-DB audit cases passed: importer validation/metadata/DST/revisions/isolation, resolver boundary cases (including one-game/shortened/extended weeks, cross-week postponement/movement, canceled games, missing actual starts, no-boundary fallback, ordered calendar and season rollover), task 2/3 normal query paths, refresh/history/CLI/API integration, real `service._refresh` metadata integration on a small temp DB, CLI boundary validation/import/show, and decision-odds/grading integration.
- Full suite: **123 tests passed** (the repository has two test modules: `fantasy_projections.test_projections` and `fantasy_projections.test_form`).
- **Remaining task-10 blocker:** an actual verified or dated local transcription of league `1411448359499075584`'s Sleeper matchup calendar is still required before any real boundary rows may be imported into main. Exact source-probe and import commands are in section 6.

## 2. Read-only Sleeper and local-source audit

Probes were saved transiently under `/tmp/opencode/p1-t10-probe/` (removed during cleanup); response headers record observation around `2026-12-19T18:00Z`. No responses were written into the track or shared data trees.

| Probe (read-only) | Result | Boundary evidence? |
| --- | --- | --- |
| `GET https://api.sleeper.app/v1/state/nba` | `week = 9`, `season = 2026`, `season_type = regular`, `season_start_date = 2026-10-20`, `league_create_season_start_date = 2026-10-20`. Keys: `display_week`, `league_create_season`, `league_create_season_start_date`, `league_season`, `leg`, `previous_season`, `season`, `season_has_scores`, `season_start_date`, `season_type`, `week`. | No. `season_start_date` is season-start metadata, not weekly matchup boundaries. No start/end/boundary keys. |
| `GET https://api.sleeper.app/v1/league/1411448359499075584` | League `Fantasy`, season `2026`, sport `nba`, 8 rosters, `previous_league_id = null`. Metadata only `auto_continue`, `keeper_deadline`. Settings include week numbering only: `start_week = 1`, `playoff_week_start = 22`, `waiver_after_game_start = 1`, `waiver_day_of_week = 0`. | No calendar/boundary object or timestamps. |
| `GET https://api.sleeper.app/v1/league/1411448359499075584/matchups/{1..25}` (plus probe of week 26) | Each populated week (1–25) returned 8 roster matchup rows; week 26 returned 0 rows. Week-8 keys: `custom_points`, `matchup_id`, `players`, `players_points`, `points`, `roster_id`, `starters`, `starters_points`. | No. No boundary-like keys on any matchup row. |
| `GET https://api.sleeper.com/schedule/nba/regular/2026` (and `/2025` probe) | 1,231 games across 25 weeks, weeks 1–25; every game has only keys `away`, `date`, `game_id`, `home`, `status`, `week`. | No. No start/end or boundary timestamps; `date` is a game listing field, not a matchup-week boundary. |
| Sleeper league page HTML, `/v1/players/nba`, regular-season stats endpoints, and GraphQL introspection/query probes | No boundary data. GraphQL query returned only `matchup_legs_raw` containing `leg`, `roster_id`, and `starters_games`; introspection returned no usable schema fields. Unknown routes returned Sleeper 404 redirect HTML. | No. No start/end timestamps. |
| Shared parent local files (read-only): `/home/aether/Documents/fantasy/data/schedule.json` | NBA league schedule with `leagueSchedule.weeks` containing 26 NBA week-number entries with `startDate`/`endDate`, and games with `gameDateTimeUTC`/`gameDateTimeEst`. | Not Sleeper matchup boundaries. These are NBA official week-number intervals, not authoritative Sleeper league week boundaries or actual starts. |
| Shared parent saved matchup snapshots: `/home/aether/Documents/fantasy/data/sleeper/1411448359499075584/week-*-matchup-*.json`, `league-*.json`, `rosters.json` | 18 saved matchup snapshots with `checked_at_hk` / `fetched_at_utc` capture times and current listed matchups/points; league and roster snapshots contain no matchup calendar. | No. Capture times are observation times of the files, not league matchup-week boundaries; cannot be used as verified starts/ends. |

**Source conclusion:** `authoritative_boundaries_available = false`. The NBA official schedule in the saved parent data can supply scheduled game tipoffs and NBA week numbers, but not verified Sleeper matchup calendar boundaries. No provisional numeric week was promoted to verified.

## 3. Implementation changes (track copy only)

Changed files (main project remains byte-identical to its pre-task state for these files):

| File | Changes |
| --- | --- |
| `fantasy_projections/schedule.py` | Boundary metadata/validation (`league`, `season`, positive unique `week`, timezone-qualified `startAt`/`endAt`, explicit `timezone`, `observedAt`/`knownFrom`, `sourceVersion`, content `sourceHash`/`payloadHash`, `verified`/`provisional`); DST-aware UTC normalization preserving input timestamp strings and timezone label; start-inclusive/end-exclusive interval comparator; reject start >= end, overlaps, undeclared gaps, invalid timezones, unverified source requesting verified status, and conflicting explicit revision IDs; `allow_gaps` for intentional gaps; idempotent duplicate import, new revision for later observation/change, older revisions preserved by cutoff; league/season isolation; `validate_boundary_payload`/`import_boundary_payload` helpers. Resolver now handles stable NBA game IDs, ordered calendar boundaries, explicit scheduled vs verified actual tipoff, canceled/postponed/rescheduled markers, missing tipoffs, moved-game discrepancies, coverage gaps, and preserves earlier saved decision/forecast metadata. Added ordered calendar/week rollover helpers (`next_week_in_calendar`, `calendar_week_context`), `schedule_fixture_for_snapshot`, and league-isolated `schedule_state` with calendar/week context. |
| `fantasy_projections/service.py` | Extracted `refresh_week_window` so refresh resolves current week, next week and forecast weeks from the ordered boundary calendar known at refresh time, with explicitly labelled provisional numeric fallback when no verified/provisional boundary exists. Snapshot now stores `boundaryRevisionId`, `nextWeek`, `forecastWeeks`, `currentWeekSource`, `currentWeekVerified`, `weekOrder` and `scheduleCalendar` (revision, source, hash, observation/known timestamps, verification, week context). `public_meta` exposes the same calendar metadata; `player_history` reads the stored snapshot's exact boundary calendar/revision for weekly highs and schedule coverage rather than resolving against a later revision. |
| `fantasy_projections/lock_in.py` | Decision odds, `gameInputs`, and finalization entries carry the exact snapshot `boundaryRevisionId`, verification/source metadata and `weekOrder`; grading/finalization `scheduleVerification` records boundary revision IDs per game, coverage gaps and discrepancies while preserving the original decision week and game set. |
| `fantasy_projections/__main__.py` | `schedule validate-boundaries` and `schedule import-boundaries` use payload metadata helpers; CLI accepts payload or flag values for league/season/known-from/source/observed-at/source-version/timezone, `--allow-gaps`, and `--verified` (still restricted to the verified source allowlist). |
| `fantasy_projections/openapi.json` | Documents roster/snapshot calendar fields (`boundaryRevisionId`, `nextWeek`, `forecastWeeks`, `currentWeekSource`, `currentWeekVerified`, `weekOrder`, `scheduleCalendar`), History `scheduleCalendar`, `ScheduleCalendar` schema, and richer schedule-endpoint behavior. Validated as OpenAPI `3.1.0`: 10 paths, 17 schemas, 17 unique `$ref`s all resolve. |
| `fantasy_projections/test_projections.py` | Added task-10 tests: `test_task10_boundary_metadata_revisions_validation_gaps_and_isolation`, `test_task10_resolver_cases_ordered_calendar_and_rollover`, `test_task10_decision_odds_and_finalization_share_boundary_revision`. |
| `fantasy_projections/test_form.py` | Added task-10 tests: `test_player_history_uses_snapshot_boundary_revision_from_stored_calendar`, `test_refresh_week_window_uses_ordered_boundary_calendar_with_provisional_fallback`. |

No new dependencies, no README/usage edits, no plan edits, and no fixture files were copied into the track or main data directories.

### 3.1 Explicit labels and source rules

- Verified boundary source allowlist: `{"sleeper_matchup_calendar"}`.
- Default transcription source: `sleeper_matchup_boundaries_transcription` (provisional unless imported as verified from a real explicit transcription source).
- Provisional/unverified labels: `sleeper_matchup_boundaries_provisional`, `synthetic_local_fixture`, `contract_fixture`, `sleeper_calendar_fallback`.
- No-boundary numeric fallback: `currentWeekSource = numerical_nba_week_fallback`, `currentWeekVerified = false`, calendar `available = false`, reason `NO_MATCHUP_BOUNDARY_REVISION`; forecast weeks remain current week plus one only as unverified numeric fallback.
- Explicit coverage-gap labels include: `NO_MATCHUP_BOUNDARY_REVISION`, `UNVERIFIED_MATCHUP_BOUNDARIES`, `GAME_CANCELED`, `MISSING_GAME_TIPOFF`, `ACTUAL_TIPOFF_UNVERIFIED`, `RESCHEDULE_UNRESOLVED`, `WEEK_ASSIGNMENT_UNVERIFIED`.

## 4. Verification commands and results

### 4.1 Full tests and static checks (track copy)

```sh
cd /home/aether/Documents/fantasy/fantasy-projections-track-p1-t10-20261219-173500
python3 -m py_compile fantasy_projections/*.py
python3 -m unittest fantasy_projections.test_projections fantasy_projections.test_form
```

- `py_compile`: passed.
- Full suite: **Ran 123 tests in 1.877s — OK** (five new task-10 tests included).
- OpenAPI JSON validation: valid JSON, `openapi 3.1.0`, 10 paths, 17 schemas, 17 unique `$ref`s, 0 unresolved references, `ScheduleCalendar` schema present.
- Track DB post-audit check: `PRAGMA integrity_check = ok`; counts `schedule_revisions = 0`, `matchup_week_boundaries = 0`, `snapshots = 10`, `appearances = 42,546`, `team_games = 3,224`, `lock_in_decisions = 0`, `lock_in_decision_results = 0`; SHA-256 and size unchanged.

### 4.2 Temporary-DB audit matrix

Temporary audit harness (run from the track copy, all fixtures written only to temp SQLite DBs under `/tmp/opencode/p1-t10-audit/`):

```sh
python3 /tmp/opencode/p1-t10-audit/run_audit.py
```

Result: **8 / 8 cases passed**. Captured evidence:

| Audit case | Result and captured evidence |
| --- | --- |
| `sleeper_readonly_probe_audit` | Passed. State `week = 9`, `season = 2026`; no boundary-like state keys; league has no calendar; matchup week-8 keys have no boundary keys; schedule has 1,231 games / 25 weeks (weeks 1–25) with only `away,date,game_id,home,status,week`; `season_start_date` and `league_create_season_start_date` are metadata only; `authoritativeBoundariesAvailable = false`. |
| `importer_metadata_dst_duplicate_conflict_isolation` | Passed. Rejected: unverified source with `verified=true` (`week 8 cannot be verified from source 'synthetic_local_fixture'...`), invalid timezone (`Not/A_Zone`), undeclared gap between weeks 8 and 10; overlap rejected (`boundary overlap between weeks 8 and 9`); conflicting explicit revision rejected (`boundary revision rev-explicit already exists with a different payload`). First verified temp revision `bnd-2026-0bea3dc61ae5966a`, source version `calendar-v1`, source hash prefix `0bea3dc61ae5966a`, observed `2026-12-01T00:00:00+00:00`, known-from `2026-12-01T01:00:00+00:00`, timezone `America/New_York`; American/New_York DST start/end normalized to `2026-10-27T04:00:00+00:00` / `2026-11-03T05:00:00+00:00`; explicit 7-day gap reported (`604800` seconds); exact duplicate returned `duplicate = true` with same revision ID; later same-payload observation created `bnd-2026-0bea3dc61ae5966a-0028c064` while cutoff reads at the earlier time still returned the first revision; changed payload created `rev-changed` while preserving prior revision contents; league-2 import (`bnd-2026-50a2d04fda972880`) did not leak into league-1 state (`rev-changed`). |
| `resolver_boundary_cases_ordered_calendar_rollover` | Passed. Exact start-inclusive boundary: game at `2026-12-14T05:00:00Z` resolved week 9 (`date 2026-12-14`, revision `bnd-2026-1141dc51584d9ac9`); one second earlier resolved week 8. Two games on same local ET calendar date `2026-12-13` fell on opposite sides of the boundary (`g-same-a` week 8, `g-same-b` week 9). Shortened one-game week 8 count = 1; extended week 9 count = 2, both verified. Canceled game: `gradingEligible = false`, gaps `GAME_CANCELED`, `ACTUAL_TIPOFF_UNVERIFIED`. Missing actual start: `tipoffSource = missing`, `timingVerified = false`, gaps `WEEK_ASSIGNMENT_UNVERIFIED`, `MISSING_GAME_TIPOFF`, `ACTUAL_TIPOFF_UNVERIFIED`, `RESCHEDULE_UNRESOLVED`. Official record preserved `scheduledTipoff = 2026-12-12T23:00:00+00:00` separately from `verifiedTipoff = 2026-12-13T00:05:00+00:00` with `timingVerified = true`. Moved game saved as week 8/date `2026-12-12` resolved actual week 9/date `2026-12-15` with discrepancies for `week`, `date`, `scheduledTipoff`. No-boundary resolution had `boundaryRevisionId = null`, `weekAssignmentSource = saved_snapshot_week`, unverified week and gaps `NO_SCHEDULE_REVISION`, `NO_MATCHUP_BOUNDARY_REVISION`, `WEEK_ASSIGNMENT_UNVERIFIED`, `ACTUAL_TIPOFF_UNVERIFIED`; state remained provisional. Unverified import stayed provisional with `UNVERIFIED_MATCHUP_BOUNDARIES`. Ordered irregular calendar `[1, 2, 5, 7]`: next after 2 = 5, next after 7 = `null`, context for `2026-11-12T12:00:00Z` was current 5/next 7/forecast `[5, 7]`, final-week context forecast `[7]` with `nextWeek = null`, provisional fallback forecast `[24, 25]` unverified. Season rollover imported 2027 boundaries (`bnd-2027-36075d9ee794feab`) and resolved 2027 week 1 game with `weekAssignmentVerified = true` while 2026 game still resolved season 2026 week 9. |
| `task2_task3_normal_query_path` | Passed. Loaded the task-5 schedule resolver via `weekly_validation._load_schedule` on a temp DB with verified boundaries: grouping `task5_schedule_resolver_boundaries`, revision `bnd-2026-d4fe7eba4975882f`, 5 boundary-assigned games verified (`0022600801`, `0022600803`, `0022600804`, `0022600806`, `0022600901`), 7 resolved games; historical week-8 and week-9 games resolved through the normal query path. |
| `refresh_history_cli_api_integration` | Passed. `refresh_week_window` returned current 9 / next 10 / forecast `[9, 10]`, revision `bnd-2026-46ebaf7762326377`, verified true. Stored-calendar `player_history` returned the snapshot revision, week-8 scheduled games = 2 verified, kept old snapshot revision `bnd-2026-46ebaf7762326377` after a later boundary revision `bnd-2026-32cd6f8875cd7d98` was imported, while new schedule state selected the later revision. CLI `schedule show --cutoff` returned the old revision with verified week context; loopback HTTP `/api/v1/leagues/1/schedule` and `/history` returned the same verified revision. |
| `actual_refresh_snapshot_history_decision_integration` | Passed on a small synthetic temp DB. Full `service._refresh(..., offline=True)` completed in 0.07s with revision `bnd-2026-3ebc07acfda81e6d`, current 9 / next 10 / forecast `[9, 10]`, week order `[9, 10]`, `currentWeekSource = sleeper_matchup_boundaries`, verified calendar observed `2026-12-01T00:00:00+00:00`, source version `actual-refresh-v1`, source hash `3ebc07acfda81e6deda4043c8f1fabb7e2fb03dfa000dc183ef5bbc9b66fa803`. Stored snapshots forecast 3 players with goal game IDs `0022600901` (week 9) and `0022600902` (week 10), each `weekAssignmentSource = sleeper_matchup_boundaries`, `weekAssignmentVerified = true`. `public_meta` and stored snapshot exposed the same revision/calendar; `player_history` returned the same revision and schedule coverage; Lock-In decision odds (`li_80438f996e1c1f588407df6b`) and `gameInputs[0]` carried the same revision, verified flag, source version `actual-refresh-v1`, and week order. Importing later revision `bnd-2026-58c439db90fdce19` preserved older snapshot/history/decision revision `bnd-2026-3ebc07acfda81e6d` while new state selected the later revision. |
| `cli_boundary_validate_import_show` | Passed. `schedule validate-boundaries --file ... --timezone America/New_York` returned valid, week order `[8, 9]`, timezone `America/New_York`. `schedule import-boundaries --file ...` imported verified revision `bnd-2026-743e486f90b90214` with normalized UTC starts (`2026-12-07T05:00:00+00:00` from input `2026-12-07T00:00:00-05:00`), explicit observed-at `2026-12-01T00:00:00+00:00`, source version `cli-v1`. Re-import returned `duplicate = true` with the same revision ID. Import of changed payload with the same revision ID exited non-zero (`conflictRejected = true`). `schedule show --cutoff 2026-12-10T00:00:00Z` returned revision `bnd-2026-743e486f90b90214`, verified boundaries, week context current 8/next 9/forecast `[8, 9]`. |
| `decision_odds_grading_integration` | Passed. Decision odds and `gameInputs` carried revision `bnd-2026-506790e69e0bc46d`, verified true, source version `calendar-v1`. Grading resolved status `graded`, resolver `resolve_game_final`, task-5 resolver integrated, `boundaryRevisionIds = ["bnd-2026-506790e69e0bc46d"]`, per-game revision mapping for `0022600805`, and gap `ACTUAL_TIPOFF_UNVERIFIED`. Cross-week pending case preserved original week 8 and reported actual week 9 with `reschedule_pending_verification` and the same boundary revision. |

### 4.3 Coverage limitations observed during verification

- A full `service.refresh` attempt against a copied track DB (large 42,546-appearance dataset) timed out after 240 seconds; it was not completed or used as a passing result. The refresh integration requirement was instead verified end-to-end on a small temporary DB with synthetic history and verified temp-only boundaries (`service._refresh` completed in 0.07s) plus the `refresh_week_window` integration case. This is a runtime coverage limitation for the large historical DB, not a failure of the boundary logic; the track DB was never refreshed or modified.
- No real verified or user-transcribed Sleeper calendar exists, so the required real-calendar comparison, real irregular/one-game/split week replay, real cross-week postponement, and real season rollover remain untested against actual league data. All executed calendar fixtures were synthetic audit inputs in temporary databases only.

## 5. Verified coverage, provisional behavior, and blockers

| Item | Current status |
| --- | --- |
| Authoritative read-only Sleeper boundary source | **Unavailable.** No start/end boundary timestamps in probed public endpoints, league page, GraphQL probes, or local saved files. |
| Real verified/transcribed boundaries in track DB | **0** (`schedule_revisions = 0`, `matchup_week_boundaries = 0`). |
| Real verified/transcribed boundaries in main DB | **0** (not touched by this task). |
| Provisional fallback | Preserved and explicitly labelled: current/next-week forecasts can use numeric NBA week numbers with `numerical_nba_week_fallback` / `sleeper_matchup_boundaries_provisional` labels and unverified week assignments. |
| Weekly highs / current and next-week forecasts / decision odds consistency | Verified in temp DBs: snapshot `boundaryRevisionId` and stored `scheduleCalendar` drive refresh windows, schedule week counts/weekly highs, player history, and decision odds/`gameInputs`/finalization metadata; later revisions do not rewrite earlier snapshots, history, or decisions. |
| Actual Sleeper calendar comparison | Blocked until a real verified/dated transcription is supplied. |
| Main DB population | Blocked per task rule (only real verified/transcribed sources may populate main; no real source available). |
| Large copied-DB full refresh timing | Timed out at 240s; small temp-DB `_refresh` integration passed. |

## 6. Exact reproducing commands and source/import contract

### 6.1 Read-only Sleeper probes (no writes)

```sh
curl -sS https://api.sleeper.app/v1/state/nba
curl -sS https://api.sleeper.app/v1/league/1411448359499075584
for week in $(seq 1 25); do
  curl -sS "https://api.sleeper.app/v1/league/1411448359499075584/matchups/${week}"
done
curl -sS https://api.sleeper.com/schedule/nba/regular/2026
```

These commands reproduce the probe fields in section 2 and show why no authoritative matchup boundaries are available from those endpoints. Do not import an inferred calendar as verified.

### 6.2 Local transcription payload contract (only when a real dated transcription exists)

No real payload is available in this task, so none was written to the track/main DB. The payload contract accepted by `schedule import-boundaries` / `schedule validate-boundaries` is:

```json
{
  "leagueId": "1411448359499075584",
  "season": "2026",
  "source": "sleeper_matchup_calendar",
  "verified": true,
  "knownFrom": "<ISO-8601 timestamp with timezone>",
  "observedAt": "<ISO-8601 timestamp with timezone; actual source observation time>",
  "sourceVersion": "<source calendar revision/version string>",
  "timezone": "America/New_York",
  "allowGaps": false,
  "boundaries": [
    {
      "week": 1,
      "startAt": "<ISO-8601 start timestamp with explicit timezone>",
      "endAt": "<ISO-8601 end timestamp with explicit timezone>"
    }
  ]
}
```

Rules: `startAt` is inclusive, `endAt` is exclusive; provide real timestamps with explicit timezone (or rely on the payload/flags timezone for offset-aware inputs); observed and known-from timestamps are distinct fields when supplied; the source hash is derived from the stored normalized payload (`sourceHash`/`payloadHash`); `verified` is accepted only from the allowlisted source `sleeper_matchup_calendar`; gaps are rejected unless `--allow-gaps`/`allowGaps` is set; duplicate imports are idempotent; later observations/changes create new revisions while preserving older ones. The angle-bracket values above are placeholders, not data to import.

Exact CLI commands once the real payload path exists (substitute the real file path, never synthetic test fixtures):

```sh
cd /home/aether/Documents/fantasy/fantasy-projections-track-p1-t10-20261219-173500
python3 -m fantasy_projections --db data/player-projections.sqlite3 \
  schedule validate-boundaries --file /path/to/real-sleeper-matchup-calendar-2026.json
python3 -m fantasy_projections --db data/player-projections.sqlite3 \
  schedule import-boundaries --file /path/to/real-sleeper-matchup-calendar-2026.json
python3 -m fantasy_projections --db data/player-projections.sqlite3 \
  schedule show --league 1411448359499075584 --season 2026
```

(For a known intentional gap such as an all-star break, add `--allow-gaps` to both validate and import; for explicit CLI metadata, flags `--league`, `--season`, `--known-from`, `--source`, `--observed-at`, `--source-version`, and `--timezone` are supported. Do not use `--verified` with any source other than `sleeper_matchup_calendar`; the importer rejects it.)

Read paths that expose the calendar after a real import:

```sh
python3 -m fantasy_projections --db data/player-projections.sqlite3 \
  schedule show --league 1411448359499075584 --season 2026 --cutoff <ISO-8601>
python3 -m fantasy_projections --db data/player-projections.sqlite3 \
  player-history --league 1411448359499075584 --roster 7 --player 1627750 --last-n 10
# HTTP API (after starting serve):
# GET /api/v1/leagues/1411448359499075584/schedule?season=2026&cutoff=<encoded ISO-8601>
# GET /api/v1/leagues/1411448359499075584/players/1627750/history?rosterId=7&asOf=<encoded ISO-8601>&lastN=10
```

## 7. Track copy preservation and cleanup

- Track DB file was not written: same size, SHA-256 `c4e07da2315916bfa9169c382cbb3a67411bc08c8cdb41103fc13c65f0c4571e`, timestamps preserved at `2026-12-20 01:35:03 +0800`; `PRAGMA integrity_check = ok`; zero schedule revisions/boundaries and original snapshot/appearance counts.
- Main project, frozen baseline, other tracks, and shared parent data were read-only and untouched.
- Plan task 10 remains unchecked; no plan files changed.
- Temporary audit/probe directories `/tmp/opencode/p1-t10-audit/` and `/tmp/opencode/p1-t10-probe/` were removed after this report was saved; no synthetic verified fixtures remain outside temporary test execution.
