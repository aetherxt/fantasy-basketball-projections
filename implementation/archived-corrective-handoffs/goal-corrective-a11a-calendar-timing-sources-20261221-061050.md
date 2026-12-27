# A11a — Sleeper calendar and verified timing sources

- **Generated (UTC):** `2026-12-21T06:10:50Z` (`20261221-061050`)
- **Assignment:** corrective goal **A11a** in [`plan/corrective-audit/data-readiness-and-part-i-replay.md`](../../../../plan/corrective-audit/data-readiness-and-part-i-replay.md) (also references [`plan/next-model-improvements.md`](../../../../plan/next-model-improvements.md) naming and handoff rules)
- **Track (only writable area):** `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-a11a-20261221-022627`
- **Baseline (read-only):** `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-20261221-022627`
- **Pinned Python:** `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python`
- **Coverage manifest / handoff:** `implementation/goal-corrective-a11a-calendar-timing-coverage-20261221-061050.json`
- **Unified patch against baseline:** `implementation/goal-corrective-a11a-patch-20261221-061050.diff`
- **Status:** implementation, real-evidence investigation, fixture tests, temp restored-DB verification, coverage manifest, report and patch complete in the isolated track. No merge, activation, default forecast change, refresh, or pruning behavior change was performed.

## 1. Outcome summary

- **Authoritative selected-league Sleeper matchup calendar remains unavailable.** All probed/read public Sleeper endpoints and saved local Sleeper files still expose only week numbers, matchups, or game listings, never league matchup-week start/end boundary timestamps. This matches the earlier task-10 report (`implementation/part-1-task-10-populate-verify-sleeper-matchup-calendar-20261219-211118.md`).
- **Verified calendar coverage remains zero.** No assumed NBA week or NBA week metadata was promoted to verified Sleeper boundaries; verified allowlist remains only `sleeper_matchup_calendar`.
- **Real dated third-party BKA timing evidence was found and imported as explicitly provisional only.** BKA `/api/league-week` `week_span` observations exist for league `1411448359499075584` weeks 4 and 5:
  - week 4: `[1794200400, 1794805200]` = `2026-11-09T05:00:00+00:00` → `2026-11-16T05:00:00+00:00` (`as_of 2026-11-11T09:53:09.267127+00:00`),
  - week 5: `[1794805200, 1795410000]` = `2026-11-16T05:00:00+00:00` → `2026-11-23T05:00:00+00:00` (`as_of 2026-11-16T12:38:18.078645+00:00`),
  - the two spans are contiguous (week 4 end == week 5 start). BKA owner-data `week_end` values independently corroborate week-3 end `1794200400` and week-4 end `1794805200`, but `week_start` is null and all weeks are absent, so no missing start was inferred.
  - BKA is **not** an authoritative Sleeper calendar: its public client (`owner-code.body`) uses `week_span` only for probability-history chart scaling, not as a documented boundary contract. All imported BKA rows stay `verified=false`, `provisional=true`, source `bka_league_week_span`, assignment label `bka_league_week_span_provisional`.
- **Missing provider spans are rejected, not fabricated.** A real `fantasy-web` BKA pipeline cache for week 9 has normalized `weekSpan=[]` and no raw `week_span`; the new adapter raises `ValueError` and writes no revision.
- **Verified actual-start timestamps remain unavailable.** The saved NBA official 2026-27 schedule has 1,230 regular-season (`002…`) games with scheduled `gameDateTimeUTC`/status only (1,298 total including 67 preseason `001…` and 1 cup `006…` game); no `timeActual` or actual-start fields exist and all rows have `postponedStatus='N'`. The only saved `timeActual` evidence is 4 Q4 live events (foul/rebounds) for game `0022600103` in `data/source-notes/clingan-2026-10-23.json`, which is not tipoff/period-1 start. Resolved games therefore keep `verifiedTipoff=null`, `timingVerified=false`, `tipoffSource="scheduled_time_fallback"`, `scheduledTimeFallback=true`, and gap `ACTUAL_TIPOFF_UNVERIFIED`.
- **Real irregular/short-week shape evidence is limited to scheduled NBA data**, not verified boundaries: NBA regular-season week 18 has 30 games over 4 game dates (`2027-02-15..18` ET), and week 19 resumes `2027-02-25` ET (game-date gap `2027-02-19..24`, scheduled All-Star break) with 32 games; the real schedule also has 7 regular-season one-game team-weeks (weeks 7, 8, 18, 19; listed in section 2). These are explicitly **not** verified Sleeper/BKA boundaries; the one-game counts are schedule-only coverage until a real calendar exists.
- **Real postponements/reschedules were not found** in shared dated sources; postponement/rollover and synthetic irregular/short/split/all-star-gap shapes are covered by the explicitly labelled `synthetic_calendar_cases.json` fixture only and never imported as verified or used as evidence.

## 2. Real source investigation and reproducible read-only evidence

All paths below are in the shared read-only parent `/home/aether/Documents/fantasy/`. Nothing was written to shared data/research/fantasy-web.

| Evidence | Key observations | Status |
| --- | --- | --- |
| `/home/aether/Documents/fantasy/data/source-notes/bka-league-week-2026-11-11-evening.json` (SHA-256 `87a476260943ff53c06228d8ef678c2baf53a670ac803be391bd7ef26fe78b1f`) | `week=4`, `week_span=[1794200400, 1794805200]`, `as_of=2026-11-11T09:53:09.267127+00:00`. Repeat note `bka-league-week-2026-11-12.json` has the same span with `as_of=2026-11-12T05:31:11.573765+00:00` (collapsed if repeated; conflicting spans rejected). | **Provisional BKA timing evidence only.** |
| `/home/aether/Documents/fantasy/research/subscription-audit-2026-11-16/player-fv-jamal-murray/public-selectors/league-week-control.body` (SHA-256 `ba4b5cc1b3bec34846bc15f5d50d5983d691a8ce357eb653061994d4acbfcfbf`) | `week=5`, `week_span=[1794805200, 1795410000]`, `as_of=2026-11-16T12:38:18.078645+00:00`. Contiguous with observed week 4. | **Provisional BKA timing evidence only.** |
| `/home/aether/Documents/fantasy/research/subscription-audit-2026-11-10/evidence-current-2026-11-11/owner-data.body` and `/home/aether/Documents/fantasy/research/subscription-audit-2026-11-16/player-model-semantics/public-sources/owner-data.body` | `week_recap`: week 3 `week_end=1794200400` (`week_start=null`); week 4 `week_end=1794805200` (`week_start=null`). Corroborates observed ends, cannot supply starts/all weeks. | Corroborating third-party evidence only. |
| `/home/aether/Documents/fantasy/fantasy-web/.pipeline-cache/1411448359499075584.json` | Week 9 cache: `week=9`, `weekSpan=[]`; `raw.leagueWeek` has no `week_span`. | **Missing-provider negative evidence** (importer rejects). |
| `/home/aether/Documents/fantasy/data/schedule.json` (SHA-256 `4ad6ec0027327671b4a406e64e43a55582d8d2ded4168da688452b0dec45738d`, `meta.time=2026-12-13T00:34:55.3455Z`) | 1,298 total games: 1,230 regular-season `002…` + 67 preseason `001…` + 1 cup `006…`. 26 `leagueSchedule.weeks` entries / 25 unique week numbers (week 8 duplicated). All 1,298 games have `postponedStatus='N'`. No `timeActual`/actual-start fields. Regular-season one-game team-weeks: week 7 `GSW 0022600326`; week 8 `DAL 0022601228`, `LAL 0022601224`; week 18 `BKN 0022600838`, `DEN 0022600840`, `SAC 0022600843`; week 19 `GSW 0022600857`. Regular-season game counts by week: week 7=40, week 8=33, week 18=30 (4 game dates Feb 15–18 ET), week 19=32 (resumes Feb 25 ET; no games Feb 19–24 ET). | **Scheduled times and NBA week metadata only; not verified Sleeper boundaries or actual starts.** Note week 8 also contains cup game `0062600001` (BOS/SAS), excluded from regular-season counts. |
| `/home/aether/Documents/fantasy/data/source-notes/clingan-2026-10-23.json` | 4 `timeActual` events in Q4 (`2026-10-24T04:06:53.043Z`..`04:31:36.891Z`) for game `0022600103`; no period-1 start/tipoff. | Not usable as verified game start. |

Read-only probe commands used (also listed in the coverage manifest and section 6):

```sh
python3 -c "import json; d=json.load(open('/home/aether/Documents/fantasy/data/source-notes/bka-league-week-2026-11-11-evening.json')); print(d['week'], d['week_span'], d['as_of'])"
python3 -c "import json; d=json.load(open('/home/aether/Documents/fantasy/research/subscription-audit-2026-11-16/player-fv-jamal-murray/public-selectors/league-week-control.body')); print(d['week'], d['week_span'], d['as_of'])"
python3 -c "import json; d=json.load(open('/home/aether/Documents/fantasy/fantasy-web/.pipeline-cache/1411448359499075584.json')); print(d.get('week'), d.get('weekSpan'), 'leagueWeek' in d.get('raw', {}), (d.get('raw', {}).get('leagueWeek') or {}).get('week_span'))"
python3 -c "import json,collections; d=json.load(open('/home/aether/Documents/fantasy/data/schedule.json')); gs=[g for gd in d['leagueSchedule']['gameDates'] for g in gd['games']]; print(len(gs), sum(g['gameId'].startswith('002') for g in gs), sum('timeActual' in g for g in gs), collections.Counter(g.get('postponedStatus') for g in gs))"
```

## 3. Implementation changes (track copy only)

| File | Changes |
| --- | --- |
| `fantasy_projections/schedule.py` | Added `BKA_WEEK_SPAN_SOURCE="bka_league_week_span"`, `BOUNDARY_ASSIGNMENT_SOURCES`, and `boundary_assignment_source(source, verified)`: verified rows keep `sleeper_matchup_boundaries`; BKA provisional rows get `bka_league_week_span_provisional`; legacy provisional rows keep `sleeper_matchup_boundaries_provisional`. Wired helper through `calendar_week_context`, `assign_game_week`, `resolved_schedule_games` (`boundaryAssignedGames` includes all three labels). Added optional `sourceObservation` propagation through `_store_boundary_revision`, `import_boundaries`, `import_boundary_payload`, `_boundary_payload_fields`, `_boundary_revision_details`, `schedule_state` revision metadata (payload JSON, no new columns/tables). Added BKA adapter `_bka_epoch_seconds_pair`, `_bka_observation_record`, `bka_league_week_boundary_payload`, `load_bka_league_week_observations`: validates epoch-second pair, rejects missing/empty/malformed/conflicting spans, league/season mismatch, and `knownFrom` before latest `as_of`; always emits `verified: false`, `provisional: true`, UTC, `sourceObservation` with provider/endpoint/field/as_of/provenance. Added additive CLI `schedule import-bka-week`. Hardened `normalize_boundaries` so a verified request/override (`default_verified=True` or row verified true) can never bless a source outside the allowlist even when rows explicitly carry `verified: false`. |
| `fantasy_projections/player_schedule.py` | `_normalize_game` uses `schedule_model.boundary_assignment_source(...)` so BKA-derived game assignments surface as `bka_league_week_span_provisional` with `weekAssignmentVerified=false`; verified Sleeper and legacy provisional labels unchanged. |
| `fantasy_projections/service.py` | `refresh_week_window` calendar snapshot source uses the boundary-row source through the helper (with calendar source fallback), so stored `currentWeekSource`/`scheduleCalendar` distinguish BKA provisional from legacy provisional and verified Sleeper. Refresh policy, ordering, retention/pruning defaults unchanged. |
| `fantasy_projections/__main__.py` | Additive `schedule import-bka-week` parser/branch accepting repeatable `--file` saved BKA observations plus optional league/season/known-from/observed-at/source-version/revision-id. |
| `fantasy_projections/openapi.json` | Documents `sourceObservation` on `ScheduleCalendar` and adds `bka_league_week_span_provisional` to the `weekAssignmentSource` description; valid JSON. |
| `fantasy_projections/test_projections.py` | Added `load_task11a_fixture`, `task11a_tempdir`, and `Task11aCalendarAndTimingTest` with 7 tests (see section 4). |
| `fantasy_projections/fixtures/task11a/` | 6 evidence/synthetic fixture files + `manifest.json` (hashes/bytes described below). New directory; no shared data copied. |

**Storage source caveat:** BKA revisions are still stored under the historical internal revision `kind = sleeper_matchup_boundaries` in `schedule_revisions` and existing `matchup_week_boundaries` columns (`source=bka_league_week_span`, `verified=0`), because existing queries/filters key on that internal kind. `source`, `sourceObservation`, `provisional`, and assignment labels distinguish BKA; this legacy kind-name caveat must be preserved by integrators and not mislabeled as Sleeper authority.

**No schema migration or default change:** no tables/columns added; all existing tests and defaults preserved; no refresh triggered; pruning remains off by default.

## 4. Fixtures, tests, and verification

### 4.1 Fixture set (`fantasy_projections/fixtures/task11a/`, listed in its `manifest.json`)

| Fixture | Kind | SHA-256 | Notes |
| --- | --- | --- | --- |
| `bka_league_week_week4_2026-11-11.json` | real evidence extract | `0028768eee111277b81192b2bf872a016191d557297a9b63204ffae5ab751e46` | Week 4 span, `as_of`, source file lineage; provisional only. |
| `bka_league_week_week5_2026-11-16.json` | real evidence extract | `ad66f862634d458f5c8c60b894749929e74543306c440ba698f8b571351ef87c` | Week 5 span, `as_of`, source lineage; provisional only. |
| `bka_league_week_week9_missing_span_2026-12-16.json` | real negative evidence | `74903e2436319cc215fcdf3285647c0464d08d099742562da9a9a1c5d9a6f727` | Empty `weekSpan`, no raw `week_span`; rejected. |
| `nba_schedule_excerpt_weeks4_5.json` | real evidence extract | `0e57e18ee598217d6d8b40074de34d323c278800fa62237af85206d6199d3564` | 2 week entries, 6 selected real games; scheduled tipoffs only. |
| `nba_schedule_excerpt_onegame_break.json` | real evidence extract | `28c2ec3a2c8fde1267bbee8119a20ff4b3182d5ffc1579c93aa7ed08492197f7` | 7 regular-season one-game team-week games, 5 week entries (duplicate week 8 preserved), real week summary counts/game-date distributions. |
| `synthetic_calendar_cases.json` | explicitly synthetic local fixture | `81a2724599e5d72dc50b1b2796764b4184ee2255f192091a41da695619d18738` | Shortened/extended weeks 7–9, irregular gap `[1,2,5,7]`, short week 18 + 6-day break gap before week 19, postponed then rescheduled game; labelled `synthetic: true`, `verified: false`; never source evidence. |

`manifest.json` SHA-256 `7154c10df5964737f4f97664f553bf8d485c4ed41c06de932378e7c2502716cd`; test verifies every fixture hash/byte count and that no fixture is marked `verifiedSource=true`.

### 4.2 Added tests (`Task11aCalendarAndTimingTest`, 7 tests)

1. `test_task11a_fixture_manifest_hashes_and_real_bka_week_spans` — manifest hashes/kinds, real BKA span conversion, contiguous weeks 4–5, `sourceObservation` provenance, `known_from`/as-of ordering, provisional-only flags.
2. `test_task11a_bka_import_as_of_revisions_labels_and_verified_rejection` — week-4-only then combined revision, duplicate detection, point-in-time cutoff resolution, league/season isolation, `schedule_state` week context/source labels, verified override rejection for `bka_league_week_span` at payload/import/normalize levels, inclusive-start/exclusive-end edge probes.
3. `test_task11a_missing_provider_span_rejects_and_fallback_has_no_boundaries` — real week-9 missing span, malformed/conflicting span rejection, repeated identical span collapse, no-revision-on-error, no-boundary numeric fallback labels (`numerical_nba_week_fallback`), `refresh_week_window` fallback.
4. `test_task11a_real_nba_schedule_scheduled_semantics_and_unverified_actual_start` — real NBA excerpt parsing (`verifiedTipoff=None`), resolver coverage with BKA provisional rows (`verifiedWeekAssignments=0`, `verifiedTipoffs=0`, `boundaryAssignedGames=6`), game `0022600244` scheduled `2026-11-16T02:00Z` → week 4, game `0022600245` scheduled `2026-11-17T00:00Z` → week 5, scheduled fallback and `actual=True` semantics, BKA boundary edge probes.
5. `test_task11a_real_one_game_counts_break_gap_and_cli_import_path` — real 7 regular-season one-game team-weeks with schedule-only coverage, week-18 four-day/30-game and week-19 Feb-25 resume observations, duplicate week-8 metadata dedupe, CLI `import-bka-week` successful import and missing-span failure without extra revision.
6. `test_task11a_source_distinct_labels_through_resolver_and_service` — source-distinct labels through `resolved_schedule_games`, `context_from_db`, `refresh_week_window`, and stored-snapshot `player_history` calendar/week context.
7. `test_task11a_synthetic_short_split_irregular_postponement_rollover_cases` — shortened/extended durations, irregular gap + week jumps + in-gap fallback, short week/break gap context, synthetic postponed/rescheduled resolution with discrepancies and scheduled fallback, league/season rollover isolation with verified Sleeper label retained.

### 4.3 Commands and observed results

Environment: `OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2`, pinned venv Python, run from track root.

```sh
/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python -m py_compile fantasy_projections/*.py
/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python -m unittest fantasy_projections.test_projections.Task11aCalendarAndTimingTest -v
/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python -m unittest fantasy_projections.test_projections fantasy_projections.test_form fantasy_projections.test_thresholds
```

- `py_compile`: passed for all `fantasy_projections/*.py`; `openapi.json` valid JSON.
- Targeted A11a class: **7 tests, OK**.
- Full primary suite (`test_projections`, `test_form`, `test_thresholds`): **208 tests, OK** vs read-only baseline **201 tests, OK** (+7 A11a tests, no regressions).
- All 17 `test_*.py` modules: 474 tests; 1 failure + 1 error, both reproduced identically in the read-only baseline with `PYTHONDONTWRITEBYTECODE=1`: `test_form_replay.ReplayRunnerTest.test_run_replay_short_circuits_unavailable_holdout_without_fitting` (`predeclaration.sha256Matches` false) and `test_ml_components_real.RealComponentsIntegrationTests.setUpClass` (missing Part II fitted head artifacts under `implementation/artifacts`). Neither is caused by A11a.

### 4.4 Restored-DB CLI run (temp copy only)

Baseline DB copied to `/tmp/opencode/a11a-run/player-projections.sqlite3` (copy SHA-256 `28b9d07a1a2c5fe6a1c858c5ba2374b116fd650cbea5a48286b108bc3926a1c7`, pre-import counts `schedule_revisions=0`, `matchup_week_boundaries=0`, `appearances=42,546`, `snapshots=10`). Commands and results (full transcript was temporary under `/tmp/opencode/a11a-run/`, removed after verification):

| Step | Command summary | Observed result |
| --- | --- | --- |
| parse NBA weeks 4–5 excerpt | `schedule parse-nba --file nba_schedule_excerpt_weeks4_5.json` | `games=6`, `postponed=0`, `verifiedTipoffs=0`. |
| parse one-game/break excerpt | `schedule parse-nba --file nba_schedule_excerpt_onegame_break.json` | `games=7`, `postponed=0`, `verifiedTipoffs=0`. |
| import week-4-only BKA observation | `schedule import-bka-week --file bka_league_week_week4_2026-11-11.json` | created revision `bnd-2026-3dc3dd4b3d57d2e5`, `source=bka_league_week_span`, `knownFrom/observedAt=2026-11-11T09:53:09.267127+00:00`, `verified=false`, `provisional=true`, `gaps=[]`. |
| show as-of `2026-11-12T00:00:00Z` | `schedule show --league 1411448359499075584 --season 2026 --cutoff 2026-11-12T00:00:00Z` | selects week-4-only revision; `calendar.weekOrder=[4]`, `weekContext.currentWeek=4`, `nextWeek=null`, `currentWeekSource=bka_league_week_span_provisional`, `currentWeekVerified=false`. |
| import combined week 4+5 BKA observation | `schedule import-bka-week --file week4 --file week5` | created revision `bnd-2026-f18141f448d4d5d7`, `knownFrom/observedAt=2026-11-16T12:38:18.078645+00:00`, boundaries weeks `[4,5]`, contiguous, `verified=false`, `sourceObservation` has both observations/provenance/as_of. |
| show as-of `2026-11-17T00:00:00Z` | `schedule show ... --cutoff 2026-11-17T00:00:00Z` | selects combined revision; `weekOrder=[4,5]`, `currentWeek=5`, `currentWeekSource=bka_league_week_span_provisional`, `currentWeekVerified=false`. |
| import NBA excerpt | `schedule import-nba --file nba_schedule_excerpt_weeks4_5.json --known-from 2026-12-13T00:34:55.3455Z` | created revision `sched-2026-c07bcfb812732a89`, source `nba_official_schedule`. |
| resolve game `0022600244` as-of `2026-12-21T00:00:00Z` | `schedule show ... --game-id 0022600244` | week 4, `weekAssignmentSource=bka_league_week_span_provisional`, `weekAssignmentVerified=false`, `scheduledTipoff=2026-11-16T02:00:00+00:00`, `verifiedTipoff=null`, `timingVerified=false`, `tipoffSource=scheduled_time_fallback`, `scheduledTimeFallback=true`, gaps include `UNVERIFIED_MATCHUP_BOUNDARIES`, `WEEK_ASSIGNMENT_UNVERIFIED`, `ACTUAL_TIPOFF_UNVERIFIED`. |
| resolve game `0022600245` as-of `2026-12-21T00:00:00Z` | `schedule show ... --game-id 0022600245` | week 5, same BKA provisional/unverified/scheduled-fallback flags, `scheduledTipoff=2026-11-17T00:00:00+00:00`. |
| import week-9 missing span | `schedule import-bka-week --file bka_league_week_week9_missing_span_2026-12-16.json` | exit 1, `{"error": "BKA observation 0 has no week_span; provider omitted the week interval"}`; no revision added. |
| validate provisional BKA payload | `schedule validate-boundaries --file bka-week4-payload.json --league ... --season 2026` | `valid=true`, week 4, `verified=false`. |
| validate BKA payload claiming verified | `schedule validate-boundaries --file bka-week4-claimed-verified.json ...` | exit 1, `"week 4 cannot be verified from source 'bka_league_week_span'; verified boundaries require an explicit transcribed Sleeper matchup calendar"`. |
| post-import counts (temp DB) | SQLite query | `schedule_revisions=3` (2 BKA + 1 NBA), `matchup_week_boundaries=3` rows (week 4 ×2 revisions, week 5 ×1, all `source=bka_league_week_span`, `verified=0`). |

**Baseline/main DB safety:** after tests and temp run, baseline manifest verification returned `rc=0`, **124 OK**; baseline DB SHA-256/size unchanged `28b9d07a1a2c5fe6a1c858c5ba2374b116fd650cbea5a48286b108bc3926a1c7` / 77,225,984 bytes; track `data/player-projections.sqlite3` still resolves to the read-only baseline copy with the same hash. Track/main write count = 0 DB rows. Temp paths `/tmp/opencode/a11a-*` were removed.

## 5. Coverage status, blockers, and required evidence

| Item | Status | Required next evidence |
| --- | --- | --- |
| Authoritative Sleeper matchup calendar boundaries | **Unavailable / blocker**; verified rows in track/main = 0. | Official or dated local transcription of selected league `1411448359499075584` week start/end boundaries (with source, timestamp, timezone). |
| Real dated boundary spans | **Partial**: BKA provisional week 4, week 5; week-3 end corroborated via owner-data `week_end`; week-9 missing span rejected. | Dated spans for remaining weeks (1–3, 6–25) plus authoritative Sleeper confirmation; do not infer missing starts/weeks. |
| Real verified actual-start timestamps | **Unavailable / blocker**; verified timing rows = 0; only scheduled fallback. | Official NBA actual tipoff/period-1 start times per game or verified play-by-play start evidence; saved `timeActual` covers only 4 Q4 events in one game. |
| Real one-game team-weeks | **Schedule-only counts available** (7 regular-season team-weeks in weeks 7, 8, 18, 19); no verified/BKA boundaries for those weeks. | Verified matchup-week boundaries covering those weeks before resolving their week assignments as verified. |
| Real irregular/short/split/postponement/rollover cases | **Synthetic fixture coverage only**; real date-gap shape noted (week 18/19 break), no real reschedule/postponement rows. | Real dated calendar revisions and real postponed/rescheduled game revisions with observation timestamps. |
| Missing provider / fallback / source correction | **Verified by tests/CLI**: rejects missing/malformed/conflicting spans; preserves unverified numeric fallback; verified override rejected; source-distinct labels preserved across resolver/player-schedule/service. | Any authoritative source correction/calendar revision should be imported as a later `known_from` revision (or verified Sleeper transcription) without rewriting earlier snapshots. |
| Main/track DB population | **Not populated** (task rule: only genuinely available verified evidence may populate main; temp restored DB only). | Import real verified/dated calendar and actual-start rows after integration coordinator reconciles shared writers. |

## 6. Exact reproducing commands

### 6.1 Read-only source probes

```sh
python3 -c "import json; d=json.load(open('/home/aether/Documents/fantasy/data/source-notes/bka-league-week-2026-11-11-evening.json')); print(d['week'], d['week_span'], d['as_of'])"
python3 -c "import json; d=json.load(open('/home/aether/Documents/fantasy/research/subscription-audit-2026-11-16/player-fv-jamal-murray/public-selectors/league-week-control.body')); print(d['week'], d['week_span'], d['as_of'])"
python3 -c "import json; d=json.load(open('/home/aether/Documents/fantasy/fantasy-web/.pipeline-cache/1411448359499075584.json')); print(d.get('week'), d.get('weekSpan'), 'leagueWeek' in d.get('raw', {}), (d.get('raw', {}).get('leagueWeek') or {}).get('week_span'))"
python3 -c "import json,collections; d=json.load(open('/home/aether/Documents/fantasy/data/schedule.json')); gs=[g for gd in d['leagueSchedule']['gameDates'] for g in gd['games']]; print(len(gs), sum(g['gameId'].startswith('002') for g in gs), sum('timeActual' in g for g in gs), collections.Counter(g.get('postponedStatus') for g in gs))"
```

### 6.2 Restored temp DB import/resolve route

```sh
TRACK=/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-a11a-20261221-022627
PY=/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python
cp /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-20261221-022627/data/player-projections.sqlite3 /tmp/opencode/a11a-run/player-projections.sqlite3
chmod u+w /tmp/opencode/a11a-run/player-projections.sqlite3
cd "$TRACK"; export PYTHONPATH="$TRACK" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
"$PY" -m fantasy_projections --db /tmp/opencode/a11a-run/player-projections.sqlite3 schedule import-bka-week --file fantasy_projections/fixtures/task11a/bka_league_week_week4_2026-11-11.json
"$PY" -m fantasy_projections --db /tmp/opencode/a11a-run/player-projections.sqlite3 schedule show --league 1411448359499075584 --season 2026 --cutoff 2026-11-12T00:00:00Z
"$PY" -m fantasy_projections --db /tmp/opencode/a11a-run/player-projections.sqlite3 schedule import-bka-week --file fantasy_projections/fixtures/task11a/bka_league_week_week4_2026-11-11.json --file fantasy_projections/fixtures/task11a/bka_league_week_week5_2026-11-16.json
"$PY" -m fantasy_projections --db /tmp/opencode/a11a-run/player-projections.sqlite3 schedule show --league 1411448359499075584 --season 2026 --cutoff 2026-11-17T00:00:00Z
"$PY" -m fantasy_projections --db /tmp/opencode/a11a-run/player-projections.sqlite3 schedule import-nba --file fantasy_projections/fixtures/task11a/nba_schedule_excerpt_weeks4_5.json --known-from 2026-12-13T00:34:55.3455Z
"$PY" -m fantasy_projections --db /tmp/opencode/a11a-run/player-projections.sqlite3 schedule show --league 1411448359499075584 --season 2026 --cutoff 2026-12-21T00:00:00Z --game-id 0022600244
"$PY" -m fantasy_projections --db /tmp/opencode/a11a-run/player-projections.sqlite3 schedule show --league 1411448359499075584 --season 2026 --cutoff 2026-12-21T00:00:00Z --game-id 0022600245
"$PY" -m fantasy_projections --db /tmp/opencode/a11a-run/player-projections.sqlite3 schedule import-bka-week --file fantasy_projections/fixtures/task11a/bka_league_week_week9_missing_span_2026-12-16.json   # expected exit 1, no week_span
rm -rf /tmp/opencode/a11a-*
```

Note: if importing the combined week-4+5 payload first and week-4-only later, point-in-time cutoff lookup still selects the revision with the latest `known_from` not after the cutoff (whole-snapshot semantics; later combined revisions must retain earlier weeks they supersede, as done here). At a cutoff outside observed weeks (for example `2026-12-21` with only weeks 4–5 stored), `weekContext.currentWeek` is `null`, `orderedCalendar=false`, and `currentWeekSource=null`; schedule/game resolution still uses the known boundary revision and labels it provisional.

## 7. Handoff and integration notes

- **Integration order:** A11a supplies source-specific coverage to A13a/A14a and calendar resolver semantics to A15; A12a consumes game-identity vs week/timing separation. No shared migration or duplicate writer changes are introduced; the patch is isolated and additive.
- **A13a:** persists `sourceObservation` in the existing revision payload and returns it through `schedule_state`/`boundary_revision`; consumers must preserve `source=bka_league_week_span`, `verified=false`, `provisional=true`, and the legacy internal `kind=sleeper_matchup_boundaries` caveat. No BKA row may be relabeled `sleeper_matchup_calendar`.
- **A14a:** resolved schedule games expose `boundaryRevisionSource/Verified`, `weekAssignmentSource=bka_league_week_span_provisional`, `verifiedWeekAssignments=0`, `verifiedTipoffs=0`; weekly game-set completeness may use BKA weeks only as provisional. Actual tipoffs remain scheduled fallback with `ACTUAL_TIPOFF_UNVERIFIED`.
- **A12a:** game identity is verified by exact gameId match (`identityVerified=true`), separate from week assignment and scheduling source; no team-abbreviation inference was added for origin identity.
- **A15:** `player_schedule` game normalization/coverage preserves the BKA provisional label and unverified flag; schedule-only `weekStarts` (`source=nba_schedule_week` or `nba_official_schedule`, `boundary=false`) must not be promoted to boundary week starts, and one-game team-week coverage from the NBA schedule fixture is schedule-only until verified boundaries exist.
- **Patch application:** apply `implementation/goal-corrective-a11a-patch-20261221-061050.diff` with `patch -p1` (unified diff with `a/`/`b/` prefixes) to a checkout of the same baseline, then rerun the targeted tests and full primary suite. The patch excludes `implementation/data/__pycache__/artifacts`, temp DBs, and the patch file itself; report and coverage manifest are included as added docs.

## 8. Remaining external blockers

1. Authoritative or dated local transcription of selected Sleeper league `1411448359499075584` matchup calendar (weeks 1–25, including irregular/short/split boundaries) — required for any verified boundary import and for true one-game-week verification.
2. Official NBA actual tipoff/start timestamps (or verified period-1 start evidence) — required to move any resolved game off scheduled-time fallback and clear `ACTUAL_TIPOFF_UNVERIFIED`.
3. Dated real schedule revisions containing postponements/reschedules/corrections (if any occur) for real rollover/reschedule validation beyond the labelled synthetic fixture.
