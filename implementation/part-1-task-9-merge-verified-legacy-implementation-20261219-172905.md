# Part I task 9 — Merge verified legacy tasks 4–8 implementation into main

- **Report creation (UTC):** `2026-12-19T17:29:05Z` (`20261219-172905`)
- **Plan entry:** [Part I task 9](../plan/next-model-improvements-legacy.md#9-merge-the-verified-legacy-tasks-48-implementation-into-the-main-projectsub)
- **Main project:** `/home/aether/Documents/fantasy/fantasy-projections`
- **Verified integration source:** `/home/aether/Documents/fantasy/fantasy-projections-track-merge-20261217-142814` (code, tests, fixtures, and comparisons only; its `data/player-projections.sqlite3` was never copied to main)
- **Frozen baseline:** `/home/aether/Documents/fantasy/fantasy-projections-baseline-20261217-142814` (read-only reference)
- **Source data cutoff:** through `2026-12-15`; latest main snapshot issued `2026-12-17T10:27:02+00:00`; model `quarter-role-closing-5`; scoring version `37f110a6426b573b`
- **Main DB outcome:** **migrated in place; not refreshed.** Main still holds its 10 original snapshots and original legacy rows, with the additive schema applied. No refresh, maintenance apply, fixture import, or synthetic final was run on the main database.
- **Tasks marked complete:** none; no plan files were edited.

## 1. Pre-merge main backup, schema, counts, and identities

The main database was backed up under the existing refresh lock (`fcntl.flock` on `data/player-projections.refresh.lock`) using the SQLite `Connection.backup()` API from a source connection (WAL accounted for), then verified against the source.

| Item | Value |
| --- | --- |
| Main DB before migration | `data/player-projections.sqlite3`, 75,935,744 bytes, SHA-256 `9227229d832aac1db2bb340a8b8c070356d2064efcc167996cfef641444fd5bf` |
| Main journal mode / integrity | `wal`; `PRAGMA integrity_check = ok` |
| Pre-migration schema hash | `49be5c7911ed56fea1c74558d318afe466aa5d4f4ff3c8f49293b3b05684b256` |
| **Persistent backup** | `data/backups/player-projections-main-backup-20261219-171557.sqlite3` |
| Backup SHA-256 / bytes | `8fa28c094d729f56eff528a3a9c8a46541c947a83ca435cdae67e0f07fd1e9b4` / 75,935,744 |
| Backup sidecar | `data/backups/player-projections-main-backup-20261219-171557.sqlite3.sha256` |
| Backup created (UTC) | `2026-12-19T17:15:59.012045+00:00` (started `17:15:57.172222+00:00`) |
| Backup verification | `PRAGMA integrity_check = ok`; counts, schema hash, and per-table content digests matched the source exactly |

Locks: `data/player-projections.refresh.lock` was held exclusively during backup and main migration. No other process held the database.

Pre-migration tables (10): `appearance_revisions`, `appearances`, `form_states`, `inputs`, `role_events`, `scorecard_inputs`, `scorecard_records`, `scorecard_thresholds`, `snapshots`, `team_games`.

| Table | Pre-migration rows | Post-migration rows |
| --- | ---: | ---: |
| `appearances` | 42,546 | 42,546 |
| `appearance_revisions` | 70,010 | 70,010 |
| `team_games` | 3,224 | 3,224 |
| `snapshots` | 10 | 10 |
| `inputs` | 11 | 11 |
| `form_states` | 579 | 579 |
| `role_events` | 0 | 0 |
| `scorecard_inputs` | 0 | 0 |
| `scorecard_records` | 0 | 0 |
| `scorecard_thresholds` | 0 | 0 |

Starting logical identities and timestamps:

- League `1411448359499075584`, roster `7`, username `aetherxt`; 17 roster players in the latest snapshot; 2,655 forecast entries; `currentWeek` 9; `dataThrough` `2026-12-15`; `state` `partial`.
- Latest snapshot: issued `2026-12-17T10:27:02+00:00`, model `quarter-role-closing-5`, scoring `37f110a6426b573b`, compressed body 3,493,780 bytes, SHA-256 `4fbc98e8644365c39dcd72bf7fef57c160c662cee07fe8f65813a4da5bd83c10`. All 10 snapshot issue times ran from `2026-12-16T11:14:37+00:00` to `2026-12-17T10:27:02+00:00`.
- Latest final/result timestamp: both stored final-result archives end `2026-12-15` (`archive:2026` through `2026-04-12`, `archive:2027` through `2026-12-15` with 10,379 rows and status `ok`). The latest snapshot contains 329 saved results across 485 players; 51 have date `2026-12-15`, with statuses such as `played`, `dnd` and `scored`/`discipline_unverified`. Example final: game `0022600366`, player `201935`, date `2026-12-15`, week 9, 35.8833 minutes, 22.05 FPTS, `scoringStatus scored`.
- Latest appearance timestamp: max `date` `2026-12-15` (51 rows on that date); max `known_from` `2026-12-16T12:30:02+00:00`; row sample `game 0022600366`, player `1626209`, date `2026-12-15`, `known_from ''`.
- Appearance revisions: max `date` `2026-12-15`; max `known_from` `2026-12-16T11:25:07+00:00`; max `known_until` `2026-12-16T12:30:02+00:00`.
- `team_games` covers 1,612 distinct games and 30 teams.

## 2. File-by-file comparison and exact merge decisions

### Main vs frozen baseline (before this task)

Only these differences existed between main and the frozen baseline:

- `README.md`, `usage.md`: main had already renamed links to the consolidated implementation report filenames.
- `fantasy_projections/scorecard.py`: main had the earlier scorecard corrective edits (DNP stale-grade clearing with input retention; cross-date status-exclusion selection before date filters; threshold `incomplete_history` / `missing_evidence` metadata).
- `plan/*`: main has the consolidated active/legacy roadmap files; left untouched.
- `implementation/*`: main has renamed/consolidated reports; left untouched.
- `requirements.txt` and the remaining 12 Python modules were byte-identical to baseline.

The main-only `scorecard.py` behaviors were confirmed present in the integration version before replacement: the DNP clearing logic (deletes `scorecard_records` for `(league, player, game)`, preserves `scorecard_inputs`, restores grade after a played correction), cross-date status selection with the Task 5 `game_resolver` seam and resolved-record date filters, and `incompleteHistory`/`missingEvidence` threshold metadata. The integration version is a strict superset with Task 5/7 additions; replacing it did not drop any main-only behavior.

### Merge actions

| Category | Files | Decision |
| --- | --- | --- |
| Shared production/contract files replaced byte-for-byte from integration | `fantasy_projections/evaluation.py`, `__main__.py`, `model.py`, `scorecard.py`, `service.py`, `test_form.py`, `test_projections.py`, `openapi.json` | Preserves main-only scorecard fixes through the verified integration reconciliation; adds Task 4/5/6/7 routes, fields, migrations, tests, and fix items 4–6. |
| New integration modules copied byte-for-byte | `absence_pilot.py`, `lock_in_migrations.py`, `lock_in.py`, `player_outputs.py`, `retention.py`, `schedule.py`, `short_game.py`, `thin_history.py`, `weekly.py`, `weekly_validation.py` | Adds lock-in decision log, schedule resolver/imports, weekly/player outputs, retention tooling, and evaluation-only Task 8 experiments. |
| Fixtures copied byte-for-byte | `fantasy_projections/fixtures/task5/` (8 files: `README.md`, `boundaries_2027.json`, `boundaries_shortened_extended.json`, `boundaries_week8_week9.json`, `nba_schedule_raw.json`, `nba_schedule_raw_2027.json`, `nba_schedule_raw_rev2.json`, `schedule_contract.json`); `fantasy_projections/fixtures/task6/` (3 files: `decisions.json`, `predeclared_criteria.json`, `schedule.json`) | Fixtures remain code-tree test artifacts only; none imported into main DB. |
| Modules identical in main/baseline/integration | `backtest.py`, `calibration.py`, `closing.py`, `context.py`, `form.py`, `form_validation.py`, `joint.py`, `joint_validation.py`, `opportunities.py`, `opportunity_validation.py`, `role_validation.py`, `sources.py` | Unchanged. |
| Documentation merged | `README.md`, `usage.md` | Took integration's Task 4/5/6/7 content and added sections, while preserving main's renamed report links: `FORM_MODEL.md` → `feature-role-form-20261217-102439.md`; `role-closing-first-pass.md` → `task-2-role-closing-first-pass-20261217-101938.md`; `scorecard-first-pass.md` → `task-1-scorecard-first-pass-20261216-142034.md`. All referenced implementation links exist. Current README differs from integration README only on those 3 link lines; usage differs only on 1 link line. |
| Preserved main-only documentation | `plan/` all files; existing `implementation/*.md` including `merge-20261219-161735.md`, `task-5-schedule-grading-20261219-125340.md`, `feature-role-form-20261217-102439.md`, `task-1-scorecard-first-pass-20261216-142034.md`, `task-2-role-closing-first-pass-20261217-101938.md`, `fix-role-form-scorecard-20261217-133819.md`, `fix-scorecard-followup-20261217-140519.md`, `fix-scorecard-edge-cases-20261219-120053.md`, and task 4–8 docs | Left untouched. Old integration filenames (`FORM_MODEL.md`, `role-closing-first-pass.md`, `scorecard-first-pass.md`, `to-fix-audit-fixes-20261217-213819.md`, `to-fix-followup-audit-fixes-20261217-220519.md`, `to-fix-open-items-4-6-20261219-120053.md`) were not copied. New report is this file only. |
| `requirements.txt` | unchanged | No new dependencies. |

OpenAPI: 9 paths / 8 schemas before → 10 paths / 16 schemas after; OpenAPI `3.1.0`, valid JSON.

## 3. Migration rehearsal and main migration

### 3.1 Independent rehearsal (twice, temp restored copy)

The persistent backup was restored with `Connection.backup()` to `/tmp/opencode/part1-task9-work/rehearsal-restore.sqlite3` (restored SHA-256 `8fa28c09…`, schema SHA-256 `49be5c79…`). Integrated `service.connect()` was run twice.

| Check | First migrate | Second migrate |
| --- | --- | --- |
| File bytes / SHA-256 | 77,139,968 bytes / `e5773f32c845482d9668662d8bb455413a343a63c4219aecf613e5556b875bc8` | 77,139,968 bytes / `e5773f32c845482d9668662d8bb455413a343a63c4219aecf613e5556b875bc8` |
| Schema / counts | 17 tables; `PRAGMA integrity_check = ok`, `quick_check = ok` | Identical schema/counts; idempotent on second run |

Legacy preservation: all 10 original table counts and order-independent per-table content digests matched the pre-migration main state exactly, including `appearances` 42,546, `appearance_revisions` 70,010, `team_games` 3,224, `snapshots` 10 (all 10 unpacked successfully), `inputs` 11, `form_states` 579. Literal `snapshots` rows and appearance revisions were unchanged.

Before main was migrated, an independently restored/migrated copy was also exercised end-to-end: restored from the persistent backup (`8fa28c09…`), migrated to file SHA-256 `e5773f32…`, schema hash `dcda8159…`, integrity `ok`, then run through CLI smoke (`projections`, `player-lookup`, `player-history`, `scorecard`, `evaluate`, `schedule show`, `lock-in list`, and `maintenance --retention-days 14 --dry-run`: all exit 0) and loopback HTTP smoke (9 routes including health, OpenAPI, roster projections, player lookup, history, player search, evaluation, scorecard, and schedule: all HTTP 200). Read-only smoke left the copy DB SHA-256 unchanged.

New tables added: `appearance_coverage` (42,546 derived rows from existing appearances/revisions), `lock_in_decisions` (0), `lock_in_decision_results` (0), `schedule_revisions` (0), `matchup_week_boundaries` (0, with `week > 0` and `verified IN (0,1)` constraints), `opportunity_features` (0), `scorecard_grid_evidence` (0). Final migrated schema hash: `dcda815947257704a310aed42b589d206b655aa76911aede4b2c32b5c13d332c`.

### 3.2 Applied to actual main DB

Applied under `fcntl.flock(..., LOCK_EX)` on `data/player-projections.refresh.lock` by opening `service.connect('data/player-projections.sqlite3')`, then checkpointing and closing. Legacy row counts and content digests were rechecked after migration: all preserved.

| Item | Before | After |
| --- | --- | --- |
| Main DB bytes | 75,935,744 | 77,139,968 |
| Main DB SHA-256 | `9227229d832aac1db2bb340a8b8c070356d2064efcc167996cfef641444fd5bf` | `3590cf791f9d4c6e2aa3b323c5e7824ab616f8e1cb16e3eeab3b179487e5b7f4` |
| Tables | 10 | 17 |
| `PRAGMA integrity_check` / `quick_check` | ok / ok | ok / ok |
| Latest snapshot issued | `2026-12-17T10:27:02+00:00` | `2026-12-17T10:27:02+00:00` (unchanged) |

Post-migration main counts: `appearance_coverage` 42,546; `appearance_revisions` 70,010; `appearances` 42,546; `form_states` 579; `inputs` 11; `lock_in_decision_results` 0; `lock_in_decisions` 0; `matchup_week_boundaries` 0; `opportunity_features` 0; `role_events` 0; `schedule_revisions` 0; `scorecard_grid_evidence` 0; `scorecard_inputs` 0; `scorecard_records` 0; `scorecard_thresholds` 0; `snapshots` 10; `team_games` 3,224. No synthetic fixtures, finals, decisions, or scorecard rows were inserted.

## 4. Verification commands and results

### 4.1 Tests and static checks (main path)

```sh
cd /home/aether/Documents/fantasy/fantasy-projections
python3 -m py_compile fantasy_projections/*.py
python3 -m json.tool fantasy_projections/openapi.json >/dev/null
python3 -m unittest fantasy_projections.test_form fantasy_projections.test_projections -q
```

- `py_compile`: passed.
- OpenAPI JSON: valid, `3.1.0`, 10 paths, 16 schemas.
- Full suite: **Ran 118 tests in 1.928s — OK** (`test_form` 42 tests in 0.552s; `test_projections` 76 tests in 1.580s). Pre-merge main suite was 67 tests OK.
- Main-path import check: all new modules resolve under `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/` and `service.connect()` reads the migrated main DB; all 10 stored snapshots unpack and match their issued timestamps.

### 4.2 Main CLI smoke (read-only; main DB hash unchanged)

| Command | Result |
| --- | --- |
| `projections --league 1411448359499075584 --roster 7` | 17 players; model `quarter-role-closing-5`; issued `2026-12-17T10:27:02+00:00`; week 9; through `2026-12-15`; `scheduleVersion: null` |
| `player-lookup ... --player 1627750 --score-to-beat 22` | Jamal Murray; 6 games; week 9 `scheduled 3 / played 1 / qualifying 1 / forecast 2 / eligibleForecasts 2`, `singleQualifyingAppearance: true`, `teamScheduledOneGame: false`; week 10 `scheduled 4 / forecast 4`; comparisons: week 9 `pBeatsScoreIfPlaysSelectedGames 0.7584`, `weeklyBestIfPlays` `18.5/22.3/26.85/32/37`, week 10 `p 0.9408`, weekly-best `23.25/26.25/30.3/35.8/40.0`; `pathModelVersion: weekly-lockin-independent-1`; `dependence: independent_played_game_draws` |
| `player-lookup ... --player 1627750 --score-to-beat 22 --as-of 2026-12-16T11:14:37+00:00` | Older snapshot readable; issued `2026-12-16T11:14:37+00:00`; model `quarter-ensemble-1`; 6 games |
| `player-history ... --player 1627750 --last-n 10 --window teamGames` | 10 games; `weeklyHighs.median 29.2`; `byQualifyingGames` one `{median 26.0, weeks 2}`, two `{29.0, 10}`, threePlus `{29.55, 21}`; recent role window 8 games `2026-11-24`..`2026-12-15`; prior 20 `2026-03-29`..`2026-11-22`; `pooledPrior.available: true` |
| `scorecard --league ... --roster 7` | `recordCount 0`, thresholds `[]`, `drawsComplete true`, `drawsStatus available`, `expiredDrawInputs 0` (main has had no refresh, so no persisted inputs/thresholds yet) |
| `evaluate --league ... --roster 7` | `unmatchedFinals 598`, `statusZeroExcluded 15`, `nonAppearancesExcluded 0`, `unverifiedTimingExcluded 0`, `expiredDraws 0`, `drawsComplete true`, `metricsStatus available`; customThreshold `status available`, `evaluable true`, `brier null` |
| `schedule show --league ... --season 2026` | 0 revisions, 0 boundaries, 0 games |
| `lock-in list --league ... --roster 7` | 0 decisions, 0 pending/excluded |
| `maintenance --league ... --roster 7 --retention-days 14 --dry-run` | `dryRun true`, `applied false`, `totalInputs 0`, `wouldExpireInputs 0`, `expiredInputs 0`, `pendingInputsProtected 0`, `decisionProtectionSupported true` |
| `maintenance --league ... --roster 7` (no retention days) | Exit 1: `maintenance requires --retention-days N or FANTASY_PROJECTIONS_SCORECARD_RETENTION_DAYS; pruning is off by default` |

Main DB SHA-256 stayed `3590cf79…` after all CLI smoke calls.

### 4.3 Main HTTP/API smoke (loopback server, read-only)

Started `python3 -m fantasy_projections --db data/player-projections.sqlite3 serve --port 0`; all requests returned HTTP 200 and main DB hash stayed `3590cf79…`:

- `/api/health` (`schemaVersion`, `status`)
- `/api/v1/openapi.json` (OpenAPI `3.1.0`, 10 paths)
- `/api/v1/leagues/1411448359499075584/rosters/7/projections` (17 players)
- `/api/v1/leagues/1411448359499075584/players/1627750/projections?scoreToBeat=22` (6 games; week 9 p50 weekly-best `26.85`; week 10 `30.3`; `pathModelVersion weekly-lockin-independent-1`)
- `/api/v1/leagues/1411448359499075584/players/1627750/history?lastN=10&window=teamGames` (10 games; `byQualifyingGames` buckets one/two/threePlus; `roleComparison` present)
- `/api/v1/leagues/1411448359499075584/players/search?q=Jamal%20Murray`
- `/api/v1/leagues/1411448359499075584/evaluation?rosterId=7`
- `/api/v1/leagues/1411448359499075584/scorecard?rosterId=7`
- `/api/v1/leagues/1411448359499075584/schedule?season=2026` (0 revisions, 0 boundaries)

### 4.4 Schedule and Lock-In commands on disposable DB copies

All destructive or fixture-writing checks ran only on `/tmp/opencode/part1-task9-work/` copies made with SQLite `Connection.backup()` from the migrated main DB.

**Schedule CLI (temp copy):** all exit 0:

- `schedule migrate` → `schemaVersion 1`, tables `matchup_week_boundaries`, `schedule_revisions` (rerun already migrated).
- `parse-nba` (`nba_schedule_raw.json`) → season `2026`, 7 games.
- `validate-boundaries` (`boundaries_shortened_extended.json`) → valid weeks `[7, 8, 9]`.
- `import-nba` rev1/rev2 → `sched-2026-b24cb359cd8d35c1` (known from `2026-12-01T00:00:00Z`) and `sched-2026-0dc2ebe070bc8877` (known from `2026-12-14T12:00:00Z`).
- `import-boundaries` → `bnd-2026-c0ba3b5494af73b4`, source `sleeper_matchup_boundaries_transcription`.
- `import-fixture schedule_contract.json` → source `synthetic_local_fixture`, season `2026`, 3 games, synthetic unverified.
- `schedule show ... --game-id 0022600805` → date `2026-12-15`, week 9, tipoff `2026-12-15T22:00:00+00:00`, `tipoffSource scheduled_time_fallback`, `timingVerified false`, `gradingEligible true`, `weekAssignmentSource sleeper_matchup_boundaries_provisional`, `weekAssignmentVerified false`.
- `schedule show ... --cutoff 2026-12-05T00:00:00Z --game-id 0022600805` → revision 1 date `2026-12-12`, week 8, `postponed true`, `tipoff null`, `tipoffSource missing`, `rescheduleUnresolved true`, `gradingEligible false`, `weekAssignmentSource nba_schedule_week`, `weekAssignmentVerified false`.

**Lock-In CLI (temp copy):**

- Recorded single-game decision `li_43824a824a64c0bb0080aea1` (player 1627750, week 9, game `0022600383`, score 22, decision at `2026-12-18T01:00:00+00:00`, deadline `2026-12-18T02:00:00+00:00`, `user_entered`). Frozen at main snapshot `2026-12-17T10:27:02+00:00`, model `quarter-role-closing-5`; stored odds include `weeklyBestIfPlays` `13.48/16.86/22.6/28.06/33.58` and `pathModelVersion weekly-lockin-independent-1`.
- Recorded two-game decision `li_19d8da102a9ca751ca5298e8` (games `0022600383,0022600399`, eligibility `sleeper_verified`); `pBeatsScoreIfPlaysSelectedGames 0.7584`; selected IDs preserved.
- `lock-in finalize` returned `gradeStatus pending`, `reason pending_final` for both (no real finals available); second finalize for the same decision did not duplicate its appended result (1 result retained after two calls). All 10 snapshot bodies were unchanged before/after recording/finalizing.
- Expired-revision behavior (temp copy only): deleted snapshot `2026-12-16T11:18:22+00:00`; explicit record with `--forecast-issued-at 2026-12-16T11:18:22+00:00` exited 1 with `{"error":"FORECAST_REVISION_EXPIRED: ... explicitly requested revision is older than retained snapshots", "code":"FORECAST_REVISION_EXPIRED", "issuedAt":"2026-12-16T11:18:22+00:00"}` while `lock-in list` remained readable. Deleted latest snapshot `2026-12-17T10:27:02+00:00`; finalizing the existing decision exited 1 with `FORECAST_REVISION_EXPIRED` and `issuedAt: 2026-12-17T10:27:02+00:00` (“the original decision and previously appended results remain readable”); explicit `--forecast-issued-at 2026-12-17T10:27:02+00:00` record also exited 1 with `FORECAST_REVISION_EXPIRED`/`issuedAt`. One non-explicit record after deletion selected the next retained snapshot as designed (temp copy only); `lock-in list` still returned the original decisions. Temp DB `PRAGMA integrity_check = ok`.
- Explicit revision status for retained revision `2026-12-17T10:27:02+00:00` returned `status available`, `snapshotRetained true`, `retainedMetadata true`, `drawsExpired false`.

### 4.5 Weekly challenger gate (read-only temp copy)

`python3 -m fantasy_projections.weekly_validation --db /tmp/opencode/part1-task9-work/weekly-copy.sqlite3 --league 1411448359499075584` exited 0:

- Criteria SHA-256 `bfba5c1dbf1086ba67233fb967337ee4e5722e3c56ed46b5f683f03cf39adae1`; grouping `provisional_saved_schedule_week` (no Task 5 revisions imported).
- Sample: development 1,608 usable / 1,680 selected; holdout 475 / 480 (week 8 = 236, week 9 = 239); 77 excluded `TEAM_CHANGED_OR_ROSTER_UNAVAILABLE`.
- Holdout independent Brier `0.104439` vs shared-role `0.103121` (gain `0.001319`, below `0.002` margin); CRPS `2.95499` vs `2.925107` (change `-0.029883`, within `0.005` tolerance); paired week-block bootstrap point `0.001327`, 95% interval `[0.0, 0.002654]`; coverage and CRPS tolerance passed, `brierImprovement` and `pairedWeekBlockInterval` failed.
- Decision: `gatePassed false`, `promotedCandidate null`, `defaultPathModel independent`, `defaultChangedByReplay false`, `challengerStatus experimental`, `reason KEEP_INDEPENDENT_DEFAULT_SHARED_ROLE_EXPERIMENTAL_GATE_NOT_PASSED`.

Task 8 experimental modules (`thin_history.py`, `absence_pilot.py`, `short_game.py`) are standalone/evaluation-only and were not wired into default CLI/API/forecast selection; their existing failed/blocked gate tests are included in the 118-test suite. Pruning remained off: the refresh copy had `draws_expired_at` count 0 and no retention apply was run on main.

### 4.6 Disposable refresh and post-refresh smoke

A disposable copy of the migrated main DB (`/tmp/opencode/part1-task9-work/refresh-copy.sqlite3`) was refreshed offline with retention disabled explicitly:

```sh
env -u FANTASY_PROJECTIONS_SCORECARD_RETENTION_DAYS \
  python3 -m fantasy_projections --db /tmp/opencode/part1-task9-work/refresh-copy.sqlite3 \
  refresh --league 1411448359499075584 --username aetherxt --roster 7 --offline
```

Result: exit 0, empty stderr; issued `2026-12-19T17:19:47+00:00`; model `quarter-role-closing-6`; scoring `37f110a6426b573b`; schedule version `sched-2026-ca9b5fb076db6065`; data through `2026-12-15`; week 9; state `partial`; sources saved. Copy DB: 88,260,608 bytes, SHA-256 `e90025e3b38bdba1d4ea47859e3d134fbf474db3632f7e09068dd3fe4fe0e13d`, `integrity_check ok`. Counts: snapshots 11 (latest `2026-12-19T17:19:47+00:00`), inputs 13, form_states 1,158, scorecard_inputs 1,105, scorecard_thresholds 1, scorecard_grid_evidence 1 (62,296 bytes), scorecard_records 0, schedule_revisions 1, matchup_week_boundaries 0, lock-in rows 0, `draws_expired_at` count 0. Thresholds `[10.45, 16.4, 19.8, 22.25]`, basis `historical_quantiles`, based through `2026-12-15`, cutoff `2026-12-16T11:14:37+00:00`, incomplete history false.

Post-refresh CLI smoke on that copy (all exit 0, copy hash unchanged by read-only/dry-run commands):

- `projections`: 17 players, `quarter-role-closing-6`, issued `2026-12-19T17:19:47+00:00`, week 9, through `2026-12-15`, schedule `sched-2026-ca9b5fb076db6065`.
- `player-lookup`: Jamal Murray 5 games; week 9 p `0.49688`, weekly-best `14.12/17.49/21.95/27.09/32.98`; week 10 p `0.9408`, weekly-best `23.25/26.25/30.3/35.8/40.0`; `pathModelVersion weekly-lockin-independent-1`.
- `player-history`: 10 games; `weeklyHighs.median 29.2`; buckets one/two/threePlus as above.
- `scorecard`: thresholds populated as above; `recordCount 0` (no real finals yet), `drawsComplete true`, `drawsStatus available`, `expiredDrawInputs 0`.
- `evaluate`: `unmatchedFinals 674`, `statusZeroExcluded 15`, `nonAppearancesExcluded 0`, `unverifiedTimingExcluded 0`, `expiredDraws 0`, `drawsComplete true`, `metricsStatus available`.
- `maintenance --retention-days 14 --dry-run`: `dryRun true`, `applied false`, `totalInputs 1078`, `wouldExpireInputs 0`, `wouldExpireDrawBytes 0`, `pendingInputsProtected 0`, `decisionProtectionSupported true`.
- `maintenance --retention-days 1 --dry-run`: `totalInputs 1078`, `wouldExpireInputs 0`, `pendingInputsProtected 141`, `withinWindowInputs 937`, `retainedFullDrawInputsIfApplied 1078`; no writes. Retention dry-run is read-only; real expiry paths remain covered by the 11 retention tests on temp DBs and were not applied here.

Main DB SHA-256 before/after this disposable refresh remained `3590cf791f9d4c6e2aa3b323c5e7824ab616f8e1cb16e3eeab3b179487e5b7f4`.

## 5. Cleanup and durable artifacts

- Temporary work directory `/tmp/opencode/part1-task9-work/`, the restored-smoke directory `/tmp/opencode/part1-task9-restored-smoke/`, and the temporary scorecard diff `/tmp/opencode/task9-scorecard-main-vs-int.diff` were removed after verification; `/tmp/opencode/part1-task9-*` is clean.
- Persistent backup retained: `data/backups/player-projections-main-backup-20261219-171557.sqlite3` plus `.sha256` sidecar (SHA-256 `8fa28c094d729f56eff528a3a9c8a46541c947a83ca435cdae67e0f07fd1e9b4`). Transient SQLite `-shm`/`-wal` sidecars beside both the main DB and backup were removed after final integrity verification; both `.sqlite3` files are unchanged (`3590cf79…` main, `8fa28c09…` backup).
- No sibling track copies, frozen baseline, integration workspace, main plan files, or earlier main implementation reports were modified. Main DB was migrated once under the existing refresh lock; it was not replaced and was not refreshed.

## 6. Remaining pending audit fixes, candidates, and follow-ups

- **No merge blockers.** The merge, migrations, and smoke checks completed on main.
- **Part I task 1 form validation** remains open: production-equivalent replay evidence for form scenarios is not yet available; merged form code remains explanation-only and does not alter default forecasts or Lock-In odds.
- **Shared-role weekly path** (`weekly-lockin-shared-role-1`) remains experimental because `brierImprovement` and `pairedWeekBlockInterval` failed the predeclared gate; `weekly-lockin-independent-1` remains the default.
- **Task 8 candidates** (`thin_history`, `absence_pilot`, `short_game`) remain evaluation-only/inactive; prior holdout gates failed or were blocked by insufficient sample. No default model, CLI default, API schema default, or Lock-In behavior was activated for them.
- **Retention/pruning:** off by default; the proposed live 14-day window remains a proposal only and was not enabled on main. No draw expiry was applied anywhere outside synthetic temp tests. Pending-decision protection, ungraded/pending-input protection, threshold/grid preservation, and expired-draw reporting remain as merged and tested.
- **Schedule boundaries:** main DB still has 0 schedule revisions and 0 matchup-week boundaries; no authoritative Sleeper calendar transcription was supplied here (Part I task 10 remains the follow-up). Synthetic/unverified boundaries and fixture imports exist only in temporary test copies and never entered main.
- **Lock-In decisions / prospective grading:** main DB has 0 decisions and 0 scorecard inputs/records; real finals for the saved future snapshots are not available, so finalize stays `pending_final` and actual prospective grading evidence remains pending as planned.
- **Other Part I audit tasks (2–8, 10–14)** remain active in the plan; this task only reconciles the verified legacy implementation baseline. No plan files were edited and no tasks were marked complete.
