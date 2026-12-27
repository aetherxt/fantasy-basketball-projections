# Task 7 — Bound scorecard storage with opt-in draw retention

- **UTC timestamp:** 20261219-133527
- **Track copy:** `/home/aether/Documents/fantasy/fantasy-projections-track-7-20261217-142814`
- **Scope:** measure SQLite growth, implement opt-in scorecard full-draw retention/maintenance (pruning **off** by default), tests, docs, and integration handoff for shared files, task 4 lock-in decisions, schedule handling/weekly odds, and to-fix items 4–6 (especially 5–6).
- **Status:** implementation, measurements, replay verification, and tests complete. Task is **not** marked complete in `plan/next-model-improvements.md`; no plan/research/shared files were edited.

## 1. Changes and files

Only the isolated track copy was edited. New/changed production files are listed below; the new module holds the retention logic and the existing modules receive small integration hooks.

| File | Change |
| --- | --- |
| `fantasy_projections/retention.py` (new, 821 lines) | Opt-in window parsing, idempotent `draws_expired_at` schema helper, maintenance/expiry engine, pending-decision introspection and protection, snapshot pruning with protection, `revision_status` expiry semantics, preserved-table counts, confirmed-canceled-game hook. |
| `fantasy_projections/service.py` | `connect()` calls `retention.ensure_schema`; `refresh(..., retention_days=None)` resolves opt-in before locking; `_apply_refresh_retention` runs opt-in maintenance, snapshot pruning (with pending-decision protection), `prune_appearance_revisions`, and form-state cleanup; `_refresh` runs `update_scorecard` before maintenance and attaches a `retention` summary when opted in. |
| `fantasy_projections/scorecard.py` | Reads optional `draws_expired_at`; expired rows remain metadata revisions but empty draws are counted as `expiredDraws` after status/final checks; upsert preserves an existing expiry marker and compacted draws; `update_scorecard` ensures schema; `scorecard()` reports `expiredDrawInputs`, `drawsComplete`, `drawsStatus`. |
| `fantasy_projections/evaluation.py` | Reports top-level `expiredDraws`, `expiredDrawByModel`, `expiredDrawModels`, `drawsComplete`, `metricsStatus`, and `customThreshold`; per-model `metricsStatus`, `drawsComplete`, `expiredDrawRevisions`, `thresholdBrier: null` + `thresholdBrierStatus: "FORECAST_REVISION_EXPIRED"` when expired draws prevent evaluation. |
| `fantasy_projections/__main__.py` | CLI `refresh --retention-days`; new CLI `maintenance --league ... [--roster ...] --retention-days N [--dry-run]`; pre-connect validation; read-only dry-run on old schemas; API refresh accepts/validates `retentionDays`. |
| `fantasy_projections/openapi.json` | Refresh request `retentionDays` property and description; evaluation/scorecard descriptions for expired-draw reporting. Valid JSON. |
| `README.md`, `usage.md` | Off-by-default semantics, exact opt-in commands/env/API, preserved data, proposed 14-day window, expired-draw and custom-threshold reporting semantics. |
| `fantasy_projections/test_projections.py` | 11 new `RetentionTest` tests and helpers for temporary databases; full suite is 78 tests (67 baseline + 11 new). |

### Retention behavior implemented

- **Default off:** `FANTASY_PROJECTIONS_SCORECARD_RETENTION_DAYS` unset/empty and no explicit argument means no expiry. `maintenance` refuses to run without an explicit window or env value. Invalid (negative, non-finite, non-numeric, boolean) values raise `ValueError`. Explicit argument overrides env; `0` is a valid window (expires tipoffs at or before `now`).
- **Opt-in refresh:** `service.refresh(..., retention_days)` resolves before locking; `_refresh` persists the snapshot, calls `update_scorecard` first (so late finals are graded while draws still exist), then optionally runs `run_maintenance`, always applies the existing 24-revision snapshot window with pending-decision protection, prunes appearance revisions as before, and cleans form states to retained snapshot timestamps. A `retention` summary is attached to the refresh response when opted in. Snapshot pruning occurs even with draw pruning off, as baseline did, and protects pending decision snapshots.
- **Expiry unit:** expiry is measured from each saved forecast's `tipoff` (cutoff = `now - retention_days`). `run_maintenance` only updates `scorecard_inputs.draws` to `EMPTY_DRAWS` (gzip of `[]`, 22 bytes) and sets `draws_expired_at = now`; it never updates or deletes revision metadata, quantiles, forecast IDs, issue times, model/scoring versions, `scorecard_records` (grades/quantiles/probabilities), `scorecard_thresholds`, `scorecard_grid_evidence`, `appearances`, `appearance_revisions`, `appearance_coverage`, or `team_games`.
- **Protection rules:** pending rows with no `appearances` final are preserved indefinitely unless the optional `confirmed_canceled_games` hook lists the game as confirmed canceled; played rows with no matching graded revision record are preserved conservatively (including when `scorecard_records` is unavailable); rows referenced by pending Lock-In decisions are preserved; non-`assumes_playing` status rows (for example `official_status_zero`) are never expired and are reported in `nonPlayingStatusInputsRetained`. Already-expired rows are untouched (idempotent).
- **Decision introspection:** `pending_decision_protections(db)` supports snake_case and camelCase columns and JSON payloads in `lock_in_decisions` / append-only `lock_in_decision_results`; pending means no result row or latest result status not `graded`/`excluded`. It extracts forecast IDs, league/roster/player/game/issuedAt, revision keys and snapshot refs; malformed/missing tables are reported with warnings and treated conservatively. `prune_snapshots` protects snapshots by `(league, roster, issued)` reference or by exact forecast ID inside the snapshot, beyond the 24-revision window.
- **Explicit expired revision semantics:** `retention.revision_status(db, league, roster, issued_at, forecast_id=None)` returns `status: "available"` for a retained snapshot containing the forecast; `status: "missing"` / `FORECAST_REVISION_MISSING` if the retained snapshot lacks that forecast ID; otherwise `status: "expired"` / `FORECAST_REVISION_EXPIRED` with `issuedAt`, `snapshotRetained: false`, `retainedMetadata`, `metadataRows`, `drawsExpired`, and a message stating the original decision log remains readable. Missing/invalid timezone raises `ValueError`.
- **Evaluation reporting:** with expired draws, `customThreshold.status = "FORECAST_REVISION_EXPIRED"`, `evaluable = false`, `brier = null` (still-evaluable per-model values remain in `brierByModel`), never a silently wrong score. When draws are complete, `customThreshold.brier` is populated only when one model is evaluated; otherwise use `brierByModel`. Retained grades, fixed-threshold metrics, and frozen grids remain readable.

## 2. SQLite growth measurement

### Method

- **Baseline database:** frozen baseline `/tmp/fantasy-projections-merge-20261217-142814/baseline/player-projections.sqlite3`, SHA-256 `b4a7e6562c7c5332df630e6317abe8f667b0405390c71180073ea0615a5f64ba`, copied to `/tmp/opencode/task-7-measure/player-projections.sqlite3` (temp only).
- **Source:** baseline `fantasy_projections` copied to `/tmp/opencode/task-7-measure/ws/fantasy-projections/fantasy_projections` without the new retention module, so this measures the default-off baseline behavior. Workspace symlinks pointed read-only to shared `data`, `fantasy-web`, and `research`; nothing in shared paths was modified.
- **Run:** 16 offline refreshes through `service.refresh(db, "1411448359499075584", "aetherxt", offline=True, roster="7", now=...)` with simulated hourly issue times starting `2026-12-17T11:27:02+00:00` (`2026-12-17T11:27:02Z` = refresh 1, then +1 hour each). The background job was stopped with a sentinel after refresh 16 (refresh 15 was the first 24-snapshot rollover), so the measurement covers the first 16 refreshes rather than a full 24-cycle steady state.
- **Metrics captured after each refresh:** database/wal/shm file sizes, `PRAGMA page_count`, `page_size` (4096), `freelist_count`, `journal_mode`, `dbstat` bytes per table/index, snapshot row counts and gzip body lengths, `scorecard_inputs` row count/compressed draw length/basis counts, `form_states` rows by `as_of`, and table row counts. Baseline: file **75,935,744 B**, 18,539 pages, 1 free pages, snapshots **10 rows / 20,660,224 B**, form_states 579 rows / 2,695,168 B, scorecard_inputs 0 rows, appearances 42,546 rows / 17,518,592 B, appearance_revisions 70,010 rows / 28,119,040 B, team_games 3,224 rows / 675,840 B.

### Growth table (measured)

Columns: refresh #; simulated issue/now (UTC); elapsed seconds; DB file bytes; delta vs previous measurement; snapshots rows/dbstat bytes; form_states rows/dbstat bytes; scorecard_inputs rows/dbstat bytes; total compressed `draws` blob bytes in `scorecard_inputs`.

| # | Simulated issue (UTC) | Elapsed s | DB bytes | Delta B | snapshots rows/bytes | form_states rows/bytes | scorecard_inputs rows/bytes | draws blob bytes |
| ---: | --- | ---: | ---: | ---: | --- | --- | --- | ---: |
| 0 | baseline (2026-12-17T10:27:02Z snapshot latest) | — | 75,935,744 | — | 10/20,660,224 | 579/2,695,168 | 0/4,096 | 0 |
| 1 | 2026-12-17T11:27:02+00:00 | 411.91 | 88731648 | 12795904 | 11/24,211,456 | 1158/5,390,336 | 1122/5,148,672 | 714,586 |
| 2 | 2026-12-17T12:27:02+00:00 | 401.44 | 95424512 | 6692864 | 12/27,762,688 | 1737/8,085,504 | 1215/5,586,944 | 776,572 |
| 3 | 2026-12-17T13:27:02+00:00 | 404.10 | 102146048 | 6721536 | 13/31,313,920 | 2316/10,805,248 | 1308/6,021,120 | 838,558 |
| 4 | 2026-12-17T14:27:02+00:00 | 402.05 | 108830720 | 6684672 | 14/34,865,152 | 2895/13,496,320 | 1401/6,459,392 | 900,544 |
| 5 | 2026-12-17T15:27:02+00:00 | 402.69 | 115568640 | 6737920 | 15/38,416,384 | 3474/16,207,872 | 1494/6,905,856 | 962,530 |
| 6 | 2026-12-17T16:27:02+00:00 | 399.34 | 122257408 | 6688768 | 16/41,967,616 | 4053/18,911,232 | 1587/7,331,840 | 1,024,516 |
| 7 | 2026-12-17T17:27:02+00:00 | 405.37 | 128942080 | 6684672 | 17/45,518,848 | 4632/21,630,976 | 1680/7,745,536 | 1,086,502 |
| 8 | 2026-12-17T18:27:02+00:00 | 405.57 | 135639040 | 6696960 | 18/49,070,080 | 5211/24,322,048 | 1773/8,179,712 | 1,148,488 |
| 9 | 2026-12-17T19:27:02+00:00 | 421.89 | 142376960 | 6737920 | 19/52,621,312 | 5790/27,049,984 | 1866/8,622,080 | 1,210,474 |
| 10 | 2026-12-17T20:27:02+00:00 | 433.48 | 149045248 | 6668288 | 20/56,172,544 | 6369/29,712,384 | 1959/9,060,352 | 1,272,460 |
| 11 | 2026-12-17T21:27:02+00:00 | 440.32 | 155754496 | 6709248 | 21/59,723,776 | 6948/32,436,224 | 2052/9,494,528 | 1,334,446 |
| 12 | 2026-12-17T22:27:02+00:00 | 485.74 | 162471936 | 6717440 | 22/63,275,008 | 7527/35,139,584 | 2145/9,936,896 | 1,396,432 |
| 13 | 2026-12-17T23:27:02+00:00 | 416.79 | 169201664 | 6729728 | 23/66,826,240 | 8106/37,863,424 | 2238/10,371,072 | 1,458,418 |
| 14 | 2026-12-18T00:27:02+00:00 | 406.47 | 175804416 | 6602752 | 24/70,316,032 | 8685/40,579,072 | 2328/10,764,288 | 1,518,410 |
| 15 | 2026-12-18T01:27:02+00:00 | 405.81 | 182452224 | 6647808 | 24/71,643,136 | 9264/43,286,528 | 2418/11,202,560 | 1,578,402 |
| 16 | 2026-12-18T02:27:02+00:00 | 412.75 | 186810368 | 4358144 | 24/74,350,592 | 9843/45,936,640 | 2505/11,603,968 | 1,636,381 |

### Observations

- Each refresh adds a new snapshot (~3.49–3.55 MB compressed), a new form-state layer (579 rows, ~2.65–2.71 MB table bytes), and ~90–93 scorecard input rows (~0.42–0.46 MB active table bytes; ~60–62 KB compressed draw bytes). Refresh 1 also backfilled the 10 baseline snapshots' compact inputs (1,122 input rows total), so its delta (+12,795,904 B) includes that backfill.
- The snapshot window capped at 24 rows at refresh 15; snapshot table bytes still grew because a new 3.48 MB snapshot replaced smaller baseline snapshots (0.75–2.18 MB). Form states remain one per retained snapshot timestamp and will plateau near 24 layers (~64 MB) after the baseline snapshots roll out; the measured 16 refreshes still show +~2.7 MB/refresh for form states.
- Full-draw `scorecard_inputs` has no automatic bound when pruning is off. Because `scorecard_inputs` is a `WITHOUT ROWID` table, each full-draw row (~650 B compressed draw plus compact metadata) crosses the index-page local payload threshold and allocates an overflow page (~4 KB); measured active table bytes average ~4.6 KB per full-draw input row (11,603,968 B / 2,505 rows). This is why expiring old draws saves about 4 KB of active table pages per row even though the stored blob itself is only ~0.55–0.65 KB.
- Total measured DB growth over the 16 refreshes was **+110,874,624 B** from baseline to refresh 16 (75,935,744 B -> 186,810,368 B; +146.0%), average ~416 s per refresh, ~6.54 MB/refresh excluding the first. Without opt-in retention, scorecard input storage continues growing indefinitely; snapshot/form-state growth is bounded by the 24-revision window.

### Proposed live window: 14 days after tipoff

**Proposed default if an operator opts in: `14` days after saved tipoff** (never applied implicitly; code constant `PROPOSED_LIVE_RETENTION_DAYS = 14`). This keeps full draws through each game plus two weeks for late final corrections, review, and explicit custom-threshold/analysis requests, while allowing old draws to expire and their ~4 KB overflow page to be reclaimed. The tempo of refreshes determines peak retained rows (hourly requested refreshes retain more rows than daily refreshes); a 14-day window is a review-policy choice, not a hard-coded default.

Replay with a **7-day** window (to exercise expiry on the measured dataset) expired 846 of 2,478 `assumes_playing` rows, removed 556,725 compressed draw bytes, and reduced active `scorecard_inputs` table bytes from **11,603,968 B to 8,232,960 B (-3,371,008 B, ~29%)**, freeing 823 pages (3.37 MB) to the SQLite freelist. The SQLite file size itself stays 186,810,368 B until pages are reused or an offline `VACUUM` runs (optional measurement: 186,810,368 B -> 177,737,728 B, reclaimed 9,072,640 B; maintenance never runs `VACUUM` automatically).

## 3. Opt-in enablement (exact interface)

Scorecard draw pruning remains **off by default**. Rolling snapshot window (24 revisions per league/roster) and pending-decision snapshot protection apply on refresh as described above.

```sh
# Read-only report; opens the DB read-only and does not add schema on old DBs
python3 -m fantasy_projections maintenance --league 1411448359499075584 --roster 7 \
  --retention-days 14 --dry-run

# Apply explicitly
python3 -m fantasy_projections maintenance --league 1411448359499075584 --roster 7 \
  --retention-days 14

# Opt in during a requested CLI refresh
FANTASY_PROJECTIONS_SCORECARD_RETENTION_DAYS=14 \
  python3 -m fantasy_projections refresh --league 1411448359499075584 --username aetherxt
python3 -m fantasy_projections refresh --league 1411448359499075584 --username aetherxt \
  --retention-days 14

# API refresh
curl -fsS http://127.0.0.1:8791/api/v1/leagues/1411448359499075584/refresh \
  -H 'Content-Type: application/json' \
  --data '{"username":"aetherxt","rosterId":"7","retentionDays":14}'
```

- Environment variable: `FANTASY_PROJECTIONS_SCORECARD_RETENTION_DAYS` (unset/empty/whitespace = off; non-negative finite number = days; invalid raises error). Explicit `--retention-days`, API `retentionDays`, or `service.refresh(..., retention_days=...)` overrides env.
- `maintenance` requires `--league` (validated league ID), optional `--roster`, `--retention-days N` or env, and optional `--dry-run`. It validates window and DB existence before opening; dry-run uses a read-only SQLite URI and never creates/migrates schema; apply uses `service.connect` and commits. `refresh` and API pre-validate the window before connecting/refreshing.
- `maintenance` summary keys include: `dryRun`, `applied`, `retentionDays`, `evaluatedAt`, `cutoff`, `scope`, `totalInputs` (assumes_playing rows in scope), `nonPlayingStatusInputsRetained`, `withinWindowInputs`, `alreadyExpiredInputs`, `pendingInputsProtected`, `ungradedInputsProtected`, `decisionProtectedInputs`, `confirmedCanceledInputs`, `invalidTipoffInputs`, `expiredInputs`, `expiredDrawBytes`, `wouldExpireInputs`, `wouldExpireDrawBytes`, `retainedFullDrawInputs`, `protectedForecastIds`, `pendingDecisions`, `pendingDecisionIds`, `decisionProtectionSupported`, `decisionProtectionWarnings`, `expiredDrawInputs`, `expiredDrawInputsIfApplied`/`retainedFullDrawInputsIfApplied` in dry-run, and `preserved` counts (`appearances`, `appearanceRevisions`, `appearanceCoverage`, `teamGames`, `scorecardRecords`, `scorecardThresholds`, `scorecardGridEvidence`, `snapshots`). Dry-run sets `wouldExpire*`; apply sets `expired*`.

## 4. Replay verification on refreshed baseline copy

A temp copy of the refresh-16 measured DB was used; no shared or production data was modified. Synthetic verified finals were added **only in the temp copy** for 47 player-games with tipoff <= 2026-12-20, then `update_scorecard` was run. A task-4-shaped pending decision fixture (`lock_in_decisions`, `lock_in_decision_results`, JSON payload with `gameId`/`forecastId`, player/issuedAt columns) referenced forecast `e1e34404601b6bf7004f23c6` (`2026-12-16T11:14:37+00:00`). Evaluation now was `2026-12-28T12:00:00+00:00`, retention window `7` days, cutoff `2026-12-21T12:00:00+00:00`.

| Stage | DB bytes | freelist pages | scorecard_inputs rows/bytes | expired marker rows | compressed draws bytes | integrity |
| --- | ---: | ---: | --- | ---: | ---: | --- |
| Before maintenance (after synthetic finals + decision fixture) | 186,810,368 | 76 | 2,505/11,603,968 | 0 | 1,636,381 | ok |
| Dry-run | 186,810,368 | 76 | 2,505/11,603,968 | 0 | 1,636,381 | ok |
| Applied | 186,810,368 | 899 | 2,505/8,232,960 | 846 | 1,098,268 | ok |
| Second apply (idempotency) | 186,810,368 | 899 | 2,505/8,232,960 | 846 | 1,098,268 | ok |

Key results:

- Synthetic finals: `appearancesAdded = 47`, `update_scorecard` wrote 849 grades (849 scorecard records total, 1,629 pending at that point in the replay). This verified late finals are graded before draw expiry.
- Dry-run: `wouldExpireInputs = 846`, `wouldExpireDrawBytes = 556,725`, `pendingInputsProtected = 95`, `decisionProtectedInputs = 3`, `withinWindowInputs = 1534`, `nonPlayingStatusInputsRetained = 27`, `ungradedInputsProtected = 0`, `confirmedCanceledInputs = 0`. No bytes, schema, freelist, or markers changed.
- Applied: `expiredInputs = 846`, `expiredDrawBytes = 556,725`, `expiredDrawInputs = 846`, `retainedFullDrawInputs = 1632`, `decisionProtectedInputs = 3`, `pendingInputsProtected = 95`, `alreadyExpiredInputs = 0`, `pendingDecisions = 1`, `pendingDecisionIds = ['replay-pending-1']`, `decisionProtectionWarnings = []`. Active table bytes fell by 3,371,008 B and freed pages rose by 823; the pending decision's referenced forecast retained full draws (`drawsExpiredAt = None`, `drawsBytes = 555`).
- Preserved counts were identical before maintenance and after apply/idempotent rerun: `{'appearances': 42593, 'appearanceRevisions': 70010, 'appearanceCoverage': 42593, 'teamGames': 3224, 'scorecardRecords': 849, 'scorecardThresholds': 1, 'scorecardGridEvidence': 1, 'snapshots': 24}`. `appearance_revisions` stayed 70,010 rows / 19,677,586 body bytes; scorecard thresholds/evidence unchanged; second apply had `expiredInputs = 0`, `alreadyExpiredInputs = 846`, `pendingDecisions = 1`, `decisionProtectedInputs = 3`, and `PRAGMA integrity_check = ok`.
- **Scorecard/evaluation readability:** before expiry `scorecard.recordCount = 255`, `drawsComplete = true`, thresholds `[10.45, 16.4, 19.8, 22.25]`; after expiry `recordCount = 255`, `expiredDrawInputs = 846`, `drawsComplete = false`, `drawsStatus = partial_draws_expired`, thresholds unchanged. All 846 expired inputs had a corresponding preserved scorecard record (849 records total, including all 846 expired-input grades); retained quantiles/probabilities/CRPS remain readable (sample: quantiles `[3.34, 6.36, 9.95, 13.58, 19.51]`, probabilities `[0.459375, 0.15625, 0.096875, 0.065625]`, CRPS `9.071651`).
- **Evaluation explicit expiry:** before expiry: `expiredDraws = 0`, `drawsComplete = true`, `customThreshold.status = available` with `evaluable = true` and 7 models in `brierByModel`. After expiry: `expiredDraws = 39`, `expiredDrawByModel = {'quarter-ensemble-1': 39}`, `expiredDrawModels = ['quarter-ensemble-1']`, `drawsComplete = false`, `metricsStatus = partial_draws_expired`; `customThreshold = {"brier": null, "brierByModel": {"quarter-conditional-1": 0.14526, "quarter-conditional-2": 0.14286, "quarter-conditional-3": 0.14522, "quarter-conditional-4": 0.14522, "quarter-role-closing-5": 0.15694, "quarter-role-closing-6": 0.15694}, "evaluable": false, "expiredDrawByModel": {"quarter-ensemble-1": 39}, "expiredDrawRevisions": 39, "message": "Forecast draws have expired for persisted revisions, so the requested threshold cannot be evaluated from draws; retained fixed-threshold scorecard records remain readable via scorecard.", "scoreToBeat": 22.0, "status": "FORECAST_REVISION_EXPIRED"}`. The fully expired ensemble model is explicitly listed in `expiredDrawModels`/`expiredDrawByModel`; the remaining 6 evaluable models keep their previous Brier values in `customThreshold.brierByModel`. Unit test `test_pending_snapshot_refs_protect_without_forecast_ids_and_multi_model_expiry` also verifies a partially expired model reports `thresholdBrier: null` with `thresholdBrierStatus: "FORECAST_REVISION_EXPIRED"` while the still-evaluable model remains in `brierByModel`.
- **Threshold evidence:** `scorecard_thresholds` row unchanged (`basis = historical_quantiles`, `basedThrough = 2026-12-15`, cutoff `2026-12-16T11:14:37+00:00`, incomplete_history 0); `scorecard_grid_evidence` payload SHA-256 `3080bb19084b6257ee6762f994894fb8d00d194c96eabe80cffd3df3546c9220`, 62296 B, identical before/after. Reconstructing the grid after draw expiry (and deleting snapshots in the unit test) produced scores `[10.45, 16.4, 19.8, 22.25]` with `basis = historical_quantiles`, `incompleteHistory = false`, `missingEvidenceCount = 0`, `matchesFrozen = true`.
- **Revision status semantics:** retained exact revision returns `{"code": null, "drawsExpired": false, "forecastIdPresent": true, "issuedAt": "2026-12-16T11:19:56+00:00", "retainedMetadata": true, "snapshotRetained": true, "source": "snapshot", "status": "available"}`; wrong forecast at retained snapshot returns `{"code": "FORECAST_REVISION_MISSING", "drawsExpired": false, "error": "FORECAST_REVISION_MISSING", "forecastIdPresent": false, "issuedAt": "2026-12-16T11:19:56+00:00", "message": "The saved snapshot at issuedAt is retained, but it does not contain the requested forecastId revision.", "retainedMetadata": true, "snapshotRetained": true, "source": "snapshot", "status": "missing"}`; snapshot-expired revision with compact metadata returns `{"code": "FORECAST_REVISION_EXPIRED", "drawsExpired": false, "error": "FORECAST_REVISION_EXPIRED", "forecastId": "e1e34404601b6bf7004f23c6", "issuedAt": "2026-12-16T11:14:37+00:00", "message": "Forecast revision expired; the original decision log remains readable. Request a refresh or select a retained revision.", "metadataRows": 1, "retainedMetadata": true, "snapshotRetained": false, "source": "expired", "status": "expired"}`; expired revision without metadata returns `{"code": "FORECAST_REVISION_EXPIRED", "drawsExpired": false, "error": "FORECAST_REVISION_EXPIRED", "forecastId": "missing", "issuedAt": "2020-01-01T00:00:00+00:00", "message": "Forecast revision expired; the original decision log remains readable. Request a refresh or select a retained revision.", "metadataRows": 0, "retainedMetadata": false, "snapshotRetained": false, "source": "expired", "status": "expired"}`; missing timezone returns `issuedAt needs an explicit timezone`.
- **Optional VACUUM measurement (not run by maintenance):** before 186,810,368 B -> after 177,737,728 B (reclaimed 9,072,640 B). This was an offline experiment on the temp copy only.

## 5. Tests and validation

- Full suite: `python3 -m unittest fantasy_projections.test_form fantasy_projections.test_projections -q` -> **Ran 78 tests ... OK** (67 baseline tests + 11 new `RetentionTest` tests). `python3 -m py_compile` passed on all edited modules; `python3 -m json.tool fantasy_projections/openapi.json` passed.
- New `RetentionTest` tests (all use temporary directories/DBs; `PRAGMA integrity_check = ok` assertions included):
  1. `test_retention_is_off_by_default_and_resolves_explicit_windows` — default None, empty env off, explicit/env resolution, invalid/boolean/negative rejection, refresh does not invoke `_refresh` on invalid input, connect adds idempotent schema marker.
  2. `test_dry_run_reports_without_mutating_legacy_schema` — dry-run on legacy schema without `draws_expired_at` reports would-expire counts and leaves file/schema/data untouched.
  3. `test_opt_in_maintenance_preserves_pending_late_finals_and_history` — pending, ungraded late final (added after initial persist, graded later), confirmed canceled game, recent input, status zero, fitting history, grade rows, frozen grid/evidence; expired marker not overwritten by re-persist; idempotency and integrity.
  4. `test_expired_draw_reporting_in_evaluation_and_scorecard` — retained scorecard grades/quantiles/thresholds, `scorecard` expired fields, `evaluate` expired/customThreshold per-model fields, fixed-threshold readability.
  5. `test_threshold_evidence_is_preserved_and_missing_history_reported` — frozen threshold grid/evidence survives expiry and snapshot deletion, reconstruction matches frozen, missing historical evidence reports `incomplete_history`/`missingEvidence`.
  6. `test_pending_decisions_protect_revisions_and_report_expired_semantics` — pending vs graded/excluded append-only latest results, forecast/player/game revision protection, snapshot protection, `revision_status` available/missing/expired and original decision-log readability, idempotency.
  7. `test_refresh_retention_orchestration_protects_form_states` — `service._apply_refresh_retention` runs maintenance + snapshot protection + form-state cleanup and stays idempotent/off when not opted in.
  8. `test_maintenance_cli_requires_opt_in_and_supports_dry_run_and_apply` — CLI rejects missing/invalid opt-in, dry-run read-only, apply commits, env-var opt-in.
  9. `test_pending_snapshot_refs_protect_without_forecast_ids_and_multi_model_expiry` — snapshot protection by `(league, roster, issuedAt)` without forecast IDs; multi-model expiry with explicit `FORECAST_REVISION_EXPIRED` and retained `m2` Brier.
  10. `test_maintenance_cli_without_opt_in_does_not_touch_legacy_db` — legacy schema byte-for-byte unchanged on rejected/no-opt-in maintenance and dry-run; pending row protected.
  11. `test_refresh_api_validates_retention_days_before_refresh` — API rejects invalid/non-finite/bool/negative `retentionDays` before refresh/provider work and forwards valid values.
- Existing observation: replay uses temporary DB copies only; no temp files remain after cleanup at the end of the track work.

## 6. Integration handoff

### Shared files, CLI wiring, migration registry, OpenAPI

- **`service.py`:** Register the delivery of the two hunks shown in Appendix A: (1) in `connect()` invoke `retention.ensure_schema(db)` after existing schema migrations and before `db.commit()`; (2) in `refresh()` add `retention_days=None`, validate/resolve before acquiring the refresh lock, pass it into `_refresh`, and replace the old inline snapshot pruning/form-state cleanup tail with `_apply_refresh_retention(...)` plus optional response `retention` summary. Keep `update_scorecard(db, ...)` before maintenance in refresh order. If integration has a formal migration registry/version dispatcher, register the idempotent migration `scorecard_inputs.draws_expired_at TEXT NULL` there in addition to calling `ensure_schema`; existing schema version remains 1 in this track.
- **`__main__.py` / CLI:** Register the `--retention-days` refresh flag, pre-resolve env/flag before `service.connect` so invalid config does not touch the DB, validate API `retentionDays` as finite non-negative number (reject bool/string/negative/NaN/Inf) before connect, forward resolved value to `service.refresh`; add the `maintenance` subcommand with `--league`, optional `--roster`, `--retention-days`, `--dry-run`; dry-run uses read-only `sqlite3` URI, apply uses `service.connect` and commits; `maintenance` fails before opening if window missing or DB path does not exist.
- **OpenAPI (`fantasy_projections/openapi.json`):** Register `retentionDays` optional number (minimum 0) in refresh request body, refresh response note about retention summary, and evaluation/scorecard expired-draw descriptions; no API maintenance endpoint was added (CLI/ops only). Use Appendix A diff for exact changes.
- **Optional hook table:** `confirmed_canceled_games` (any `game`/`game_id`/`gameId` column, optional `status`/`state`/`confirmation_status` with confirmed/canceled values) lets pending rows for confirmed-canceled games expire after the window; absent/malformed table is ignored conservatively. If task 4/5 integration adopts a different cancellation table name, adapt `_confirmed_canceled_games` and pass tests.
- **Docs:** README/usage updates are in track copy; propagate when merging. Keep pruning off by default; do not set the env variable globally.

### Task 4 lock-in decision hook

- Expected integration tables: `lock_in_decisions` (id, optional league/roster/player/issued_at plus nested odds payload) and append-only `lock_in_decision_results` (decision id, recorded timestamp/order, status/JSON payload). The introspection supports snake_case or camelCase column/channel names and JSON payload keys (`forecastId`/`forecast_id`, `gameId`/`game_id`, `issuedAt`/`issued_at`, player/league/roster) and reports unsupported/malformed schemas via `decisionProtectionSupported`/`decisionProtectionWarnings`.
- While a decision has no result or latest status is not `graded`/`excluded`, its exact snapshot and compact input revisions are protected from snapshot pruning and draw expiry. On `lock-in record`/`finalize`, store league, roster, player (where relevant), issued snapshot origin and forecast IDs/game IDs in columns or JSON so protection can identify the revision; do not rely only on a forecast ID inside compressed snapshot body if the input row has no matching forecastId.
- Before a lock/finalize decision, call `retention.revision_status(db, league, roster, issuedAt, forecastId)`. If it returns `status: "expired"`/`code: "FORECAST_REVISION_EXPIRED"`, fail explicitly with that code and its `issuedAt`, `snapshotRetained`, `retainedMetadata`/`metadataRows`, and message; keep the original decision log readable. If `FORECAST_REVISION_MISSING`, the snapshot at that origin is retained but lacks the requested forecast ID. Do not silently fall back to a different revision or recompute from missing draws.
- Decision snapshot protection uses `(league, roster, issued)` refs when present and exact forecast ID search in snapshot bodies; minimal decisions storing only origin protect all inputs at that origin (`inputRefs`) conservatively. Maintenance never deletes `lock_in_decisions`/`lock_in_decision_results`.

### Task 5 schedule handling

- No schedule-handling changes were made. Retention keys expiry on each saved revision's persisted `tipoff`; schedule/model/scoring metadata, `date`/`week`, forecast ID, issue time, forecast basis, and quantiles stay in `scorecard_inputs` after draw expiry, and fitting/schedule tables (`team_games`, appearances) are preserved. Ensure task 5 updates the saved `tipoff` for rescheduled games on new revisions and treats old revisions' tipoffs accordingly; expiry never removes the compact revision metadata needed for schedule/lead-time selection. If task 5 introduces schedule-version columns, keep them in the preserved metadata path.

### Task 6 weekly odds and player comparisons

- Weekly/fixed-threshold grade data in `scorecard_records` (quantiles, fixed-threshold probabilities, actual FPTS, CRPS, recorded metadata) and frozen thresholds/grid evidence are untouched by maintenance and readable after expiry. Weekly odds requiring recomputation from full draws for an expired revision cannot be reconstructed; consumers must surface `expiredDraws`/`expiredDrawStatus`/`customThreshold.status = "FORECAST_REVISION_EXPIRED"` and `thresholdBrier: null` rather than treating null as zero. If weekly comparisons rely on draws, call `revision_status`/check marker before attempting recomputation; retained snapshots and non-expired rows still evaluate normally.

### To-fix items 4–6 (boundaries and handoff)

- **Item 4 (date filters after resolved rescheduled revisions):** Not implemented in this track; baseline date-filter/revision-selection code remains unchanged. Retention preserves date, tipoff, issue time, forecast basis/status, and expired marker so the item-4 fix can still resolve the latest revision including status exclusions across all dates after snapshots/draws expire. Integrate item-4 fix in scorecard revision resolution/date filtering separately.
- **Item 5 (clear saved grade when final becomes DNP):** **NOT implemented** in this track, as instructed. No grade invalidation code was added to `update_scorecard`. Retention preserves forecast inputs and never deletes grade rows; played rows without a graded revision record are protected conservatively. When the item-5 fix removes/invalidates grades for a now-ungradable final, the retained input can be graded again if the final is corrected back while draws remain; if draws already expired, only compact metadata/quantiles remain and custom-threshold reconstruction reports `FORECAST_REVISION_EXPIRED`. Tests in this track verify late finals/pending preservation, not item-5 DNP invalidation.
- **Item 6 (preserve evidence for unfrozen threshold grids):** **Code fix NOT implemented** in this track; baseline `prune_appearance_revisions` behavior is unchanged and refresh still calls it. Retention maintenance never deletes `appearance_revisions`, `appearance_coverage`, `scorecard_thresholds`, or `scorecard_grid_evidence`, and tests verify frozen grids survive expiry/reconstruction and missing historical evidence reports `incomplete_history`/`missingEvidence`. Hand off to the item-6 fix agent to freeze grids before needed revisions are pruned or retain cutoff-specific evidence; then rerun the retention/threshold tests with the integrated pruning rule. Do not weaken the explicit missing-evidence/reporting contract.

## 7. Limitations

- Growth measurement covers 16 hourly-simulated offline refreshes against a frozen baseline copy; it did not run long enough for all 10 baseline snapshots to roll out and form states to plateau (~refresh 24), and absolute bytes depend on the roster/schedule horizon/model count and refresh cadence. The observed ~4.6 KB active bytes per full-draw input and ~4 KB reclaimed per expired row are specific to the current `WITHOUT ROWID` schema/compression and SQLite page behavior.
- Maintenance does not run `VACUUM`; it reclaims pages to the freelist for reuse, so the main DB file can remain the same size until pages are reused or an operator runs an offline vacuum. WAL mode is set by `service.connect`; measurements captured post-close file sizes with WAL/SHM at 0.
- Pending-decision protection is best-effort introspection over task-4 tables/JSON; integration must validate exact merged schema or adapt `pending_decision_protections`. Malformed tables/missing identifiers are reported conservatively.
- Expired draws cannot reproduce draw-based custom thresholds or new draw-based analyses; the API reports explicit null/expired status and retained per-model values instead. Retained fixed-threshold scorecard records, quantiles, grades, frozen grids and grid evidence remain readable.
- No API maintenance endpoint and no item-5/item-6 code fixes were added; pruning remains off by default after integration.
- Temporary measurement/replay files under `/tmp/opencode/task-7-*` were removed after verification; all replay fixtures were confined to temporary DB copies.

## Appendix A — Shared-file diffs vs frozen baseline

### `fantasy_projections/service.py`

```diff
--- /tmp/fantasy-projections-merge-20261217-142814/baseline/fantasy_projections/service.py	2026-12-17 22:25:42.421197925 +0800
+++ /home/aether/Documents/fantasy/fantasy-projections-track-7-20261217-142814/fantasy_projections/service.py	2026-12-19 21:19:34.079370236 +0800
@@ -157,6 +157,8 @@
           DROP TABLE scorecard_records_legacy;
           CREATE INDEX IF NOT EXISTS scorecard_league_date ON scorecard_records(league, date);
         """)
+    from .retention import ensure_schema as _ensure_retention_schema
+    _ensure_retention_schema(db)
     db.commit()
     return db
 
@@ -378,19 +380,55 @@
     return _source("partial" if errors else "ok", games=len(missing) - len(errors), missing=errors)
 
 
-def refresh(db, league, username, *, offline=False, archive_dir=None, pdf=None, roster=None, now=None):
+def refresh(db, league, username, *, offline=False, archive_dir=None, pdf=None, roster=None, now=None,
+            retention_days=None):
     """Publish one revision. Network is used only for explicitly requested live refreshes."""
     import fcntl
+    from . import retention
 
+    # Resolve opt-in retention before doing any work; None keeps pruning off.
+    retention_days = retention.resolve_retention_days(retention_days)
     db_path = Path(db.execute("PRAGMA database_list").fetchone()[2])
     lock_path = db_path.with_suffix(".refresh.lock")
     with lock_path.open("a") as lock:
         fcntl.flock(lock, fcntl.LOCK_EX)
         return _refresh(db, league, username, offline=offline, archive_dir=archive_dir, pdf=pdf,
-                        roster=roster, now=now or utc())
+                        roster=roster, now=now or utc(), retention_days=retention_days)
 
 
-def _refresh(db, league, username, *, offline, archive_dir, pdf, roster, now):
+def _apply_refresh_retention(db, league, roster, *, now, retention_days=None):
+    """Run opt-in draw expiry, snapshot protection and form-state cleanup."""
+    from . import retention
+    from .scorecard import prune_appearance_revisions
+
+    retention_days = retention.resolve_retention_days(retention_days)
+    maintenance = None
+    if retention_days is not None:
+        # Opt-in maintenance runs after grading/persisting inputs so late finals
+        # are graded before old full draws expire.
+        maintenance = retention.run_maintenance(
+            db, retention_days=retention_days, now=now, dry_run=False,
+            league=league, roster=roster)
+    # One rolling store. Keep recent issued snapshots for as-of/revision checks.
+    # Snapshots referenced by pending Lock-In decisions are retained beyond the
+    # 24-revision window even when scorecard draw pruning is off.
+    snapshot_prune = retention.prune_snapshots(db, league, roster, keep=24)
+    if maintenance is not None:
+        maintenance["snapshots"] = snapshot_prune
+        maintenance["preserved"]["snapshots"] = snapshot_prune["retained"]
+    prune_appearance_revisions(db)
+    if snapshot_prune.get("protected"):
+        # Keep every retained snapshot's form state, including protected
+        # historical snapshots, without retaining states for deleted revisions.
+        db.execute("DELETE FROM form_states WHERE as_of NOT IN (SELECT issued FROM snapshots)")
+    else:
+        db.execute("DELETE FROM form_states WHERE as_of < (SELECT MIN(issued) FROM snapshots)")
+    return maintenance
+
+
+def _refresh(db, league, username, *, offline, archive_dir, pdf, roster, now, retention_days=None):
+    from . import retention
+    retention_days = retention.resolve_retention_days(retention_days)
     issued = now.isoformat()
     source_status = {}
     try:
@@ -700,16 +738,15 @@
     db.execute("INSERT OR REPLACE INTO snapshots VALUES (?,?,?,?)", (league, roster, issued, pack(payload)))
     # Persist compact prospective grades before full snapshots roll out of the
     # 24-revision retention window.
-    from .scorecard import prune_appearance_revisions, update_scorecard
+    from .scorecard import update_scorecard
     update_scorecard(db, league, now=now)
-    # One rolling store. Keep recent issued snapshots for as-of/revision checks.
-    db.execute("""DELETE FROM snapshots WHERE league=? AND roster=? AND issued NOT IN (
-                    SELECT issued FROM snapshots WHERE league=? AND roster=? ORDER BY issued DESC LIMIT 24
-                  )""", (league, roster, league, roster))
-    prune_appearance_revisions(db)
-    db.execute("DELETE FROM form_states WHERE as_of < (SELECT MIN(issued) FROM snapshots)")
+    maintenance = _apply_refresh_retention(
+        db, league, roster, now=now, retention_days=retention_days)
     db.commit()
-    return roster_view(payload)
+    response = roster_view(payload)
+    if maintenance is not None:
+        response = {**response, "retention": maintenance}
+    return response
 
 
 def public_meta(value):
```

### `fantasy_projections/__main__.py`

```diff
--- /tmp/fantasy-projections-merge-20261217-142814/baseline/fantasy_projections/__main__.py	2026-12-17 17:42:13.906513629 +0800
+++ /home/aether/Documents/fantasy/fantasy-projections-track-7-20261217-142814/fantasy_projections/__main__.py	2026-12-19 21:10:02.502016947 +0800
@@ -6,12 +6,13 @@
 import math
 import os
 import re
+import sqlite3
 import sys
 from contextlib import closing
 from datetime import date
 from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
 from pathlib import Path
-from urllib.parse import parse_qs, urlsplit
+from urllib.parse import parse_qs, quote, urlsplit
 
 from . import service, sources
 
@@ -102,8 +103,19 @@
                 roster = str(selected) if selected is not None else None
                 if roster is not None and not re.fullmatch(ROSTER, roster):
                     raise ValueError("Invalid rosterId")
+                retention_days = request.get("retentionDays")
+                if retention_days is not None:
+                    if (isinstance(retention_days, bool)
+                            or not isinstance(retention_days, (int, float))
+                            or not math.isfinite(retention_days)
+                            or retention_days < 0):
+                        raise ValueError("retentionDays must be a non-negative finite number")
+                from . import retention
+                retention_days = retention.resolve_retention_days(retention_days)
                 with closing(service.connect(db_path)) as db:
-                    return self.reply(service.refresh(db, match[1], username, roster=roster))
+                    return self.reply(service.refresh(
+                        db, match[1], username, roster=roster,
+                        retention_days=retention_days))
             if path == "/api/health":
                 return self.reply({"status": "ok", "schemaVersion": 1})
             if path == "/api/v1/openapi.json":
@@ -185,6 +197,18 @@
     refresh.add_argument("--offline", action="store_true")
     refresh.add_argument("--archive-dir", type=Path, help="Local fantasy-{table}-{season}.parquet files")
     refresh.add_argument("--injury-report", type=Path)
+    refresh.add_argument("--retention-days", type=float,
+                         help="Opt-in scorecard draw retention window in days after tipoff; "
+                              "default off (env FANTASY_PROJECTIONS_SCORECARD_RETENTION_DAYS)")
+    maintenance = sub.add_parser(
+        "maintenance", help="Expire old scorecard full draws (opt-in; pruning is off by default)")
+    maintenance.add_argument("--league", required=True)
+    maintenance.add_argument("--roster")
+    maintenance.add_argument("--retention-days", type=float,
+                             help="Explicit review window in days after tipoff "
+                                  "(else FANTASY_PROJECTIONS_SCORECARD_RETENTION_DAYS)")
+    maintenance.add_argument("--dry-run", action="store_true",
+                             help="Report what would expire without modifying the database")
     discover = sub.add_parser("leagues", help="Find NBA leagues by Sleeper username")
     discover.add_argument("--username", required=True)
     discover.add_argument("--season", default=str(service.utc().year))
@@ -257,53 +281,79 @@
     else:
         if not re.fullmatch(LEAGUE, options.league):
             raise ValueError("Invalid league ID")
-        with closing(service.connect(options.db)) as db:
-            if options.action == "refresh":
-                result = service.refresh(db, options.league, options.username, offline=options.offline,
-                                         archive_dir=options.archive_dir, pdf=options.injury_report,
-                                         roster=options.roster)
-            elif options.action == "backtest":
-                from .backtest import run
-                value = service.snapshot(db, options.league)
-                ids = options.player or [p["playerId"] for p in value["roster"] if p["playerId"]]
-                if not 0 <= options.lead_days <= 14:
-                    raise ValueError("lead-days must be from 0 to 14")
-                result = run(db, value, ids, limit=limit_n(options.games), lead_days=options.lead_days)
-            elif options.action == "evaluate":
-                from .evaluation import evaluate
-                if not math.isfinite(options.threshold):
-                    raise ValueError("threshold must be a finite number")
-                result = evaluate(db, options.league, options.roster,
-                                  lead_hours(options.minimum_lead_hours), options.threshold)
-            elif options.action == "scorecard":
-                from .scorecard import scorecard
-                start, end = date_range(options.start, options.end)
-                result = scorecard(
-                    db, options.league, roster=options.roster, start=start, end=end,
-                    model=options.model_version, scoring=options.scoring_version,
-                    min_lead_hours=(lead_hours(options.minimum_lead_hours)
-                                    if options.minimum_lead_hours is not None else None))
+        if options.action == "maintenance":
+            from . import retention
+            days = retention.resolve_retention_days(options.retention_days)
+            if days is None:
+                raise ValueError(
+                    "maintenance requires --retention-days N or "
+                    f"{retention.ENV_RETENTION_DAYS}; pruning is off by default")
+            if not options.db.exists():
+                raise LookupError(f"Database does not exist: {options.db}")
+            if options.dry_run:
+                uri = "file:" + quote(str(options.db.resolve())) + "?mode=ro"
+                with closing(sqlite3.connect(uri, uri=True)) as db:
+                    result = retention.run_maintenance(
+                        db, retention_days=days, dry_run=True,
+                        league=options.league, roster=options.roster)
             else:
-                value = service.snapshot(db, options.league, options.roster, options.as_of)
-                if options.action == "player-history":
-                    if not options.player:
-                        raise ValueError("NBA player ID required")
-                    result = service.player_history(db, value, options.player, limit_n(options.last_n), options.window)
+                with closing(service.connect(options.db)) as db:
+                    result = retention.run_maintenance(
+                        db, retention_days=days, dry_run=False,
+                        league=options.league, roster=options.roster)
+                    db.commit()
+        else:
+            refresh_retention_days = None
+            if options.action == "refresh":
+                from . import retention
+                refresh_retention_days = retention.resolve_retention_days(options.retention_days)
+            with closing(service.connect(options.db)) as db:
+                if options.action == "refresh":
+                    result = service.refresh(db, options.league, options.username, offline=options.offline,
+                                             archive_dir=options.archive_dir, pdf=options.injury_report,
+                                             roster=options.roster, retention_days=refresh_retention_days)
+                elif options.action == "backtest":
+                    from .backtest import run
+                    value = service.snapshot(db, options.league)
+                    ids = options.player or [p["playerId"] for p in value["roster"] if p["playerId"]]
+                    if not 0 <= options.lead_days <= 14:
+                        raise ValueError("lead-days must be from 0 to 14")
+                    result = run(db, value, ids, limit=limit_n(options.games), lead_days=options.lead_days)
+                elif options.action == "evaluate":
+                    from .evaluation import evaluate
+                    if not math.isfinite(options.threshold):
+                        raise ValueError("threshold must be a finite number")
+                    result = evaluate(db, options.league, options.roster,
+                                      lead_hours(options.minimum_lead_hours), options.threshold)
+                elif options.action == "scorecard":
+                    from .scorecard import scorecard
+                    start, end = date_range(options.start, options.end)
+                    result = scorecard(
+                        db, options.league, roster=options.roster, start=start, end=end,
+                        model=options.model_version, scoring=options.scoring_version,
+                        min_lead_hours=(lead_hours(options.minimum_lead_hours)
+                                        if options.minimum_lead_hours is not None else None))
                 else:
-                    keys = {"scoreToBeat": options.score_to_beat, "week": options.week, "from": options.start,
-                            "to": options.end, "gameIds": options.game_ids}
-                    params = read_options({k: [v] for k, v in keys.items() if v is not None})
-                    include_form = options.action == "player-lookup"
-                    if options.action == "projections":
-                        result = service.roster_view(value, **params)
-                    elif options.player:
-                        result = {**service.public_meta(value), **service.player_view(
-                            value, options.player, include_form=include_form, **params)}
+                    value = service.snapshot(db, options.league, options.roster, options.as_of)
+                    if options.action == "player-history":
+                        if not options.player:
+                            raise ValueError("NBA player ID required")
+                        result = service.player_history(db, value, options.player, limit_n(options.last_n), options.window)
                     else:
-                        matches = service.search(value, options.name or "")
-                        result = ({"matches": matches} if len(matches) != 1 else {
-                            **service.public_meta(value), **service.player_view(
-                                value, matches[0]["id"], include_form=include_form, **params)})
+                        keys = {"scoreToBeat": options.score_to_beat, "week": options.week, "from": options.start,
+                                "to": options.end, "gameIds": options.game_ids}
+                        params = read_options({k: [v] for k, v in keys.items() if v is not None})
+                        include_form = options.action == "player-lookup"
+                        if options.action == "projections":
+                            result = service.roster_view(value, **params)
+                        elif options.player:
+                            result = {**service.public_meta(value), **service.player_view(
+                                value, options.player, include_form=include_form, **params)}
+                        else:
+                            matches = service.search(value, options.name or "")
+                            result = ({"matches": matches} if len(matches) != 1 else {
+                                **service.public_meta(value), **service.player_view(
+                                    value, matches[0]["id"], include_form=include_form, **params)})
     print(json.dumps(result, ensure_ascii=False, allow_nan=False))
```

### `fantasy_projections/openapi.json`

```diff
--- /tmp/fantasy-projections-merge-20261217-142814/baseline/fantasy_projections/openapi.json	2026-12-17 22:08:32.289133351 +0800
+++ /home/aether/Documents/fantasy/fantasy-projections-track-7-20261217-142814/fantasy_projections/openapi.json	2026-12-19 21:31:30.923812027 +0800
@@ -391,6 +391,7 @@
     "/api/v1/leagues/{leagueId}/refresh": {
       "post": {
         "operationId": "refreshRosterProjections",
+        "description": "Publish a new forecast revision. Scorecard full-draw pruning is off by default; optional retentionDays (or FANTASY_PROJECTIONS_SCORECARD_RETENTION_DAYS) opts in to expiring draws older than the review window after tipoff while preserving compact metadata, pending inputs/decisions and threshold evidence.",
         "parameters": [
           {
             "name": "leagueId",
@@ -418,6 +419,11 @@
                   },
                   "rosterId": {
                     "type": "string"
+                  },
+                  "retentionDays": {
+                    "type": "number",
+                    "minimum": 0,
+                    "description": "Optional opt-in scorecard full-draw review window in days after tipoff for this refresh. Omitted uses FANTASY_PROJECTIONS_SCORECARD_RETENTION_DAYS if set, otherwise pruning stays off. The response includes a retention summary when enabled."
                   }
                 }
               }
@@ -426,7 +432,7 @@
         },
         "responses": {
           "200": {
-            "description": "Published roster forecast",
+            "description": "Published roster forecast; includes a retention summary when opt-in pruning ran",
             "content": {
               "application/json": {
                 "schema": {
@@ -484,7 +490,7 @@
         ],
         "responses": {
           "200": {
-            "description": "Accuracy of saved pre-tip forecasts against verified played games, including strict beat scoring, interval coverage/width, reliability and lead-time buckets",
+            "description": "Accuracy of saved pre-tip forecasts against verified played games, including strict beat scoring, interval coverage/width, reliability and lead-time buckets. Reports expiredDraws, expiredDrawByModel, expiredDrawModels, drawsComplete and customThreshold.status FORECAST_REVISION_EXPIRED with null customThreshold/threshold Brier (evaluable per-model values in customThreshold.brierByModel) when persisted draws have expired.",
             "content": {
               "application/json": {
                 "schema": {
@@ -505,7 +511,7 @@
     "/api/v1/leagues/{leagueId}/scorecard": {
       "get": {
         "operationId": "getLockInScorecard",
-        "description": "Persistent prospective scorecard built from finalized forecasts; survives forecast snapshot expiry",
+        "description": "Persistent prospective scorecard built from finalized forecasts; survives forecast snapshot expiry. Reports expiredDrawInputs and drawsComplete after opt-in draw-retention maintenance.",
         "parameters": [
           {
             "name": "leagueId",
```

### `fantasy_projections/scorecard.py`

```diff
--- /tmp/fantasy-projections-merge-20261217-142814/baseline/fantasy_projections/scorecard.py	2026-12-17 22:26:34.716309955 +0800
+++ /home/aether/Documents/fantasy/fantasy-projections-track-7-20261217-142814/fantasy_projections/scorecard.py	2026-12-19 21:09:25.932155364 +0800
@@ -14,6 +14,7 @@
 from itertools import product
 import hashlib
 import json
+import sqlite3
 
 import numpy as np
 
@@ -140,7 +141,10 @@
     columns = ("league", "roster", "player", "game", "date", "week", "scoring_version",
                "model_version", "forecast_id", "issued_at", "tipoff", "lead_hours",
                "forecast_basis", "scoring_weights", "quantiles", "draws")
-    query = "SELECT " + ",".join(columns) + " FROM scorecard_inputs WHERE league=?"
+    available = {row[1] for row in db.execute("PRAGMA table_info(scorecard_inputs)")}
+    expired_column = "draws_expired_at" if "draws_expired_at" in available else None
+    select_columns = (*columns, expired_column) if expired_column else columns
+    query = "SELECT " + ",".join(select_columns) + " FROM scorecard_inputs WHERE league=?"
     args = [league]
     if roster is not None:
         query += " AND roster=?"
@@ -148,7 +152,8 @@
     query += " ORDER BY issued_at DESC"
     revisions = []
     for values in db.execute(query, args):
-        row = dict(zip(columns, values))
+        row = dict(zip(select_columns, values))
+        expired_at = row.get("draws_expired_at") if expired_column else None
         try:
             draws = unpack(row["draws"])
         except (TypeError, ValueError, EOFError):
@@ -161,6 +166,8 @@
             "forecastId": row["forecast_id"], "issuedAt": row["issued_at"],
             "tipoff": row["tipoff"], "leadHours": float(row["lead_hours"]),
             "forecastBasis": row["forecast_basis"], "draws": draws,
+            "drawsExpired": expired_column is not None and expired_at is not None,
+            "drawsExpiredAt": expired_at,
             "projectedFpts": None, "quantiles": json.loads(row["quantiles"]),
             "source": "input",
         })
@@ -213,7 +220,7 @@
     if revision.get("forecastBasis") == "official_status_zero":
         counts["statusZeroExcluded"] = counts.get("statusZeroExcluded", 0) + 1
         return None
-    if revision.get("forecastBasis") != "assumes_playing" or not revision.get("draws"):
+    if revision.get("forecastBasis") != "assumes_playing":
         return None
     final = db.execute("SELECT body FROM appearances WHERE game=? AND player=?",
                        (revision["game"], str(revision["player"]))).fetchone()
@@ -224,6 +231,13 @@
     if actual.get("min", 0) <= 0:
         counts["nonAppearancesExcluded"] = counts.get("nonAppearancesExcluded", 0) + 1
         return None
+    if not revision.get("draws"):
+        if counts is not None:
+            counts["expiredDraws"] = counts.get("expiredDraws", 0) + 1
+            groups = counts.setdefault("expiredDrawByGroup", {})
+            key = (revision["scoringVersion"], revision["modelVersion"])
+            groups[key] = groups.get(key, 0) + 1
+        return None
     draws = np.sort(np.asarray(revision["draws"], dtype=float))
     if not len(draws):
         return None
@@ -260,7 +274,8 @@
     """
     revisions = _all_revisions(db, league, roster)
     selected = _select_latest_revision_map(revisions, min_lead_hours)
-    counts = {"unmatchedFinals": 0, "statusZeroExcluded": 0, "nonAppearancesExcluded": 0}
+    counts = {"unmatchedFinals": 0, "statusZeroExcluded": 0, "nonAppearancesExcluded": 0,
+              "expiredDraws": 0, "expiredDrawByGroup": {}}
     candidates = []
     eligible_keys = set()
     for key, revision in selected.items():
@@ -328,7 +343,11 @@
               date=excluded.date, week=excluded.week, forecast_id=excluded.forecast_id,
               tipoff=excluded.tipoff, lead_hours=excluded.lead_hours,
               forecast_basis=excluded.forecast_basis, scoring_weights=excluded.scoring_weights,
-              quantiles=excluded.quantiles, draws=excluded.draws, recorded_at=excluded.recorded_at""",
+              quantiles=CASE WHEN scorecard_inputs.draws_expired_at IS NOT NULL
+                             THEN scorecard_inputs.quantiles ELSE excluded.quantiles END,
+              draws=CASE WHEN scorecard_inputs.draws_expired_at IS NOT NULL
+                         THEN scorecard_inputs.draws ELSE excluded.draws END,
+              recorded_at=excluded.recorded_at""",
                    (league, revision["roster"], revision["player"], revision["game"],
                     revision.get("date"), revision.get("week"), revision["scoringVersion"],
                     revision["modelVersion"], revision.get("forecastId"), revision["issuedAt"],
@@ -574,6 +593,8 @@
     after the source snapshots have expired. Threshold grids are frozen at the
     earliest pre-tip forecast origin for each scoring version.
     """
+    from .retention import ensure_schema
+    ensure_schema(db)
     _persist_snapshot_inputs(db, league, roster=roster, now=now)
     inputs = _input_revisions(db, league, roster)
     stamp = (now or utc()).isoformat()
@@ -1061,5 +1082,30 @@
         db, league, roster=roster, start=start, end=end, model=model, scoring=scoring,
         min_lead_hours=min_lead_hours)
     threshold_meta = _threshold_metadata(db, league, scoring=scoring)
-    return summarise(league, records, threshold_meta, min_lead_hours=min_lead_hours,
-                     revision_records=matching_records)
+    result = summarise(league, records, threshold_meta, min_lead_hours=min_lead_hours,
+                       revision_records=matching_records)
+    query = "SELECT COUNT(*) FROM scorecard_inputs WHERE league=? AND draws_expired_at IS NOT NULL"
+    args = [league]
+    if roster is not None:
+        query += " AND roster=?"
+        args.append(str(roster))
+    if start is not None:
+        query += " AND date>=?"
+        args.append(start)
+    if end is not None:
+        query += " AND date<=?"
+        args.append(end)
+    if model is not None:
+        query += " AND model_version=?"
+        args.append(model)
+    if scoring is not None:
+        query += " AND scoring_version=?"
+        args.append(scoring)
+    try:
+        result["expiredDrawInputs"] = db.execute(query, args).fetchone()[0]
+    except sqlite3.Error:
+        result["expiredDrawInputs"] = 0
+    result["drawsComplete"] = result["expiredDrawInputs"] == 0
+    result["drawsStatus"] = ("available" if result["drawsComplete"]
+                             else "partial_draws_expired")
+    return result
```

### `fantasy_projections/evaluation.py`

```diff
--- /tmp/fantasy-projections-merge-20261217-142814/baseline/fantasy_projections/evaluation.py	2026-12-17 21:58:34.609554747 +0800
+++ /home/aether/Documents/fantasy/fantasy-projections-track-7-20261217-142814/fantasy_projections/evaluation.py	2026-12-19 21:09:25.932348728 +0800
@@ -68,21 +68,31 @@
                 _evaluation_row(candidate, thresholds))
 
     models = []
+    expired_groups = counts.get("expiredDrawByGroup", {})
     for (scoring_version, model_version), rows in sorted(rows_by_group.items()):
         thresholds = thresholds_by_scoring[scoring_version]
         metrics = _metrics(rows, thresholds)
         reference_index = thresholds.index(requested)
         seed = int(hashlib.sha256(
             f"evaluate:{league}:{model_version}:{scoring_version}".encode()).hexdigest()[:8], 16)
+        expired_group = expired_groups.get((scoring_version, model_version), 0)
+        threshold_available = expired_group == 0
         models.append({
             "modelVersion": model_version,
             "scoringVersion": scoring_version,
             "playedGames": metrics["playedGames"],
+            "metricsStatus": ("available" if threshold_available
+                              else "partial_draws_expired"),
+            "drawsComplete": threshold_available,
+            "expiredDrawRevisions": expired_group,
             "crps": metrics["crps"],
             "medianMae": metrics["medianMae"],
             "iqrCoverage": metrics["intervals"]["50"]["observedCoverage"],
             "iqrMeanWidth": metrics["intervals"]["50"]["meanWidth"],
-            "thresholdBrier": metrics["beatOdds"][reference_index]["brier"],
+            "thresholdBrier": (metrics["beatOdds"][reference_index]["brier"]
+                               if threshold_available else None),
+            "thresholdBrierStatus": ("available" if threshold_available
+                                     else "FORECAST_REVISION_EXPIRED"),
             "meanLeadHours": round(sum(row["leadHours"] for row in rows) / len(rows), 3),
             "intervals": metrics["intervals"],
             "beatOdds": metrics["beatOdds"],
@@ -135,6 +145,14 @@
             "excludedForLeadMismatch": excluded,
             "models": matched_models,
         })
+    expired_total = counts.get("expiredDraws", 0)
+    expired_by_model = {}
+    for (scoring_version, model_version), count in sorted(expired_groups.items()):
+        expired_by_model[model_version] = expired_by_model.get(model_version, 0) + count
+    threshold_available = expired_total == 0
+    brier_by_model = {item["modelVersion"]: item["thresholdBrier"]
+                      for item in models
+                      if item["drawsComplete"] and item["thresholdBrier"] is not None}
     return {
         "leagueId": league,
         "rosterId": roster,
@@ -150,6 +168,27 @@
         "unmatchedFinals": counts["unmatchedFinals"],
         "statusZeroExcluded": counts["statusZeroExcluded"],
         "nonAppearancesExcluded": counts["nonAppearancesExcluded"],
+        "expiredDraws": expired_total,
+        "expiredDrawByModel": expired_by_model,
+        "expiredDrawModels": sorted(expired_by_model),
+        "drawsComplete": threshold_available,
+        "metricsStatus": ("available" if threshold_available
+                          else "partial_draws_expired"),
+        "customThreshold": {
+            "scoreToBeat": requested,
+            "status": "available" if threshold_available else "FORECAST_REVISION_EXPIRED",
+            "evaluable": threshold_available,
+            "brier": (brier_by_model.get(models[0]["modelVersion"])
+                      if threshold_available and len(models) == 1 else None),
+            "brierByModel": brier_by_model,
+            "expiredDrawRevisions": expired_total,
+            "expiredDrawByModel": expired_by_model,
+            "message": ("Requested threshold evaluated from retained forecast draws."
+                        if threshold_available else
+                        ("Forecast draws have expired for persisted revisions, so the "
+                         "requested threshold cannot be evaluated from draws; retained "
+                         "fixed-threshold scorecard records remain readable via scorecard.")),
+        },
         "models": models,
         "matchedComparisons": matched,
     }
```

New module `fantasy_projections/retention.py` is delivered in full in the track copy; docs (`README.md`, `usage.md`) and tests (`fantasy_projections/test_projections.py`) changes are in the track copy as described in section 1 and are not duplicated here.
