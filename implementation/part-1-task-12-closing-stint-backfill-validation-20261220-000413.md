# Part I Task 12 — Backfill and validate reconciled closing-stint data

- **Track:** `/home/aether/Documents/fantasy/fantasy-projections-track-p1-t12-20261219-173500`
- **Date (UTC):** `2026-12-20T00:04:13+00:00`
- **Versions:** closing model `closing-scenario-2`; closing feature version `closing-features-3`; published model `quarter-role-closing-6` (unchanged); role form `role-form-1.2.0`; HMM `role-hmm-4`
- **Source:** `billmill-nba-archive:game_events+game_rotations+player_game_logs`
- **Status:** Implementation, fresh-database backfill, official-gamebook sample validation, requested-refresh validation, replay, and release-gate decision completed. **No promotion**: the closing candidate failed the paired release gate. **Open handoff/blocker:** the Task 5 shared production-equivalent replay harness is not present in this track; replay evidence below comes from the legacy `role_validation.py` path augmented with strict per-origin fitting and an explicit gate, and is labelled accordingly. No plan or completion marker was edited.

## 1. Outcome

- Rebuilt closing extraction and validation so only box-reconciled event streams and box-reconciled rotation stints produce usable closing features; every rejected or incomplete game/player is retained as compact versioned evidence with a reason.
- Added `closing_evidence` storage, version/coverage metadata, reimport eligibility, idempotent evidence upserts, and read-only `closing-audit` CLI/HTTP diagnostics.
- On a fresh disposable copy of the track database, backfilled seasons 2026 and 2027 from the public archive through the requested cutoff `2026-12-17T12:00:00+00:00`:
  - `42,886` appearances, `35,386` played, **`35,228` usable closing appearances (`99.55%` of played; `82.14%` of all rows)**, all at `closing-features-3` / `closing-scenario-2`, with `0` stale or unreconciled closing rows.
  - `1,625` compact per-game evidence rows: `1,619` reconciled games and `6` rejected games (all in season 2027), `0` incomplete games.
  - `1,619` games carry reconciled closing features (`665` close, `954` lopsided, `69` overtime games; `11,601` reconciled zero-closing-minute player rows).
- Official NBA gamebook sample (6 games, including 2 overtime games and Jamal Murray's high-scoring Q4 games): `0` Q4 box-score mismatches and matching closing-window shot counts in every reconciled game; closing-minute checks matched everywhere except two players in `0022500001`, where an independent PBP parse is affected by a truncated PDF substitution line (`04:55 SUB` without player names) while the archive/DB features agree with official Q4 box minutes and the remaining PBP. Not an extractor failure.
- Requested refresh on the fresh copy produced a snapshot at `2026-12-17T12:00:00+00:00` (`dataThrough=2026-12-16`) where **2,505 of 2,655 forecast rows** expose `closingScenarios` with `available=true` and `appliedToProjection=true`, `structuredDrawShare=1.0`, `probabilityClose` present, and `closingUsage` present; the other `150` rows (`28` players) have `closingScenarios=null` and `CLOSING_HISTORY_UNAVAILABLE` because their profiles do not meet closing-scenario donor minimums. Closing model cache `closing_model:closing-scenario-2` was fitted on `1,540` games (`trainingCloseRate=0.40909`, coefficients `[-0.151931, -0.2636, 0.015744]`).
- Paired replay on `2026-12-01..2026-12-15` (`1,665` cases, `120` draws, strict threshold `FPTS > 22`, `85`-player late-usage cohort, Murray `n=5`): closing-only improved minutes MAE slightly and total strict-beat Brier slightly, but **worsened FPTS CRPS and upper-tail loss in the full block and cohort** (`ΔCRPS +0.00741` all, `+0.02800` cohort, `+0.10191` Murray). The paired strict-improvement release gate **failed** (`KEEP_DEFAULT_MODEL`); no default model/version change or promotion was made.

## 2. Files changed (all inside the track copy)

| File | Change |
|---|---|
| `fantasy_projections/closing.py` | `CLOSING_FEATURE_VERSION="closing-features-3"`, `CLOSING_SOURCE`, `is_usable_closing`, strict `validate_stints`, event/score/make/team/order/duplicate validation in `ClosingAccumulator`, box reconciliation, reconciled closing feature versioning, per-game compact evidence, coverage summary. |
| `fantasy_projections/sources.py` | `load_archive(..., return_evidence=True)` returns compact evidence; streams archive events/rotations through `ClosingAccumulator`; strict stints for closing with non-strict duration-only fallback to preserve reconciled quarter/box data; explicit rejection reasons for bad quarter/stint rows. |
| `fantasy_projections/service.py` | `closing_evidence` table and indexes; `_closing_archive_complete`; idempotent `_save_closing_evidence`; `_import_archive` writes versioned archive metadata/coverage and only skips complete historical partitions; `closing_audit` diagnostics; refresh uses version-scoped closing cache. |
| `fantasy_projections/model.py` | Closing rows require `closing.is_usable_closing`; fixed mixed closing/no-closing complete-row crash in `make_profile` usage similarity (non-closing donors neutral `1.0`); existing output fields/reason codes retained. |
| `fantasy_projections/short_game.py` | Reconciled closing-row counts use strict `closing.is_usable_closing`. |
| `fantasy_projections/role_validation.py` | Per-origin HMM and closing-model refits; version-safe closing row count; `RELEASE_GATE` / `release_gate(report)` embedded in replay output. |
| `fantasy_projections/__main__.py` | CLI `closing-audit [--feature-version]`; HTTP `GET /api/v1/leagues/{leagueId}/closing[?featureVersion=]`. |
| `fantasy_projections/openapi.json` | Documented `/api/v1/leagues/{leagueId}/closing`. |
| `fantasy_projections/test_form.py` | Expanded closing extractor/backfill tests and release-gate tests; audit forecast-application assertions; mixed no-closing donor regression. |
| `fantasy_projections/test_projections.py` | CLI/HTTP closing-audit diagnostics test. |

`plan/next-model-improvements.md`, completion markers, the production/track database `data/player-projections.sqlite3`, the main workspace, frozen baseline, and shared parent data were not modified.

## 3. Schemas, extractor, refresh and shared handoff

### 3.1 Compact storage and versions

`closing_evidence` (created in `service.connect`):

```sql
CREATE TABLE closing_evidence (
  game TEXT NOT NULL, feature_version TEXT NOT NULL, date TEXT, season INTEGER,
  status TEXT NOT NULL, reason TEXT, branch TEXT, available_from TEXT NOT NULL,
  observed_at TEXT NOT NULL, source TEXT NOT NULL, body BLOB NOT NULL,
  PRIMARY KEY(game, feature_version)
) WITHOUT ROWID;
CREATE INDEX closing_evidence_date ON closing_evidence(date);
CREATE INDEX closing_evidence_status ON closing_evidence(feature_version, status);
```

- The body stores compact per-game extraction evidence only: version/source/observedAt/availableFrom/units/window/closeMargin/definition, `status` (`reconciled`/`rejected`/`incomplete`), primary `reason`, `gameReasons`, `rejectedPlayers` map, `rejectionReasons` counts, event/period/overtime summaries, window-start scores/margin/branch, closing player count, zero-minute player count, total closing minutes/FGA/FTA/PTS. Raw play-by-play and rotation rows are never stored in SQLite.
- Appearance rows carry a compact `closing` feature with `version`, `featureVersion`, window, `homeScoreAtWindowStart`, `awayScoreAtWindowStart`, `marginAtWindowStart`, `close`, `branch`, `overtime`, `overtimePeriods`, `periods`, `minutes`, `fga`, `fta`, `fg2a`, `fg3a`, `fg2m`, `fg3m`, `ftm`, `pts`, `reconciled`.
- Archive input metadata `archive:<season>` now includes `closingRows`, `closingVersion`, `closingFeatureVersion`, `closingSource`, `closingCoverage`, `teamRows`, `through`, in addition to existing row counts. `closingCoverage` includes `games`, `reconciledGames`, `incompleteGames`, `rejectedGames`, `complete`, `closingRows`, `zeroMinuteRows`, `rejectedPlayers`, `closeGames`, `lopsidedGames`, `overtimeGames`, `overtimePeriods` (by number of overtime periods), `rejectionReasons`, `gameReasons`, `statusCounts`, `observedAt`, `dateRange`, `window`, `closeMargin`, `units`, `availableFrom`.
- `closing.is_usable_closing()` requires `reconciled=True` **and** `featureVersion == "closing-features-3"`. Legacy rows without a version or with an older version are ignored by model/diagnostics as stale and remain eligible for reimport.

### 3.2 Extractor and validation rules

- **Window:** fixed final 5:00 of Q4, elapsed seconds `[2580, 2880]`, `CLOSE_MARGIN=8`; branch is decided only by the score at window start (`|margin| <= 8` close, else lopsided). Final margin and actual overtime never enter the forecast-side branch label.
- **Score reconstruction:** `ClosingAccumulator` orders/validates events and tracks running score; the score at window start is the last score from period 1–3 or Q4 with `clock < 2580`. A Q4 period marker stamped exactly at `2580` supplies the boundary score; Q4 shots/free throws at exactly `2580` do **not** alter the start score but **are** counted in the closing window. Events at `2880` are included at the window end.
- **Overtime:** periods >4 are collected separately as `overtimePeriods` (explicit multi-OT list); overtime shots never enter Q4 closing counts; overtime exposure is handled as a separate branch/exposure pool.
- **Event validation reasons:** `missing_events`, `invalid_period`, `missing_event_time`, `invalid_event_time`, `event_time_out_of_bounds`, `duplicate_events` (by action ID, fingerprint fallback only when action ID absent), `out_of_order_events`, `missing_score`, `invalid_score`, `score_decreased`, `score_both_sides`, `score_change_without_make`, `score_delta_mismatch`, `made_without_score_change`, `made_points_mismatch`, `points_mismatch`, `make_result_mismatch`, `invalid_shot_value`, `invalid_action_number`, `missing_player_on_shot`, `event_team_mismatch`, `event_not_box_reconciled`, `missing_period_4`, `missing_window_start_score`. Game-level reasons also cover full-game box reconciliation: `missing_box_rows`, `invalid_box_points`, `box_team_mismatch`, `event_box_score_mismatch`, `event_player_mismatch`, `event_period_mismatch`.
- **Stint validation:** `validate_stints(intervals, expected_minutes, tolerance=2.0, require_reconciled=True)` accepts 2-tuples or 3-tuples `(start, end, matches_box_score)`; rejects `missing_rotation_stints`, `invalid_stint`, `rotation_not_box_reconciled`, `missing_stint_bounds`, `invalid_stint_bounds`, `overlapping_stints`, `invalid_box_minutes`, `stint_duration_mismatch` (2 s tolerance vs box minutes). Adjacent stints at 2580 or 2880 are valid. Closing features always require strict validation.
- **Quarter preservation:** if strict closing-stint validation fails, `sources.load_archive` retries structurally valid, box-duration-matching stints with `require_reconciled=False` to derive reconciled quarter/box period blocks. Closing features attach only from strict stints after `reconcile_box`; therefore a closing-only failure does not discard valid quarter/box rows.
- **Closing-vs-Q4 checks:** `missing_quarter`, `invalid_quarter`, `quarter_shot_mismatch`, `closing_minutes_exceed_q4`, `closing_attempts_exceed_q4`, `closing_makes_exceed_q4`, `inconsistent_closing_shots`, `inconsistent_closing_points`.
- **Status semantics:** only missing event/period-4/window-start-score coverage is `incomplete` (`missing_events`, `missing_period_4`, `missing_window_start_score`); event/row rejections are `rejected`; a complete game with zero-minute players produces reconciled `minutes=0` features and increments `zeroMinutePlayers`/`zeroMinuteClosingRows`, distinct from absent coverage. `complete` in `closingCoverage` means zero `incomplete` games; diagnosed rejected games are terminal and counted separately.
- **Temporary raw files:** `sources.archive_files(season, None)` downloads each needed Parquet table into a `TemporaryDirectory(prefix="fantasy-nba-")` context that is removed after import; local `--archive-dir` is only read. `load_archive` streams batches and retains only compact normalized rows/evidence.

### 3.3 Import, reimport eligibility and corrections

- `_closing_archive_complete(imported)` requires current `closingFeatureVersion` (`closing-features-3`) and `closingVersion` (`closing-scenario-2`), a positive integer `closingRows`, matching coverage feature version, nonzero `reconciledGames`, and `incompleteGames == 0`.
- `_import_archive` skips a historical season as `saved` only when `archive_dir is None`, it is not the current season, and `teamRows`, `periodCountRows`, and `_closing_archive_complete` all pass. Partitions with **omitted or zero `closingRows`, stale feature versions, missing coverage, or incomplete games are reimported**. When `archive_dir` is supplied, all requested seasons are re-read; this is the normal requested-refresh catch-up path.
- `_save_closing_evidence` upserts by `(game, feature_version)` and preserves `observedAt`/`availableFrom` when the evidence body is unchanged; changed evidence gets the new refresh timestamp. `_save_appearances` keeps the revision chain so a later archive correction creates a new appearance revision rather than rewriting history.
- `_import_archive` tolerates legacy 3-tuple `load_archive` callers (falls back if `return_evidence` raises `TypeError`), while the current extractor returns the 4-tuple `(rows, reports, team_rows, closing_evidence)`.

### 3.4 Refresh, model and forecast integration

- The requested refresh path `service.refresh(...)` calls `_import_archive` for seasons `(current-1, current)` using the requested cutoff `now`, then fits/reuses `closing_model:closing-scenario-2` keyed by `through=form_cutoff` and `dataSignature=fit_signature` (appearance + team-game body hash). The stale key `closing_model:closing-scenario-1` is not read by the current model.
- Forecast output `closingScenarios` reports `version`, `available`, `appliedToProjection`, `structuredDrawShare`, `applicationScope`, `probabilityClose`, `probabilityLopsided`, donor counts, overtime probabilities, rule, and `closingUsage` (definition, attempt definition, 21-day half-life, 12-minute prior, overall/close/lopsided rates, game counts, elapsed-calendar-day clock).
- **All-empirical draw blend invariance:** `structuredDrawShare = 1 - historicalWeight`; closing scenarios are applied only when `structuredDrawShare > 0`. With `historicalWeight=1.0`, `structuredDrawShare=0.0`, `appliedToProjection=false`, reason `CLOSING_EMPIRICAL_BLEND_ONLY`, and projected FPTS/minutes are unchanged by closing input. Covered by `test_closing_scenarios_update_sampled_minutes_and_respect_blend_scope`.
- **Gate position:** the closing probability/scenario mechanism was already the implemented experiment from Task 2; Task 12 did not promote it, bump the model version, or change default configuration. The new gate function records a failed release-gate decision and leaves the default model unchanged.

### 3.5 Diagnostics

`service.closing_audit(db, feature_version=...)` is read-only and returns:

- top-level `featureVersion`, `closingVersion`, `source`, `window`, `closeMargin`, `units`;
- `archives[]` per `archive:<season>` with row/quarter/closing counts, versions, `closingCoverage`, `closingArchiveComplete`;
- `evidence` counts: rows, `statusCounts`, primary `reasonCounts`, `branchCounts`, `gameReasonCounts`, `rejectionReasons`, `rejectedPlayers`, `overtimeGames`, `zeroMinutePlayers`, `dateRange`;
- `appearances`: total/played/closingRows/closingGames/staleClosingRows/unreconciledClosingRows/closeRows/lopsidedRows/overtimeRows/zeroMinuteClosingRows/`closingByVersion`;
- `model`: cached current-version fit;
- `forecastApplication` from the latest snapshot per `(league, roster)`: snapshots, forecastRows, closingOutputRows, noClosingOutputRows, modelAvailableRows, closingUnavailableRows, appliedRows, notAppliedRows, probabilityCloseRows, usageEstimateRows, `structuredDrawShare` distribution, `closingReasonCodes` distribution.

Exposed via `python3 -m fantasy_projections --db <db> closing-audit [--feature-version V]` and `GET /api/v1/leagues/{leagueId}/closing[?featureVersion=V]`; documented in `openapi.json`.

### 3.6 Shared handoff contract

- Bump `CLOSING_FEATURE_VERSION` whenever extraction/validation semantics change; old appearance features stop being usable immediately (via `is_usable_closing`) and old archive partitions fail `_closing_archive_complete`, so the next requested refresh reimports them. Bump `CLOSING_VERSION` when the probability/usage model changes; closing model cache and evidence PK are versioned separately so both can coexist during transitions.
- `load_archive(..., return_evidence=True)` is the integration point for any future archive/replay importer; evidence rows are already normalized/versioned and safe to upsert.
- Task 5 (or any future shared replay/origin builder) should consume: `closing_audit` coverage/evidence, `closing.is_usable_closing`, `closing.fit_close_model`, `closing.pregame_close_probability`, and `role_validation.release_gate` rather than re-deriving labels. `_import_archive`'s metadata completeness contract (`_closing_archive_complete`) must remain satisfied for partition skip/reimport correctness.

## 4. Fresh-database backfill validation

All validation used a disposable copy; the track DB was never opened for writes. Track DB snapshot at session baseline and at completion is identical: size `77,156,352` bytes, mtime `2026-12-19T21:06:52.871252+00:00`, SHA-256 `55f302074b28e62a9f06b8d3569b9cef4e8494ce66ad1f5c125fbcfb31b6c7fd`.

### 4.1 Before vs after requested refresh

| Metric | Track DB (before, copied for read-only audit) | Fresh disposable DB after refresh |
|---|---:|---:|
| `archive:2026` rows / quarter / closing | `32,167` / `26,648` / missing (`None`) | `32,167` / `26,648` / `26,648` |
| `archive:2027` rows / quarter / closing | `10,379` / `8,278` / missing (`None`) | `10,719` / `8,691` / `8,580` |
| Archive metadata `closingFeatureVersion` | absent | `closing-features-3` both seasons |
| `closingArchiveComplete` | `false`, `false` | `true`, `true` |
| Appearances total / played / closing rows | `42,546` / `35,084` / `0` | `42,886` / `35,386` / `35,228` |
| Games with reconciled closing features | `0` | `1,619` |
| Closing evidence rows | `0` | `1,625` (`1,619` reconciled, `6` rejected) |
| Latest snapshot | `2026-12-17T10:27:02+00:00`, dataThrough `2026-12-15`, model `quarter-role-closing-5` | `2026-12-17T12:00:00+00:00`, dataThrough `2026-12-16`, model `quarter-role-closing-6` |
| Snapshot count | `10` | `11` (one requested refresh appended) |
| Forecast rows with closing output / applied | `0` / `0` of `2,655` | `2,505` / `2,505` of `2,655`; `150` no-output rows |
| Closing reason codes | `CLOSING_HISTORY_UNAVAILABLE: 2655` | `CLOSING_SCENARIOS_APPLIED: 2505`, `CLOSING_HISTORY_UNAVAILABLE: 150` |

### 4.2 Coverage by season

| Season | Archive rows | Quarter rows | Closing rows | Games | Reconciled games | Rejected games | Incomplete games | Close / lopsided games | OT games (1-OT / 2-OT) | Zero-minute rows | Rejected players |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|---:|---:|
| 2026 (`2025-10-21..2026-04-12`) | 32,167 | 26,648 | 26,648 | 1,230 | 1,230 | 0 | 0 | 505 / 725 | 54 (46 / 8) | 8,810 | 1 |
| 2027 (`2026-10-20..2026-12-16`) | 10,719 | 8,691 | 8,580 | 395 | 389 | 6 | 0 | 160 / 229 | 15 (14 / 1) | 2,791 | 157 |
| **Total / all appearances** | **42,886** | **35,339** | **35,228** | **1,625 evidence games** | **1,619** | **6** | **0** | **665 / 954** | **69 (60 / 9)** | **11,601** | **158** |

Notes:

- Overall closing rows are `35,228 / 35,386` played (`99.55%`) and `35,228 / 42,886` all rows (`82.14%`); all are `closing-features-3`; `staleClosingRows=0`, `unreconciledClosingRows=0`.
- Appearance-level rows with usable closing: `closeRows=13,406`, `lopsidedRows=21,822`, `overtimeRows=1,394`, `zeroMinuteClosingRows=11,601`.
- Evidence-level branches: `close=665`, `lopsided=954`, `overtimeGames=69`; evidence date range `2025-10-21..2026-12-16`.
- `2026` has no rejected games, but one player row in reconciled game `0022500792` (`2026-02-19`) was rejected with `quarter_shot_totals_mismatch` (`rejectedPlayers: {"1631095": "quarter_shot_totals_mismatch"}`); the other players and the game remain reconciled (`closingRows` for the game excludes that player).
- `closingCoverage.complete=true` for both seasons because `incompleteGames=0`; rejected games are counted and exposed separately rather than treated as incomplete.

### 4.3 Rejected games by season/game

All six rejected games are in season 2027. Every one has `status=rejected`; closing rows are never fabricated, and reconciled quarter/box rows are preserved wherever non-strict box reconciliation is valid.

| Season | Date | Game | Primary reason | `gameReasons` | Rejected players (all) | Appearances / quarter rows preserved / closing rows |
|---|---|---|---|---|---:|---|
| 2027 | 2026-10-27 | `0022600129` | `event_not_box_reconciled` | `event_not_box_reconciled` | 28 (`rotation_not_box_reconciled:28`) | 29 / **28** / 0 |
| 2027 | 2026-10-28 | `0022600142` | `event_not_box_reconciled` | `event_not_box_reconciled` | 24 (`rotation_not_box_reconciled:24`) | 24 / **23** / 0 |
| 2027 | 2026-11-01 | `0022600155` | `event_not_box_reconciled` | `event_not_box_reconciled` | 20 (`rotation_not_box_reconciled:20`) | 25 / **20** / 0 |
| 2027 | 2026-11-18 | `0022600265` | `event_box_score_mismatch` | `event_box_score_mismatch`, `event_not_box_reconciled` | 21 (`rotation_not_box_reconciled:21`) | 24 / **0** / 0 |
| 2027 | 2026-11-28 | `0022600299` | `event_not_box_reconciled` | `event_not_box_reconciled` | 20 (`rotation_not_box_reconciled:20`) | 24 / **19** / 0 |
| 2027 | 2026-12-10 | `0022601219` | `event_not_box_reconciled` | `event_not_box_reconciled` | 21 (`rotation_not_box_reconciled:21`) | 24 / **21** / 0 |

Additional player-level rejections inside otherwise reconciled games (the affected player row has no closing feature; the game and other players remain reconciled):

| Season | Date | Game | Rejected player rows | Reason(s) |
|---|---|---|---:|---|
| 2026 | 2026-02-19 | `0022500792` | 1 | `quarter_shot_totals_mismatch` |
| 2027 | 2026-10-21 | `0022600091` | 1 | `quarter_shot_totals_mismatch` |
| 2027 | 2026-10-23 | `0022600009` | 12 | `stint_duration_mismatch` |
| 2027 | 2026-10-23 | `0022600103` | 1 | `quarter_shot_totals_mismatch` |
| 2027 | 2026-10-24 | `0022600109` | 1 | `quarter_shot_totals_mismatch` |
| 2027 | 2026-10-26 | `0022600121` | 2 | `quarter_shot_totals_mismatch` |
| 2027 | 2026-11-02 | `0022600168` | 1 | `quarter_shot_totals_mismatch` |
| 2027 | 2026-11-08 | `0022600200` | 1 | `quarter_shot_totals_mismatch` |
| 2027 | 2026-11-13 | `0022600038` | 2 | `quarter_shot_totals_mismatch` |
| 2027 | 2026-12-12 | `0022600347` | 2 | `quarter_shot_totals_mismatch` |

Together with the `134` rejected player rows in the six rejected games, these account for all `158` rejected player rows in evidence: `rejectionReasons = {"quarter_shot_totals_mismatch": 12, "rotation_not_box_reconciled": 134, "stint_duration_mismatch": 12}`. Evidence-level `gameReasonCounts = {"event_box_score_mismatch": 1, "event_not_box_reconciled": 6}`; primary `reasonCounts = {"event_box_score_mismatch": 1, "event_not_box_reconciled": 5}`.

`0022600265` is the only rejected game with no reconciled quarter rows: its events fail full-game box reconciliation (`event_box_score_mismatch`), and its rotation stints fail strict `rotation_not_box_reconciled`; retrying without the archive match flag fails `stint_duration_mismatch` for the rotated players against box minutes, so no quarter blocks can be preserved safely. For the other five rejected games, the Q4/quarter blocks remain reconciled and available for model history while closing fields are absent.

### 4.4 Requested refresh forecast diagnostics (fresh DB)

Command via `service.refresh(..., offline=True, archive_dir=<temporary archive dir>, now=2026-12-17T12:00:00+00:00)` on the fresh copy:

- Latest snapshot `issuedAt=2026-12-17T12:00:00+00:00`, `dataThrough=2026-12-16`, `modelVersion=quarter-role-closing-6`, `scoringVersion=37f110a6426b573b`, `state=partial` (offline saved sources), validation `calibrated=true`, `historicalWeight=0`, `matchupEnabled=false`, `method=shrunk_empirical_rank_pool`.
- Source status archive both seasons `ok` with full closing metadata; archive `observedAt/availableFrom = 2026-12-17T12:00:00+00:00`.
- Closing cache `closing_model:closing-scenario-2`: `through=2026-12-18` (exclusive next-day cutoff; includes dates through `2026-12-16`), `dataSignature=d58743fe7cde06453a2a6327`, fit `trainingGames=1540`, `trainingCloseRate=0.40909`, coefficients `[-0.151931, -0.2636, 0.015744]`, ridge `2.0`. The old `closing_model:closing-scenario-1` cache entry still exists in the copied DB but is not read or reported.
- Forecast rows `2,655` across `485` players: `457` players (`2,505` rows) have closing output; `28` players (`150` rows) have `closingScenarios=null` and `CLOSING_HISTORY_UNAVAILABLE`, reflecting profiles without complete quarter features and/or sufficient usable closing branch donors at this cutoff. Co-occurring reason codes on these 150 rows: `MATCHUP_CONTEXT_NOT_APPLIED: 150`, `FAST_ROLE_STATE_APPLIED: 150`, `DISCIPLINE_PARTIALLY_VERIFIED: 129`, `THIN_HISTORY: 103`, `QUARTER_FEATURES: 96`, `GAME_TOTALS_FALLBACK: 54` (codes are not mutually exclusive).
- For all `2,505` closing-output rows: `available=true`, `appliedToProjection=true`, `structuredDrawShare=1.0`, `probabilityClose` present (range `0.34597`–`0.45941`, mean `0.41570`), `closingUsage` present (`halfLifeDays=21.0`, `priorMinutes=12.0`, attempts `FGA + 0.44*FTA`). `closingReasonCodes = {"CLOSING_SCENARIOS_APPLIED": 2505, "CLOSING_HISTORY_UNAVAILABLE": 150}`.
- Murray (`1627750`) has `6` upcoming forecast rows (`2026-12-17..2026-12-27`), all `available=true`, `appliedToProjection=true`, with `probabilityClose` `0.44771, 0.42449, 0.41402, 0.42449, 0.41844, 0.43392`.

## 5. Official NBA gamebook comparison

Method: official NBA gamebook PDFs for six sampled games were converted to text with `pdftotext -layout`; Q4 box scores for both teams, Q4 starters, play-by-play clocks/subs/shots and overtime periods were parsed independently of the archive extractor and compared to fresh-DB `appearance.quarter[3]` and `appearance.closing`. Temporary gamebooks and comparison script were kept only under `/tmp/opencode/p1-t12-probe/` and deleted at cleanup. Parser fixes validated during the comparison: stripped-line parsing, both teams' Q4 starters, fractional `:SS.s` clocks, score/lead-column removal, Q4-only parsing, and independent left/right row chunks.

| Game | Season | Context | Q4 box rows / mismatches | Closing rows / mismatches | Window start / OT | Result |
|---|---|---|---|---:|---|---|
| `0022500001` | 2026 | 2-OT, close at start | 20 / 0 | 20 / 2* | 87–93 (margin 6), OT periods `[5,6]` | All Q4/OT box checks match. The independent PBP parser's closing minutes differ for two players because the PDF line at `04:55` is truncated to `SUB` with no player names (`unknownSubs=1`), so the parser misses Durant-for-Eason and reports Eason `4.9667` min and Durant `0.0` min. Archive/DB features are consistent with official Q4 box minutes and the remaining PBP: Durant Q4 and closing `4.9167` min = `04:55` (scores at 04:32); Eason Q4 `2.6917`≈`02:42` and closing `0.2083` min = 5 s (`05:00`→`04:55`) + 7.5 s (`:09.5`→`:02.0`). Not an extractor failure. |
| `0022501147` | 2026 | OT, lopsided at start | 18 / 0 | 18 / 0 | 107–118 (margin 11), OT `[5]` | Exact closing match. Murray Q4 11.88 min, 3/3 FG, 1/1 3P, 0/0 FT, 7 pts; closing 4.8833 min, 1 FGA, 2 pts — exact. |
| `0022600129` | 2027 | Rejected closing game | 28 / 0 | 0 / 0 | n/a (rejected) | 28 quarter rows preserved and match official Q4 box; closing correctly rejected (`event_not_box_reconciled` / rotation stints); no false closing feature emitted. |
| `0022600208` | 2027 | Close at start | 24 / 0 | 24 / 0 | 96–90 (margin 6), no OT | Exact. Murray Q4 6/10 FG, 1/2 3P, 2/2 FT, 15 pts; closing 4.4583 min, 2 FGA, 2 pts — exact. |
| `0022600252` | 2027 | Lopsided at start | 22 / 0 | 22 / 0 | 93–109 (margin 16), no OT | Exact. **Murray high-scoring Q4:** 12:00, 6/9 FG, 1/3 3P, 5/5 FT, 18 pts; closing 5:00, 6 FGA, 3 FTA, 10 pts — exact. |
| `0022600283` | 2027 | Close + OT | 20 / 0 | 20 / 0 | 115–114 (margin 1), OT `[5]` | Exact; overtime kept separate. Murray Q4 3/6 FG, 0/2 3P, 3/3 FT, 9 pts; closing 3 FGA, 3 FTA, 7 pts — exact. |

All six sampled games reported zero diff in reconstructed window-start score and overtime-period list (`gameDiffs={}` where the game reconciled). The `0022600129` rejection preserves quarter rows and blocks closing features as required.

## 6. Paired replay and release gate

### 6.1 Provenance and point-in-time handling

Command (after fresh backfill and refresh snapshot):

```sh
python3 -m fantasy_projections.role_validation \
  --db /tmp/opencode/p1-t12-final2/validation.sqlite3 \
  --start 2026-12-01 --end 2026-12-15 \
  --max-cases 2000 --draws 120 --focus-player 1627750
```

- **Cases:** `1,665` paired player-game cases; `120` draws per forecast; threshold `22.0`; strict beat rule `FPTS > scoreToBeat`; focus player `1627750` (Murray, `n=5`); `0` stored manual role events (archive has no documented coach/role event feed; derived team-change trades still applied point-in-time per case).
- **Models:** `currentModel` (published base quarter simulator without supplied role/closing probability), `fastRole` (role context only), `closingScenarios` (closing probability/scenarios only), `fastRoleAndClosing` (both).
- **Predeclared cohort:** players before the block start with `>=5` reconciled close games and `>=20` close-window minutes, top quartile of close-window `(FGA + 0.44*FTA)` per minute; `85` players, `303` cases.
- **Refit per origin:** the legacy replay was extended so each forecast origin gets its own `closing.fit_close_model(histories, team_history, origin_day)` and `form.fit_hmm(histories, origin_day, pace)` using only data strictly before the target date for that player; closing labels in training are strictly before cutoff, and team ratings for each historical training game use only team rows strictly before that game's date. `13` origin fits occurred (`2026-12-01, 02, 03, 04, 05, 06, 07, 08, 10, 12, 13, 14, 15`): training games grew `1,449 → 1,525`, close rate `0.40856 → 0.40984`; coefficients moved from `[-0.103259, -0.329365, 0.027305]` at `2026-12-01` to `[-0.143856, -0.269449, 0.013484]` at `2026-12-15`.
- **History used:** `35,228` usable closing feature appearances. In the replay, closing scenarios were applied in `1,648 / 1,665` cases for both `closingScenarios` and `fastRoleAndClosing`; projections differed from `currentModel` in `1,648 / 1,665` closing-only cases and `1,664 / 1,665` combined cases.

### 6.2 Metrics — all block (`n=1,665`)

| Model | Min MAE | FPTS CRPS | Tail90 pinball | Beat Brier@22 | Cov50 | Cov80 | Width80 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `currentModel` | 4.52704 | 2.91538 | 1.04934 | 0.06530 | 0.46787 | 0.73453 | 11.86746 |
| `fastRole` | 4.61353 | 2.97004 | 1.06908 | 0.06493 | 0.42162 | 0.69730 | 11.34308 |
| `closingScenarios` | 4.52489 | 2.92279 | 1.07232 | 0.06520 | 0.46847 | 0.73393 | 11.71799 |
| `fastRoleAndClosing` | 4.60697 | 2.98160 | 1.09416 | 0.06552 | 0.42883 | 0.68769 | 11.24969 |

Paired change vs `currentModel` (candidate − current; lower is better):

| Model | ΔMin MAE | ΔCRPS | ΔTail90 | ΔBrier | ΔCov50 | ΔCov80 | ΔWidth80 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `fastRole` | +0.08649 | +0.05465 | +0.01974 | -0.00037 | -0.04625 | -0.03724 | -0.52438 |
| `closingScenarios` | **-0.00215** | **+0.00741** | **+0.02298** | **-0.00010** | +0.00060 | -0.00060 | -0.14947 |
| `fastRoleAndClosing` | +0.07993 | +0.06622 | +0.04482 | +0.00021 | -0.03904 | -0.04685 | -0.61777 |

### 6.3 Metrics — predeclared late-usage cohort (`n=303`, 85 players)

| Model | Min MAE | FPTS CRPS | Tail90 pinball | Beat Brier@22 | Cov50 | Cov80 | Width80 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `currentModel` | 3.63472 | 3.26270 | 1.10555 | 0.14719 | 0.52805 | 0.80198 | 15.45554 |
| `fastRole` | 3.64899 | 3.29398 | 1.06826 | 0.14525 | 0.48845 | 0.81188 | 15.12921 |
| `closingScenarios` | 3.62954 | 3.29070 | 1.11563 | 0.14547 | 0.53135 | 0.81848 | 15.30541 |
| `fastRoleAndClosing` | 3.67982 | 3.30154 | 1.09610 | 0.14457 | 0.48515 | 0.78548 | 14.93587 |

Paired change vs `currentModel`:

| Model | ΔMin MAE | ΔCRPS | ΔTail90 | ΔBrier | ΔCov50 | ΔCov80 | ΔWidth80 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `fastRole` | +0.01427 | +0.03129 | -0.03729 | -0.00194 | -0.03960 | +0.00990 | -0.32634 |
| `closingScenarios` | **-0.00518** | **+0.02800** | **+0.01008** | **-0.00172** | +0.00330 | +0.01650 | -0.15013 |
| `fastRoleAndClosing` | +0.04509 | +0.03884 | -0.00945 | -0.00262 | -0.04290 | -0.01650 | -0.51967 |

### 6.4 Metrics — Murray focus (`player 1627750`, `n=5`)

| Model | Min MAE | FPTS CRPS | Tail90 pinball | Beat Brier@22 | Cov50 | Cov80 | Width80 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `currentModel` | 2.68800 | 3.58808 | 1.09690 | 0.26108 | 0.20000 | 0.80000 | 17.56400 |
| `fastRole` | 2.48000 | 3.63307 | 0.93480 | 0.25929 | 0.20000 | 0.80000 | 15.50400 |
| `closingScenarios` | 2.46400 | 3.69000 | 0.85690 | 0.27867 | 0.20000 | 0.80000 | 15.87800 |
| `fastRoleAndClosing` | 2.47200 | 3.58970 | 0.75540 | 0.25436 | 0.20000 | 0.80000 | 14.38200 |

Paired change vs `currentModel`:

| Model | ΔMin MAE | ΔCRPS | ΔTail90 | ΔBrier | ΔCov50 | ΔCov80 | ΔWidth80 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `fastRole` | -0.20800 | +0.04498 | -0.16210 | -0.00179 | 0.00000 | 0.00000 | -2.06000 |
| `closingScenarios` | **-0.22400** | **+0.10191** | **-0.24000** | **+0.01758** | 0.00000 | 0.00000 | -1.68600 |
| `fastRoleAndClosing` | -0.21600 | +0.00161 | -0.34150 | -0.00672 | 0.00000 | 0.00000 | -3.18200 |

### 6.5 Release-gate decision

`RELEASE_GATE` (in `role_validation.py`) promotes `closingScenarios` only if paired mean FPTS CRPS **and** strict beat Brier (`FPTS > scoreToBeat`) are each strictly lower than `currentModel` on the identical cases in **both** the full block and the predeclared late-usage cohort; ties, insufficient evidence, or mixed results keep the default model unchanged.

Key fields from `releaseGate` (`rule` and `pairing` omitted for brevity):

```json
{
  "passed": false,
  "promotedCandidate": null,
  "defaultModelChangedByReplay": false,
  "reason": "CANDIDATE_DOES_NOT_IMPROVE_CURRENT_RELEASE_GATE",
  "decision": "KEEP_DEFAULT_MODEL",
  "candidate": "closingScenarios",
  "baseline": "currentModel",
  "checks": {
    "all":    {"n": 1665, "crpsDeltaVsCurrent": 0.00741,  "beatBrierDeltaVsCurrent": -0.00010},
    "cohort": {"n": 303,  "crpsDeltaVsCurrent": 0.02800,  "beatBrierDeltaVsCurrent": -0.00172}
  }
}
```

Reading:

- Closing-only improved minutes MAE slightly and strict-beat Brier slightly in the full block and cohort, but **CRPS and Tail90 worsened in both strata**; the strict gate fails on CRPS. In Murray's `n=5` sample, closing-only improved minutes MAE (`-0.224`) and Tail90 (`-0.240`), but worsened CRPS (`+0.10191`) and beat Brier (`+0.01758`), so it is not a reliable win. `fastRoleAndClosing` also worsens CRPS in all/cohort (`+0.06622`, `+0.03884`).
- **Default model remains unchanged; no promotion.** All-empirical blend rows remain untouched by closing inputs (see §3.4 and the passing blend-scope test). Task 2's closing experiment remains implemented behavior in the structured quarter simulator when reconciled history is present, but Task 12 makes no validated-improvement claim and does not promote or change the published model version/configuration.

### 6.6 Task 5 production-equivalent replay blocker and handoff

**Blocker:** the Task 5 shared production-equivalent replay harness (shared origin/evidence builder with production-equivalent profile, role/closing state, context, league scoring, source status, saved calibration-artifact cutoff resolution, frozen pre-tip fixture equivalence, and reruns of joint/weekly/form/candidate evaluations on matched origins) is **not merged into this track**. The track contains legacy `role_validation.py` and `form_validation.py`; file inventory matches the pre-Task-5 baseline set. Therefore this report cannot claim that the replay above is the strict Task 5 production-equivalent replay.

**What was done instead:** extended the legacy `role_validation.replay` to fit closing and HMM artifacts strictly per forecast origin, use the current usable closing rows, keep player rows strictly before the target date/game so same-day target games cannot enter training, compute all four arms from the same paired case inputs and closing probability, and apply the explicit paired gate. This is a point-in-time approximation, not the shared production path.

**Remaining Task 5 gaps to hand off:**

1. `role_validation._load` reads current `appearances`/`team_games` rows, not historical appearance/context revisions as known at each origin; a post-origin archive correction would alter earlier replay rows. A shared origin/evidence builder must resolve revisions by `known_from`/availability.
2. The replay calls `model.forecast` directly with `matchup=None` and no saved calibration artifact. In the fresh snapshot validation was `historicalWeight=0`, `matchupEnabled=false`, so the arms are aligned with that released config, but production refresh supplies `matchup` and `validation` and the equivalence is not generally proven by a frozen fixture.
3. Task 5 requires re-running affected joint, weekly, form and candidate model-selection evaluations on new untouched data or a predeclared rolling scheme; those were not re-run here. This report's single 15-day block (`1,665` cases, `120` draws, Murray `n=5`) is a point-in-time replay on the fresh DB, not a new untouched holdout.
4. When the shared harness is available, rerun the closing candidate with the same closing version/feature versions, matched case IDs/seeds, artifact cutoffs strictly before target, and the same gate. The `release_gate()` function and per-origin fit metadata (`closingFitOrigins`, `hmmFitOrigins`, applied/changed case counts) can be reused by that harness.

## 7. Audit-case coverage

All cases below are implemented and verified by the passing suite (`129` tests).

| Audit case / requirement | Implementation and test evidence |
|---|---|
| Substitution right at 5:00 or Q4 end | `validate_stints` accepts adjacent bounds; `test_closing_window_boundaries_never_closes_and_fractional_clock`: entering at `2580.0` yields `minutes=5.0`; player exiting `(0,2580)` yields reconciled `minutes=0` feature; zero-length stint at `2880` yields `0` minutes. |
| Player never closes vs no closing coverage | Same test: zero-minute players are reconciled features (`zeroMinutePlayers=2`, `zeroMinuteRows=2`, coverage `complete=true`); `test_closing_rejects_bad_scores_makes_order_and_duplicates` asserts missing events gives `status=incomplete` / `missing_events`; `test_closing_failure_preserves_reconciled_quarter_and_box_data` asserts unreconciled flags give rejected evidence and no closing fields. |
| Close game becomes blowout / blowout becomes close | `test_closing_margin_is_reconstructed_at_window_start`: start `90–88` (margin 2) with final `105–90` stays close; start `100–80` (margin 20) with final `100–101` stays lopsided; label uses only score at `2580`. |
| Q4 event at exactly `2580` | Same test: a made shot stamped `2580.0` does not change `homeScoreAtWindowStart/awayScoreAtWindowStart` (`90/88`, margin 2) but is counted in closing window (`fga=1`, `pts=2`). |
| Regulation vs overtime / multi-OT | `test_closing_overtime_periods_are_kept_separate`: periods 5 and 6 recorded `[5,6]`, OT shots excluded from Q4 feature, coverage `overtimeGames=1`, `overtimePeriods={"2":1}`; official 2-OT `0022500001` and 1-OT `0022501147`/`0022600283` validated. |
| Fractional clock | Boundary test uses clocks `2879.5`, `2880.0` and stint `(2580.25, 2879.75)` yielding `299.5/60` minutes; official box fractional minutes compared (e.g. `0022600208` Murray `11.46`/`4.4583`). |
| Missing or overlapping stints / invalid bounds | `validate_stints` tests: `missing_rotation_stints`, `rotation_not_box_reconciled`, `overlapping_stints`, `stint_duration_mismatch`, `invalid_stint_bounds`, `missing_stint_bounds`; `test_unreconciled_stint_is_excluded_without_dropping_other_players` excludes only p1 (`overlapping_stints`) while p2 still gets reconciled quarter and closing features; bad row is not mutated. |
| Incorrect score/makes/points/team/result | `test_closing_rejects_bad_scores_makes_order_and_duplicates`: `score_delta_mismatch`, `made_points_mismatch`, `points_mismatch`, `make_result_mismatch`, `missing_score`, `missing_player_on_shot`, `event_team_mismatch`, `closing_attempts_exceed_q4`, `closing_makes_exceed_q4`. |
| Duplicated / out-of-order / missing events | Same test: `duplicate_events` (action ID), `out_of_order_events`, incomplete one-event timeline, rejected `matches_box_score=None`; status reasons retained in evidence. |
| Event/box reconciliation (`reconcile_box`) | Rejects `event_box_score_mismatch`, `event_player_mismatch`, `event_period_mismatch`, `box_team_mismatch`, `missing_box_rows`; `test_archive_backfill_metadata_evidence_correction_and_cutoff` bad home score rejects closing while keeping quarter; `0022600129`/`0022600265` production rejections confirm behavior. |
| Subsequent archive correction | `test_archive_backfill_metadata_evidence_correction_and_cutoff`: good archive -> reconciled feature/evidence; corrected bad event score -> rejected closing, quarter preserved, new appearance revision; corrected back to good -> feature restored with revision chain. Evidence upsert preserves timestamps when body unchanged and updates on change. |
| Cutoff / point-in-time extraction | Same test: combined archive with games on `12-01` and `12-05` loaded at cutoff `12-03T12:00Z` returns only the first game/evidence; later cutoff includes both. `fit_close_model` excludes rows `date >= cutoff` and uses team ratings strictly before each game date. |
| Historical metadata with omitted/zero `closingRows` or stale feature version | `test_historical_metadata_staleness_and_refresh_catch_up`: `_closing_archive_complete` false for missing `closingRows`, `closingRows=0`, old feature version, `incompleteGames=1`; requested refresh reimports legacy 2026 metadata, skips 2026 once complete on next refresh while importing 2027, and reimports again when `closingRows` is zeroed. |
| Feature-version enforcement and audit counts | `test_closing_feature_version_is_enforced_for_model_inputs`: old-version row ignored by `is_usable_closing`, `closing_summary`, `closing_usage_estimate`, and `make_profile` donor counts; audit reports current vs stale rows; `forecastApplication` distinguishes `closingOutputRows=2`, `noClosingOutputRows=1`, applied/not-applied, usage/share and reason codes. |
| Mixed closing/no-closing history regression | `test_closing_branch_weights_use_closing_usage_decay` includes a complete quarter row without closing evidence and asserts donor weights build without `KeyError`; `model.make_profile` uses neutral `1.0` similarity for non-closing rows. |
| Real refresh flags, structured share, usage, coverage | Fresh DB audit in §4.4: `2505` available/applied rows, `structuredDrawShare=1.0`, `probabilityClose`/`closingUsage` rows `2505`, `150` unavailable rows; `test_closing_audit_cli_and_api_return_versioned_diagnostics` verifies CLI/HTTP payloads and empty-DB diagnostics. |
| All-empirical draw blend unchanged | `test_closing_scenarios_update_sampled_minutes_and_respect_blend_scope`: `historicalWeight=1.0` gives `structuredDrawShare=0.0`, `appliedToProjection=false`, `CLOSING_EMPIRICAL_BLEND_ONLY`, and identical projected FPTS/minutes with or without closing probability. |
| Paired role-only / closing-only / combined / baseline and gate | `test_role_validation_replay_exercises_fast_role_and_closing` exercises the replay including per-origin fits and gate output; `test_closing_release_gate_requires_strict_all_and_cohort_improvement` verifies strict `<0` on CRPS and beat Brier in both strata, ties/mixed/missing evidence fail. |

## 8. Tests and reproduction

Full suite command and result (run in track root after all edits):

```sh
python3 -m unittest fantasy_projections.test_form fantasy_projections.test_projections -q
# Ran 129 tests in 2.597s — OK
```

Targeted tests run during development included `ClosingBackfillTest` (9 tests), release-gate tests, per-origin replay test, mixed closing/no-closing donor test, model forecast blend test, audit CLI/HTTP test, and CLI/HTTP closing diagnostics; all passed in the final full-suite run.

Reproduction (use a disposable copy under `/tmp`; never run writes on `data/player-projections.sqlite3`, and delete the temporary archive/DB afterwards):

```sh
DB=/tmp/opencode/p1-t12-repro/validation.sqlite3
ARCHIVE=/tmp/opencode/p1-t12-repro/archive
rm -rf /tmp/opencode/p1-t12-repro && mkdir -p "$(dirname "$DB")" "$ARCHIVE"
cp data/player-projections.sqlite3 "$DB"
for season in 2026 2027; do
  for table in player_game_logs player_game_status game_rotations game_events team_game_logs; do
    curl -fsSL "https://basketball-data.billmill.org/nba/stats/${table}/season=${season}/data.parquet" \
      -o "$ARCHIVE/fantasy-${table}-${season}.parquet"
  done
done

# 1. Requested refresh from the temporary archive at the recorded cutoff
python3 - "$DB" "$ARCHIVE" <<'PY'
import sys
from datetime import datetime, timezone
from pathlib import Path
from fantasy_projections import service
db = service.connect(sys.argv[1])
result = service.refresh(
    db, "1411448359499075584", "aetherxt",
    roster="7", offline=True, archive_dir=Path(sys.argv[2]),
    now=datetime(2026, 12, 17, 12, 0, tzinfo=timezone.utc))
print(result["issuedAt"], result["dataThrough"])
db.close()
PY

# 2. Read-only diagnostics on the fresh copy (CLI or HTTP)
python3 -m fantasy_projections --db "$DB" closing-audit
# HTTP: GET /api/v1/leagues/1411448359499075584/closing

# 3. Paired replay + release gate
python3 -m fantasy_projections.role_validation \
  --db "$DB" --start 2026-12-01 --end 2026-12-15 \
  --max-cases 2000 --draws 120 --focus-player 1627750

# 4. Delete temporary raw archive and disposable DB after extracting results
rm -rf /tmp/opencode/p1-t12-repro
```

Runtime observations from the validation session: fresh archive backfill/refresh ~433 s; replay ~94 s (`1m33.9s`). The official gamebook comparison used temporary official PDFs converted with `pdftotext -layout` and a temporary parser script; both were removed with the temp directories (method and results recorded in §5). No raw archive or gamebook files are retained.

## 9. Cleanup, immutability and retained artifacts

- All temporary artifacts under `/tmp/opencode/p1-t12-*` (probe archive/gamebooks/scripts, old probe DB, fresh validation DB, JSON reports) were deleted after extracting the recorded numbers.
- Track database `data/player-projections.sqlite3` remained byte-identical throughout: size `77,156,352` bytes; mtime `2026-12-19T21:06:52.871252+00:00`; SHA-256 `55f302074b28e62a9f06b8d3569b9cef4e8494ce66ad1f5c125fbcfb31b6c7fd`. No `*.parquet` or `*.pdf` files exist in the track tree; no raw play-by-play/rotation rows were written to SQLite (only compact features and evidence).
- No files were modified in the main workspace, frozen baseline, other tracks, or shared parent data. The plan and completion markers were not edited; Task 12 is not marked complete in any status file by this work.

## 10. Limitations and open items

- **Task 5 blocker:** strict production-equivalent replay and the required re-runs of affected evaluations remain a handoff item (§6.6); replay results above are legacy `role_validation` paired evidence with per-origin fits, on one 15-day block, 120 draws, and only 5 Murray cases.
- **No promotion:** closing candidate failed the established strict paired gate on CRPS; keep default model unchanged. Do not use these results to claim validated improvement.
- **Coverage gaps are explicit, not fabricated:** 6 season-2027 games remain rejected with reasons; 5 preserve reconciled quarter rows, while `0022600265` preserves none because its rotation stints also fail non-strict box-duration reconciliation and its event final score disagrees with box points. Season 2026 has 0 rejected games and 1 player row rejected inside reconciled game `0022500792`.
- **Archive coverage boundary:** verified archive data ends `2026-12-16` at the requested cutoff; the fresh snapshot's `150` forecast rows (`28` players) lack sufficient quarter/closing donor history for closing output (`CLOSING_HISTORY_UNAVAILABLE`) rather than fabricated features. Season 2027 data only covers `2026-10-20..2026-12-16`.
- **Official sample scope:** six games compared; one PDF text truncation artifact (`0022500001` Eason/Durant minutes) was diagnosed against archive PBP/rotations and official Q4 box minutes; no extractor failure found. No persistent official-gamebook validator script was added to the track (temporary files removed per raw-data constraint).
- **Point-in-time caveat:** the legacy replay uses current stored appearance/team rows filtered by date, not historical revision snapshots by `known_from`; avoid claiming strict prospective replay until the Task 5 shared origin/evidence builder is integrated and the candidate is rerun on a predeclared untouched holdout. Closing scenario forecasts currently report `appliedToProjection=true` when reconciled history and a closing probability exist (structured share `1.0` in the fresh validation snapshot); the gate decision here does not promote a newer model or alter that existing Task 2 experiment/configuration, and all-empirical blend rows remain unchanged.
