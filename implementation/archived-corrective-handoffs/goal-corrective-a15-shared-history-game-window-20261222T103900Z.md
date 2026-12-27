# A15 — Shared history game window (durable handoff report)

- **Assignment:** corrective goal **A15** ([plan brief](../plan/corrective-audit/history-game-window.md))
- **Track (only writable source area):** `fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-a15-20261221-022627`
- **Baseline (read-only):** `fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-20261221-022627`
- **Report UTC:** `2026-12-22T10:39:00Z` (`20261222T103900Z`)
- **Unified patch:** `implementation/goal-corrective-a15-patch-20261222T103900Z.diff`
  - SHA-256 `9692c16a4f3813e5595ce3fc322cef8d1d617fa3627689bb8e9538d6e5e79e4e`
  - 155,322 bytes / 3,151 lines; 5 files changed, +2,652 / -307
  - Owned slice only: `history_window.py` (new), `model.py`, `thresholds.py`, `service.py`, `test_history_window.py`. No dependency files, `implementation/`, `data/`, `__pycache__` or artifacts in the patch.
- **Baseline DB:** `.../fantasy-projections-baseline-goal-corrective-20261221-022627/data/player-projections.sqlite3`
  - SHA-256 `28b9d07a1a2c5fe6a1c858c5ba2374b116fd650cbea5a48286b108bc3926a1c7`, 77,225,984 bytes, mtime `2026-12-21 10:26:27.700438271 +0800` — unchanged before/after.
  - Baseline `MANIFEST.sha256` check: `124` files `OK` (rc=0).
- **Baseline identity:** `BASELINE.json` `runStamp=20261221-022627`; baseline `MANIFEST.sha256` SHA-256 `05a1100e64d639bfb805c05d0f00ef6da3c65a05b1153af01002c823c3d9092f`.
- **Pinned Python:** `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python`, `OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2`, `TMPDIR=/tmp/opencode`.
- **Activation/defaults:** no model activation, no scoring/default/Lock-In/Doubtful-Out-zero/refresh-on-request/pruning-off/raw-PBP-temp-only changes. No production DB writes. All DB probes/migrations/tests ran on temporary copies under `/tmp/opencode/a15-*`; these were removed after verification.

---

## 1. Outcome and scope delivered

One explicit shared resolver (`history_window.resolve_history_window`) now owns both history windows and is the single source for:

- `games` list (played rows and nonappearance/missing status rows), totals, per-stat `boxScore` quantiles, FPTS quantiles, FPTS/minutes per-36 and start/restriction summaries;
- `thresholdStats.appearanceWindow` and `thresholdStats.teamGameWindow` denominators, inclusive `>=` rates, quantiles, restrictions and outcomes;
- `summary` denominators/Games/Appearances/coverage/selected IDs;
- HTTP/CLI history output (via `service.player_history`) and roster/lookup week-count consistency.

Key semantics:

1. **As-of inputs:** player rows use A13a `revision_store.appearance_rows_at` (existing `_known_player_rows`); team-game rows use new `history_window.team_game_rows_at` over A13a `RevisionResolver(TEAM_GAME)` at snapshot `issuedAt` with date cutoff. Later appearance/team corrections and newly imported games are invisible to older snapshots; not even future-known coverage indicators leak into the older read (`future_unknown` keys skipped; `appearanceCoverage` indicators filtered by `sanitize_appearance_coverage`).
2. **Two distinct windows:** `appearanceWindow` = last N verified played appearances (A17a `verified_played`; DNP/missing never fill it); `teamGameWindow` = last N completed eligible team games for the player's team spell(s) by stable `(date, gameId)` ordering (newest-first publication and chronological list both published). Missing/DNP/unknown rows stay in the team-game window with `minutes=None`, `fpts=None`, `boxScore=None`; an older played game is never substituted to fill an N team-game slot with a missing row. Missing outcomes are never scored 0; a verified played zero (positive minutes, zero FPTS/counts) stays a valid `0.0`.
3. **Membership/schedule:** reuses `player_schedule` membership spells/schedule context with the selected league/season and snapshot schedule/boundary versions. Team spell history spans prior seasons and avoids former-team games after a trade; trade-gap missing assignments remain `unknown_team_membership`; documented DNPs are `verified_dnp`; missing rows are `missing_final`; unusable/contradictory rows are `missing_outcome`. Schedule states exclude postponed/future/in-progress/unresolved games from completed windows and publish `excludedGames`/`excludedCounts`/coverage gaps. Where no schedule/team-game revision exists, as-of team rows are used with explicit `provisional` timing/source and gaps; a results-only fallback (`team_game_rows=None`) is explicitly `represented_results_only`, `provisional=True`, `source.fallback=True`.
4. **Evidence:** every row is classified with A17a `result_evidence.classify_result` (authoritative score preferred, provisional score labeled; documented DNP excluded; missing/corrupt never 0). A16a `scoring_line.validate_scoring_line` is additionally applied to rows carrying normalized box provenance (`statusSource`/`boxSource`/`source`); legacy synthetic history fixtures with quarter features retain their historical score algebra.
5. **Denominators/published metadata:** legacy keys are preserved, and new explicit fields publish `selectedGameIds`, `selectedGameIdsChronological`, `selectedOutcomes`, `coverageCounts`, `unknownCounts` (nullable when unavailable), `denominators`, `windowCounts`, `source`, `provisional`, `coverageGaps`, `excludedGames`, `asOf`, `cutoffDate`. Wider weekly-high/role-comparison features remain on wider cutoff history and are labeled `historyScope="wider_all_cutoff_played_appearances"` with same `asOf`/`cutoffDate`.

### Resolver schema / API (`fantasy_projections/history_window.py`)

- Constants: `HISTORY_WINDOW_VERSION="history-game-window-1"`, `HISTORY_WINDOW_SCHEMA="history-game-window-1"`, `WINDOW_APPEARANCES="appearances"`, `WINDOW_TEAM_GAMES="teamGames"`.
- Public functions:
  - `team_game_rows_at(db, as_of, *, cutoff_date=None, resolver=None)` → `{"rows": [...], "coverage": {...}}` using A13a `RevisionResolver` (`team_games`, `team_game_revisions`, `team_game_availability`, `team_game_coverage`, sidecar metadata). Coverage includes `asOf`, `cutoffDate`, `rowCount`, `entityCount`, `gameCount`, `statusCounts`, `legacyBlankCount`, `verifiedVersionCount`, `knownFromRange`, `strictPointInTime`.
  - `classify_history_row(row, weights)` → outcome (`played`/`verified_dnp`/`missing_final`/`missing_outcome`), `resultState`, `scoringStatus`, `gradeAvailability`, nullable `minutes`/`fpts`/`boxScore`, `fptsSource`, `provisionalScore`, `reasons`, `observationRevision`, `canonicalLineError`.
  - `resolve_history_window(rows, *, n=10, window="appearances", weights=None, score_fn=None, cutoff_date=None, as_of=None, team=None, person=None, player_id=None, team_game_rows=None, team_game_coverage=None, schedule_context=None, membership_resolution=None, role_events=None, restrictions=None, db=None, league=None, season=None, final_coverage=None)` → single JSON-compatible result with keys: `version`, `schemaVersion`, `playerId`, `leagueId`, `season`, `asOf`, `cutoffDate`, `lastN`, `window`, `selectedWindow`, `selectedGameIds`, `selectedGameIdsChronological`, `selectedGames`, `selectedOutcomes`, `games`, `appearanceWindow` (`_entries`, selected IDs, sampleSize/playedAppearances/playedZero/coverage/source), `teamGameWindow` (`_entries`, available, windowGames, verifiedTeamGames, membershipVerifiedGames, sampleSize, appearanceSampleSize, played, playedZero, verifiedDnp, missingFinal, missingOutcome, unknownTeamMembership, coverage, coverageReason, coverageGaps, teams, selected IDs, outcomes, games, excludedGames, excludedCounts, source{teamGameRows, teamGameCoverage, schedule, membership, timing, fallback, provisional}, provisional, coverageCounts, unknownCounts), top-level `coverage` (appearance/team details, gaps, nullable unknownCounts, asOf/cutoffDate), `source`, `provisional`, `widerHistory`.
  - `public_window_summary(resolution)` → compact public metadata used at `historyWindow`.
  - `sanitize_appearance_coverage(coverage, as_of)` → removes entities first-known after the read cut from `firstKnownIndicators` and zeros futureUnknown counts.

### Changed files/functions

| File | Change | SHA-256 |
| --- | --- | --- |
| `fantasy_projections/history_window.py` (new, 1,338 lines) | Shared as-of team-game rows, row/outcome evidence classification, membership/team-spell/trade/postponed window resolver, public summary/coverage helper, appearance coverage sanitizer. | `68ad9fd869161a5da9488d77b7bfee70ff5e63fb52349be96417960c109ed0cb` |
| `fantasy_projections/model.py` | `history(...)` accepts `history_window=`, resolves shared window when called directly, renders `games`/`summary` from the selected window, passes same resolution into `thresholds.history_statistics`, labels wider weekly-high/role features, publishes `historyWindow`/selected IDs/coverage/source/unknownCounts. | `9b7c701363edb0c0c34aecb5d17df09b82c58c85f1c8e3bfebc3f062d553b73a` |
| `fantasy_projections/thresholds.py` | Replaced independent `_team_game_context` selection inside `history_statistics`; added `history_window=` kwarg, `_finite`, `_entry_restricted_info`; both `appearanceWindow` and `teamGameWindow`/outcomes/thresholds come from the shared resolver; added selected IDs/coverage/gaps/source/provisional/unknownCounts while preserving legacy keys/outcome shape. | `3b5bfba43fe8b97b7dce62da4f81574b2d9c31491c7bfd833b3474916d0775d6` |
| `fantasy_projections/service.py` | `player_history` loads team rows through `history_window.team_game_rows_at` (not latest `team_games`), builds shared `window_resolution`, uses stored db schedule context when no explicit schedule arg (consistent with player_view week counts), sanitizes `appearanceCoverage`, passes `history_window=` to `model.history`; new import `history_window`. Baseline-relative slice is 44 changed lines; merge with A13a/A11a/A14a `service.py` hunks as described in §6. | `325c900ef143f8d8f870b5fea5e76095c8a0a40d38243072656ef4e4746feb01` |
| `fantasy_projections/test_history_window.py` (new, 946 lines) | 10 acceptance tests (real Murray/CLI/HTTP/roster/lookup and 8 synthetic cases). | `7267084af8e7497f492be1c6ca2140a3eba0fb8122b88754ba92864276aba748` |

---

## 2. Reproduction before/after — Murray real read

Temporary byte-identical restored baseline copy (`SHA-256 28b9d07a…`), league `1411448359499075584`, roster `7`, snapshot issued `2026-12-17T10:27:02+00:00`, query `service.player_history(db, snapshot, "1627750", 10, "teamGames")`, `asOf=2026-12-17T23:59:59+00:00` for `service.snapshot`.

| Measure | Baseline before | A15 after |
| --- | --- | --- |
| `games` IDs | 10 played rows: `0022600367, 0022600347, 0022601223, 0022601211, 0022600328, 0022600308, 0022600072, 0022600054, 0022600283, 0022600050` | Last 10 completed team games: `0022600367, 0022600347, 0022601223, 0022601211, 0022600328, 0022600313 (missing_final), 0022600308, 0022600072, 0022600054, 0022600283` |
| Missing row | Not visible in list/summary (only threshold context built it separately) | `0022600313` is a status row: `outcome="missing_final"`, `status="missing_final"`, `minutes=null`, `fpts=null`, `boxScore=null` |
| `summary.games` / `summary.appearances` | `10 / 10` | `10 / 9` |
| `summary.totalMinutes` / `fptsPer36` | `355.72 / 22.97` | `319.97 / 24.08` (over the 9 played rows in the selected team-game window) |
| `summary.windowCounts` | absent | `{played:9, verifiedDnp:0, missingFinal:1, missingOutcome:0, unknownTeamMembership:0}` |
| `summary.denominators` | absent | `{selectedGames:10, playedAppearances:9, playedZeroAppearances:0, verifiedKnownOutcomeTeamGames:9, playedAppearancesInTeamGameWindow:9, teamGamesInWindow:10}` |
| `thresholdStats.appearanceWindow.sampleSize` | 10 | 10 (distinct last-10 verified played appearances, includes `0022600050`) |
| `thresholdStats.teamGameWindow` | windowGames 10, sampleSize 9, appearanceSampleSize 9, played 9, missingFinal 1, coverage partial `MISSING_FINAL`; `selectedGameIds` absent | windowGames 10, verifiedTeamGames 10, sampleSize 9, appearanceSampleSize 9, played 9, missingFinal 1, coverage partial `MISSING_FINAL`, selected IDs = team-game list above |
| `thresholdStats.outcomes` | played 9, missingFinal 1, appearanceDenominator 9, teamGameDenominator 9 | same values, now consistent with `games` and `summary` |
| `historyWindow` / source / date | absent; latest `team_games` read | `source.teamGameRows="revision_store.TeamGameResolver"`, `source.teamGameCoverage={rowCount:3224, legacyBlankCount:3224, knownFromRange:null, strictPointInTime:true}`, `schedule.available=false`, `provisional=true`, `asOf=2026-12-17T10:27:02+00:00`, `cutoffDate=2026-12-17`, `unknownCounts={missingFinal:1, missingOutcome:0, unknownTeamMembership:0}` |

The 10-row team-game window has 9 played rows and 1 missing row; both `summary.appearances` and `thresholdStats.teamGameWindow.appearanceSampleSize` are `9`, while the wider appearance window remains `10` (including `0022600050`). All 9 played row FPTS values equal `model.score` under the saved weights (`15.25, 28.8, 21.1, 16.6, 29.2, 15.95, 27.35, 16.4, 43.35`).

---

## 3. Acceptance tests and cases

All tests in `fantasy_projections/test_history_window.py` (10 tests, all pass in the dependency-composed temp tree):

1. `test_murray_real_snapshot_shared_window_and_denominators` — real restored DB copy; exact game IDs/order, missing status row null values, summary 10/9, both denominator sets 9 played / 1 missing, threshold appearance 10 vs team 9/1, threshold/outcomes/coverage consistency, inserted `0022600313` not replaced by older `0022600050`, wider feature labels, distinct `window="appearances"` read.
2. `test_http_cli_history_and_week_count_links` — real restored DB copy; CLI `player-history --window teamGames`, CLI `player-lookup`, CLI `projections` roster, HTTP `/api/v1/leagues/.../players/1627750/history` (teamGames and appearances), consistency of `summary`/`thresholdStats`/`historyWindow`/selected IDs/`asOf`/`cutoffDate`/source/coverage, and exact equality of `weekCounts`/`weekScheduleCoverage` across history, lookup and roster links.
3. `test_dnp_missing_outcome_played_zero_and_distinct_windows` — completed team games with played zero (`fpts=0.0` valid, `boxScore` present), documented DNP (null minutes/FPTS), missing outcome status row (`played` with 0 minutes), missing final row; N=5 team window includes missing/DNP and excludes older played row `g0`; appearance window still includes `g0`; threshold rates with DNP in team denominator and missing excluded, appearance denominator separate.
4. `test_zero_appearances_and_dnp_only_never_score_missing_zero` — zero appearances/all missing finals → null FPTS/quantiles/per36, `sampleSize=0`, `MISSING_FINALS_ONLY`, rates unavailable, no crash; DNP-only → team denominator 1, appearance denominator 0, rate 0.0, never scored 0.
5. `test_trade_prior_season_former_team_excluded` — prior-season team game included, explicit documented trade truncates DEN spell, former-team game `d4` after trade excluded (`NOT_PLAYER_TEAM`), new-team games included.
6. `test_trade_gap_missing_membership_is_unknown` — missing-row game in observed DEN→LAL trade gap is `unknown_team_membership` with null minutes/FPTS and partial coverage reason.
7. `test_postponed_game_excluded_and_true_one_game_week` — schedule revision + verified boundaries: postponed `p2` excluded `POSTPONED`, future `p4` excluded `FUTURE`, verified completed `p1`/`p3` selected with timing/membership verified and selected entries non-provisional, coverage gaps published; true one-game week has `scheduled=1`, `teamScheduledOneGame=true`, one-game history window and `player_view` week-count equality.
8. `test_same_day_order_stable_and_missing_not_replaced_by_older` — same-date games ordered by stable `(date, gameId)`; N=2 selects `gA` missing + `gB` played, never older played `g0`; reversed input team rows produce same order; repeated read deterministic.
9. `test_snapshot_preserves_previous_read_after_corrections` — old snapshot full response is byte-identical after later appearance correction, new appearance row, team-game date correction, new team game and final-coverage row; new snapshot sees corrected score/date/new game; direct `team_game_rows_at` returns old date before later-known new game.
10. `test_unknown_membership_counts_are_explicit_and_nullable` — row-team vs team-game metadata mismatch is `unknown_team_membership`, partial coverage and counts 1; no team-game rows gives nullable `unknownCounts` (`null`s) and explicit `represented_results_only` provisional fallback.

Synthetic fixtures are embedded Python rows/dicts in the test module (no production evidence imported, no fixture files added). Real fixture is the read-only baseline DB copy described above.

---

## 4. Exact commands and verification results

All run in the dependency-composed temporary tree `/tmp/opencode/a15-integration` with baseline DB restored copy `/tmp/opencode/a15-work/baseline.sqlite3` (`28b9d07a…`); track source is `/home/aether/Documents/.../fantasy-projections-track-goal-corrective-a15-20261221-022627`.

### 4.1 Dependency composition (read-only patches applied to temp copy; A15 only written to track)

```bash
mkdir -p /tmp/opencode/a15-integration
cp -a <baseline>/fantasy_projections /tmp/opencode/a15-integration/
cd /tmp/opencode/a15-integration && git init -q && git add -A && git commit -qm baseline
git apply <A13a track>/implementation/goal-corrective-a13a-patch-20261221T102318Z.diff
git apply --exclude=fantasy_projections/service.py <A02a track>/implementation/goal-corrective-a02a-patch-20261221T130408Z.diff
git apply --exclude=fantasy_projections/sources.py <A17a track>/implementation/goal-corrective-a17a-patch-20261221-082907.diff
git apply --exclude=fantasy_projections/service.py --exclude=fantasy_projections/__main__.py <A14a track>/implementation/goal-corrective-a14a-patch-20261222T033702Z.diff
git apply <A11a track>/implementation/goal-corrective-a11a-patch-20261221-061050.diff
git apply <A16a track>/implementation/goal-corrective-a16a-patch-20261221-183757.diff
# then the three read-only composition merges for service.py/__main__.py/sources.py
# (A13a+A02a+A17a+A14a service hunks, A17a sources.py import/status hunks, A14a final-coverage-audit CLI hunk)
# then A15 source files were applied on top for integration tests.
```

Integration imports/compiles: `py_compile` passed for `history_window.py`, `model.py`, `thresholds.py`, `service.py`, `test_history_window.py` and all dependency modules; track files compile likewise (`TRACK_COMPILE_OK`).

### 4.2 Targeted tests

```bash
cd /tmp/opencode/a15-integration
PYTHONPATH=$PWD OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
TMPDIR=/tmp/opencode A15_BASELINE_DB=/tmp/opencode/a15-work/baseline.sqlite3 \
/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python \
-m unittest fantasy_projections.test_history_window fantasy_projections.test_thresholds \
fantasy_projections.test_projections
# -> Ran 161 tests in 85.160s — OK
```

Dependency acceptance modules were also part of the same integrated tree; full suite below includes them:
`test_revision_store` (13), `test_periods` (9), `test_result_evidence` (23), `test_final_coverage` (17), `test_ml_scoring_line` (22), `test_ml_components*`, `test_ml_counts/direct/ensemble/features/forest/replay/shooting`, etc.

### 4.3 Full suite

```bash
cd /tmp/opencode/a15-integration
modules=$(ls fantasy_projections/test_*.py | sed 's#/#.#g; s#\.py$##' | tr '\n' ' ')
PYTHONPATH=$PWD OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
TMPDIR=/tmp/opencode A15_BASELINE_DB=/tmp/opencode/a15-work/baseline.sqlite3 \
/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python \
-m unittest $modules
# -> Ran 568 tests in 124.569s — FAILED (failures=1, skipped=2)
# Only failure: test_form_replay.ReplayRunnerTest.test_run_replay_short_circuits_unavailable_holdout_without_fitting
#   (report["predeclaration"]["sha256Matches"] false because stripped baseline lacks
#    implementation/part-1-task-1-predeclaration-20261219-180746.md).
# Reproduced identically on untouched read-only baseline:
#   PYTHONPATH=<baseline> ... python -m unittest fantasy_projections.test_form_replay.ReplayRunnerTest.test_run_replay_short_circuits_unavailable_holdout_without_fitting
#   -> Ran 1 test in 0.021s — FAILED (failures=1)
```

### 4.4 Patch and baseline checks

```bash
# patch generation baseline -> track (temp git repo) and verification
cd /tmp/opencode/a15-patch-work && git diff --cached --binary > <track>/implementation/goal-corrective-a15-patch-20261222T103900Z.diff
sha256sum <track>/implementation/goal-corrective-a15-patch-20261222T103900Z.diff
# -> 9692c16a4f3813e5595ce3fc322cef8d1d617fa3627689bb8e9538d6e5e79e4e
git apply --check <patch>   # against fresh baseline copy -> PATCH_CHECK_OK
git apply <patch> && cmp ... # -> PATCH_APPLY_IDENTICAL for all five files

sha256sum <baseline>/data/player-projections.sqlite3
# -> 28b9d07a1a2c5fe6a1c858c5ba2374b116fd650cbea5a48286b108bc3926a1c7
stat -c '%y %s' <baseline>/data/player-projections.sqlite3
# -> 2026-12-21 10:26:27.700438271 +0800 77225984
cd <baseline> && sha256sum -c MANIFEST.sha256 >/tmp/... # rc=0, 124 OK
```

Baseline DB and manifest were not modified. All `/tmp/opencode/a15-*` temp DBs/trees/logs were removed after verification (see §7).

---

## 5. Coverage, limitations and blockers (engineering vs real evidence)

- **Real Murray coverage:** restored baseline DB has 1,612 team games / 3,224 team rows, all legacy rows with blank availability (`legacyBlankCount=3224`, `knownFromRange=null`), `team_game_revisions=0`, `schedule_revisions=0`, `matchup_week_boundaries=0`. Therefore the real Dec-17 read is item-for-item deterministic against A13a as-of rows but its timing evidence is explicitly provisional (`source.teamGameCoverage.knownFromRange=null`, `schedule.available=false`, `provisional=true`, timing basis `as_of_team_game_row_date_only`, gap `SCHEDULE_REVISION_UNAVAILABLE`, `TEAM_GAME_TIMING_UNVERIFIED`). No verified actual tipoff or Sleeper calendar exists in the restored DB; this matches A11a's coverage blockers. Team-game membership is derived from observed player team rows (verified spell from first observed date onward) with DEN only; no source evidence invented.
- **Final coverage:** A14a final-coverage tables exist after migration but are empty in the baseline DB. Mutable `final_game_coverage` rows are deliberately not exposed in public history entries/coverage so a later final correction cannot change an earlier snapshot response; point-in-time outcome state comes from A13a appearance revisions and A13a team-game revisions. (A14a/A17a provenance can be surfaced by future consumers that version those claims.)
- **Correction test evidence:** later appearance correction, newly imported appearance row, team-game date correction/new game, and final-coverage row after an earlier snapshot all leave the old snapshot full response byte-identical; a later snapshot sees the corrected/new values.
- **Raw legacy writes:** direct raw `INSERT` into `team_games` after migration (bypassing `_save_team_games`/`revision_store`) has no availability metadata and is treated like A13a legacy blank evidence (available at all cuts). Production/test writers must use `service._save_team_games`/`revision_store.save_team_games` for point-in-time corrections; documented in A13a handoff.
- **A16a validation scope:** canonical scoring-line identity validation is applied to rows carrying normalized provenance (`statusSource`/`boxSource`/`source`). Legacy stored history rows without normalized markers (and pre-existing synthetic history fixtures with old score algebra) continue through A17a classification + model.score, preserving existing tests. A17a itself always classifies result state/status/minutes/counts and labels provisional vs authoritative scores.
- **No real remote sources fetched/invented:** no live NBA/Sleeper network calls, no model/calibration activation, no raw PBP persisted.
- **Blocks/remarks:** no A15 blocker in the implemented slice. Full-suite pre-existing failure is the stripped-baseline missing Part I predeclaration file, reproduced on untouched baseline (not A15). Real verified calendar/tipoff coverage remains an external A11a data blocker, not fabricated here.

---

## 6. Apply order, dependencies and integration instructions

Dependencies (read-only handoffs; not included in the A15 patch):

1. **A13a** (`revision_store.py`, as-of appearance/team resolver, `service.py` revision writer/publication/readers) — A15 calls `RevisionResolver(TEAM_GAME)`, `appearance_rows_at`, `appearance_coverage_at` and uses `revision_store` semantics.
2. **A02a** (`periods.py`, archive/period merge hooks and service `_save_appearances` composition).
3. **A11a** (`schedule.py`/`player_schedule.py` calendar/source labels) — A15 reuses `player_schedule.resolve_context` / `derive_team_spells` / `weekly_high_resolution` and snapshot schedule/boundary versions.
4. **A17a** (`result_evidence.py`, `sources.py` status seam) — A15 uses `result_evidence.classify_result`.
5. **A14a** (`final_coverage.py`, service/CLI composition) — required dependency composition for the integrated tree; A15 does not change final-coverage behavior.
6. **A16a** (`scoring_line.py`, ML/box validation) — A15 optionally imports `scoring_line.validate_scoring_line` for normalized provenance rows.
7. **A15 patch** — apply `implementation/goal-corrective-a15-patch-20261222T103900Z.diff` on top of the dependency-composed tree:
   - New files `history_window.py` and `test_history_window.py` apply cleanly.
   - `model.py` and `thresholds.py` are baseline-unchanged by dependencies, so their hunks apply cleanly.
   - **`service.py` hunk requires merging with dependency edits** (same constraint as A14a): preserve A13a `_save_appearances`/`_save_team_games`/`appearanceCoverage` and A11a/A14a `service.py` changes; in `player_history`:
     - add `from . import history_window` alongside the existing imports;
     - keep `explicit_schedule_argument` before schedule fixture loading;
     - replace latest-table `team_game_rows = [unpack(...) ...]` block with `history_window.team_game_rows_at` + `team_game_coverage` fallback;
     - use db-resolved schedule context when no explicit schedule argument (falls back to existing fixture/compact logic);
     - add `window_resolution = history_window.resolve_history_window(...)` after `weekly_high_resolution` and pass `history_window=window_resolution` to `model.history(...)`;
     - **keep A13a's `appearance_coverage = revision_store.appearance_coverage_at(...)` assignment and add `appearance_coverage = history_window.sanitize_appearance_coverage(appearance_coverage, stamp)` immediately after it**;
     - keep the existing A13a `"appearanceCoverage": appearance_coverage` return key.
   - Dependencies already integrated before A15; do not apply A15 patch standalone to production DB or activate any candidate.

Verification after integration (replace `<integrated>` and restored DB path):

```bash
cd <integrated>
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
A15_BASELINE_DB=<restored-baseline-copy> \
/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python \
-m unittest fantasy_projections.test_history_window fantasy_projections.test_thresholds \
fantasy_projections.test_projections
```

---

## 7. Temp cleanup and safety attestation

- Wrote only inside the A15 track (`fantasy_projections/` owned files + `implementation/` report/patch) and `/tmp/opencode/a15-*`; main, baseline, plan, shared contract directory and other tracks remained read-only.
- Baseline DB SHA-256/size/mtime unchanged; `MANIFEST.sha256` 124/124 OK.
- All temporary integration/patch/apply-check dirs and DB copies under `/tmp/opencode/a15-*` were removed after extracting results; track `__pycache__` removed.
- No model activation, scoring/default change, Lock-In strictness change, Doubtful/Out zero change, automatic refresh, pruning-on change, or raw PBP persistence performed.
