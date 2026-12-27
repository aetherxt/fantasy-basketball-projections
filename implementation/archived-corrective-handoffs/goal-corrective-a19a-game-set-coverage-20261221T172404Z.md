# Goal Corrective A19a — Game-set coverage in comparison APIs

- **Assignment:** A19a — Game-set coverage in comparison APIs (corrective audit A19).
- **Track:** `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-a19a-20261221-022627`
- **Report UTC:** `2026-12-21T17:24:04Z` (`20261221T172404Z`)
- **Status:** A19a scope implemented, tested and published. No production/main database was written; no model or candidate was activated. A19b still owns the exact independent weekly probability and path-version change. A18b as-of finalization and A10 weekly checks consume this contract; they are handoffs, not merged here.

## 1. Scope and deliverables

Owned and implemented:

1. Full explicitly requested or implicit applicable game-set resolution carried through player/roster comparison responses, saved decision odds/list rows/finalization, and weekly replay/evaluation.
2. Explicit requested, usable/selected, official-status-zero/ineligible, unavailable/absent-draw/invalid-draw, wrong-week/date-filtered, not-applicable-to-player, player-forecast-unavailable, unrecognized/missing and duplicate game IDs with stable machine reasons and details.
3. Explicit partial coverage semantics: usable-subset odds are returned with `coverageStatus: partial`/`partial: true`/`complete: false`; all-omitted sets return `unavailable` with null weekly probability and quantiles. Existing exact fields, strict `>` rule, per-game odds shape and compatibility fields remain.
4. Roster lookups sharing requested game IDs across players report other players as `not_applicable_to_player` without failing the valid roster response. Forecast ranges, history and `weekCounts`/`weekScheduleCoverage` are unaffected by comparison selection.
5. Shared game-set semantics between comparison display, saved decisions and grading (`lock_in` + `form_replay`/`weekly_validation` replay/evaluation), including official Doubtful/Out zero as a separate status rule that is never a played draw or an eligible opportunity to beat a negative score.
6. Additive docs/OpenAPI (`GameSetCoverage`, `GameSetOmission`, response field documentation) and additive response/saved-odds fields; saved decision distributions/odds/IDs and defaults remain unchanged.
7. Regression tests (`fantasy_projections/test_game_set_coverage.py`, 17 tests) plus synthetic shared fixture publication under `fixtures/a19a/`.

Explicitly preserved / untouched:

- Main, baseline, other tracks and shared packages outside `fixtures/a19a/` remain read-only. Track `data` symlink was not used for writes; all probes/tests used temporary DBs.
- Strict Lock-In rule `FPTS > scoreToBeat`; ties never beat. Saved decision identity uses `game_sets.odds_identity_view(odds)` (strips additive coverage keys, normalizes baseline `missingGameIds` to `forecastBasis=unavailable` only), so baseline decision IDs are stable.
- Probability path version remains `weekly-lockin-independent-1` in A19a; exact independent probability and any maximum-quantile/path-version change are A19b ownership.
- A17a/A18a final-result/DNP/missing semantics and existing exclusion reason strings/shapes are preserved; missing final stays pending and verified DNP is excluded, never scored as zero.
- No model activation, no default forecast change and no real-evidence import.

### Baseline, changed files and patch

- Baseline (read-only): `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-20261221-022627`
- Baseline DB SHA-256: `28b9d07a1a2c5fe6a1c858c5ba2374b116fd650cbea5a48286b108bc3926a1c7` (verified unchanged after implementation/tests; matches `BASELINE.json` `baselineDbSha256`/`backupSha256`).
- Main DB raw SHA-256: `9db32d971b175486f56f3b6ee711ff2df8b60e0a9b5e7d18ce0d271f95474a03` (verified unchanged).
- Changed/added patch files (11):
  - `fantasy_projections/game_sets.py` (new; shared coverage/schema/reason/grading/weekly helpers)
  - `fantasy_projections/model.py`
  - `fantasy_projections/service.py`
  - `fantasy_projections/lock_in.py`
  - `fantasy_projections/form_replay.py`
  - `fantasy_projections/weekly_validation.py`
  - `fantasy_projections/__main__.py`
  - `fantasy_projections/openapi.json`
  - `fantasy_projections/test_game_set_coverage.py` (new)
  - `README.md`
  - `usage.md`
- Unified patch: `implementation/goal-corrective-a19a-patch-20261221T172404Z.diff` (4,917 lines, 251,301 bytes, SHA-256 `58c00a316101734e0441abfd158993ae4f3cca32a23f0059c489186f052367d2`). It excludes `implementation/`, `data/`, `__pycache__/`, artifacts and baseline-only harness metadata (`BASELINE.json`, `MANIFEST.sha256`, `BASELINE_PATH.txt`). `patch -p1 --dry-run` against a copy of the baseline files succeeds cleanly.

## 2. Coverage contract, schema and reasons

Shared module: `fantasy_projections/game_sets.py`.

- Coverage schema version: `lockin-game-set-coverage-1`.
- Semantics version: `lockin-game-set-semantics-1`.
- Top-level additive comparison fields: `requestedGameIds`, `requestedGameIdsRaw`, `requestedGameSetSource` (`explicit`/`implicit`), `duplicateGameIds`, `usableGameIds`, category ID lists (`officialStatusZeroGameIds`, `ineligibleGameIds`, `unavailableGameIds`, `absentDrawGameIds`, `invalidDrawGameIds`, `wrongWeekGameIds`, `dateFilteredGameIds`, `notApplicableGameIds`, `unrecognizedGameIds`, `playerForecastUnavailableGameIds`), `omittedGameIds`, `omitted` (`{gameId, reason, detail}`), `omittedByReason`, `coverageStatus` (`complete`, `partial`, `unavailable`, `empty`), `complete`, `partial`, `probabilityStatus` (`available`, `unavailable`), `probabilityGameIds`, and the versioned `gameSetCoverage` object (counts, status, reason codes, duplicate entries, category lists, omission mapping).
- Decision/finalization/weekly payloads additionally expose `eligibleGameIds` and `distributionGameIds`; grading overlays `gameSetCoverage.grading` (requested/eligible/selected played/DNP/pending/missing/cancelled/excluded/result IDs, weekly status/reason and saved probability). `weekly.provenance.gameSet` and top-level `provenance.gameSet` summarize the saved set.
- Classification priority: date filter when a date range is supplied → wrong week → saved forecast classification (`official_status_zero`, `unavailable_forecast`, absent/invalid draws, `usable`) → scheduled player-team match with no saved forecast (`player_forecast_unavailable`) → other scheduled game/other-player-only forecast (`not_applicable_to_player`) → non-forecast direct input entry without draws (`absent_draws`) → `unrecognized_game_id`.
- `missingGameIds` compatibility: excludes official status-zero, not-applicable and duplicates; includes unavailable, absent/invalid draws, wrong-week, date-filtered, unrecognized, player-forecast-unavailable and weekly pending/excluded reasons.
- Duplicates preserve raw order/positions in `requestedGameIdsRaw` and `duplicateEntries` (`occurrences`, `positions`), while each unique ID is classified once.
- Explicit empty `selected_ids=[]` keeps the baseline empty comparison list; explicit unknown-only/unavailable-only requests materialize an explicit unavailable coverage item instead of silently disappearing.
- Saved decisions persist/add coverage fields without changing the existing per-game odds keys (`gameId`, `forecastId`, `forecastBasis`, `pBeatsScoreIfPlays`), selected IDs, probabilities, quantiles, distributions or path version. Legacy saved odds/results lacking coverage are read-only reconstructed; re-finalizing an unchanged legacy stored result does not append and returned views overlay coverage without mutating stored payloads.

## 3. Baseline reproduction (before) and A19a result (after)

### Before (read-only baseline)

Using synthetic input `games=[{gameId: "0022600001", week: 8, forecastBasis: "assumes_playing", _draws: [10, 20, 30, 40]}]`, `score_to_beat=20`, `week=8`, requested `["0022600001", "0022600999"]` (nonexistent second ID), baseline `model.comparisons` returned:

```json
{
  "selectedGameIds": ["0022600001"],
  "pBeatsScoreIfPlaysSelectedGames": 0.5,
  "missingGameIds": [],
  "games": [{"gameId": "0022600001", "pBeatsScoreIfPlays": 0.5}],
  "pathModelVersion": "weekly-lockin-independent-1"
}
```

Baseline also dropped assumed-playing rows with absent draws from the missing list: with a usable game and `0022600002` (`forecastBasis: "assumes_playing", _draws: null`), baseline returned `games` containing `0022600002` with `pBeatsScoreIfPlays: null` and `missingGameIds: []`.

### After (A19a track code)

Same mixed request now returns the usable-subset odds together with explicit partial coverage:

```json
{
  "selectedGameIds": ["0022600001"],
  "pBeatsScoreIfPlaysSelectedGames": 0.5,
  "usableGameIds": ["0022600001"],
  "requestedGameIds": ["0022600001", "0022600999"],
  "requestedGameIdsRaw": ["0022600001", "0022600999"],
  "requestedGameSetSource": "explicit",
  "unrecognizedGameIds": ["0022600999"],
  "missingGameIds": ["0022600999"],
  "omittedGameIds": ["0022600999"],
  "omitted": [{"gameId": "0022600999", "reason": "unrecognized_game_id",
               "detail": "game ID was not found in the requested forecast, schedule, or other player forecasts"}],
  "coverageStatus": "partial",
  "partial": true,
  "complete": false,
  "probabilityStatus": "available",
  "probabilityGameIds": ["0022600001"],
  "gameSetCoverage": {"schemaVersion": "lockin-game-set-coverage-1",
                      "semanticsVersion": "lockin-game-set-semantics-1",
                      "status": "partial", "reasonCodes": ["usable", "unrecognized_game_id"]}
}
```

Absent-draw assumed-playing rows are now explicit: with usable `g1` draws `[20, 25, 30, 35]` plus `g_missing`/`g_empty` at score 22, A19a returns `absentDrawGameIds: ["g_missing", "g_empty"]`, `missingGameIds: ["g_missing", "g_empty"]`, `coverageStatus: "partial"`, `pBeatsScoreIfPlaysSelectedGames: 0.75`. Official status-zero alone at score `-5` returns `officialStatusZeroGameIds: ["g_zero"]`, `selectedGameIds: []`, `missingGameIds: []`, conditional per-game `pBeatsScoreIfPlays: 0`, weekly `pBeatsScoreIfPlaysSelectedGames: null`, `coverageStatus: "unavailable"`, `probabilityStatus: "unavailable"`.

Baseline saved-decision identity/distribution parity was verified with a synthetic snapshot (games `g1` usable `[10,30]` and `g2` unavailable): untouched baseline produced decision ID `li_b45b69d79a1e9cea309688d5`, `games` entries with `pBeatsScoreIfPlays` `0.5`/`null`, `selectedGameIds: ["g1"]`, `missingGameIds: ["g2"]`, weekly probability `0.5`, `weeklyBestIfPlays` `{p10:12.0,p25:15.0,p50:20.0,p75:25.0,p90:28.0}` and `pathModelVersion: "weekly-lockin-independent-1"`. A19a returns the exact same decision ID, odds distributions and values while adding coverage fields (`requestedGameIds`, `usableGameIds`, `unavailableGameIds`, `omitted`, `coverageStatus: "partial"`, `probabilityStatus: "available"`, `gameSetCoverage`, etc.). The untouched-baseline failure `ReplayRunnerTest.test_run_replay_short_circuits_unavailable_holdout_without_fitting` (`predeclaration.sha256Matches` false) was reproduced unchanged on the baseline tree.

## 4. Shared semantics across APIs, decisions and weekly grading/replay

- `model.comparisons(..., game_set_context=...)` resolves the full requested/implicit set before candidate filtering; explicit mixed-week requests without a supplied week split into per-week items (unresolved IDs attach to the first group); date/week context classification is passed from `service._player_game_set_context`/`player_view`/`roster_view` using full player forecasts, schedule games/team aliases, player teams and other players' forecast IDs. Candidate per-game odds remain `games=[{gameId, pBeatsScoreIfPlays}]`; existing fields and weekly/quantile behavior are unchanged.
- `lock_in._odds_for_games` resolves coverage through `game_sets.resolve_game_set`, preserves saved per-game odds shape and strict validation errors (`LookupError` unknown/missing snapshot, `ValueError` duplicate/week/tipoff), adds coverage fields to saved odds, and emits additive coverage on `record`/`list_decisions`/`finalize`. Decision ID hashing strips additive coverage via `odds_identity_view`; repeated record replay and repeated finalize are idempotent; legacy stored results/odds stay immutable and are rendered with reconstructed coverage.
- `form_replay` and `weekly_validation` preserve legacy exclusion reasons, 2-tuple `build_weekly_case`, arm-failure shape and gate metrics while exposing requested/usable/omitted coverage, grading overlays, selection-stage `excludedGameSetReasons`, weekly/decision coverage summaries and `gameSetCoverage` in replay reports. `game_sets.classify_weekly_games` mirrors `build_weekly_case` validation order and is covered by parity tests for valid, missing-final, DNP, ambiguous, moved, team-changed, unknown-game, duplicate and zero-selected paths.
- Status-zero handling is isolated from played-game draws/eligibility end-to-end; negative-score tests confirm all-status-zero finalizes `excluded/no_selected_games` with null weekly beat, never a fabricated opportunity.
- Forecast ranges/history/current-week counts remain unaffected; `service.player_view` tests compare mixed/coverage-selected views to the base view for equal `weekCounts`, `weekScheduleCoverage`, `games` and `results`.

### API/docs/OpenAPI

- `fantasy_projections/openapi.json` (OpenAPI `3.1.0`, 11 paths, 29 component schemas) adds `GameSetCoverage` (41 properties; required schema/semantics/source/requested/usable/selected/omitted/omittedByReason/reasonCodes/counts/status/coverageStatus/complete/partial/probabilityStatus) and `GameSetOmission` (`gameId`, `reason`, `detail`), expands `WeeklyPathComparison` additively with coverage fields and `gameSetCoverage: {$ref: GameSetCoverage}`, and documents player/roster/gameIds coverage descriptions while leaving existing required comparison fields and HTTP paths unchanged. JSON parses, all 28 local `$ref`s resolve, and the dedicated OpenAPI/docs regression test passes.
- `README.md` and `usage.md` document the coverage shape, schema/semantics versions, reason vocabulary, partial semantics, status-zero separation, roster not-applicable behavior, saved decision compatibility/immutability and the path-version seam.
- `fantasy_projections/__main__.py` `read_options` preserves raw comma-separated `gameIds` order/duplicates (10-digit IDs, up to 15 tokens) for CLI comparison declarations.

## 5. Shared fixture publication

Published **synthetic-only** fixture package:

`/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-goal-corrective-shared-20261221-022627/fixtures/a19a/`

- `game_set_coverage_fixture.json` — `a19a-game-set-coverage-fixture-1`; synthetic markers `syntheticOnly: true`, `notRealEvidence: true`, `syntheticRecordsOnly: true`; contract field/reason lists, classification priority, OpenAPI schema property lists, 13 comparison cases (all 13 verified against current track code), baseline decision identity/odds case, weekly parity expectations.
- `README.md` — contract rules, consumer obligations, handoff notes for A19b/A18b/A10 and verification commands.
- `SHA256SUMS` — hashes of the other two files (verified with `sha256sum -c SHA256SUMS` from inside the package):
  - `README.md` `18c111192efdfd4d797ca433c199ab469bdc4c3485a5ab51baf1745b50cb25b7`
  - `game_set_coverage_fixture.json` `1d002c0a11b2d489b8bd8defde2f2348652190e0bf8d7038410c21ed6a90546a`
  - `SHA256SUMS` `65abce882d67ee560e7dc20c1051095dcd6057f0790f52c18fce36b7e7067612`

Shared root `SHA256SUMS` still verifies (`sha256sum -c SHA256SUMS` in the shared root passed); shared `README.md`/root manifest were not edited per write constraints (only `fixtures/a19a/` was created outside the track).

## 6. Commands and results

All Python commands used pinned venv `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python` and `OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2` with track cwd and `PYTHONPATH=.` unless noted.

- **Targeted regression suite (49 tests):** `python -m unittest fantasy_projections.test_game_set_coverage fantasy_projections.test_projections.LockInDecisionTest fantasy_projections.test_form_replay.WeeklyEventTest fantasy_projections.test_form_replay.DecisionAuditTest fantasy_projections.test_thresholds.ThresholdServiceApiCliTest fantasy_projections.test_thresholds.ThresholdOpenApiDocumentationTest` → `Ran 49 tests in 5.289s`, `OK`.
- **New A19a module (17 tests):** `python -m unittest fantasy_projections.test_game_set_coverage -v` → 17 tests, `OK`.
- **Full suite (490 tests):** all 18 test modules (`test_advanced_stats`, `test_form`, `test_form_replay`, `test_game_set_coverage`, `test_lead_calibration`, `test_ml_components`, `test_ml_components_real`, `test_ml_counts`, `test_ml_direct`, `test_ml_ensemble`, `test_ml_features`, `test_ml_forest`, `test_ml_minutes`, `test_ml_replay`, `test_ml_shooting`, `test_projections`, `test_replay_origin`, `test_thresholds`) → `Ran 490 tests in 39.988s`, `FAILED (failures=1)`. The sole failure is the pre-existing `test_form_replay.ReplayRunnerTest.test_run_replay_short_circuits_unavailable_holdout_without_fitting` (`predeclaration.sha256Matches` false), independently reproduced on the untouched baseline tree. `test_ml_components_real` requires Part II fitted head artifacts under `implementation/artifacts/part2/...` that are absent in the isolated track; the full-suite run temporarily symlinked the read-only main `implementation/artifacts` into the track, `test_ml_components_real` passed all 6 tests (`Ran 6 tests in 0.130s`, `OK`), and the temporary symlink was removed immediately after the run.
- **Syntax check:** `python -m py_compile fantasy_projections/game_sets.py fantasy_projections/model.py fantasy_projections/service.py fantasy_projections/lock_in.py fantasy_projections/form_replay.py fantasy_projections/weekly_validation.py fantasy_projections/__main__.py fantasy_projections/test_game_set_coverage.py` → exit `0`.
- **OpenAPI validation:** JSON parse + local `$ref` resolution script → `openapi 3.1.0`, `paths 11`, `schemas 29`, `GameSetCoverage` 41 properties, `GameSetOmission` required `[gameId, reason, detail]`, all 28 local refs resolved; fixture comparison cases script verified all 13 cases.
- **Fixture integrity:** `cd .../fixtures/a19a && sha256sum -c SHA256SUMS` → both `OK`; shared root `sha256sum -c SHA256SUMS` → all existing published files `OK`.
- **Patch dry-run:** `patch -p1 --dry-run < .../implementation/goal-corrective-a19a-patch-20261221T172404Z.diff` against baseline source copies → clean exit `0`.
- **Database integrity:** baseline DB and main DB SHA-256 values recorded above match after tests; no writes to either DB.
- **Temp cleanup:** all `/tmp/opencode/a19a*` scratch files (fixture generator, suite logs, patch check copies, probe outputs) removed before handoff.

## 7. Blockers and handoffs

- **Blockers:** none for A19a scope. The only full-suite failure is pre-existing and baseline-confirmed; `test_ml_components_real` needs read-only main artifacts in a complete integration tree.
- **A19b — exact independent weekly probability:** consume `lockin-game-set-coverage-1` and the preserved requested/usable/omitted/`probabilityGameIds`/status-zero separation. Implement exact empirical-CDF strict probability `P(max draw > s) = 1 - product F_i(s)` with stable log-product and documented maximum-quantile convention; increment path version for any changed output convention and update probability fixtures while preserving saved decision distributions/IDs and coverage fields. A19a fixture probability values are baseline compatibility outputs, not final A19b exact values.
- **A18b — as-of finalization:** keep append-only result payloads and immutable saved odds/decisions; carry original requested/eligible set and coverage/grading availability (`grading_coverage`, `decision_coverage_fields`) through as-of resolution. Do not recompute saved probability/evidence at a later cutoff; preserve `gameSetCoverage` schema/semantics and provenance `gameSet` summary.
- **A10 / weekly checks:** compare player/roster/record/replay on the same requested/usable/omitted sets and reason vocabulary, verify coverage status/reason counts and unchanged forecast ranges/week counts, and report selection-stage `excludedGameSetReasons` separately from usable-case coverage. Treat fixture cases as synthetic-only and exclude them from real evidence/release gates.
- **A17a/A18a seam:** official status-zero remains separate from DNP/missing-final contracts; weekly/monthly grading keeps missing final pending, verified DNP excluded and never scored as zero, and existing legacy exclusion strings/shapes unchanged.
