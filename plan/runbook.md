# Fantasy Projections runbook

The Python module provides the forecast job, a local JSON API, and a CLI. The published model uses verified quarter splits and recent role for a full-game shooting simulation. Player lookup also returns an optional role-and-form summary that separates playing time, opportunity/production rates, persistent efficiency, and latest-game surprise, with conditional scenarios; it does not change default forecasts or Lock-In odds. A chronological replay compares a structured model, shared historical-draw blends, and a shrunk matchup adjustment. It gates matchup and calibration candidates before publication and returns the coverage and error on its final date block. Games enter the quarter model only if reconstructed minutes and shooting counts match the archived player box score. The API reports usable games and fourth-quarter minutes. Weekly score comparisons keep independent played-game outcomes as the default and now also report `weeklyBestIfPlays` quantiles and `pathModelVersion`; the shared-role path challenger (`weekly-lockin-shared-role-1`) is evaluated in a predeclared point-in-time replay and remains experimental after failing the holdout gate, so default Lock-In odds are unchanged. Player history adds `weeklyHighs.byQualifyingGames`, floor-sensitivity and verified schedule counts, plus a last-eight-versus-preceding-twenty `roleComparison` with pooled role-prior evidence. The optional joint rank-reordering candidate (`joint-rank-reorder-1`) and archive opportunity features (`opportunity-events-1` / `opportunity-rates-1`) are evaluated with point-in-time replays and do not change default forecasts. Player forecasts and history also expose inclusive threshold attainment (`thresholdStats`): full-game conditional P(FPTS ≥ 20/22/25/30) and P(minutes ≥ 25/30) from the saved final simulated lines, with configurable thresholds and historical hit rates; strict Lock-In `FPTS > scoreToBeat` odds remain separate.

[Planning and tasks](../plan/README.md) · [Pipeline map](../plan/directory.md) · [Regression tests](../tests/README.md) · [Implementation records](../implementation/README.md)

## Local files

Set up a Python environment with the dependencies in [requirements.txt](../requirements.txt). For saved forecasts in a fresh checkout, restore a local SQLite database under `data/` or provide its path with `--db`. Backup databases and the large historical archive ZIP are stored separately from Git. Tests that use those retained inputs need local copies.

## Run

Run these commands from `fantasy-projections/` inside the Fantasy workspace. Use Python 3.10 or later with the dependencies in [requirements.txt](../requirements.txt), plus Poppler's `pdftotext` for official injury reports.

```sh
python3 -m model leagues --username aetherxt --season 2026
python3 -m model refresh --league 1411448359499075584 --username aetherxt
python3 -m model serve
```

The local API binds to `127.0.0.1:8791`. Reads use the last saved refresh. An explicit CLI refresh or JSON POST starts a new update.
The API contract is served at `GET /api/v1/openapi.json`. [LLM usage instructions](../usage.md)

| Request | Output |
| --- | --- |
| `GET /api/v1/leagues?username=aetherxt&season=2026` | Public Sleeper NBA league discovery |
| `POST /api/v1/leagues/1411448359499075584/refresh` with JSON `{"username":"aetherxt"}` | New forecast revision |
| `GET /api/v1/leagues/1411448359499075584/rosters/7/projections` | Roster forecast for the rest of this matchup week and next |
| `GET /api/v1/leagues/1411448359499075584/players/search?q=Jamal%20Murray` | NBA player matches |
| `GET /api/v1/leagues/1411448359499075584/players/1627750/projections?scoreToBeat=22` | Individual forecast, conditional weekly comparison with `weeklyBestIfPlays` and `pathModelVersion`, optional `form` role-and-form summary, and inclusive `thresholdStats` (`fptsThresholds`/`minutesThresholds`) |
| `GET /api/v1/leagues/1411448359499075584/players/1627750/history?lastN=10&window=teamGames` | Historical games, DNP labels where verified, weekly highs with qualifying-game buckets/floor variants/verified schedule counts, `roleComparison` recent-versus-prior windows, and appearance/team-game `thresholdStats` (`fptsThresholds`/`minutesThresholds`) |
| `GET /api/v1/leagues/1411448359499075584/evaluation?rosterId=7&minimumLeadHours=3` | Accuracy of stored pre-tip revisions with at least three hours of lead time |
| `GET /api/v1/leagues/1411448359499075584/scorecard` | Persistent prospective Lock-In scorecard with strict beat scoring, interval coverage/width and lead-time buckets |
| `GET /api/v1/leagues/1411448359499075584/schedule?season=2026` | Stored schedule revisions, matchup-week boundaries and resolved game week assignments |

The forecast query accepts `from`, `to`, `asOf`, `week`, `gameIds`, `scoreToBeat`, `fptsThresholds`, and `minutesThresholds`. Use a comma-separated list of NBA game IDs (10 digits, up to 15 tokens) to limit the score comparison; the complete requested set, including duplicate tokens, is resolved into requested/usable/omitted coverage rather than silently dropping missing IDs. `asOf` selects from saved forecast revisions within the retention window. History uses the recorded line version known at the selected revision. Score comparisons assume the listed games are eligible and report that assumption. A verified Doubtful or Out designation yields zero FPTS and zero beat probability for that game. The threshold parameters are comma-separated inclusive (`>=`) lists; defaults are `20,22,25,30` for FPTS and `25,30` for minutes. FPTS thresholds may be negative or fractional; minutes thresholds must be finite and non-negative. Values are validated (NaN/infinite, empty tokens and negative minutes reject with HTTP 400/CLI error), duplicates are removed in input order, and at most 50 thresholds are allowed per family. Omitting them keeps the defaults and does not alter existing comparison behavior. CLI equivalents are `--fpts-thresholds` and `--minutes-thresholds` on `projections`, `player-lookup`, and `player-history`.

Weekly Lock-In comparisons preserve `week`, `scope`, `dependence`, `selectedGameIds`, `missingGameIds`, `pBeatsScoreIfPlaysSelectedGames`, and per-game odds while adding `weeklyBestIfPlays` (`p10`, `p25`, `p50`, `p75`, `p90`) and `pathModelVersion`. Empty or unavailable selected sets yield `null` weekly-best quantiles and weekly probability; a single usable game inherits that game's conditional draw distribution and exact beat probability. The default uses `weekly-lockin-independent-2` (exact product empirical CDF, no Monte Carlo sampling, `probabilityMethod: "exact_empirical_cdf"`) and `dependence: "independent_played_game_draws"`; single-game weeks preserve linear type-7 marginal quantiles while multi-game weeks use `max_empirical_cdf_left_inverse`. Saved `weekly-lockin-independent-1` decisions retain immutable Monte Carlo odds and are graded as issued. The experimental shared-role challenger (`weekly-lockin-shared-role-1`, `dependence: "shared_role_weekly_paths"`) preserves each game's marginal while coupling games through one shared role/workload Gaussian-copula factor (rho 0.40); it is available only for replay/evaluation and does not change the default.

Game-set coverage (`lockin-game-set-coverage-1`, semantics `lockin-game-set-semantics-1`) is shared across player/roster comparison responses, saved decision odds and decision rows/finalization, and weekly replay/evaluation. Every comparison item reports `requestedGameIds`/`requestedGameIdsRaw`, `requestedGameSetSource` (`explicit` or `implicit`), `usableGameIds`, `selectedGameIds`, `omittedGameIds`, `omitted` entries (`gameId`, `reason`, `detail`), `omittedByReason`, category ID lists (`officialStatusZeroGameIds`, `ineligibleGameIds`, `unavailableGameIds`, `absentDrawGameIds`, `invalidDrawGameIds`, `wrongWeekGameIds`, `dateFilteredGameIds`, `notApplicableGameIds`, `unrecognizedGameIds`, `playerForecastUnavailableGameIds`), `duplicateGameIds`, `coverageStatus` (`complete`, `partial`, `unavailable`, `empty`), `complete`, `partial`, `probabilityStatus` (`available` or `unavailable`), `probabilityGameIds`, and the versioned `gameSetCoverage` object with counts and `reasonCodes`. `missingGameIds` preserves existing compatibility while excluding official status-zero, not-applicable and duplicate IDs and including unavailable, absent/invalid-draw, wrong-week, date-filtered, unrecognized and player-forecast-unavailable IDs. Absent draws under an assumed-playing basis no longer disappear. Partial coverage returns the usable-subset odds alongside explicit `partial: true`/`coverageStatus: "partial"`; an all-omitted set returns `unavailable` with null weekly probability and quantiles. Official Doubtful/Out (`official_status_zero`) remains a separate status rule with per-game `pBeatsScoreIfPlays = 0`, is never modeled as a played-game draw or an eligible opportunity to beat a negative score, and is reported separately from unavailable draws. Roster lookups may share requested game IDs across players: unavailable games for other players are reported as `not_applicable_to_player` instead of failing valid player rows. Forecast ranges, history and `weekCounts` are unaffected by comparison selection. Saved decision odds, distributions and decision IDs are preserved; additive coverage fields are stripped from decision identity hashing, and grading carries the original requested/eligible set and availability overlay into results. The current independent probability path version is `weekly-lockin-independent-2` (exact product empirical CDF); legacy `weekly-lockin-independent-1` decisions keep their immutable saved odds/distributions and are graded with their saved probability. See the OpenAPI `GameSetCoverage` and `GameSetOmission` schemas.

History adds `weeklyHighs.byQualifyingGames` buckets `one`, `two`, and `threePlus` (each with nullable `median` and `weeks`), per-week `scheduledGames`, `playedGames`, and `qualifyingGames` where available (with `scheduleVerified` and `scheduleSource`), `floorSensitivity` rules (`default`, `percent50`, `percent70`, `fixed10`, `fixed15`, `fixed20`), `restrictionExclusions`, and `scheduleCoverage`. Wider weekly/role aggregates (`c15b-history-aggregates-1`) resolve all cutoff history through the shared result/scoring evidence and C09/C15a/C17 seams: `weeklyHighs.median`/`medianTwoPlus`/`byQualifyingGames`/`floorSensitivity` include only authoritative complete weeks (`weeklyHighComplete=true`); a completed week with any potentially qualifying provisional, pending or unavailable-score appearance has `high: null`, explicit `weeklyHighReason`/`weeklyHighReasons`, `diagnosticHigh`, `provisionalHigh`, `authoritativeObservedLowerBound`, `missingOrProvisionalCount` and game IDs, while top-level `diagnosticMedian`/`diagnosticWeeks`/`diagnosticByQualifyingGames` and `incompleteEvidenceWeeks` report separately labelled estimates. Verified DNP/injury absences and C17 cutoff-applicable minute restrictions are excluded from qualification and the prior-minute floor while `verifiedPlayedGames`/`verifiedDnpGames`/`scheduledGames`/`teamScheduledOneGame` preserve true one-game weeks versus injury-short weeks. `roleComparison.recent`/`prior` select verified played appearances and separate authoritative and provisional FPTS totals/rates with matched cohort minutes (`scoreCohorts`, `authoritative*`, `provisional*`, `unavailableScore*`); unavailable score never crashes, becomes zero or distorts per36, and `perStat`/`conversion` report valid individual count samples with explicit denominators. Timestamped `minutes_cap`/`minutes_restriction` role events known by the selected revision exclude affected appearances from qualification and are marked on game rows with `minutesRestricted` and `restriction`. `roleComparison.recent` uses the last 8 played appearances and `roleComparison.prior` the immediately preceding 20, with no overlap and the selected revision cutoff; each window reports sample sizes, minutes, starts, status-known and missing-starter counts, minutes-weighted FPTS per 36 (also `fptsPer36`), and explicit `coverage`/`missingCoverage` reasons. `pooledPrior` and `observedVersusPooled` report cohort-versus-league prior rates and observed exposure/attempt weighting (240 exposure for rates, 250 attempts for conversion); older snapshots reconstruct the pooled catalog read-only from their point-in-time rows.

Individual player lookups include an optional top-level `form` object on saved revisions created by a refresh with the form model. It contains baseline and evidence periods with exposure counts, playing-time state probabilities and changes, fast opportunity/production rates, slow shooting/count efficiency, a pregame latest-game surprise breakdown, and conditional scenario FPTS distributions for prior role, current role, and (only when the efficiency gate passes) updated efficiency. `latestGame.fpts` uses the shared scoring evidence contract: authoritative rows keep numeric `actual`, provisional discipline rows report `actual: null` with `provisionalActual`/diagnostic tails, and unavailable or invalid score rows return null `actual` with explicit missing/invalid inputs without crashing. Legacy saved form summaries lacking scoring metadata are labelled `scoringEvidenceStatus: unavailable_legacy_saved_summary`, `legacySavedSummary: true` and not silently certified. The parts stay separate rather than forming a composite score. `form` is explanation-only: it does not alter default forecasts or Lock-In odds. It is updated only on an explicit refresh, older `asOf` snapshots omit it, and roster projections do not embed it. See Role and form player lookup.

The model tests Gamma–Poisson count forecasts for offensive and defensive rebounds, assists, turnovers, blocks, and steals. It verifies play-by-play credits against final box-score totals for each stat. The model estimates rates per minute and pools quarter rates toward the player's full-game rate, with stronger pooling for blocks and steals. Time on the court and a shared pace draw carry through to the full-game totals. A chronological replay compares each stat with the historical game bootstrap. Independent release checks for box-score stats and league fantasy scores mean the two outputs can use different draws. The API reports the active count models in `quarterModeledStats` and `fantasyScoreQuarterModeledStats`, with eligible history in `verifiedQuarterCountGames`. `statsIfPlays.reb` adds offensive and defensive rebounds in each draw before calculating quantiles. `rareEventOddsIfPlays` reports the chances of at least one and at least two blocks or steals.

A fast point-in-time role state (`role-hmm-4`) estimates each player's recent workload and start probability from dated, timestamp-filtered role events and uses them to reweight verified historical donor games faster than the slower shooting and per-minute rate models. Reconciled closing-stint as-of features also let the structured quarter simulator mix pregame close and lopsided branches (`closing-scenario-2`), with overtime handled separately and closing usage learned on its own 21-day elapsed-day clock. Closing scenarios apply only to the structured quarter component; empirical rows in a calibrated blend are unchanged, and an all-empirical blend reports `CLOSING_EMPIRICAL_BLEND_ONLY`. Full-game forecasts expose `roleModel`, `closingScenarios`, `historicalBlendWeight` and diagnostic `reasonCodes`; player lookup adds `form.closing` when reconciled closing features exist. The published model version is `quarter-role-closing-6`. See Second pass: faster role learning and closing scenarios.

```sh
python3 -m model projections --league 1411448359499075584 --roster 7 \
  --fpts-thresholds 20,22,25,30 --minutes-thresholds 25,30
python3 -m model player-lookup --league 1411448359499075584 --name "Jamal Murray" \
  --fpts-thresholds 22 --minutes-thresholds 25
python3 -m model player-history --league 1411448359499075584 --player 1627750 \
  --last-n 10 --window teamGames --fpts-thresholds 20,22,30 --minutes-thresholds 25,30
python3 -m model backtest --league 1411448359499075584 --player 1627750 --games 20
python3 -m model backtest --league 1411448359499075584 --games 16 --lead-days 7
python3 -m model evaluate --league 1411448359499075584 --roster 7 --minimum-lead-hours 3 --threshold 22
python3 -m model scorecard --league 1411448359499075584 --roster 7
python3 -m model role-event --player 1627750 --type minutes_cap \
  --effective-date 2026-12-18 --known-from 2026-12-17T10:00:00+00:00 \
  --end-date 2026-12-19 --note "documented cap"
python3 -m model lock-in import-evidence --file evidence.json
python3 -m model lock-in list-evidence --source sleeper_verified
python3 -m model schedule migrate
python3 -m model schedule import-fixture \
  --file model/fixtures/task5/schedule_contract.json \
  --league 1411448359499075584
python3 -m model schedule show --league 1411448359499075584 --season 2026
python3 -m model maintenance --league 1411448359499075584 --roster 7 \
  --retention-days 14 --dry-run
python3 -m model maintenance --league 1411448359499075584 --roster 7 \
  --retention-days 14
python3 -m model.form_validation --db data/player-projections.sqlite3
```

To use the existing dashboard, leave the Python API running and run `npm --prefix ../fantasy-web run dev` in a separate terminal from `fantasy-projections/`. Its Player Projections panel finds a league by username, requests refreshes, shows the saved roster and individual forecasts, and supports score comparisons and history. The dashboard forwards only the projection endpoints to the loopback service. Set `FANTASY_PROJECTIONS_PORT` for Next.js if the Python API uses a different local port.

## Storage and validation

The default database is `fantasy-projections/data/player-projections.sqlite3`. Use the CLI's global `--db` option or `FANTASY_PROJECTIONS_DB` to change it. The job processes raw Parquet in a temporary directory, then keeps compact player-game records, verified quarter aggregates, compressed forecast snapshots, and schedule revisions with validated matchup-week boundaries. Snapshots retain the latest 24 revisions per league and roster. Historical archives with validated quarter data are reused from the database. The project reads shared schedule, Sleeper, and player-name inputs from the surrounding Fantasy workspace. Never import fixtures into the production database; use a temporary copy and see Task 5 schedule and grading for the exact fixture/import commands.

Refresh reports each source's freshness. The archive supplies reconciled quarters and team-level pace and defense. Newly completed games can use official NBA final box scores until the archive catches up on quarter data. If the official schedule or injury index is unavailable, the service can use a saved schedule, a recent official report PDF, or dated report rows from the archive. Missing report coverage is shown as unknown. Use `--offline` with a local archive directory for integration tests. The importer expects `fantasy-{table}-{seasonEndYear}.parquet` files, such as `fantasy-player_game_logs-2027.parquet`. Use `--injury-report FILE` to check a specific official PDF.

Player lookup form state is stored compactly in `form_states` (compressed summary, form version and state hash) and snapshots carry a `forms` mapping; documented dated role inputs live in `role_events` and are entered with the `role-event` CLI. Old form states are pruned to retained snapshot timestamps (or older than the earliest retained snapshot when no pending-decision snapshot is protected); snapshots protected for pending Lock-In decisions keep their matching form state. Refresh fits the role HMM and role priors once per cutoff; reads never refit or call the network. The evaluation command `python3 -m model.form_validation` tunes update speeds on the development block, then reports rolling rate scores, role persistence and alert precision/recall, efficiency alerts, latest-game surprise calibration, and next-game/week scenario comparisons against the raw current model.

The retrospective backtest uses rolling forecast dates, played-game histories and fixed league scoring. It reports CRPS, median MAE, IQR coverage and score-threshold Brier score. Beat grading uses the Lock-In rule `FPTS > scoreToBeat` everywhere, and retrospective validation plus direct evaluation test a small league-scaled score grid chosen from earlier data available at the cutoff. It cannot recreate injury and roster reports that were not archived. Prospective evaluation selects the latest eligible pre-tip revision per player-game, roster, model and scoring version from retained snapshots and persisted inputs after applying the lead-time cutoff, then applies that revision's status exclusion and resolves the actual game date/week and effective tipoff from stored schedule revisions. It grades that forecast against a verified result and reports the sample by model version. Requested refreshes persist compact revision inputs and scorecard rows before old snapshots expire, including excluded status revisions with their issue time so a newer `official_status_zero` suppresses older played forecasts before and after expiry; latest-status selection across rescheduled dates occurs before scorecard `from`/`to` date filtering. Pending inputs survive until finals arrive, resolved NBA roster IDs are required for grading, threshold grids freeze at the earliest forecast cutoff from history available then including earlier box-score revisions known by the cutoff, and model comparisons search retained eligible revisions with a bounded sorted lead-window search (not a Cartesian product) for a common issue origin or leads within 24 hours, reporting selected normalized UTC origin times, min/max lead and spread, matched counts and exclusions by scoring configuration (`matchedComparisons` and `matchedComparisonCoverage`), while individual summaries keep the latest eligible revision. Scoring-version identity is preserved in versioned arrays (`brierByScoringModel`, `expiredDrawByScoringModel`, `coverageByScoringModel`), which distinguish complete, partial (`partial_draws_expired`) and fully expired (`draws_expired`) samples; model/scoring convenience maps are retained only when exactly one scoring version is present and are null with an unavailable-ambiguous status marker otherwise. Scorecard output includes strict beat Brier and reliability, CRPS, 50%/80% interval coverage and width, near-tip/2–4-day/5+-day buckets and week-block bootstrap uncertainty. Prospective figures are sparse until enough live results accumulate. See First pass: strict Lock-In scoring and the prospective scorecard and Task 5 schedule and grading.

### Schedule revisions and one-game weeks

The idempotent schedule migration owns `schedule_revisions` (source, `knownFrom`, season, revision ID, payload hash and compressed payload) and `matchup_week_boundaries` (league, season, week, start/end timestamps, source, verification status and revision ID). `resolve_game` and refresh lookups choose the newest schedule or boundary revision known by the forecast cutoff. The NBA parser preserves leading-zero `gameId` values, scheduled tipoffs, game status and postponement markers instead of dropping games; a verified actual start is populated only from an official record field and is `null` when only the scheduled time is known. Boundary validation requires positive unique weeks, timezone-qualified UTC-normalized timestamps and contiguous start-inclusive/end-exclusive intervals, rejecting gaps, overlaps and mismatches. Only an explicit local transcription marked `sleeper_matchup_calendar` can be verified; synthetic, imported fallback and provisional boundary weeks stay unverified and are labelled `sleeper_matchup_boundaries_provisional` (or `nba_schedule_week`).

New snapshots carry `scheduleVersion`, and forecast games carry `tipoff`, `weekAssignmentSource` and `weekAssignmentVerified`. Older snapshots remain readable with their saved week/date/tipoff; player lookup defaults missing fields to `saved_snapshot_week`/`false`. Each player lookup also includes `weekCounts`, which separates a team scheduled for one game (`teamScheduledOneGame`), a single qualifying appearance in a longer schedule (`singleQualifyingAppearance`, still tentative) and one eligible forecast remaining (`oneEligibleGameRemaining`), with scheduled/played/missed/qualifying counts and the bounded 60%-of-median 10–20 minute floor. With one usable forecast the weekly Lock-In probability inherits that game's conditional beat probability; the number of scheduled games does not change an individual game forecast.

Grading resolves the actual game date/week and effective tipoff from stored schedule revisions, recalculates pre-tip lead from the saved `issuedAt`, and excludes forecasts issued at or after the resolved tipoff. When only a scheduled time is known it uses that time as a fallback and reports timing as unverified; an unresolved postponement/reschedule is marked `rescheduleUnresolved` and excluded from grading (`unverifiedTimingExcluded`). The scorecard resolves the latest eligible status revision across all dates before applying `from`/`to` date filters, so an updated status on a rescheduled date suppresses an older dated record. Fixture commands and handoff details are in Task 5 schedule and grading.

### Weekly paths, weekly highs, and role comparison

Task 6 ships contract-shaped regression fixtures under `model/fixtures/task6/`: `schedule.json` (verified boundaries, a one-game week, a cross-week postponement, and an unknown tipoff), `decisions.json` (task 4 decision fields plus saved odds and an unresolved final), and `predeclared_criteria.json` (frozen eligible cohort, dates, coverage, and gate margins). `player_outputs.load_schedule_fixture(path)` loads the schedule for pure history calls, or pass the path to `service.player_history(..., schedule=path)`; `weekly.decisions_fixture(path)` loads the decision fixture.

Exact independent weekly probability (`weekly-lockin-independent-2`, `probabilityMethod: "exact_empirical_cdf"`) replaces the finite Monte Carlo independent weekly path. For eligible played games with empirical draws, let `F_i(s) = count(draw <= s) / N`; the strict weekly beat probability is `P(max draw > s) = 1 - product_i F_i(s)` using a stable log product and exact 0/1 endpoints in `O(n log n)` time, with no Monte Carlo sampling in the default independent path (for example draws `[10,20,20,30]` and `[20,40]` at `20` give `1 - (.75 * .5) = 0.625`). Single-game weeks inherit the marginal beat probability and preserve historical linear type-7 `weeklyBestIfPlays` quantiles (`weeklyBestQuantileConvention: "linear_type7_marginal"`); multi-game weeks compute exact weekly maximum quantiles as the lower generalized inverse of the product empirical CDF on the sorted union of available score support (`max_empirical_cdf_left_inverse`, smallest support value with `F_max(x) >= p`, rounded to 2 decimals). The experimental shared-role challenger (`weekly-lockin-shared-role-1`) keeps its seeded Gaussian-copula simulation and separate gate unchanged. Existing saved decision odds/distributions remain immutable: decisions issued before the version bump keep `weekly-lockin-independent-1` and are graded against their original saved probability, while newly recorded decisions use `weekly-lockin-independent-2` and expose `savedProbabilityPathVersion`/`probabilityMethod` in finalization evidence.

The shared-role weekly-path replay is standalone and opens the supplied database read-only. Run it on a temporary copy of the saved database:

```sh
tmpdir=$(mktemp -d "${TMPDIR:-/tmp}/fantasy-projections-task6.XXXXXX")
cp data/player-projections.sqlite3 "$tmpdir/db.sqlite3"
python3 -m model.weekly_validation --db "$tmpdir/db.sqlite3" --league 1411448359499075584
rm -rf "$tmpdir"
```

In the integrated workspace the replay reads stored Task 5 schedule and matchup-week boundary revisions with the Task 5 point-in-time resolver when present (unverified or synthetic boundaries stay labelled unverified), and summarizes real Task 4 `lock_in_decisions`/`lock_in_decision_results` read-only without admitting decisions into the historical player-week gate cohort. When those tables/revisions are absent it falls back to provisional saved-schedule NBA week grouping and reports the decision log unavailable. The predeclared criteria artifact and gate remain unchanged. On the integrated verification copy with the Task 5 synthetic schedule/contract fixtures imported and two real Task 4 decisions recorded, grouping was `task5_schedule_resolver_boundaries` (1,230 games resolved, 7 revision games overlaid, 1 unresolved reschedule, synthetic boundaries `verified: false`); the holdout sample was 477/480 usable (week 8 = 238, week 9 = 239), independent Brier `0.101549` vs shared-role `0.100302` (gain `0.001247`), CRPS `2.879131` -> `2.849627`, bootstrap `[0.000535, 0.001963]` (point `0.001249`), and the gate still failed (`KEEP_INDEPENDENT_DEFAULT_SHARED_ROLE_EXPERIMENTAL_GATE_NOT_PASSED`). The decision-log summary listed 2 pending decisions (2 with `weeklyBestIfPlays`) and did not alter the gate.

The predeclaration was frozen at `2026-12-19T11:14:58Z` (`sha256 bfba5c1dbf1086ba67233fb967337ee4e5722e3c56ed46b5f683f03cf39adae1`) before opening the holdout. On the frozen baseline copy, development weeks 1–7 yield 1,608 usable cases from 1,680 selected (95.71%) and holdout weeks 8–9 yield 475 usable cases from 480 selected (98.96%; week 8 = 236, week 9 = 239). Holdout mean strict-beat Brier over the frozen thresholds (`10.6`, `16.5`, `19.95`, `22.35`, plus reference `22.0`) is `0.104439` for independent paths and `0.103121` for shared-role paths, a gain of `0.001319` that is below the predeclared `0.002` margin. The paired week-block 95% bootstrap interval is `[0.000000, 0.002654]` (point `0.001327`, 2,000 resamples, seed `20261219`), so its lower bound is not above zero. Weekly-best CRPS improves from `2.954990` to `2.925107` (change `-0.029883`, within the `0.005` worsening tolerance), and coverage checks pass. The gate therefore fails: independent played-game paths remain the published default and `shared_role` stays experimental. Full metrics, limitations, and the shared-file acceptance checklist are in Task 6 weekly player outputs.

Integration notes: `weekly.py`, `player_outputs.py`, `weekly_validation.py`, and the Task 6 fixtures/tests are merged with additive changes to `model.py` (`comparisons`, `history`), `service.py` (snapshot payload `rolePriors`, point-in-time history reads, optional `path_model`), `openapi.json`, `README.md`, and `usage.md`. No Task 6 table migration is required: weekly highs and role comparison read existing tables, and `rolePriors` is an optional snapshot payload field with a read-only reconstruction fallback for older snapshots. Existing `player-lookup` and `player-history` commands/endpoints return the new fields automatically. The replay command is `python3 -m model.weekly_validation --db PATH [--league LEAGUE]`; it reads Task 5 schedule/boundary revisions and Task 4 decisions read-only when present and falls back to provisional saved-schedule grouping otherwise. The Task 5 fixture schedule/contract data and Task 4 records used for integrated validation are reproducible from their reports and fixture commands; keep real imported revisions unverified unless authoritative Sleeper boundary sources are supplied.

### Player threshold and downside statistics

Forecast games include `thresholdStats` (`version: "threshold-stats-1"`, `basis`, `operator: ">="`, `scoringVersion`, `modelVersion`, `issuedAt`, `draws`, `source`, `coverage`, `coverageReason`, `fixedThresholds`, `fpts`, `minutes`, and compact `distributionEvidence`). Probabilities are computed from the same post-calibration weighted/resampled final simulated lines that produce `projectedFpts` and `minutesIfPlays`, using the same league scoring version; they are never estimated from published quantiles. Each family reports `p10`–`p90`/`quantiles` and threshold entries with `threshold`, `operator`, `hits`, `probability`, `rate`, `draws`, `sampleSize`, `available`, and `source`. Attainment is inclusive (`FPTS/minutes >= threshold`) and is explicitly separate from strict Lock-In `FPTS > scoreToBeat`: for example, final draws `[20,22,22,25]` give `P(FPTS >= 22) = .75` while `P(FPTS > 22) = .25`. A single draw returns exact 0/1 probabilities.

Official Doubtful/Out (`official_status_zero`) forecasts keep deterministic zero FPTS: FPTS threshold probabilities are 1 for thresholds `<= 0` and 0 above, with `basis: "official_status_zero"` and top-level `draws: 0` (deterministic FPTS threshold entries report `draws`/`sampleSize` 1 and `deterministic: true`); played-game minutes are not meaningful, so every minutes threshold is `null` with reason `OFFICIAL_STATUS_ZERO_MINUTES_UNAVAILABLE` and overall coverage `partial`. Unavailable forecasts return explicit `FORECAST_UNAVAILABLE`/`UNKNOWN_FORECAST_BASIS` gaps instead of zeros.

Issued forecasts also retain compact fixed-threshold evidence: the default thresholds and compact distribution summaries (counts/min/max/quantiles, never raw draws) are saved with issue time, model/scoring version and basis, and persisted in `scorecard_inputs.threshold_stats` so standard attainment remains readable after full draws expire. When serving a saved forecast, exact draws take precedence and support custom thresholds. If draws are absent or expired, only stored fixed thresholds are returned with `source: "stored_fixed_thresholds"` and `fixedThresholdEvidenceOnly: true`; custom or missing thresholds return `probability: null` with explicit reasons (`THRESHOLD_NOT_IN_STORED_FIXED_EVIDENCE_DRAWS_EXPIRED`, `DRAWS_EXPIRED_FIXED_THRESHOLD_EVIDENCE_ONLY`, `MINUTES_DRAWS_NOT_SAVED_OR_EXPIRED`, `MINUTES_DRAWS_NOT_SAVED`, or `FORECAST_THRESHOLD_EVIDENCE_UNAVAILABLE` for old snapshots). Quantiles are never used to infer exact probabilities. New forecasts keep `thresholdStats` on snapshots without changing default projections or weekly Lock-In odds.

Player history (C15a, `history-game-window-1`) separates actual appearance participation, scorable outcomes and metric denominators. `lastN` appearance membership is selected by verified played identity and chronological order, not by authoritative score availability: a verified played row with an incomplete/invalid required scoring field or unverified discipline occupies its appearance position, retains verified minutes, starter and usable box fields, and reports `scoreStatus: "unavailable"` or `"provisional"` with null `fpts`/`provisionalFpts` rather than becoming absent or zero. Additive fields on games are `participationStatus` (`verified_played`, `verified_dnp`, `pending_missing_unknown`), `scoreStatus` (`authoritative`, `provisional`, `unavailable`, `not_applicable`, `pending_missing_unknown`), `scoreAvailable`, `authoritativeFpts`, `provisionalFpts`, `boxScoreStatus`/`boxScore` usable fields, `missingScoringInputs`/`invalidScoringInputs`, `scoringStatus`, `gradeAvailability`, C09 completion state/eligibility/reason/mismatch and `finalCoverage`. Ambiguous status/minutes or blocked/mismatched final completion stays pending/missing_outcome with null minutes/FPTS (never verified DNP or zero); documented nonappearance stays `verified_dnp`. `window=teamGames` remains the exact last N verified team-game set and reports `verifiedDnp`, `missingFinal`, `missingOutcome` and `unknownTeamMembership` separately. History includes `thresholdStats` (`version: "threshold-history-1"`, `basis`, `operator`, `scoringVersion`, `cutoffDate`, `asOf`, `lastN`, `window`, requested thresholds, `coverage`/`coverageReasons`, `outcomes`, `restrictions`, `sampleCounts`, `scoreCohorts`, `evidenceCounts`, and two explicit windows). `appearanceWindow` uses the last N played appearances as attendance (`sampleSize`/`playedAppearances`; short, minutes-restricted and zero-scoring played games stay in the sample with `shortAppearances`, `restrictedAppearances`, `restrictedGameIds`, `restrictionTypes`, `starts`); its primary `fpts` threshold/quantile cohort uses only valid authoritative scored appearances (`authoritative_scored_appearances`), `provisionalFpts` is a separately labelled diagnostic provisional cohort, `combinedFpts` is explicitly non-authoritative, and `minutes` uses all verified played minutes (`verified_minutes_appearances`) even where score is unavailable. `teamGameWindow` selects the last N verified team games up to the cutoff independent of whether the player appeared (`verified_team_games_with_known_outcome` for team-game outcomes): FPTS and minutes threshold rates use only valid rows for that metric, so verified DNPs, missing finals/outcomes and unscorable played rows are excluded from score denominators and reported separately (`verifiedDnpSampleSize`, `excludedUnscorable`, `excludedProvisional`, `attendanceSampleSize`, `teamGameSampleSize`); a valid zero-score played game remains a `0.0` observation and no observations produce explicit nulls/`available: false`. Each window exposes `hits`, `sampleSize`, `rate`, `denominator`, `p10`/`p50`/`p90`/`quantiles`; team entries also report `teamGameRate`/`rate` and `appearanceRate` (scored-cohort rates) with attendance/team-game sample sizes. `summary` splits authoritative vs provisional vs combined FPTS and matching minutes (`fptsPer36`/`authoritativeFptsPer36` use only authoritative scored-cohort minutes, never all attendance minutes when scores are missing; `sampleCounts`/`scoreDenominators`/`scoreCohorts` make exposures explicit). Verified DNPs only (DNP-only team window keeps team-game outcome `sampleSize: 1` while FPTS threshold entries are `sampleSize: 0`, `available: false`, `rate: null`, never zero misses) and the appearance window is `empty` (`NO_PLAYED_APPEARANCES_WITHIN_WINDOW`). Selected history uses the snapshot's `issuedAt` and cutoff (`asOf` query or CLI `--as-of`) so later results/corrections do not leak into older revisions; C09 shared completion gating applies to blocked/pending/mismatched finals. Partial-box rows never crash history; wider weekly/role raw-score paths exclude unscorable rows with explicit `scoreEvidenceGaps` annotations until C15b's evidence-aware wider aggregation.

Retrospective backtests, evaluation and scorecard model summaries report an `attainment` object alongside existing strict beat metrics: `fpts` and `minutes` families with per-threshold `n`, `hits`, `observedRate`, `meanPredicted`, `brier`, `ece`, reliability bins, `adequateSample`, `status`, `minimumReliableSample` (30), `coverage` and reasons. Sparse samples are marked `sparse`; missing retained evidence is `evidence_unavailable` rather than a zero probability. Strict `beatOdds`/Lock-In Brier and default forecasts are unchanged.

### As-of Lock-In finalization (A18b)

Live `lock-in finalize` and replay `form_replay.grade_decision`/`replay_resolve_game_final` share one as-of resolver (`final_resolution.resolve_final_game`, `resolverVersion: "a18b-final-resolution-1"`). The supplied finalization timestamp (`now=` on finalize/grade_decision; `now_iso` on resolve functions) is a real cutoff: appearance bytes are resolved through the A13a appearance-revision store at that instant, actual schedule/week/tipoff resolution uses `schedule.resolve_game(..., actual=True, as_of=now_iso)`, and A14a verified-final completion timestamps block grading when a final was not yet verified/observed at the cutoff. A final first known after the cutoff leaves the result pending; a superseded box-score revision is used while a later correction is not yet observable, and a corrected result is appended only once that correction's later availability is reachable. Earlier reads never consume today's final bytes or future revision metadata, so re-reading an earlier cutoff stays idempotent with the stored result of that cutoff.

Future claimed decisions (`decisionAt` after the finalization cutoff) and linked evidence observed after the cutoff are rejected (`FINALIZATION_BEFORE_DECISION` / `FINALIZATION_BEFORE_EVIDENCE_OBSERVATION`) in both live and replay paths in addition to the recording/import rejections in A18a. A17a `result_evidence` now classifies each resolved appearance: `verified_played`/`verified_dnp`/`unknown_incomplete`/`corrupt_contradictory`/`missing_final` and `verified_complete`/`provisional_unverified_discipline`/`unavailable_*` scoring states. Only verified played plus authoritative complete scoring can set `gradeStatus: "graded"` or a strict `FPTS > scoreToBeat` beat; unverified required discipline is `pending` with `reason: "scoring_provisional"`, `provisionalFpts`/computed values kept diagnostic and `authoritativeFpts: null`; invalid/unsupported scoring configs are `pending`/`scoring_unavailable`. Official Doubtful/Out (`official_status_zero`) remains a forecast status rule (never a played draw or eligible negative-score opportunity), verified DNP (`outcomeEvidence.resultState: "verified_dnp"`) is excluded `non_appearance` and never scored zero, and unknown/blank/corrupt rows stay pending/unavailable. Same-week and cross-week reschedules still follow the stored schedule/boundary revisions and eligibility evidence as of the cutoff.

Stored results use one canonical append-only order keyed by `finalizationCutoff`, then `resultRevision`, then true execution `recordedAt`. Every list, dedup and immediate persisted-finalize response reports the same `resultOrder` (zero-based sorted position), `supersededByLaterResult`, and global `authoritativeCurrent` (true only for the last sorted stored result); persisted responses also report cutoff-relative `authoritativeAsOf` separately from global current authority. A newly persisted historical replay earlier than an existing later grade therefore returns its actual earlier `resultOrder` with `supersededByLaterResult: true` and `authoritativeCurrent: false` immediately, and the same identity, score, execution stamp, order and authority on a dedup retry (only `appended`/`changed` differ). Default historical replay stays read-only with `resultOrder: null`, `persisted: false`, `storedResultPresent: false`, `supersededByLaterResult: true` and `authoritativeCurrent: false`; it invents no stored row or order. Current inserts sort last and report `authoritativeCurrent: true`, and a same-cutoff distinct evidence revision appends the next `resultRevision` and sorts after the earlier revision.

Result payloads additively expose `resolverVersion`, `responseSemantics`, `decisionEvidence` (A18a claimed/actual times, evidence class/timing/verification, legacy/retrospective/self-reported status, prospective eligibility), `outcomeEvidenceSummary`, `scoringEvidenceSummary`, and per-game `resultState`, `outcomeEvidence`, `scoringStatus`, `scoringReason`, `gradeAvailability`, `outcomeAuthoritative`, `authoritativeFpts`, `provisionalFpts`, `computedFpts`, `appearanceResolutionStatus`, `appearanceKnownFrom`/`KnownUntil`, `appearanceRevisionId`, `observationPending`, `verifiedCompletion`, and `finalRevision`. Decision evidence and results remain immutable/append-only: repeated finalize is idempotent (including pre-A18b stored results lacking the additive fields), original decisions/odds/evidence revisions and prior results are never rewritten, old or legacy_unverified rows remain readable and gradeable with explicit retrospective/legacy status, and `lock-in list` summaries add `scoringStatusCounts`/`outcomeStateCounts`. This slice adds no model, scoring-default, refresh, retention, or raw-play-by-play behavior change; synthetic test fixtures must never be imported into real evidence databases and the genuine prospective decision sample remains reported explicitly as insufficient when no independently verified contemporaneous real decisions exist.

### Opt-in scorecard draw retention

Scorecard full-draw pruning is **off by default**. The existing rolling snapshot window (latest 24 revisions per league and roster) still applies on every refresh, and snapshots referenced by pending Lock-In decisions are protected beyond that window when the task-4 decision tables exist. Opt in to expiring old full simulation draws by setting a review window measured from each saved tipoff:

```sh
# Report what would expire without modifying the database (read-only; safe on old schemas)
python3 -m model maintenance --league 1411448359499075584 --roster 7 \
  --retention-days 14 --dry-run

# Apply the maintenance explicitly
python3 -m model maintenance --league 1411448359499075584 --roster 7 \
  --retention-days 14

# Or enable maintenance during a requested refresh / API refresh
FANTASY_PROJECTIONS_SCORECARD_RETENTION_DAYS=14 \
  python3 -m model refresh --league 1411448359499075584 --username aetherxt
python3 -m model refresh --league 1411448359499075584 --username aetherxt \
  --retention-days 14
# POST /api/v1/leagues/{leagueId}/refresh with {"username":"aetherxt","retentionDays":14}
```

`maintenance` requires `--retention-days N` or `FANTASY_PROJECTIONS_SCORECARD_RETENTION_DAYS`; an unset/empty variable means off, and invalid values raise an error instead of enabling a surprising window. The proposed live window is 14 days after tipoff (see the task-7 implementation report for measured storage growth); the code never applies it implicitly. Maintenance only replaces `scorecard_inputs.draws` with an empty compressed list and records `draws_expired_at` for old, finalized forecast rows; it leaves the compact `scorecard_inputs.threshold_stats` evidence intact. Both `draws_expired_at` (task 7) and `threshold_stats` are nullable additive columns applied idempotently by `retention.ensure_schema`; dry-run remains read-only even on older schemas and never alters table definitions. It protects pending rows with no final (unless an optional `confirmed_canceled_games` hook lists the game as confirmed canceled), played finals that have not yet been graded, and pending Lock-In decision revisions/snapshots (`lock_in_decisions` and `lock_in_decision_results`, snake_case or camelCase columns or JSON payloads). Fitting history (`appearances`, `appearance_revisions`, `appearance_coverage`, `team_games`), `scorecard_records` (grades, quantiles, fixed-threshold probabilities), `scorecard_thresholds`, `scorecard_grid_evidence`, forecast IDs, issue times, model/scoring versions and non-playing status rows are never deleted. Repeated runs are idempotent, and `refresh` returns a `retention` summary (with nested `snapshots` pruning counts) when opted in; `maintenance` always returns a summary including `expiredInputs`, `wouldExpireInputs` in dry-run, `expiredDrawBytes`, protected counts and preserved table counts.

After expiry, `scorecard` reports `expiredDrawInputs`, `drawsComplete: false` and `drawsStatus: "partial_draws_expired"` plus versioned `expiredDrawByScoringModel` and `coverageByScoringModel` entries (league, roster, scoringVersion, modelVersion, sampleSize/gradedSamples, expiredDrawRevisions, sampleStatus and drawsStatus), while retained grades, attainment reliability from compact saved threshold evidence (with explicit unavailable status for legacy rows lacking it) and fixed-threshold metrics remain readable. `evaluate` reports `expiredDraws`, `drawsComplete`, `metricsStatus`, `scoringVersions`, and versioned `expiredDrawByScoringModel`/`coverageByScoringModel` arrays; the old `expiredDrawByModel`/`expiredDrawModels` convenience fields are populated only when exactly one scoring version is present (otherwise `null` with `*Status: "unavailable_ambiguous_scoring_versions"`, while `expiredDrawByScoringModel` preserves each distinct count). Model summaries carry `identity` (league, roster, scoringVersion, modelVersion), `sampleSize`, `sampleStatus`/`sampleComplete` and `expiredDrawRevisions`; expired draws are graded exactly from retained compact empirical distribution evidence (`metricsStatus: "available"`, `thresholdBrierStatus: "available"` and `histogramEvaluatedRevisions`, while `drawsComplete: false` and `sampleStatus: "partial_draws_expired"` remain visible), whereas legacy revisions without compact evidence report `thresholdBrier: null`, `thresholdBrierStatus: "FORECAST_REVISION_EXPIRED"`, `drawsComplete: false` and `metricsStatus: "partial_draws_expired"` (or `sampleStatus: "draws_expired"` when every revision expired). `customThreshold` reports `status: "available"` when the requested score can be evaluated from retained draws or exact compact evidence (`brier` is filled only when exactly one model and one scoring version are evaluated; otherwise use `brierByModel`/`brierByScoringModel`), reports `brierByScoringModel` with exact metrics and per-version statuses even for expired draws with compact evidence, and reports `status: "FORECAST_REVISION_EXPIRED"`, `evaluable: false` and `brier: null` when missing evidence or ambiguous scoring versions prevent a complete custom-threshold score. `brierByModel`, `expiredDrawByModel` and similarly keyed convenience fields appear only for a single scoring version and are `null` with a `*Status` marker when multiple scoring versions would collide (`summaryStatus: "unavailable_ambiguous_scoring_versions"`). `matchedComparisons` and `matchedComparisonCoverage` report per-scoring-configuration counts, selected normalized UTC origin times (`cases` lists selected revisions), min/max lead times and lead spreads, and exclusion reasons/counts (`noComparableLeadWithinWindow`, `missingModelRevision`, `insufficientModels`, `drawsExpired`); individual model summaries still use the latest eligible revision. Retained fixed-threshold scorecard metrics and frozen threshold grid evidence stay available. When an exact Lock-In forecast snapshot has rolled out of the 24-revision window, the task-4 integration hook `retention.revision_status(db, league, roster, issuedAt, forecastId)` returns explicit `status: "expired"`, `code: "FORECAST_REVISION_EXPIRED"`, `issuedAt`, `snapshotRetained: false`, `retainedMetadata`/`metadataRows` and `drawsExpired`; it returns `FORECAST_REVISION_MISSING` when the snapshot is retained but lacks the requested forecast revision, and the original decision log rows remain readable.

### Lock-In decision evidence and provenance

Corrective assignment A18a adds immutable decision evidence without changing the existing decision/result tables or Lock-In odds. Schema v2 adds `lock_in_decision_evidence` (append-only revisions keyed by `decision_id` and `evidence_revision`) and `lock_in_evidence_records` (imported authoritative evidence keyed by stable `evidence_id`) through an idempotent migration that preserves every existing row. Old decisions without evidence remain readable and gradeable as `legacy_unverified`; no timestamps are fabricated for them.

`lock-in record` keeps its existing flags and defaults and adds `--season`, `--matchup-id`, `--case-kind {decision,fixture,scheduled_plan}`, `--case-label`, repeatable `--evidence-id`, and `--revision-of`. New subcommands are `lock-in import-evidence --file FILE` (a JSON object, list, or `{"evidenceRecords":[...]}` batch), `lock-in list-evidence [--evidence-id ID] [--source SOURCE]`, and `lock-in attach-evidence --decision-id ID --evidence-id ID ...`. `lock-in record`, `list` and `finalize` outputs additively expose `evidence` and top-level `evidenceVersion`, `evidenceClass`, `timingClass`, `retrospective`, `contemporaneous`, `verificationStatus`, `authoritativeVerified`, `excludedFromEvidence`, `prospectiveEligible`, `authoritativeProspectiveEligible`, `prospectiveBlockers`, `groupKey`, `selectionRuleVersion`, `evidenceRecordIds`, `evidenceRevision`, `evidenceRevisionCount` and `evidenceHistory`.

The immutable evidence payload preserves the claimed `decisionAt`, the actual local `recordedAt` (and later `evidenceAttachedAt`), the pre-tip forecast revision ID(s), comparison score, action, eligible/selected/missing games, declared score/eligibility sources, relevant cutoff (minimum of deadline and earliest listed tipoff), forecast timing and per-field source verification independently. A source label supplied as a CLI/API option (`sleeper_verified`) is only a declaration (`verificationStatus: "declared_label_only"`, `sourceLabelOnly: true`) unless backed by an imported authoritative evidence record; label-only self-reported clocks never establish independent verification.

Evidence classes are mutually exclusive:

- `contemporaneous_local`: the claimed decision time is not after the actual local record time and the actual local record occurred strictly before the relevant cutoff; timestamps are local and self-reported (`TIMESTAMPS_LOCAL_SELF_REPORTED`).
- `retrospective_local`: a legitimate past decision recorded at or after the cutoff (or after a cutoff at/after tipoff); accepted, but excluded from authoritative prospective gates.
- `independently_verified_contemporaneous`: imported authoritative evidence verifies score and eligibility and its own source `observedAt` is strictly before the relevant cutoff, even if imported after the game; this supports independently verifiable contemporaneous evidence imported later.
- `independently_verified_retrospective`: imported authoritative evidence whose source observation is at or after the cutoff.
- `excluded_fixture` / `excluded_scheduled_plan`: an explicit planning case with a required non-empty `caseLabel`, stored separately and excluded from evidence/prospective counts.
- `legacy_unverified`: an old saved row read without a persisted evidence revision.

A claimed `decisionAt` after the actual local record time is rejected with `code: "CLAIMED_DECISION_AFTER_RECORD"` unless recorded as an explicitly labelled `fixture` or `scheduled_plan` case; those cases are marked excluded rather than being presented as decisions. Imported authoritative evidence requires a non-empty stable `sourceEvidenceId`, a source in the authoritative allow-list (`sleeper_verified`, `sleeper_matchup_calendar`, `sleeper_official_export`, `sleeper_api_archive`, `nba_official_record`, `nba_official_schedule`, `nba_official_final`), its own `observedAt` (not before `decisionAt` and not after the local import time `EVIDENCE_OBSERVED_IN_FUTURE`), and matching canonical decision fields (`EVIDENCE_RECORD_MISMATCH`). Re-importing the same ID with identical content is idempotent; different content or observation time raises `EVIDENCE_RECORD_CONFLICT`. Importing or attaching evidence after local recording appends a new evidence revision and never rewrites the original decision row or prior evidence revisions.

Canonical identity is versioned (`lock-in-canonical-identity-1`) and covers league, roster, season, matchup (derived `league:season:week` unless explicit), matchup week, player, games with canonical player-game and event-game keys, and the scoring/model configuration key. Repeated/revision decisions for the same canonical player-week group stay visible but deduplicate under the frozen selection rule (`lock-in-decision-selection-1`: excluded last, then earliest claimed `decisionAt`, actual `recordedAt`, `decisionId`). `list` returns `decisionSelection` with representative and duplicate IDs, and the summary adds `evidenceClassCounts`, `evidenceTimingCounts`, `evidenceVerificationStatusCounts` and `evidenceProvenance` (total decisions, distinct canonical groups, duplicates, verified coverage, contemporaneous/retrospective/excluded/legacy counts) while preserving all pre-existing summary keys and values. A18a publishes the evidence shape fixture for A11c/A18b/A18c; `form_replay.prospective_report` gates remain owned by A18c, and finalization as-of cutoffs remain owned by A18b.

```sh
scratch=$(mktemp -d "${TMPDIR:-/tmp}/fantasy-projections-lockin.XXXXXX")
python3 -m model --db "$scratch/lockin.db" lock-in import-evidence --file evidence.json
python3 -m model --db "$scratch/lockin.db" lock-in list-evidence --source sleeper_verified
python3 -m model --db "$scratch/lockin.db" lock-in record --league 1 --roster 7 \
  --player 1627750 --week 8 --decision-at 2026-12-10T12:00:00+00:00 \
  --score-to-beat 22 --game-ids 0022600001 --action lock --season 2026 \
  --matchup-id 1:2026:8 --evidence-id sleeper_verified:example-1
python3 -m model --db "$scratch/lockin.db" lock-in attach-evidence \
  --decision-id li_... --evidence-id sleeper_verified:example-2
python3 -m model --db "$scratch/lockin.db" lock-in list --league 1 --roster 7
```

### Joint simulator candidate and opportunity features

Every full-game forecast exposes a versioned `jointSimulator` object (`version: "joint-rank-reorder-1"`, `available`, `defaultEnabled: false`, `appliedToProjection`, `mode`, `blendWeight`, `channels`, `dependenceScope`, `countStats`, `donorWeighting`, `applicationScope`, `reason`, and the forecast `modelVersion`). Default forecasts leave it inactive (`OPTIONAL_CANDIDATE_NOT_ACTIVE`) and keep the original metadata keys and projections unchanged. Passing `joint_config` (or a calibration `jointSimulator` object) with `enabled: true` and `mode: "joint"` or `"blend"` draws the verified single-stat Gamma–Poisson marginals, reorders full lines to the role/minutes-weighted donor rank dependence for selected channels, validates every line, and applies the league scoring weights—including double-double, triple-double and the 40/50-point, 15-assist and 20-rebound bonuses—to each draw.

Steals and blocks can be evaluated with archive opportunity features derived from regular-season `game_events` and `team_game_logs`: live-ball turnovers (`sub_type` `Bad Pass` or `Lost Ball`; out-of-bounds and dead-ball turnovers excluded) for steals and field-goal attempts with `shot_distance <= 4` feet for blocks. `opportunity-events-1` feature rows are compact and versioned in the `opportunity_features` table with `game`, `team`, `date`, `feature_version`, `available_from` (observation date + 1 day at 12:00 UTC), `source`, `computed_at`, and gzip JSON body carrying observation date, source table, raw counts, and per-100 rates; season metadata and definitions are stored in `inputs` under `opportunity_features:opportunity-events-1:<season>`. Raw Parquet is streamed from the archive's temporary directory and discarded. `opportunity-rates-1` compares a role-pooled per-minute Gamma–Poisson baseline with role-pooled empirical-Bayes opportunity rates using strictly pregame opponent rolling rates and grades `P(1+)` and `P(2+)` separately with Brier/log scores and reliability bins. Rebound chances and potential assists are not derivable from this credited play-by-play feed (no player rebound-chance tracking and no pass events to missed shots), so the current per-minute Gamma–Poisson baseline is retained for rebounds and assists. Opportunity features are evaluation-only and do not change default count forecasts.

Use a temporary copy for live replay/import so the production database is never modified; the archive commands require network access:

```sh
tmpdir=$(mktemp -d "${TMPDIR:-/tmp}/fantasy-projections-task3.XXXXXX")
cp data/player-projections.sqlite3 "$tmpdir/db.sqlite3"
python3 -m model.joint_validation --db "$tmpdir/db.sqlite3"
python3 -m model.opportunities --db "$tmpdir/db.sqlite3" --seasons 2027
python3 -m model.opportunity_validation --db "$tmpdir/db.sqlite3"
python3 -m model.weekly_validation --db "$tmpdir/db.sqlite3"
rm -rf "$tmpdir"
```

`joint_validation` prints the predeclared metrics/gate JSON; `opportunity_validation` prints paired sample sizes, `P(1+)`/`P(2+)` probabilities, Brier and log scores, calibration tables, rolling-availability counts, stored feature metadata, and the rebound-chance/potential-assist blocker report.

```sh
python3 -m unittest model.test_form model.test_projections model.test_thresholds -v
```

Tests that need the frozen pre-corrective historical baseline resolve `FANTASY_PROJECTIONS_BASELINE_DB` first, then the durable project-relative backup `data/backups/player-projections-main-backup-20261221-022627.sqlite3` (SHA-256 `28b9d07a1a2c5fe6a1c858c5ba2374b116fd650cbea5a48286b108bc3926a1c7`), and skip with an explicit reason when no matching baseline is available. Active tests do not require retired `subagent_work` tracks; unique historical content from those worktrees is indexed in the [historical work archive](../implementation/artifacts/historical-work-archive/README.md).

### Experimental Part II ML CLI (inactive by default)

Part II adds an experimental `ml` command family for point-in-time feature datasets, direct/forest/minutes/shooting/count challenger heads, the coherent box-score composer and distribution-weight diagnostics. **All Part II candidates are experimental and inactive by default**: none changes default forecasts, Lock-In odds, weekly paths, API routes, scoring/status rules, database schema/migrations or snapshot writers. Scorecard draw pruning remains off by default, strict Lock-In `FPTS > scoreToBeat` is unchanged, official Doubtful/Out remain zero, Sleeper bonuses are preserved, refresh remains on request and raw play-by-play is temporary only. These commands are additive to the existing production CLI and default paths.

```sh
python3 -m model ml --help
python3 -m model ml validate-fixture --file model/fixtures/part2_task1/feature_fixture.json
python3 -m model ml replay-baseline --input /path/to/shared/full_prepared --split reserved_diagnostic --draw-count 320
python3 -m model ml ensemble-validate-metadata --artifact /path/to/ensemble-metadata
```

Command groups (all under `python3 -m model ml ...`):

- Task 1 shared foundation: `validate-exposure`, `validate-component`, `validate-fixture`, `build-features`, `summarize-dataset`, `build-manifest`, `replay-baseline`.
- Task 2 direct score distribution: `tune-direct`, `calibrate-direct`, `fit-direct`, `replay-direct`, `export-dev-draws`.
- Task 3 forest-weighted box lines: `forest-synthetic-audit`, `forest-tune`, `forest-fit`, `forest-replay`, `forest-export`.
- Task 4 boosted minutes/exposure heads: `minutes-extract-targets`, `minutes-tune`, `minutes-fit`, `minutes-replay`, `minutes-export-fixtures`, `minutes-audit-cases`.
- Task 5 boosted shooting heads: `shooting-tune`, `shooting-fit`, `shooting-evaluate`, `shooting-fixture`.
- Task 6 boosted count heads: `tune-counts`, `fit-counts`, `evaluate-counts`, `predict-counts-fixture`.
- Task 7 coherent composer: use `components-fixture` or `components-compose-fixture` for deterministic fixture runs. See the [December comparison](../implementation/README.md#model-comparisons) for the real-head evaluation.
- Task 8 distribution ensemble: use `ensemble-predeclare`, `ensemble-fixture-audit`, `ensemble-fit`, and `ensemble-validate-metadata`. The historical diagnostic is recoverable from [Git history](next-model-improvements-legacy.md#recover-older-reports).

Use a private database copy for experimental commands that write results. The [implementation index](../implementation/README.md) lists the retained December run and its reproduction inputs.

### Checksum semantics, sidecars and storage budget

Two SHA-256 meanings are used in this repository and must be labeled and compared explicitly. A mismatch under the declared semantics always fails (exit 1 from the CLI; `ChecksumMismatchError` from `require_valid_checksum`); never rewrite a frozen sidecar to match a different digest.

| Semantics | Rule | Used for |
| --- | --- | --- |
| `raw-file-sha256` | SHA-256 over the exact stored file bytes | Payload/export files (`.json`, `.npz`, `.pkl`, `.jsonl.gz`), `SHA256SUMS` lists, per-file entries in artifact manifests, and Part II task 1/8 `.sha256` sidecars in main (including the task 8 `.patch.sha256`) |
| `canonical-json-sha256` | SHA-256 of UTF-8 `json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))`, matching `replay_origin.canonical_sha256` | The frozen Part I task 5 predeclaration `.sha256` sidecar checked by `replay_origin.load_predeclaration`, and self-hashing artifact manifests |

The `.sha256` suffix alone does not determine semantics: Part I task 5 uses `canonical-json-sha256`, whereas the Part II task 1/8 `.sha256` sidecars in main match `raw-file-sha256`. Choose `--mode` from the producing loader/manifest or inspect both digests, and never rewrite a frozen sidecar to match a different semantics. For a self-hashing artifact manifest (`manifestSha256`), the embedded value is `canonical-json-sha256` of the manifest with top-level `manifestSha256` omitted, matching `ml_replay.load_artifact`; each per-file digest in `files` is `raw-file-sha256`. Checksum sidecars may be a single plain hex digest, a `sha256sum` line (`<digest>  <filename>`), or a JSON object with a string `sha256` field.

The helper/CLI reads files without modifying them; `verify` exits 0 on match, 1 on mismatch (including a digest that matches only the other semantics, reported as `MISMATCH_WRONG_SEMANTICS`), and 2 on invalid input:

```sh
PY=/home/aether/Documents/fantasy/fantasy-projections/model/.venv/bin/python
$PY -m model.checksums raw FILE
$PY -m model.checksums canonical FILE
$PY -m model.checksums inspect FILE
$PY -m model.checksums verify FILE --mode raw --sidecar FILE.sha256
$PY -m model.checksums verify FILE --mode canonical --sidecar FILE.sha256
$PY -m model.checksums verify FILE --mode canonical --expected HEX
$PY -m model.checksums canonical artifact_manifest.json \
  --exclude-top-level-key manifestSha256
```

Frozen Part I task 5 predeclaration verification (keep the manifest and sidecar byte-for-byte unchanged): raw-file SHA-256 is `5c03656bf45f66cac26886731f5f61e332376fbf0a0223c1bb74169b60d628ab`, canonical-JSON SHA-256 is `0e5abc8660a362f48015f9dab61001ce462901769c11fb4a29c5946ad5f424c3`, and the sidecar matches the canonical digest (`replay_origin.load_predeclaration` passes with criteria version `part1-task5-origin-replay-rolling-audit-1`). Verifying that sidecar with `--mode raw` must fail with `MISMATCH_WRONG_SEMANTICS`; earlier reports that compared raw bytes against this canonical sidecar were a false alarm, not a corrupt file. Deliberately invalid raw or canonical hashes fail in both the API and CLI tests (`model/test_fixture_integrity.py`).

```sh
$PY -m model.checksums verify \
  implementation/part-1-task-5-replay-audit-predeclaration-20261220-043607.json \
  --mode canonical --sidecar \
  implementation/part-1-task-5-replay-audit-predeclaration-20261220-043607.json.sha256
# expected: exit 0, computed/expected 0e5abc8660a362f48015f9dab61001ce462901769c11fb4a29c5946ad5f424c3
$PY -m model.checksums verify \
  implementation/part-1-task-5-replay-audit-predeclaration-20261220-043607.json \
  --mode raw --sidecar \
  implementation/part-1-task-5-replay-audit-predeclaration-20261220-043607.json.sha256
# expected: exit 1, computed 5c03656bf45f66cac26886731f5f61e332376fbf0a0223c1bb74169b60d628ab
```

Check free space on the target filesystem before large fits and exports. Use one shared Python environment and keep only the retained inputs, manifests and compact outputs required to verify a run. Use run-local scratch for temporary databases and large intermediates. [Storage and cleanup workflow](workflow.md#baseline-workspace-and-storage)

[Project plan and research](../plan/plan.md)

## Prospective Lock-In sample and deduplication (A18c)

The authoritative prospective Lock-In sample is versioned `a18c-prospective-sample-1`
(`lock-in-prospective-sample-1`) and is shared by `lock_in.list_decisions`/summaries,
`form_replay.prospective_report` and the A11c Part I readiness / Form task-1 gate.
Every saved decision row is still graded for visibility, but only distinct
independently verified contemporaneous real decisions with a verified retained
pre-tip snapshot, declared action/score/eligible games, complete pre-tip forecast
IDs, grading coverage, strict pre-cutoff timing (or independently dated evidence
observed before the cutoff and imported later) and an authoritative graded outcome
count toward the prospective sample and release gate.

- Provenance categories are reported separately for every decision:
  `independently_verified_contemporaneous`, `contemporaneous_local`,
  `assertion_only` (declared `sleeper_verified` labels with no imported
  authoritative evidence, including post-tip claims with a pre-tip claimed time),
  `independently_verified_retrospective`, `retrospective_local`,
  `excluded_fixture`, `excluded_scheduled_plan` and `legacy_unverified`. Sample
  groups are `authoritative_independently_verified`,
  `contemporaneous_local_self_reported`, `retrospective`,
  `assertion_only_unverified`, `excluded_fixture_or_plan` and `legacy_unverified`.
- Outcome states distinguish `graded_authoritative`, pending missing/unknown/
  incomplete finals, pending provisional/unverified discipline scoring, pending
  unavailable scoring, reschedule pending, excluded outcomes and blocked future
  decisions/evidence (`FINALIZATION_BEFORE_DECISION` /
  `FINALIZATION_BEFORE_EVIDENCE_OBSERVATION`). Future claimed decisions/evidence
  are rejected; synthetic fixture markers (`syntheticOnly`, `notRealEvidence`,
  `detail.fixture`) and excluded fixture/scheduled-plan records never enter the
  authoritative sample.
- Canonical identity is frozen (`lock-in-canonical-identity-1`,
  `lock-in-decision-selection-1`): league/roster/season/matchup/player/week groups
  select one representative by earliest non-excluded claimed decision time, actual
  record time and decision ID. Underlying weekly outcomes are deduplicated by
  contract event-week key (excluding roster) and single-game outcomes by
  event-game key (league/season/matchup/week/player/game), so repeated revisions
  or separate roster records cannot inflate distinct sample size. Reports expose
  total claims/decisions, distinct canonical groups, duplicate reasons
  (`duplicate_player_week_decision`,
  `duplicate_player_week_different_scoring_configuration`,
  `duplicate_roster_player_week_outcome`, `duplicate_player_game_outcome`),
  gradeable distinct decisions/cases/blocks, per-group counts, assertion-only
  counts, true verified coverage and explicit insufficient-sample blockers.
- `form_replay.prospective_report` keeps `decisionCount`, `independentDecisionCount`,
  `duplicatePlayerWeekCount`, reported `gradedWeeklyCount`/`singleGameGradedCount`
  and `brierReference` for visibility, and adds authoritative-only
  `authoritativeGradedWeeklyCount`, `authoritativeGradedWeeklyDistinctPlayers`,
  `authoritativeGradedWeeklyWeeks`, `authoritativeSingleGameGradedCount`,
  `authoritativeBrierReference`, `sample.authoritative`, `authoritativeSample`,
  `verifiedCoverage`, `prospectiveSample`, per-row classification/dedup fields and
  `grading.everySavedRowGraded`. `sample.sufficient` and `evaluate_gate`'s
  `prospectiveSample` block use only the authoritative distinct sample; a zero or
  insufficient genuine sample reports `INSUFFICIENT_PROSPECTIVE_EVIDENCE` with
  `NO_REAL_RECORDED_DECISIONS` or
  `NO_AUTHORITATIVE_VERIFIED_CONTEMPORANEOUS_DECISIONS`.
- Saved decision IDs, odds, distributions, append-only results and old rows remain
  unchanged/readable; strict `FPTS > scoreToBeat`, Sleeper bonuses, official
  Doubtful/Out zero, refresh-on-request, pruning off by default, temporary-only raw
  PBP and inactive experimental candidates are unchanged. See OpenAPI
  `ProspectiveSampleSummary` and `ProspectiveDecisionClassification` schemas.

### Final-result and scoring-evidence consumers (A17b)

C09 final-completion selection is shared by scorecard, evaluation, threshold-grid reconstruction and retention protection: `final_resolution.resolve_grading_evidence_at` / `resolve_completion_for_grading` resolve canonical requested/rescheduled game identity, as-of appearance revisions and B02 verified final completion before grading. Completion `blocksScoring` reasons are surfaced with the resolver's exact state/final revision and never graded; explicit stale/incomplete/failed/disputed final coverage blocks (invalidation retains prior grades in audit); failed later re-fetches retain an earlier still-valid verified result; legacy absence of coverage rows keeps valid appearance evidence explicitly labelled legacy; and coverage/appearance revision or status mismatches stay pending until reconciled. Explicit `as_of`/`--as-of`/`asOf` cutoffs bind source state for read-only scorecard/evaluation historical views while true execution time is recorded separately. Scorecard, evaluation, Lock-In finalization, player history and the experimental ML outcome/cohort builders consume the shared A17a `result_evidence` classifier and its published fixture contract. History additionally keeps verified played participation distinct from scoring evidence (C15a): a documented played row with positive finite minutes remains an actual appearance with retained minutes/usable box fields even when required scoring inputs are missing/invalid or discipline is unverified, while `scoreStatus`/`fpts` explicitly report unavailable or provisional; ambiguous status/minutes or pending/mismatched final completion remains unknown, and DNPs or missing scores are never zero. A verified played result requires a valid played status, positive finite minutes and valid required count evidence for the exact league scoring configuration. Only documented nonappearance evidence yields a verified DNP (excluded nonappearance, never scored zero); unknown/blank/unrecognized status or missing minutes stays pending, and invalid/contradictory evidence is unavailable. Missing final results remain pending and are reported distinctly. Scoring weights are copied verbatim from Sleeper: when `tf` or `ff` has a nonzero weight and the row lacks `disciplineVerified: true`, the box-line score is retained only as a clearly labelled provisional historical summary (`provisionalSummary` / `provisionalSummaryOnly` / `provisionalRevisions` / `provisionalByReason`) with explicit provenance and is excluded from authoritative accuracy, beat, threshold-grid and ML fit/holdout metrics. With zero discipline weights the same other verified complete scoring inputs are authoritative. `scorecard`, `evaluate`, player history and ML outcome helpers expose shared `resultState`, `scoringStatus` and `gradeAvailability` states; ML training-label snapshots, replay/fit cohort builders and component/comparison validation exclude provisional required-discipline, DNP, unknown and corrupt rows from authoritative cohorts while preserving separately tagged `provisionalScoringCohort` / `provisionalSummary` diagnostic cohorts and coverage counts. Late corrections invalidate/regrade current authoritative records from retained draws or compact histogram evidence while appending audit history; documented DNP, unknown/corrupt and verified-DNP-to-played transitions keep prior grades auditable. Strict Lock-In `FPTS > scoreToBeat` (ties do not beat), Sleeper bonuses, official Doubtful/Out zero, refresh-on-request, scorecard pruning off by default, temporary-only raw PBP and inactive experimental candidates are unchanged.


## Prospective H24 capture, grading and first-pair regrade

The prospective-2027 study compares the deployed baseline
(`quarter-role-closing-6` through the ordinary settings/calibration path)
against the pinned Task 2 `recent_workload` reference at H24 origins. The
capture writer (`model.pretip_capture`, Part I.3) and the label reader /
grader (`model.pretip_grade`, Part I.4) are separate. The **main database is
never written**: every command opens it read-only, and live capture runs
against a private consistent copy under `data/eval/prospective-2027/working/`.
The current frozen protocol is the successor v2 at
`implementation/prospective-2027/protocol/protocol.json` (SHA-256
`5fd85b119a4096ef984f0afe238e732d67c4558029949e0caf20ae079e52bb93`,
`version=2`, `frozenAtUtc` `2027-01-01T16:19:58Z`, `rulesSha256` `e569279a…`,
`firstEligibleSlotUtc` `2027-01-01T18:00:00Z`); it targets the new store
`data/eval/prospective-2027/capture-v2/`. The original v1 protocol is
archived byte-identically at
`implementation/prospective-2027/protocol/protocol.v1-frozen-20261230T220657Z.json`
(SHA-256 `41e92e5db1c17bbb05c3927880f9fcfb03ddf5005304593e969b6802645110cf`,
`frozenAtUtc` `2026-12-30T22:06:57Z`; rules `11f4fd7f…`); the v1 first pair
stays valid under it and is regraded with explicit v1 store paths. Keep the
capture stores immutable and never hand-edit a record, label package or grade
directory. The full successor command set (fresh snapshot, next-slot
preflight/capture, v2 grading and v1 regrade) is in the
[Fix 4 runbook v2 commands](../implementation/prospective-2027/part-1-fix-4/runbook-v2-commands.md).

**Data availability.** The gitignored `data/` tree was rebuilt locally on
2027-01-01/02 UTC from reachable public sources (Sleeper saved inputs, the
`basketball-data.billmill.org` Parquet archive through 2026-12-31, and a
synthesized NBA schedule payload; NBA CDN and injury-report hosts return 403),
using [fetch_local_data.py](../implementation/scripts/fetch_local_data.py) and
`model refresh --offline`. The first v2 live H24 slot
(`H24@2027-01-01T22:00:00Z`) was captured with the real wall clock and the
pending v2 grade plus the v1 original-pair regrade are recorded in the
[live-run report](../implementation/part-1-fix-4-successor-protocol-live-run-20270102.md);
the exact rebuild/update recipe, digests, timings and limitations are in
[implementation-agent notes](implementation-agent.md). All local data now lives under this checkout's gitignored `data/` tree
(relocated there on 2027-01-02); a fresh checkout still has no `data/` tree,
so rerun that rebuild before using the live commands below; the diagnostic
prior pool used in the live run is a locally reconstructed, re-pinned pool
(archived Task 2 pickle absent).

Moving or reconciling the local `data/` tree between machines (export,
verification, pointer rebasing and rollback) is covered by the
[DB and data consolidation plan](db-consolidation.md).

Run all commands from the project root:

```sh
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
PY=model/.venv/bin/python
DB=data/eval/prospective-2027/working/pretip-v2-<UTC>.sqlite3   # fresh origin-known snapshot for v2
CAPTURE_V2=data/eval/prospective-2027/capture-v2

# Protocol identity and validation (frozen; do not edit after first publication)
$PY -m model.prospective_protocol show
$PY -m model.prospective_protocol validate --protocol implementation/prospective-2027/protocol/protocol.json
$PY -m model.prospective_protocol validate \
  --protocol implementation/prospective-2027/protocol/protocol.v1-frozen-20261230T220657Z.json

# Read-only live preflight for the next eligible H24 slot (no writes)
$PY -m model.pretip_capture preflight --origin 2027-01-01T18:00:00Z --slot H24 \
  --db "$DB" --capture-root "$CAPTURE_V2" \
  --protocol-file implementation/prospective-2027/protocol/protocol.json --require-frozen

# Capture one H24 slot at its scheduled origin (enumerate origin-known universe,
# forecast both arms from the same origin-known inputs, append immutable records).
# Run within +/-30 min of the slot and strictly before tipoff on the real wall
# clock; --now/--fixture-clock are for temporary fixtures only (diagnostic and
# never release-eligible) and are refused on live roots.
$PY -m model.pretip_capture capture --origin 2027-01-01T18:00:00Z --slot H24 \
  --db "$DB" --capture-root "$CAPTURE_V2" \
  --protocol-file implementation/prospective-2027/protocol/protocol.json \
  --json-out "$CAPTURE_V2/last-capture.json"

# Safe retry/resume after an interruption or duplicate delivery (idempotent replay;
# conflicting duplicates are rejected and leave the store unchanged)
$PY -m model.pretip_capture resume --origin 2027-01-01T18:00:00Z --slot H24 \
  --capture-root "$CAPTURE_V2" \
  --protocol-file implementation/prospective-2027/protocol/protocol.json

# Regenerate the synthetic contract fixture consumed by the grader tests
$PY -m model.pretip_capture fixture --output model/fixtures/prospective-2027/capture --overwrite
```

### Grade and regrade

After a store publication, ingest verified DB finals into a separate
final-label package and grade. Both commands are idempotent for the same DB
state (replay returns identical bytes); a newer snapshot produces a new
label revision and a new grade directory while the earlier grade and the
forecast store are preserved.

```sh
# v2 store: ingest verified DB finals and grade under the frozen v2 protocol
$PY -m model.pretip_grade ingest-labels \
  --store data/eval/prospective-2027/capture-v2/store \
  --universe data/eval/prospective-2027/capture-v2/universe.jsonl \
  --capture-manifest data/eval/prospective-2027/capture-v2/capture-manifest.json \
  --db data/player-projections.sqlite3 \
  --protocol implementation/prospective-2027/protocol/protocol.json

$PY -m model.pretip_grade grade \
  --store data/eval/prospective-2027/capture-v2/store \
  --universe data/eval/prospective-2027/capture-v2/universe.jsonl \
  --capture-manifest data/eval/prospective-2027/capture-v2/capture-manifest.json \
  --db data/player-projections.sqlite3 \
  --protocol implementation/prospective-2027/protocol/protocol.json

# Inspect the latest grade and label packages
$PY -m model.pretip_grade show
$PY -m model.pretip_grade show-labels

# v1 original-pair regrade: use the archived v1 protocol and explicit v1 store
# paths with a DB snapshot containing verified 12/31 finals; the pending grade,
# original forecasts and earlier label packages stay intact.
V1_PROTOCOL=implementation/prospective-2027/protocol/protocol.v1-frozen-20261230T220657Z.json
$PY -m model.pretip_grade ingest-labels \
  --store data/eval/prospective-2027/capture/store \
  --universe data/eval/prospective-2027/capture/universe.jsonl \
  --capture-manifest data/eval/prospective-2027/capture/capture-manifest.json \
  --db <snapshot-with-verified-finals.sqlite3> --as-of 2027-01-01T12:00:00Z \
  --protocol "$V1_PROTOCOL"
$PY -m model.pretip_grade grade \
  --store data/eval/prospective-2027/capture/store \
  --universe data/eval/prospective-2027/capture/universe.jsonl \
  --capture-manifest data/eval/prospective-2027/capture/capture-manifest.json \
  --db <snapshot-with-verified-finals.sqlite3> --as-of 2027-01-01T12:00:00Z \
  --protocol "$V1_PROTOCOL"

# Fixture dry-runs (no live store/DB writes) for grader verification
$PY -m model.pretip_grade grade \
  --fixture model/fixtures/prospective-2027/grading \
  --protocol implementation/prospective-2027/protocol/protocol.draft.json \
  --out-root /tmp/prospective-grading-dry-run
$PY -m model.pretip_grade grade \
  --fixture model/fixtures/prospective-2027/successor \
  --protocol implementation/prospective-2027/protocol/protocol.v2-draft.json \
  --out-root /tmp/prospective-grading-successor-dry-run
```

The first-pair regrade and v2 slot preflight/capture commands require a
restored DB and capture store; the [runbook v2 commands](../implementation/prospective-2027/part-1-fix-4/runbook-v2-commands.md)
give the pinned `--labels-dir`, snapshot, pinned `--as-of` and replay checks.

**First pair status (2026-12-30/31).** Slot `H24@2026-12-30T23:00:00Z`, game
`0022600482` (SAC-BKN), issued `2026-12-30T23:01:03Z`, 48 eligible cases / 96
immutable records: baseline 47 declared `fallback` (`DISCIPLINE_PARTIALLY_VERIFIED`)
+ 1 `abstained` (`abstained_no_personal_history`), candidate 48 `issued`; 0
official zeros from the 14:16Z snapshot. Pre-final grade
`grade-d0dd6f6d3bf03bd3` (content `9c02dd89…`, label package
`lbl-53f1c103da8754a4`): 48/48 outcomes pending, 0 matched pairs,
`releaseConclusion=pending_no_verified_played_outcomes`,
`activationAllowed=false`, coverage baseline 47/48 = 97.92% usable, candidate
48/48 = 100%. The pending grade and original forecasts are retained. This
pair was captured under v1 (`41e92e5d…`); the successor v2 protocol
(`5fd85b11…`) declares a rolling per-record fit-cutoff policy, records missed
slots separately from capture-conditional coverage, and declares baseline
component fallback accounting.

**Post-rebuild status (2027-01-01/02 UTC).** The original v1 pair was
regraded from the tracked first-pair evidence with the rebuilt DB and archived
v1 protocol: `grade-7603562ab76bdf77` (label package
`lbl-07da86cccbd6b07a`), 48 cases, 27 verified played / 21 missing (the
archive has no status rows for those roster players), 27 matched and
release-eligible pairs, `releaseConclusion=pending_headline_minimum`,
`activationAllowed=false`. The first live v2 slot
`H24@2027-01-01T22:00:00Z` (game `0022600493`) was captured at
`2027-01-01T22:26:10Z` (45 cases/90 records; baseline 44 fallback + 1
abstained, candidate 45 issued; `clockMode=live`; `qualifiesForRelease=true`)
and a second slot `H24@2027-01-02T00:00:00Z` (games `0022600494`/`0022600495`)
at `2027-01-01T23:52:00Z` (85 cases/170 records; baseline 82 fallback + 3
abstained, candidate 85 issued; `qualifiesForRelease=true`), then `00:30Z`
(48 cases/96 rows, issue/commit `2027-01-02T00:51:45Z`) and `01:00Z` (99
cases/198 rows, distinct issue `00:55:24Z`/commit `00:55:25Z`), with replay
preserving the original evidence. The cumulative four-slot pending grade is
`grade-ae2c936830217551` (277 pending outcomes). The live v2 baseline is not
release-eligible because the rebuilt DB lacks archived calibration
artifacts/pooled maps (baseline served an uncalibrated fallback); the earlier
`18:00Z` v2 slot was missed and is not label-derivable while uncaptured.
Evidence is in `implementation/prospective-2027/part-1-fix-4/live-20270101/`
and the [live-run report](../implementation/part-1-fix-4-successor-protocol-live-run-20270102.md).
The real rotation v2 package was also regenerated from the rebuilt DB
(`part-2-task-5/diagnostic-2/`; active fixture `fb442881…`, v1 archived under
`part-1-fix-5/rotation-fixture-v1/`); a partial II.6 v2 recheck ran
(`part-2-task-6/rotation-v2-recheck/`: fixture arms unchanged,
`ii5-feasible-real-games` 68 player-games/44 supported with small arm shifts),
while the full rerun/re-pin (scenario A) still needs Task 2 predictions and
Dec 29 Sleeper run sources.

**Regrade after verified finals.** The main DB snapshot dated
`2026-12-30T14:16:42Z` has no verified finals for the 2026-12-31 target games.
Once a DB snapshot with verified finals exists (for example a refreshed
snapshot or later main DB), rerun `ingest-labels` and `grade` with `--db`
pointing at that snapshot; optionally pin `--as-of` for reproducibility.
Do not edit label packages or grades by hand. The 48 target games are
expected to become final after `2026-12-31T23:00:00Z`; the same two commands
produce the first matched scorecard and gate table.

**Next slots.** The 01:00Z (games 483/484) and 02:00Z (485) H24 windows on
2026-12-31 were not captured by this batch. The next eligible H24 windows are
`2026-12-31T22:00:00Z` (game 486, tipoff 2027-01-01T22:00Z) and
`2027-01-01T00:30:00Z` (487/488), `01:00:00Z` (489), `01:30:00Z` (490) and
`2027-01-02T02:30:00Z` (491), then `2027-01-01T18:00:00Z` and later for the
2027-01-02 games; use `preflight` to confirm the eligible universe before
capture. Target dates after 2026-12-31, or a fresher origin snapshot, need a
new protocol/store version and manifest before publication; previously issued
forecasts remain immutable. Collection continues until the frozen protocol's
500-outcome / 8-ISO-week minimum and stop date are met.

[Frozen protocol](../implementation/prospective-2027/protocol/protocol.json) · [I.3 runbook addendum](../implementation/prospective-2027/part-1-task-3/runbook-addendum.md) · [I.4 runbook addendum](../implementation/prospective-2027/part-1-task-4/runbook-addendum.md) · [Open continuation items](tasks.md#open-items-and-continuation)

## Part II follow-up retained-evidence diagnostics (Tasks 2 and 3)

The local raw-data workspace was absent when follow-up Tasks 2 and 3 ran
(no `data/` tree or main/replay database; a main DB and archive-derived data
were rebuilt later for Part I Fix 4, but the Task 2 replay/prediction
artifacts used here remain absent), so they run only on retained tracked
artifacts: Part II.4 `hmm_current` base draws for `fit`,
`confirmation_late` and `diagnostic_repeat`; the Task 2 manifest, outcomes and
episodes; the retained frozen `recent_workload` stores; and the Task 5 E1
cohort for the timing audit. All outputs are bounded
`retrospective_diagnostic` evidence with `activationAllowed=false`; no arm
advances and no serving, dashboard, protocol or main-database path is written.
[Brief](../implementation/prospective-2027/coordinator/part-2-tasks-2-3-brief.md) ·
[Input manifest](../implementation/prospective-2027/coordinator/part-2-tasks-2-3-input-manifest.json) ·
[Merge report](../implementation/merge-20270101-180500.md)

Run from the project root:

```sh
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
PY=model/.venv/bin/python

# Focused tests (44 + 50) and fixture integrity
$PY -m unittest model.test_challenger_bias model.test_challenger_absence
$PY -m model.fixture_integrity verify

# Task 2: probe -> fit -> evaluate on the retained slices (reproducible)
$PY implementation/prospective-2027/part-2-task-2-bias/run_diagnostic.py all
$PY -m unittest model.test_challenger_bias

# Task 3: fit on fit slice, evaluate confirmation_late + diagnostic_repeat, gates/timing audit
$PY implementation/prospective-2027/part-2-task-3-absence/run_diagnostic.py
$PY implementation/prospective-2027/part-2-task-3-absence/evaluate_gates.py
$PY implementation/prospective-2027/part-2-task-3-absence/finalize_artifacts.py --check
```

Task 2 evidence: [part-2-task-2-bias](../implementation/prospective-2027/part-2-task-2-bias/)
(report: [part-2-task-2-signed-median-bias](../implementation/part-2-task-2-signed-median-bias-20270101-172300Z.md)).
Task 3 evidence: [part-2-task-3-absence](../implementation/prospective-2027/part-2-task-3-absence/)
(report: [part-2-task-3-absence-redistribution](../implementation/part-2-task-3-absence-redistribution-20270101-171520.md)).
