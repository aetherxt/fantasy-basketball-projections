# Task 6: Weekly paths, weekly highs, and historical player comparisons

- **Report timestamp:** `2026-12-19T12:53:11Z` (generated with `date -u`; filename stamp `20261219-125311`)
- **Track copy:** `/home/aether/Documents/fantasy/fantasy-projections-track-6-20261217-142814`
- **Frozen baseline:** `/tmp/fantasy-projections-merge-20261217-142814/baseline`
- **Scope:** Task 6 of `plan/next-model-improvements.md`. Shared plan/research docs were not edited; task completion is not marked in the plan.
- **Published default unchanged:** independent played-game paths remain the default; `shared_role` stays experimental because its predeclared holdout gate failed.

## Outcome summary

1. Weekly Lock-In comparisons keep all existing keys and add `weeklyBestIfPlays` (`p10`, `p25`, `p50`, `p75`, `p90`) and `pathModelVersion`. Empty/unavailable game sets yield `null` weekly-best quantiles and weekly probability; one usable game inherits that game's conditional draw distribution and exact beat probability. The default path remains `weekly-lockin-independent-1` / `dependence: "independent_played_game_draws"`.
2. The experimental shared-role challenger (`weekly-lockin-shared-role-1` / `dependence: "shared_role_weekly_paths"`) preserves each game's marginal distribution through a Gaussian copula with shared role/workload factor (`rho = 0.40`). It is available for replay/evaluation only and is not promoted.
3. `weeklyHighs` adds `byQualifyingGames` buckets `one`, `two`, `threePlus` (each `median` nullable and `weeks`), per-week verified `scheduledGames`, `playedGames`, `qualifyingGames`, `scheduleVerified`/`scheduleSource`, floor sensitivity variants, timestamped restriction exclusions, and schedule coverage metadata.
4. `roleComparison` adds `recent` (last 8 played appearances) and `prior` (immediately preceding 20 played appearances) as of the selected revision with no overlap, reporting sample sizes, minutes, starts, start-label coverage, minutes-weighted FPTS per 36, missing coverage reasons, team spells, restriction counts, and pooled role-prior evidence (`pooledPrior` / `observedVersusPooled` with 240 exposure and 250 attempt pooling weights).
5. Task 6 synthetic contract fixtures were added under `fantasy_projections/fixtures/task6/`, and a chronological replay + predeclared gate was implemented and executed on a temporary baseline copy. The gate failed on Brier improvement and paired week-block interval; CRPS and coverage checks passed. The honest decision is `KEEP_INDEPENDENT_DEFAULT_SHARED_ROLE_EXPERIMENTAL_GATE_NOT_PASSED`.

## Changes and files

### New task-owned modules

| File | Contents |
| --- | --- |
| `fantasy_projections/weekly.py` | `simulate_weekly_paths` (deterministic ordered games, Gaussian-copula shared-role path, matched idiosyncratic draws, exact single-game inheritance, empty/unavailable null result), path version constants, `quantiles`, schedule/decisions fixture loaders and validators, `boundaries_for`, `provisional_week_for`, `verified_schedule_counts`, `schedule_game`. |
| `fantasy_projections/player_outputs.py` | Restriction normalization and filtering (`minutes_cap`, `minutes_restriction`, timestamped `knownFrom`), floor variants (`default`, `percent50`, `percent70`, `fixed10`, `fixed15`, `fixed20`), weekly-high builders/buckets, verified schedule week counts, last-8/prior-20 role comparison and pooled prior evidence, fixture loaders and `fixture_evidence`. |
| `fantasy_projections/weekly_validation.py` | Frozen predeclaration loader/verifier, read-only SQLite comparator, point-in-time candidate cohort selection with deterministic per-week cap, frozen threshold generation, independent vs shared-role paired Brier/CRPS/coverage/width metrics, week-block bootstrap, predeclared gate/decision, fixture check, limitations, CLI `python3 -m fantasy_projections.weekly_validation --db PATH`. |
| `fantasy_projections/fixtures/task6/schedule.json` | Contract-shaped schedule fixture (see below). |
| `fantasy_projections/fixtures/task6/decisions.json` | Contract-shaped task 4 decision fixture with saved odds and an unresolved final. |
| `fantasy_projections/fixtures/task6/predeclared_criteria.json` | Timestamped frozen predeclaration artifact. |

### Shared files modified in this track (integration handoff required)

| File | Diff summary |
| --- | --- |
| `fantasy_projections/model.py` | Imports `Path` and `weekly`; `comparisons(..., path_model="independent", n_paths=..., role_correlation=0.40, seed=None)` resolves/validates path models, calls `weekly.simulate_weekly_paths`, keeps existing keys, adds `weeklyBestIfPlays` and `pathModelVersion`, uses `shared_role_weekly_paths` dependence for the challenger, and preserves `missingGameIds`/per-game odds. `history(..., schedule=None, team=None, as_of=None, restrictions=None, role_events=None, role_priors=None, week_schedule=None, cutoff_date=None)` uses `player_outputs` for floor sensitivity, weekly buckets/schedule/restriction exclusions, role-comparison, per-game restriction tags, and missing-starter summary. |
| `fantasy_projections/service.py` | Snapshot payload saves optional `rolePriors` (`form_priors`); `player_view(..., path_model="independent")` forwards path model to `comparisons`; `player_history(..., schedule=None, role_priors=None, restrictions=None)` resolves point-in-time rows via `_known_player_rows` (blank legacy `known_from` included; active revisions override current rows), reads role events, loads path-based schedule fixtures, and reconstructs pooled priors read-only via `_history_role_priors` when older snapshots lack `rolePriors`. `service.connect()` and schema migrations are intentionally unchanged. |
| `fantasy_projections/openapi.json` | Additive contract documentation: `History` response schema (replacing generic `Object` on the history route), `Player.lockInComparisons`, and new schemas `WeeklyPathComparison`, `WeeklyHighBucket`, `WeeklyHighBuckets`, `WeeklyHighWeek`, `WeeklyHighs`, `RoleWindow`, `RoleComparison`, `History`. Existing paths/keys remain. |
| `README.md` | Documents independent default/experimental shared role, new output fields, fixtures, replay command, predeclared gate results, and shared-file handoff. |
| `usage.md` | Documents Lock-In `weeklyBestIfPlays`/`pathModelVersion`, empty/single-game behavior, weekly-high buckets/schedule/floor/restrictions, role comparison fields/coverage, fixtures, replay command, and report link. |
| `fantasy_projections/test_projections.py` | Adds `WeeklyPlayerOutputsTest` covering path determinism/marginals/single-game/empty/errors, Lock-In additions and legacy keys, weekly-high buckets/floor variants/restrictions/schedule, role comparison windows/coverage/pooled priors/as-of, fixture contract validation, and predeclaration/gate helpers. |
| `fantasy_projections/test_form.py` | Adds `Task6ServiceHistoryTest` covering `service.player_history` point-in-time revisions, schedule fixture counts, timestamped restrictions, role comparison/pooled priors, saved vs reconstructed `rolePriors`, and `player_view` independent/shared-row/single-game outputs. |

### Task-owned files not modified outside the track

No changes were made to `plan/next-model-improvements.md`, `plan/next-model-improvements-legacy.md`, shared research docs, `data/player-projections.sqlite3`, sibling tracks, or the baseline copy. The main database SHA-256 remains `b4a7e6562c7c5332df630e6317abe8f667b0405390c71180073ea0615a5f64ba`.

## Fixtures and contract coverage

| Fixture path | SHA-256 | Contract coverage |
| --- | --- | --- |
| `fantasy_projections/fixtures/task6/schedule.json` | `0057deb1704f37ba5c480d578fcb1bff68b304f3be948b401b73c71646b83014` | `scheduleVersion` (`task6-schedule-fixture-2026-12-17T00:00:00+00:00`), `knownFrom`, 3 boundaries with `leagueId`, `season`, `week`, `startAt`, `endAt`, `source`, `verified`; 6 games (`0022600901`–`0904`, `0022601002`, `0022601101`) with `gameId`, `week`, `tipoff`, `verifiedTipoff`, `weekAssignmentSource`, `weekAssignmentVerified`; optional `homeTeamId`/`awayTeamId`, `previousWeek`, `originalTipoff`. Includes one-game week (DEN/LAL in week 10; also week 11), cross-week postponement (`0022600903` `previousWeek: 9`, `week: 10`), and unknown tipoff (`0022600904` with null `tipoff`/`verifiedTipoff`). |
| `fantasy_projections/fixtures/task6/decisions.json` | `df05880a6983a5f8d0fe9995fc6388a76de324afa8df764a7cb2c768f965d064` | Top-level `fixtureVersion`/`knownFrom`, 3 task 4 decisions with `decisionId`, `leagueId`, `rosterId`, `playerId`, `week`, `decisionAt`, `deadline`, `scoreToBeat`, `gameIds`, `forecastIssuedAt`, `issuedAt`, `modelVersion`, `scoringVersion`, `odds` (`selectedGameIds`, `pBeatsScoreIfPlaysSelectedGames`, `games[]` with `gameId`/`forecastId`/`forecastBasis`/`pBeatsScoreIfPlays`), `gradeStatus`, `result`. Decision `task6-dec-0002` has saved `weeklyBestIfPlays`/`pathModelVersion` and unresolved final (`pending`, `FINAL_UNRESOLVED`, null `strictBeat`). |
| `fantasy_projections/fixtures/task6/predeclared_criteria.json` | `bfba5c1dbf1086ba67233fb967337ee4e5722e3c56ed46b5f683f03cf39adae1` | Frozen `criteriaVersion`, `frozenAt`, cohort, coverage, thresholds, metric/gate margins, path-model settings, schedule grouping caveat, and gate rule. |

Fixture loading helpers:

```python
from fantasy_projections import player_outputs, service, weekly

schedule = player_outputs.load_schedule_fixture(
    "fantasy_projections/fixtures/task6/schedule.json")
decisions = weekly.decisions_fixture(
    "fantasy_projections/fixtures/task6/decisions.json")
counts, metadata = player_outputs.schedule_week_counts(
    schedule, {"1610612743"}, as_of="2026-12-17T10:27:02+00:00")
```

`service.player_history(db, snapshot, player_id, 10, "appearances", schedule="fantasy_projections/fixtures/task6/schedule.json")` loads the fixture directly. `weekly.schedule_fixture(path)` and `weekly.decisions_fixture(path)` validate and return the same fixture objects.

## Predeclared criteria (frozen before opening the holdout)

- **Artifact:** `fantasy_projections/fixtures/task6/predeclared_criteria.json`
- **Frozen at:** `2026-12-19T11:14:58Z` (`frozenAtRunStamp: 20261219-111458`) before any holdout replay was run; `weekly_validation.WEEKLY_GATE` mirrors the same constants and `load_predeclared()` rejects a tampered artifact.
- **Cohort:** player-week unit; development weeks 1–7 (`2026-10-20`..`2026-12-06`), holdout weeks 8–9 (`2026-12-07`..`2026-12-15`); all played appearances in the week (1–4 selected games required); at least 8 prior played appearances strictly before week start; every selected game must have a usable `assumes_playing` point-in-time forecast; cutoff week start `00:00 UTC` using only rows dated before week start and known by cutoff; deterministic cap 240 per week by smallest `SHA-256(playerId:week)`.
- **Minimum coverage:** development >= 500 cases, holdout >= 200 cases, 2 holdout week blocks, >= 50 cases per holdout week, usable case fraction >= 0.95.
- **Thresholds:** quantiles `.50/.75/.85/.90` of all played-game actual FPTS strictly before development start `2026-10-20`, plus reference `22.0`; tie never beats.
- **Gate margins:** shared-role weekly strict-beat Brier gain >= `0.002` absolute; 95% paired week-block bootstrap (2000 resamples, seed `20261219`) lower bound > 0 and point estimate >= `0.002`; weekly-best CRPS worsening <= `0.005`; all minimum coverage checks pass.
- **Path models:** default `independent`; challenger `shared_role`; `rho = 0.40`; 5000 weekly path draws; 320 per-game forecast draws; deterministic SHA-256 keys with matched idiosyncratic draws across arms; single game inherits its game distribution.
- **Comparator caveat frozen in artifact:** provisional saved-schedule `NBA weekNumber` grouping; Task 5 verified matchup boundaries not merged in this track; point-in-time re-forecasts replace saved snapshots because saved forecasts begin after the appearance cutoff.

## Replay validation

### Command and comparator

Run on a temporary copy of the frozen baseline database (the validator opens SQLite read-only; the temporary copy was removed after the run):

```sh
tmpdir=$(mktemp -d /tmp/opencode/task-6-XXXXXX)
cp /tmp/fantasy-projections-merge-20261217-142814/baseline/player-projections.sqlite3 "$tmpdir/db.sqlite3"
python3 -m fantasy_projections.weekly_validation --db "$tmpdir/db.sqlite3"
rm -rf "$tmpdir"
```

- **Model / scoring:** `quarter-role-closing-6`, scoring version `37f110a6426b573b`.
- **Baseline snapshot used for comparator metadata:** issued `2026-12-17T10:27:02+00:00`, `dataThrough 2026-12-15`, snapshot `modelVersion quarter-role-closing-5`, current week 9. Saved snapshot forecasts have no gradeable outcomes yet, so the replay uses point-in-time week-start re-forecasts with the published `forecast` function and saved calibration configuration `validation:37f110a6426b573b:quarter-role-closing-5`.
- **Schedule input:** saved baseline `inputs` schedule (`knownFrom 2026-12-16T12:31:32+00:00`), 1,230 regular-season games, 3,224 team-game rows, provisional `NBA weekNumber` grouping.
- **Threshold values:** `[10.6, 16.5, 19.95, 22.35]` from 26,649 pre-development played games plus reference `22.0`.

### Sample sizes

| Split | Selected candidates | Usable cases | Usable fraction |
| --- | ---: | ---: | ---: |
| Development weeks 1–7 | 1,680 | 1,608 | 0.95714 |
| Holdout weeks 8–9 | 480 | 475 | 0.98958 |
| All | 2,160 | 2,083 | 0.96435 |

- Holdout week blocks: week 8 = 236 usable cases from 240 selected; week 9 = 239 usable cases from 240 selected.
- Excluded usable-candidate cases: 77 total, all `TEAM_CHANGED_OR_ROSTER_UNAVAILABLE` (5 during holdout).
- Distinct players: 450; distinct dates: 52.
- Selected-games distribution (all): 1 game = 502, 2 = 482, 3 = 787, 4 = 312. Holdout: 1 = 292, 2 = 134, 3 = 49, 4 = 0.
- Per-week selected/usable (development weeks 1–7): 240/187, 240/236, 240/235, 240/237, 240/239, 240/236, 240/238.

### Holdout metrics

| Metric | Independent (`weekly-lockin-independent-1`) | Shared role (`weekly-lockin-shared-role-1`) | Difference / note |
| --- | ---: | ---: | --- |
| Mean strict-beat Brier (4 frozen thresholds) | 0.104439 | 0.103121 | Gain independent − shared = 0.001319 (required >= 0.002) |
| Reference Brier (`scoreToBeat = 22.0`) | 0.077383 | 0.076265 | Gain 0.001118 |
| Weekly-best CRPS | 2.954990 | 2.925107 | Shared − independent = −0.029883 (tolerance <= 0.005) |
| 50% interval coverage / width | 0.522105 / 7.175395 | 0.543158 / 7.362237 | — |
| 80% interval coverage / width | 0.795789 / 13.756705 | 0.813985 / 14.207947 | — |
| Paired case count | 475 | 475 | Shared Brier better 106, equal 294, worse 75 |

Week blocks: week 8 paired Brier gain `0.002654` (independent `0.109774`, shared `0.107119`); week 9 paired Brier gain `0.000000` (independent `0.099172`, shared `0.099172`); the week 9 block contains single-game cases where the inherited game distribution is identical across arms. Development weeks 1–7 showed independent Brier `0.113186` vs shared `0.111494` (gain `0.001692`) and CRPS change `-0.029835`; those development figures were not used to change the gate.

### Paired week-block bootstrap and gate

- Bootstrap: 2,000 resamples of holdout week blocks `[8, 9]`, seed `20261219`; week-block means `{8: 0.002654, 9: 0.0}`; point estimate `0.001327`; 95% interval `[0.000000, 0.002654]`.
- Gate checks:
  - Coverage: **passed** (all five checks true; holdout 475 >= 200, 2 blocks, min week 236 >= 50, usable fraction 0.98958 >= 0.95).
  - Brier improvement: **failed** (`0.001319 < 0.002`).
  - Paired week-block interval: **failed** (lower bound `0.0` is not > 0; point estimate `0.001327 < 0.002`).
  - CRPS tolerance: **passed** (`-0.029883 <= 0.005`).
- Decision: `gatePassed: false`, `promotedCandidate: null`, `defaultPathModel: "independent"`, `defaultChangedByReplay: false`, `challengerStatus: "experimental"`, `reason: "KEEP_INDEPENDENT_DEFAULT_SHARED_ROLE_EXPERIMENTAL_GATE_NOT_PASSED"`, `failedChecks: ["brierImprovement", "pairedWeekBlockInterval"]`.
- Interpretation: shared-role paths improve average Brier and CRPS modestly in the small two-week holdout, but the Brier gain is below the predeclared meaningful margin and the week-block interval is not strictly positive. The independent default stays unchanged and the shared-role path remains experimental replay/evaluation output only.

## Integration handoff

### Shared-file diffs and instructions

The frozen baseline is `/tmp/fantasy-projections-merge-20261217-142814/baseline`; the track copy is `/home/aether/Documents/fantasy/fantasy-projections-track-6-20261217-142814`. Review the exact shared diffs before merging:

```sh
diff -u /tmp/fantasy-projections-merge-20261217-142814/baseline/fantasy_projections/model.py \
  fantasy_projections/model.py
diff -u /tmp/fantasy-projections-merge-20261217-142814/baseline/fantasy_projections/service.py \
  fantasy_projections/service.py
diff -u /tmp/fantasy-projections-merge-20261217-142814/baseline/fantasy_projections/openapi.json \
  fantasy_projections/openapi.json
diff -u /tmp/fantasy-projections-merge-20261217-142814/baseline/README.md README.md
diff -u /tmp/fantasy-projections-merge-20261217-142814/baseline/usage.md usage.md
```

**Task-owned files to copy unchanged:** `fantasy_projections/weekly.py`, `fantasy_projections/player_outputs.py`, `fantasy_projections/weekly_validation.py`, `fantasy_projections/fixtures/task6/`, the new test classes in `fantasy_projections/test_form.py` and `fantasy_projections/test_projections.py`, and this report.

**`service.connect()` handoff:** no changes are required from Task 6. The track copy's `service.connect()` database schema/migration logic is unchanged from baseline; weekly-high/role-comparison reads use existing `appearances`, `appearance_revisions`, `role_events`, and `snapshots` tables, and `rolePriors` is an optional snapshot JSON payload field (older snapshots reconstruct the catalog read-only). Do not add a Task 6 table or `ALTER TABLE` to `service.connect()`.

**Migration registry handoff:** no Task 6 migration entry. Integration should keep Task 4 and Task 5 task-owned migrations registered in the shared migration path as they land, run them twice on a restored copy for idempotency, and verify `PRAGMA integrity_check` and existing row counts. Task 6 adds only optional snapshot payload data (`rolePriors`), which needs no schema migration and remains backward compatible.

**CLI handoff:** existing shared `projections`, `player-lookup`, and `player-history` CLI commands and HTTP routes automatically return the additive fields because `service.player_view`/`service.player_history` changed. No required shared CLI patch is in this track. The replay command is the standalone module CLI `python3 -m fantasy_projections.weekly_validation --db PATH` (it opens the DB read-only and prints JSON). If integration wants a shared `__main__.py` subcommand, add an optional wrapper equivalent to:

```python
weekly = sub.add_parser("weekly-validation", help="Run the Task 6 weekly path replay")
weekly.add_argument("--db", type=Path, required=True)
# in dispatch:
elif options.action == "weekly-validation":
    from .weekly_validation import replay
    db = connect_readonly(options.db)
    try:
        result = replay(db)
    finally:
        db.close()
```

Do not expose the shared-role path as a default query/CLI option; if a challenger switch is later added, keep the default `independent` and label `shared_role` experimental.

**OpenAPI handoff:** merge the additive schema additions in `fantasy_projections/openapi.json`: `WeeklyPathComparison` on `Player.lockInComparisons`, `WeeklyHighs`/`WeeklyHighBucket`/`WeeklyHighBuckets`/`WeeklyHighWeek`, `RoleWindow`/`RoleComparison`, `History`, and the history route's 200 response changing from generic `Object` to `History`. Existing endpoints, parameters, and response keys remain.

**Model/service handoff:** apply the additive hunks described above in `model.py` and `service.py` (`comparisons`, `history`, snapshot `rolePriors`, `player_view(..., path_model=...)`, `_known_player_rows`, `_history_role_priors`, `player_history`). Preserve existing snapshot reads and the independent default. The only behavior change for legacy snapshots is read-time inclusion of blank-`known_from` appearance rows as legacy initial versions and read-only pooled-prior reconstruction when `rolePriors` is absent.

**README/usage handoff:** merge the documentation updates in `README.md` and `usage.md` (new fields, fixture paths, replay command, gate result, handoff note). Reconciliation should preserve other tracks' sections; no shared plan/research files were changed by Task 6.

**Task 4 and Task 5 integration requirements:**

- **Task 5:** supply the verified schedule/boundary input and exact import or fixture-loading command in its handoff. Task 6's fixture shape and loader are `fantasy_projections/fixtures/task6/schedule.json` and `player_outputs.load_schedule_fixture(path)` / `weekly.schedule_fixture(path)`. The replay's current `weekly_validation._load_schedule(db)` uses the saved baseline schedule's provisional `NBA weekNumber` grouping. Integration must replace that provisional grouping with Task 5's verified `matchup_week_boundaries`/schedule resolver (start-inclusive/end-exclusive intervals, verified tipoffs, resolved postponement assignment) and rerun the replay on a restored temporary DB copy with the unchanged predeclared artifact hash. Historical `service.player_history` already accepts a schedule fixture path via `schedule=...`; integrated history should pass Task 5's verified schedule input or saved `weekSchedule` mapping instead.
- **Task 4:** integrate the real `lock_in_decisions` / `lock_in_decision_results` records and saved odds payloads once merged; decision `task6-dec-0002` demonstrates the required pending/unresolved-final behavior (`gradeStatus: "pending"`, `reason: "FINAL_UNRESOLVED"`, original probabilities preserved) and the synthetic fixture should remain a regression test. The historical replay gate is based on point-in-time re-forecast player-week cases, not synthetic fixture decisions; integrated validation should rerun the replay with real Task 4 records as available and rerun the fixture tests.
- **Promotion rule after merge:** keep the predeclared criteria artifact unchanged (`sha256 bfba5c1dbf1086ba67233fb967337ee4e5722e3c56ed46b5f683f03cf39adae1`). Promote shared-role only if a rerun passes every predeclared check (coverage, Brier margin, paired week-block interval, CRPS tolerance); otherwise retain independent default and experimental label. On this baseline the gate failed, so no default flip is authorized by this report.

## Limitations

- Week grouping in replay is provisional saved-schedule NBA `weekNumber`; Task 5 verified matchup boundaries were not merged in this track, so integrated rerun with Task 5's input is required before final sign-off.
- Baseline data ends `2026-12-15`; holdout week 9 is incomplete (Monday–Tuesday only) and kept as an intact week block.
- Saved baseline snapshot forecasts start `2026-12-17` and have no completed outcomes; historical grading uses point-in-time re-forecasts from the published forecast function and saved calibration configuration, not saved snapshot odds. Prospective saved-odds validation waits for future outcomes.
- Replay team membership is conservatively recovered from prior played rows; cases whose selected-week team differs from the last prior played team are excluded as `TEAM_CHANGED_OR_ROSTER_UNAVAILABLE` (77 cases). Role-HMM states and closing probabilities are not reconstructed for each weekly cutoff, and per-game forecast draws are generated fresh per cutoff.
- Shared-role dependence assumes one Gaussian-copula role/workload factor with predeclared `rho = 0.40`, preserves marginals only approximately through empirical quantile mapping, and single-game cases inherit the game distribution identically in both arms.
- Task 6 fixture decisions are synthetic regression coverage and are not graded in the historical gate; integrated replay with real Task 4 records waits for the merge.
- Older snapshots without `rolePriors` reconstruct the pooled catalog read-only from point-in-time appearance rows; this is deterministic and does not write to the database, but costs read-time compute.
- The predeclared criteria artifact is intentionally frozen and was not altered after opening the holdout.

## Tests passed

- Command: `python3 -m unittest fantasy_projections.test_form fantasy_projections.test_projections -q`
- Result: **74 tests OK**.
- Added tests:
  - `test_projections.WeeklyPlayerOutputsTest.test_weekly_paths_challenger_marginals_single_game_and_determinism`
  - `test_projections.WeeklyPlayerOutputsTest.test_lockin_comparisons_add_weekly_best_and_keep_existing_keys`
  - `test_projections.WeeklyPlayerOutputsTest.test_weekly_highs_buckets_floor_sensitivity_restrictions_and_schedule`
  - `test_projections.WeeklyPlayerOutputsTest.test_role_comparison_last8_prior20_coverage_pooled_evidence_and_as_of`
  - `test_projections.WeeklyPlayerOutputsTest.test_task6_fixtures_contract_and_validation`
  - `test_projections.WeeklyPlayerOutputsTest.test_task6_predeclaration_artifact_and_validation_gate_helpers`
  - `test_form.Task6ServiceHistoryTest.test_player_history_schedule_restrictions_role_comparison_and_revisions`
- Additional verification: full replay reran on a temporary baseline copy and reproduced the same criteria hash, thresholds, sample sizes, metrics, gate, and decision; OpenAPI JSON parses; fixture hashes and main DB hash verified; temporary replay files removed before completion.
