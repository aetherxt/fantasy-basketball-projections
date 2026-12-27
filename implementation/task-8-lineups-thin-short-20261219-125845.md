# Task 8 implementation report — lineup changes, thin histories, and short-game risk

**UTC timestamp:** 2026-12-19 12:58:45 UTC (`20261219-125845`)  
**Track copy:** `/home/aether/Documents/fantasy/fantasy-projections-track-8-20261217-142814`  
**Predeclaration:** `implementation/task-8-predeclaration-20261219-113903.md` (written before any holdout performance metric was computed)  
**Source DB (track copy):** `data/player-projections.sqlite3`, SHA-256 `b4a7e6562c7c5332df630e6317abe8f667b0405390c71180073ea0615a5f64ba` (matches the baseline backup). All runs used temporary SQLite backup `/tmp/opencode/task-8-runs-20261219-123118/db.sqlite3`; temporary DB copies and generated run JSON were deleted after producing this report.

## Outcome

All three experiments were implemented as standalone, evaluation-only modules, unit-tested, and replayed in order on a temporary copy of the saved league database. **No predeclared promotion gate passed. The default model, Lock-In odds, public API, CLI, README, usage documentation, plan files, and shared research documents were not changed.** Candidates remain experimental; task 8 is not marked complete in the plan.

| Experiment | Primary block sample / audit | Gate result |
| --- | --- | --- |
| 1. Thin-history replay | Holdout 92 cases, 44 players, 11 dates; cohorts {'zeroHistory': 6, 'oneToSeven': 28, 'newTeam': 58} | Failed: `DEFAULT_KEPT_NO_THIN_HISTORY_CANDIDATE_PASSED_GATE` |
| 2. Pooled teammate-absence pilot | 33 confirmed high-usage absence cases across 21 team-games all season; holdout 28 teammate rows across 3 team-games (minimum 30 required) | Failed/blocked: `INSUFFICIENT_HOLDOUT_SAMPLE` |
| 3. General short-game branch | Holdout 813 eligible screened cases, 32 short cases, 185 players; audit 639 short appearances full store / 175 current season | Failed: `CANDIDATE_DOES_NOT_PASS_ALL_SHORT_GAME_GATE_CONDITIONS` |

## Files changed and integration handoff

### New experimental modules (no shared production edits)
- `fantasy_projections/thin_history.py` (767 lines, SHA-256 `b9bfaebdd2f999b9ccbf987c2af874311962f64c0f3015a2d81a1980783711ee`) — chronological thin-history replay, role-cohort baselines, role-prior candidate profile, paired metrics, predeclared gate, read-only CLI (`python3 -m fantasy_projections.thin_history --db ...`).
- `fantasy_projections/absence_pilot.py` (791 lines, SHA-256 `06b460908ec5eeeb521b5f24b037fba4e536abdd3337f255522adf888c4cc5bf`) — archive `injury_report` / `player_game_status` join in auto-deleted temporary archive storage, high-usage absence screen, pooled ridge adjustment, holdout and leave-one-team-game-out diagnostic, gate, read-only CLI (`python3 -m fantasy_projections.absence_pilot --db ...`).
- `fantasy_projections/short_game.py` (987 lines, SHA-256 `0000c5cb0c20b37a21d91af21e424da910f67f19dbea9a0f6d757538e10c6e89`) — short-game audit plus archived event/report text checks, pooled short-rate fit, Beta-binomial pregame probability, two-component mixture simulator, documented-cap helper/CLI input, paired metrics and gate, read-only CLI (`python3 -m fantasy_projections.short_game --db ...`).

### Tests (only changed baseline file)
- `fantasy_projections/test_form.py` (1586 lines vs 1081 baseline lines; SHA-256 `aa2a58cf81f4c55c69537d12eefd5ca03870f7ad8781ed28363814c4b4d79f2d`) — additive only: imports, helpers `_filled_row` and `_filled_synthetic_histories`, and three `unittest.TestCase` classes (8 tests): `Task8ThinHistoryExperimentTest` (3), `Task8AbsencePilotExperimentTest` (3), `Task8ShortGameExperimentTest` (2). No existing test logic was changed. The exact unified diff against the frozen baseline is in Appendix A.

### Documentation
- `implementation/task-8-predeclaration-20261219-113903.md` (predeclaration, SHA-256 `236e48440683c05f34dcbfdbc4ce19878d3df74eab4b30dc7874c1f475f9d63a`; written before viewing holdout metrics).
- This report.

### Shared files and integration status
No shared production source file, CLI entry point, OpenAPI contract, README, usage doc, plan, or shared research doc was changed. Verified byte-for-byte identical against the frozen baseline manifest / `/tmp/fantasy-projections-merge-20261217-142814/baseline`: `fantasy_projections/service.py`, `model.py`, `form.py`, `sources.py`, `calibration.py`, `context.py`, `closing.py`, `joint.py`, `opportunities.py`, `openapi.json`, `__main__.py`, `evaluation.py`, `backtest.py`, `scorecard.py`, `README.md`, `usage.md`, and `plan/next-model-improvements.md` (plus all other baseline files except the additive test file and the baseline DB copy location). No CLI/OpenAPI/README/usage patch is required because no candidate is active and no user-facing command, field, or model version changed.

**Handoff:** Copy the three new experimental modules and the additive `test_form.py` changes from Appendix A if the integration owner wants the replay tooling/tests available. No changes to `service.py`, `model.py`, `form.py`, `sources.py`, CLI, or OpenAPI are needed for these inactive candidates. Any future promotion requires a separately predeclared validation and explicit integration patches to the shared forecast/calibration paths; the integration notes from these results are: (1) retain the current sparse fallback rather than replacing it with the thin-history candidate, (2) keep absence adjustments inactive until historical tipoff coverage yields a sufficient confirmed holdout sample (recommend expanding archive tipoff coverage and re-running the join before any release backtest; sample is too small for player-specific adjustments), and (3) keep the general short-game branch inactive because the two-component mixture did not beat the current model on holdout accuracy/beat odds/lower-tail and worsened median minutes; no confirmed minutes caps exist in the saved data.

## Predeclared criteria, cohorts, dates, and cutoffs

The full frozen definitions are in `implementation/task-8-predeclaration-20261219-113903.md`; the operative points are:

- **Common replay rules:** temporary DB copies only; saved league scoring weights (`scoringVersion 37f110a6426b573b`); optional empirical rank-CDF calibration and matchup multipliers held off (`calibration=None`); optional role-state/closing inputs not supplied; forecasts issued at target date `T00:00:00+00:00`; only rows with `(date, game)` strictly before the target game and dates strictly before T; role priors, pooled short rates, and pooled absence adjustments fitted strictly before each declared period start. Strict beat rule `FPTS > scoreToBeat`; frozen threshold grids = played-game actual FPTS quantiles `.50/.75/.85/.90` strictly before block start plus reference `22.0`, deduplicated. Metrics: CRPS, median MAE, 50%/80% coverage and mean widths, mean strict beat Brier over frozen grid + reference, reference beat Brier, median-minutes MAE conditional on playing, lower-tail pinball at `tau=0.10`, and `P(actual <= forecast p10)`.
- **Experiment 1 — thin-history replay (run first):** confirmation `2026-10-20..2026-11-30`; primary holdout `2026-12-01..2026-12-15`. History-proxy cohorts (not verified official labels): `zeroHistory` (zero prior played appearances), `oneToSeven` (1–7 prior played appearances), `newTeam` (>=14 prior played NBA appearances and <8 prior played target-team appearances), diagnostic `newTeamObservedTransition` (newTeam subset whose immediately prior played team differs). Arms: `currentFallback` (existing sparse fallback; unavailable for zero history), `roleAverageBaseline` (pooled role/league prior only, parametric independent draws), `rolePriorCandidate` (role-prior-starting quarter profile; empirical-Bayes shrinkage `PRIOR_GAMES=8`, `USAGE_PRIOR_MINUTES=120`, `SHOOTING_PRIOR_ATTEMPTS=50`; target-team-only minutes/usage relearning after team change; prior-team shooting conversion retained; donor pool capped deterministically at 1200 rows/cohort). Predeclared gate: on holdout, candidate strictly lowers FPTS CRPS vs currentFallback on matched current-available cases (`oneToSeven` + `newTeam`) and does not worsen mean strict beat Brier or median-minutes MAE; strictly lowers FPTS CRPS vs roleAverageBaseline separately in each of zeroHistory, oneToSeven, and newTeam; every cohort non-empty. Ties/mixed keep default.
- **Experiment 2 — pooled teammate-absence pilot (run second):** 2026-27 archive (season 2027) streamed via auto-deleted temp storage; completed schedule games through `2026-12-15`; latest archived `injury_report` row per player with `report_time <= tipoff - 3h`; `Out` designations matched to same-team `player_game_status` with `played=False`, `in_box_score=True`, and an existing local appearance outcome row (verified DNP); team requires five verified starters (`starter=True`, `in_box_score=True`); unmatched/missing/contradictory statuses remain unknown/excluded. High-usage absent screen over strictly prior same-team appearances: >=4 prior appearances, median minutes >=24 over up to the last 10 same-team appearances, and `(FGA + 0.44*FTA)` per 36 >=15. Development block before `2026-12-01`; primary holdout `2026-12-01..2026-12-15`. Pooled ridge (`RIDGE_ALPHA=5.0`) fitted chronologically on pre-holdout rows to predict deltas in minutes, usage rate, assist rate; covariates: baseline minutes, baseline usage rate, last verified starter, other confirmed same-team absences, high-usage absent teammates. Arms: `currentAbsenceBaseline` (no adjustment), `pooledAbsenceCandidate` (shifted minutes clipped >=0.5, usage/assist rescaled, other counts scaled, canonical rescoring; applied only to confirmed high-usage absent contexts overall). Predeclared gate: >=30 holdout confirmed high-usage absence team-games AND strict improvement on all primary metrics (minutes MAE, usage MAE, assist MAE, FPTS CRPS, mean beat Brier) on that subset AND no worsening of overall holdout CRPS/beat Brier; declare `INSUFFICIENT_HOLDOUT_SAMPLE` when minimum not met. Leave-one-team-game-out pilot across all confirmed cases is diagnostic only; no player-specific coefficients.
- **Experiment 3 — general short-game branch (run third):** short screen conditional on playing: >=8 prior same-team appearances, median minutes >=24 over up to last 10 prior same-team appearances, actual minutes <=60% of that median. Audit full saved store through `2026-12-15` plus archive checks. Confirmation `2026-10-20..2026-11-30`; primary holdout `2026-12-01..2026-12-15`. Pooled short rate fitted strictly before each period start from eligible screened prior appearances; pregame short probability Beta-binomial posterior toward pooled rate with strength `SHORT_BETA_STRENGTH=6.0`; ordinary component excludes prior classified short appearances from profile (workload/donor); short component mixes personal prior short rows with pre-period pooled short pool (`SHORT_POOL_SHRINK=4.0`), retaining base shot rates/conversion. Arms: `current` (current quarter model draws), `twoComponent` (ordinary/short mixture at `p_short`), `twoComponentIncludeShort` (ablation retaining short rows in ordinary profile), plus `twoComponentWithKnownCap` support (zero real cap cases; synthetic unit test only). Predeclared gate: holdout >=200 eligible cases and >=30 short cases AND `twoComponent` strictly lowers FPTS CRPS, mean strict beat Brier, FPTS p10 pinball, and minutes p10 pinball vs `current` AND minutes median MAE <= current + 0.05. Ties/insufficient/mixed keep default.

## Exact reproduce commands

Run from the track copy. The temporary copy was made with SQLite backup from the track copy; the three experiments were then run in order with their defaults (`drawsPerForecast=120` for thin history, `96` for absence pilot, `96` for short game) and no cap input supplied:

```bash
cd /home/aether/Documents/fantasy/fantasy-projections-track-8-20261217-142814
mkdir -p /tmp/opencode/task-8-runs-20261219-123118
python3 - <<'PY'
import sqlite3, pathlib
src = pathlib.Path("data/player-projections.sqlite3")
dst = pathlib.Path("/tmp/opencode/task-8-runs-20261219-123118/db.sqlite3")
s = sqlite3.connect(f"file:{src.resolve()}?mode=ro", uri=True)
d = sqlite3.connect(dst)
s.backup(d)
d.close(); s.close()
PY
timeout 900 python3 -m fantasy_projections.thin_history --db /tmp/opencode/task-8-runs-20261219-123118/db.sqlite3 > /tmp/opencode/task-8-runs-20261219-123118/thin.json
timeout 600 python3 -m fantasy_projections.absence_pilot --db /tmp/opencode/task-8-runs-20261219-123118/db.sqlite3 > /tmp/opencode/task-8-runs-20261219-123118/absence.json
timeout 1200 python3 -m fantasy_projections.short_game --db /tmp/opencode/task-8-runs-20261219-123118/db.sqlite3 > /tmp/opencode/task-8-runs-20261219-123118/short.json
python3 -m unittest fantasy_projections.test_form fantasy_projections.test_projections -q
```

Source track DB SHA-256 `b4a7e6562c7c5332df630e6317abe8f667b0405390c71180073ea0615a5f64ba`; temporary backup file SHA-256 `ee985b5450f9eca3cdd1262a8210de231a9a45c9d7c475b2b7c0c0a07acb3e72` (SQLite logical backup page layout differs from the source file, whose hash remained unchanged). The short-game audit streamed the 2027 archive event file and the 2026/2027 injury-report files inside auto-deleted temporary storage; archive row counts are live at run time (`246826` 2027 event rows; `71834` and `27309` injury-report rows checked). No raw archive rows were saved.

## Experiment 1 — thin-history replay (ran first)

- **Confirmation:** 1267 cases, 196 players, 40 dates; cohort counts `{'zeroHistory': 67, 'oneToSeven': 414, 'newTeam': 786}`; observed transitions 105; current fallback available 1200; candidate available 1267; prior fit through 2026-10-20 (4 cohorts; pool rows `{'cohort0': 820, 'cohort1': 1200, 'cohort2': 1008, 'cohort3': 1200, 'league': 1200}`); threshold values `[10.6, 16.5, 19.95, 22.35, 22.0]` from 26649 played games strictly before block start.
- **Holdout:** 92 cases, 44 players, 11 dates; cohort counts `{'zeroHistory': 6, 'oneToSeven': 28, 'newTeam': 58}`; observed transitions 10; current fallback available 86; candidate available 92; prior fit through 2026-12-01 (4 cohorts; pool rows `{'cohort0': 913, 'cohort1': 1200, 'cohort2': 1200, 'cohort3': 1200, 'league': 1200}`); threshold values `[10.45, 16.4, 19.8, 22.25, 22.0]` from 33377 played games strictly before block start.

| Block | Cohort | Arm | n | FPTS CRPS | FPTS medMAE | min medMAE | cov50 | cov80 | width80 | mean beat Brier | ref beat Brier |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| confirmation | zeroHistory | currentFallback | 0 | — | — | — | — | — | — | — | — |
| confirmation | zeroHistory | roleAverageBaseline | 67 | 5.17293 | 7.29216 | 12.93769 | 0.25373 | 0.41791 | 16.62530 | 0.08770 | 0.03114 |
| confirmation | zeroHistory | rolePriorCandidate | 67 | 4.02284 | 6.11119 | 11.51167 | 0.40299 | 0.65672 | 18.62097 | 0.07364 | 0.03003 |
| confirmation | oneToSeven | currentFallback | 414 | 2.74940 | 3.67633 | 5.28409 | 0.33092 | 0.57971 | 7.33141 | 0.06280 | 0.03899 |
| confirmation | oneToSeven | roleAverageBaseline | 414 | 3.50262 | 4.93521 | 7.33100 | 0.41304 | 0.67633 | 13.00116 | 0.08373 | 0.04723 |
| confirmation | oneToSeven | rolePriorCandidate | 414 | 3.17032 | 4.53062 | 6.44284 | 0.44203 | 0.77053 | 14.26919 | 0.07426 | 0.04294 |
| confirmation | newTeam | currentFallback | 786 | 2.99097 | 4.13845 | 5.48096 | 0.37023 | 0.63486 | 9.75049 | 0.07656 | 0.04372 |
| confirmation | newTeam | roleAverageBaseline | 786 | 3.96501 | 5.56231 | 8.30967 | 0.40458 | 0.66794 | 14.58761 | 0.10314 | 0.05070 |
| confirmation | newTeam | rolePriorCandidate | 786 | 3.38942 | 4.83540 | 7.29246 | 0.47328 | 0.76972 | 15.75212 | 0.08731 | 0.04471 |
| confirmation | newTeamObservedTransition | currentFallback | 105 | 3.26726 | 4.55071 | 8.17873 | 0.40952 | 0.69524 | 12.26848 | 0.08228 | 0.04223 |
| confirmation | newTeamObservedTransition | roleAverageBaseline | 105 | 4.11465 | 5.52214 | 9.06860 | 0.44762 | 0.66667 | 14.41048 | 0.10753 | 0.05859 |
| confirmation | newTeamObservedTransition | rolePriorCandidate | 105 | 4.01067 | 5.38595 | 9.12181 | 0.41905 | 0.67619 | 16.06762 | 0.10635 | 0.05962 |
| confirmation | overall | currentFallback | 1200 | 2.90763 | 3.97902 | 5.41304 | 0.35667 | 0.61583 | 8.91591 | 0.07181 | 0.04209 |
| confirmation | overall | roleAverageBaseline | 1267 | 3.87780 | 5.44888 | 8.23462 | 0.39937 | 0.65746 | 14.17698 | 0.09599 | 0.04853 |
| confirmation | overall | rolePriorCandidate | 1267 | 3.35133 | 4.80328 | 7.23796 | 0.45935 | 0.76401 | 15.41927 | 0.08233 | 0.04336 |
| holdout | zeroHistory | currentFallback | 0 | — | — | — | — | — | — | — | — |
| holdout | zeroHistory | roleAverageBaseline | 6 | 6.63123 | 9.34583 | 18.19444 | 0.00000 | 0.16667 | 15.87583 | 0.06468 | 0.00383 |
| holdout | zeroHistory | rolePriorCandidate | 6 | 2.96621 | 4.74583 | 8.89778 | 0.33333 | 0.83333 | 16.33333 | 0.01819 | 0.00104 |
| holdout | oneToSeven | currentFallback | 28 | 3.15717 | 4.39196 | 7.53833 | 0.32143 | 0.50000 | 6.69482 | 0.06994 | 0.02887 |
| holdout | oneToSeven | roleAverageBaseline | 28 | 3.32588 | 4.55446 | 7.93976 | 0.50000 | 0.67857 | 13.00536 | 0.06725 | 0.02639 |
| holdout | oneToSeven | rolePriorCandidate | 28 | 3.08630 | 4.35357 | 7.34333 | 0.39286 | 0.78571 | 12.70536 | 0.06273 | 0.02278 |
| holdout | newTeam | currentFallback | 58 | 2.98113 | 4.02069 | 4.73997 | 0.37931 | 0.62069 | 9.49681 | 0.08915 | 0.05653 |
| holdout | newTeam | roleAverageBaseline | 58 | 4.71846 | 6.66810 | 10.89353 | 0.25862 | 0.50000 | 15.54983 | 0.13532 | 0.05565 |
| holdout | newTeam | rolePriorCandidate | 58 | 3.15821 | 4.41379 | 7.45589 | 0.48276 | 0.79310 | 16.78698 | 0.09183 | 0.04590 |
| holdout | newTeamObservedTransition | currentFallback | 10 | 3.93089 | 5.38250 | 8.37850 | 0.40000 | 0.60000 | 13.08850 | 0.11111 | 0.02844 |
| holdout | newTeamObservedTransition | roleAverageBaseline | 10 | 4.49305 | 6.27750 | 11.16417 | 0.30000 | 0.40000 | 15.16400 | 0.11633 | 0.01640 |
| holdout | newTeamObservedTransition | rolePriorCandidate | 10 | 3.86200 | 5.06500 | 10.80217 | 0.50000 | 0.60000 | 17.03350 | 0.10235 | 0.01872 |
| holdout | overall | currentFallback | 86 | 3.03845 | 4.14157 | 5.65107 | 0.36047 | 0.58140 | 8.58453 | 0.08289 | 0.04753 |
| holdout | overall | roleAverageBaseline | 92 | 4.41938 | 6.19946 | 10.47071 | 0.31522 | 0.53261 | 14.79668 | 0.10999 | 0.04337 |
| holdout | overall | rolePriorCandidate | 92 | 3.12380 | 4.41712 | 7.51567 | 0.44565 | 0.79348 | 15.51516 | 0.07817 | 0.03594 |

**Paired results and gate:** On holdout matched current-available cases (n=86), `rolePriorCandidate - currentFallback`: FPTS CRPS `+0.09635`, mean strict beat Brier `-0.00054` (slight improvement), median-minutes MAE `+1.76818`; width80 `+6.87355`, cov50 `+0.09302`, cov80 `+0.20930`. CRPS and minutes MAE worsen, so the matched-current gate fails (`CANDIDATE_DOES_NOT_IMPROVE_CURRENT_FALLBACK`). The candidate did strictly lower CRPS vs `roleAverageBaseline` in every holdout cohort: zeroHistory n=6 delta `-3.66502`, oneToSeven n=28 delta `-0.23958`, newTeam n=58 delta `-1.56025`; overall holdout candidate-minus-role-average CRPS `-1.29558` (n=92), matched current CRPS `+0.09635`. On confirmation matched cases (n=1200), candidate-current CRPS `+0.40621`, mean beat Brier `+0.01100`, median-minutes MAE `+1.58630`; candidate-minus-role-average overall CRPS `-0.52647` (n=1267). Diagnostic `newTeamObservedTransition` holdout (n=10) had candidate CRPS `3.86200` vs current `3.93089` and role average `4.49305`; confirmation subset (n=105) candidate CRPS `4.01067` vs current `3.26726`. **Decision: `DEFAULT_KEPT_NO_THIN_HISTORY_CANDIDATE_PASSED_GATE`; promoted candidate `None`; default model changed = `False`.** Cohorts are strict local-history proxies; official rookie/call-up/trade labels were not verified; zero-history cases have no current fallback to compare.

## Experiment 2 — pooled teammate-absence pilot (ran second)

**Archive join audit (completed games through 2026-12-15):** 382 completed schedule games matched local appearances; 339 games had an archived report row at or before tipoff-3h, 43 had none; 2124 latest eligible `Out` designations; matched/confirmed DNP outcomes = 254. Exclusions: missing status `306`, status not verified DNP `1563`, missing local appearance outcome `1`. Team-games with five verified starters = 764. High-usage confirmed absence cases = 33 across 21 games / 21 team-games. Context teammate rows: 223 across 21 team-games ({'noBaselineProfile': 8} skipped for no baseline profile); development pre-holdout 195 rows / 18 team-games; holdout 28 rows / 3 team-games. Overall holdout played teammate evaluation: 1701 rows ({'noPriorPlayed': 6} skipped for no prior played appearance). Threshold grids: pilot `[10.6, 16.5, 19.95, 22.35, 22.0]` (26717 training games), holdout `[10.45, 16.4, 19.8, 22.25, 22.0]` (33377 training games).

| Dataset | Arm | n | min medMAE | usage-rate MAE | assist-rate MAE | FPTS CRPS | FPTS medMAE | cov50 | cov80 | width80 | mean beat Brier | ref beat Brier |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Holdout confirmed high-usage absence (3 team-games) | currentAbsenceBaseline | 28 | 4.20607 | 0.07740 | 0.04855 | 3.15134 | 4.62321 | 0.39286 | 0.78571 | 12.16161 | 0.11228 | 0.07391 |
| Holdout confirmed high-usage absence (3 team-games) | pooledAbsenceCandidate | 28 | 4.52232 | 0.08324 | 0.04745 | 3.29431 | 4.85893 | 0.25000 | 0.71429 | 12.04107 | 0.11725 | 0.08505 |
| Overall holdout played teammate rows | currentAbsenceBaseline | 1701 | 4.59190 | 0.11694 | 0.06087 | 2.94056 | 4.09026 | 0.46678 | 0.72840 | 11.65989 | 0.09965 | 0.06485 |
| Overall holdout played teammate rows | pooledAbsenceCandidate | 1701 | 4.59711 | 0.11703 | 0.06085 | 2.94292 | 4.09414 | 0.46443 | 0.72722 | 11.65791 | 0.09973 | 0.06503 |
| LOO team-game pilot (21 team-games; diagnostic only) | currentAbsenceBaseline | 223 | 5.14591 | 0.12018 | 0.06113 | 3.27387 | 4.50987 | 0.37220 | 0.67713 | 11.28296 | 0.11033 | 0.07389 |
| LOO team-game pilot (21 team-games; diagnostic only) | pooledAbsenceCandidate | 223 | 5.52821 | 0.12011 | 0.06214 | 3.41579 | 4.70617 | 0.36771 | 0.66368 | 11.33610 | 0.11770 | 0.08049 |

**Paired results and gate:** The holdout confirmed-absence subset has only 3 team-games (28 teammate rows), below the predeclared minimum of 30; the gate is therefore blocked with **`INSUFFICIENT_HOLDOUT_SAMPLE`** (passed = `False`, promoted candidate = `None`). Candidate-minus-baseline deltas on the holdout confirmed subset: minutes MAE `+0.31625`, usage MAE `+0.00584`, assist MAE `-0.00110`, FPTS CRPS `+0.14297`, mean strict beat Brier `+0.00497`. Even ignoring the sample minimum, only assist MAE improved on holdout while minutes, usage, CRPS, and beat Brier worsened. The leave-one-team-game-out pilot (n=223, 21 team-games, 33 absence cases) was diagnostic only and also worsened minutes MAE, assist MAE, CRPS, and beat Brier (usage MAE delta `-0.00007`). Overall holdout candidate-minus-baseline: CRPS `+0.00236`, mean beat Brier `+0.00008`, minutes MAE `+0.00521`; overall also slightly worsened, violating the no-worsening condition. No player-specific coefficients were fitted; no documented minutes restrictions were available/stored. **Decision: keep default unchanged; candidate not promoted.** Unknown handling: Unmatched reports, missing status rows, contradictory players, and teams without five verified starters remain unknown and are excluded from confirmed absences.

## Experiment 3 — general short-game branch (ran third)

**Audit:** Full saved store through 2026-12-15: 639 short appearances across 255 players; quarter-present games 637, quarter-complete games 637; players with quarter data 255; personal fouls >=5 = 18; current-season (from 2026-10-20) short appearances 175 across 99 players; monthly `{'2026-10': 72, '2026-11': 71, '2026-12': 32}`; closing features present/reconciled = 0/0; stored role events = 0. Archive 2027 events: 246826 rows scanned; current-season short games 128, games with any event rows 128, short cases with event coverage 175/175; linked event rows 1965, linked action types `{'Missed Shot': 369, 'Substitution': 351, 'Rebound': 340, 'Foul': 247, 'Made Shot': 232, 'Free Throw': 171, 'Turnover': 153, '': 83, 'Jump Ball': 11, 'Violation': 7, 'Ejection': 1}`. Ejection events linked = 1 (1 case; 0022600170/203110 (Ejection: Second Technical; description "Green Ejection:Second Technical")); injury/exit text hits = 0; foul-out/sixth-foul text hits = 0. Archived injury-report minutes-cap text checks: 2026 71834 rows / 0 hits; 2027 27309 rows / 0 hits. Known caps supplied in real replay = 0; `twoComponentWithKnownCap` was therefore not run as a real performance arm (apply-cap behavior covered by synthetic unit test).

- **Confirmation block:** eligible 2665 (short 143, ordinary 2522), 237 players, 40 dates; short 82 players / 35 dates; pooled fit through 2026-10-20: 10918 eligible appearances across 322 players, 464 short appearances across 224 players (464 with complete quarter data in pooled short donor pool), pooled rate 0.042499; thresholds `[10.6, 16.5, 19.95, 22.35, 22.0]` (26649 training games). Workload shift (all-prior minus ordinary-only workbook medians): mean -0.13172, median -0.01667, nonzero mean -0.24950, 1407/2665 cases shifted, max +0.85000.
- **Holdout block:** eligible 813 (short 32, ordinary 781), 185 players, 13 dates; short 24 players / 13 dates; pooled fit through 2026-12-01: 13583 eligible appearances across 348 players, 607 short appearances across 247 players (605 with complete quarter data in pooled short donor pool), pooled rate 0.044688; thresholds `[10.45, 16.4, 19.8, 22.25, 22.0]` (33377 training games). Workload shift: mean -0.11183, median +0.00000, nonzero mean -0.25756, 353/813 cases shifted, max +0.00000.

| Block | Subset | Arm | n | FPTS CRPS | FPTS medMAE | min medMAE | min medBias | cov50 | cov80 | width80 | mean beat Brier | ref beat Brier |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| confirmation | all | current | 2665 | 3.53617 | 4.92119 | 4.51013 | 0.70774 | 0.46154 | 0.72683 | 14.03778 | 0.15153 | 0.12653 |
| confirmation | all | twoComponent | 2665 | 3.56311 | 4.97215 | 4.64662 | 0.80915 | 0.46191 | 0.73583 | 14.34775 | 0.15156 | 0.12575 |
| confirmation | all | twoComponentIncludeShort | 2665 | 3.51190 | 4.90924 | 4.47913 | 0.50044 | 0.46942 | 0.74559 | 14.39227 | 0.15071 | 0.12624 |
| confirmation | short | current | 143 | 5.37068 | 7.38374 | 14.61413 | 14.61413 | 0.16783 | 0.38462 | 13.00892 | 0.10264 | 0.02315 |
| confirmation | short | twoComponent | 143 | 6.01788 | 8.31993 | 16.52390 | 16.52390 | 0.08392 | 0.22378 | 13.14895 | 0.11174 | 0.02487 |
| confirmation | short | twoComponentIncludeShort | 143 | 5.02267 | 6.98217 | 13.89802 | 13.89802 | 0.19580 | 0.39860 | 13.22028 | 0.09407 | 0.02256 |
| confirmation | ordinary | current | 2522 | 3.43215 | 4.78156 | 3.93722 | -0.08077 | 0.47819 | 0.74623 | 14.09611 | 0.15430 | 0.13239 |
| confirmation | ordinary | twoComponent | 2522 | 3.42392 | 4.78233 | 3.97317 | -0.08189 | 0.48335 | 0.76487 | 14.41572 | 0.15382 | 0.13147 |
| confirmation | ordinary | twoComponentIncludeShort | 2522 | 3.42624 | 4.79170 | 3.94507 | -0.25922 | 0.48493 | 0.76527 | 14.45872 | 0.15393 | 0.13212 |
| holdout | all | current | 813 | 3.30596 | 4.62771 | 3.95242 | 0.13452 | 0.45756 | 0.73924 | 14.17598 | 0.14731 | 0.11610 |
| holdout | all | twoComponent | 813 | 3.34567 | 4.66261 | 4.01593 | 0.09543 | 0.46494 | 0.75769 | 14.57663 | 0.14928 | 0.11871 |
| holdout | all | twoComponentIncludeShort | 813 | 3.32675 | 4.63988 | 3.93542 | -0.08828 | 0.46617 | 0.75892 | 14.64133 | 0.14838 | 0.11743 |
| holdout | short | current | 32 | 5.13319 | 7.06953 | 14.75857 | 14.75857 | 0.15625 | 0.40625 | 13.08359 | 0.11456 | 0.02408 |
| holdout | short | twoComponent | 32 | 5.13595 | 7.05234 | 14.96359 | 14.96359 | 0.18750 | 0.40625 | 13.35703 | 0.11280 | 0.02412 |
| holdout | short | twoComponentIncludeShort | 32 | 4.80650 | 6.63359 | 13.67029 | 13.67029 | 0.21875 | 0.43750 | 13.43125 | 0.10377 | 0.02240 |
| holdout | ordinary | current | 781 | 3.23109 | 4.52766 | 3.50966 | -0.46468 | 0.46991 | 0.75288 | 14.22074 | 0.14865 | 0.11987 |
| holdout | ordinary | twoComponent | 781 | 3.27231 | 4.56469 | 3.56737 | -0.51377 | 0.47631 | 0.77209 | 14.62660 | 0.15078 | 0.12259 |
| holdout | ordinary | twoComponentIncludeShort | 781 | 3.26612 | 4.55819 | 3.53655 | -0.65201 | 0.47631 | 0.77209 | 14.69091 | 0.15021 | 0.12132 |

| Block | Subset | Arm | n | min p10 pinball | min P(actual<=p10) | FPTS p10 pinball | FPTS P(actual<=p10) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| confirmation | all | current | 2665 | 1.20728 | 0.18649 | 1.02939 | 0.15460 |
| confirmation | all | twoComponent | 2665 | 1.26467 | 0.18161 | 1.03885 | 0.14897 |
| confirmation | all | twoComponentIncludeShort | 2665 | 1.17919 | 0.15722 | 1.00481 | 0.13696 |
| confirmation | short | current | 143 | 5.79531 | 0.79021 | 2.11430 | 0.63636 |
| confirmation | short | twoComponent | 143 | 6.78651 | 0.94406 | 2.47066 | 0.77622 |
| confirmation | short | twoComponentIncludeShort | 143 | 5.09197 | 0.74825 | 1.86024 | 0.62238 |
| confirmation | ordinary | current | 2522 | 0.94713 | 0.15226 | 0.96787 | 0.12728 |
| confirmation | ordinary | twoComponent | 2522 | 0.95157 | 0.13838 | 0.95767 | 0.11340 |
| confirmation | ordinary | twoComponentIncludeShort | 2522 | 0.95733 | 0.12371 | 0.95630 | 0.10944 |
| holdout | all | current | 813 | 1.09722 | 0.13161 | 0.95177 | 0.14514 |
| holdout | all | twoComponent | 813 | 1.11903 | 0.11193 | 0.97435 | 0.13038 |
| holdout | all | twoComponentIncludeShort | 813 | 1.08635 | 0.09963 | 0.95858 | 0.11931 |
| holdout | short | current | 32 | 6.38642 | 0.90625 | 1.95883 | 0.59375 |
| holdout | short | twoComponent | 32 | 6.04227 | 0.75000 | 1.91539 | 0.59375 |
| holdout | short | twoComponentIncludeShort | 32 | 5.19214 | 0.65625 | 1.70156 | 0.56250 |
| holdout | ordinary | current | 781 | 0.88051 | 0.09987 | 0.91051 | 0.12676 |
| holdout | ordinary | twoComponent | 781 | 0.91731 | 0.08579 | 0.93579 | 0.11140 |
| holdout | ordinary | twoComponentIncludeShort | 781 | 0.91812 | 0.07682 | 0.92814 | 0.10115 |

**Reference-threshold (22.0) beat-odds calibration (mean predicted beat rate vs actual beat rate):** Holdout all cases: current 0.19397 vs 0.19065; twoComponent 0.19041 vs 0.19065; includeShort 0.18868 vs 0.19065. Holdout short subset actual beat rate 0.00000; predicted current 0.08822, twoComponent 0.08919, includeShort 0.08496. Confirmation all cases: current 0.20590 vs 0.19587; twoComponent 0.20404 vs 0.19587; includeShort 0.20119 vs 0.19587. Confirmation short subset actual beat rate 0.00000; predicted current 0.08013, twoComponent 0.08982, includeShort 0.07816.

**Paired results and gate:** Holdout sample minimum was met (813 eligible >= 200; 32 short >= 30), but `twoComponent - current` on holdout all cases was worse on every primary metric: FPTS CRPS `+0.03971`, mean strict beat Brier `+0.00197`, FPTS p10 pinball `+0.02258`, minutes p10 pinball `+0.02181`; median-minutes MAE delta `+0.06351` exceeded the allowed `+0.05` min. On the holdout short subset, `twoComponent - current` changed CRPS `+0.00276`, mean beat Brier `-0.00176`, FPTS p10 pinball `-0.04344`, minutes p10 pinball `-0.34415`, median-minutes MAE `+0.20503`; on ordinary cases CRPS changed `+0.04122` and median-minutes MAE `+0.05771`. Confirmation all-case paired `twoComponent - current`: CRPS `+0.02694`, mean beat Brier `+0.00003`, FPTS p10 pinball `+0.00947`, minutes p10 pinball `+0.05739`, median-minutes MAE `+0.13650`; short-case CRPS `+0.64721`. The `twoComponentIncludeShort` ablation was better than current on holdout short-subset CRPS (4.80650 vs 5.13319) but worsened all-case CRPS (3.32675 vs 3.30596) and ordinary-subset CRPS (3.26612 vs 3.23109); it was reported for interpretation only (confirmation all-case CRPS was better, `-0.02427`, showing unstable evidence). **Decision: `CANDIDATE_DOES_NOT_PASS_ALL_SHORT_GAME_GATE_CONDITIONS`; promoted candidate `None`; default model changed = `False`.**

## Tests passed

Required command:

```bash
python3 -m unittest fantasy_projections.test_form fantasy_projections.test_projections -q
```

Result: **75 tests ran, OK** (baseline 67 + 8 new Task 8 tests; final run `Ran 75 tests in 0.598s OK`). Coverage includes chronological cutoffs/leakage prevention, cohort classification, shrinkage and trade-conversion retention, mocked archive report cutoff/unknown status exclusions and high-usage screen, line adjustment/ridge finiteness, short-game screen/pooled fit/Beta probability, two-component pregame-only probability/mixture/cap/gate behavior.

## Limitations and blockers

- **Thin history:** cohorts are local-history proxies, not verified official rookie/call-up/trade labels; holdout is small (92 cases; zeroHistory 6, oneToSeven 28, newTeam 58, observed transitions 10); zero-history has no current fallback; candidate beats the simple role-average baseline in every cohort but loses to the existing sparse fallback on holdout CRPS and median-minutes MAE (though beat Brier slightly improved) and widens 80% intervals by +6.87355 min on matched holdout cases; calibration and matchup multipliers were deliberately held off; simulation draws are deterministic at 120.
- **Absence pilot:** archive state is live and may change; 43/382 completed games lacked a report before the 3-hour cutoff; 306 Out designations lacked a status row, 1,563 were not verified DNP, and 1 confirmed DNP lacked a local appearance outcome; only 254 confirmed DNP rows remained, yielding 33 high-usage absence cases across 21 team-games and only 3 holdout team-games / 28 teammate rows (blocked below the 30-team-game minimum); 8 context rows lacked a baseline profile; overall holdout skipped 6 rows with no prior played appearance; pooled team-level covariates only, no player-specific coefficients; even ignoring the sample minimum, candidate worsened holdout minutes/usage/CRPS/beat Brier (only assist MAE improved) and slightly worsened overall holdout CRPS/beat Brier; no documented historical minutes restrictions were stored/applied.
- **Short game:** 637/639 full-store short appearances have quarter-complete data; closing features present/reconciled = 0/0 and stored role events = 0; the live archive had event rows for 175/175 current-season short cases (the earlier plan audit reported 172/175, showing live archive drift), linked 1,965 event rows, found 1 ejection and 0 injury/exit or foul-out/sixth-foul text hits; 0 minutes-cap text hits across 71,834 (2026) and 27,309 (2027) injury-report rows; no real documented caps existed, so cap behavior is synthetic-tested only; holdout has only 32 short cases across 24 players / 13 dates; `twoComponent` worsened holdout all-case CRPS, beat Brier, FPTS p10 pinball, minutes p10 pinball, and median-minutes MAE (delta 0.06351 > 0.05 tolerance), so the gate fails despite meeting sample minima; `twoComponentIncludeShort` was better on holdout short CRPS but worse all-case/ordinary CRPS and unstable across blocks; no default/API/version changes.
- **General:** fixed deterministic simulation draws (120 for thin history, 96 for absence/short) leave noise in small subsets; temporary SQLite backups differ in raw page bytes from the source backup while the source hash stayed unchanged; archive row counts may vary on future runs; no raw archive rows or temporary DB copies were retained.

## Cleanup and hash verification

- Track copy source DB `data/player-projections.sqlite3` SHA-256 remains `b4a7e6562c7c5332df630e6317abe8f667b0405390c71180073ea0615a5f64ba`, matching the baseline backup (`BASELINE.json` `dbSha256` and `MANIFEST.sha256` entry `player-projections.sqlite3`). No production DB, shared `data/`, `fantasy-web/`, `research/`, plan, legacy plan, or shared research files were written; task 8 was not marked complete.
- Baseline `/tmp/fantasy-projections-merge-20261217-142814/baseline` was not modified; all baseline files except the additive `fantasy_projections/test_form.py` change matched `MANIFEST.sha256` (and the baseline DB hash matches the track copy DB).
- Temporary artifacts `/tmp/opencode/task-8-smoke`, `/tmp/opencode/task-8-runs-20261219-123118` (including `db.sqlite3`, `thin.json`, `absence.json`, `short.json`), `/tmp/opencode/task-8-test_form.diff`, and the temporary report generator were deleted before returning; archive raw files existed only inside `sources.archive_files` auto-deleted temporary storage. No temp raw archives or DB copies remain.

## Appendix A — exact diff for changed baseline file `fantasy_projections/test_form.py`

```diff
--- a/fantasy_projections/test_form.py
+++ b/fantasy_projections/test_form.py
@@ -2,6 +2,7 @@
 import math
 import unittest
 from collections import defaultdict
+from contextlib import contextmanager
 from datetime import date, timedelta
 from pathlib import Path
 from tempfile import TemporaryDirectory
@@ -9,8 +10,11 @@
 from unittest import mock
 
 import numpy as np
+import pyarrow as pa
+import pyarrow.parquet as pq
 
-from fantasy_projections import closing, form, role_validation, service
+from fantasy_projections import (absence_pilot, closing, form, role_validation,
+                                 service, short_game, thin_history)
 from fantasy_projections.context import TeamHistory
 from fantasy_projections.model import forecast, make_profile, score
 from fantasy_projections.service import add_role_event, connect, pack, player_view, unpack
@@ -1077,5 +1081,506 @@
                 db.close()
 
 
+def _filled_row(*args, **kwargs):
+    row = make_row(*args, **kwargs)
+    fill_quarter_counts(row, period=3)
+    return row
+
+
+def _filled_synthetic_histories():
+    histories = synthetic_histories()
+    for rows in histories.values():
+        for row in rows:
+            fill_quarter_counts(row, period=3)
+    return histories
+
+
+class Task8ThinHistoryExperimentTest(unittest.TestCase):
+    def test_thin_history_cohorts_and_chronological_leakage(self):
+        rows = [make_row(i, day=f"2026-10-{i + 1:02d}", team="AAA", game=f"a{i}")
+                for i in range(14)]
+        target = make_row(20, day="2026-12-02", team="BBB", game="target")
+        cohorts, transition = thin_history._cohorts_for(rows, target, rows)
+        self.assertEqual(cohorts, ["newTeam"])
+        self.assertTrue(transition)
+        cohorts, transition = thin_history._cohorts_for(rows[:3], rows[3], rows)
+        self.assertEqual(cohorts, ["oneToSeven"])
+        self.assertFalse(transition)
+        cohorts, _ = thin_history._cohorts_for([], target, [target])
+        self.assertEqual(cohorts, ["zeroHistory"])
+        # Eight prior appearances with the target team excludes newTeam even
+        # after a long career elsewhere.
+        mixed = [make_row(i, day=f"2026-09-{i + 1:02d}", team="OLD", game=f"old{i}")
+                 for i in range(10)]
+        mixed += [make_row(i, day=f"2026-10-{i + 1:02d}", team="BBB", game=f"new{i}")
+                  for i in range(8)]
+        cohorts, transition = thin_history._cohorts_for(mixed, target, mixed)
+        self.assertNotIn("newTeam", cohorts)
+        self.assertFalse(transition)
+
+        # Selection hides the target and every later row from its own forecast.
+        history = {
+            "p1": rows[:3] + [
+                make_row(30, day="2026-12-02", team="BBB", game="target"),
+                make_row(31, day="2026-12-20", team="BBB", game="future"),
+            ],
+        }
+        cases = thin_history._select_cases(history, "2026-12-01", "2026-12-15")
+        self.assertEqual(len(cases), 1)
+        case = cases[0]
+        self.assertEqual(case["target"]["game"], "target")
+        self.assertEqual(len(case["priorPlayed"]), 3)
+        self.assertTrue(all(str(r["date"]) < "2026-12-02" for r in case["rowsBefore"]))
+        self.assertFalse(any(r["game"] in {"target", "future"} for r in case["rowsBefore"]))
+
+        # Role priors and donor pools ignore rows on/after cutoff, and frozen
+        # thresholds ignore future scores.
+        histories = _filled_synthetic_histories()
+        baseline_histories = copy.deepcopy(histories)
+        histories["future"] = [_filled_row(0, day="2026-12-02", game="future-game",
+                                           minutes=40, fga=40, fgm=30, fg3a=10,
+                                           fg3m=8, fta=20, ftm=18)]
+        pool = thin_history.fit_prior_pool(histories, "2026-12-01", {})
+        self.assertEqual(pool["through"], "2026-12-01")
+        for info in pool["pools"].values():
+            self.assertTrue(all(str(r["date"]) < "2026-12-01" for r in info["rows"]))
+        base_thresholds, meta = thin_history.frozen_thresholds(
+            histories, thin_history.DEFAULT_WEIGHTS, "2026-12-01")
+        clean_thresholds, clean_meta = thin_history.frozen_thresholds(
+            baseline_histories, thin_history.DEFAULT_WEIGHTS, "2026-12-01")
+        self.assertEqual(meta["trainingGames"], 8 * 16)
+        self.assertEqual(clean_meta["trainingGames"], meta["trainingGames"])
+        self.assertEqual(base_thresholds, clean_thresholds)
+        self.assertGreater(len(base_thresholds), 0)
+
+    def test_thin_history_shrinkage_and_trade_conversion_retention(self):
+        histories = _filled_synthetic_histories()
+        # A 2-game same-team player: usage shrinks 20% toward the role prior.
+        thin_rows = [_filled_row(i, day=f"2026-11-0{i + 1}", game=f"thin{i}",
+                                 player="thin", team="DEN", minutes=30,
+                                 fga=20, fgm=8, fg3a=6, fg3m=2, fta=8, ftm=6)
+                     for i in range(2)]
+        histories["thin"] = thin_rows
+        pool = thin_history.fit_prior_pool(histories, "2026-12-01", {})
+        target = {"date": "2026-12-02", "game": "target", "team": "DEN"}
+        profile = thin_history.build_candidate_profile(thin_rows, target, pool, {})
+        self.assertIsNotNone(profile)
+        meta = profile["rolePriorMetadata"]
+        self.assertAlmostEqual(meta["personalExposureWeight"], 2 / 10, places=5)
+        self.assertFalse(meta["relearnedAfterTeamChange"])
+        prior = form._prior_for(pool["priors"], meta["cohort"] if isinstance(meta["cohort"], int) else None,
+                                "rates")
+        # Expected Gamma-Poisson posterior for two 30-minute games.
+        expected_rates = [
+            (2 * (20 - 6) + 120 * prior["fga2"]) / (60 + 120),
+            (2 * 6 + 120 * prior["fga3"]) / (60 + 120),
+            (2 * 8 + 120 * prior["fta"]) / (60 + 120),
+        ]
+        np.testing.assert_allclose(profile["rates"][0], expected_rates, atol=1e-9)
+
+        # Trade: no target-team rows means usage is pure role/league prior,
+        # while prior-team shooting attempts still inform conversion.
+        old_rows = [_filled_row(i, day=f"2026-11-0{i + 1}", game=f"old{i}",
+                                player="traded", team="AAA", minutes=30,
+                                fga=20, fgm=3, fg3a=8, fg3m=0, fta=6, ftm=1)
+                    for i in range(4)]
+        # Opponent team rows keep the target team change explicit.
+        histories["traded"] = old_rows
+        pool = thin_history.fit_prior_pool(histories, "2026-12-01", {})
+        traded_target = {"date": "2026-12-02", "game": "trade-target", "team": "BBB"}
+        traded = thin_history.build_candidate_profile(old_rows, traded_target, pool, {})
+        meta = traded["rolePriorMetadata"]
+        self.assertTrue(meta["relearnedAfterTeamChange"])
+        self.assertEqual(meta["personalUsageGames"], 0)
+        self.assertEqual(meta["personalExposureWeight"], 0.0)
+        self.assertEqual(meta["priorTeamConversionAttempts"], 4 * (20 + 6))
+        prior_rates = form._prior_for(
+            pool["priors"], meta["cohort"] if isinstance(meta["cohort"], int) else None, "rates")
+        expected_prior = [prior_rates["fga2"], prior_rates["fga3"], prior_rates["fta"]]
+        np.testing.assert_allclose(traded["rates"][0], expected_prior, atol=1e-9)
+        prior_conv = form._prior_for(
+            pool["priors"], meta["cohort"] if isinstance(meta["cohort"], int) else None,
+            "conversion")
+        self.assertNotAlmostEqual(traded["conversion"][0][0], prior_conv["fg2"], places=4)
+        self.assertNotAlmostEqual(traded["conversion"][0][1], prior_conv["fg3"], places=4)
+
+    def test_thin_history_replay_block_smoke(self):
+        histories = _filled_synthetic_histories()
+        histories["thin"] = [
+            _filled_row(i, day=f"2026-11-2{i}", game=f"thin{i}", player="thin",
+                        team="DEN", minutes=30, fga=12, fgm=5, fg3a=4, fg3m=1,
+                        fta=4, ftm=3)
+            for i in range(3)
+        ]
+        histories["thin"].append(_filled_row(10, day="2026-12-02", game="thin-target",
+                                             player="thin", team="DEN", minutes=28,
+                                             fga=11, fgm=5, fg3a=4, fg3m=1,
+                                             fta=4, ftm=3))
+        scoring = dict(thin_history.DEFAULT_WEIGHTS)
+        report = thin_history.replay_block(
+            (histories, {}, scoring, []), "2026-12-02", "2026-12-02",
+            draws=12, max_cases=6)
+        self.assertGreaterEqual(report["sample"]["cases"], 1)
+        self.assertEqual(report["sample"]["drawsPerForecast"], 12)
+        self.assertGreaterEqual(report["overall"]["models"]["roleAverageBaseline"]["n"], 1)
+        self.assertGreaterEqual(report["overall"]["models"]["rolePriorCandidate"]["n"], 1)
+        repeated = thin_history.replay_block(
+            (histories, {}, scoring, []), "2026-12-02", "2026-12-02",
+            draws=12, max_cases=6)
+        self.assertEqual(report["overall"]["models"]["rolePriorCandidate"]["fptsCrps"],
+                         repeated["overall"]["models"]["rolePriorCandidate"]["fptsCrps"])
+
+
+class Task8AbsencePilotExperimentTest(unittest.TestCase):
+    def test_absence_high_usage_screen_boundaries(self):
+        rows = [make_row(i, day=f"2026-11-{i + 1:02d}", game=f"g{i}", team="T1",
+                         minutes=30, fga=12, fta=4) for i in range(5)]
+        result = absence_pilot.high_usage_screen(rows)
+        self.assertTrue(result["eligible"])
+        self.assertAlmostEqual(result["medianMinutes"], 30.0)
+        self.assertGreater(result["usagePer36"], 15.0)
+        self.assertFalse(absence_pilot.high_usage_screen(rows[:3])["eligible"])
+        low_minutes = [make_row(i, day=f"2026-11-{i + 1:02d}", game=f"m{i}", team="T1",
+                                minutes=20, fga=12, fta=4) for i in range(5)]
+        self.assertEqual(absence_pilot.high_usage_screen(low_minutes)["reason"],
+                         "MEDIAN_MINUTES_BELOW")
+        low_usage = [make_row(i, day=f"2026-11-{i + 1:02d}", game=f"u{i}", team="T1",
+                              minutes=30, fga=5, fta=1) for i in range(5)]
+        self.assertEqual(absence_pilot.high_usage_screen(low_usage)["reason"],
+                         "USAGE_PER36_BELOW")
+        # Only the last ten prior appearances enter the median/usage screen.
+        mixed = [make_row(i, day=f"2026-09-{i + 1:02d}", game=f"old{i}", team="T1",
+                          minutes=10, fga=1, fta=0) for i in range(2)]
+        mixed += [make_row(10 + i, day=f"2026-11-{i + 1:02d}", game=f"new{i}",
+                           team="T1", minutes=30, fga=12, fta=4) for i in range(10)]
+        self.assertTrue(absence_pilot.high_usage_screen(mixed)["eligible"])
+
+    def test_absence_join_report_cutoff_unknown_handling_and_screen(self):
+        histories = {}
+        appearance_index = {}
+        # g1 tipoff 2026-12-02T00:00Z -> report cutoff 2026-12-01T21:00Z.
+        game = {"id": "g1", "date": "2026-12-02",
+                "tipoff": "2026-12-02T00:00:00+00:00"}
+        for pid in ("p_high", "p_late"):
+            rows = [make_row(i, day=f"2026-11-{i + 10:02d}", game=f"{pid}-{i}",
+                             player=pid, team="T1", minutes=30, fga=12, fta=4)
+                    for i in range(5)]
+            histories[pid] = rows
+        histories["p_high"].append({"game": "g1", "date": "2026-12-02",
+                                    "player": "p_high", "team": "T1", "min": 0,
+                                    "status": "dnp"})
+        histories["p_low"] = [make_row(i, day=f"2026-11-{i + 10:02d}",
+                                       game=f"p_low-{i}", player="p_low", team="T1",
+                                       minutes=30, fga=12, fta=4) for i in range(3)]
+        appearance_index[("g1", "p_high")] = histories["p_high"][-1]
+        appearance_index[("g1", "p_low")] = {"game": "g1", "date": "2026-12-02",
+                                             "player": "p_low", "team": "T1", "min": 0}
+        reports = [
+            # Latest eligible report is Out.
+            {"game_id": "g1", "player_id": "p_high", "team_id": "T1",
+             "status": "Questionable", "report_time": "2026-12-01T17:00:00+00:00",
+             "reason": "Injury/Illness", "detail": "Ankle"},
+            {"game_id": "g1", "player_id": "p_high", "team_id": "T1",
+             "status": "Out", "report_time": "2026-12-01T18:00:00+00:00",
+             "reason": "Injury/Illness", "detail": "Ankle"},
+            {"game_id": "g1", "player_id": "p_high", "team_id": "T1",
+             "status": "Out", "report_time": "2026-12-01T21:00:00+00:00",
+             "reason": "Injury/Illness", "detail": "Ankle"},
+            # Report exactly after cutoff must be ignored; earlier report is Q.
+            {"game_id": "g1", "player_id": "p_late", "team_id": "T1",
+             "status": "Questionable", "report_time": "2026-12-01T18:00:00+00:00",
+             "reason": "Injury/Illness", "detail": "Knee"},
+            {"game_id": "g1", "player_id": "p_late", "team_id": "T1",
+             "status": "Out", "report_time": "2026-12-01T22:00:00+00:00",
+             "reason": "Injury/Illness", "detail": "Knee"},
+            {"game_id": "g1", "player_id": "p_missing_status", "team_id": "T1",
+             "status": "Out", "report_time": "2026-12-01T18:00:00+00:00",
+             "reason": "Injury/Illness", "detail": "Hip"},
+            {"game_id": "g1", "player_id": "p_not_dnp", "team_id": "T1",
+             "status": "Out", "report_time": "2026-12-01T18:00:00+00:00",
+             "reason": "Injury/Illness", "detail": "Wrist"},
+            {"game_id": "g1", "player_id": "p_no_local", "team_id": "T1",
+             "status": "Out", "report_time": "2026-12-01T18:00:00+00:00",
+             "reason": "Injury/Illness", "detail": "Back"},
+            {"game_id": "g1", "player_id": "p_team_mismatch", "team_id": "T1",
+             "status": "Out", "report_time": "2026-12-01T18:00:00+00:00",
+             "reason": "Injury/Illness", "detail": "Foot"},
+            {"game_id": "g1", "player_id": "p_low", "team_id": "T1",
+             "status": "Out", "report_time": "2026-12-01T18:00:00+00:00",
+             "reason": "Injury/Illness", "detail": "Illness"},
+        ]
+        statuses = []
+        for pid, played in (("p_high", False), ("p_late", False),
+                            ("p_not_dnp", True), ("p_no_local", False),
+                            ("p_team_mismatch", False), ("p_low", False)):
+            statuses.append({
+                "game_id": "g1", "player_id": pid,
+                "team_id": "T2" if pid == "p_team_mismatch" else "T1",
+                "played": played, "in_box_score": True, "starter": False,
+                "status": "out" if not played else "played",
+                "reason": None, "comment": None,
+            })
+        for i in range(5):
+            statuses.append({
+                "game_id": "g1", "player_id": f"starter{i}", "team_id": "T1",
+                "played": True, "in_box_score": True, "starter": True,
+                "status": "played", "reason": None, "comment": None,
+            })
+        with TemporaryDirectory() as tmp:
+            inj_path = Path(tmp) / "injury.parquet"
+            status_path = Path(tmp) / "status.parquet"
+            pq.write_table(pa.Table.from_pylist(reports), inj_path)
+            pq.write_table(pa.Table.from_pylist(statuses), status_path)
+
+            @contextmanager
+            def fake_archive_files(season, supplied):
+                yield {"injury_report": inj_path, "player_game_status": status_path}
+
+            store = {"histories": histories, "appearanceIndex": appearance_index,
+                     "games": [game]}
+            with patch.object(absence_pilot.sources, "archive_files", fake_archive_files):
+                result = absence_pilot.collect_absence_join(store, archive_season=2027)
+        self.assertEqual(result["completedGames"], 1)
+        self.assertEqual(result["gamesWithReportBeforeCutoff"], 1)
+        self.assertEqual(result["gamesWithoutReportBeforeCutoff"], 0)
+        self.assertEqual(result["outDesignations"], 6)
+        self.assertEqual(result["matchedConfirmedDnp"], 2)
+        self.assertEqual(result["exclusions"], {
+            "missingStatus": 1, "teamMismatch": 1,
+            "missingLocalAppearanceOutcome": 1, "statusNotVerifiedDnp": 1})
+        self.assertEqual(result["teamGamesWithFiveVerifiedStarters"], 1)
+        self.assertEqual(result["highUsageConfirmedAbsenceCases"], 1)
+        self.assertEqual(result["highUsageConfirmedAbsenceGames"], 1)
+        self.assertEqual(result["highUsageConfirmedAbsenceTeamGames"], 1)
+        context = result["contexts"][("g1", "T1")]
+        self.assertEqual(context["confirmedAbsentCount"], 2)
+        self.assertEqual(context["otherAbsentCount"], 1)
+        self.assertEqual(context["highUsageAbsentCount"], 1)
+        self.assertEqual(result["matchedSet"], {("g1", "p_high"), ("g1", "p_low")})
+
+    def test_absence_line_adjustment_and_ridge_finiteness(self):
+        line = {"min": 30.0, "fga": 15, "fg3a": 5, "fta": 4, "fgm": 7, "fg3m": 2,
+                "ftm": 3, "pts": 19, "ast": 5, "oreb": 1, "dreb": 5, "stl": 1,
+                "blk": 0, "tov": 2, "pf": 2, "tf": 0, "ff": 0}
+        adjusted = absence_pilot.adjust_absence_line(line, 4.0, -0.05, 0.02)
+        self.assertAlmostEqual(adjusted["min"], 34.0)
+        usage = (adjusted["fga"] + 0.44 * adjusted["fta"]) / adjusted["min"]
+        self.assertAlmostEqual(usage, (15 + 0.44 * 4) / 30.0 - 0.05, delta=0.04)
+        self.assertAlmostEqual(adjusted["ast"] / adjusted["min"],
+                               5 / 30.0 + 0.02, delta=0.02)
+        self.assertEqual(adjusted["pts"],
+                         2 * (adjusted["fgm"] - adjusted["fg3m"])
+                         + 3 * adjusted["fg3m"] + adjusted["ftm"])
+        clipped = absence_pilot.adjust_absence_line(line, -50.0, -9.0, -9.0)
+        self.assertEqual(clipped["min"], 0.5)
+        self.assertGreaterEqual(clipped["fga"], 0)
+        self.assertGreaterEqual(clipped["ast"], 0)
+        capped = absence_pilot.adjust_absence_line(line, 8.0, 0.0, 0.0, minutes_cap=25.0)
+        self.assertEqual(capped["min"], 25.0)
+        train_rows = [
+            {"features": {"baselineMinutes": 28.0, "baselineUsage": 0.35,
+                          "lastStarter": 1.0, "otherAbsentCount": 0.0,
+                          "highUsageAbsentCount": 1.0},
+             "prediction": {"deltaMinutes": 1.5, "deltaUsage": 0.02, "deltaAssist": 0.01}},
+            {"features": {"baselineMinutes": 24.0, "baselineUsage": 0.30,
+                          "lastStarter": 0.0, "otherAbsentCount": 1.0,
+                          "highUsageAbsentCount": 1.0},
+             "prediction": {"deltaMinutes": 0.5, "deltaUsage": 0.0, "deltaAssist": -0.01}},
+            {"features": {"baselineMinutes": 32.0, "baselineUsage": 0.40,
+                          "lastStarter": 1.0, "otherAbsentCount": 0.0,
+                          "highUsageAbsentCount": 2.0},
+             "prediction": {"deltaMinutes": 2.0, "deltaUsage": 0.03, "deltaAssist": 0.02}},
+        ]
+        models = absence_pilot._fit_models(train_rows, alpha=1.0)
+        for model in models.values():
+            self.assertIsNotNone(model)
+            pred = absence_pilot._ridge_predict(model, [train_rows[0]])
+            self.assertTrue(np.isfinite(pred[0]))
+
+
+class Task8ShortGameExperimentTest(unittest.TestCase):
+    def test_short_game_screen_pooled_fit_and_probability(self):
+        prior = [make_row(i, day=f"2026-01-{i + 1:02d}", game=f"s{i}", team="T1",
+                          minutes=30) for i in range(8)]
+        target = make_row(10, day="2026-02-01", game="target", team="T1", minutes=18)
+        result = short_game.screen_appearance(target, prior)
+        self.assertTrue(result["eligible"])
+        self.assertTrue(result["short"])  # 18 <= .6 * 30
+        ordinary = make_row(11, day="2026-02-01", game="ordinary", team="T1", minutes=19)
+        self.assertTrue(short_game.screen_appearance(ordinary, prior)["eligible"])
+        self.assertFalse(short_game.screen_appearance(ordinary, prior)["short"])
+        self.assertFalse(short_game.screen_appearance(target, prior[:7])["eligible"])
+        low_median = [make_row(i, day=f"2026-01-{i + 1:02d}", game=f"l{i}", team="T1",
+                               minutes=20) for i in range(8)]
+        self.assertFalse(short_game.screen_appearance(target, low_median)["eligible"])
+        # Older games outside the ten-game lookback do not determine the median.
+        lookback = [make_row(i, day=f"2025-12-{i + 1:02d}", game=f"old{i}", team="T1",
+                             minutes=36) for i in range(2)]
+        lookback += [make_row(i, day=f"2026-01-{i + 1:02d}", game=f"new{i}", team="T1",
+                              minutes=20) for i in range(10)]
+        self.assertFalse(short_game.screen_appearance(target, lookback)["eligible"])
+
+        p_none = short_game.short_probability(0, 0, 0.04)
+        self.assertAlmostEqual(p_none, 0.04)
+        p_high = short_game.short_probability(3, 10, 0.04)
+        self.assertGreater(p_high, 0.04)
+        self.assertLess(p_high, 0.30)
+        self.assertAlmostEqual(
+            p_high, (6 * 0.04 + 3) / (6 + 10), places=9)
+
+        histories = {
+            "p": [_filled_row(i, day=f"2026-01-{i * 2 + 1:02d}", game=f"p{i}",
+                              player="p", team="T1", minutes=30) for i in range(8)],
+        }
+        histories["p"].append(_filled_row(20, day="2026-01-17", game="short",
+                                          player="p", team="T1", minutes=10,
+                                          fga=3, fgm=1, fg3a=1, fg3m=0, fta=0, ftm=0))
+        histories["p"].append(_filled_row(21, day="2026-01-19", game="post",
+                                          player="p", team="T1", minutes=30))
+        pooled_before = short_game.fit_pooled_short(histories, "2026-01-17")
+        self.assertEqual(pooled_before["shortAppearances"], 0)
+        self.assertTrue(all(str(r["date"]) < "2026-01-17"
+                            for r in pooled_before["shortPoolRows"]))
+        pooled_after = short_game.fit_pooled_short(histories, "2026-01-20")
+        self.assertEqual(pooled_after["shortAppearances"], 1)
+        self.assertGreater(pooled_after["pooledShortRate"], 0.0)
+        self.assertTrue(all(str(r["date"]) < "2026-01-20"
+                            for r in pooled_after["shortPoolRows"]))
+        self.assertEqual(len(pooled_after["shortPoolRows"]), 1)
+
+        classified, short_keys = short_game.classify_prior_short_rows(
+            histories["p"], "T1")
+        self.assertEqual(short_keys, {("2026-01-17", "short")})
+        self.assertEqual(sum(1 for x in classified if x["eligible"]), 2)
+
+    def test_short_game_two_component_pregame_cap_and_gate(self):
+        histories = {
+            "p": [_filled_row(i, day=f"2026-01-{i * 2 + 1:02d}", game=f"p{i}",
+                              player="p", team="T1", minutes=30) for i in range(8)],
+            "q": [_filled_row(i, day=f"2026-01-{i * 2 + 2:02d}", game=f"q{i}",
+                              player="q", team="T1", minutes=30) for i in range(9)],
+        }
+        histories["p"] += [
+            _filled_row(20, day="2026-01-18", game="shortP", player="p",
+                        team="T1", minutes=10, fga=3, fgm=1, fg3a=1, fg3m=0,
+                        fta=0, ftm=0),
+            _filled_row(21, day="2026-01-20", game="postP", player="p",
+                        team="T1", minutes=30),
+        ]
+        histories["q"] += [
+            _filled_row(30, day="2026-01-21", game="shortQ", player="q",
+                        team="T1", minutes=10, fga=3, fgm=1, fg3a=1, fg3m=0,
+                        fta=0, ftm=0),
+        ]
+        pooled = short_game.fit_pooled_short(histories, "2026-01-22")
+        self.assertGreater(pooled["shortAppearances"], 0)
+        target_day = date(2026, 2, 1)
+        rows_before = histories["p"][:9]  # hide postP; include shortP
+        base = make_profile(rows_before, "T1", target_day)
+        ordinary = make_profile([r for r in rows_before if r["game"] != "shortP"],
+                                "T1", target_day)
+        self.assertIsNotNone(base)
+        self.assertIsNotNone(ordinary)
+        short_rows = [r for r in rows_before if r["game"] == "shortP"]
+        short_profile = short_game.build_short_component_profile(
+            ordinary, short_rows, pooled, target_day, "T1")
+        self.assertIsNotNone(short_profile)
+        np.testing.assert_allclose(short_profile["rates"], ordinary["rates"])
+        np.testing.assert_allclose(short_profile["conversion"], ordinary["conversion"])
+        self.assertAlmostEqual(float(short_profile["quarterWeights"].sum()), 1.0, places=9)
+        self.assertEqual(short_profile["shortComponentMetadata"]["personalShortRows"], 1)
+        self.assertEqual(short_profile["shortComponentMetadata"]["pooledShortRows"],
+                         len(pooled["shortPoolRows"]))
+
+        ordinary_only = short_game.mixture_lines(
+            seed=1001, draws=100, p_short=0.0, ordinary_profile=ordinary,
+            short_profile=short_profile)
+        short_only = short_game.mixture_lines(
+            seed=1001, draws=100, p_short=1.0, ordinary_profile=ordinary,
+            short_profile=short_profile)
+        mixed = short_game.mixture_lines(
+            seed=1001, draws=200, p_short=0.5, ordinary_profile=ordinary,
+            short_profile=short_profile)
+        repeated = short_game.mixture_lines(
+            seed=1001, draws=200, p_short=0.5, ordinary_profile=ordinary,
+            short_profile=short_profile)
+        self.assertEqual(len(ordinary_only), 100)
+        self.assertEqual(len(short_only), 100)
+        self.assertEqual([l["min"] for l in mixed], [l["min"] for l in repeated])
+        mixed_minutes = [float(l["min"]) for l in mixed]
+        self.assertTrue(any(m <= 15 for m in mixed_minutes))
+        self.assertTrue(any(m >= 25 for m in mixed_minutes))
+        self.assertTrue(all(float(l["min"]) <= 15 for l in short_only))
+
+        cap_lines = short_game.apply_minutes_cap_to_lines(mixed[:40], 20.0)
+        self.assertTrue(all(float(l["min"]) <= 20.0 for l in cap_lines))
+        saw_unchanged = False
+        saw_capped = False
+        for original, capped in zip(mixed[:40], cap_lines):
+            if float(original["min"]) <= 20.0:
+                saw_unchanged = True
+                self.assertEqual(capped, original)
+            else:
+                saw_capped = True
+                self.assertEqual(capped["min"], 20.0)
+                self.assertLessEqual(capped["fga"], original["fga"])
+                self.assertEqual(capped["pts"],
+                                 2 * (capped["fgm"] - capped["fg3m"])
+                                 + 3 * capped["fg3m"] + capped["ftm"])
+        self.assertTrue(saw_unchanged)
+        self.assertTrue(saw_capped)
+
+        # Target outcome does not enter its own pregame probability/classification.
+        case_a = histories["p"][:9] + [_filled_row(40, day="2026-02-02",
+                                                   game="ta", player="p", team="T1",
+                                                   minutes=10)]
+        case_b = copy.deepcopy(case_a)
+        case_b[-1] = _filled_row(40, day="2026-02-02", game="tb", player="p",
+                                 team="T1", minutes=30)
+        pool_fixed = short_game.fit_pooled_short({"p": histories["p"]}, "2026-01-25")
+        cases_a = short_game._select_cases({"p": case_a}, "2026-02-02", "2026-02-02")
+        cases_b = short_game._select_cases({"p": case_b}, "2026-02-02", "2026-02-02")
+        self.assertEqual(len(cases_a), 1)
+        self.assertEqual(len(cases_b), 1)
+        self.assertEqual(cases_a[0]["priorShort"], cases_b[0]["priorShort"])
+        self.assertEqual(cases_a[0]["priorEligible"], cases_b[0]["priorEligible"])
+        self.assertNotEqual(cases_a[0]["actualShort"], cases_b[0]["actualShort"])
+        for case in (cases_a[0], cases_b[0]):
+            self.assertTrue(all(str(r["date"]) < "2026-02-02"
+                                for r in case["rowsBefore"]))
+        self.assertGreaterEqual(pool_fixed["eligibleAppearances"], 1)
+
+        # Gate decisions: insufficient sample, passing candidate, and tie.
+        base_metrics = {
+            "n": 250, "minutesMedianMae": 3.0, "fptsCrps": 3.2,
+            "meanStrictBeatBrier": 0.12, "fptsP10Pinball": 1.0,
+            "minutesP10Pinball": 0.8,
+        }
+        improved = {**base_metrics, "minutesMedianMae": 3.02, "fptsCrps": 3.1,
+                    "meanStrictBeatBrier": 0.11, "fptsP10Pinball": 0.9,
+                    "minutesP10Pinball": 0.7}
+        holdout = {
+            "sample": {"eligible": 250, "short": 30},
+            "all": {"models": {"current": base_metrics,
+                               "twoComponent": improved}},
+        }
+        decision = short_game.gate_decision(holdout)
+        self.assertTrue(decision["passed"])
+        tie = copy.deepcopy(holdout)
+        tie["all"]["models"]["twoComponent"]["fptsCrps"] = 3.2
+        self.assertFalse(short_game.gate_decision(tie)["passed"])
+        small = copy.deepcopy(holdout)
+        small["sample"] = {"eligible": 100, "short": 10}
+        decision_small = short_game.gate_decision(small)
+        self.assertFalse(decision_small["passed"])
+        self.assertEqual(decision_small["reason"], "INSUFFICIENT_HOLDOUT_SAMPLE")
+        # A tie in any required primary metric fails.
+        mixed_arm = copy.deepcopy(holdout)
+        mixed_arm["all"]["models"]["twoComponent"]["minutesP10Pinball"] = 0.8
+        self.assertFalse(short_game.gate_decision(mixed_arm)["passed"])
+
+
+
+
 if __name__ == "__main__":
     unittest.main()
```
