# Part II task 1 — shared point-in-time feature data and model-testing contract

- **Report UTC timestamp:** `2026-12-20T09:36:01Z` (`20261220-093601`)
- **Track copy:** `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-track-p2-t1-20261220-073300`
- **Shared handoff directory:** `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-p2-shared-20261220-073300`
- **Status:** completed experimental task 1 contract handoff; no candidate promoted; production defaults unchanged
- **Frozen predeclaration:** `implementation/part-2-task-1-shared-feature-replay-predeclaration-20261220-090328.json` — SHA-256 `36b2f48646a7d747ab3252c66d40ad7082d69005849086870d3996d51831e177`
- **Frozen contract manifest:** `implementation/part-2-task-1-shared-contract-manifest-20261220-090328.json` — SHA-256 `e27410182708d6f42ea09853c3d7ee196bff1bed2e3d493c3da504d3fe2ba8d5`
- **Track DB:** `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-track-p2-t1-20261220-073300/data/player-projections.sqlite3` — SHA-256 `773fa1f4f08cc8210842f5dff3a146994655d67ce6ea27f05dbd2e26f06bcfde` (`77225984` bytes, unchanged, read-only use)

## Outcome

Part II task 1 is implemented and verified. It provides the reusable origin-aware point-in-time feature builder (`ml_features.py`), shared replay adapter and contracts (`ml_replay.py`), lazy experimental `ml` CLI dispatcher (`__main__.py`), versioned fixture package, frozen predeclaration/contract, a compressed full read-only prepared dataset and shared handoff artifacts for tasks 2–8.

All 324 tests pass (284 existing baseline tests + 40 new tests); targeted new tests pass 40/40; `py_compile`, JSON validation, fixture validations, checksum checks and read-only DB checks pass. No forbidden paths were modified and no default forecast, odds, Lock-In, Sleeper, pruning, API schema or shared migration behavior was changed.

## Scope and frozen contract

The frozen predeclaration and contract manifest were written at `2026-12-20T09:03:28Z` (`20261220-090328`) **before** full real-dataset export and before any candidate training/replay work. Earlier synthetic fixture and bounded plumbing probes were contract-only and were not used for model selection or tuning. The single normative artifact set for tasks 2–8 is:

- `implementation/part-2-task-1-shared-feature-replay-predeclaration-20261220-090328.json` / `.md` / `.json.sha256` — frozen predeclaration; data snapshot, splits/weights, feature summary, fixture hashes, budgets, planned commands, gaps and prohibitions.
- `implementation/part-2-task-1-shared-contract-manifest-20261220-090328.json` / `.md` / `.json.sha256` — frozen shared contract manifest; source versions, ordered feature columns/groups/levels, split manifest, canonical scoring configs, case/outcome records, candidate/artifact/exposure/component contracts, shared metrics, coverage gaps, budgets and task 2–8 handoff boundaries.
- `fantasy_projections/fixtures/part2_task1/` — versioned fixture package, static prepared fixture datasets, exposure/component examples, feature schema, README and `SHA256SUMS`.
- `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-p2-shared-20261220-073300` — compact shared handoff copy for tasks 2–8 (predeclaration, contract, fixtures, source code, prepared full dataset, summaries/manifests/replay reports, hashes and README).

Post-freeze implementation changes were limited to experimental glue and label fixes: (1) `mf.write_feature_dataset` qualification in the `build-features` CLI path, (2) compact `scenarioIdCount`/`scenarioIdsSha256` output from `validate-component`, (3) deriving the default canonical primary league id (`1411448359499075584`) and per-target-date season start-year label (`2025`/`2026`) for cases and outcomes when a real-DB export does not pass explicit `--league`/`--season` (fixture builders still pass their own explicit league/season values), and (4) inferring the evaluation league id for `replay-baseline` summary output. No frozen contract schema, split definition, scoring weight, feature column order or fixture content changed.

## Deliverables and source hashes

| File | Lines | SHA-256 |
| --- | ---: | --- |
| `fantasy_projections/ml_features.py` | 2066 | `55189f7457d74649fd1386714dbe478124bdce50db3086129aaa0246ba1ec15c` |
| `fantasy_projections/ml_replay.py` | 2034 | `c1209b1471742ac9d835505ced6f2372ffe8bad6908ef0c6b3e285100e9c4d7a` |
| `fantasy_projections/__main__.py` | 609 | `d17dc526bda9d7f51a7b787325dfa2ca2e38917996877103c0d49b37337fa49c` |
| `fantasy_projections/test_ml_features.py` | 681 | `c4d04c660966e8f0de8cfdecc6dddd6aababf380216053d333041933f64e84c0` |
| `fantasy_projections/test_ml_replay.py` | 1136 | `26d15000d297be80e177592bcb4a9dffc81c3771474d8ec63f0ae86b14906f0e` |

Key implementation points:

- `ml_features.py`: origin-aware builder using Part I `replay_origin` evidence slices, strict noon-UTC date cutoff, Part I NBA identity mapping, normal scorer (`model.score`/`events`/`scoring_version`), saved profiles, HMM and quarter/closing helpers; `FeatureDatasetBuilder`, `build_pregame_case`, outcome records, compressed dataset I/O, fixture helpers; origin/outcome separation; monthly `calendarMonthPrefixFit` HMM policy; optional Part I advanced/opportunity blocks with explicit availability flags.
- `ml_replay.py`: split manifest/folds/threshold freezing, candidate interface validation and fit/predict isolation, baseline and Doubtful/Out status override, artifact versioning/hash verification/read-only load, direct-score and rescoreable box output validation, alternate scoring rescoring, exposure/component contracts, shared metrics/strata/paired block bootstrap, raw temporary storage opt-in, experimental CLI helpers and read-only DB export.
- `__main__.py`: lazy experimental `ml` subcommands (`validate-exposure`, `validate-component`, `validate-fixture`, `build-features`, `summarize-dataset`, `build-manifest`, `replay-baseline`); ordinary forecasting/API imports never trigger ML fitting.
- Tests: `test_ml_features.py` (22 tests) and `test_ml_replay.py` (18 tests) cover every required audit case, contract rule and CLI path.

## Pinned environment and data snapshot

- Interpreter: `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python`; Python `3.14.10`, NumPy `2.5.5`, SciPy `1.18.1`, scikit-learn `1.10.0`, PyArrow `26.0.1`.
- Source DB: SHA-256 `773fa1f4f08cc8210842f5dff3a146994655d67ce6ea27f05dbd2e26f06bcfde`, 77225984 bytes; read-only URI or temporary copies only; never refreshed.
- Appearances: 42546 rows across 217 dates (2025-10-21..2026-12-15), 674 players, 30 teams.
- Status counts: `{"dnd": 1080, "dnp": 5933, "inactive": 365, "nwt": 84, "played": 35084}`; all 35084 played rows have positive minutes; zero-minute played rows = 0. DNP/inactive/DND/NWT outcomes are never zero-filled as played statistics.
- Team games: 3224 rows / 1612 distinct games / 30 teams.
- Other tables: appearance_revisions=70010, snapshots=10 (issued 2026-12-16T11:14:37+00:00..2026-12-17T10:27:02+00:00), inputs=11, form_states=579.
- Empty optional tables: role_events=0, opportunity_features=0, player_advanced_features=0, closing_evidence=0, schedule_revisions=0, matchup_week_boundaries=0.
- Saved schedule input: fetch time `2026-12-16T07:21:59.2159Z`, seasonYear `2026-27`, dates `2026-10-03`..`2027-04-11`; it covers only the current 2026-27 season (see observed coverage gap below).
- Source versions at case level: featureVersion `pit-ml-features-1`, contractVersion `part2-task1-shared-contract-1`, datasetVersion `part2-task1-feature-dataset-1`, outcomeVersion `part2-task1-outcome-record-1`, fixtureVersion `part2-task1-fixture-1`, replayVersion `part2-task1-ml-replay-1`, splitManifestVersion `part2-task1-split-manifest-1`, outputContractVersion `part2-task1-candidate-output-1`, exposureContractVersion `shared-exposure-1`, componentContractVersion `shared-component-1`, artifactContractVersion `part2-task1-artifact-1`, originVersion `origin-evidence-1`, modelVersion `quarter-role-closing-6`, formVersion `role-form-1.2.0`, HMM version `role-hmm-4`, cohort version `role-cohorts-1`. (The frozen contract's optional `sourceVersions.modelVersion` field is `null` because `replay_origin` does not export a module constant; each case record records the actual `model.VERSION`.)

## Feature schema (283 columns)

- `FEATURE_VERSION = "pit-ml-features-1"`; ordered columns SHA-256 `f611dd0990e71aca77ea0bc86e6b3c210278b19075e5d95e17d3ab60972113ef`; 283 columns.
- Levels: `core_box_history` = 180 columns; `core_plus_matchup_role_quarter` = 262 columns; `optional_advanced_opportunity` = 283 columns; aliases `core`/`core_plus`/`full` from `LEVEL_ALIASES`.
- No player-ID one-hot or proprietary feature. Missing values (`null`/NaN) are separate from observed zero (`0.0` with missingness 0); aligned `missingness` and per-group/count flags are retained; preprocessing/imputation is left to candidates and must be fit only on the selected training block.
- Pregame rows use earlier verified positive-minute appearances only and a strict origin cutoff; target actual minutes, final starter, target pace, box score and outcome never enter pregame features. Outcomes live in separate records keyed by `outcomeId`. Cases carry the canonical league id (`1411448359499075584` by default) and per-target-date season start-year label (`2025` for targets through 2026-04-12, `2026` from 2026-10-20 onward); outcomes carry the same league/season labels. The full split manifest records the league id and leaves scalar `season` null because the export intentionally spans two seasons; per-case/per-outcome records are authoritative for season.
- Known pregame Doubtful/Out (published at or before origin) sets `coverage.statusOverride=true`; the replay adapter overrides every candidate with official status-zero output and counts override cases separately.
- Lead buckets: `(0,48)`, `[48,120)`, `[120,∞)` hours; origins at noon UTC on target date − [1, 3, 7] days.

### `core_history` (180 columns)

`hist_minutes_mean_l3`, `hist_minutes_std_l3`, `hist_fga2_mean_l3`, `hist_fga2_std_l3`, `hist_fga3_mean_l3`, `hist_fga3_std_l3`, `hist_fta_mean_l3`, `hist_fta_std_l3`, `hist_oreb_mean_l3`, `hist_oreb_std_l3`, `hist_dreb_mean_l3`, `hist_dreb_std_l3`, `hist_ast_mean_l3`, `hist_ast_std_l3`, `hist_stl_mean_l3`, `hist_stl_std_l3`, `hist_blk_mean_l3`, `hist_blk_std_l3`, `hist_tov_mean_l3`, `hist_tov_std_l3`, `hist_fg2_pct_l3`, `hist_fg3_pct_l3`, `hist_ft_pct_l3`, `hist_fga2_rate36_l3`, `hist_fga3_rate36_l3`, `hist_fta_rate36_l3`, `hist_oreb_rate36_l3`, `hist_dreb_rate36_l3`, `hist_ast_rate36_l3`, `hist_stl_rate36_l3`, `hist_blk_rate36_l3`, `hist_tov_rate36_l3`, `hist_games_l3`, `hist_minutes_total_l3`, `hist_starts_l3`, `hist_starts_rate_l3`, `hist_attempts_fga2_l3`, `hist_attempts_fga3_l3`, `hist_attempts_fta_l3`, `hist_minutes_mean_l8`, `hist_minutes_std_l8`, `hist_fga2_mean_l8`, `hist_fga2_std_l8`, `hist_fga3_mean_l8`, `hist_fga3_std_l8`, `hist_fta_mean_l8`, `hist_fta_std_l8`, `hist_oreb_mean_l8`, `hist_oreb_std_l8`, `hist_dreb_mean_l8`, `hist_dreb_std_l8`, `hist_ast_mean_l8`, `hist_ast_std_l8`, `hist_stl_mean_l8`, `hist_stl_std_l8`, `hist_blk_mean_l8`, `hist_blk_std_l8`, `hist_tov_mean_l8`, `hist_tov_std_l8`, `hist_fg2_pct_l8`, `hist_fg3_pct_l8`, `hist_ft_pct_l8`, `hist_fga2_rate36_l8`, `hist_fga3_rate36_l8`, `hist_fta_rate36_l8`, `hist_oreb_rate36_l8`, `hist_dreb_rate36_l8`, `hist_ast_rate36_l8`, `hist_stl_rate36_l8`, `hist_blk_rate36_l8`, `hist_tov_rate36_l8`, `hist_games_l8`, `hist_minutes_total_l8`, `hist_starts_l8`, `hist_starts_rate_l8`, `hist_attempts_fga2_l8`, `hist_attempts_fga3_l8`, `hist_attempts_fta_l8`, `hist_minutes_mean_l20`, `hist_minutes_std_l20`, `hist_fga2_mean_l20`, `hist_fga2_std_l20`, `hist_fga3_mean_l20`, `hist_fga3_std_l20`, `hist_fta_mean_l20`, `hist_fta_std_l20`, `hist_oreb_mean_l20`, `hist_oreb_std_l20`, `hist_dreb_mean_l20`, `hist_dreb_std_l20`, `hist_ast_mean_l20`, `hist_ast_std_l20`, `hist_stl_mean_l20`, `hist_stl_std_l20`, `hist_blk_mean_l20`, `hist_blk_std_l20`, `hist_tov_mean_l20`, `hist_tov_std_l20`, `hist_fg2_pct_l20`, `hist_fg3_pct_l20`, `hist_ft_pct_l20`, `hist_fga2_rate36_l20`, `hist_fga3_rate36_l20`, `hist_fta_rate36_l20`, `hist_oreb_rate36_l20`, `hist_dreb_rate36_l20`, `hist_ast_rate36_l20`, `hist_stl_rate36_l20`, `hist_blk_rate36_l20`, `hist_tov_rate36_l20`, `hist_games_l20`, `hist_minutes_total_l20`, `hist_starts_l20`, `hist_starts_rate_l20`, `hist_attempts_fga2_l20`, `hist_attempts_fga3_l20`, `hist_attempts_fta_l20`, `ew_minutes_mean`, `ew_fga2_mean`, `ew_fga3_mean`, `ew_fta_mean`, `ew_oreb_mean`, `ew_dreb_mean`, `ew_ast_mean`, `ew_stl_mean`, `ew_blk_mean`, `ew_tov_mean`, `ew_fg2_pct`, `ew_fg3_pct`, `ew_ft_pct`, `ew_fga2_rate36`, `ew_fga3_rate36`, `ew_fta_rate36`, `ew_oreb_rate36`, `ew_dreb_rate36`, `ew_ast_rate36`, `ew_stl_rate36`, `ew_blk_rate36`, `ew_tov_rate36`, `ew_games`, `ew_minutes`, `ew_starts`, `ew_starts_rate`, `ew_fga2_total`, `ew_fga3_total`, `ew_fta_total`, `trend_minutes_l3_minus_l8`, `trend_minutes_l8_minus_l20`, `trend_fga2_l3_minus_l8`, `trend_fga2_l8_minus_l20`, `trend_fga3_l3_minus_l8`, `trend_fga3_l8_minus_l20`, `trend_fta_l3_minus_l8`, `trend_fta_l8_minus_l20`, `trend_oreb_l3_minus_l8`, `trend_oreb_l8_minus_l20`, `trend_dreb_l3_minus_l8`, `trend_dreb_l8_minus_l20`, `trend_ast_l3_minus_l8`, `trend_ast_l8_minus_l20`, `trend_stl_l3_minus_l8`, `trend_stl_l8_minus_l20`, `trend_blk_l3_minus_l8`, `trend_blk_l8_minus_l20`, `trend_tov_l3_minus_l8`, `trend_tov_l8_minus_l20`, `trend_fg2_pct_l3_minus_l8`, `trend_fg2_pct_l8_minus_l20`, `trend_fg3_pct_l3_minus_l8`, `trend_fg3_pct_l8_minus_l20`, `trend_ft_pct_l3_minus_l8`, `trend_ft_pct_l8_minus_l20`, `history_played_count`, `history_played_count_log1p`, `history_sparse_lt3`, `history_sparse_lt8`, `history_sparse_lt20`, `history_zero`, `history_last_played_days_gap`, `history_team_changed_count`

### `role_context` (35 columns)

`current_team_games`, `current_team_starts`, `current_team_start_rate`, `current_team_minutes_mean`, `current_team_games_last3`, `current_team_games_last8`, `current_team_start_rate_last8`, `prior_team_games`, `prior_team_starts`, `prior_team_start_rate`, `prior_team_minutes_mean`, `prior_team_share_of_history`, `has_prior_team_history`, `team_spell_games`, `team_spell_days`, `team_changed_recent`, `team_change_count`, `recent_starts_rate_l3`, `recent_starts_rate_l8`, `recent_starts_rate_l20`, `recent_start_known_games`, `hmm_state_reduced`, `hmm_state_typical`, `hmm_state_expanded`, `hmm_expected_minutes`, `hmm_start_probability`, `hmm_predictive_p10`, `hmm_predictive_p50`, `hmm_predictive_p90`, `hmm_evidence_games`, `role_events_known_count`, `role_event_starter_active`, `role_event_bench_active`, `role_event_trade_known_recent`, `role_event_manual_known`

### `game_state` (16 columns)

`forecast_lead_hours`, `target_scheduled_tipoff_known`, `rest_days_gap`, `back_to_back`, `home_away`, `home_away_known`, `target_team_known`, `target_opponent_known`, `team_origin_confirmed`, `team_identity_outcome_fallback`, `status_reported`, `known_status_out`, `known_status_doubtful`, `known_status_questionable`, `known_status_other`, `status_override`

### `matchup_quarter` (31 columns)

`team_pace`, `team_off_rating`, `team_def_rating`, `opponent_pace`, `opponent_off_rating`, `opponent_def_rating`, `context_estimated_pace`, `context_opponent_defensive_rating`, `context_opponent_turnovers_per100`, `context_opponent_missed_fg_per100`, `context_attempts_factor`, `context_free_throws_factor`, `context_rebounds_factor`, `context_assists_factor`, `context_steals_factor`, `context_turnovers_factor`, `context_sample_games_team`, `context_sample_games_opponent`, `context_available`, `quarter_games_available`, `quarter_q4_minutes_mean`, `quarter_q4_minutes_share_mean`, `quarter_q4_fga_per_min`, `quarter_q4_counts_per_min`, `quarter_ot_minutes_mean`, `quarter_ot_game_rate`, `quarter_available`, `closing_games_available`, `closing_minutes_mean`, `closing_usage_rate`, `closing_available`

### `advanced_opportunity` (21 columns)

`adv_minutesPerGame`, `adv_pace`, `adv_offRtg`, `adv_defRtg`, `adv_usgPct`, `adv_eUsgPct`, `adv_fgaPer36`, `adv_ftaPer36`, `adv_tovPer36`, `adv_astPct`, `adv_rebPct`, `adv_fg3aPer36`, `adv_tsPct`, `adv_stlPer36`, `adv_blkPer36`, `adv_opponentDefRtg`, `adv_opponentPace`, `opp_live_ball_turnovers_committed_per100`, `opp_near_rim_fga_per100`, `advanced_available`, `opportunity_available`

## Splits, origins, weights and thresholds

| Split | Start | End | Role |
| --- | --- | --- | --- |
| training | 2025-10-21 | 2026-09-30 | Fit/training only |
| development | 2026-10-01 | 2026-11-30 | Hyperparameter/calibration/ensemble tuning |
| reserved_diagnostic | 2026-12-01 | 2026-12-15 | Diagnostic only; **NOT an untouched holdout**; no tuning/promotion; pending fresh future confirmation |

- **Case weights:** each outcome has 3 origins (target date − 1, 3, 7 days), `outcomeWeight=1.0`, `caseWeight=1/3`; each outcome's total weight over lead horizons is 1. Duplicate outcome rows across lead horizons are counted once in outcome counts and threshold fitting. Verified on the full dataset: min outcome weight sum `1.000000`, max `1.000000`, distinct outcomes `42546`.
- **Rolling expanding folds (6):**

```json
[
  {
    "fold": 1,
    "trainEnd": "2025-12-31",
    "validationEnd": "2026-01-28",
    "validationStart": "2026-01-01"
  },
  {
    "fold": 2,
    "trainEnd": "2026-01-28",
    "validationEnd": "2026-02-25",
    "validationStart": "2026-01-29"
  },
  {
    "fold": 3,
    "trainEnd": "2026-02-25",
    "validationEnd": "2026-03-25",
    "validationStart": "2026-02-26"
  },
  {
    "fold": 4,
    "trainEnd": "2026-03-25",
    "validationEnd": "2026-04-30",
    "validationStart": "2026-03-26"
  },
  {
    "fold": 5,
    "trainEnd": "2026-09-30",
    "validationEnd": "2026-10-28",
    "validationStart": "2026-10-01"
  },
  {
    "fold": 6,
    "trainEnd": "2026-10-28",
    "validationEnd": "2026-11-30",
    "validationStart": "2026-10-29"
  }
]
```

Every fold trains only on dates through `trainEnd` and validates on `[validationStart, validationEnd]`; `trainEnd < validationStart`. Validation dates: `2026-01-01..01-28`, `2026-01-29..02-25`, `2026-02-26..03-25`, `2026-03-26..04-30`, `2026-10-01..10-28`, `2026-10-29..11-30`.
- **Thresholds:** league-scaled from `calibration.SCORE_GRID_QUANTILES` drawn from played verified outcomes strictly before the evaluation start (`preceding_outcomes_strictly_before_evaluation`), never evaluation dates; strict rule `FPTS > threshold` with ties not beating. The full prepared manifest records frozen threshold blocks `['development', 'reserved_diagnostic', 'training']` for training/development/reserved_diagnostic and per-fold thresholds; split outcome IDs are disjoint.

## Frozen fixture package

- Fixture version `part2-task1-fixture-1`, contract `part2-task1-shared-contract-1`; canonical package SHA-256 `f109622e050eb468fbe6b78f8bc30a08a3dcb0ad92fdfe78e7690ffb6ec5d0a0`; `SHA256SUMS` SHA-256 `fad863c070448f1120dc81c9020a9762e3a77eb5e47e2746c8e66cf5c571e391`.
- Two fixture leagues (`fixture_primary` scoring `37f110a6426b573b`, `fixture_alternate` scoring `4effbd2a355f2e82`); five disjoint target dates `['2027-01-10', '2027-01-11', '2027-01-12', '2027-01-14', '2027-01-15']`; five scenarios `['dnp', 'future_correction', 'sparse_player', 'status_override', 'trade']` with 8 prior game dates, 26 appearance rows, 5 players; each league has 15 cases (5 outcomes × 3 origins) and 5 outcomes.
- Required scenario coverage: one DNP (`900004`, 2027-01-11, `playedVerified=false`, no zero box/stat line), one sparse player (`900001`, 2027-01-10), one trade (`900002`, LAL→GSW known 2027-01-06T12:00Z, effective 2027-01-08, 2027-01-12 case), one future correction (final outcome for `900003` on 2027-01-14 corrected after origin; pregame row unchanged), one status override (`900005` HOU Out report published 2027-01-14T08:00Z; applies to 2027-01-14 noon origin, not earlier origins).
- Static exposure fixture: 320 draws, `playerId=900003`, `gameId=0022700103`, origin `2027-01-13T12:00:00+00:00`, seed `4522045908389352833`, positive game/regulation minutes, nonnegative overtime, exact total=regulation+overtime, unique scenario IDs, fallback/source flags, deterministic RNG metadata.
- Static component example: matching 320 scenario IDs, 16 canonical scorer fields `['ast', 'blk', 'dreb', 'ff', 'fg3a', 'fg3m', 'fga', 'fgm', 'fta', 'ftm', 'oreb', 'pf', 'pts', 'stl', 'tf', 'tov']`, integer arrays, arithmetic identities, provenance.
- Fixture validation: `valid=True`, exposure `valid=True`, component `valid=True` with `scenarioIdCount=320` and `scenarioIdsSha256=fcc4c667e5017db89fa9c5358171f552c0615322612206a51772436d5750d9af`.

### Fixture file hashes

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `fantasy_projections/fixtures/part2_task1/README.md` | 4548 | `7a2a0ae0577ddbc2deac66e8f98cf9a9f31abad11d52abeac32622a383a73537` |
| `fantasy_projections/fixtures/part2_task1/component_output_example.json` | 71559 | `641f7a69693646460018809d3207e4c512d972457853ed27dc51cba992d00f69` |
| `fantasy_projections/fixtures/part2_task1/datasets/fixture_alternate/cases.jsonl.gz` | 3752 | `37144cc84010fca2333494f04e90a5126f346545ff0cafc3f7b7339c68f5cafb` |
| `fantasy_projections/fixtures/part2_task1/datasets/fixture_alternate/features.npz` | 4904 | `aaf7439c2e257dd6b24f99410d85f7db9d6a6a4eacf2546aa41345ca79452d77` |
| `fantasy_projections/fixtures/part2_task1/datasets/fixture_alternate/manifest.json` | 39845 | `638a77a3cf4a8d38370bb3e60eb5cc4a8411cf89cf6bc5ed418d5f62ee2a91c5` |
| `fantasy_projections/fixtures/part2_task1/datasets/fixture_alternate/outcomes.jsonl.gz` | 724 | `fc6d797195198d593a223a18897d24f4e02f794c8da8c911e8a7f8e0e097a10e` |
| `fantasy_projections/fixtures/part2_task1/datasets/fixture_primary/cases.jsonl.gz` | 3843 | `97f7e2de3d213c3d86f94cf4661b2983b327780d976049ee1a3143b972a2780c` |
| `fantasy_projections/fixtures/part2_task1/datasets/fixture_primary/features.npz` | 4904 | `aaf7439c2e257dd6b24f99410d85f7db9d6a6a4eacf2546aa41345ca79452d77` |
| `fantasy_projections/fixtures/part2_task1/datasets/fixture_primary/manifest.json` | 40281 | `e94a3717097bc8eb7082c3c8c5a1fbaa5a54c1c04386245548ee37983a32a444` |
| `fantasy_projections/fixtures/part2_task1/datasets/fixture_primary/outcomes.jsonl.gz` | 722 | `1d40beb18f39fa1feadc13f3bf27c1f2a685ba7b64202a40d6539927b9092d3d` |
| `fantasy_projections/fixtures/part2_task1/exposure_fixture.json` | 49488 | `69ea41f1fe19a35fe5112c668f8cc3862226f1a9348fdfa9e762f8b6cce8cd7c` |
| `fantasy_projections/fixtures/part2_task1/feature_fixture.json` | 97961 | `039776cfe7d5c98c3eb0d70b0632813caa57bfdd96573668f64029d14030b643` |
| `fantasy_projections/fixtures/part2_task1/feature_schema.json` | 80510 | `bc5c6bb3e247f6709beb572422fe50a304981096e3edf41e7617ca7480af057e` |
| `SHA256SUMS` | 1289 | `fad863c070448f1120dc81c9020a9762e3a77eb5e47e2746c8e66cf5c571e391` |

## Contracts implemented

### Case and outcome records

- Case key: `gameId`, `playerId`, `origin`, `scoringVersion`; stable `caseId = replay_origin.case_id(origin, targetDate, playerId, gameId)`; stable `outcomeId = targetDate|gameId|playerId`.
- Case includes league, season, scoringVersion/scoringWeights, featureVersion, origin/informationCutoff/knownDateBound, targetDate, forecast lead/leadBucket, target team/opponent/homeAway/targetScheduledTipoff, knownStatus, fixed 283-length feature vector, aligned missingness/missingnessFlags, missingFeatureCount, coverage, strata, deterministic seed, sourceVersions, approximations, unavailable, outcomeWeight=1 and caseWeight.
- Outcome records are separate and include status, `playedVerified` (true only for played with verified positive minutes), minutes, integer box score, discipline/quarter metadata, starter, revision/source/note. Non-played outcomes have no box score/minutes and are excluded from played distributions/scored metrics but counted separately. Played outcomes with missing required box fields are not zero-filled; scoring refuses them.
- Injury status is cut off at origin; known Doubtful/Out triggers adapter status-zero override; future report corrections only affect origins at/after publication.

### Candidate, artifact, exposure and component contracts

- **Fit:** `fit(training_cases, training_outcomes, *, case_weights=None, feature_columns=None, scoring_weights=None, training_cutoff=None, metadata=None)` receives defensive copies of shared training rows/outcomes only; fitting is an explicit local operation and is never triggered by lookup/roster serving.
- **Predict:** pure single-case `predict(case, draw_count=320, seed=..., scoring_weights=...)`; sanitized case has no outcome/actual/boxScore; read-only artifact inference; deterministic shared per-case seed from `replay_origin.paired_seed` over feature version/origin/target/game/player/scoring version; no fitting at predict.
- **Required output metadata:** `candidateId`, `candidateVersion`, `league`, `scoringVersion`, `featureVersion`, `origin`, `gameId`, `playerId`, `forecastBasis`, `coverage`, `trainingCutoff`, `sourceVersions`, `seed`.
- **Direct-score output:** `scoreDraws` length N (≥320 replay; 1,000 final comparison where tractable), whole lines scored with existing `model.score`; no raw box line and no invented `minutesDraws`; rejects rescoring under a different scoring configuration.
- **Rescoreable component output:** coherent `boxScoreDraws` length-N nonnegative integer arrays keyed by scorer fields plus optional aligned `minutesDraws`/`scoreDraws`; aliases resolved once via `model.ALIASES` (`tpm→fg3m`, `tpa→fg3a`, `to→tov`, `trb→reb`); arithmetic identities enforced and box lines rescored under active weights; optional `minutesDraws` only with coherent box lines.
- **Artifact contract:** `artifact_manifest.json` + `payload.json` + optional `arrays.npz`; canonical manifest hash over fields excluding `manifestSha256`, per-file SHA-256 and basename-only validation; read-only load; scoring-specific weights stored separately from reusable box-score artifacts.
- **Exposure contract (`shared-exposure-1`):** length-N finite floats `gameMinutes>0`, `regulationMinutes>0`, `overtimeMinutes>=0`, exact `gameMinutes=regulationMinutes+overtimeMinutes` within 1e-6; unique nonempty `scenarioIds`; per-draw boolean `fallbackFlags`; nonempty `sourceFlags`; optional aligned nonnegative five-period `periodProfiles` summing to total; deterministic RNG metadata (`deterministic=true`, seed match); identity checked; validator rejects row identity/dimension/finite/required/RNG failures.
- **Component contract (`shared-component-1`):** required identity `caseId`/`outcomeId`/`playerId`/`gameId`/`origin`, `scoringVersion`, `scenarioIds`, `boxScoreDraws` with all 16 canonical scorer fields (`pts,fgm,fga,fg3m,fg3a,ftm,fta,oreb,dreb,ast,stl,blk,tov,pf,tf,ff`), nonnegative integers, makes≤attempts, fg3m≤fgm, fg3a≤fga, ftm≤fta, `pts=2*fgm+fg3m+ftm`, `reb=oreb+dreb` when supplied, `fgmi=fga-fgm`, `ftmi=fta-ftm` when supplied; aligned scenario IDs and provenance; `validate_exposure_fixture` / `validate_component_output` / `resolve_component_fields` are the shared validators.
- **Shared metrics:** CRPS, median MAE, P10/P90 error, 50%/80% coverage and width, strict-beat Brier at frozen thresholds (`FPTS > threshold`, ties do not beat, per-threshold table), lower/median/upper pinball loss (q10/q50/q90), component P(1+)/P(2+) and Brier P(1+)/P(2+), pooled/role/history/lead-time strata, usable/fallback/excluded reported separately, paired week-block and date-block bootstrap over candidate-minus-baseline metric differences (seed `20261220`, default 1,000 replicates). Raw draw arrays are opt-in temporary replay storage (compressed temporary files only) and are never persisted in shared/durable artifacts; CLI prints summaries only.

## Canonical scoring configurations

```json
{
  "alternate_weighted": {
    "leagueId": "part2-task1-alternate-weighted",
    "leagueName": "Alternate rebound/assist weighted test league",
    "primary": false,
    "scoringVersion": "4effbd2a355f2e82",
    "source": "frozen_part2_task1_alternate_scoring_configuration",
    "weights": {
      "ast": 1.2,
      "blk": 2.0,
      "dreb": 1.0,
      "fg3m": 0.5,
      "oreb": 0.2,
      "pts": 1.0,
      "reb": 1.2,
      "stl": 2.0,
      "to": -1.0
    }
  },
  "primary_sleeper": {
    "leagueId": "1411448359499075584",
    "leagueName": "Fantasy",
    "primary": true,
    "scoringVersion": "37f110a6426b573b",
    "source": "saved_snapshot_scoringWeights_2026-12-17T10:27:02+00:00",
    "weights": {
      "ast": 0.75,
      "blk": 1.5,
      "bonus_ast_15p": 3.0,
      "bonus_pt_40p": 2.5,
      "bonus_pt_50p": 5.0,
      "bonus_reb_20p": 3.0,
      "dd": 1.25,
      "dreb": 0.5,
      "ff": -1.0,
      "fga": 0.15,
      "fgmi": -0.2,
      "oreb": 0.7,
      "pts": 0.5,
      "reb": 0.0,
      "stl": 1.5,
      "td": 2.5,
      "tf": -0.5,
      "to": -0.5,
      "tpm": 0.4
    }
  }
}
```

## Full real-DB prepared dataset

The full read-only export was built from the saved DB with the shared builder (no DB writes; track DB hash verified unchanged before/after). Command and measured run details:

```bash
cd /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-track-p2-t1-20261220-073300
PYTHONPATH=. OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python -m fantasy_projections ml build-features \
  --db data/player-projections.sqlite3 --start 2025-10-21 --end 2026-12-15 \
  --scoring primary --output /tmp/opencode/p2-t1-full-prepared
```

- Start/end (UTC): `2026-12-20T09:24:31Z` .. `2026-12-20T09:33:31Z`; elapsed `540.0` s (`9.00` min), within the predeclared 60-minute full export budget; exit `0`.
- Output case/outcome counts: 127638 cases, 42546 outcomes, 35084 played, 7462 non-played; feature matrix shape `[127638, 283]`; feature columns 283; files `cases.jsonl.gz` (17634427 bytes), `features.npz` (58606468 bytes), `manifest.json` (47223 bytes), `outcomes.jsonl.gz` (1212093 bytes).
- Prepared dataset files (copied compressed to the shared handoff; raw arrays never written):

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `cases.jsonl.gz` | 17634427 | `023640db00c164db5e9598c7fb250b08c7fd4b91c3da58dc4d5164ace87c71c3` |
| `features.npz` | 58606468 | `7d9c8c312892abc36b158699d9b67cc0b047302c8a2f5407cfdad01962455ab5` |
| `manifest.json` | 47223 | `a8614d05e43d4a95332182bb51cdac117fd35ba358cc35909cef03026843eb5b` |
| `outcomes.jsonl.gz` | 1212093 | `c0d0c308f0adfdcfa2684b8b606026e22c13092e0818377ab2db67d3ae3bdecc` |

### Observed dataset counts, coverage and weights

| Split | Cases | Distinct outcomes | Played outcomes | Coverage usable | Coverage fallback | usableForPlayedModeling | Status-override cases | Lead buckets |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| training | 96501 | 32167 | 26649 | 0 | 96501 | 91126 | 0 | {"unknown": 96501} |
| development | 25047 | 8349 | 6728 | 22293 | 2754 | 24147 | 0 | {"lead_0_48h": 8349, "lead_120h_plus": 8349, "lead_48_120h": 8349} |
| reserved_diagnostic | 6090 | 2030 | 1707 | 5944 | 146 | 6050 | 0 | {"lead_0_48h": 2030, "lead_120h_plus": 2030, "lead_48_120h": 2030} |

- Overall: 127638 cases; 42546 distinct outcomes (35084 played with positive minutes, 7462 non-played); status override cases 0; zero-history cases 6315; played outcomes missing required box fields 0; non-played outcomes without zero box/minutes 7462.
- Case league/season labels: `{"1411448359499075584": 127638}` / `{"2025": 96501, "2026": 31137}`; outcome league/season labels: `{"1411448359499075584": 42546}` / `{"2025": 32167, "2026": 10379}` (all non-null and validated against `season_for_date`).
- Outcome status counts: `{"dnd": 1080, "dnp": 5933, "inactive": 365, "nwt": 84, "played": 35084}`.
- Scoring versions observed in cases: `{"37f110a6426b573b": 127638}`; primary weights hash prefix distribution `{"9099e87522c9c2e1": 127638}` (all historical production cases use the canonical primary weights with the explicit no-origin-snapshot fallback label; fixture cases use strict dated origin snapshots).
- Case-weight distribution: `{"0.333333": 127638}`; outcome weight-sum check: min `1.000000` / max `1.000000` over 42546 outcomes; split outcome overlaps `{"development|reserved_diagnostic": 0, "training|development": 0, "training|reserved_diagnostic": 0}`.
- Coverage reasons: 
  - `{"TEAM_CHANGED_OR_ROSTER_UNAVAILABLE": 2052, "opponent_missing": 17139, "scheduled_tipoff_unknown": 96501, "sparse_history_lt3": 5263, "team_changed_or_unconfirmed": 2052, "team_identity_outcome_fallback": 6315, "zero_history": 6315}`
- `usableForPlayedModeling` cases: 121323 (includes cases with played history even when status is fallback solely due to missing target schedule metadata).
- Team resolution sources: `{"origin_history": 120438, "origin_trade_event": 885, "outcome_identity_fallback": 6315}`; opponent sources: `{"missing": 17139, "origin_schedule": 29763, "outcome_identity_fallback": 80736}`; schedule sources: `{"legacy_saved_schedule": 31137, "none": 96501}`; schedule strictPointInTime: `{"False": 127638}`.
- Missing context cases: targetScheduledTipoff missing 96501, opponent missing 17139, homeAway missing 97875; by month: `{"2025-10": {"cases": 6441, "casesMissingOpponent": 1068, "casesMissingTipoff": 6441, "coverage": {"fallback": 6441}}, "2025-11": {"cases": 17088, "casesMissingOpponent": 2736, "casesMissingTipoff": 17088, "coverage": {"fallback": 17088}}, "2025-12": {"cases": 15270, "casesMissingOpponent": 2475, "casesMissingTipoff": 15270, "coverage": {"fallback": 15270}}, "2026-01": {"cases": 18201, "casesMissingOpponent": 3237, "casesMissingTipoff": 18201, "coverage": {"fallback": 18201}}, "2026-02": {"cases": 12921, "casesMissingOpponent": 2151, "casesMissingTipoff": 12921, "coverage": {"fallback": 12921}}, "2026-03": {"cases": 18867, "casesMissingOpponent": 3357, "casesMissingTipoff": 18867, "coverage": {"fallback": 18867}}, "2026-04": {"cases": 7713, "casesMissingOpponent": 1530, "casesMissingTipoff": 7713, "coverage": {"fallback": 7713}}, "2026-10": {"cases": 8256, "casesMissingOpponent": 435, "casesMissingTipoff": 0, "coverage": {"fallback": 2203, "usable": 6053}}, "2026-11": {"cases": 16791, "casesMissingOpponent": 129, "casesMissingTipoff": 0, "coverage": {"fallback": 551, "usable": 16240}}, "2026-12": {"cases": 6090, "casesMissingOpponent": 21, "casesMissingTipoff": 0, "coverage": {"fallback": 146, "usable": 5944}}}`.

#### Coverage approximations (counts)

| Approximation label | Cases |
| --- | ---: |
| `HMM_PREFIX_FIT_LABEL` | 127638 |
| `NO_ORIGIN_SNAPSHOT_FALLBACK_LEAGUE_WEIGHTS` | 127638 |
| `ROSTER_AT_ORIGIN_UNAVAILABLE` | 127638 |
| `SAVED_SCHEDULE_FETCHED_AFTER_ORIGIN_NO_DATED_VINTAGE` | 127638 |
| `TEAM_ID_MAP_FROM_AFTER_ORIGIN_SCHEDULE` | 127638 |
| `UNCALIBRATED_FALLBACK_MISSING_ARTIFACT` | 127638 |
| `APPEARANCE_ROWS_WITH_BLANK_KNOWN_FROM_LEGACY` | 124920 |
| `TEAM_ROWS_WITH_BLANK_AVAILABILITY_LEGACY` | 124920 |
| `SCHEDULE_AFTER_ORIGIN_APPROXIMATION` | 31137 |

#### Unavailable evidence (counts)

| Unavailable evidence item | Cases |
| --- | ---: |
| `{"evidence": "calibration_artifact", "reason": "NO_ELIGIBLE_CALIBRATION_ARTIFACT"}` | 127638 |

#### Feature missingness by group on the full dataset

| Group | Columns | Missing-cell rate | Missing cells |
| --- | ---: | ---: | ---: |
| `core_history` | 180 | 0.096386 | 2214457 |
| `role_context` | 35 | 0.281027 | 1255439 |
| `game_state` | 16 | 0.101364 | 207006 |
| `matchup_quarter` | 31 | 0.201429 | 797011 |
| `advanced_opportunity` | 21 | 0.904762 | 2425122 |

- Column missingness summary: `{"columnsAllMissing": 38, "columnsAtLeastHalfMissing": 41, "columnsFullyObserved": 43}`.
- Top missing columns:

| Column | Missing rate |
| --- | ---: |
| `adv_astPct` | 1.000000 |
| `adv_blkPer36` | 1.000000 |
| `adv_defRtg` | 1.000000 |
| `adv_eUsgPct` | 1.000000 |
| `adv_fg3aPer36` | 1.000000 |
| `adv_fgaPer36` | 1.000000 |
| `adv_ftaPer36` | 1.000000 |
| `adv_minutesPerGame` | 1.000000 |
| `adv_offRtg` | 1.000000 |
| `adv_opponentDefRtg` | 1.000000 |
| `adv_opponentPace` | 1.000000 |
| `adv_pace` | 1.000000 |
| `adv_rebPct` | 1.000000 |
| `adv_stlPer36` | 1.000000 |
| `adv_tovPer36` | 1.000000 |
| `adv_tsPct` | 1.000000 |
| `adv_usgPct` | 1.000000 |
| `closing_minutes_mean` | 1.000000 |
| `closing_usage_rate` | 1.000000 |
| `current_team_start_rate` | 1.000000 |
| `current_team_start_rate_last8` | 1.000000 |
| `current_team_starts` | 1.000000 |
| `ew_starts` | 1.000000 |
| `ew_starts_rate` | 1.000000 |
| `hist_starts_l20` | 1.000000 |

- Observed-zero vs missing examples: `{"advanced_available": {"missing": 0, "observedNonZero": 0, "observedZero": 127638}, "hist_games_l3": {"missing": 0, "observedNonZero": 121323, "observedZero": 6315}, "hist_minutes_mean_l3": {"missing": 6315, "observedNonZero": 121323, "observedZero": 0}, "hist_starts_l3": {"missing": 127638, "observedNonZero": 0, "observedZero": 0}, "history_zero": {"missing": 0, "observedNonZero": 6315, "observedZero": 121323}, "opportunity_available": {"missing": 0, "observedNonZero": 0, "observedZero": 127638}, "target_opponent_known": {"missing": 0, "observedNonZero": 110499, "observedZero": 17139}, "target_scheduled_tipoff_known": {"missing": 0, "observedNonZero": 31137, "observedZero": 96501}}`.

#### Material observed coverage gap discovered during full export

The saved schedule input contains only the 2026-27 season (game dates `2026-10-03`..`2027-04-11`), while appearances span `2025-10-21`..`2026-12-15`. Consequently every 2025-10-21..2026-04 target row lacks a target scheduled tipoff and schedule home/away context (`scheduled_tipoff_unknown`; non-played rows may also lack opponent metadata), so the entire 2025-26 training-season block is labelled `coverage.status=fallback` even though played rows with earlier history remain `coverage.usableForPlayedModeling=true` and core box-score history/matchup context from outcomes/team_games is present. The 2026-10-01..2026-12-15 development/diagnostic blocks have schedule metadata (still an after-origin approximation, `strictPointInTime=false`; saved schedule fetch `2026-12-16T07:21:59Z`). This gap was not edited into the frozen contract post-freeze; it is reported here and in the shared handoff README. Handoff tasks 2–8 must not discard all 2025-26 played training rows solely because `coverage.status=fallback` when using available features; they should use `usableForPlayedModeling`/explicit eligible-row rules and report schedule/lead strata and fallback predictions separately. Obtaining an archived 2025-26 schedule remains a future data refresh improvement.

## Shared replay baseline (reserved diagnostic)

Command:

```bash
cd /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-track-p2-t1-20261220-073300
PYTHONPATH=. /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python -m fantasy_projections ml replay-baseline \
  --input /tmp/opencode/p2-t1-full-prepared --split reserved_diagnostic \
  --training-split training --draw-count 320 --bootstrap-replicates 1000 \
  --scoring primary --output /tmp/opencode/p2-t1-reports/baseline_replay_reserved_diagnostic.json
```

- Candidate: `empirical_recent_scores_baseline` version `part2-task1-baseline-1`; evaluation mode `declared_split`; splits `['reserved_diagnostic']`; training split `training`; training cutoff `2026-04-12`; draw count 320; replay version `part2-task1-ml-replay-1`; threshold provenance `{"evaluationStart": "2026-12-01", "quantiles": [0.5, 0.75, 0.85, 0.9], "rule": "played verified outcomes strictly before evaluation start; never evaluation dates", "source": "preceding_outcomes_strictly_before_evaluation", "sourceOutcomeCount": 33377, "strictRule": "FPTS > threshold (ties do not beat)", "through": "2026-11-30", "trainingSplit": "training", "trainingSplitOutcomeCount": 32167}`; raw storage `{"mode": "none_summary_only"}`.
- Evaluation case accounting: total 6090; usable prediction cases 5361; fallback prediction cases 729; excluded prediction cases 0; scored played cases 5121 (usable scored 4593, fallback scored 528); non-played outcomes excluded from scored metrics 969; missing outcomes 0; status override cases 0; baseline unavailable scored cases 0; distinct scored outcomes 1707; scored weight sum 1707.000000.
- Fallback reasons: `{"declared_fallback": 729}`; excluded reasons: `{}`.
- Frozen scalar thresholds: `[10.45, 16.4, 19.8, 22.25]`.

| Summary | CRPS | Median MAE | P10 error | P90 error | Cov50 | Width50 | Cov80 | Width80 | Strict Brier | Pinball q10 | Pinball q90 | Pinball q50 | Median |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| pooledScored | 3.790186 | 5.301118 | -5.273504 | 9.131857 | 0.417301 | 7.679318 | 0.682484 | 14.405361 | 0.134269 | 4.069928 | 2.836692 | 3.453310 | 12.224424 |
| usable | 3.677812 | 5.129572 | -5.207184 | 8.613599 | 0.423470 | 7.371195 | 0.684738 | 13.820783 | 0.132408 | 3.841703 | 2.811741 | 3.326722 | 12.263940 |
| fallback | 4.767711 | 6.793371 | -5.850417 | 13.640114 | 0.363636 | 10.359635 | 0.662879 | 19.490530 | 0.150459 | 6.055226 | 3.053737 | 4.554482 | 11.880682 |

#### Strict-beat Brier by threshold (pooledScored)

| Threshold | Brier |
| ---: | ---: |
| 10.450000 | `0.207516` |
| 16.400000 | `0.156603` |
| 19.800000 | `0.101289` |
| 22.250000 | `0.071667` |

#### Stratum `roleBucket` (pooledScored)

| Value | Cases | Weight sum | Distinct outcomes | CRPS | Median MAE | Cov50 | Cov80 | Strict Brier | Pinball q10 | Pinball q90 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `starter` | 5095 | 1698.333333 | 1701 | 3.771129 | 5.274078 | 0.419431 | 0.685967 | 0.134361 | 4.036384 | 2.844903 |
| `unknown_zero_history` | 26 | 8.666667 | 11 | 7.524571 | 10.600000 | 0.000000 | 0.000000 | 0.116154 | 10.643118 | 1.227531 |

#### Stratum `historyBucket` (pooledScored)

| Value | Cases | Weight sum | Distinct outcomes | CRPS | Median MAE | Cov50 | Cov80 | Strict Brier | Pinball q10 | Pinball q90 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `developing_5_19` | 431 | 143.666667 | 163 | 4.267799 | 6.060731 | 0.331787 | 0.619490 | 0.122897 | 4.945979 | 2.920716 |
| `established_20_plus` | 4629 | 1543.000000 | 1559 | 3.705623 | 5.174881 | 0.429466 | 0.694318 | 0.135498 | 3.915052 | 2.846461 |
| `sparse_1_4` | 35 | 11.666667 | 17 | 6.318546 | 8.706429 | 0.171429 | 0.400000 | 0.125117 | 8.882461 | 1.705365 |
| `zero` | 26 | 8.666667 | 11 | 7.524571 | 10.600000 | 0.000000 | 0.000000 | 0.116154 | 10.643118 | 1.227531 |

#### Stratum `leadBucket` (pooledScored)

| Value | Cases | Weight sum | Distinct outcomes | CRPS | Median MAE | Cov50 | Cov80 | Strict Brier | Pinball q10 | Pinball q90 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `lead_0_48h` | 1707 | 569.000000 | 1707 | 3.783411 | 5.281796 | 0.416520 | 0.681312 | 0.133881 | 4.063700 | 2.832006 |
| `lead_120h_plus` | 1707 | 569.000000 | 1707 | 3.796275 | 5.316550 | 0.418278 | 0.685999 | 0.134413 | 4.077568 | 2.838244 |
| `lead_48_120h` | 1707 | 569.000000 | 1707 | 3.790870 | 5.305009 | 0.417106 | 0.680141 | 0.134512 | 4.068515 | 2.839825 |

#### Candidate minus reference recent-scores baseline (paired common scored cases)

| Metric | Candidate | Reference baseline | Candidate − baseline |
| --- | ---: | ---: | ---: |
| `coverage50` | 0.417301 | 0.483109 | -0.065807 |
| `coverage80` | 0.682484 | 0.759227 | -0.076743 |
| `crps` | 3.790186 | 3.075094 | 0.715091 |
| `median` | 12.224424 | 11.104125 | 1.120299 |
| `medianMae` | 5.301118 | 4.287507 | 1.013611 |
| `p10Error` | -5.273504 | -5.843517 | 0.570013 |
| `p90Error` | 9.131857 | 7.373942 | 1.757915 |
| `pinballLower10` | 4.069928 | 3.076546 | 0.993382 |
| `pinballMedian` | 3.453310 | 2.939924 | 0.513386 |
| `pinballUpper90` | 2.836692 | 2.803302 | 0.033389 |
| `strictBeatBrier` | 0.134269 | 0.112754 | 0.021514 |
| `width50` | 7.679318 | 6.940073 | 0.739245 |
| `width80` | 14.405361 | 13.217459 | 1.187903 |

**weekBlock blocks** (`blocks=3`, replicates=1000):

| Metric | Observed diff | 95% CI | Finite replicates |
| --- | ---: | --- | ---: |
| `coverage50` | -0.065807 | -0.071985 .. -0.040793 | 1000 |
| `coverage80` | -0.076743 | -0.101330 .. -0.040793 | 1000 |
| `crps` | 0.715091 | 0.623648 .. 0.832422 | 1000 |
| `medianMae` | 1.013611 | 0.853934 .. 1.194349 | 1000 |
| `pinballLower10` | 0.993382 | 0.891120 .. 1.087997 | 1000 |
| `pinballUpper90` | 0.033389 | -0.043869 .. 0.081766 | 1000 |
| `strictBeatBrier` | 0.021514 | 0.017014 .. 0.026204 | 1000 |

**date blocks** (`blocks=13`, replicates=1000):

| Metric | Observed diff | 95% CI | Finite replicates |
| --- | ---: | --- | ---: |
| `coverage50` | -0.065807 | -0.086330 .. -0.048014 | 1000 |
| `coverage80` | -0.076743 | -0.102484 .. -0.056548 | 1000 |
| `crps` | 0.715091 | 0.614223 .. 0.837781 | 1000 |
| `medianMae` | 1.013611 | 0.856304 .. 1.202583 | 1000 |
| `pinballLower10` | 0.993382 | 0.890239 .. 1.101445 | 1000 |
| `pinballUpper90` | 0.033389 | -0.010687 .. 0.082043 | 1000 |
| `strictBeatBrier` | 0.021514 | 0.018013 .. 0.025511 | 1000 |

The candidate here is the shared empirical recent-scores baseline adapter (fit only on the declared training split); the reference baseline predictor uses played outcomes strictly before each case's known date bound over all supplied outcomes. Differences are reported as candidate minus reference; paired week-block and date-block bootstrap CIs use seed `20261220` and 1000 replicates. Component P(1+)/P(2+) and minutes metrics are absent for this direct score-only baseline and are reported when component/minutes outputs are supplied.

## Audit cases and tests

`test_ml_features.py` (22 tests) and `test_ml_replay.py` (18 tests) cover:

- Feature schema/groups/levels/no player-ID one-hot; lead-bucket boundaries; split dates and six rolling folds.
- Fixture contract required scenarios, two leagues/disjoint dates, weights summing to 1 per outcome across origins; DNP no zero stats; sparse flags; trade known at origin; future correction only affects grading; status override Out only after report known; origin evidence counts/quarter history; HMM prefix fit strictly before origin; future-game mutation cannot change earlier pregame rows; fixture builder matches direct origin builder; report corrections only affect known side; target-actual mutations cannot change pregame cases; missing team/zero-history fallback; zero vs missing attempts; feature denominators/windows/EW/trends; tipoff and same-day final boundaries.
- Exposure fixture contract/deterministic RNG; component aliases/identities; static exposure/component fixture files; direct-score validation; rescoreable box output and alternate weights; artifact versioning/hash verification/read-only inference; manifest splits/weights/folds/frozen thresholds; disjointness/empty split robustness; threshold strictly-preceding freeze and strict tie rule; hand-computed metrics; strata and paired bootstrap; fit/predict separation and accounting; fallback/excluded/invalid outputs reported separately; alternate weights rescore and direct rejection; raw temp storage opt-in/compressed; interface validation/leakage guards; fixture saved rows vs ordinary forecast builder; CLI validate commands and lazy default paths.

### Verification results

Targeted new tests (`/tmp/opencode/p2-t1-reports/targeted_tests.log`):

```text
........................................
----------------------------------------------------------------------
Ran 40 tests in 1.064s

OK
```

Full suite (284 existing baseline + 40 new = 324 tests; exact command below):

```bash
cd /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-track-p2-t1-20261220-073300
/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python -m unittest \
  fantasy_projections.test_projections fantasy_projections.test_form \
  fantasy_projections.test_replay_origin fantasy_projections.test_thresholds \
  fantasy_projections.test_advanced_stats fantasy_projections.test_lead_calibration \
  fantasy_projections.test_form_replay fantasy_projections.test_ml_features \
  fantasy_projections.test_ml_replay
```

Result:

```text
.................................127.0.0.1 - - [20/Dec/2026 17:35:27] "GET /api/v1/leagues/1/evaluation HTTP/1.1" 200 -
127.0.0.1 - - [20/Dec/2026 17:35:27] "GET /api/v1/leagues/1/scorecard HTTP/1.1" 200 -
127.0.0.1 - - [20/Dec/2026 17:35:27] "GET /api/v1/leagues/1/schedule?gameId=0022600805 HTTP/1.1" 200 -
127.0.0.1 - - [20/Dec/2026 17:35:28] "GET /api/v1/leagues/1/evaluation HTTP/1.1" 200 -
127.0.0.1 - - [20/Dec/2026 17:35:28] "GET /api/v1/leagues/1/scorecard HTTP/1.1" 200 -
...127.0.0.1 - - [20/Dec/2026 17:35:29] "GET /api/v1/leagues/1/rosters/7/projections HTTP/1.1" 200 -
127.0.0.1 - - [20/Dec/2026 17:35:29] "GET /api/v1/leagues/1/players/101/projections?from=2026-12-30&to=2026-12-31 HTTP/1.1" 200 -
127.0.0.1 - - [20/Dec/2026 17:35:29] "GET /api/v1/leagues/1/players/105/history?lastN=10&window=teamGames HTTP/1.1" 200 -
.................................127.0.0.1 - - [20/Dec/2026 17:35:29] "GET /api/v1/leagues/1/closing HTTP/1.1" 200 -
........127.0.0.1 - - [20/Dec/2026 17:35:30] "POST /api/v1/leagues/1/refresh HTTP/1.1" 400 -
127.0.0.1 - - [20/Dec/2026 17:35:30] "POST /api/v1/leagues/1/refresh HTTP/1.1" 400 -
127.0.0.1 - - [20/Dec/2026 17:35:30] "POST /api/v1/leagues/1/refresh HTTP/1.1" 400 -
...............................................................................................................................................127.0.0.1 - - [20/Dec/2026 17:35:32] "GET /api/v1/leagues/1/rosters/7/projections?fptsThresholds=22&minutesThresholds=25,30 HTTP/1.1" 200 -
127.0.0.1 - - [20/Dec/2026 17:35:32] "GET /api/v1/leagues/1/players/1627750/projections?rosterId=7&fptsThresholds=22&minutesThresholds=25,30&scoreToBeat=22 HTTP/1.1" 200 -
127.0.0.1 - - [20/Dec/2026 17:35:32] "GET /api/v1/leagues/1/players/1627750/projections?rosterId=7 HTTP/1.1" 200 -
127.0.0.1 - - [20/Dec/2026 17:35:32] "GET /api/v1/leagues/1/players/1627750/projections?rosterId=7&minutesThresholds=-1 HTTP/1.1" 400 -
127.0.0.1 - - [20/Dec/2026 17:35:32] "GET /api/v1/leagues/1/players/1627750/projections?rosterId=7&fptsThresholds=NaN HTTP/1.1" 400 -
127.0.0.1 - - [20/Dec/2026 17:35:32] "GET /api/v1/leagues/1/players/1627750/projections?rosterId=7&fptsThresholds=inf HTTP/1.1" 400 -
127.0.0.1 - - [20/Dec/2026 17:35:32] "GET /api/v1/leagues/1/rosters/7/projections?minutesThresholds=25,,30 HTTP/1.1" 400 -
.127.0.0.1 - - [20/Dec/2026 17:35:32] "GET /api/v1/leagues/1/players/1627750/history?rosterId=7&lastN=10&window=teamGames&asOf=2026-12-10T12:00:00%2B00:00&fptsThresholds=20,22.5,30&minutesThresholds=25,30 HTTP/1.1" 200 -
127.0.0.1 - - [20/Dec/2026 17:35:32] "GET /api/v1/leagues/1/players/1627750/history?rosterId=7&minutesThresholds=-1 HTTP/1.1" 400 -
........................127.0.0.1 - - [20/Dec/2026 17:35:33] "GET /api/v1/leagues/1/rosters/7/projections HTTP/1.1" 200 -
127.0.0.1 - - [20/Dec/2026 17:35:33] "GET /api/v1/leagues/1/players/1627750/projections HTTP/1.1" 200 -
127.0.0.1 - - [20/Dec/2026 17:35:33] "GET /api/v1/leagues/1/players/1627750/history?lastN=10 HTTP/1.1" 200 -
127.0.0.1 - - [20/Dec/2026 17:35:33] "GET /api/v1/openapi.json HTTP/1.1" 200 -
...............................................................................
----------------------------------------------------------------------
Ran 324 tests in 15.369s

OK
```

`py_compile` result:

```bash
cd /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-track-p2-t1-20261220-073300
/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python -m py_compile \
  fantasy_projections/ml_features.py fantasy_projections/ml_replay.py \
  fantasy_projections/__main__.py
```

```text
py_compile_exit=0
```

JSON validation and fixture checks: predeclaration JSON SHA-256 matches sidecar `36b2f48646a7d747ab3252c66d40ad7082d69005849086870d3996d51831e177` and is embedded in contract; contract JSON SHA-256 matches sidecar `e27410182708d6f42ea09853c3d7ee196bff1bed2e3d493c3da504d3fe2ba8d5`; both parse with `allow_nan=False`; all 6 fixture JSON files parse; fixture `SHA256SUMS` passes for all 13 listed files; fixture `validate-fixture` (`valid=true`), `validate-exposure` (`valid=true`, 320 draws) and `validate-component` (`valid=true`, 16 canonical fields, 320 scenario IDs, SHA-256 `fcc4c667e5017db89fa9c5358171f552c0615322612206a51772436d5750d9af`) pass; full-dataset audit `valid=true` with case/outcome league/season, missingness alignment, feature order, weight-sum and outcome-box checks passing. Bounded CLI probes: 3-day old-season build (2025-10-21..23) produced 1,317 cases/439 outcomes in 7.656 s (all fallback due to zero history/missing schedule; 1,297 zero-history cases); 5-day mid-season build (2026-02-01..05) produced 3,024 cases/1,008 outcomes (844 played, 164 non-played) in 22.389 s (all fallback due to missing 2025-26 schedule; 44 zero-history); full export above succeeded. Track DB SHA-256 rechecked `773fa1f4f08cc8210842f5dff3a146994655d67ce6ea27f05dbd2e26f06bcfde` after edits and export; no DB writes or refresh occurred.

## Handoff to Part II tasks 2–8

Shared handoff directory `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-p2-shared-20261220-073300` contains predeclaration/contract copies, fixture package, source code copies, prepared full dataset (`dataset/full_prepared/`), audit reports (`reports/`), README and `SHA256SUMS`. Per-task boundaries frozen in the contract:

- **Task 2 — direct quantile score model:** use `ml_features.feature_columns(level)` (start `core_box_history`/`core_plus_matchup_role_quarter`), shared fit/predict interface, rolling folds (`run_replay(fold=...)`), artifact contract, direct `scoreDraws` only (no raw box line/invented minutes). Tune only earlier folds/development; reserved diagnostic is not an untouched holdout; 320+ draws replay, 1,000 final where tractable; strict thresholds frozen before evaluation; report CRPS/MAE/coverage/width/Brier/pinball and paired bootstrap; no alternate-league claim for a direct-score model unless retrained/scoringVersion matches.
- **Task 3 — donor box-score forest:** use shared features, fit/predict, component/boxScoreDraws contract, rolling folds and rescoreable output. Chronological 80/20 internal split inside each training fold; retain complete valid donor lines; sample deterministically; compare recency/role matching and equal-weight blend; verify alternate-league rescoring.
- **Task 4 — minutes head:** train only on verified positive-minute outcomes using shared features/case weights/artifact contract; regulation-minutes head with overtime reuse; enforce positive play-conditioned exposure, total=regulation+OT; validate against exposure fixture/contract and label fallbacks; report MAE/pinball/CRPS/coverage/tail probabilities.
- **Task 5 — shooting heads:** consume task 4 exposures (or shared exposure fixture before ready), exposure-weighted Poisson attempts and weighted binary conversion, Gamma-Poisson/Beta-Binomial predictive draws, exact points recomputation, no independent minutes sampler; validate component contract on fixture exposures.
- **Task 6 — non-shooting count heads:** consume task 4 exposures/shared fixture, exposure-weighted Poisson heads per oreb/dreb/ast/stl/blk/tov with Gamma dispersion, preserve OREB+DREB (no subtraction/recombination), optional opportunity heads only if forecastable denominator available; align scenario IDs; validate component contract.
- **Task 7 — components composer:** one simulated game scenario per draw with shared exposure; reconcile shooting/rebounds; donor discipline/fouls; status-zero override outside simulator; compare current raw simulator vs independent heads vs optional residual dependence; rescore alternate config; produce ablations, validation, rescorable component output and matched development summaries for task 8.
- **Task 8 — ensemble/calibration:** use out-of-fold predictions on common matched usable cases from tasks 2/3/7 and baseline; fit simplex-constrained CRPS weights with penalty on earlier folds; preserve distributions; separate fallbacks; predeclare confirmation/untouched holdout; promotion gate requires >=500 outcomes/8 weeks development and >=200/4 weeks confirmation, CRPS improvement >=1%, Brier deterioration <=.001, coverage <=2pp worse, 2000 paired week-block bootstrap upper 95% CRPS diff <0 and subgroup minima >=50 outcomes/4 weeks; leave production defaults unchanged unless all gates pass on genuine untouched confirmation.

## Coverage gaps, approximations, limitations and blockers

No hard blocker prevents experimental task 2–8 work. Explicit gaps/caveats:

- **No origin-known historical snapshots:** all saved league snapshots were issued 2026-12-16..2026-12-17, after every historical origin. Production historical cases use canonical primary weights with explicit fallback `LEAGUE_WEIGHTS_NO_ORIGIN_SNAPSHOT_STATIC_CONFIGURATION` and `strictPointInTime=false`; fixture cases have dated origin snapshots to validate the strict path. Alternate weights are an explicitly frozen configuration for rescore/alternate-weight audits.
- **Saved schedule only covers 2026-27 and was fetched after origins:** 2026-10+ cases use the saved schedule as an explicitly labelled after-origin approximation (`SAVED_SCHEDULE_FETCHED_AFTER_ORIGIN_NO_DATED_VINTAGE`, `SCHEDULE_AFTER_ORIGIN_APPROXIMATION`); 2025-26 training-season cases lack target scheduled tipoff/home-away/lead metadata and are status fallback, with `usableForPlayedModeling` true when played history exists (details above). Archived 2025-26 schedule is a future data-refresh improvement; no schedule refresh was performed.
- **Empty optional Part I tables:** `role_events`, `opportunity_features`, `player_advanced_features`, `closing_evidence`, `schedule_revisions` and `matchup_week_boundaries` have 0 rows in the saved DB. Optional advanced/opportunity/closing/role-event columns emit missing values and flags (`advanced_available=0`, `opportunity_available=0`, zero availability counts), never invented values.
- **No dated injury archive in the saved DB:** the `future_injuries` input body is an empty list `[]`; therefore every full-dataset case has `knownStatus.category=null`, `provenance=unavailable_no_report` and `statusOverride=false`, and status-override count is 0. The Doubtful/Out status-zero override path is validated by the versioned fixture and offline tests; real-data coverage of pregame injury reports requires a future dated injury archive.
- **Legacy blank `known_from` rows:** historical appearance evidence uses legacy blank-`known_from` revision rows (appearances blank known_from count `7462`; top revision known_from `[{"count": 35084, "knownFrom": ""}, {"count": 34926, "knownFrom": "2026-12-16T11:25:07+00:00"}]`). Quarter/starter evidence is present and cut off by origin, with approximation labels retained.
- **No fresh untouched holdout:** the last available disjoint block 2026-12-01..2026-12-15 was already inspected in Part I, so it is a reserved diagnostic block only. Fresh prospective confirmation remains pending; no candidate promotion is allowed from this block.
- **HMM prefix fit:** full-dataset HMM parameters use one pooled fit per origin calendar month on data strictly earlier than month start (`calendarMonthPrefixFit`), labelled `HMM_PREFIX_FIT_LABEL`; callers may pass explicit earlier `hmm_params`. No future HMM leakage.
- **Compute/disk resources:** at freeze root `/` had 3380088832 bytes free (3.15 GiB; 92.18% used), `/tmp` tmpfs 15584440320 bytes free, 24 CPUs and 25762062336 bytes RAM available; scratch stayed under `/tmp/opencode/p2-t1-*` and was cleaned. Raw draw arrays were never persisted in shared/durable artifacts. Shared handoff stays within the 400 MiB budget and prepared dataset within 250 MiB.
- **Experimental only:** no candidate was trained/promoted here beyond the shared empirical baseline plumbing check; production forecasts, Lock-In odds/strict `>`, Doubtful/Out zero rule, Sleeper bonuses, pruning-off default and API schemas are unchanged. No `service.py`, default model, shared migration, frozen baseline, integration copy, plan file or shared parent `data`/`fantasy-web`/`research` was modified; the only main-path-adjacent change is the lazy experimental `ml` dispatcher in track `__main__.py`.

The freeze-time coverage gap list recorded in the predeclaration:

- **NO_ORIGIN_KNOWN_HISTORICAL_SNAPSHOTS** (material_scoring_metadata_gap): All 10 saved league snapshots were issued 2026-12-16..2026-12-17, after every historical origin. Production historical rows therefore use the canonical primary scoring weights with explicit fallback label LEAGUE_WEIGHTS_NO_ORIGIN_SNAPSHOT_STATIC_CONFIGURATION and strictPointInTime=false. The fixture package has origin-dated snapshots for strict path validation.
- **SAVED_SCHEDULE_FETCHED_AFTER_ORIGINS** (approximation): Saved schedule input meta.time is 2026-12-16T07:21:59.2159Z (after historical origins). Historical target tipoff/team/opponent/side use the saved schedule as an explicitly labelled after-origin approximation; schedule/case coverage records SCHEDULE_AFTER_ORIGIN_APPROXIMATION / SAVED_SCHEDULE_FETCHED_AFTER_ORIGIN_NO_DATED_VINTAGE. Fixture schedule is dated before earliest origin.
- **EMPTY_OPTIONAL_PART_I_TABLES** (feature_availability_gap): role_events, opportunity_features, player_advanced_features, closing_evidence, schedule_revisions and matchup_week_boundaries contain 0 rows in the saved DB. Optional advanced/opportunity/closing/role-event columns emit missing values, zero availability indicators and missingness/count flags rather than invented values.
- **LEGACY_BLANK_KNOWN_FROM_ROWS** (labelled_approximation): Historical appearance evidence relies on legacy blank-known_from revision rows (35,084 revision rows have blank known_from; current 2026-12-16 rows carry known_from 2026-12-16T12:30:02+00:00). Quarter/starter fields are present and used only under the origin cutoff; approximation labels remain in case coverage.
- **NO_FRESH_UNTOUCHED_HOLDOUT** (validation_gap): The last available disjoint block is 2026-12-01..2026-12-15 (database through 2026-12-15), already inspected in Part I. It is a reserved diagnostic block, not an untouched holdout. Fresh future confirmation remains pending; no candidate promotion is allowed.
- **HMM_POLICY** (documented_policy): Full-dataset HMM parameters use one pooled fit per origin calendar month strictly before month start (calendarMonthPrefixFit) and are labelled HMM_PREFIX_FIT_LABEL; cases can receive explicit earlier hmm_params. This is point-in-time honest and bounded in compute.
- **DISK_BUDGET** (operational_constraint): Root filesystem has 3380088832 bytes free (3.15 GiB; 92.2% used) at freeze time; scratch must use /tmp/opencode/p2-t1-* tmpfs and be cleaned; shared durable artifacts stay compact.

## Reproduction commands

```bash
# Frozen artifact and fixture validation (from track copy)
cd /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-track-p2-t1-20261220-073300
PYTHONPATH=. /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python -m fantasy_projections ml validate-fixture \
  --file fantasy_projections/fixtures/part2_task1/feature_fixture.json
PYTHONPATH=. /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python -m fantasy_projections ml validate-exposure \
  --file fantasy_projections/fixtures/part2_task1/exposure_fixture.json --draw-count 320
PYTHONPATH=. /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python -m fantasy_projections ml validate-component \
  --file fantasy_projections/fixtures/part2_task1/component_output_example.json \
  --exposure fantasy_projections/fixtures/part2_task1/exposure_fixture.json

# Bounded read-only feature export probes
PYTHONPATH=. /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python -m fantasy_projections ml build-features \
  --db data/player-projections.sqlite3 --start 2025-10-21 --end 2025-10-23 \
  --scoring primary --output /tmp/opencode/p2-t1-cli-probe
PYTHONPATH=. /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python -m fantasy_projections ml build-features \
  --db data/player-projections.sqlite3 --start 2026-02-01 --end 2026-02-05 \
  --scoring primary --output /tmp/opencode/p2-t1-midprobe

# Full read-only export (see command above)
PYTHONPATH=. /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python -m fantasy_projections ml build-features \
  --db data/player-projections.sqlite3 --start 2025-10-21 --end 2026-12-15 \
  --scoring primary --output /tmp/opencode/p2-t1-full-prepared

# Summaries, manifest and baseline replay on the full prepared dataset
PYTHONPATH=. /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python -m fantasy_projections ml summarize-dataset \
  --input /tmp/opencode/p2-t1-full-prepared \
  --output /tmp/opencode/p2-t1-reports/summarize_dataset_cli.json
PYTHONPATH=. /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python -m fantasy_projections ml build-manifest \
  --input /tmp/opencode/p2-t1-full-prepared --scoring primary \
  --output /tmp/opencode/p2-t1-reports/full_split_manifest.json
PYTHONPATH=. /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python -m fantasy_projections ml replay-baseline \
  --input /tmp/opencode/p2-t1-full-prepared --split reserved_diagnostic \
  --training-split training --draw-count 320 --bootstrap-replicates 1000 \
  --scoring primary --output /tmp/opencode/p2-t1-reports/baseline_replay_reserved_diagnostic.json

# Tests and compilation
/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python -m unittest \
  fantasy_projections.test_ml_features fantasy_projections.test_ml_replay
/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python -m unittest \
  fantasy_projections.test_projections fantasy_projections.test_form \
  fantasy_projections.test_replay_origin fantasy_projections.test_thresholds \
  fantasy_projections.test_advanced_stats fantasy_projections.test_lead_calibration \
  fantasy_projections.test_form_replay fantasy_projections.test_ml_features \
  fantasy_projections.test_ml_replay
/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python -m py_compile \
  fantasy_projections/ml_features.py fantasy_projections/ml_replay.py fantasy_projections/__main__.py
```

## Cleanup and final invariants

- Temporary scratch under `/tmp/opencode/p2-t1-*` (probes, logs, temporary analysis scripts and raw-temp replay storage if any) was removed after copying compact summaries/dataset artifacts; only durable track `implementation/` files and shared handoff artifacts remain.
- Shared handoff files are compact: compressed prepared dataset, fixture package, predeclaration/contract, code copies, reports and README; no raw candidate draw arrays or temporary SQLite copies.
- Track DB SHA-256 remains `773fa1f4f08cc8210842f5dff3a146994655d67ce6ea27f05dbd2e26f06bcfde`; public/default forecast, odds, Lock-In, Sleeper, pruning, service, migrations and API schemas are untouched.

## Post-publish cleanup verification

- At `2026-12-20T09:37:30Z`, after all compact dataset/report artifacts were copied to the shared handoff, all 23 `/tmp/opencode/p2-t1-*` entries (full prepared dataset, reports, audit/report/publish scripts, build/test logs, bounded probes, temporary SQLite copy and checksum logs) were removed. A follow-up listing found 0 `/tmp/opencode/p2-t1-*` entries remaining; the two `/tmp/opencode/__pycache__/p2-t1-*.pyc` bytecode files were also removed.
- The shared handoff `SHA256SUMS` was regenerated over the final shared files after this report copy update and verified with `sha256sum -c SHA256SUMS` (45 entries, all OK); the fixture package `SHA256SUMS` verifies independently (13 entries, all OK).
