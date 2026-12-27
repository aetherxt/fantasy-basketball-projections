# Part II task 1 predeclaration — shared feature/replay contract

- **Frozen at (UTC):** `2026-12-20T09:03:28Z` (`20261220-090328`)
- **Status:** `FROZEN_BEFORE_REAL_CANDIDATE_WORK`
- **Track copy:** `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-track-p2-t1-20261220-073300`
- **Predeclaration JSON:** `implementation/part-2-task-1-shared-feature-replay-predeclaration-20261220-090328.json`
- **JSON SHA-256:** `36b2f48646a7d747ab3252c66d40ad7082d69005849086870d3996d51831e177`
- **Frozen contract JSON:** `implementation/part-2-task-1-shared-contract-manifest-20261220-090328.json` (SHA-256 `e27410182708d6f42ea09853c3d7ee196bff1bed2e3d493c3da504d3fe2ba8d5`)

## Scope and freeze rule

Frozen before real-dataset candidate training/replay and before any task 2–8 candidate work. Earlier synthetic fixture and single-day plumbing probes were contract-only and are not used for model selection. The reserved diagnostic block is not an untouched holdout and cannot promote any candidate.

This predeclaration fixes the feature schema, split dates, weights, scoring configs, exposure/component/candidate/artifact contracts, shared metrics, fixture package and compute/storage budgets before real-dataset candidate work. No candidate is promoted from the reserved diagnostic block; fresh future confirmation remains pending.

## Pinned data snapshot

- Database: `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-track-p2-t1-20261220-073300/data/player-projections.sqlite3` — SHA-256 `773fa1f4f08cc8210842f5dff3a146994655d67ce6ea27f05dbd2e26f06bcfde` (`77225984` bytes), read-only use only.
- Appearances: 42546 rows over 217 dates `2025-10-21`..`2026-12-15`; 674 players, 30 teams.
- Status counts: `{"dnd": 1080, "dnp": 5933, "inactive": 365, "nwt": 84, "played": 35084}`; every played row has positive minutes (zero-minute played rows = 0).
- Team games: 3224 rows / 1612 games / 30 teams.
- Revisions: 70010; snapshots: 10 (2026-12-16T11:14:37+00:00..2026-12-17T10:27:02+00:00); inputs: 11; form states: 579.
- Empty optional tables: role_events=0, opportunity_features=0, player_advanced_features=0, closing_evidence=0, schedule_revisions=0, matchup_week_boundaries=0.
- Saved schedule fetch time: `2026-12-16T07:21:59.2159Z` (after historical origins; explicitly labelled approximation).

## Frozen splits, origins and weights

| Split | Start | End | Role |
| --- | --- | --- | --- |
| training | 2025-10-21 | 2026-09-30 | Fit/training only |
| development | 2026-10-01 | 2026-11-30 | Hyperparameter/calibration/ensemble tuning |
| reserved_diagnostic | 2026-12-01 | 2026-12-15 | Diagnostic only; NOT untouched holdout; no tuning/promotion |

- Origins: noon UTC at target date − [1, 3, 7] days; lead buckets `(0,48)`, `[48,120)`, `[120,∞)` hours.
- Case weight: `1/3` per origin for 3 origins; each outcome totals weight 1; duplicated outcome rows over lead horizons count once in outcome counts and threshold fitting.
- Rolling folds: [{"fold": 1, "trainEnd": "2025-12-31", "validationStart": "2026-01-01", "validationEnd": "2026-01-28"}, {"fold": 2, "trainEnd": "2026-01-28", "validationStart": "2026-01-29", "validationEnd": "2026-02-25"}, {"fold": 3, "trainEnd": "2026-02-25", "validationStart": "2026-02-26", "validationEnd": "2026-03-25"}, {"fold": 4, "trainEnd": "2026-03-25", "validationStart": "2026-03-26", "validationEnd": "2026-04-30"}, {"fold": 5, "trainEnd": "2026-09-30", "validationStart": "2026-10-01", "validationEnd": "2026-10-28"}, {"fold": 6, "trainEnd": "2026-10-28", "validationStart": "2026-10-29", "validationEnd": "2026-11-30"}]
  Every fold trains strictly before `validationStart` (expanding date window) and freezes strict-beat thresholds from played outcomes strictly before validation start.
- Thresholds: quantiles `[0.5, 0.75, 0.85, 0.9]` via `calibration.SCORE_GRID_QUANTILES`; strict rule `FPTS > threshold`; ties do not beat.

## Feature schema

- Feature version: `pit-ml-features-1`; contract `part2-task1-shared-contract-1`; dataset `part2-task1-feature-dataset-1`; outcome `part2-task1-outcome-record-1`.
- 283 ordered columns; columns SHA-256 `f611dd0990e71aca77ea0bc86e6b3c210278b19075e5d95e17d3ab60972113ef`.
- Group counts: {"advanced_opportunity": 21, "core_history": 180, "game_state": 16, "matchup_quarter": 31, "role_context": 35}.
- Levels: {"core_box_history": 180, "core_plus_matchup_role_quarter": 262, "optional_advanced_opportunity": 283}; aliases `{"core": "core_box_history", "core_plus": "core_plus_matchup_role_quarter", "full": "optional_advanced_opportunity"}`.
- Missing policy: JSON `null`/NaN with aligned missingness 1; observed zero is `0.0` with missingness 0; no player-ID one-hot features.
- Preprocessing/imputation is fit only on the selected training block. No target-game actual minutes/final starter/target pace/outcome enters pregame features; Doubtful/Out pregame override applies to every candidate.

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

## Frozen fixture package

- Fixture version `part2-task1-fixture-1`, contract `part2-task1-shared-contract-1`.
- Canonical package SHA-256: `f109622e050eb468fbe6b78f8bc30a08a3dcb0ad92fdfe78e7690ffb6ec5d0a0`.
- File: `fantasy_projections/fixtures/part2_task1/feature_fixture.json` (file SHA-256 `039776cfe7d5c98c3eb0d70b0632813caa57bfdd96573668f64029d14030b643`).
- Target dates: `['2027-01-10', '2027-01-11', '2027-01-12', '2027-01-14', '2027-01-15']`; scenarios: `['dnp', 'future_correction', 'sparse_player', 'status_override', 'trade']`; leagues: `['fixture_alternate', 'fixture_primary']`.
- Contract fixture files and hashes are recorded in the JSON manifest (`13` files).

## Fixture static assets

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

## Exposure and component contract fixtures

- Exposure (`shared-exposure-1`): `fantasy_projections/fixtures/part2_task1/exposure_fixture.json` SHA-256 `69ea41f1fe19a35fe5112c668f8cc3862226f1a9348fdfa9e762f8b6cce8cd7c`; identity `playerId=900003`, `gameId=0022700103`, `origin=2027-01-13T12:00:00+00:00`, `seed=4522045908389352833`, `drawCount=320`.
- Component (`shared-component-1`): `fantasy_projections/fixtures/part2_task1/component_output_example.json` SHA-256 `641f7a69693646460018809d3207e4c512d972457853ed27dc51cba992d00f69`; fields ['ast', 'blk', 'dreb', 'ff', 'fg3a', 'fg3m', 'fga', 'fgm', 'fta', 'ftm', 'oreb', 'pf', 'pts', 'stl', 'tf', 'tov'].
- Exposure rules: positive finite `gameMinutes`/`regulationMinutes`, nonnegative `overtimeMinutes`, exact total = regulation + overtime, unique scenario IDs, boolean fallback flags, source flags, optional aligned period profiles, deterministic RNG metadata.
- Component rules: length-N nonnegative integer arrays keyed by scorer fields, aliases resolved once via `model.ALIASES`, complete required scorer fields and arithmetic identities, aligned scenario IDs and provenance. Direct score-only output has no raw box line or invented minutes.

## Compute and storage budgets (actual resources at freeze)

- CPUs: 24; RAM total 32702795776 bytes; available 25762062336 bytes.
- Root `/`: 3380088832 bytes free (3.15 GiB; 92.2% used).
- `/tmp` tmpfs: 15584440320 bytes free (14.51 GiB).
- Interpreter: `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python`, Python 3.14.10, NumPy 2.5.5, SciPy 1.18.1, scikit-learn 1.10.0, PyArrow 26.0.1.
- Limits: shared durable prepared dataset ≤ 250 MiB; shared handoff ≤ 400 MiB; per-candidate artifact ≤ 100 MiB; tmp scratch on `/tmp/opencode/p2-t1-*` ≤ 2 TiB and cleaned; threads per worker ≤ 4; full export ≤ 60 min; baseline replay ≤ 20 min; overnight waves ≤ 8 h.
- Raw draw arrays are temp-only and never persisted in shared/durable artifacts; compressed feature arrays are written once per prepared dataset/fold.

## Coverage gaps and approximations at freeze

- **NO_ORIGIN_KNOWN_HISTORICAL_SNAPSHOTS** (material_scoring_metadata_gap): All 10 saved league snapshots were issued 2026-12-16..2026-12-17, after every historical origin. Production historical rows therefore use the canonical primary scoring weights with explicit fallback label LEAGUE_WEIGHTS_NO_ORIGIN_SNAPSHOT_STATIC_CONFIGURATION and strictPointInTime=false. The fixture package has origin-dated snapshots for strict path validation.
- **SAVED_SCHEDULE_FETCHED_AFTER_ORIGINS** (approximation): Saved schedule input meta.time is 2026-12-16T07:21:59.2159Z (after historical origins). Historical target tipoff/team/opponent/side use the saved schedule as an explicitly labelled after-origin approximation; schedule/case coverage records SCHEDULE_AFTER_ORIGIN_APPROXIMATION / SAVED_SCHEDULE_FETCHED_AFTER_ORIGIN_NO_DATED_VINTAGE. Fixture schedule is dated before earliest origin.
- **EMPTY_OPTIONAL_PART_I_TABLES** (feature_availability_gap): role_events, opportunity_features, player_advanced_features, closing_evidence, schedule_revisions and matchup_week_boundaries contain 0 rows in the saved DB. Optional advanced/opportunity/closing/role-event columns emit missing values, zero availability indicators and missingness/count flags rather than invented values.
- **LEGACY_BLANK_KNOWN_FROM_ROWS** (labelled_approximation): Historical appearance evidence relies on legacy blank-known_from revision rows (35,084 revision rows have blank known_from; current 2026-12-16 rows carry known_from 2026-12-16T12:30:02+00:00). Quarter/starter fields are present and used only under the origin cutoff; approximation labels remain in case coverage.
- **NO_FRESH_UNTOUCHED_HOLDOUT** (validation_gap): The last available disjoint block is 2026-12-01..2026-12-15 (database through 2026-12-15), already inspected in Part I. It is a reserved diagnostic block, not an untouched holdout. Fresh future confirmation remains pending; no candidate promotion is allowed.
- **HMM_POLICY** (documented_policy): Full-dataset HMM parameters use one pooled fit per origin calendar month strictly before month start (calendarMonthPrefixFit) and are labelled HMM_PREFIX_FIT_LABEL; cases can receive explicit earlier hmm_params. This is point-in-time honest and bounded in compute.
- **DISK_BUDGET** (operational_constraint): Root filesystem has 3380088832 bytes free (3.15 GiB; 92.2% used) at freeze time; scratch must use /tmp/opencode/p2-t1-* tmpfs and be cleaned; shared durable artifacts stay compact.

## Planned validation and replay commands

```bash
PYTHONPATH=. /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python -m fantasy_projections ml validate-fixture --file fantasy_projections/fixtures/part2_task1/feature_fixture.json
PYTHONPATH=. /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python -m fantasy_projections ml validate-exposure --file fantasy_projections/fixtures/part2_task1/exposure_fixture.json --draw-count 320
PYTHONPATH=. /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python -m fantasy_projections ml validate-component --file fantasy_projections/fixtures/part2_task1/component_output_example.json --exposure fantasy_projections/fixtures/part2_task1/exposure_fixture.json
PYTHONPATH=. /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python -m fantasy_projections ml build-features --db data/player-projections.sqlite3 --start 2025-10-21 --end 2026-12-15 --scoring primary --output /tmp/opencode/p2-t1-full-prepared (chunked/parallel read-only export using same FeatureDatasetBuilder; final dataset published compressed if within 250 MiB budget)
PYTHONPATH=. /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python -m fantasy_projections ml summarize-dataset --input <prepared>
PYTHONPATH=. /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python -m fantasy_projections ml build-manifest --input <prepared> --scoring primary --output <manifest.json>
PYTHONPATH=. /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python -m fantasy_projections ml replay-baseline --input <prepared> --split reserved_diagnostic --training-split training --draw-count 320 --bootstrap-replicates 1000 --scoring primary --output <baseline-replay.json>
/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python -m unittest fantasy_projections.test_ml_features fantasy_projections.test_ml_replay
/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python -m unittest discover
/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python -m py_compile fantasy_projections/ml_features.py fantasy_projections/ml_replay.py fantasy_projections/__main__.py
```

## Frozen replay/metrics contract summary

- Candidate output fields: `['candidateId', 'candidateVersion', 'league', 'scoringVersion', 'featureVersion', 'origin', 'gameId', 'playerId', 'forecastBasis', 'coverage', 'trainingCutoff', 'sourceVersions', 'seed']`.
- Candidate fit from shared training rows only; pure single-case `predict(case, draw_count, seed, scoring_weights)` with sanitized case (no outcome/actual/boxScore); read-only artifact inference; explicit local fit/replay only.
- Replay draws ≥ 320; final comparison target 1,000 where tractable; deterministic shared per-case seed; bootstrap seed 20261220, default 1000 replicates over paired week/date blocks.
- Metrics: CRPS, median MAE, P10/P90 error, 50%/80% coverage and width, strict-beat Brier (`FPTS > threshold`), pinball q10/q50/q90, component P(1+)/P(2+), pooled/role/history/lead strata, usable/fallback/excluded separately.
- Official Doubtful/Out pregame override is owned by the adapter; DNP/missing outcomes never zero-filled.
