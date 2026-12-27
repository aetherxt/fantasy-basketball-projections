# Part II task 1 frozen shared contract manifest

- **Frozen at (UTC):** `2026-12-20T09:03:28Z` (`20261220-090328`)
- **Contract version:** `part2-task1-shared-contract-1`
- **Status:** `FROZEN_FOR_PART_II_TASKS_2_TO_8`
- **Track copy:** `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-track-p2-t1-20261220-073300`
- **Predeclaration:** `implementation/part-2-task-1-shared-feature-replay-predeclaration-20261220-090328.json` (SHA-256 `36b2f48646a7d747ab3252c66d40ad7082d69005849086870d3996d51831e177`)
- **Contract manifest JSON:** `implementation/part-2-task-1-shared-contract-manifest-20261220-090328.json`
- **JSON SHA-256:** `e27410182708d6f42ea09853c3d7ee196bff1bed2e3d493c3da504d3fe2ba8d5`

This manifest freezes the shared data, feature schema, split manifest, scoring weights, candidate/artifact/exposure/component contracts, shared metrics, fixture hashes, coverage gaps, budgets and task 2–8 handoff boundaries. It is the single contract for Part II candidate tracks.

## Source versions

```json
{
  "artifactContractVersion": "part2-task1-artifact-1",
  "componentContractVersion": "shared-component-1",
  "contractVersion": "part2-task1-shared-contract-1",
  "datasetVersion": "part2-task1-feature-dataset-1",
  "exposureContractVersion": "shared-exposure-1",
  "featureVersion": "pit-ml-features-1",
  "fixtureVersion": "part2-task1-fixture-1",
  "modelVersion": null,
  "originVersion": "origin-evidence-1",
  "outcomeVersion": "part2-task1-outcome-record-1",
  "outputContractVersion": "part2-task1-candidate-output-1",
  "replayVersion": "part2-task1-ml-replay-1",
  "splitManifestVersion": "part2-task1-split-manifest-1"
}
```

## Data snapshot and coverage gaps

- DB SHA-256: `773fa1f4f08cc8210842f5dff3a146994655d67ce6ea27f05dbd2e26f06bcfde`; appearances 42546 over 217 dates `2025-10-21`..`2026-12-15`; status counts `{"dnd": 1080, "dnp": 5933, "inactive": 365, "nwt": 84, "played": 35084}`.
- Empty optional tables: role_events, opportunity_features, player_advanced_features, closing_evidence, schedule_revisions, matchup_week_boundaries (all 0 rows).
- No origin-known historical snapshots (latest 2026-12-17T10:27:02+00:00); saved schedule fetched `2026-12-16T07:21:59.2159Z` after historical origins; legacy blank known_from rows exist; no fresh untouched holdout after 2026-12-15.
- Reserved diagnostic block `2026-12-01`..`2026-12-15` is diagnostic only, not untouched holdout, pending fresh future confirmation.

## Feature schema (283 columns)

- SHA-256 `f611dd0990e71aca77ea0bc86e6b3c210278b19075e5d95e17d3ab60972113ef`; groups {"advanced_opportunity": 21, "core_history": 180, "game_state": 16, "matchup_quarter": 31, "role_context": 35}; levels {"core_box_history": 180, "core_plus_matchup_role_quarter": 262, "optional_advanced_opportunity": 283}.
- Ordered columns and full group lists are embedded in `part-2-task-1-shared-contract-manifest-20261220-090328.json` under `featureSchema` and in `fantasy_projections/fixtures/part2_task1/feature_schema.json`.
- No player-ID one-hot features; missing values/flags separate from observed zero; preprocessing fit only on training block.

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

## Split manifest, case weights and thresholds

```json
{
  "caseWeightRule": "Every outcome allocates total weight 1 across its 3 lead origins: caseWeight=1/3 (outcomeWeight=1); duplicated outcome rows across lead horizons are counted once in split outcome counts and threshold fitting.",
  "originRule": "Noon UTC origins at target_date - {1,3,7} days; strict known-date bound caps evidence before target day; lead buckets (0,48), [48,120), [120,inf) hours.",
  "reservedDiagnostic": {
    "diagnosticOnly": true,
    "reason": "Earlier December results were inspected in Part I; pending a fresh future block. Not used for tuning or promotion.",
    "untouchedHoldout": false
  },
  "rollingFolds": [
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
  ],
  "splitManifestVersion": "part2-task1-split-manifest-1",
  "splits": {
    "development": {
      "end": "2026-11-30",
      "start": "2026-10-01"
    },
    "reserved_diagnostic": {
      "end": "2026-12-15",
      "start": "2026-12-01"
    },
    "training": {
      "end": "2026-09-30",
      "start": "2025-10-21"
    }
  },
  "thresholdRule": "Strict beat rule FPTS > threshold; ties do not beat. Thresholds are league-scaled via calibration.SCORE_GRID_QUANTILES drawn from played verified outcomes strictly preceding the evaluation start (materialized per split/fold in each split manifest)."
}
```

## Contracts

- **Candidate interface:** `fit` from shared training rows/outcomes only; `predict(case, draw_count, seed, scoring_weights)` pure single-case evaluation with sanitized case and read-only artifacts; explicit local fit/replay only.
- **Candidate output:** required fields `['candidateId', 'candidateVersion', 'league', 'scoringVersion', 'featureVersion', 'origin', 'gameId', 'playerId', 'forecastBasis', 'coverage', 'trainingCutoff', 'sourceVersions', 'seed']`; direct-score `scoreDraws` only (no raw box line, no invented minutes); rescoreable coherent `boxScoreDraws` with optional `minutesDraws`; whole lines scored with existing `model.score`; deterministic shared case seed; draws ≥320 replay, 1,000 final where tractable.
- **Artifact contract:** `part2-task1-artifact-1` (`artifact_manifest.json` + `payload.json` + optional `arrays.npz`, canonical manifest SHA-256 and per-file SHA-256, read-only inference).
- **Exposure contract:** `shared-exposure-1` required fields `['contractVersion', 'caseId', 'outcomeId', 'playerId', 'gameId', 'origin', 'seed', 'drawCount', 'gameMinutes', 'regulationMinutes', 'overtimeMinutes', 'scenarioIds', 'fallbackFlags', 'sourceFlags']`; positive total/regulation minutes, nonnegative overtime, exact total=regulation+overtime, scenario IDs, per-draw fallback/source flags, optional aligned period profiles, deterministic RNG metadata.
- **Component contract:** `shared-component-1` fields `['pts', 'fgm', 'fga', 'fg3m', 'fg3a', 'ftm', 'fta', 'oreb', 'dreb', 'ast', 'stl', 'blk', 'tov', 'pf', 'tf', 'ff']` plus aliases resolved once through `model.ALIASES`; length-N nonnegative integers; arithmetic/physical identities; aligned scenario IDs and provenance. Example canonical fields: `['ast', 'blk', 'dreb', 'ff', 'fg3a', 'fg3m', 'fga', 'fgm', 'fta', 'ftm', 'oreb', 'pf', 'pts', 'stl', 'tf', 'tov']`.
- **Shared metrics:** CRPS, median MAE, 50/80% coverage/width, strict beat Brier (`FPTS > threshold`, ties do not beat) at league-scaled thresholds frozen from preceding dates, pinball lower/median/upper, component P(1+)/P(2+), pooled/role/history/lead strata, usable/fallback/excluded separately, paired week/date-block bootstrap (seed 20261220, default 1000).

## Fixture package and hashes

- Fixture version `part2-task1-fixture-1`; canonical fixture SHA-256 `f109622e050eb468fbe6b78f8bc30a08a3dcb0ad92fdfe78e7690ffb6ec5d0a0`.
- Target dates `['2027-01-10', '2027-01-11', '2027-01-12', '2027-01-14', '2027-01-15']`; scenarios `['dnp', 'future_correction', 'sparse_player', 'status_override', 'trade']`; two leagues `['fixture_alternate', 'fixture_primary']`.
- Static fixture assets:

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

## Exposure/component fixture identity

- Exposure `playerId=900003`, `gameId=0022700103`, `origin=2027-01-13T12:00:00+00:00`, `seed=4522045908389352833`, `drawCount=320`; SHA-256 `69ea41f1fe19a35fe5112c668f8cc3862226f1a9348fdfa9e762f8b6cce8cd7c`.
- Component example SHA-256 `641f7a69693646460018809d3207e4c512d972457853ed27dc51cba992d00f69`; canonical fields ['ast', 'blk', 'dreb', 'ff', 'fg3a', 'fg3m', 'fga', 'fgm', 'fta', 'ftm', 'oreb', 'pf', 'pts', 'stl', 'tf', 'tov'].
- Both validate with pinned interpreter via experimental `ml validate-exposure` / `ml validate-component` commands.

## Shared budgets

- Resources at freeze: 24 CPUs; RAM available 25762062336 of 32702795776 bytes; root free 3.15 GiB (92.2% used); /tmp tmpfs free 14.51 GiB.
- Limits: shared durable prepared dataset ≤250 MiB; shared handoff ≤400 MiB; per-candidate artifact ≤100 MiB; raw scratch only under /tmp/opencode/p2-t1-* (≤2 TiB, cleaned); worker threads ≤4; full export ≤60 min; baseline replay ≤20 min; overnight waves ≤8 h.
- Pinned environment: `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python` — Python 3.14.10, NumPy 2.5.5, SciPy 1.18.1, scikit-learn 1.10.0, PyArrow 26.0.1.

## Handoff boundaries for tasks 2–8

- **task2_direct_score_quantile_model:** ['ml_features.feature_columns(level)', 'fit/predict interface', 'run_replay(fold=...)', 'artifact contract', 'direct scoreDraws output']; tuning/gate: Tune only earlier rolling folds/development dates; reserved diagnostic not untouched holdout; 320+ replay draws, 1000 final where tractable; strict beat thresholds frozen before evaluation start; paired week/date-block bootstrap; no raw box line or invented minutes.; handoff: Candidate module/tests/artifact/fit+replay commands/candidate report; alternate scoring must not be claimed for direct-score model unless retrained/scoringVersion matches.
- **task3_donor_box_forest:** ['ml_features.feature_columns(level)', 'fit/predict interface', 'component/boxScoreDraws contract', 'run_replay(fold=...)', 'rescoreable output']; tuning/gate: Chronological 80/20 internal split inside each training fold for tree growth/donor leaves; preserve complete valid donor box lines (minutes/all attempts/makes/counts/discipline) independent of league scoring; respond to alternate scoring via rescoring.; handoff: Forest artifact + donor lines, deterministic sampler, paired comparison to recency/role matching and equal-weight blend, alternate league rescore verification.
- **task4_minutes_head:** ['ml_features feature schema + case weights', 'exposure contract validator/fixture', 'artifact contract', 'training positive-minute verified outcomes only']; tuning/gate: Regulation-minutes quantile HGB with overtime reuse; enforce play-conditioned positive exposure s and total=reg+OT; label fallback; tune on earlier folds/development only.; handoff: ml_minutes.py, fitted artifact, deterministic exposure output, coverage/fallback metrics, alignment and bounds tests, real exposure fixtures for tasks 5–7.
- **task5_shooting_heads:** ['task4 exposure outputs', 'shared exposure fixture before task4 ready', 'pregame features', 'component output contract']; tuning/gate: Exposure-weighted Poisson attempts and weighted binary conversion with Gamma-Poisson/Beta-Binomial predictive draws; separate attempts/conversion; recompute points exactly; no independent minutes sampler.; handoff: ml_shooting.py + artifact + fixture exposure regression tests + coherent boxScoreDraws fields pts/fgm/fga/fg3m/fg3a/ftm/fta with aligned scenarioIds and provenance.
- **task6_counts_heads:** ['task4 exposure outputs', 'shared exposure fixture before task4 ready', 'pregame features', 'component output contract']; tuning/gate: Exposure-weighted Poisson HGB per oreb/dreb/ast/stl/blk/tov with stat-specific Gamma dispersion; preserve rebounds as OREB+DREB (no subtraction/recombination); optional opportunity heads only when forecastable denominator available; no shooting-specific code or independent minutes sampler.; handoff: ml_counts.py + artifact + fixture exposure tests + complete boxScoreDraws fields oreb/dreb/ast/stl/blk/tov aligned scenarioIds; shared exposure identity checks.
- **task7_components_composer:** ['ml_features context', 'task4/5/6 real heads', 'exposure + component contracts', 'normal scorer model.score/events', 'shared run_replay']; tuning/gate: One simulated game scenario per draw; shared exposure; reconcile shooting/rebounds; donor discipline/fouls logic; status-zero override outside simulator; compare current simulator vs independent heads vs optional residual dependence; rescore alternate scoring config; ablations.; handoff: ml_components.py + component-output contract validation + component ablations + rescoring tests + matched development prediction summaries for task 8.
- **task8_ensemble_calibration:** ['task2 direct score outputs', 'task3 donor forest outputs', 'task7 component outputs', 'baseline outputs', 'shared run_replay/metrics/paired bootstrap']; tuning/gate: Use chronological out-of-fold predictions on common matched usable cases; fit simplex-constrained CRPS weights with penalty lambda on earlier folds; preserve full distributions; separate fallbacks; predeclare confirmation/untouched holdout; promotion gate requires >=500 outcomes/8 weeks development and >=200/4 weeks confirmation, CRPS improvement>=1%, Brier deterioration<=.001, coverage<=2pp worse, 2000 paired week-block bootstrap upper 95% CRPS diff <0, subgroup minima >=50 outcomes/4 weeks.; handoff: Weight metadata/artifact, mixture sampler, matched comparison report, gate decision; leave production defaults unchanged unless all gates pass on genuine untouched confirmation.

## Validation commands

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

The JSON manifests are the normative machine-readable artifacts. Both JSON files are validated with `allow_nan=False`; `.sha256` sidecars are SHA-256 over exact JSON file bytes.
