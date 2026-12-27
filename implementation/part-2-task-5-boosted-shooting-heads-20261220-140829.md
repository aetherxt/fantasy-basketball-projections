# Part II task 5 — boosted shooting volume and conversion heads

- **Completed (UTC):** `2026-12-20T14:08:29Z`
- **Track copy:** `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-track-p2-t5-20261220-073300`
- **Frozen predeclaration:** `implementation/part-2-task-5-predeclaration-20261220-110214.md` / `.json`, frozen `2026-12-20T11:02:14Z` (SHA-256 JSON `f9c7294632ac4dfea890eb62324b77a745077cc1218324ec45cf65586e9c57fe`, MD `d7cef7b04cd9128a19f1c23105851070ff1263f7b087d62a37e2bc021c0258a3`)
- **Status:** complete for task 5; experimental and inactive candidate. No default forecast/model/API/Lock-In/Sleeper/pruning behavior changed; candidate is not wired into production defaults.
- **Result:** owned module + 20 audit/contract/CLI tests pass; full suite **344 tests OK** (324 prior baseline tests + 20 new); full-dataset tuning/fit/evaluation and deterministic fixture/artifact generation completed with 2-thread BLAS/OpenMP limits. Head-level evaluation is conditional on realized exposure for grading only; combined coherent box-score evaluation and any promotion gate remain task 7/8.

## Scope and invariants

Implemented in the isolated track copy only:

- `fantasy_projections/ml_shooting.py` (new, owned experimental module)
- `fantasy_projections/test_ml_shooting.py` (new, 20 tests)
- `fantasy_projections/__main__.py` (additive lazy `ml shooting-tune`, `shooting-fit`, `shooting-evaluate`, `shooting-fixture` parsers)
- `fantasy_projections/ml_replay.py` (only a 5-line lazy `shooting-*` dispatch hook in `cli_command`; all shared contracts/validators untouched)
- `artifacts/part2_task5_shooting/` fitted artifact + compact reports
- `fantasy_projections/fixtures/part2_task5/` deterministic fixture output, summary, README and `SHA256SUMS`
- `implementation/part-2-task-5-predeclaration-20261220-110214.{json,md}` (frozen before real tuning/evaluation)
- this report

Untouched: main project `/home/aether/Documents/fantasy/fantasy-projections`, shared handoff `fantasy-projections-p2-shared-20261220-073300`, integration copy, other tracks, frozen baseline directories, `plan/` files, and the shared prepared dataset (read-only). No plan item was marked complete. Track DB was never refreshed or written; SHA-256 remains `773fa1f4f08cc8210842f5dff3a146994655d67ce6ea27f05dbd2e26f06bcfde` (`data/player-projections.sqlite3`). No raw PBP or extra DB copy was used; all fitting/evaluation read the shared `dataset/full_prepared` only.

### Predeclaration reconciliation notes

- The frozen JSON describes `outputKind` as the descriptive label `rescoreable_shooting_box_component`. The shared replay adapter's `validate_candidate_interface` recognizes `rescoreable_box` as the canonical rescoreable box output kind (and reports other strings as `declared_at_output`). The module therefore exposes `outputKind = "rescoreable_box"`; the shooting-only component scope and explicit zero placeholders are documented in output `coverage`/`provenance` and in the fixture README. All other predeclared identifiers/settings match the frozen JSON.
- Evaluation reports head-level conditional diagnostics on matched played positive-exposure cases (realized minutes grade count predictions; realized attempts grade conversion predictions). Candidate prediction itself consumes only pregame features and shared sampled exposure, never target minutes. The shared sampled exposure is used for component/fixture output and replay.
- Conversion bootstrap observed differences are rescaled by total case weight / positive-attempt case weight so the shared block bootstrap matches weighted point differences; zero-attempt observations contribute no conversion score. This is stated in the evaluation JSON `note`.

## Data, splits and coverage

Shared prepared dataset: `featureVersion=pit-ml-features-1`, 283 ordered columns SHA-256 `f611dd0990e71aca77ea0bc86e6b3c210278b19075e5d95e17d3ab60972113ef`; primary `scoringVersion=37f110a6426b573b`; alternate `4effbd2a355f2e82`.

| Split | Dates | Input cases | Eligible played observations | Distinct outcomes | Verified non-played (DNP) | Weighted observations | Weighted exposure minutes | Zero-attempt observations (fg2 / fg3 / ft) | Roles |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| training | 2025-10-21..2026-04-12 | 96,501 | 79,947 | — | 16,554 | 26,649.0 | 593,499.53 | 9,858 / 15,717 / 35,145 | — |
| development | 2026-10-20..2026-11-30 | 25,047 | 20,184 | 6,728 | 4,863 | 6,728.0 | 146,190.0 | 2,733 / 4,098 / 8,874 | starter 19,776; unknown_zero_history 408 |
| reserved_diagnostic (diagnostic only) | 2026-12-01..2026-12-15 | 6,090 | 5,121 | 1,707 | 969 | 1,707.0 | 38,020.0 | 657 / 1,110 / 2,187 | starter 5,095; unknown_zero_history 26 |
| tuning folds 5+6 validation | 2026-10-01..2026-10-28 and 2026-10-29..2026-11-30 | — | 20,184 | 6,728 | — | 6,728.0 | 146,190.0 | — | — |

- All splits: `missingOutcome=0`, `zeroExposure=0`, `invalidMinutes=0`, `zeroCaseWeight=0`, `invalidBoxScore=0`, `statusOverrideExcluded=0`; zero-attempt rows are retained in training. Training weighted attempts: fg2 128,190.0, fg3 90,970.0, ft 57,768.0; weighted makes: fg2 70,510.0, fg3 32,717.0, ft 45,224.0. Dev weighted attempts fg2 30,237 / fg3 22,946 / ft 14,550; reserved 7,920 / 5,776 / 3,800.
- Tuning fold 5: train 96,501 cases / 79,947 eligible, validation 6,660 / 4,593. Fold 6: train 103,161 / 84,540, validation 18,387 / 15,591. Only folds 5 and 6 held-out development predictions were used for hyperparameters and dispersion/role shrinkage; `reservedDiagnosticUsedForTuning=false`.
- Shared fixture dataset (`fixtures/part2_task1/datasets/fixture_primary`): 15 cases / 5 outcomes -> 11 eligible observations / 4 eligible outcomes; outcome 900004 has 3 unplayed DNP rows; one official status-override case is excluded from played fitting and returns zero output.

## Algorithm, frozen settings and tuning

- **Attempt heads (`fg2` = `fga - fg3a`, `fg3` = `fg3a`, `ft` = `fta`):** `HistGradientBoostingRegressor(loss="poisson")` on `attempts / actual_minutes` with `sample_weight = actual_minutes * caseWeight`, excluding zero exposure and retaining zero attempts. Whole-zero target or <5 eligible observations uses the smoothed existing-rate fallback (EW attempts/min blended with the 30-minute static prior; EW rate36 then recent L8 rate36 then pooled training feature rate then static positive prior if the feature is missing), with explicit fallback metadata.
- **Conversion heads (`fg2` = `(fgm-fg3m)/(fga-fg3a)`, `fg3` = `fg3m/fg3a`, `ft` = `ftm/fta`):** `HistGradientBoostingClassifier(loss="log_loss")`, at most two aggregated rows per observation: class 1 weight `makes * caseWeight`, class 0 weight `(attempts - makes) * caseWeight`; zero-attempt and zero-weight rows skipped. One-class target or thin sample (<5 observations or <10 weighted attempts) falls back to the pooled Beta prior `alpha = {fg2: 5.0, fg3: 3.5, ft: 7.5}`, pseudo-total 10, updated with training weighted makes/attempts, with explicit fallback metadata.
- **Frozen HGB settings:** `learning_rate=0.05`, `max_iter=200`, `l2_regularization=1.0`, `early_stopping=False`, `random_state=20261220`; grid `max_leaf_nodes` 15/31 × `min_samples_leaf` 40/80. Attempt and conversion combos selected independently by pooled held-out Poisson count log score and pooled held-out Binomial conversion log score; ties prefer lower combo index.
- **Prediction/simulation:** positive clipped per-minute rate (`[1e-9, 20.0]`) times supplied shared sampled exposure minutes (no actual target minutes, no regenerated minutes, no extra pace shock). For each exposure and shot type: optional mean-1 `Gamma(κ, 1/κ)` multiplier then Poisson attempts; optional `Beta(pκ, (1-p)κ)` conversion probability then Binomial makes given attempts; `κ=∞` uses Poisson/Binomial directly. `fg2m = fgm - fg3m`, `fg2a = fga - fg3a`, `pts = 2*fg2m + 3*fg3m + ftm = 2*fgm + fg3m + ftm`; attempts and conversion are never mixed or points simulated independently. Streams are `sha256(version|seed|shotType|stage)` with version `part2-task5-shooting-1`. Probabilities/rates are clipped with positive finite bounds and stable near 0/1.
- **Exposure handling:** `ShootingHeads.predict` consumes shared exposure via `metadata` fixture/mapping/provider or configured resolver; validates identity/draw count/seed/arrays/scenario IDs; emits `minutesDraws` equal to exposure `gameMinutes` aligned with `scenarioIds`; missing/mismatched exposure raises `ValueError` rather than inventing minutes. Official Doubtful/Out status override returns explicit zero output from an unfitted candidate without requiring exposure.
- **Final fitted fallbacks:** none (`fg2`, `fg3`, `ft` attempts and conversions all `fitted_poisson_hgb` / `fitted_weighted_log_loss_hgb`).

### Hyperparameter tuning (folds 5 and 6 only)

| Combo | max_leaf_nodes | min_samples_leaf | Attempt pooled Poisson log score | Conversion pooled Binomial log score |
| ---: | ---: | ---: | ---: | ---: |
| **0 (selected)** | **15** | **40** | **-1.862435** | **-1.257400** |
| 1 | 31 | 40 | -1.867370 | -1.261261 |
| 2 | 15 | 80 | -1.862481 | -1.257483 |
| 3 | 31 | 80 | -1.864771 | -1.261259 |

### Dispersion and role shrinkage (held-out folds 5+6 only; 20,184 validation cases)

Grids: Gamma shape `{2,5,10,25,100,∞}`; Beta concentration `{20,50,100,∞}`; `∞` is Poisson/Binomial. Role groups require ESS ≥100 and log-score gain ≥0.005 nats over pooled; sparse shot stats (ESS <100) shrink to cross-stat pooled shape. All three shot stats were non-sparse. Underdispersion rule: weighted Pearson ≤1.0 or tie prefers Poisson/Binomial.

| Head | ESS | Pearson dispersion | Pooled selected | Pooled held-out score (best grid values) | Role overrides (ESS, gain -> final) |
| --- | ---: | ---: | ---: | --- | --- |
| count fg2 | 6,728 | 1.0921 | Gamma 25 | -2.002432 (`25`; `inf` -2.007592, `100` -2.004174, `10` -2.016240, `5` -2.054528, `2` -2.176279) | starter: retained 25; unknown_zero_history ESS 177.47, gain +0.014844 -> 10 |
| count fg3 | 6,728 | 1.0526 | Poisson (∞) | -1.715412 (`inf` best/tie; `100` -1.717292, `25` -1.725703, `10` -1.748649, `5` -1.791749, `2` -1.912505) | starter: retained ∞; unknown_zero_history ESS 177.47, gain +0.018439 -> 10 |
| count ft | 6,728 | 2.0792 | Gamma 2 | -1.725981 (`2`; `5` -1.755750, `10` -1.789469, `25` -1.825871, `100` -1.853081, `inf` -1.864301) | starter: retained 2; unknown_zero_history gain 0 -> retained 2 |
| conversion fg2 | 5,817 | 1.0164 | Binomial (∞) | -1.379605 (`inf`; `100` -1.380209, `50` -1.382142, `20` -1.392577) | starter: retained ∞; unknown_zero_history selected 100, gain +0.001031 <0.005 -> shrunk to pooled ∞ |
| conversion fg3 | 5,362 | 0.9874 | Binomial (∞) | -1.252285 (`inf`; `100` -1.252909, `50` -1.254359, `20` -1.261945; underdispersed_prefer_binomial) | starter/unknown: retained ∞ |
| conversion ft | 3,770 | 1.0847 | Beta 50 | -1.074367 (`50` best; `20` -1.076738, `inf` -1.076118, `100` -1.074776) | starter: retained 50; unknown_zero_history selected 20, gain +0.001378 <0.005 -> shrunk to pooled 50 |

Global cross-stat fallbacks recorded: shape 25.0, concentration 100.0 (not used because no stat was sparse). Final configured dispersion: count `fg2: 25` (starter 25, unknown 10), `fg3: ∞` (starter ∞, unknown 10), `ft: 2`; conversion `fg2: ∞`, `fg3: ∞`, `ft: 50`. Selected shape/concentration values are encoded as `"inf"` in tuning/artifact JSON and decoded by `ShootingHeads`.

## Artifacts, fixture outputs and hashes

### Fitted artifact — `artifacts/part2_task5_shooting/training_split/`

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `artifact_manifest.json` | 1,051 | `19976735858f7dcc5b9fb75b298a4e4780a480536f710e389529c253df4991cd` |
| `payload.json` | 15,376 | `9f4f2b13373268ebe57fbc819a3cdafa5c5414e3401c7eb45175ec2d1224cb25` |
| `models.pkl` | 3,929,055 | `cec9edb30713f5a636d1f74e2a80d10af6cedf8bf5299ebe66b889e387cdb3fd` |

- Saved through `ml_replay.save_artifact` plus hashed `models.pkl`, with manifest patched to include `models.pkl` digest and `manifestSha256 = 030e9170c53829f1eadbcfb7d0a6088b387907025b59cbce3012aca0906851cd`; verified with `ml_replay.load_artifact` and `ShootingHeads.load` (manifest hash, file digests, estimator load all pass).
- Payload/artifact identifiers: `candidateId=boosted_shooting_heads`, `candidateVersion=part2-task5-shooting-1`, `shootingVersion=part2-task5-shooting-1`, `artifactVersion=part2-task5-shooting-artifact-1`, `trainingCutoff=2026-04-12`, `scoringVersion=37f110a6426b573b`, 283 feature columns. Compact: no raw draw arrays persisted.

### Reports — `artifacts/part2_task5_shooting/reports/`

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `tuning_summary_primary.json` | 42,195 | `20f4958dbfbea4f5b03a8321eb9d2036994f169b930bc638cd3e275620f4bf6f` |
| `fit_summary_primary.json` | 3,478 | `950053428c83025fe78ac8bc7be9b47a4b5aeb5c362e84b3c855fe59d5349578` |
| `evaluation_primary.json` | 184,207 | `ec8a0359602a56b50eb07f1a42208ed808acd8d3dccc29ce80b141ee7d3386c0` |

Also retained compact CLI stdout/progress logs: `tuning_stdout_primary.json`, `fit_stdout_primary.json`, `evaluation_stdout_primary.json`, `tuning_progress_primary.log`; stderr logs are empty. All JSON files parse strictly with `allow_nan=False`/rejecting nonstandard constants.

### Fixture output — `fantasy_projections/fixtures/part2_task5/`

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `shooting_fixture_output.json` | 81,480 | `9a6381c03b85a774b66373f7a123bcf11911918506724c50697f2ca62dd811a5` |
| `shooting_fixture_summary.json` | 973 | `1f9511e4f566df676f8f57436ce3dd216bc14e686dcba6dca2c7db54ba92be0a` |
| `README.md` | — | `af3da439fba101f1c5619e52b156462679bfe34bf460a9e2774f6c804ba79e11` |
| `SHA256SUMS` | — | `588eaf60906c13690dc346ba1fd90ae1a104eab3748075b1307de3864d2fc347` |

- Case `2027-01-13T12:00:00+00:00|2027-01-14|900003|0022700103`, 320 draws, seed `4522045908389352833`, primary scoring `37f110a6426b573b`.
- `scenarioIds` align 1:1 with the shared exposure fixture; canonical scenario-id hash `fcc4c667e5017db89fa9c5358171f552c0615322612206a51772436d5750d9af`; output canonical hash `d70a0c14c92e9f86ca442279a53ce83c5b671692eb59f225e4e4ce8a4c3932fd`. Re-running the fixture CLI produced byte-identical JSON (`cmp` exit 0; both SHA-256 `9a6381...`).
- Output contains all 16 `model.COUNTS` fields; shooting fields are coherent (all 320 draws nonnegative integers, `fga >= fg3a`, `fgm >= fg3m`, `fg3m <= fg3a`, `fgm <= fga`, `ftm <= fta`, exact `pts` identities); non-shooting fields are explicit zeros documented in `provenance.nonShootingFieldsNote`/`coverage.nonShootingFields`. `minutesDraws` equals shared exposure `gameMinutes` (range 16–45; 12 draws >40; 63 OT draws; regulation values `{16,22,28,34,40}`, OT `{0,5}`).
- Fixture summary: coverage `usable`, no fallbacks; `minutesEqualsExposureGameMinutes=true`; primary `scoreDraws` recomputed from box fields match shared `model.score` for all 320 draws (max difference 0.0).
- Validation: shared `validate_exposure_fixture` passes; shared `validate_component_output` passes on the component projection (`shared-component-1`, 16 fields, 320 scenario IDs, matching identity/seed); shared `validate_candidate_output` passes with `allow_rescore=False`; static import/lazy-import and official status-override tests pass. CLI `validate-exposure` (`valid=true`, 320 draws) and CLI `validate-component` on the component projection (`valid=true`, 16 canonical fields, 320 scenario IDs) passed.

## Exact commands and results

Environment for all compute: `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2`, pinned interpreter `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python`, working directory the track copy root. Shared full dataset path is read-only:

```text
/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-p2-shared-20261220-073300/dataset/full_prepared
```

### 1. Tuning (`shooting-tune`, folds 5 6)

```bash
PYTHONPATH=. /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python -m fantasy_projections \
  ml shooting-tune --input /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-p2-shared-20261220-073300/dataset/full_prepared \
  --folds 5 6 --scoring primary \
  --output artifacts/part2_task5_shooting/reports/tuning_summary_primary.json
```

Result: started `2026-12-20T13:41:12Z`, finished `2026-12-20T13:49:17Z` (~8m05s), exit 0. Selected attempt combo 0 (`max_leaf_nodes=15`, `min_samples_leaf=40`) pooled Poisson log score `-1.862434882063548`; selected conversion combo 0 pooled Binomial log score `-1.2574003332531185`; `reservedDiagnosticUsedForTuning=false`.

### 2. Final fit (`shooting-fit`)

```bash
PYTHONPATH=. /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python -m fantasy_projections \
  ml shooting-fit --input /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-p2-shared-20261220-073300/dataset/full_prepared \
  --artifact artifacts/part2_task5_shooting/training_split \
  --tuning artifacts/part2_task5_shooting/reports/tuning_summary_primary.json \
  --scoring primary --output artifacts/part2_task5_shooting/reports/fit_summary_primary.json
```

Result: started `2026-12-20T13:50:15Z`, finished `2026-12-20T13:51:39Z` (~1m24s), exit 0. `manifestSha256=030e9170c53829f1eadbcfb7d0a6088b387907025b59cbce3012aca0906851cd`; all six heads fitted (no fallback); `modelsBytes=3929055`.

### 3. Evaluation (`shooting-evaluate`, development + reserved_diagnostic)

```bash
PYTHONPATH=. /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python -m fantasy_projections \
  ml shooting-evaluate --input /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-p2-shared-20261220-073300/dataset/full_prepared \
  --artifact artifacts/part2_task5_shooting/training_split \
  --splits development reserved_diagnostic --bootstrap-replicates 1000 --scoring primary \
  --output artifacts/part2_task5_shooting/reports/evaluation_primary.json
```

Result: started `2026-12-20T13:52:33Z`, finished `2026-12-20T13:53:11Z` (~38s), exit 0. Development eligible observations 20,184; reserved diagnostic 5,121; bootstrap seed `20261220`, 1,000 replicates (development 7 week blocks / 40 date blocks; reserved 3 week blocks / 13 date blocks).

### 4. Fixture (`shooting-fixture`)

```bash
PYTHONPATH=. /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python -m fantasy_projections \
  ml shooting-fixture --input fantasy_projections/fixtures/part2_task1/datasets/fixture_primary \
  --artifact artifacts/part2_task5_shooting/training_split \
  --case-id '2027-01-13T12:00:00+00:00|2027-01-14|900003|0022700103' \
  --exposure fantasy_projections/fixtures/part2_task1/exposure_fixture.json \
  --scoring primary \
  --output fantasy_projections/fixtures/part2_task5/shooting_fixture_output.json \
  --summary-output fantasy_projections/fixtures/part2_task5/shooting_fixture_summary.json
```

Result: `2026-12-20T13:57:09Z`, exit 0; 320 scenarios, 320 draws, `minutesEqualsExposureGameMinutes=true`, shared exposure/component/candidate validators passed. Repeated generation to a temporary path was byte-identical (excluding the output-path field in the summary).

### 5. Tests and compilation

```bash
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python -m unittest fantasy_projections.test_ml_shooting -v
# Ran 20 tests in 3.776s — OK
```

```bash
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python -m unittest \
  fantasy_projections.test_projections fantasy_projections.test_form fantasy_projections.test_replay_origin \
  fantasy_projections.test_thresholds fantasy_projections.test_advanced_stats fantasy_projections.test_lead_calibration \
  fantasy_projections.test_form_replay fantasy_projections.test_ml_features fantasy_projections.test_ml_replay \
  fantasy_projections.test_ml_shooting
# Ran 344 tests in 19.466s — OK
```

324 prior baseline tests (284 earlier baseline + 40 Part II task 1 tests) + 20 new shooting tests = 344 total, all OK.

```bash
/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python -m py_compile \
  fantasy_projections/ml_shooting.py fantasy_projections/test_ml_shooting.py \
  fantasy_projections/__main__.py fantasy_projections/ml_replay.py
# exit 0 (PY_COMPILE_OK)
```

JSON validation: all artifact/report/fixture JSON files parsed with nonstandard constants rejected; fixture `SHA256SUMS` verified (`README.md`, `shooting_fixture_output.json`, `shooting_fixture_summary.json` all OK). Independent artifact load verified manifest/file hashes and decoded `"inf"` dispersion values. Track DB SHA-256 rechecked unchanged (`773fa1f4f08cc8210842f5dff3a146994655d67ce6ea27f05dbd2e26f06bcfde`).

## Head-level evaluation results and baseline comparisons

Protocol: candidate predicts per-minute rates and conversion probabilities from pregame features only; conditional realized minutes/attempts are used only for scoring/baselines on matched played positive-exposure cases. Metrics are case-weighted held-out log scores (higher/better; less negative), weighted count bias/MAE (`predicted - actual`), conversion probability bias (attempt-weighted and case-weighted), and Pearson dispersion. Baselines: `full_game_ew`, `full_game_recent_l8`, `quarter_q4_usage` (EW rates scaled by shrunk Q4 FGA/min ratio for counts, EW conversion because the frozen schema has no per-shot quarter conversion columns), `pooled_prior`. Combined coherent box-score performance is not measured here (task 7).

### Development split (2026-10-20..2026-11-30; 20,184 observations; 6,728 outcomes)

**Count heads** (weighted mean log score; candidate bias/MAE are weighted attempts):

| Shot | Cand Poisson | EW Poisson | Recent L8 Poisson | Q4 Poisson | Pooled prior Poisson | Cand Gamma | EW Gamma | Recent L8 Gamma | Q4 Gamma | Pooled Gamma | Cand bias | Cand MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fg2 | -2.057453 | -1.997340 | -2.010009 | -2.200623 | -2.363242 | -2.042568 | -1.995965 | -2.006012 | -2.148801 | -2.293524 | +0.7477 | 1.8263 |
| fg3 | -1.716208 | -1.739221 | -1.747758 | -1.846500 | -2.153390 | -1.715833 | -1.738907 | -1.747444 | -1.846186 | -2.153077 | +0.0174 | 1.2745 |
| ft | -1.866801 | -1.877232 | -1.912108 | -1.996757 | -2.104851 | -1.726859 | -1.732540 | -1.749831 | -1.772438 | -1.828948 | +0.0707 | 1.5429 |
| Pooled | -1.880154 | -1.871264 | -1.889959 | -2.014627 | -2.207161 | -1.828420 | -1.822470 | -1.834429 | -1.922475 | -2.091850 | +0.2786 | 1.5479 |

**Conversion heads** (weighted mean log score; candidate bias in probability units):

| Shot | Cand Binomial | EW Binomial | Recent L8 Binomial | Q4 Binomial | Pooled prior Binomial | Cand Beta-Bin | EW Beta-Bin | Recent L8 Beta-Bin | Q4 Beta-Bin | Pooled Beta-Bin | Cand bias (attempt-wt) | Cand bias (case-wt) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fg2 | -1.379814 | -1.389444 | -1.404063 | -1.389444 | -1.392359 | -1.379814 | -1.389444 | -1.404063 | -1.389444 | -1.392359 | +0.0170 | +0.0227 |
| fg3 | -1.252627 | -1.265442 | -1.278831 | -1.265442 | -1.249320 | -1.252627 | -1.265442 | -1.278831 | -1.265442 | -1.249320 | +0.0101 | +0.0290 |
| ft | -1.078748 | -1.080909 | -1.097811 | -1.080909 | -1.121627 | -1.076846 | -1.078910 | -1.094412 | -1.078910 | -1.116144 | +0.0131 | +0.0183 |
| Pooled | -1.258268 | -1.267157 | -1.281910 | -1.267157 | -1.272777 | -1.257788 | -1.266652 | -1.281053 | -1.266652 | -1.271394 | +0.0138 | +0.0239 |

### Reserved diagnostic split (2026-12-01..2026-12-15; 5,121 observations; 1,707 outcomes)

**Count heads:**

| Shot | Cand Poisson | EW Poisson | Recent L8 Poisson | Q4 Poisson | Pooled prior Poisson | Cand Gamma | EW Gamma | Recent L8 Gamma | Q4 Gamma | Pooled Gamma | Cand bias | Cand MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fg2 | -2.004212 | -1.972411 | -1.979207 | -2.158363 | -2.399305 | -2.002265 | -1.977301 | -1.983210 | -2.122931 | -2.319774 | +0.4394 | 1.6885 |
| fg3 | -1.697101 | -1.738088 | -1.750256 | -1.860150 | -2.192148 | -1.697057 | -1.738038 | -1.750206 | -1.860100 | -2.192098 | +0.0876 | 1.2897 |
| ft | -1.905630 | -1.916062 | -1.954705 | -2.029836 | -2.145244 | -1.760868 | -1.768459 | -1.791047 | -1.808344 | -1.862561 | -0.0382 | 1.5601 |
| Pooled | -1.868981 | -1.875520 | -1.894722 | -2.016116 | -2.245566 | -1.820063 | -1.827933 | -1.841488 | -1.930458 | -2.124811 | +0.1629 | 1.5128 |

**Conversion heads:**

| Shot | Cand Binomial | EW Binomial | Recent L8 Binomial | Q4 Binomial | Pooled prior Binomial | Cand Beta-Bin | EW Beta-Bin | Recent L8 Beta-Bin | Q4 Beta-Bin | Pooled Beta-Bin | Cand bias (attempt-wt) | Cand bias (case-wt) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fg2 | -1.410692 | -1.414549 | -1.437499 | -1.414549 | -1.418032 | -1.410692 | -1.414549 | -1.437499 | -1.414549 | -1.418032 | +0.0153 | +0.0317 |
| fg3 | -1.261248 | -1.270934 | -1.291347 | -1.270934 | -1.261426 | -1.261248 | -1.270934 | -1.291347 | -1.270934 | -1.261426 | +0.0037 | +0.0284 |
| ft | -1.038577 | -1.044225 | -1.066365 | -1.044225 | -1.116415 | -1.037811 | -1.042997 | -1.063608 | -1.042997 | -1.108253 | +0.0010 | -0.0030 |
| Pooled | -1.262457 | -1.268825 | -1.290674 | -1.268825 | -1.285409 | -1.262260 | -1.268509 | -1.289965 | -1.268509 | -1.283310 | +0.0083 | +0.0216 |

### Paired candidate-minus-baseline differences (week-block bootstrap, 1,000 replicates, 95% CI; positive = candidate better)

**vs `full_game_ew`:**

| Split / scope | Count Poisson Δ [95% CI] | Count Gamma Δ [95% CI] | Conversion Binomial Δ [95% CI] | Conversion Beta-Bin Δ [95% CI] |
| --- | --- | --- | --- | --- |
| dev fg2 | -0.060113 [-0.080771, -0.035644] | -0.046604 [-0.062065, -0.028032] | +0.009631 [+0.006255, +0.013695] | +0.009631 [+0.006255, +0.013695] |
| dev fg3 | +0.023012 [+0.013205, +0.033571] | +0.023074 [+0.013342, +0.033580] | +0.012814 [+0.006194, +0.018810] | +0.012814 [+0.006194, +0.018810] |
| dev ft | +0.010431 [-0.000217, +0.021289] | +0.005680 [+0.000726, +0.010601] | +0.002161 [-0.002814, +0.007421] | +0.002064 [-0.002382, +0.006692] |
| dev pooled | -0.008890 [-0.019500, +0.003159] | -0.005950 [-0.014305, +0.003999] | +0.008889 [+0.005242, +0.012361] | +0.008865 [+0.005308, +0.012215] |
| reserved fg2 | -0.031801 [-0.040266, -0.023612] | -0.024964 [-0.031826, -0.017451] | +0.003858 [-0.018914, +0.028900] | +0.003858 [-0.018914, +0.028900] |
| reserved fg3 | +0.040987 [+0.040396, +0.043540] | +0.040981 [+0.040379, +0.043533] | +0.009687 [+0.003086, +0.018132] | +0.009687 [+0.003086, +0.018132] |
| reserved ft | +0.010432 [+0.006317, +0.014729] | +0.007591 [+0.003140, +0.008689] | +0.005647 [-0.028867, +0.027311] | +0.005186 [-0.027363, +0.025584] |
| reserved pooled | +0.006539 [+0.003274, +0.010555] | +0.007869 [+0.004949, +0.010465] | +0.006367 [-0.003322, +0.014914] | +0.006249 [-0.003329, +0.014469] |

Other baselines (full point differences and both week/date-block CIs, including Gamma/Beta, are in `evaluation_primary.json`):

- **vs `full_game_recent_l8`:** pooled count Poisson Δ dev `+0.009804` (CI `-0.000006..+0.020930`), reserved `+0.025742` (`+0.014801..+0.029061`); pooled conversion Binomial Δ dev `+0.023642` (`+0.017425..+0.029511`), reserved `+0.028217` (`+0.014827..+0.040972`). Per shot, fg3 and ft counts and all conversions are positive on both splits; fg2 count is negative on both (`-0.047444` dev, `-0.025005` reserved, both CIs <0), consistent with the fg2 count weakness above.
- **vs `quarter_q4_usage`:** all count and conversion point differences are positive on both splits; pooled count Poisson Δ dev `+0.134473` (`+0.123196..+0.150579`), reserved `+0.147136` (`+0.140262..+0.153318`); pooled conversion Binomial Δ dev `+0.008889` (`+0.005242..+0.012361`), reserved `+0.006367` (`-0.003322..+0.014914`).
- **vs `pooled_prior`:** all count differences are strongly positive on both splits (pooled Poisson Δ dev `+0.327007`, reserved `+0.376585`). Conversion is positive for fg2/ft and pooled on both splits; fg3 conversion is slightly negative in dev (`-0.003307`, CI `-0.005435..-0.001095`) and essentially tied in reserved (`+0.000178`, CI `-0.006118..+0.004920`).

**Directional summary:** conversion heads improve over full-game EW, recent L8, quarter Q4, and pooled prior on all pooled development metrics (development pooled conversion is significantly better than EW and recent L8), and improve over full-game EW on every per-shot conversion point estimate; count heads improve over EW and recent L8 for fg3 and ft and strongly over quarter/pooled prior, but fg2 count is materially worse than full-game EW (overprediction bias +0.75 dev / +0.44 reserved). Pooled count vs `full_game_ew` is slightly worse in development (`-0.0089`, CI includes zero) and slightly better in reserved_diagnostic (`+0.0065`, CI excludes zero). These are head-level conditional diagnostics only; the combined box-score model and promotion decision belong to task 7/8.

## Audit evidence

All audit requirements from the frozen predeclaration are exercised by `fantasy_projections/test_ml_shooting.py` (20/20 passing); full-suite run and independent fixture/artifact checks also passed.

| Audit requirement | Evidence / test |
| --- | --- |
| Zero attempts retained; zero exposure excluded; invalid rows counted | `ObservationExtractionAuditTest.test_zero_attempts_retained_zero_exposure_and_invalid_rows_counted`; full training diagnostics retain 9,858 / 15,717 / 35,145 zero-attempt rows (weighted 3,286 / 5,239 / 11,715) while `zeroExposure=0`; dev/reserved zero-attempt counts and weights recorded. |
| Zero exposure prediction/head skip | `test_zero_exposure_heads_skip_and_simulation_is_zero_line`; zero-exposure prediction/simulation yields explicit zero lines and no division by zero; shared exposure validator still requires positive `gameMinutes`. |
| All-zero / all-one conversions; all-zero attempt target; thin samples | `HeadFittingAuditTest.test_attempt_head_poisson_model_and_fallbacks`, `test_conversion_head_rows_one_class_thin_and_beta_prior_fallback`, `test_attempt_head_exposure_offset_and_minute_scaling_diagnostics`; explicit fallback reasons/metadata for thin observations, weighted attempts <10, all-zero/all-one labels, and whole-zero attempt targets. |
| Attempt/conversion weighting and exposure offset | Attempt target `attempts/actual_minutes`, `sample_weight=minutes*caseWeight`; conversion two-row makes/misses weights; zero-attempt rows skipped; tests assert fitted model predictions and aggregates match hand-computed values. |
| Different minute exposures with similar per-minute rates | `test_attempt_head_exposure_offset_and_minute_scaling_diagnostics`, `test_simulate_draws_thousands_reproducible_identities_and_scaling` (20 vs 40 min constant exposure, 4096 draws, `fga` mean ratio ~2.0 within tolerance and expected rate×minutes), `test_candidate_prediction_scales_with_sampled_exposure` (3000 draws, 20 vs 40 min; rates/probabilities identical; `fga`/`fgm`/`pts` scaling ~2.0; expected attempts = rate×minutes, no extra pace adjustment). |
| Very small sample / sparse role or stat change | `DispersionAuditTest.test_tune_gamma_sparse_roles_sparse_stat_and_role_change`, `test_tune_beta_sparse_roles_sparse_stat_and_role_change`, `test_tuning_protocol_uses_only_development_folds_and_final_fit`; full-data role ESS 177.47 for `unknown_zero_history`, gains used to retain/shrink; sparse-stat cross-stat shrinkage tested separately. |
| Known cap and overtime exposure preservation | Fixture output: 320 draws, `minutesDraws` equals exposure `gameMinutes`, range 16–45, 12 draws >40, 63 OT draws, regulation `{16,22,28,34,40}` + OT `{0,5}` exactly; `test_candidate_fixture_output_contracts_override_and_rescore` asserts cap/OT counts and `regulation + overtime == minutes`. |
| Impossible makes > attempts rejected/flagged | `ObservationExtractionAuditTest.test_impossible_source_box_scores_rejected_and_flagged`; `validate_source_box_score` rejects negative/non-integer fields, `fg3m>fg3a`, `fgm>fga`, `fg3m>fgm`, derived `fg2` negative, `makes>attempts`, points identity mismatch with `ValueError("invalid_box_score: ...")`; full/reserved diagnostics show `invalidBoxScore=0` with examples list. |
| Fractional scoring and bonus thresholds | `test_scoring_fractional_and_bonus_thresholds`: primary scores 21.85, 25.50, 36.25 and 3-point line exactly 2.0; strict `>=` events `bonus_pt_40p` at 40 (not 39) and `bonus_pt_50p` at 50; alternate scoring exact match; fixture `scoreDraws` match shared `model.score` for all 320 draws (max diff 0.0). |
| Reproducible nonnegative integer outcomes and point identities over thousands of draws | `test_simulate_draws_thousands_reproducible_identities_and_scaling`: 4096 draws × two exposures; repeated run canonical hash equal; seed change hash differs; all box counts nonnegative integers; all shooting inequalities (`fga>=fg3a`, `fgm>=fg3m`, `fg3m<=fg3a`, `fgm<=fga`, `ftm<=fta`), exact `pts = 2*fg2m + 3*fg3m + ftm`; near-0/1 probabilities and finite/infinite dispersion stable. Fixture 320 draws revalidated independently. |
| Realized exposure affects training/diagnostics only; predictions use sampled exposure | `test_candidate_fixture_output_contracts_override_and_rescore` injects noisy actual outcome/actual minutes into case and asserts output hash unchanged; missing/mismatched exposure raises; `test_candidate_prediction_scales_with_sampled_exposure`; evaluation records `protocol` and uses conditional realized exposure only for grading; attempt/conversion `predict_rates` only uses feature matrix/roles. |
| Doubtful/Out official override zero lines | `test_candidate_fixture_output_contracts_override_and_rescore`: official `out` fixture case and synthetic `doubtful` case return `forecastBasis="official_status_zero"`, `overrideApplied=true`, zero minutes/scores/all 16 counts, valid candidate contract, even with unfitted candidate and no exposure. |
| Deterministic fixture output and shared contract validators | `test_fixture_generation_determinism_and_cli_lazy_integration`, `generate_fixture_output` runs `validate_exposure_fixture`, `validate_component_output`, and `validate_candidate_output`; fixture CLI rerun byte-identical; external `ml validate-exposure` and `ml validate-component` (component projection) passed; artifact load/hash verification passed. |
| Lazy/experimental integration and default isolation | `test_fixture_generation_determinism_and_cli_lazy_integration` asserts `__main__.py` has no top-level `from . import ml_replay`/`ml_shooting`, lazy `shooting-*` hook exists inside `ml_replay`, and fresh import of default `model/form/replay_origin` does not load `ml_replay`/`ml_shooting`; CLI `ml --help` lists all four commands; `test_run_replay_integration_with_shared_adapter` passes shared replay adapter with `rawStorage.mode="none_summary_only"`. |

## Integration handoff

- **New files to carry forward:** `fantasy_projections/ml_shooting.py` (standalone owned module; imports shared `ml_features`, `ml_replay`, `model`, `replay_origin`), `fantasy_projections/test_ml_shooting.py`.
- **Additive CLI patch:** in `fantasy_projections/__main__.py` add the four `shooting-tune`, `shooting-fit`, `shooting-evaluate`, `shooting-fixture` subparsers under `ml` (lines ~461–490), and in `fantasy_projections/ml_replay.py` `cli_command` add the 5-line lazy dispatch:

  ```python
  if isinstance(action, str) and action.startswith("shooting-"):
      # Experimental task 5 shooting commands are imported lazily here so
      # ordinary service/forecast paths never import optional ML modules.
      from . import ml_shooting
      return ml_shooting.cli_command(options)
  ```

  No other shared `ml_replay.py`/`ml_features.py` changes were made; no shared parent code was edited.
- **Candidate API:** `ShootingHeads` exposes `candidateId="boosted_shooting_heads"`, `candidateVersion="part2-task5-shooting-1"`, `shootingVersion="part2-task5-shooting-1"`, `outputKind="rescoreable_box"`, `fit`, `predict_rates`, `predict`, plus `simulate_shooting_draws`, `fit_final_candidate`, `tune_heads_on_folds`, `evaluate_shooting_candidate`, `generate_fixture_output`, artifact save/load helpers. It passes `ml_replay.validate_candidate_interface` and `run_replay` with shared metadata exposure.
- **Output contract for tasks 7/8:** candidate output includes full candidate fields, `boxScoreDraws` for all 16 `model.COUNTS` (shooting fields coherent; non-shooting fields explicit zeros with provenance note), aligned `scenarioIds`, `minutesDraws` equal to shared exposure `gameMinutes`, primary/alternate rescoring support, and `coverage`/`provenance`. Tasks 6/7 should compose real non-shooting heads/donor logic over these shooting outputs or reuse the fitted artifact `artifacts/part2_task5_shooting/training_split` and fixture `fantasy_projections/fixtures/part2_task5/`.
- **Parameters/dispersion to preserve:** artifact payload contains separate `attemptHgbParams`/`conversionHgbParams` (both combo 0 settings), gamma/beta maps with `"inf"` encoding, pooled rates/conversions, fallback metadata, training diagnostics and dispersion basis; `fit_final_candidate(..., tuning=...)` consumes the tuning JSON directly.
- **No default change:** candidate remains experimental/inactive; no model registry/default forecast/API/Lock-In/Sleeper/pruning/schema/DB changes.

## Blockers and remaining work

- **Task 5 completion:** no blockers. All required implementation, tests, tuning/fit/evaluation artifacts, deterministic fixture, validations, full-suite checks and cleanup completed.
- **Remaining for task 7/8 (not task 5 blockers):** compose shooting heads with non-shooting count/donor heads into the full coherent box-score model and evaluate combined fantasy outcomes under primary/alternate scoring; any promotion gate is owned by task 7/8. fg2 attempt count remains weaker than `full_game_ew` (notably overprediction and negative log-score deltas); fg3 conversion vs pooled prior is slightly negative in development. Reserved diagnostic is diagnostic only, not an untouched holdout.
- Temporary scratch under `/tmp/opencode/p2-t5-*` was removed at `2026-12-20T14:16:58Z`; a follow-up `find /tmp/opencode -maxdepth 2 -name 'p2-t5-*'` found 0 entries. Only durable track files/artifacts/fixture outputs and this report remain.
