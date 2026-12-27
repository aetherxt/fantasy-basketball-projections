# Part II task 5 predeclaration — boosted shooting volume and conversion heads

- **Frozen at (UTC):** `2026-12-20T11:02:14Z` (`20261220-110214`)
- **Status:** `FROZEN_BEFORE_REAL_CANDIDATE_TUNING_AND_EVALUATION`
- **Plan entry:** `plan/next-model-improvements.md` — Part II task 5 (lines 91–105)
- **Track copy:** `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-track-p2-t5-20261220-073300`
- **Frozen JSON:** `implementation/part-2-task-5-predeclaration-20261220-110214.json`

## Scope

Experimental owned module `fantasy_projections/ml_shooting.py` and tests, additive lazy CLI under `fantasy_projections/__main__.py` / `ml_replay.cli_command`, compact fitted head artifact and deterministic fixture output for tasks 7–8. Shooting heads only: per-minute two-point attempts (`fga2 = fga - fg3a`), three-point attempts (`fg3a`), and free-throw attempts (`fta`); conversion for `fg2` (`fgm - fg3m`), `fg3` (`fg3m`), `ft` (`ftm`). Non-shooting box fields are explicit zero placeholders only to satisfy the shared component contract; task 7 composes real non-shooting heads/donor logic. No default forecast/model/API/Lock-In/Sleeper/pruning/DB behavior changes; candidate remains experimental and inactive.

## Frozen data and split protocol

- Shared prepared dataset (read-only): `fantasy-projections-p2-shared-20261220-073300/dataset/full_prepared`; `featureVersion=pit-ml-features-1`, 283 ordered columns SHA-256 `f611dd0990e71aca77ea0bc86e6b3c210278b19075e5d95e17d3ab60972113ef`, primary `scoringVersion=37f110a6426b573b`, alternate `4effbd2a355f2e82`, case contract `part2-task1-shared-contract-1`, exposure `shared-exposure-1`, component `shared-component-1`, artifact `part2-task1-artifact-1`.
- Training split `2025-10-21..2026-04-12`; development `2026-10-20..2026-11-30`; reserved diagnostic `2026-12-01..2026-12-15` (diagnostic only, not an untouched holdout).
- Tuning uses shared rolling folds 5 and 6 only (held-out validation dates `2026-10-01..2026-10-28` and `2026-10-29..2026-11-30`; shared folds 1–6 remain available for reproducibility). Frozen parameters, hyperparameters, dispersion and role shrinkage are selected only on these held-out development predictions, never on reserved diagnostic outcomes.
- Case weights are the shared per-origin weights (`1/3`; sum 1 per outcome). Attempt heads use `sample_weight = actual_minutes * caseWeight` and target `attempts / actual_minutes`, excluding zero exposure and retaining zero attempts. Conversion heads use at most two rows per observation (class 1 weight `makes * caseWeight`, class 0 weight `(attempts - makes) * caseWeight`), skipping zero-weight rows and zero attempts.
- Training rows are verified played outcomes only with positive minutes, valid nonnegative integer box score, and `makes <= attempts`; non-played outcomes, zero-exposure rows, zero-weight rows, invalid source box scores and status-override cases are excluded and counted in diagnostics.

## Candidate and algorithm

- Module: `fantasy_projections/ml_shooting.py`; `candidateId=boosted_shooting_heads`; `candidateVersion=part2-task5-shooting-1`; `shootingVersion=part2-task5-shooting-1`; artifact payload version `part2-task5-shooting-artifact-1`, persisted through the shared `ml_replay.save_artifact`/`load_artifact` contract plus hashed `models.pkl` for fitted estimators.
- Attempt heads: `HistGradientBoostingRegressor(loss="poisson")` per shot type, initial task-2 settings `learning_rate=.05, max_iter=200, max_leaf_nodes=15, min_samples_leaf=40, l2_regularization=1.0, early_stopping=False, random_state=20261220`. Whole-zero target or thin eligible sample (<5 observations) falls back to a smoothed existing-rate feature (EW attempts/min, then EW rate36, then recent L8 rate36, pooled training feature rate, static positive prior) with explicit fallback metadata.
- Conversion heads: `HistGradientBoostingClassifier(loss="log_loss")` with the same initial settings. One class or thin eligible sample (<5 observations or <10 weighted attempts) falls back to the existing simulator pooled Beta prior (`alpha=[5.0, 3.5, 7.5]`, pseudo-total 10) updated with training weighted makes/attempts, with explicit fallback metadata.
- Hyperparameter grid: `max_leaf_nodes` 15/31 × `min_samples_leaf` 40/80 at `max_iter=200`, all other settings fixed. Attempt heads selected by held-out development count log score (Poisson log pmf, higher better); conversion heads selected by held-out development conversion Binomial log score (higher better).
- Dispersion and role shrinkage on held-out development predictions only:
  - Count Gamma shape grid `{2, 5, 10, 25, 100, ∞}` selected by held-out count log score conditional on realized development exposure (grading only); `∞` is Poisson. Underdispersion (weighted Pearson dispersion ≤ 1.0) or tie prefers Poisson rather than forcing excess dispersion.
  - Conversion Beta concentration grid `{20, 50, 100, ∞}` selected by held-out Beta–Binomial log score; `∞` is Binomial; underdispersion or tie prefers Binomial.
  - Role groups with effective sample size `< 100` or log-score gain over the pooled shape `< 0.005` nats per weighted case retain the pooled shape; sparse stats (ESS `< 100`) shrink to a cross-stat pooled shape.
- Prediction/simulation: multiply positive clipped per-minute rate by the supplied shared sampled exposure minutes (never actual target minutes, never regenerate minutes, never apply an extra pace shock). For each exposure and shot type draw optional `Gamma(κ, 1/κ)` mean-1 multiplier then Poisson attempts; draw `Beta(pκ, (1-p)κ)` conversion probability then Binomial makes given attempts. Infinite shape/concentration uses Poisson/Binomial directly. Positive finite parameter bounds and clipped probabilities stabilize values near 0/1. Deterministic streams are derived from the shared case seed, candidate version, shot type and stage so heads are independent. `pts = 2*fg2m + 3*fg3m + ftm`; attempts and conversion remain separate; all outcomes are nonnegative integers satisfying all identities.
- Exposure: consume shared exposure contract (`shared-exposure-1`) inputs via explicit metadata/provider, validate identity/draw count/seed/arrays/scenario IDs, emit aligned component/candidate outputs and `minutesDraws` equal to supplied `gameMinutes`. `changes` to realized target exposure affect training targets/diagnostics only; predictions consume sampled exposure only. Missing exposure is an explicit error (no invented minutes). Official Doubtful/Out override returns zero lines and stays outside the played-game simulator.

## Frozen baselines and metrics

- Baselines (formula-documented in the JSON): `full_game_ew` (EW full-game per-minute rates and EW conversion), `full_game_recent_l8` (recent L8 per-minute rates and L8 conversion), `quarter_q4_usage` (EW rates scaled by shrunk Q4 FGA/min usage ratio; EW conversion because the frozen schema has no per-shot quarter conversion columns), and `pooled_prior`.
- Primary head metrics on matched played cases with outcome weights: mean weighted count log score under Poisson and under selected Gamma–Poisson; mean weighted conversion log score under Binomial and selected Beta–Binomial; weighted count bias/MAE and conversion bias; Pearson underdispersion diagnostics. Conditional realized exposure is used only to grade head predictions, never as candidate input.
- Paired candidate-minus-baseline differences use shared paired week-block/date-block bootstrap (`seed=20261220`, 1,000 replicates). Head-level comparison only; combined coherent box-score performance and any promotion gate are owned by task 7/8.

## Required audit coverage

Zero attempts; zero exposure; all-zero/all-one conversions; all-zero attempt target; different minute exposures with similar per-minute rates; very small sample and sparse role change; known cap and overtime exposure preservation; impossible makes>attempts rejected/flagged; fractional scoring and bonus thresholds; reproducible deterministic nonnegative integer outcomes and point identities over thousands of draws; realized exposure changes training/diagnostics only; predictions use sampled exposure; deterministic fixture output under shared seed/exposure validated through shared component/candidate contract validators.

## Artifacts and handoff

- Fitted artifact path (track copy): `artifacts/part2_task5_shooting/training_split` (manifest, payload metadata, hashed model state) with compact tuning/evaluation summaries in `artifacts/part2_task5_shooting/reports/`.
- Deterministic fixture output path: `fantasy_projections/fixtures/part2_task5/` for shared exposure fixture case `2027-01-13T12:00:00+00:00|2027-01-14|900003|0022700103`, 320 draws, seed `4522045908389352833`.
- No shared parent files, main project, integration copy, other tracks, frozen baselines, plan or shared handoff files modified. No raw draw arrays persisted beyond compact fixture output and aggregate summaries; temporary replay scratch under `/tmp/opencode/p2-t5-*` cleaned at end.
