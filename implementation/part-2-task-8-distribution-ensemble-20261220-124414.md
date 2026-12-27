# Part II task 8 — learn and validate distribution ensemble weights

- **Report UTC timestamp:** `2026-12-20T12:44:14Z` (`20261220-124414`)
- **Plan entry:** [`plan/next-model-improvements.md#8-learn-and-validate-distribution-ensemble-weights`](../plan/next-model-improvements-legacy.md#8-learn-and-validate-distribution-ensemble-weights)
- **Track copy (verified on temporary isolated track):** `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-track-p2-t8-20261220-073300`
- **Status:** implementation, synthetic fixture/fixture-audit and synthetic pipeline evidence complete; **no real component distributions or future confirmation/holdout outcomes are available in this track**, so no real weights were fitted and the ensemble remains **experimental / not activated**. The released production-equivalent local model remains the default; production APIs, services, migrations and existing commands are unchanged.
- **Track DB:** `data/player-projections.sqlite3` — SHA-256 `773fa1f4f08cc8210842f5dff3a146994655d67ce6ea27f05dbd2e26f06bcfde` (unchanged, `2026-12-15` cutoff; never refreshed).
- **Frozen predeclaration:** `implementation/part-2-task-8-predeclaration-20261220-123516.json` — SHA-256 `97f5b31af1226dfee78d30b408fbfa1ff88f268cc808ff8267ddedcf7ee33ccc`; human-readable summary `implementation/part-2-task-8-predeclaration-20261220-123516.md`.
- **Frozen source input versions:** task 1 feature version `pit-ml-features-1`, replay version `part2-task1-ml-replay-1`, output contract `part2-task1-output-contract-1`, component contract `part2-task1-component-contract-1`, origin version `origin-evidence-1`, artifact contract `part2-task1-artifact-1`. Shared task 1 modules are unchanged (hashes below).

## Scope and implementation summary

Added `fantasy_projections/ml_ensemble.py` (4,917 lines, experimental module; SHA-256 `e22ddbaca790065e6d991fb357a07da9aacfa36ae8f1b13429425f1786d14278`) and `fantasy_projections/test_ml_ensemble.py` (1,228 lines, 14 tests; SHA-256 `a1f4dff87d29197cbae74de1ac368f0bf34d5eada8de4c3b68ca6afc4400f91f`), and added only additive experimental `ml ensemble-*` CLI commands to `fantasy_projections/__main__.py` (SHA-256 `a1a88420980436d1ad98739c14d3aeb021b63ae5031f0a2e71c45604fb3dc568`).

### Component bundle contract and validation

- `BUNDLE_VERSION = "part2-task8-component-bundle-1"`, `ENSEMBLE_INPUT_CONTRACT_VERSION = "part2-task8-ensemble-input-1"`.
- Accepts versioned component bundles for the unchanged released baseline, task 2 direct boosted score distribution, task 3 forest-weighted complete box lines, and task 7 boosted coherent box-score simulator (arbitrary component IDs are also supported). Each bundle carries `componentId`, `componentVersion`, optional `componentRole`, league/scoring configuration (`scoringVersion`, `scoringWeights`, `leagueId`), feature/origin/replay/output contract versions, `outOfFold: true`, `trainingCutoff`, optional `fold`/`evaluationSplit`, and `cases` containing canonical task 1 identity (`caseId`, `outcomeId`, `gameId`, `playerId`, `origin`, `targetDate`, `league`, `scoringVersion`, `caseWeight`), outcome (`actual`, played eligibility, official-zero override) and full predictive prediction output (score draws and/or coherent box-score draws, plus probabilities/status/coverage/provenance).
- Enforces canonical task 1 case/outcome ID recomputation, duplicate `caseId` rejection, identity/league/scoring consistency between bundle and records, strict scoring-version separation (never mixes different league scoring versions), chronological fold/date ordering, cutoff leakage rejection (`trainingCutoff <= trainEnd` and `< validationStart` for folds; fit cases strictly before development scale cases), and `outOfFold=true` on both bundle and records.
- `build_cohort` matches components on exact task 1 identity fields (task 1 scoring/version/origin identity), groups by scoring version/league, preserves full empirical predictive distributions in memory, and returns compact cohort summaries without raw draws. Both `common_matched` and `all_eligible` cohorts are evaluated under the documented fallback policy.
- Explicit fallback accounting distinguishes usable components, renormalized missing-component cases, `baseline_fallback`, explicit component fallbacks, exclusions and coverage/model weights.

### Optimizer and weight fitting

- Objective: mean CRPS `wᵀA − 0.5 wᵀB w` plus `λ‖w − w_equal‖²` over the simplex `w >= 0, sum(w) = 1`, with per-case/component `A_i = mean|X_i − y|` and `B_ij = mean|X_i − X_j|`.
- Pair expectations computed exactly from fixed empirical predictive draws using sorted 1-D prefix-sum expectations in bounded case batches (`ABAccumulator`; batch size 128). SciPy SLSQP constrained minimization with deterministic projected-simplex fallback (`slsqp` / `projected_simplex`), dense simplex-grid audit on small examples.
- `λ` scaled by the case-weighted development-block released-baseline CRPS over played cases with a usable unchanged baseline; chosen among `{0, 0.01, 0.05, 0.10} × scale` on earlier chronological folds 1–4 (2026-01-01..2026-04-30) via expanding cross-validation (validation folds 2–4, tie within 1e-6 relative picks smaller λ). Final global weights per `scoringVersion`/ensemble kind fit on all common usable cases in earlier folds 1–4 strictly before development.
- Learned weights compared against best single component selected on fit and equal weights; per-case/component/equal summaries also evaluated on evaluation blocks. Role/history/lead subgroup weights exist only as an explicit ablation with `>=50` distinct outcomes over `>=4` weeks in independent development cases and shrinkage to the global vector; smaller cohorts are descriptive only and never default.

### Samplers, fallback and weekly paths

- Score-only and rescoreable box-score ensembles are separate (`ENSEMBLE_KINDS`). For each draw, select component by fixed weights, then sample one coherent whole empirical draw: rescoreable ensemble samples whole coherent box lines and rescores under active scoring version, rejecting direct score-only components. Score-only combines component score draws and league-scored coherent component draws tagged with `scoringVersion`; direct score draws never expose synthetic box-score fields and rescoreable sampling excludes direct score-only arms.
- Missing component: predeclared renormalization over positive available weights or ordinary baseline fallback (`renormalize` default; `baseline_fallback` option), with effective weights, component usage, coverage and fallback status recorded; no component available yields explicit unavailable/excluded result.
- Weekly paths retain the independent played-game component-draw default. The persistence diagnostic draws the component once per path across games and reopens the weekly gate; outputs record `componentChoiceMethod` (`independent_played_game` default vs `persisted_once_per_path`) and never average medians or beat probabilities across different game sets. Weekly sampling records available games, excluded games, complete game-set scoring flag, fallback usage and per-game summaries.
- Official Doubtful/Out zero override, strict Lock-In rule (`FPTS > threshold`, ties do not beat), Sleeper scoring bonuses, refresh-on-request behavior and pruning-off defaults are preserved; no production code path is altered.

### Gate, bootstrap, subgroups and metadata

- Predeclared blocks: earlier selection folds 1–4 (2026-01-01..2026-04-30); development `2026-10-01..2026-11-30`; new confirmation `2026-12-16..2027-01-31`; untouched holdout `2027-02-01..2027-03-31` (confirmation/holdout are strictly after the saved `2026-12-15` database cutoff).
- Predeclared primary gate: development `>=500` distinct matched played outcomes over `>=8` NBA weeks; confirmation and untouched holdout each `>=200` outcomes over `>=4` weeks; paired mean CRPS improvement `>=1%` vs released baseline; strict-threshold Brier deterioration `<= +0.001` absolute averaged across frozen grid `[10.6, 16.5, 19.95, 22.35]` (task 1 frozen block through 2026-04-12, 26,649 outcomes, strict `>` rule); absolute 50%/80% coverage error no more than 2 percentage points worse than baseline either interval with widths reported; 2,000 paired week-block bootstrap replicates with frozen seed `20261220` and upper 95% CRPS-difference CI `< 0`; subgroup minima `>=50` outcomes over `>=4` weeks (smaller descriptive only); report counts, independent weeks and worst subgroup results. Secondary launch criteria include median MAE, pinball relative deterioration, per-threshold strict Brier, Lock-In odds Brier and mean calibration error. All metrics, including Lock-In odds, are launch criteria.
- `evaluate_block` evaluates both `common_matched` and `all_eligible` cohorts, computes per-component/equal/baseline/ensemble summaries, coverage widths, Lock-In odds, paired week-block bootstrap, subgroup reports with worst subgroup and worst claim-eligible subgroup, fallback accounting, primary/secondary checks and launch gate pass. `evaluate_activation_candidate` validates block dates against the predeclared spans, supports per-block frozen threshold grids (`blockThresholds`/`thresholdsByBlock`) and returns activation status:
  - synthetic/fixture/development-only evidence is always blocked (`experimental_blocked_non_real_evidence`), `activationAllowed=False`;
  - real development+confirmation without the predeclared untouched holdout reports `experimental_pending_untouched_holdout`, `untouchedHoldoutPending=True`;
  - only real evidence passing development, confirmation and predeclared untouched holdout on all cohorts yields `passed_real_confirmation_and_holdout_gate_candidate_only`; `defaultModelUnchanged=True` always.
- Compact versioned weight and calibration metadata (`WEIGHT_METADATA_VERSION = "part2-task8-ensemble-weights-1"`, `CALIBRATION_METADATA_VERSION = "part2-task8-calibration-1"`) persisted via a hash-manifested artifact directory (`payload.json` + `artifact_manifest.json`) using task 1's `save_artifact` contract. Stores weights, lambda selection, fit/A-B aggregates, calibration thresholds/per-block provenance, gate/bootstraps/subgroups and no raw predictive draws (`rawPredictiveDrawsRetained=false`); tampering and unsupported versions are rejected by `load_ensemble_metadata`.

## Synthetic evidence (explicitly NOT real validation evidence)

All results below are **synthetic code-path evidence only** (`evidenceKind = "synthetic_fixture"`, `synthetic=true`, `realEvidence=false`). They demonstrate optimizer, CV, gate and metadata mechanics on deterministic synthetic normal draws (seed `20261220`, 16 draws/component case, components `baseline`/`c2`/`c3`, score-only, 40 earlier-fold cases + 36 development + 16 confirmation + 12 untouched holdout synthetic cases, 2,000 bootstrap replicates, seed `20261220`). They are not evidence of model performance over real components and **cannot activate the ensemble**. No real task 2/3/7 out-of-fold distributions were available.

- Fixture audit artifact (`part-2-task-8-fixture-audit-20261220-123516.json`): `allPassed=true`, **13/13 checks passed**, `activationAllowed=false`, `defaultModelUnchanged=true`.
- Synthetic pipeline result (see `part-2-task-8-synthetic-evidence-20261220-123516.json`): learned weights `{baseline: 0.025401, c2: 0.415907, c3: 0.558691}`, selected `λ` multiplier `0.05` (`λ = 0.168840`, scale `3.376798`), training cases `40` over folds 1–4 (fit target dates `2026-01-01..2026-04-30`, `fitTrainingCutoffMax=2026-03-25`, `fitOutOfFoldOnly=true`). Training mean CRPS at learned weights `2.034277` vs equal weights `2.180025` (difference `-0.145748`) vs best single `c3` `2.100728`. Optimizer SLSQP success, 5 iterations, gradient norm `6.14e-06`. **Synthetic only — do not interpret as real improvement.**
- Synthetic gate outcome: `activationStatus = "experimental_blocked_non_real_evidence"`, `activationAllowed=false`, `defaultModelUnchanged=true`, `realConfirmationPending=true`. Both `common_matched` and `all_eligible` cohorts behave identically (no missing components; fallback 0, excluded 0).

| Synthetic block/cohort (both cohorts identical) | Scored outcomes / distinct outcomes / weeks | Mean CRPS relative improvement | Strict Brier deterioration | 50%/80% coverage error deterioration | 50%/80% width ensemble vs baseline | Bootstrap 95% CI (CRPS diff) | Worst subgroup (all descriptive-only) | Primary / Secondary / Launch |
| --- | --- | ---: | ---: | ---: | --- | --- | --- | --- |
| Development | 36 / 36 / 10 | +30.28% | -0.034017 | -0.2500 / -0.1778 | 5.553 vs 12.448; 10.575 vs 24.719 | [-1.363945, -0.659027] | roleBucket `role_unknown`, 36 outcomes, 10 weeks, diff -1.022448, claimEligible=false | fail (min outcomes 36<500) / pass / fail |
| Confirmation | 16 / 16 / 4 | +32.64% | -0.027448 | -0.3750 / -0.1875 | 5.544 vs 13.670; 11.387 vs 24.709 | [-1.952895, -0.367127] | roleBucket `role_unknown`, 16 outcomes, 4 weeks, diff -1.133397, claimEligible=false | fail (16<200) / pass / fail |
| Untouched holdout | 12 / 12 / 4 | +30.54% | -0.002848 | 0.0000 / -0.1667 | 5.311 vs 13.619; 10.743 vs 23.878 | [-1.584967, -0.662100] | roleBucket `role_unknown`, 12 outcomes, 4 weeks, diff -1.123533, claimEligible=false | fail (12<200) / fail (per-threshold Brier tolerance) / fail |

No worst claim-eligible subgroup exists in the synthetic cohort (all <50 outcomes); the real gate reports `worstClaimEligibleSubgroup` when sufficient real cohorts exist. Synthetic sample counts are intentionally below predeclared minima and synthetic strata are unlabelled, so failures here reflect synthetic fixture scale and non-real evidence status, not real model evidence.

## Audit checklist coverage

The fixture audit (`run_fixture_audit`, 13/13 passed; repeated in `test_ml_ensemble.py`) and unit tests cover:

| Required audit case | Evidence |
| --- | --- |
| Two discrete distributions with hand-computed mixture probabilities/CRPS | `test_hand_discrete_mixture_probabilities_and_crps`; audit `two_discrete_distributions_hand_mixture` (`expectedCrps=1.125`) |
| All weight on one model | `test_optimizer_all_on_one_equal_and_grid`; audit `all_weight_on_one_model` |
| Equal weights | same; audit `equal_weights_and_dense_simplex_grid` |
| No component available | `test_missing_component_policies_cohorts_and_evaluation`; audit `no_component_available` |
| Missing component renormalization and baseline fallback | same; audit `missing_component_renormalization_and_baseline_fallback` |
| Different league scoring versions and coherent box-line sampling; score-only exclusion/no synthetic box scores | `test_sampling_coherent_box_score_only_and_task1_validation`, `test_bundle_identity_duplicates_cutoff_and_scoring_version`; audit `different_league_scoring_versions_and_coherent_box_sampling` |
| Duplicated case IDs | same bundle test; audit `duplicated_case_ids_and_different_scoring_version_mix` |
| Fit cutoff leakage | same; audit `fit_cutoff_leakage` |
| Crossing quantile mixtures | `test_crossing_quantiles_fractional_ties_and_score_box_fields`; audit `crossing_quantile_mixtures` |
| Fractional threshold ties (strict `>`) | same; audit `fractional_threshold_ties_strict_greater` |
| Official zero and two-game weekly comparisons (independent vs persistence, different game sets) | `test_official_zero_override_and_two_game_weekly_paths`, `test_weekly_rescoreable_persistence_and_independent_accounting`; audit `official_zero_and_two_game_weekly_comparisons` |
| Optimizer vs dense simplex grid | `test_optimizer_all_on_one_equal_and_grid`; audit `equal_weights_and_dense_simplex_grid` |
| Versioned weight/calibration metadata without raw training draws | `test_metadata_save_load_tamper_and_compactness`; audit `versioned_weight_and_calibration_metadata`; metadata tamper/version/raw-draw checks |
| Default remains released model on synthetic or failed gate | `test_gate_logic_and_synthetic_vs_real_evidence_label`, `test_fit_weights_lambda_selection_comparisons_and_synthetic_gate`; audit `default_remains_released_model_on_synthetic_or_failed_gate` |

Additional tests cover bundle identity/cutoff/out-of-fold/scoring separation, block date validation, per-block threshold provenance, real evidence 320-draw minimum, activation pending/passed/failed paths, subgroup ablation shrinkage, additive CLI help and predeclare/fixture-audit/fit/validate commands, and weekly persistence accounting.

## Verification commands and observed results

All commands used the shared pinned environment `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python` from the track copy with thread limits `OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 JOBLIB_NUM_THREADS=2`.

1. **Targeted new tests (`14`):**
   ```bash
   python -m unittest -v fantasy_projections.test_ml_ensemble
   ```
   Result: `Ran 14 tests in 2.093s — OK`.

2. **Full explicit test suite (`338 = 324 baseline + 14 new`):**
   ```bash
   python -m unittest fantasy_projections.test_projections fantasy_projections.test_form \
     fantasy_projections.test_replay_origin fantasy_projections.test_thresholds \
     fantasy_projections.test_advanced_stats fantasy_projections.test_lead_calibration \
     fantasy_projections.test_form_replay fantasy_projections.test_ml_features \
     fantasy_projections.test_ml_replay fantasy_projections.test_ml_ensemble
   ```
   Result: `Ran 338 tests in 16.713s — OK` (exit 0).

3. **Compilation:**
   ```bash
   python -m py_compile fantasy_projections/ml_ensemble.py \
     fantasy_projections/test_ml_ensemble.py fantasy_projections/__main__.py \
     fantasy_projections/model.py fantasy_projections/calibration.py \
     fantasy_projections/replay_origin.py fantasy_projections/ml_features.py \
     fantasy_projections/ml_replay.py
   ```
   Result: `PY_COMPILE_OK`.

4. **Frozen predeclaration CLI (frozen before synthetic evidence generation):**
   ```bash
   python -m fantasy_projections ml ensemble-predeclare \
     --output implementation/part-2-task-8-predeclaration-20261220-123516.json
   ```
   Result: status `FROZEN_BEFORE_ANY_REAL_SELECTION_OR_HOLDOUT_INSPECTION`, `frozenAtUtc=2026-12-20T12:35:16Z`, `codeSha256=e22dd...`, JSON SHA-256 `97f5b31a...` (matches current `ml_ensemble.py`).

5. **Fixture audit CLI:**
   ```bash
   python -m fantasy_projections ml ensemble-fixture-audit \
     --output implementation/part-2-task-8-fixture-audit-20261220-123516.json
   ```
   Result: `synthetic=true`, `realEvidence=false`, `allPassed=true`, `13/13`, `activationAllowed=false`, `defaultModelUnchanged=true`; JSON+sidecar SHA-256 verified.

6. **Synthetic pipeline + compact metadata (2,000 bootstrap replicates, deterministic package):**
   ```bash
   python /tmp/opencode/p2-t8-generate-evidence.py 20261220-123516 2026-12-20T12:35:16Z
   # invokes ml_ensemble.run_package_pipeline with metadata_output .../synthetic-metadata-20261220-123516
   ```
   Result: status `experimental_blocked_non_real_evidence`, `activationAllowed=false`, metadata written and loaded; evidence JSON SHA-256 `28c1110738...`, manifest SHA-256 `37b29fdd...`; payload contains no `scoreDraws`/`boxScoreDraws`/`minutesDraws`/`scenarioIds`.

7. **Metadata validation CLI:**
   ```bash
   python -m fantasy_projections ml ensemble-validate-metadata \
     --artifact implementation/part-2-task-8-synthetic-metadata-20261220-123516
   ```
   Result: exit 0; `ensembleVersion=part2-task8-ensemble-1`, `weightMetadataVersion=part2-task8-ensemble-weights-1`, `calibrationMetadataVersion=part2-task8-calibration-1`, `activationStatus=experimental_blocked_non_real_evidence`, `activationAllowed=false`, `defaultModelUnchanged=true`, `rawPredictiveDrawsRetained=false`, manifest hash verified.

8. **JSON and SHA-256 validation:** all five JSON artifacts parsed; `sha256sum -c` passed for predeclaration, fixture audit, synthetic evidence, and CLI handoff patch sidecars. Raw draw keys absent from metadata payload/manifest.

9. **Database and scope safety:** track DB SHA-256 `773fa1f4f08cc8210842f5dff3a146994655d67ce6ea27f05dbd2e26f06bcfde` unchanged; track not refreshed; main project contains no `ml_ensemble.py`/`ml_replay.py` and was not modified; shared task 1 handoff files were read-only and unchanged (`ml_features.py` `55189f...`, `ml_replay.py` `c1209b...`, `test_ml_features.py` `c4d04c...`, `test_ml_replay.py` `26d150...`, fixture `641f7a...` all match shared handoff). No plan file was edited.

## Durable artifacts

All paths relative to the track root; sizes and SHA-256 of JSON/patch artifacts:

| Artifact | Bytes | SHA-256 |
| --- | ---: | --- |
| `implementation/part-2-task-8-predeclaration-20261220-123516.json` | 12,529 | `97f5b31af1226dfee78d30b408fbfa1ff88f268cc808ff8267ddedcf7ee33ccc` |
| `implementation/part-2-task-8-predeclaration-20261220-123516.json.sha256` | 116 | sidecar verifies above |
| `implementation/part-2-task-8-predeclaration-20261220-123516.md` | 8,424 | human-readable summary |
| `implementation/part-2-task-8-fixture-audit-20261220-123516.json` | 13,891 | `fb9ec4f84832becbeec7df2dec8f81856a02ec64a36fbd934676c2772d4447c8` |
| `implementation/part-2-task-8-fixture-audit-20261220-123516.json.sha256` | 115 | sidecar verifies above |
| `implementation/part-2-task-8-synthetic-evidence-20261220-123516.json` | 21,068 | `28c111073866c5e9ba9b53116acb1c03d6a9d4abee2059f457eb21f4632143b2` |
| `implementation/part-2-task-8-synthetic-evidence-20261220-123516.json.sha256` | 120 | sidecar verifies above |
| `implementation/part-2-task-8-synthetic-metadata-20261220-123516/payload.json` | 114,766 | `cafa5a10f5efaa397330ed9f757126ba984fe8d47981d9bcf55efa3d357415ff` |
| `implementation/part-2-task-8-synthetic-metadata-20261220-123516/artifact_manifest.json` | 929 | `06b97d03c6bac53e52e422b9484f23a1d3918e7135d0037bbca340c43b97cf7d` (manifestSha256 `37b29fdd9bbd881eadcd80fae9b0ed354bdafa4826b04468a1ef491fc11deae6`) |
| `implementation/part-2-task-8-main-cli-handoff-20261220-123516.patch` | 3,464 | `49f4a177744c1eb3dd83442c410d99ea17161907c70faed6fc4720f036e895a5` |
| `implementation/part-2-task-8-main-cli-handoff-20261220-123516.patch.sha256` | 119 | sidecar verifies above |

## Integration handoff

- **Files added:** `fantasy_projections/ml_ensemble.py`, `fantasy_projections/test_ml_ensemble.py`.
- **Files modified:** `fantasy_projections/__main__.py` only, additively (existing commands untouched). Exact unified diff vs shared task 1 `code/__main__.py` is saved in `implementation/part-2-task-8-main-cli-handoff-20261220-123516.patch` (60 lines): adds subparsers `ensemble-predeclare`, `ensemble-fixture-audit`, `ensemble-fit`, `ensemble-validate-metadata` under `ml`, and routes `ensemble-*` actions to `ml_ensemble.cli_command` while leaving non-ensemble `ml` actions on `ml_replay.cli_command`. The full diff adds only those parser blocks and the dispatch branch; no production command, API, service or migration changes.
- **Shared patches:** none required beyond the additive CLI dispatch above. `ml_features.py`, `ml_replay.py`, their tests, fixtures, scoring/model/calibration/service modules are reused read-only and unchanged. No new migrations or database schema changes.
- **Real component input contract for integration:** generate normalized component bundles from the unchanged baseline plus tasks 2, 3 and 7 chronological out-of-fold predictions with `BUNDLE_VERSION = "part2-task8-component-bundle-1"`: envelope keys include `componentId`, `componentVersion`, `componentRole` (optional), `scoringVersion`, `scoringWeights`, `leagueId`, `featureVersion`, `originVersion`, `replayVersion`, `outputContractVersion`, `outOfFold: true`, `trainingCutoff`, optional `fold`/`evaluationSplit`, `provenance`; each `cases` record carries task 1 `caseId`, `outcomeId`, `origin`, `targetDate`, `gameId`, `playerId`, `league`, `scoringVersion`, `actual`, played/zero-override flags, `caseWeight`, strata (`roleBucket`, `historyBucket`, `leadBucket`), `fold` where applicable, and prediction object with `outputKind` (`score_only` or `rescoreable_box`), `status`, `coverage`, full `scoreDraws` and/or coherent `boxLines`/`boxScoreDraws`, optional `trainingCutoff`, `sourceVersions`, provenance. Real evidence requires `evidenceKind: "real"` in the package and at least 320 draws per component case (`minDrawCount >= 320`); score-only bundles are excluded from rescoreable ensembling.
- **Execution package for `ensemble-fit`:** JSON object with `components` (list or id map of bundles), `scoringWeights`, `scoringVersion`, `leagueId`, `ensembleKind` (`score_only` or `rescoreable_box`), `baselineComponentId` (default `released_baseline`), `evidenceKind` (`"real"` for genuine replay), `earlierFoldNumbers: [1,2,3,4]`, `splits` (`development`, `confirmation`, `untouchedHoldout` -> split labels), optional `minDrawCount`, optional `blockThresholds`/`thresholdsByBlock` and `thresholdProvenanceByBlock` for frozen future-threshold grids.
- **Rerun steps after task 2/3/7 integration and fresh data arrival:**
  1. Build matched out-of-fold bundles for folds 1–4, development `2026-10-01..2026-11-30`, confirmation `2026-12-16..2027-01-31`, and holdout `2027-02-01..2027-03-31` using the shared task 1 replay/identity/scoring APIs and frozen splits; never use evaluation/future outcomes in fit or threshold selection.
  2. Freeze confirmation/holdout threshold grids per league from verified played outcomes strictly before each block start and record provenance.
  3. Run `python -m fantasy_projections ml ensemble-fit --input <package.json> --output <metadata-dir> --bootstrap-replicates 2000` (use `--kind rescoreable_box` for the coherent box ensemble; supply `--scoring` only if needed) and `python -m fantasy_projections ml ensemble-validate-metadata --artifact <metadata-dir>`.
  4. Require real development, untouched confirmation and predeclared untouched holdout gates to pass on both cohorts before any activation decision; until then leave experimental and keep released default. Re-run full suite plus integration replay checks after applying the additive `__main__.py` patch and any bundle-builder adapter.

## Blockers and remaining work

1. **No real matched out-of-fold component distributions from tasks 2, 3 and 7** are available in this isolated track (parallel tasks still running). Real ensemble weight training, component/equal comparison on genuine common usable cases, real subgroup claims and real confirmation/holdout validation remain open; synthetic evidence is explicitly non-validating and cannot activate.
2. **No fresh untouched confirmation/holdout outcomes**: saved database cutoff is `2026-12-15`; predeclared confirmation (`2026-12-16..2027-01-31`) and holdout (`2027-02-01..2027-03-31`) blocks are future/unobserved. Both require real final outcomes, >=200 distinct outcomes over >=4 weeks, and frozen per-block thresholds before opening.
3. **Integration adapter**: component output artifacts from tasks 2/3/7 must be converted into the normalized `part2-task8-component-bundle-1` bundle package (preserving full score/box draws and task 1 identity/scoring metadata) before the real pipeline can run; no real performance or activation claim is made.
4. **Activation pending**: `activationAllowed=false`, `activationStatus="experimental_blocked_non_real_evidence"`; plan task 8 not marked complete; default released model unchanged.
