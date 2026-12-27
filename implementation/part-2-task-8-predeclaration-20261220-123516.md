# Part II task 8 predeclaration — learn and validate distribution ensemble weights

- **Frozen UTC:** `2026-12-20T12:35:16Z` (`20261220-123516`)
- **Plan entry:** [`plan/next-model-improvements.md#8-learn-and-validate-distribution-ensemble-weights`](../plan/next-model-improvements-legacy.md#8-learn-and-validate-distribution-ensemble-weights)
- **Track copy:** `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-track-p2-t8-20261220-073300`
- **Status:** `FROZEN_BEFORE_ANY_REAL_SELECTION_OR_HOLDOUT_INSPECTION`
- **Scope:** experimental optimizer, samplers and validation gate only; the released production-equivalent local model remains the default and production APIs/services/migrations are unchanged.
- **Machine-readable predeclaration:** `implementation/part-2-task-8-predeclaration-20261220-123516.json` — SHA-256 `97f5b31af1226dfee78d30b408fbfa1ff88f268cc808ff8267ddedcf7ee33ccc` (12,529 bytes)
- **Predeclaration code hash (`fantasy_projections/ml_ensemble.py`):** SHA-256 `e22ddbaca790065e6d991fb357a07da9aacfa36ae8f1b13429425f1786d14278`
- **Shared contract inputs:** replay version `part2-task1-ml-replay-1`, feature version `pit-ml-features-1`, output contract `part2-task1-output-contract-1`, component contract `part2-task1-component-contract-1`, origin version `origin-evidence-1`; track DB SHA-256 `773fa1f4f08cc8210842f5dff3a146994655d67ce6ea27f05dbd2e26f06bcfde`, saved database cutoff `2026-12-15`.

## Components and input contract

Use only chronological out-of-fold predictions from tasks 2, 3 and 7 plus the unchanged released baseline, with task 1 scoring/version/origin identity. Input bundle version: `part2-task8-component-bundle-1`; ensemble input contract: `part2-task8-ensemble-input-1`.

- `released_baseline`: unchanged current released simulator / shared baseline reference; `rescoreable_box` preferred, matching-version `score_only` accepted for score-only comparison.
- `task2_direct_score`: direct boosted score distribution; `score_only` only, excluded from the rescoreable ensemble; never expose synthetic box scores.
- `task3_forest_box`: forest-weighted historical complete box lines; rescoreable.
- `task7_boosted_coherent`: boosted coherent box-score simulator (selected frozen arm); rescoreable.

Bundles must carry `outOfFold: true`, canonical task 1 `caseId`/`outcomeId` identity, outcome and prediction records, scoring configuration, full predictive draws (not quantile summaries), and a `trainingCutoff` strictly before the evaluated block (for rolling folds, `<= trainEnd` and `< validationStart`). Duplicated case IDs, mismatched identities, fit cutoff leakage and mixed scoring versions are rejected. Real evidence requires at least 320 draws per component case (bounded replay minimum); 1,000 draws are planned where tractable for final comparisons. Raw draws remain temporary under `/tmp/opencode/p2-t8-*` and are never retained in durable metadata.

## Optimizer

- Objective: mean weighted CRPS `wᵀA − 0.5 wᵀB w` plus `λ‖w − w_equal‖²`, with `A_i = mean|X_i − y|`, `B_ij = mean|X_i − X_j|` computed exactly from fixed empirical predictive draws using sorted one-dimensional arrays and bounded case batches.
- Constraints: `w >= 0`, `sum(w) = 1`; SciPy SLSQP constrained minimization with deterministic projected-simplex fallback and dense-simplex-grid audit on small examples.
- `λ` scale: case-weighted released-baseline CRPS over played development-block cases where the unchanged baseline component is available/usable. Choose among `λ ∈ {0, 0.01, 0.05, 0.10} × scale` by expanding chronological cross-validation on earlier folds 1–4 (2026-01-01..2026-04-30); validation folds 2–4; ties within 1e-6 relative pick smaller `λ`.
- Final weights: global weights per `scoringVersion` and ensemble kind, fit on all common usable cases in frozen earlier folds 1–4, strictly before the development block. Compare against best single component (selected on fit) and equal weights.
- Role/lead subgroup weights are optional ablation only with at least 50 distinct outcomes over at least 4 weeks in independent development cases and explicit shrinkage to the global vector; smaller subgroups are descriptive only.

## Sampling and fallback policy

Sample a component by fixed weights, then a whole coherent box line for the rescoreable ensemble (exclude the direct score-only arm). For score-only, combine score draws and league-scored coherent component draws tagged with `scoringVersion`; never expose synthetic box scores for a direct score draw. Missing/excluded components use the predeclared `renormalize` policy over positive available weights (or ordinary baseline under `baseline_fallback`), with effective weights and coverage recorded. Weekly paths keep the independent played-game default; the persistence diagnostic draws a component once per path and reopens the weekly gate. Never average medians or beat probabilities from different game sets.

## Predeclared blocks, thresholds and primary gate

| Block | Target-date span | Minimum distinct matched played outcomes | Minimum distinct NBA weeks | Status |
| --- | --- | ---: | ---: | --- |
| Earlier selection folds 1–4 | 2026-01-01..2026-04-30 | — (earlier fit/CV only) | — | existing frozen rolling folds |
| Development | 2026-10-01..2026-11-30 | 500 | 8 | existing frozen task 1 development split |
| Confirmation | 2026-12-16..2027-01-31 | 200 | 4 | pending unobserved future block, strictly after DB cutoff |
| Untouched holdout | 2027-02-01..2027-03-31 | 200 | 4 | pending unobserved future block, opened only after confirmation |

Frozen development threshold grid: `[10.6, 16.5, 19.95, 22.35]` FPTS from the task 1 frozen threshold block (training split through 2026-04-12, 26,649 outcomes, quantiles 0.5/0.75/0.85/0.9), strict rule `FPTS > threshold` (ties do not beat). Future confirmation/holdout grids must be frozen per league from verified played outcomes strictly before each block starts, with provenance recorded; never use evaluation outcomes.

Initial gate (both common matched and all eligible cohorts under the documented fallback policy):

- paired mean CRPS improvement at least 1% versus the released baseline;
- strict-threshold Brier deterioration at most +0.001 absolute averaged over the frozen threshold grid;
- absolute 50%/80% coverage error no more than 2 percentage points worse than baseline at either interval, with interval widths reported;
- 2,000 paired week-block bootstrap replicates with seed `20261220`; upper 95% CRPS-difference interval endpoint strictly below zero;
- subgroup claims require at least 50 distinct outcomes over at least 4 weeks; smaller cohorts are descriptive only; report case counts, independent week counts and worst subgroup results;
- use all metrics, particularly Lock-In odds (Brier and mean calibration error) as launch criteria;
- secondary practical tolerances: median MAE deterioration <= 0.10, pinball relative deterioration <= 0.005, per-threshold strict Brier deterioration <= 0.002, Lock-In odds Brier deterioration <= 0.001, Lock-In odds mean calibration error deterioration <= 0.01.

Activation requires `evidenceKind` real and passing development, untouched confirmation and predeclared untouched holdout gates on all cohorts. Synthetic/fixture or development-only evidence can never activate; failure leaves the ensemble experimental and the default released model unchanged.

## Revision and late-change policy

Any revised sample minima or tolerances are allowed only on earlier development folds before the untouched confirmation or holdout blocks are opened; record the old value, revised value, reason and UTC timestamp before opening the next block. Predeclared blocks, thresholds and gate tolerances are frozen for real confirmation/holdout evaluation; no revision after confirmation or holdout outcomes have been inspected.

## Evidence status at freeze

- Real matched out-of-fold component distributions from tasks 2, 3 and 7: **not yet available** in this frozen track (parallel tasks); no real task 8 validation or activation claim is made.
- Real confirmation and untouched holdout outcomes: **pending**; both blocks are strictly after the saved database cutoff 2026-12-15.
- Synthetic fixture evidence: allowed for optimizer/sampler/validation code behavior only, explicitly labelled synthetic and non-activating.
