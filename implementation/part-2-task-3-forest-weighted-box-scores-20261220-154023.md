# Part II task 3 — forest-weighted historical box-score simulator

- **Report UTC timestamp:** `2026-12-20T15:40:23Z` (`20261220-154023`)
- **Plan entry:** [Part II task 3 — Forest-weighted historical box-score simulator](../plan/next-model-improvements-legacy.md#3-forest-weighted-historical-box-score-simulator)
- **Track copy:** `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-track-p2-t3-20261220-073300`
- **Shared handoff (read-only input):** `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-p2-shared-20261220-073300`
- **Durable artifact root:** `implementation/artifacts/part-2-task-3-forest-weighted-box-scores-20261220-144814/` (33 MiB, 18 files including `SHA256SUMS`; 17 hashed entries)
- **Status:** completed experimental implementation and development-fold evidence for Part II task 3; **candidate remains experimental/inactive; not promoted; task 8 validation pending**; verified on the isolated temporary track copy, **not deployed live**
- **Track DB:** `data/player-projections.sqlite3` — SHA-256 `773fa1f4f08cc8210842f5dff3a146994655d67ce6ea27f05dbd2e26f06bcfde` (`77225984` bytes, unchanged; never refreshed)
- **Pinned environment:** `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python` — Python `3.14.10`, NumPy `2.5.5`, SciPy `1.18.1`, scikit-learn `1.10.0`, PyArrow `26.0.1`; BLAS/OpenMP/joblib threads limited to 2 (`OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2`, `n_jobs=2`)
- **Frozen shared contract:** `part2-task1-shared-contract-1`, artifact contract `part2-task1-artifact-1`, feature version `pit-ml-features-1`, dataset `part2-task1-feature-dataset-1`, split manifest `part2-task1-split-manifest-1`; primary scoring version `37f110a6426b573b`, alternate scoring version `4effbd2a355f2e82`
- **Candidate identifiers:** forest `forest_historical_box_score_simulator` / `part2-task3-forest-weighted-box-lines-1`; raw recency/role comparator `recency_role_historical_box_score_simulator` / `part2-task3-recency-role-box-lines-1`; equal-weight draw blend `equal_weight_forest_raw_box_blend` / `part2-task3-equal-weight-blend-1`

## Outcome

Part II task 3 is implemented additively and verified. `fantasy_projections/ml_forest.py` provides an honest multi-output random-forest donor router over the shared Part II task 1 pregame features, complete observed whole-line donor sampling, thin-support mixing, explicit zero-donor fallback/unavailability, scoring-agnostic reusable donor distributions, the recency/role raw comparator, an equal-weight draw blend, deterministic synthetic audits, development tuning/evaluation, compact artifact persistence and a compact task 8 development-line export. `fantasy_projections/test_ml_forest.py` adds 19 tests; `fantasy_projections/__main__.py` adds only the experimental `ml forest-*` subcommands and dispatch.

Key results on development folds 5 and 6 (25,047 evaluated cases, 20,184 scored played cases, 6,728 distinct played outcomes, 320 draws, primary scoring):

- Forest donor coverage is **100%** (25,047/25,047 cases have eligible forest donors); 139 cases (0.56%) are thin-support fallbacks (`thin_support_mixed_raw_simulator`), 24,908 usable; mean ESS 210.46, median ESS 191.90, mean nonempty-tree fraction 0.9742, mean donor count 833.8.
- Pooled primary CRPS: **forest 3.2461** vs raw recency/role 3.6187 and equal-weight blend 3.2856. Pooled strict-beat Brier: 0.111143 vs 0.122108 and 0.112193. 80% coverage: 0.8023 vs 0.5968 and 0.7488. Paired forest-minus-raw CRPS −0.3726 (week-block 95% CI [−0.5034, −0.2389]); paired forest-minus-blend CRPS −0.0395 ([−0.0770, −0.0036]).
- Alternate scoring (identical draws rescored, no discipline/bonus weights) shows the same ordering: forest CRPS 6.2538 vs raw 6.9936 vs blend 6.3306.
- Mixed evidence / limitation: forest captures thin-player gains (sparse 1–4 ΔCRPS −1.2783, developing 5–19 −0.8545, zero history −0.6712 vs raw) and also improves, but least, established 20+ cases (ΔCRPS −0.2738); however forest intervals are wider (pooled width80 15.1561 vs raw 10.9565), mean predictions are biased high (+0.860 pts vs +0.379 raw), and median pinball loss is worse than raw (3.2968 vs 3.0043). Raw is sharper but severely undercovers (cov80 0.5968). This is development evidence only; **task 8 validates** and the candidate is inactive.
- Full explicit suite: **343 tests OK** (324 existing baseline + 19 new); targeted `test_ml_forest`: **19/19 OK**; synthetic audit **20/20 checks**; export verification **verified=true**, `maxPrimaryLineScoreDiff=0.0`, `maxAlternateLineScoreDiff=0.0`; independent verification **20/20 checks**; DB hash unchanged.

## Scope and frozen constraints

Work was confined to the isolated track copy and `/tmp/opencode/p2-t3-*` scratch (cleaned). No main-project, plan, frozen-baseline, integration-copy, shared-dataset/handoff, other-track, parent `data`/`fantasy-web`/`research`, database or migration files were modified. `plan/next-model-improvements.md` is untouched in the track copy and matches main (`bba598da82bb3c50c84c640a1a01f453e49cc61c33c47ededc942d5c3e27b63e`). Shared contract files `ml_features.py` (`55189f7457d74649fd1386714dbe478124bdce50db3086129aaa0246ba1ec15c`), `ml_replay.py` (`c1209b1471742ac9d835505ced6f2372ffe8bad6908ef0c6b3e285100e9c4d7a`), `test_ml_features.py` and `test_ml_replay.py` remain byte-identical to the shared copies; required shared wiring is supplied as `handoff-__main__.py.diff`.

Frozen shared-contract limitations honored explicitly:

- `reserved_diagnostic` (2026-12-01..2026-12-15, 6,090 cases) is diagnostic-only and **not** an untouched holdout; it was not opened for tuning, selection or evaluation here. No untouched holdout/fresh confirmation block was used or exists yet.
- `strictPointInTime=false` canonical primary weights are used as the shared historical-origin fallback configuration; alternate weights are used only for dual-league identical-draw rescore checks.
- No injury archive exists; status overrides in the evaluated development split are 0 (`overrideOfficialZeroCount=0`); shared Doubtful/Out official-zero policy remains enforced in `ml_replay` (also exercised by shared integration/fixtures).
- Optional Part I feature blocks (role events, opportunity, advanced, closing) are empty in the prepared dataset; they remain part of the 283-column schema with their availability flags. Quarter-structured simulator components/HMM state-mu likelihood are unavailable from shared tabular outcomes and are explicitly labeled in raw comparator provenance (`commissionedQuarterComponents: unavailable_in_shared_tabular_outcomes;game-total empirical profile fallback explicit`).
- 2025-26 rows have `coverage.status=fallback`/`scheduled_tipoff_unknown` but `usableForPlayedModeling=true`; the forest uses explicit `usableForPlayedModeling` and complete played-line masks, never `coverage.status=="usable"`.
- No raw play-by-play was processed or copied; preparation used only the shared compact tabular dataset.

## Data, splits and honest chronological partitions

Shared prepared dataset at `shared/dataset/full_prepared/`: features `[127638, 283]` float32, 127,638 cases, 42,546 outcomes. Splits from the frozen dataset manifest:

| Split | Dates | Cases | Outcomes | Played outcomes |
| --- | --- | ---: | ---: | ---: |
| training | 2025-10-21..2026-04-12 | 96,501 | 32,167 | 26,649 |
| development | 2026-10-01..2026-11-30 | 25,047 | 8,349 | 6,728 |
| reserved_diagnostic (not used) | 2026-12-01..2026-12-15 | 6,090 | 2,030 | 1,707 |

Development rolling folds (`ml_replay` frozen folds 5 and 6):

| Fold | Train cutoff | Validation dates | Validation cases | Thresholds primary / alternate |
| ---: | --- | --- | ---: | --- |
| 5 | 2026-09-30 | 2026-10-01..2026-10-28 | 6,660 | `[10.6, 16.5, 19.95, 22.35]` / `[21.8, 33.3, 40.0, 44.6]` |
| 6 | 2026-10-28 | 2026-10-29..2026-11-30 | 18,387 | `[10.55, 16.5, 19.9, 22.31]` / `[21.7, 33.3, 40.0, 44.6]` |

Thresholds are frozen by the shared replay rule from played verified outcomes strictly before validation start (`strictBeat` = `FPTS > threshold`, ties do not beat).

Eligible tree-growth/donor rows are training cases whose outcome has `playedVerified=true`, a complete valid 16-field `model.COUNTS` line via `mf.outcome_line_for_scoring` (nonnegative counts, makes ≤ attempts, 3P ≤ FG, `pts == 2*fgm + fg3m + ftm`), positive finite minutes, and `coverage.usableForPlayedModeling is True`. Chronological split inside each training fold sorts eligible target dates and uses the earlier `floor(0.8 * n_eligible_dates)` dates to grow trees and the remaining dates to supply leaf donors (at least one date in each side when possible). No donor outcome from development or holdout enters the forest. Fold 5 has 162 eligible training dates (129 growth / 33 donor); dates 2025-10-21 and 2025-10-22 contain 3,787 played rows with non-usable zero-history coverage and are excluded from forest fitting.

| Quantity | Fold 5 | Fold 6 |
| --- | ---: | ---: |
| Fit ID | `07eb9ad197949ea74a381f1391c1fd9e` | `7127dca90b161d1aa8accb03f3808b14` |
| Training cutoff | 2026-09-30 | 2026-10-28 |
| Training cases / outcomes | 96,501 / 32,167 | 103,161 / 34,387 |
| Eligible dates | 162 | 171 |
| Growth dates (range) | 129 (2025-10-23..2026-03-09) | 136 (2025-10-23..2026-03-16) |
| Donor dates (range) | 33 (2026-03-10..2026-04-12) | 35 (2026-03-17..2026-10-28) |
| Growth rows / outcomes (weight sum) | 59,139 / 20,330 (20,330.0) | 62,636 / 21,504 (21,504.0) |
| Donor origin rows / unique outcomes | 17,021 / 5,705 | 17,779 / 6,003 |
| Eligible origin-weight sum | 26,035.0 | 27,507.0 |
| Rejections: non-played / not usable-for-played-modeling | 16,554 / 3,787 | 18,621 / 4,125 |
| Donor leaves: treeCount / nodeCount / uniqueLeafCount / leafEntryCount | 200 / 310,644 / 137,774 / 2,147,670 | 200 / 321,644 / 144,023 / 2,155,396 |
| Feature preprocessing: raw → transformed (missing flags) | 283 → 331 (48 flags) | 283 → 331 (48 flags) |
| Fit wall time | 310.6 s | 284.1 s |
| Saved artifact total bytes / canonical manifest SHA-256 | 8,745,920 / `b6d773bf6e5cfb7708ecb065cb6be9e98d1db97626b719962b3009db284dbf83` | 9,022,134 / `c814fe8e6eb9a02ae11f4763eb4cb8e6d40df609787bbf8724ede23a10abb09a` |

## Algorithm, settings and tuning

- **Targets and donor lines:** multi-output `RandomForestRegressor` vector `[minutes, pts, trb (oreb+dreb), ast, stl, blk, tov]`; responses standardized with tree-growth means and standard deviations with minimum scale 1.0 (stored in payload). Full valid donor box scores are retained separately as all 16 `model.COUNTS` integer fields plus minutes (original shooting/rebound identities, actual overtime-inclusive minutes, verified/unverified discipline value). League-scored points are never a split target; the donor distribution is scoring-agnostic and reusable across league configurations; the scorer is applied only after sampling.
- **Repeated-origin weighting:** each unique donor outcome's total weight is 1, distributed across its eligible origin rows; growth tree `sample_weight` uses these outcome-normalized shares; leaf donor weights aggregate origin shares per donor outcome and normalize within the leaf, so a game with multiple forecast origins does not dominate.
- **Preprocessing:** per-feature median imputation fitted on growth rows only; binary missing flags appended for columns with `0 < missing_rate < 1` on growth rows (48 columns in real folds; all-missing columns median 0, no flag); transformed feature count 331. Target feature vectors with missing values are imputed with stored medians plus flags; a malformed/missing feature vector routes to zero donors and explicit fallback/unavailability. Medians, flag columns, means and scales are stored in the artifact payload.
- **Routing and leaf weights:** trained trees route target features with `apply`. In each tree the vote is distributed uniformly among eligible weighted donors in the target leaf; leaf weights are normalized. Tree distributions are averaged across trees with nonempty donor leaves and normalized. Sparse donor-ID→weight maps are materialized only on demand (`includeDonorWeights`/`includeSparseWeights`). ESS is `1/sum(w²)`; donor count and nonempty-tree fraction are recorded.
- **Final configuration (selected):** `n_estimators=200`, `max_depth=12`, `min_samples_leaf=25`, `max_features=0.75`, `random_state=20261220`, `n_jobs=2`, `bootstrap=true`, `criterion=squared_error`. Starting spec settings were 200 trees, depth 10, leaf 40, `max_features=0.75`, fixed seed; the 2×2 grid compared depths 8/12 with leaves 25/60 at 200 trees on development folds 5 and 6 (160 draws, primary scoring), selecting the lowest pooled case-weight weighted primary CRPS (strict-beat Brier tie-break). Tuning elapsed 2,151.4 s (~35.9 min).
- **Thin support and fallbacks:** no donors with raw simulator available → `status=fallback`, reason `no_forest_donors_raw_simulator_fallback`, all raw draws, explicit tags; no donors and no raw pool → `status=excluded`, `forecastBasis=unavailable_no_forest_or_raw_donors_available`, no draws (never invented stats). ESS < 20 with raw available → deterministic mix with forest share `min(1, ESS/20)`, `status=fallback`, reason `thin_support_mixed_raw_simulator`, whole forest and raw lines allocated deterministically (e.g., ESS 1.0, 320 draws → 16 forest + 304 raw); graded separately (`fallback`). Thin ESS with raw unavailable → forest-only thin fallback reason `thin_support_raw_unavailable_forest_only`. Raw comparator marks player-history absence as fallback `recency_role_league_pool_fallback_no_player_history` while still sampling its league-pool raw profile.
- **Whole-line sampling and discipline policy:** deterministic per-case seed (`case.seed` else shared `mf.case_seed`) with separate RNG streams keyed by `replay.paired_seed(seed, "part2-task3-forest-draw-stream", "forest-draws"/"raw-draws")`; draws are independent of scoring weights. Donors with any missing required 16-field scoring component are rejected (`incomplete_required_scoring_fields`), never zero-filled; if no valid donor remains, raw fallback or explicit unavailable. Numeric discipline fields on `disciplineVerified=false` lines are retained verbatim and flagged via `DISCIPLINE_PARTIALLY_VERIFIED` (scoring-evidence policy) when active weights include `tf` or `ff` and any sampled line is unverified/unknown. Stats columns are never recombined across donors (`statColumnsRecombined=false`).
- **Raw recency/role comparator:** explicit emulation of the current empirical profile-weighted donor simulator: recency half-life 45 days, current-team weight 1 vs team-mismatch 0.33, usual-minutes similarity `exp(-|minutes - usual|/18)` using median of current-team last-8 rows else last-8, starter/role weighting via case `hmm_start_probability` or recent team starts; player pool is the last 85 prior played outcomes, league-pool fallback the last 200 prior league played outcomes when no player history; outcomes strictly `targetDate < case.targetDate`. Fold 5 raw pool outcomes 26,649; fold 6 28,180. Complete raw-fallback historical pool is retained in the artifact; unavailable quarter/HMM tabular components are labeled explicitly.
- **Equal-weight blend:** deterministic 50/50 allocation of whole forest-draw and whole raw-draw counts from the same per-case seed; fallback tags if one side is unavailable/absent (`equal_weight_blend_no_raw_forest_only`, `equal_weight_blend_no_forest_raw_fallback`). In real development data both sides were available for all cases, so blend has 0 fallbacks and mean forest share 0.5.
- **Experimental/inactive:** payload records `experimentalInactive=true`, `scoringAgnosticDonorDistribution` metadata, `statColumnsRecombined=false`; no default model, service, API, migration, or existing CLI path was changed.

### Tuning grid results (development folds 5+6, 160 draws, primary scoring)

| Depth/Leaf | Weighted CRPS | Weighted Brier | Weighted MAE | Cov80 | Width80 | Pinball50 | Fit5 s | Fit6 s | Selected |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 8/25 | 3.2677 | 0.111867 | 4.6130 | 0.8000 | 15.1291 | 3.3126 | 184.4 | 197.6 | False |
| 8/60 | 3.2696 | 0.111858 | 4.6165 | 0.7986 | 15.1378 | 3.3156 | 183.7 | 200.4 | False |
| **12/25** | **3.2540** | **0.111377** | **4.5921** | **0.7976** | **15.0547** | **3.2945** | **298.0** | **358.8** | **True** |
| 12/60 | 3.2596 | 0.111479 | 4.6047 | 0.7997 | 15.1178 | 3.3046 | 329.3 | 330.9 | False |

Weight sum for tuning metrics = 6,728 case weights. `tuning-summary.json` records all four configs, per-fold partition/evaluation diagnostics, grid/fixed specs, scoring weights/version (`37f110a6426b573b`), selection rule and selected config. Final evaluation below uses 320 draws, so pooled CRPS 3.2461 differs slightly from the 160-draw tuning aggregate 3.2540.

## Synthetic audit evidence

Command `ml forest-synthetic-audit` returns `passed=true`; all 20 checks pass and match test suite coverage:

| Check | Passed | | Check | Passed |
| --- | --- | --- | --- | --- |
| artifact_manifest_tamper_rejected | True | | missing_required_discipline_rejected_not_zero_filled | True |
| artifact_save_load_roundtrip_identical_predictions | True | | no_future_eval_outcome_in_pool_or_donors | True |
| bonus_stacking_exact_scoring | True | | preprocessing_fit_on_growth_rows | True |
| correlated_stats_whole_lines_not_recombined | True | | rare_zero_line_preserved | True |
| discipline_unverified_tagged_when_scoring_relevant | True | | repeated_origins_equalized_in_donor_weights | True |
| dual_league_identical_draws_exact_rescore | True | | sparse_weights_on_demand | True |
| honest_chronological_80_20_partition | True | | thin_mix_uses_forest_then_raw_whole_lines | True |
| known_2to1_leaf_weights_and_ess | True | | thin_support_mixed_raw_with_ess_share | True |
| missing_features_imputed_with_flag | True | | trade_team_weighting_and_strict_date_cutoff | True |
| zero_donors_no_raw_explicit_unavailable | True | | zero_donors_raw_fallback_explicit | True |

Recorded evidence (full JSON in `synthetic-audit.json`, SHA-256 `7f49ae2dd9de3ba4d535b0eb72922015699e6b3461cddd03a7e01fd64a449ffd`):

- **Known 2:1 leaf:** donor weights `2026-01-01|gA|pA = 0.6666666666666666`, `2026-01-02|gB|pB = 0.3333333333333333` (max diff 0.0), donorCount 2, ESS `1.8`, nonEmptyTreeFraction `0.5`.
- **Thin support (ESS 1, one donor):** requested forest share `0.05`; 320 draws = 16 forest + 304 raw; `status=fallback`, reason `thin_support_mixed_raw_simulator`, forecast basis `forest_weighted_historical_box_lines_thin_support_mixed_raw_simulator`.
- **Zero donors:** with raw pool available → 0 forest / 320 raw, reason `no_forest_donors_raw_simulator_fallback`; with no raw pool → `status=excluded`, reason `no_forest_or_raw_donors_available`, no invented stats.
- **Honest fit / repeated origins / future exclusion:** synthetic 5 eligible dates → 4 growth dates (2026-01-01..04, 36 rows, 12 outcomes) + 1 donor date (2026-01-05, 7 origin rows, 3 unique donor outcomes); each leaf donor weight `1/3`; future eval outcome excluded; preprocessing fit on growth-only rows; response standardization means/scales fit on growth rows with minimum scale 1.0.
- **Trade/raw profile:** team T1 weight `0.7518796992481203`, T2 `0.2481203007518797`, ratio `3.03030303030303` (expected 3.0303), `poolType=player_recent_history`, strict prior-date cutoff true.
- **Correlated stats:** two whole lines, 1,000 draws → donor B fraction `0.32725` vs expected `0.33333`, `uniqueLineCount=2` (no column recombination). Rare-zero line preserved; missing discipline rejected, not zero-filled.
- **Bonus stacking:** `model.score` primary = `77.55` / manual expected `77.55`; events include `dd`, `td`, `bonus_pt_40p`, `bonus_pt_50p`, `bonus_reb_20p`, `bonus_ast_15p`.
- **Dual league + artifact:** identical draws rescored under primary/alternate exactly; artifact save/load predictions identical; manifest tamper rejected. (Roundtrip evidence: fitId `synthetic_audit_fit_0000000000000000`, manifest SHA `565372860f533c07b8cfcaa9ba3f3c2ec4088a05e224cc3b536cc4784c1090fb`, predictions identical true, tamper rejected true.)

## Development evaluation results

Evaluation version `part2-task3-forest-development-evaluation-1`; folds 5 and 6; 320 draws; 1,000 paired bootstrap replicates; seed `20261220`; elapsed 75.1 s. Evaluation uses existing saved fold artifacts with exact matching config/cutoff (`reuse_artifacts=True`). All three candidates are evaluated on the same case cohort; paired metrics use common scored cases (20,184 cases, weight sum 6,728.0). Primary and alternate scoring rescore the same deterministic draws.

### Donor coverage and support (pooled evaluated cases = 25,047)

| Candidate | Evaluated cases | Status counts | Fallback reasons | Donor coverage | ESS mean | ESS median | ESS p10 | ESS p90 | Mean donors | Nonempty-tree frac | Forest share | Raw available | Raw used | Primary discipline tagged |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| forest | 25,047 | `{"fallback": 139, "usable": 24908}` | `{"thin_support_mixed_raw_simulator": 139}` | 1.0000 | 210.46 | 191.90 | 63.50 | 394.26 | 833.8 | 0.9742 | 0.999135 | 25,047 | 139 | 25,047 |
| rawRecencyRole | 25,047 | `{"fallback": 1263, "usable": 23784}` | `{"recency_role_league_pool_fallback_no_player_history": 1263}` | 0.0000 | 0.00 | 0.00 | 0.00 | 0.00 | 0.0 | 0.0000 | 0.000000 | 25,047 | 25,047 | 24,649 |
| equalWeightBlend | 25,047 | `{"usable": 25047}` | `{}` | 1.0000 | 210.46 | 191.90 | 63.50 | 394.26 | 833.8 | 0.9742 | 0.500000 | 25,047 | 25,047 | 25,047 |

Forest `supportReasons={"donor_leaf_support": 25047}`, `zeroDonorCount=0`, `thinSupportCount=139`, `supportedEssGe20Count=24908`. Scored played cases: 20,184 total = 25,047 evaluated minus 4,863 non-played outcomes; forest scored 20,047 usable + 137 fallback cases; raw scored 19,536 usable + 648 fallback; blend scored 20,184 usable. Note raw's cohort-level fallback count (1,263) includes non-played cases; only 648 of its fallback cases have played outcomes and enter scoring.

### Primary scoring metrics (model.score with canonical primary league weights)

| Candidate | Grade | Cases | Outcomes | Weight sum | CRPS | Strict-beat Brier | Median MAE | Cov80 | Width80 | Median | Pinball50 | Cov50 | Width50 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| forest | pooled | 20184 | 6728 | 6728.00 | 3.2461 | 0.111143 | 4.5814 | 0.8023 | 15.1561 | 11.2324 | 3.2968 | 0.4987 | 7.9889 |
| forest | usable | 20047 | 6713 | 6682.33 | 3.2331 | 0.111148 | 4.5635 | 0.8027 | 15.1193 | 11.1576 | 3.2865 | 0.4989 | 7.9706 |
| forest | fallback | 137 | 88 | 45.67 | 5.1469 | 0.110520 | 7.1978 | 0.7445 | 20.5507 | 22.1792 | 4.7963 | 0.4599 | 10.6704 |
| rawRecencyRole | pooled | 20184 | 6728 | 6728.00 | 3.6187 | 0.122108 | 4.9136 | 0.5968 | 10.9565 | 11.0509 | 3.0043 | 0.3632 | 6.1482 |
| rawRecencyRole | usable | 19536 | 6512 | 6512.00 | 3.5636 | 0.121683 | 4.8254 | 0.5982 | 10.6860 | 11.0359 | 2.9457 | 0.3671 | 6.0075 |
| rawRecencyRole | fallback | 648 | 216 | 216.00 | 5.2788 | 0.134936 | 7.5726 | 0.5525 | 19.1117 | 11.5029 | 4.7719 | 0.2454 | 10.3911 |
| equalWeightBlend | pooled | 20184 | 6728 | 6728.00 | 3.2856 | 0.112193 | 4.6447 | 0.7488 | 13.6027 | 11.0130 | 3.1507 | 0.4451 | 7.1499 |
| equalWeightBlend | usable | 20184 | 6728 | 6728.00 | 3.2856 | 0.112193 | 4.6447 | 0.7488 | 13.6027 | 11.0130 | 3.1507 | 0.4451 | 7.1499 |

### Alternate scoring metrics (identical draws, canonical alternate league weights)

| Candidate | Grade | Cases | Outcomes | Weight sum | CRPS | Strict-beat Brier | Median MAE | Cov80 | Width80 | Median | Pinball50 | Cov50 | Width50 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| forest | pooled | 20184 | 6728 | 6728.00 | 6.2538 | 0.109478 | 8.8405 | 0.8056 | 29.4192 | 22.9167 | 6.3650 | 0.5032 | 15.4476 |
| forest | usable | 20047 | 6713 | 6682.33 | 6.2354 | 0.109535 | 8.8150 | 0.8060 | 29.3575 | 22.7664 | 6.3498 | 0.5036 | 15.4212 |
| forest | fallback | 137 | 88 | 45.67 | 8.9547 | 0.101215 | 12.5719 | 0.7518 | 38.4477 | 44.9084 | 8.5909 | 0.4526 | 19.3102 |
| rawRecencyRole | pooled | 20184 | 6728 | 6728.00 | 6.9936 | 0.120338 | 9.4974 | 0.6072 | 21.0071 | 22.5921 | 5.7849 | 0.3700 | 11.7620 |
| rawRecencyRole | usable | 19536 | 6512 | 6512.00 | 6.8756 | 0.119935 | 9.3042 | 0.6085 | 20.4226 | 22.5599 | 5.6607 | 0.3736 | 11.4577 |
| rawRecencyRole | fallback | 648 | 216 | 216.00 | 10.5502 | 0.132486 | 15.3225 | 0.5694 | 38.6312 | 23.5623 | 9.5279 | 0.2608 | 20.9356 |
| equalWeightBlend | pooled | 20184 | 6728 | 6728.00 | 6.3306 | 0.110468 | 8.9567 | 0.7527 | 26.2110 | 22.5503 | 6.0751 | 0.4546 | 13.7989 |
| equalWeightBlend | usable | 20184 | 6728 | 6728.00 | 6.3306 | 0.110468 | 8.9567 | 0.7527 | 26.2110 | 22.5503 | 6.0751 | 0.4546 | 13.7989 |

### Per-fold pooled metrics

| Fold | Candidate | Status counts | Fallback reasons | Primary CRPS | Primary Brier | Primary Cov80 | Primary Width80 | Primary MedianMAE | Alternate CRPS | Alternate Brier | Alternate Cov80 | Alternate Width80 | Alternate MedianMAE |
| ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | forest | `{"fallback": 31, "usable": 6629}` | `{"thin_support_mixed_raw_simulator": 31}` | 3.5385 | 0.120225 | 0.7548 | 15.2990 | 5.0329 | 6.8722 | 0.118557 | 0.7607 | 29.5159 | 9.7649 |
| 5 | rawRecencyRole | `{"fallback": 1014, "usable": 5646}` | `{"recency_role_league_pool_fallback_no_player_history": 1014}` | 3.6809 | 0.125672 | 0.6887 | 13.8632 | 5.2471 | 7.1619 | 0.123261 | 0.6943 | 26.8280 | 10.1731 |
| 5 | equalWeightBlend | `{"usable": 6660}` | `{}` | 3.5349 | 0.120153 | 0.7450 | 14.8506 | 5.0401 | 6.8712 | 0.118311 | 0.7492 | 28.6744 | 9.7882 |
| 6 | forest | `{"fallback": 108, "usable": 18279}` | `{"thin_support_mixed_raw_simulator": 108}` | 3.1599 | 0.108468 | 0.8162 | 15.1140 | 4.4484 | 6.0717 | 0.106804 | 0.8189 | 29.3907 | 8.5682 |
| 6 | rawRecencyRole | `{"fallback": 249, "usable": 18138}` | `{"recency_role_league_pool_fallback_no_player_history": 249}` | 3.6003 | 0.121058 | 0.5697 | 10.1002 | 4.8153 | 6.9440 | 0.119476 | 0.5816 | 19.2924 | 9.2984 |
| 6 | equalWeightBlend | `{"usable": 18387}` | `{}` | 3.2121 | 0.109848 | 0.7499 | 13.2350 | 4.5283 | 6.1714 | 0.108158 | 0.7537 | 25.4854 | 8.7117 |

### Paired comparisons (common cases 20,184; weight sum 6,728.0; 1,000 replicates; seed 20261220)

Bootstrap blocks: 7 week blocks and 40 date blocks. Negative ΔCRPS/ΔBrier is better; positive ΔCov80 moves from raw undercoverage toward nominal 80%; positive ΔWidth80 is wider; positive ΔPinball50 is worse median sharpness. Win/tie/loss is pair-wise per scored case by CRPS (`wins/ties/losses` for first minus second).

| Comparison | Scoring | Common cases | Weight sum | ΔCRPS | Week-block 95% CI | Date-bootstrap 95% CI | ΔBrier | ΔCov80 | ΔWidth80 | CRPS W/T/L |
| --- | --- | ---: | ---: | ---: | --- | --- | ---: | ---: | ---: | --- |
| forest_minus_rawRecencyRole | primary | 20184 | 6728.00 | -0.3726 | [-0.5034, -0.2389] | [-0.4449, -0.3004] | -0.010965 | 0.2055 | 4.1997 | 10975/0/9209 |
| forest_minus_rawRecencyRole | alternate | 20184 | 6728.00 | -0.7398 | [-1.0013, -0.4727] | [-0.8837, -0.6016] | -0.010860 | 0.1984 | 8.4120 | 10827/0/9357 |
| forest_minus_equalWeightBlend | primary | 20184 | 6728.00 | -0.0395 | [-0.0770, -0.0036] | [-0.0664, -0.0127] | -0.001049 | 0.0535 | 1.5535 | 9829/0/10355 |
| forest_minus_equalWeightBlend | alternate | 20184 | 6728.00 | -0.0768 | [-0.1496, -0.0041] | [-0.1296, -0.0265] | -0.000990 | 0.0530 | 3.2081 | 9747/0/10437 |
| equalWeightBlend_minus_rawRecencyRole | primary | 20184 | 6728.00 | -0.3331 | [-0.4265, -0.2326] | [-0.3793, -0.2853] | -0.009916 | 0.1521 | 2.6462 | 11993/0/8191 |
| equalWeightBlend_minus_rawRecencyRole | alternate | 20184 | 6728.00 | -0.6630 | [-0.8489, -0.4631] | [-0.7590, -0.5684] | -0.009869 | 0.1455 | 5.2039 | 11972/0/8212 |

Additional primary paired differences (forest − raw, week-block 95% CI / date 95% CI): medianMae −0.3322 [−0.4540, −0.2160] / [−0.4136, −0.2467]; coverage50 +0.1355 [0.1038, 0.1629]; width50 +1.8407 [1.3532, 2.2082]; pinballMedian **+0.2924** [0.2212, 0.3528] / [0.2501, 0.3383] (worse); median +0.1816 [−0.0391, 0.3456] / [0.0648, 0.2961]. Forest − blend primary: pinballMedian +0.1461 [0.1105, 0.1766] (worse), median +0.2194 [0.0803, 0.3216]. Raw's sharper intervals explain its lower pinballMedian; forest's probability calibration/coverage and CRPS/Brier are better.

### Strata: thin-player vs established effects

All metrics below use scored played cases within each stratum; forest fallback cases are included in the candidate's scores and also counted separately (`fallbackCases` in the summary are forest fallback cases; `rawFallbackCases` counts forest reason `no_forest_donors_raw_simulator_fallback`, 0 here).

| Dimension / value | Cases | Played | Weight sum | Forest fallback | Mean ESS | Scoring | Forest CRPS | Raw CRPS | Blend CRPS | ΔF−R CRPS | ΔF−B CRPS | Forest Brier | Raw Brier | Blend Brier | Forest Cov80 | Raw Cov80 | Blend Cov80 |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| history: developing_5_19 | 1927 | 1927 | 642.33 | 2 | 213.36 | primary | 2.9643 | 3.8188 | 3.1397 | -0.8545 | -0.1753 | 0.09549 | 0.11854 | 0.10044 | 0.8428 | 0.4847 | 0.7327 |
| history: developing_5_19 | 1927 | 1927 | 642.33 | 2 | 213.36 | alternate | 5.8628 | 7.6756 | 6.2537 | -1.8128 | -0.3908 | 0.09590 | 0.12041 | 0.10165 | 0.8381 | 0.4971 | 0.7385 |
| history: established_20_plus | 17140 | 17140 | 5713.33 | 106 | 193.47 | primary | 3.2670 | 3.5408 | 3.2759 | -0.2738 | -0.0089 | 0.11492 | 0.12333 | 0.11508 | 0.8047 | 0.6188 | 0.7568 |
| history: established_20_plus | 17140 | 17140 | 5713.33 | 106 | 193.47 | alternate | 6.2622 | 6.7942 | 6.2739 | -0.5320 | -0.0118 | 0.11289 | 0.12113 | 0.11292 | 0.8086 | 0.6289 | 0.7598 |
| history: sparse_1_4 | 709 | 709 | 236.33 | 29 | 164.80 | primary | 2.6761 | 3.9544 | 2.9991 | -1.2783 | -0.3230 | 0.06476 | 0.09621 | 0.07343 | 0.8279 | 0.4274 | 0.7377 |
| history: sparse_1_4 | 709 | 709 | 236.33 | 29 | 164.80 | alternate | 5.3014 | 7.8418 | 5.9340 | -2.5404 | -0.6326 | 0.06479 | 0.09612 | 0.07335 | 0.8491 | 0.4372 | 0.7560 |
| history: zero | 408 | 408 | 136.00 | 0 | 455.88 | primary | 4.6892 | 5.3604 | 4.8818 | -0.6712 | -0.1926 | 0.10698 | 0.13284 | 0.11384 | 0.4632 | 0.4951 | 0.5098 |
| history: zero | 408 | 408 | 136.00 | 0 | 455.88 | alternate | 9.4064 | 10.6770 | 9.7646 | -1.2706 | -0.3582 | 0.10776 | 0.12869 | 0.11352 | 0.4534 | 0.5123 | 0.5147 |
| support: supported_ess_ge_20 | 20047 | 20047 | 6682.33 | 0 | 200.92 | primary | 3.2331 | 3.6064 | 3.2726 | -0.3733 | -0.0395 | 0.11115 | 0.12214 | 0.11221 | 0.8027 | 0.5970 | 0.7494 |
| support: supported_ess_ge_20 | 20047 | 20047 | 6682.33 | 0 | 200.92 | alternate | 6.2354 | 6.9760 | 6.3120 | -0.7406 | -0.0767 | 0.10953 | 0.12045 | 0.11055 | 0.8060 | 0.6074 | 0.7529 |
| support: thin_ess_lt_20 | 137 | 137 | 45.67 | 137 | 16.92 | primary | 5.1469 | 5.4132 | 5.1831 | -0.2663 | -0.0362 | 0.11052 | 0.11704 | 0.10940 | 0.7445 | 0.5620 | 0.6642 |
| support: thin_ess_lt_20 | 137 | 137 | 45.67 | 137 | 16.92 | alternate | 8.9547 | 9.5700 | 9.0487 | -0.6153 | -0.0940 | 0.10121 | 0.10440 | 0.09870 | 0.7518 | 0.5839 | 0.7153 |
| role: starter | 19776 | 19776 | 6592.00 | 137 | 194.38 | primary | 3.2163 | 3.5827 | 3.2527 | -0.3664 | -0.0364 | 0.11123 | 0.12189 | 0.11216 | 0.8093 | 0.5989 | 0.7537 |
| role: starter | 19776 | 19776 | 6592.00 | 137 | 194.38 | alternate | 6.1888 | 6.9176 | 6.2598 | -0.7288 | -0.0710 | 0.10951 | 0.12017 | 0.11041 | 0.8129 | 0.6092 | 0.7576 |
| role: unknown_zero_history | 408 | 408 | 136.00 | 0 | 455.88 | primary | 4.6892 | 5.3604 | 4.8818 | -0.6712 | -0.1926 | 0.10698 | 0.13284 | 0.11384 | 0.4632 | 0.4951 | 0.5098 |
| role: unknown_zero_history | 408 | 408 | 136.00 | 0 | 455.88 | alternate | 9.4064 | 10.6770 | 9.7646 | -1.2706 | -0.3582 | 0.10776 | 0.12869 | 0.11352 | 0.4534 | 0.5123 | 0.5147 |

Interpretation:

- Thin/early-history players gain the most: sparse 1–4 ΔCRPS −1.2783, developing 5–19 −0.8545, zero history −0.6712 vs raw, all with large Brier and coverage gains. Against the equal-weight blend the forest is also better in every bucket (largest sparse −0.3230, zero −0.1926, developing −0.1753, established −0.0089).
- Established 20+ players do **not** worsen on CRPS/Brier/coverage vs raw or blend (primary ΔCRPS −0.2738 vs raw, −0.0089 vs blend; cov80 0.8047 vs 0.6188/0.7568), but the improvement is much smaller than for thin players, and forest width is materially larger (pooled width80 +4.20 vs raw) with median pinball worse; established cases remain the main calibration-risk cohort.
- Thin-support ESS<20 cases are mixed with raw (mean ESS 16.92, 137 scored fallback cases, weight 45.67) and graded separately; their CRPS 5.1469 is better than raw 5.4132/blend 5.1831 but still much worse than supported cases 3.2331. Zero-history coverage remains poor for all candidates (~0.46–0.51) and is a known limitation.

### Stat marginal calibration (pooled played scored cases, 320 draws)

Columns: actual weighted mean; predicted-mean weighted mean; bias (predicted − actual); MAE of predicted mean; draw CRPS; draw coverage80; draw mean width80; actual weighted p10/p50/p90; predicted-mean weighted p10/p50/p90.

| Candidate | Stat | Actual mean | Pred mean | Bias | MAE mean | Draw CRPS | Draw cov80 | Draw width80 | Actual p10/p50/p90 | Pred p10/p50/p90 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| forest | minutes | 21.729 | 22.566 | 0.837 | 5.713 | 4.0196 | 0.8078 | 18.7438 | 5.9/22.6/35.0 | 13.3/22.2/30.7 |
| forest | pts | 10.159 | 11.020 | 0.860 | 5.038 | 3.4357 | 0.8625 | 16.5260 | 0.0/8.0/22.0 | 5.3/9.6/18.3 |
| forest | reb | 3.937 | 4.106 | 0.169 | 1.997 | 1.3697 | 0.8829 | 6.4697 | 0.0/3.0/8.0 | 2.0/3.7/6.6 |
| forest | ast | 2.375 | 2.544 | 0.169 | 1.427 | 0.9572 | 0.9180 | 4.5519 | 0.0/2.0/6.0 | 1.1/1.9/5.2 |
| forest | stl | 0.738 | 0.783 | 0.044 | 0.729 | 0.4508 | 0.9443 | 1.9983 | 0.0/0.0/2.0 | 0.4/0.8/1.1 |
| forest | blk | 0.440 | 0.458 | 0.018 | 0.531 | 0.2977 | 0.9535 | 1.3751 | 0.0/0.0/1.0 | 0.2/0.4/0.9 |
| forest | tov | 1.293 | 1.325 | 0.032 | 0.940 | 0.6154 | 0.9368 | 2.8470 | 0.0/1.0/3.0 | 0.6/1.1/2.4 |
| forest | fgm | 3.637 | 4.008 | 0.371 | 1.911 | 1.2872 | 0.8930 | 6.1866 | 0.0/3.0/8.0 | 2.0/3.6/6.6 |
| forest | fga | 7.905 | 8.396 | 0.492 | 3.148 | 2.1747 | 0.8594 | 10.5003 | 1.0/7.0/16.0 | 4.1/7.5/13.8 |
| forest | fg3m | 1.204 | 1.269 | 0.065 | 0.971 | 0.6197 | 0.9457 | 3.0093 | 0.0/1.0/3.0 | 0.4/1.3/2.1 |
| forest | ftm | 1.682 | 1.734 | 0.052 | 1.413 | 0.9010 | 0.9268 | 4.1793 | 0.0/1.0/5.0 | 0.7/1.3/3.5 |
| forest | fta | 2.163 | 2.222 | 0.060 | 1.712 | 1.1023 | 0.9290 | 5.1669 | 0.0/2.0/6.0 | 0.9/1.7/4.5 |
| rawRecencyRole | minutes | 21.729 | 22.040 | 0.311 | 6.007 | 4.7051 | 0.5446 | 11.5790 | 5.9/22.6/35.0 | 9.1/23.1/32.7 |
| rawRecencyRole | pts | 10.159 | 10.538 | 0.379 | 4.994 | 3.7136 | 0.6666 | 11.6549 | 0.0/8.0/22.0 | 2.8/9.6/20.6 |
| rawRecencyRole | reb | 3.937 | 4.076 | 0.139 | 2.056 | 1.5264 | 0.7259 | 4.8688 | 0.0/3.0/8.0 | 1.2/3.6/7.5 |
| rawRecencyRole | ast | 2.375 | 2.403 | 0.027 | 1.455 | 1.0621 | 0.7798 | 3.3671 | 0.0/2.0/6.0 | 0.5/1.9/5.2 |
| rawRecencyRole | stl | 0.738 | 0.777 | 0.039 | 0.746 | 0.5066 | 0.8791 | 1.7161 | 0.0/0.0/2.0 | 0.2/0.7/1.5 |
| rawRecencyRole | blk | 0.440 | 0.460 | 0.020 | 0.511 | 0.3239 | 0.9141 | 1.1890 | 0.0/0.0/1.0 | 0.0/0.3/1.1 |
| rawRecencyRole | tov | 1.293 | 1.354 | 0.061 | 0.984 | 0.6976 | 0.8406 | 2.3406 | 0.0/1.0/3.0 | 0.3/1.1/2.7 |
| rawRecencyRole | fgm | 3.637 | 3.810 | 0.174 | 1.901 | 1.4048 | 0.7230 | 4.4178 | 0.0/3.0/8.0 | 1.0/3.5/7.3 |
| rawRecencyRole | fga | 7.905 | 8.152 | 0.247 | 3.105 | 2.3200 | 0.6648 | 7.0121 | 1.0/7.0/16.0 | 2.4/7.5/15.2 |
| rawRecencyRole | fg3m | 1.204 | 1.194 | -0.010 | 0.931 | 0.6608 | 0.8455 | 2.1724 | 0.0/1.0/3.0 | 0.0/1.1/2.4 |
| rawRecencyRole | ftm | 1.682 | 1.724 | 0.042 | 1.406 | 0.9900 | 0.8290 | 3.3174 | 0.0/1.0/5.0 | 0.2/1.3/4.1 |
| rawRecencyRole | fta | 2.163 | 2.235 | 0.072 | 1.716 | 1.2168 | 0.8266 | 4.1378 | 0.0/2.0/6.0 | 0.2/1.7/5.2 |
| equalWeightBlend | minutes | 21.729 | 22.302 | 0.574 | 5.681 | 4.1025 | 0.7370 | 15.9649 | 5.9/22.6/35.0 | 11.7/22.5/31.7 |
| equalWeightBlend | pts | 10.159 | 10.779 | 0.620 | 4.907 | 3.4197 | 0.8088 | 14.6182 | 0.0/8.0/22.0 | 4.2/9.6/19.4 |
| equalWeightBlend | reb | 3.937 | 4.090 | 0.153 | 1.976 | 1.3844 | 0.8464 | 5.8799 | 0.0/3.0/8.0 | 1.8/3.7/6.8 |
| equalWeightBlend | ast | 2.375 | 2.473 | 0.098 | 1.412 | 0.9706 | 0.8844 | 4.0744 | 0.0/2.0/6.0 | 0.8/1.9/5.2 |
| equalWeightBlend | stl | 0.738 | 0.780 | 0.041 | 0.730 | 0.4604 | 0.9367 | 1.9575 | 0.0/0.0/2.0 | 0.3/0.7/1.3 |
| equalWeightBlend | blk | 0.440 | 0.459 | 0.019 | 0.517 | 0.3000 | 0.9471 | 1.3407 | 0.0/0.0/1.0 | 0.1/0.4/0.9 |
| equalWeightBlend | tov | 1.293 | 1.339 | 0.046 | 0.946 | 0.6293 | 0.9212 | 2.7295 | 0.0/1.0/3.0 | 0.5/1.1/2.5 |
| equalWeightBlend | fgm | 3.637 | 3.909 | 0.272 | 1.863 | 1.2884 | 0.8505 | 5.4938 | 0.0/3.0/8.0 | 1.5/3.5/7.0 |
| equalWeightBlend | fga | 7.905 | 8.275 | 0.370 | 3.023 | 2.1280 | 0.8163 | 9.1660 | 1.0/7.0/16.0 | 3.3/7.6/14.6 |
| equalWeightBlend | fg3m | 1.204 | 1.231 | 0.028 | 0.935 | 0.6130 | 0.9260 | 2.6844 | 0.0/1.0/3.0 | 0.3/1.2/2.3 |
| equalWeightBlend | ftm | 1.682 | 1.729 | 0.048 | 1.388 | 0.9062 | 0.9116 | 3.9558 | 0.0/1.0/5.0 | 0.5/1.3/3.8 |
| equalWeightBlend | fta | 2.163 | 2.229 | 0.066 | 1.687 | 1.1104 | 0.9137 | 4.8946 | 0.0/2.0/6.0 | 0.6/1.7/4.9 |

Calibration reading: forest removes raw's severe interval undercoverage (pts cov80 0.8625 vs 0.6666; minutes 0.8078 vs 0.5446) and improves CRPS for every stat, but is overdispersed relative to nominal (draw cov80 mostly 0.86–0.95 for counting stats) and overpredicts scoring volume (bias +0.860 pts vs +0.379; +0.837 minutes vs +0.311; +0.371 fgm vs +0.174; +0.492 fga vs +0.247). Predicted mean quantiles compress the true tails (pts actual p10/p50/p90 0.0/8.0/22.0 vs predicted 5.3/9.6/18.3). Equal-weight blend sits between forest and raw on bias/width/CRPS.

### Discipline audit

All real played lines carry numeric discipline fields; 21,628 played outcomes in the full dataset are `disciplineVerified=true` and 13,456 are false (7,462 non-played outcomes have null). Unverified numeric values are retained verbatim, never zero-filled; missing required fields are rejected as incomplete donors.

| Candidate | Primary weights include discipline | Alternate weights include discipline | Discipline-relevant primary cases | Cases with ≥1 sampled unverified discipline line | Tagged `DISCIPLINE_PARTIALLY_VERIFIED` under primary |
| --- | --- | --- | ---: | ---: | ---: |
| forest | true | false | 25,047 | 25,047 | 25,047 |
| rawRecencyRole | true | false | 24,649 | 24,649 | 24,649 |
| equalWeightBlend | true | false | 25,047 | 25,047 | 25,047 |

The exported line table has 17,347 discipline-verified unique lines and 10,628 unverified; 40.68% of all sampled draw entries in the export are unverified. Because each case draws 320 whole lines from broad donor pools, every evaluated case samples at least one unverified line, so every primary-scored case receives the evidence-policy tag while alternate scoring (no `tf`/`ff` weights) does not include discipline terms. Primary vs alternate scores therefore diverge in both magnitude and direction for `tf` lines and bonus stacking; the synthetic audit verifies exact dual-league rescore of identical draws, and export verification confirms `maxPrimaryLineScoreDiff=0.0`, `maxAlternateLineScoreDiff=0.0`. Primary scoring alone drove tuning/fits; alternate is a rescore check.

## Failed gates, limitations and blockers

- **Task 8 validation is still open.** The shared task 8 promotion gate requires matched out-of-fold distributions from tasks 2, 3 and 7, learned simplex CRPS ensemble weights with penalty lambda, common matched usable cases, fallback preservation and separate grading, ≥500 outcomes across ≥8 weeks on development, ≥200 outcomes across ≥4 weeks on confirmation, CRPS improvement ≥1%, Brier deterioration ≤0.001, coverage deterioration ≤2 percentage points, 2,000 paired week-block bootstrap upper 95% CRPS difference <0, subgroup minima ≥50 outcomes/4 weeks, and untouched confirmation data. This report provides only task 3 development folds 5–6 (6,728 scored played outcomes, 320 draws, 1,000 bootstrap replicates); task 8 and the fresh untouched confirmation block remain to be done. The `reserved_diagnostic` block is **not** an untouched holdout and was not used.
- **No fresh holdout exists yet;** the available confirmation block is diagnostic-only and earlier December results were inspected in Part I. Therefore no claim of prospective/unseen confirmation is made.
- **Quality trade-off:** forest improves CRPS, Brier, MAE, and coverage vs raw recency/role and equal-weight blend on these development folds, but has wider intervals, overpredicts scoring mean, has worse median pinball loss than raw/blend, and ignores team/opponent/quarter information unavailable in the shared tabular outcomes beyond features; the raw comparator is an emulation of the current empirical profile simulator, not a re-run of quarter/HMM production components. Established-player improvement is small compared with thin-player improvement; zero-history coverage remains poor (~0.46–0.51 across candidates).
- **Fallback prevalence:** 139/25,047 development prediction cases (137 scored played cases) are thin-support fallbacks, all mixed with raw; zero-donor cases do not occur in real development evaluation (0), though synthetic tests cover zero-donor raw fallback and no-raw unavailable. No official status overrides occur in development (`overrideOfficialZeroCount=0`).
- **Data gaps:** no injury archive (status overrides 0); optional Part I feature blocks empty; 2025-26 rows use fallback coverage status with `usableForPlayedModeling=true`; 2025-10-21/22 played non-usable rows excluded from forest/donor fitting; strict point-in-time canonical primary weights used as declared historical fallback.
- **Candidate remains experimental/inactive.** No default forecast, API, service, migration, pruning or Lock-In behavior changed; no live deployment. Integration/task 8 promotion requires separate review and gates.

## Task 8 compact export and integration handoff

### Task 8 export (`task8-export/`)

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `task8-export/cases.jsonl.gz` | 822296 | `bb8027663541c34559e75b514a2aee80dc94c869ad0fbbd9d736e55fd1576edc` |
| `task8-export/development_lines.npz` | 14604525 | `d9533ad4439b33bc150c3bc74d3d131eda3c6d0d268d9c68895a6e5642273bd6` |
| `task8-export/manifest.json` | 7062 | `238b5ef247ffaa08dc60e972ef29db27e581dcbde62efdfadfc27c56439a5f23` |

- Export version `part2-task3-development-lines-export-1`, createdAtUtc `2026-12-20T15:23:13Z`, total bytes 15,433,883; manifest canonical `manifestSha256=7495692335c96749992fd55410b929f7f613892c3c4184c58479c581946997e5`, file SHA-256 `238b5ef247ffaa08dc60e972ef29db27e581dcbde62efdfadfc27c56439a5f23`.
- Rows: **25,047 cases** (fold 5: 6,660; fold 6: 18,387), **320 draws/case**, 20,184 `rowPlayedVerified=1`, 0 `rowOverrideApplied=1`. Fit identities: fold 5 `07eb9ad197949ea74a381f1391c1fd9e` (cutoff 2026-09-30, artifact manifest `b6d773bf...`), fold 6 `7127dca90b161d1aa8accb03f3808b14` (cutoff 2026-10-28, artifact manifest `c814fe8e...`), both config 12/25/200/0.75/seed 20261220/jobs 2.
- Structured arrays in `development_lines.npz` (`allow_pickle=False`): `drawLineIndex uint16 [25047,320]` (indices into `lineTable`, min 97, max 27,974); `lineTable int16 [27975,16]` complete observed donor lines in `model.COUNTS` order, values 0–83, nonnegative; `lineMinutes float32 [27975]`; `lineDisciplineVerified int8 [27975]` (17,347 verified / 10,628 unverified); `lineScoresPrimary float64 [27975]` (range −2.65..66.55); `lineScoresAlternate float64 [27975]` (range −3.8..112.1); `rowFold uint8 [25047]`; `rowCaseWeight float32 [25047]`; `rowPlayedVerified uint8 [25047]`; `rowOverrideApplied uint8 [25047]`; `rowSeed uint64 [25047]`. Schema/manifest includes primary scoring weights/version `37f110a6426b573b`, alternate weights/version `4effbd2a355f2e82`, override handling (official zero rule; `zeroOverrideLineIndex=null` in development), seed rule, integration notes and folds' artifact hashes/fit IDs.
- `verify_development_export` passed: `verified=true`, caseCount 25,047, drawCount 320, lineCount 27,975, foldCount 2, folds [5,6], overrideAppliedRows 0, all files verified, `maxPrimaryLineScoreDiff=0.0`, `maxAlternateLineScoreDiff=0.0`. Task 8 can rescore whole lines with `model.score(lineTable[idx], weights)` or use stored canonical scores, and must apply shared override/fallback rules independently. Development draws are compact indices (no massive raw per-case arrays); artifact root total 33 MiB.
- Shared replay integration smoke with the saved fold 5 artifact via `ml_replay.run_replay` (`draw_count=40`, `fit=False`, `bootstrap_replicates=20`) passed: replayVersion `part2-task1-ml-replay-1`, fold 5, 6,660 evaluation cases, 6,629 usable prediction cases, 31 fallback `thin_support_mixed_raw_simulator`, 4,593 scored played cases, 1,531 distinct outcomes, thresholds `[10.6, 16.5, 19.95, 22.35]` from 26,649 prior outcomes, `rawStorage={"mode":"none_summary_only"}`, validation accepted, elapsed 27.3 s. Compact result in `shared-replay-integration.json`.

### Source and shared-wiring handoff

| File | Role | SHA-256 |
| --- | --- | --- |
| `fantasy_projections/ml_forest.py` | new whole-line forest candidate, raw comparator, blend, audit/tuning/eval/export/CLI helpers (4,416 lines) | `28b577e63e4a18bdd21d3de5eca3ee0f0099a15baccfdb5e09ff002df96520f2` |
| `fantasy_projections/test_ml_forest.py` | 19 new tests (858 lines) | `d2d13aebee7ead7f319fca6683691a4347a46faca259c573b0e13fb7cc36600c` |
| `fantasy_projections/__main__.py` | additive experimental `ml forest-*` parser/dispatch only (665 lines) | `90451ff14790075e3e22f0427aca7ab4f55f1e7267cecae4eebc9915a4af57d5` |
| `implementation/artifacts/.../handoff-__main__.py.diff` | additive 74-line unified diff against shared `code/__main__.py` | `9eb1ff3e18d8207fb6fce10ac197ff5f5f1ddf129c009b3d1b04dcab01cfa4f0` |

Integration owner should merge `ml_forest.py` and `test_ml_forest.py` as task-owned new files, apply `handoff-__main__.py.diff` to the integration copy's `fantasy_projections/__main__.py` (verified with `patch -p1` against the shared `__main__.py`, reproducing track hash `90451ff1...`), copy the compact artifact directory/report, and leave `ml_features.py`/`ml_replay.py` untouched (no shared patches required). Re-run full tests, `ml validate-fixture`, the shared replay integration smoke, and task 8 validation in the integration copy. No database migration or refresh is required.

## Artifact manifest (all durable files under artifact root)

`SHA256SUMS` covers all 17 artifact files below (excluding itself); `sha256sum -c SHA256SUMS` passes all entries. Independent verification is in `verification.json` (20/20 checks true).

| Path (relative to artifact root) | Bytes | SHA-256 |
| --- | ---: | --- |
| `SHA256SUMS` | 1583 | `b75841a844798f4f499dd7fb5187e402d551cd2499ced6be23feb7fc48a9e7dd` |
| `artifacts/fold5/arrays.npz` | 8732106 | `6b583f0643a85e6b6ac462bb3b5eb7f7b8e9878db6c8189346b63b9b5ab3e0c6` |
| `artifacts/fold5/artifact_manifest.json` | 1124 | `da1a8a43d181657dfda12000a5c85f3a53c6f8cd878002b8200f8a9fabc5df33` |
| `artifacts/fold5/payload.json` | 12690 | `a3e8dd42716ed7567c60d3d194612150cb617313bf3300e5f50d299e2d901a90` |
| `artifacts/fold6/arrays.npz` | 9008203 | `6f8259fff3769069a987f55e4ae4c70807edd5bfa715a205c4780125f7786465` |
| `artifacts/fold6/artifact_manifest.json` | 1124 | `15dda9e44608c1a31859af9cb7f6833bd92523779e44a8741e073e355ce45a85` |
| `artifacts/fold6/payload.json` | 12807 | `b56517d661c7709c0fa6289c5ec9aa7e0817234c966e78f47f818887cd988275` |
| `development-evaluation-summary.json` | 339243 | `6d24552890a2575d9d4332991b4bcc801f7b0ec8bf1e177bcacbfd6e5def8dcd` |
| `fit-fold5.json` | 3153 | `33774582fea0efe11e89c062069d078b54cb32c3d5d2ea13eb69336db3efc8dd` |
| `fit-fold6.json` | 3149 | `904edf7a53ddcdb32f55a92ea9b27ba42a4c32aee1831d104065437c52eb7bb2` |
| `handoff-__main__.py.diff` | 4164 | `9eb1ff3e18d8207fb6fce10ac197ff5f5f1ddf129c009b3d1b04dcab01cfa4f0` |
| `shared-replay-integration.json` | 13967 | `bc1336d6f1623a4528e91b3d47da6570179535cd2079c6e6f0f0752e0104ba2d` |
| `synthetic-audit.json` | 5668 | `7f49ae2dd9de3ba4d535b0eb72922015699e6b3461cddd03a7e01fd64a449ffd` |
| `task8-export/cases.jsonl.gz` | 822296 | `bb8027663541c34559e75b514a2aee80dc94c869ad0fbbd9d736e55fd1576edc` |
| `task8-export/development_lines.npz` | 14604525 | `d9533ad4439b33bc150c3bc74d3d131eda3c6d0d268d9c68895a6e5642273bd6` |
| `task8-export/manifest.json` | 7062 | `238b5ef247ffaa08dc60e972ef29db27e581dcbde62efdfadfc27c56439a5f23` |
| `tuning-summary.json` | 36658 | `8a8f692fc38f1f31cd6b1533d6356e836cdefabe41a3ac721e308f31d35e244f` |
| `verification.json` | 12255 | `9f5f975b3f7670524d9fc75bb69c002ae700067be171cc1f8f984bf157aaed18` |

## Exact commands and verification results

All commands run from the track copy with the pinned env and limited threads (`OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2`, abbreviated `PY` below for `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python`), `DS=/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-p2-shared-20261220-073300/dataset/full_prepared`, `ART=implementation/artifacts/part-2-task-3-forest-weighted-box-scores-20261220-144814`:

1. Synthetic audit and rerun:
   - `PY -m fantasy_projections ml forest-synthetic-audit --output $ART/synthetic-audit.json` → exit 0; `passed=true`; 20/20 checks; 8 evidence keys. Re-run to `/tmp/opencode/p2-t3-audit-rerun.json` was byte-identical (`cmp` identical; SHA `7f49ae2d...`).
2. Tuning (four configs, folds 5+6, 160 draws):
   - `PY -m fantasy_projections ml forest-tune --input $DS --folds 5,6 --draw-count 160 --output $ART/tuning-summary.json` → exit 0 in 2,151.4 s; 4 results, ranked, `selectedConfig={"maxDepth":12,"maxFeatures":0.75,"minSamplesLeaf":25,"nEstimators":200,"nJobs":2,"randomState":20261220}`; tuning progress saved atomically after each config.
3. Honest fits saved for final config (folds 5, 6):
   - `PY -m fantasy_projections ml forest-fit --input $DS --fold 5 --artifact-dir $ART/artifacts/fold5 --max-depth 12 --min-samples-leaf 25 --n-estimators 200 --max-features 0.75 --seed 20261220 --n-jobs 2 --output $ART/fit-fold5.json` → exit 0, fitId `07eb9ad1...`, fit 310.6 s, cutoff 2026-09-30, artifact 8,745,920 B.
   - `PY -m fantasy_projections ml forest-fit --input $DS --fold 6 --artifact-dir $ART/artifacts/fold6 --max-depth 12 --min-samples-leaf 25 --n-estimators 200 --max-features 0.75 --seed 20261220 --n-jobs 2 --output $ART/fit-fold6.json` → exit 0, fitId `7127dca9...`, fit 284.1 s, cutoff 2026-10-28, artifact 9,022,134 B.
4. Final paired development replay + export:
   - `PY -m fantasy_projections ml forest-replay --input $DS --folds 5,6 --draw-count 320 --bootstrap-replicates 1000 --artifact-dir $ART/artifacts --export-dir $ART/task8-export --export-draw-count 320 --max-depth 12 --min-samples-leaf 25 --n-estimators 200 --max-features 0.75 --seed 20261220 --n-jobs 2 --verbose --output $ART/development-evaluation-summary.json` → exit 0 in 75.1 s; reloaded saved matching-config artifacts (no refit); wrote summary and export (createdAtUtc 2026-12-20T15:23:13Z); stderr `fold 6 artifact saved ... / fold 6 evaluation 52.1s` (artifact verification/save bookkeeping); compact JSON stdout; export `verify_development_export.verified=true`.
5. Shared replay integration smoke (`mr.run_replay` with saved fold5 artifact, fold 5, `draw_count=40`, `fit=False`, `bootstrap_replicates=20`) → accepted; 6,660 evaluation cases, 6,629 usable/31 fallback, 4,593 scored/1,531 outcomes, thresholds `[10.6, 16.5, 19.95, 22.35]`, validation accepted in 27.3 s; saved compact summary `$ART/shared-replay-integration.json`.
6. Tests / compile / fixture:
   - `PY -m unittest fantasy_projections.test_projections fantasy_projections.test_form fantasy_projections.test_replay_origin fantasy_projections.test_thresholds fantasy_projections.test_advanced_stats fantasy_projections.test_lead_calibration fantasy_projections.test_form_replay fantasy_projections.test_ml_features fantasy_projections.test_ml_replay fantasy_projections.test_ml_forest` → `Ran 343 tests in 16.462s`, `OK` (324 baseline + 19 new).
   - `PY -m unittest fantasy_projections.test_ml_forest -v` → `Ran 19 tests in 1.385s`, `OK` (all 19).
   - `PY -m py_compile fantasy_projections/ml_forest.py fantasy_projections/test_ml_forest.py fantasy_projections/__main__.py` → exit 0 (`PY_COMPILE_OK`).
   - `PY -m fantasy_projections ml validate-fixture --file fantasy_projections/fixtures/part2_task1/feature_fixture.json` → exit 0; `valid=true`, fixtureVersion `part2-task1-fixture-1`, contractVersion `part2-task1-shared-contract-1`, 5 target dates, scenarios `dnp`, `future_correction`, `sparse_player`, `status_override`, `trade`.
7. Independent artifact verification (`/tmp/opencode/p2-t3-verify.py`, temporary cleaned after use) wrote `$ART/verification.json`: `allChecksPassed=true`, 20/20 checks true (strict JSON for all `.json`; canonical export manifest hash; manifest files bytes/SHA; export metadata/fit IDs; `verify_development_export` match; synthetic audit 20 checks; tuning 4 configs/selected match; fit CLI JSON matches summary; fold artifact manifest/load/identity/config/no-pickle; export fit IDs match loaded artifacts; shared replay integration; DB hash unchanged; plan untouched vs main; shared contract files byte-identical). Strict JSON validation passed for all 12 `.json` files under artifact root. `sha256sum -c $ART/SHA256SUMS` passed all 17 entries.
8. Shared handoff integrity and patch dry run:
   - Read-only `(cd shared && sha256sum -c SHA256SUMS)` → exit 0, 45 entries OK.
   - `patch -p1` of `handoff-__main__.py.diff` against a temp copy of shared `code/__main__.py` under `/tmp/opencode/p2-t3-patch-test` (cleaned) → applied cleanly, result SHA-256 `90451ff14790075e3e22f0427aca7ab4f55f1e7267cecae4eebc9915a4af57d5` equal to track `__main__.py`.
   - `sha256sum data/player-projections.sqlite3` → `773fa1f4f08cc8210842f5dff3a146994655d67ce6ea27f05dbd2e26f06bcfde` (unchanged). Plan hash `bba598da82bb3c50c84c640a1a01f453e49cc61c33c47ededc942d5c3e27b63e`.
9. Cleanup: all `/tmp/opencode/p2-t3-*` scratch (extraction/verification scripts, tables, logs, audit rerun, patch test, old replay stdout) removed; durable output is only under the track copy `implementation/` and the three changed/new source/test files. No bulky raw draw caches or sklearn pickle files were written.

## Remaining work / handoff checklist

1. **Integration owner:** apply `handoff-__main__.py.diff` to the integration copy `fantasy_projections/__main__.py` (or reproduce track file), copy `ml_forest.py`, `test_ml_forest.py`, the compact artifact directory and this report; do not modify shared `ml_features.py`/`ml_replay.py`. Run full suite, `ml validate-fixture`, shared replay smoke and task 8 validation in the integration copy.
2. **Task 8:** load `task8-export/manifest.json` and verify canonical hash/files and fit identities; construct matched common out-of-fold cohorts with tasks 2 and 7; compare forest/blend/raw including fallbacks graded separately; fit simplex CRPS weights with penalty lambda; compute 2,000-replicate paired week-block bootstrap and subgroup gates; score whole lines under selected league config using `lineTable`/`lineScoresPrimary`/`lineScoresAlternate` (override rule applied externally). Candidate remains experimental/inactive until gates pass on a fresh untouched confirmation block.
3. **Optional future work:** refit production artifact on all available training history at integration; consider calibration/shrinkage to reduce overprediction and interval width; acquire fresh untouched holdout data; investigate zero-history calibration and established-player sharpness; keep default forecast/service unchanged in this task.

**Verification status:** all work was performed and verified on the isolated temporary track copy with its own unchanged SQLite database; nothing was deployed live, merged into main/integration, or activated as a default. This report is durable at `implementation/part-2-task-3-forest-weighted-box-scores-20261220-154023.md`; artifact hashes are recorded above and in `implementation/artifacts/part-2-task-3-forest-weighted-box-scores-20261220-144814/SHA256SUMS`.
