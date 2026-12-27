# Part II task 2 — direct gradient-boosted fantasy-score quantile model

- **Report UTC timestamp:** `2026-12-20T16:17:31Z` (`20261220-161731`)
- **Track copy:** `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-track-p2-t2-20261220-073300`
- **Shared read-only inputs:** `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-p2-shared-20261220-073300` (`dataset/full_prepared`, `reports/full_split_manifest.json`, `code/ml_features.py`, `code/ml_replay.py`)
- **Candidate:** `direct_gbdt_score_quantile` / `part2-task2-direct-quantile-1`
- **Status:** experimental task 2 implementation, tuning, calibration, replay, diagnostics and task 8 handoff completed; candidate **inactive/not promoted**; default simulator and all production defaults unchanged; task 8 activation gate not run
- **Track DB:** `data/player-projections.sqlite3` — SHA-256 `773fa1f4f08cc8210842f5dff3a146994655d67ce6ea27f05dbd2e26f06bcfde` (`77225984` bytes, read-only use only, unchanged)
- **Plan file (track copy identical to main):** SHA-256 `bba598da82bb3c50c84c640a1a01f453e49cc61c33c47ededc942d5c3e27b63e` — not edited

## Outcome

Part II task 2 is implemented and verified in the isolated track. It adds an experimental score-only direct quantile forecaster (`ml_direct.py`), 18 targeted tests (`test_ml_direct.py`), additive lazy CLI commands in `__main__.py`, a completed 2×2 tuning study on earlier rolling folds 1–4 only, an earlier-block PIT calibration fitted from folds 1–4 out-of-fold predictions only, raw and calibrated development-fold replays for folds 5 and 6, full 23-quantile diagnostics, a bounded descriptive simulator comparison, and a compact shared-ready development score-draws artifact for task 8.

All tests pass: **18/18 targeted new tests**, **342/342 full suite** (324 existing baseline tests + 18 new tests). `py_compile`, strict JSON finiteness checks on all 17 generated JSON files, artifact manifest/readback checks, and invariant hashes pass. Nothing was written to the main project, shared directory, other tracks or frozen baselines.

Key empirical result: direct raw candidate improves CRPS and strict-beat Brier versus the rolling recent-score empirical baseline in fold 6 (CRPS −0.2368, week-block 95% CI [−0.3107,−0.1630]; Brier −0.0072, CI [−0.0097,−0.0049]), but is not better than the baseline in the shorter fold 5 (CRPS +0.0503, CI [−0.0480,+0.1074]; Brier −0.0050, CI [−0.0071,−0.0038]). Raw slightly beats calibrated on CRPS/Brier in both folds; calibration moves coverage closer to nominal 50%/80% at wider intervals. The bounded simulator comparison is descriptive only (1,268 cases, 7 week blocks, retrospective prefix-calibrated production path) and is **not** the task 8 gate. The candidate remains experimental and inactive.

## Scope and frozen contract

- **Task:** plan Part II task 2, direct gradient-boosted fantasy-score quantile model, using only shared Part II task 1 point-in-time features.
- **Target:** verified played-game FPTS scored under the selected league/scoring version: league `1411448359499075584`, primary scoringVersion `37f110a6426b573b`, canonical primary scoring weights (Sleeper including bonuses/double-double/triple-double, fouls/technical/flagrant/field-goal-miss penalties). Negative and fractional FPTS are retained. No availability target is trained; DNP/unplayed outcomes are never imputed as zero and never enter training outcomes. DNP rows remain excluded from played-model training; fallback zero score draws are an explicit inference fallback only.
- **Features:** shared feature level `core_plus_matchup_role_quarter`, 262 selected columns = contiguous prefix `0..261` of the 283-column task 1 vector via `ml_features.FEATURE_INDEX`; featureVersion `pit-ml-features-1`; featureColumnsSha256 `f611dd0990e71aca77ea0bc86e6b3c210278b19075e5d95e17d3ab60972113ef`; required incoming vector length 283 with declared length/hash validation when present.
- **No forbidden predictors:** only task 1 features are used; no target outcome, box score, target minutes, player-ID one-hot or proprietary feature enters prediction.
- **Development-only tuning/selection:** tuning, configuration choice and calibration use earlier folds 1–4 / dates before development (through `2026-04-12`). Development folds 5–6 and reserved_diagnostic were not used to choose settings or calibration knots. No prospective case is available; all evaluation is retrospective.

## Frozen environment, data and split counts

- **Interpreter:** `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python`; Python `3.14.10`, NumPy `2.5.5`, SciPy `1.18.1`, scikit-learn `1.10.0`, PyArrow `26.0.1`.
- **Thread cap:** `OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2`; `n_jobs` not enabled above 2.
- **Shared dataset:** `../fantasy-projections-p2-shared-20261220-073300/dataset/full_prepared`; manifest file SHA-256 `a8614d05e43d4a95332182bb51cdac117fd35ba358cc35909cef03026843eb5b`, canonical manifest SHA-256 `f5e672983d6868b910cc8deed120aead98f7b65ce6d21a3905d4db24ec700fe6`.
- **Shared split manifest:** `reports/full_split_manifest.json` file SHA-256 `969a3343aef1eb4cfd98475bc5452d48108adcc50b2b9172b5ee47ab16bae12c`.
- **Dataset totals:** 127,638 cases / 42,546 outcomes / 283 feature columns.
- **Declared splits (chronological):**

| Split | Cases | Outcomes | Played outcomes | Dates | Use here |
| --- | ---: | ---: | ---: | --- | --- |
| `training` | 96,501 | 32,167 | 26,649 | 2025-10-21..2026-04-12 (164 dates) | Fits folds 1–5; tuning/OOF folds 1–4; calibration |
| `development` | 25,047 | 8,349 | 6,728 | 2026-10-20..2026-11-30 (40 dates) | Fold 5/6 evaluation and task 8 dev export |
| `reserved_diagnostic` | 6,090 | 2,030 | 1,707 | 2026-12-01..2026-12-15 (13 dates) | Not used |

- **Rolling folds used:** fold 1 train cutoff `2025-12-31`, validation `2026-01-01..2026-01-28` (16,398 cases / 5,466 outcomes); fold 2 cutoff `2026-01-28`, validation `2026-01-29..2026-02-25` (13,167 / 4,389); fold 3 cutoff `2026-02-25`, validation `2026-02-26..2026-03-25` (17,025); fold 4 cutoff `2026-03-25`, declared validation `2026-03-26..2026-04-30`, actual data through `2026-04-12` (11,112); fold 5 cutoff `2026-09-30`, declared validation `2026-10-01..2026-10-28`, actual development cases `2026-10-20..2026-10-28` (6,660 cases / 2,220 outcomes); fold 6 cutoff `2026-10-28`, validation `2026-10-29..2026-11-30` (18,387 cases / 6,129 outcomes). OOF calibration records per fold 1–4: 13,445 / 10,796 / 13,805 / 8,937 = 46,983.

## Tuning (earlier folds 1–4 only)

- **Protocol:** separate `HistGradientBoostingRegressor(loss="quantile", quantile=q)` for each q in the 23-point grid `.01,.025,.05,.10,.15,.20,.25,.30,.35,.40,.45,.50,.55,.60,.65,.70,.75,.80,.85,.90,.95,.975,.99`; fixed `learning_rate=0.05`, `max_iter=200`, `l2_regularization=1.0`, fixed seed `20261220`, `early_stopping=False`; tuning grid is full 2×2 of `max_leaf_nodes ∈ {15,31}` × `min_samples_leaf ∈ {40,80}` at `max_iter=200`.
- **Sample weights:** each case uses the shared `caseWeight` (1/3 per origin) as `sample_weight`; for outcomes with all three origins present total weight is 1.0. Missing-origin outcomes retain their observed available-origin weight; no weight renormalization was invented. Outcome weight summaries are recorded in fit artifacts.
- **Metric and selection:** case-weight-weighted pinball loss over tuning quantiles `.10,.25,.50,.75,.90`, equally averaged across folds 1–4 and across the five tuning quantiles; ties break to smaller `max_leaf_nodes` then smaller `min_samples_leaf`. Pooled weighted pinball across folds is reported as a sensitivity check, not the selector. Development folds 5–6 and evaluation outcomes were not used (`developmentFoldOutcomesUsed=false` in `tuning.json`).

| Rank | max_leaf_nodes | min_samples_leaf | Overall mean pinball | Pooled weighted pinball | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fit seconds (4 folds) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **1 (selected)** | **15** | **80** | **1.536189294** | **1.525306723** | 1.462948 | 1.541811 | 1.496835 | 1.643163 | 103.939 |
| 2 | 31 | 80 | 1.544176809 | 1.533178355 | 1.471849 | 1.551664 | 1.502147 | 1.651048 | 153.947 |
| 3 | 15 | 40 | 1.549930235 | 1.541101903 | 1.462105 | 1.543356 | 1.548565 | 1.645694 | 102.987 |
| 4 | 31 | 40 | 1.552601418 | 1.543314568 | 1.473256 | 1.549465 | 1.537645 | 1.650039 | 134.528 |

- **Selected setting for all 23 quantiles:** `max_leaf_nodes=15`, `min_samples_leaf=80`; final config hash `ef420e53e97b3601bd37ad67450762b38eec0613b33d51bcf6c21f62205ba23c`. The pooled sensitivity ranking agrees with the equal-fold selector.
- **Tuning artifact:** `artifacts/part2_task2/tuning.json` — SHA-256 `0f08ac3cefddc4cad4213c14c6d819cc8fe22f5df8e1bfcd11a9a3195a56ef80`.

## Training eligibility, fit artifacts and coverage

Training keeps only cases with a verified played outcome, a complete valid box line scorable under the selected weights (`outcome_line_for_scoring`/`score_outcome` non-null), `coverage.usableForPlayedModeling is not False`, no official status override at case or coverage level, and a valid feature vector (length ≥283, declared length consistent, matching feature hash if present, at least one finite selected feature). Rows are not dropped solely because of coverage status fallback labels or 2025-26 `scheduled_tipoff_unknown`. Excluded cases are reported by reason (`outcome_not_played`, `coverage_unusable_for_played_modeling`).

| Fit | Input cases / outcomes | Eligible cases / distinct outcomes | Excluded cases | Eligible dates | Weight sum | Outcome weight min/mean/max | Target FPTS min/max | Nodes (23×200 trees) | Serialization max abs diff |
| --- | --- | --- | --- | --- | ---: | --- | --- | ---: | ---: |
| Fold 5 raw (cutoff 2026-09-30) | 96,501 / 32,167 | 76,160 / 26,035 | 3,787 coverage-unusable; 16,554 not played | 2025-10-23..2026-04-12 | 25,386.6667 | 1/3 / 0.975098 / 1.0 | −2.65..66.55 | 133,400 | 4.263e-14 |
| Fold 6 raw (cutoff 2026-10-28) | 103,161 / 34,387 | 80,415 / 27,507 | 4,125 coverage-unusable; 18,621 not played | 2025-10-23..2026-10-28 | 26,805.0 | 1/3 / 0.974479 / 1.0 | −2.65..66.55 | 133,400 | 5.684e-14 |

- **Raw fold artifacts:** flat-tree `.npz` + JSON payload + manifest saved through `ml_replay.save_artifact`; load/tamper/read-only checks pass. Verification compares flattened tree inference against `HistGradientBoostingRegressor.predict` on 12 training samples with tolerance `1e-6` (observed max diff above). Fold 6 has 64,400 internal nodes; sklearn emitted 71 `+inf` internal thresholds for missingness-only splits. These are preserved and documented in `artifactLayout.thresholdRule` with literal evaluation (`finite x <= +inf` goes left; missing follows `missingLeft`); NaN thresholds are still rejected.
- **Fold 6 metadata correction:** the original fold 6 payload had `sourceVersions.trainingSplit` pointing at the full training end rather than fold cutoff. It was refit at final code; `trainingSplit` is now `["2025-10-21","2026-10-28"]` matching cutoff and input date range. Fold 6 tree arrays were unchanged by the metadata fix; fold 5 already had `["2025-10-21","2026-09-30"]`. Fold 5 raw and fold 5 fit summaries were unchanged.
- **No raw box lines or minutes:** artifacts and candidate outputs are score-only; `boxScoreDraws`, `minutesDraws` and raw box arrays are never emitted. Candidate predictions include `candidateId`, `candidateVersion`, `league`, `scoringVersion`, `featureVersion`, `origin`, `gameId`, `playerId`, `forecastBasis`, `coverage`, `trainingCutoff`, `sourceVersions`, `seed`, `fallback`, `scoreDraws` and `diagnostics` (quantile grid, crossing/equal diagnostics, interpolation/tail/rounding/tie/calibration fields). `diag`/coverage reasons identify fallback status.
- **Scoring isolation:** fit rejects mismatched training scoringVersion/weights; predict and replay reject rescoring with different weights/scoringVersion with `ValueError`; altered league rules are never silently blended.
- **Explicit fallback:** unfitted/empty-fit, missing/invalid features or columns, coverage unusable, official status override, future-target-date `targetDate <= trainingCutoff`, feature-version/schema mismatch, or scoring-invalid output produce tagged zero-draw score-only fallback (`fallback=true`, `forecastBasis="direct_gbdt_quantile_fallback"`, coverage status/reason) rather than invented scores. Fallback zero draws are never DNP training labels.

| Artifact | File | SHA-256 | Size (bytes) |
| --- | --- | --- | ---: |
| Fold 5 raw | `artifacts/part2_task2/fold5-raw/arrays.npz` | `147b892912c691d4484c8e063740ca75ebdf657d254edd41ebeb0902a05c4407` | 1,710,559 |
| Fold 5 raw | `artifacts/part2_task2/fold5-raw/payload.json` | `e7dcadbf399f37fbe76cf12f263b5c96abd345a871248e429efa5808215ec030` | 12,170 |
| Fold 5 raw | `artifacts/part2_task2/fold5-raw/artifact_manifest.json` | file `e09a9316663c550f33b5407e37f556b1f19e3366889d1465c2a7e3a5b2dffa51`; canonical `bd93337ceea03d82e6f04911a06650ddb6da92f793280316f08c26141029e78d` | 1,627 |
| Fold 5 raw | `artifacts/part2_task2/fold5-fit-summary.json` | `c3e7b975a1c25a3f790ac457a1e019850609a58fd83e9fd8f97db73342526a79` | 4,300 |
| Fold 6 raw | `artifacts/part2_task2/fold6-raw/arrays.npz` | `338df68650a9d4c91745a07ed6c349bafeafdb3a1c867f2c33efc68bf85f3f8c` | 1,710,597 |
| Fold 6 raw | `artifacts/part2_task2/fold6-raw/payload.json` | `828d1f7a99b3c4bc8e4b9a1f9fad45f2cafad5523b7eb0dca4f0999fd6323b02` | 12,166 |
| Fold 6 raw | `artifacts/part2_task2/fold6-raw/artifact_manifest.json` | file `42de5b6802abac28e4664890720543f233242eb3a7d3d3a68944362d0f4cd3f4`; canonical `4181861ddac803c860c0f1f49bf73c8a00f29da1284130169ff0e026117f2924` | 1,627 |
| Fold 6 raw | `artifacts/part2_task2/fold6-fit-summary.json` | `724c90e346e7b0cc27267470ff7698b2e1c3d3c4afe93689e3c7bb79d8d0ceda` | 4,291 |

(Manifest file SHA is raw file bytes; canonical manifest SHA is `ml_replay.canonical_sha256` over manifest fields excluding `manifestSha256`, matching the embedded `manifestSha256` in each manifest.)

## Distribution construction, calibration and metadata

- **Predicted quantiles:** 23 grid quantiles per case from 23 separately fitted HGB models. Raw forest outputs are sorted ascending (monotone rearrangement) before inverse-CDF construction. Crossing diagnostics on the unsorted forest outputs are retained (count, max adjacent violation, equal adjacent pairs); sorting does not erase the diagnostic.
- **Draw grid / inverse CDF:** for N draws use midpoint probabilities `u_i=(i+0.5)/N`, map linearly between adjacent sorted grid quantiles; outside the `.01/.99` grid hold the `.01`/`.99` values flat (explicit tail approximation: extreme tails are not extrapolated). Draws are deterministic given N and the probability grid; seed is recorded/validated and does not perturb the grid. No negative FPTS truncation is applied. Interpolated score draws are explicitly score-only and are not claimed to be a coherent NBA box score.
- **Scoring precision and strict beat:** predictions and actual FPTS are quantized to `0.01` using `ROUND_HALF_UP` (`half away from zero`, matching scorer `model.score` two-decimal rounding). Strict beat threshold uses `>`: `FPTS > threshold` wins; an exact tie such as `22.00` vs threshold `22` does not beat. Threshold probabilities are monotone non-increasing in threshold.
- **Earlier-block PIT calibration:** calibration artifact `artifacts/part2_task2/calibration.json` (file SHA `e3fca278dd184a6377b4c7c44b775d292404562e9af34267581dea8063055a41`; canonical JSON SHA `73e1b9a97dff375237d4ce39d00c0783faf0c973630389d944fcd671f15ac1e8`). It uses only folds 1–4 out-of-fold records: 46,983 records / 15,721 distinct outcomes / weight sum 15,661.0, targets `2026-01-01..2026-04-12`, `evaluationOutcomesUsed=false`, ignored-after-through-date 0, evaluation-date exclusions 0. The map is `Q_cal(u)=Q_raw(H^{-1}(u))` with `U=F_raw(Y)` from earlier-block OOF predictions and `H` the weighted empirical CDF of U; `H^{-1}` is stored as 1001 knots on `[0,1]` (knots SHA `cfd0e4f607ca9dd2e5cda76539c1ec0629188cd22bb4dbaab03d4be25c2c372b`; probability grid SHA `f507c0b923b88d8bb2bcd38b7810c83c65051845157aea452971570c5069d134`), clamped at observed PIT ends, with Q_raw clamped at `.01/.99`.
- **PIT summary (weighted earlier OOF):** mean `0.500912`, std `0.300808`, p05 `0.037371`, p25 `0.232815`, p50 `0.505229`, p75 `0.763866`, p95 `0.963501`. Calibration and evaluation replay validate the inverse map and never calibrate on evaluation outcomes.
- **Evaluation replays apply calibration in memory only:** raw artifacts remain `calibration.mode="none"`; calibrated replays pass `--calibration-json` and record `appliedCalibration`. Fold 5/6 calibration used folds 1–4 OOF dated before development, never fold 5/6 outcomes.

## Development replay results

### Cohort and threshold counts

| Fold / span | Eval cases | Scored played | Distinct scored outcomes | Usable scored (distinct / weight) | Fallback scored (distinct / weight) | Non-played excl. | Fallback predictions (reason) | Thresholds [q50,q75,q85,q90] | Prior outcome source | Week / date blocks |
| --- | ---: | ---: | ---: | --- | --- | ---: | --- | --- | ---: | --- |
| Fold 5 / actual 2026-10-20..10-28 | 6,660 | 4,593 | 1,531 | 4,255 (1,472 / 1,418.33) | 338 (173 / 112.67) | 2,067 | 774 (`coverage_unusable_for_played_modeling`) | [10.6, 16.5, 19.95, 22.35] | 26,649 through 2026-09-30 | 2 / 9 |
| Fold 6 / 2026-10-29..11-30 | 18,387 | 15,591 | 5,197 | 15,521 (5,186 / 5,173.67) | 70 (40 / 23.33) | 2,796 | 126 (`coverage_unusable_for_played_modeling`) | [10.55, 16.5, 19.9, 22.31] | 28,180 through 2026-10-28 | 6 / 31 |

No status-override cases occurred in folds 5–6. All 4 replay outputs use 1,000 deterministic draws per case, 1,000 paired bootstrap replicates, seed `20261220`, summary-only raw storage (`rawStorage.mode="none_summary_only"`), canonical league `1411448359499075584`, and scoringVersion `37f110a6426b573b`.

### Pooled scored metrics (fallback included), raw vs earlier-block PIT calibration vs rolling recent-score baseline

Shared replay metrics are case-weight-weighted over all scored played cases (fallback zero draws included); values in parentheses for differences are 95% paired week-block bootstrap CIs (candidate minus baseline; lower is better for CRPS/Brier/Pinball and signed P10/P90 error is q−y). `Cov` is empirical interval coverage; `Width` is interval width in FPTS.

**Fold 5** (4,593 cases / 1,531 distinct outcomes / weight 1,531.0):

| Metric | Baseline | Raw | Raw − baseline [95% CI] | Calibrated | Cal − baseline [95% CI] |
| --- | ---: | ---: | --- | ---: | --- |
| CRPS | 3.6169 | 3.6672 | +0.0503 [−0.0480, +0.1074] | 3.6748 | +0.0579 [−0.0381, +0.1136] |
| Strict-beat Brier | 0.1242 | 0.1192 | −0.0050 [−0.0071, −0.0038] | 0.1201 | −0.0042 [−0.0062, −0.0030] |
| Coverage50 | 0.4065 | 0.4422 | +0.0357 [+0.0308, +0.0385] | 0.4746 | +0.0681 [+0.0652, +0.0698] |
| Coverage80 | 0.6976 | 0.7278 | +0.0303 [+0.0234, +0.0421] | 0.7562 | +0.0586 [+0.0488, +0.0753] |
| Width50 | 7.4886 | 7.5882 | +0.0995 [+0.0201, +0.2364] | 8.0866 | +0.5980 [+0.5054, +0.7576] |
| Width80 | 13.8278 | 14.0290 | +0.2013 [−0.1508, +0.8083] | 15.2040 | +1.3762 [+1.0205, +1.9894] |
| P10 error (q10−y) | −4.7772 | −5.8231 | −1.0459 [−1.1623, −0.8454] | −6.1588 | −1.3816 [−1.4796, −1.2127] |
| P90 error (q90−y) | 9.0506 | 8.2059 | −0.8447 [−1.3131, −0.0370] | 9.0452 | −0.0054 [−0.4591, +0.7768] |
| Pinball q10 | 4.0341 | 3.6438 | −0.3904 [−0.5279, −0.1532] | 3.8013 | −0.2328 [−0.3708, +0.0051] |
| Pinball q50 | 3.3031 | 3.3615 | +0.0584 [+0.0510, +0.0712] | 3.4756 | +0.1726 [+0.1636, +0.1880] |
| Pinball q90 | 2.5720 | 3.0792 | +0.5072 [+0.2956, +0.6299] | 3.1499 | +0.5780 [+0.3710, +0.6980] |

**Fold 6** (15,591 cases / 5,197 distinct outcomes / weight 5,197.0):

| Metric | Baseline | Raw | Raw − baseline [95% CI] | Calibrated | Cal − baseline [95% CI] |
| --- | ---: | ---: | --- | ---: | --- |
| CRPS | 3.2844 | 3.0477 | −0.2368 [−0.3107, −0.1630] | 3.0502 | −0.2343 [−0.3100, −0.1588] |
| Strict-beat Brier | 0.1119 | 0.1047 | −0.0072 [−0.0097, −0.0049] | 0.1050 | −0.0070 [−0.0094, −0.0046] |
| Coverage50 | 0.4624 | 0.4820 | +0.0196 [+0.0135, +0.0301] | 0.5118 | +0.0493 [+0.0431, +0.0585] |
| Coverage80 | 0.7356 | 0.7727 | +0.0371 [+0.0234, +0.0501] | 0.8125 | +0.0769 [+0.0625, +0.0885] |
| Width50 | 7.2260 | 7.1168 | −0.1092 [−0.1595, −0.0349] | 7.6566 | +0.4305 [+0.3847, +0.5006] |
| Width80 | 13.5596 | 13.1982 | −0.3614 [−0.4564, −0.2316] | 14.4483 | +0.8887 [+0.7936, +1.0159] |
| P10 error (q10−y) | −5.7439 | −6.1568 | −0.4129 [−0.5246, −0.3315] | −6.5984 | −0.8544 [−0.9571, −0.7788] |
| P90 error (q90−y) | 7.8157 | 7.0414 | −0.7743 [−0.8592, −0.7063] | 7.8500 | +0.0343 [−0.0487, +0.1040] |
| Pinball q10 | 3.3077 | 3.0124 | −0.2953 [−0.3525, −0.2280] | 3.1579 | −0.1498 [−0.2070, −0.0829] |
| Pinball q50 | 3.0706 | 2.9797 | −0.0909 [−0.1149, −0.0609] | 3.0874 | +0.0168 [−0.0078, +0.0475] |
| Pinball q90 | 2.8335 | 2.9470 | +0.1136 [+0.0981, +0.1339] | 3.0169 | +0.1835 [+0.1692, +0.2026] |

- Replay JSONs:
  - `artifacts/part2_task2/fold5-raw-replay.json` — SHA-256 `3b6aa4e6e56198d57fd93f1edfffc984d453a1c88502433d62dee8e8e536982d`
  - `artifacts/part2_task2/fold5-calibrated-replay.json` — SHA-256 `45d3dbfe05c07c784b93cc49b0663f6888cdd876806cf5283ac004ebf6035db9`
  - `artifacts/part2_task2/fold6-raw-replay.json` — SHA-256 `a81d9db0fd7160a71f9cb938192ed999ff67808d126ca2c234702728d921bbd9`
  - `artifacts/part2_task2/fold6-calibrated-replay.json` — SHA-256 `230c8eae86823d21239576cee04d8d6186411cbe55a13d5bd6b28c55d4bb74d0`
  - All four were re-run at final code; the only change relative to the prior replay summaries was populating top-level `league` with `1411448359499075584` for rolling-fold CLI replays. Metrics, CIs and other fields were identical.

### Model-only usable subgroup and explicit fallback rows

| Fold / group | Cases | Distinct outcomes | Weight sum | CRPS | Brier | Cov50 / Cov80 | Width50 / Width80 | P10 / P90 signed error |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| Fold 5 usable raw | 4,255 | 1,472 | 1,418.33 | 3.3639 | 0.1175 | 0.4719 / 0.7803 | 8.1909 / 15.1434 | −5.6931 / 9.4503 |
| Fold 5 usable calibrated | 4,255 | 1,472 | 1,418.33 | 3.3722 | 0.1184 | 0.5069 / 0.8108 | 8.7290 / 16.4117 | −6.0554 / 10.3563 |
| Fold 5 fallback (zero draws, raw=cal) | 338 | 173 | 112.67 | 7.4848 | 0.1405 | 0.0680 / 0.0680 | 0 / 0 | −7.4599 / −7.4599 |
| Fold 6 usable raw | 15,521 | 5,186 | 5,173.67 | 3.0457 | 0.1049 | 0.4835 / 0.7755 | 7.1489 / 13.2577 | −6.1692 / 7.0885 |
| Fold 6 usable calibrated | 15,521 | 5,186 | 5,173.67 | 3.0482 | 0.1052 | 0.5134 / 0.8154 | 7.6911 / 14.5135 | −6.6128 / 7.9007 |
| Fold 6 fallback (zero draws, raw=cal) | 70 | 40 | 23.33 | 3.4836 | 0.0464 | 0.1571 / 0.1571 | 0 / 0 | −3.4050 / −3.4050 |

Fallback zero draws are tagged explicitly, scored in pooled replay, and are not trained availability/DNP-zero labels. Coverage-unusable fallback cases exist in both folds (774 and 126 predictions); separable usable model metrics above are reported for transparency.

### Thin-history / established-player subgroups (usable raw model)

| Fold / historyBucket | Cases | Distinct outcomes | Weight | CRPS | Brier | Cov50 / Cov80 | Width50 / Width80 | P10 / P90 signed error |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| Fold 5 `sparse_1_4` | 217 | 129 | 72.33 | 2.6009 | 0.0734 | 0.5392 / 0.8203 | 6.930 / 13.010 | −5.661 / 7.348 |
| Fold 5 `developing_5_19` | 206 | 74 | 68.67 | 3.9337 | 0.1356 | 0.4417 / 0.7087 | 8.880 / 15.862 | −5.606 / 10.256 |
| Fold 5 `established_20_plus` | 3,832 | 1,280 | 1,277.33 | 3.3765 | 0.1191 | 0.4697 / 0.7818 | 8.225 / 15.226 | −5.700 / 9.526 |
| Fold 6 `sparse_1_4` | 492 | 240 | 164.00 | 2.5151 | 0.0521 | 0.5041 / 0.7846 | 5.848 / 11.025 | −4.530 / 6.494 |
| Fold 6 `developing_5_19` | 1,721 | 650 | 573.67 | 2.7639 | 0.0885 | 0.4974 / 0.7943 | 6.749 / 12.592 | −5.755 / 6.837 |
| Fold 6 `established_20_plus` | 13,308 | 4,455 | 4,436.00 | 3.1018 | 0.1090 | 0.4809 / 0.7727 | 7.249 / 13.426 | −6.283 / 7.143 |

Calibrated subgroup metrics are in the replay JSON `strata.usable.historyBucket`; calibration improves interval coverage in each bucket while slightly increasing CRPS and widths (e.g., Fold 6 `established_20_plus` CRPS 3.1040, coverage 0.5112/0.8131). Role and lead buckets are also present in `strata.usable`. Sparse players remain usable predictions (not failed fallback) and show lower CRPS/Brier than established players here, with small sample counts; no subgroup claim is made.

### Strict-beat odds and Brier by frozen threshold (usable direct model)

Thresholds are frozen from played outcomes strictly before evaluation; probabilities use deterministic 1,000-point draw grid and strict `>` after 0.01 half-up quantization.

| Fold / threshold | Realized strict-beat frequency | Raw mean predicted prob | Raw Brier | Calibrated mean predicted prob | Calibrated Brier |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fold 5 / 10.6 | 0.473796 | 0.567592 | 0.188606 | 0.566628 | 0.188799 |
| Fold 5 / 16.5 | 0.243243 | 0.290859 | 0.128375 | 0.300531 | 0.129731 |
| Fold 5 / 19.95 | 0.142186 | 0.174108 | 0.088641 | 0.186642 | 0.089733 |
| Fold 5 / 22.35 | 0.090952 | 0.117864 | 0.064573 | 0.130439 | 0.065480 |
| Fold 6 / 10.55 | 0.468913 | 0.484796 | 0.159389 | 0.487059 | 0.160055 |
| Fold 6 / 16.5 | 0.234134 | 0.232930 | 0.115110 | 0.242974 | 0.115424 |
| Fold 6 / 19.9 | 0.139682 | 0.135305 | 0.084339 | 0.145451 | 0.084433 |
| Fold 6 / 22.31 | 0.092520 | 0.085156 | 0.060935 | 0.093084 | 0.061013 |

Raw predicted probabilities are reasonably close to realized frequencies in fold 6 and overpredict high thresholds in fold 5; calibration moves predicted odds up (wider intervals), slightly worsening Brier.

### 23-quantile diagnostics, crossing, negative/fractional scores and ties at 22

These diagnostics (`artifacts/part2_task2/supplementary-quantiles.json`, SHA-256 `a7a9874960e0231978dccd9be1c9e0e4823a28589bedde4073827bb9ea25847e`) are on played **usable** model cases using direct sorted 23-quantile values, case-weight weighted; they are separate from shared replay pooled/usable rows above. Script elapsed 63.509 s internal / 66 s shell.

| Diagnostic | Fold 5 usable | Fold 6 usable |
| --- | ---: | ---: |
| Cases / distinct outcomes / weight | 4,255 / 1,472 / 1,418.33 | 15,521 / 5,186 / 5,173.67 |
| Actual FPTS min / max / mean | −1.15 / 52.55 / 11.3471 | −1.15 / 69.75 / 11.1207 |
| Actual negative cases / fractional cases | 61 / 3,950 | 297 / 14,408 |
| Actual exact tie at 22 cases | 3 | 15 |
| Raw crossing cases / total adjacent crossings | 3,639 / 7,678 | 11,874 / 21,803 |
| Max adjacent violation (FPTS) | 4.2229 | 7.6467 |
| Cases with equal adjacent quantiles / total equal adjacent pairs | 0 / 0 | 0 / 0 |
| Raw cases with any negative quantile / negative quantile cells | 707 / 1,748 | 4,515 / 10,171 |
| Calibrated cases with any negative quantile / negative quantile cells | 707 / 1,956 | 4,515 / 11,742 |
| Raw mean pinball over 23 quantiles | 1.50348 | 1.36120 |
| Calibrated mean pinball over 23 quantiles | 1.50661 | 1.36148 |
| Raw coverage50 / coverage80 | 0.4719 / 0.7805 | 0.4836 / 0.7757 |
| Calibrated coverage50 / coverage80 | 0.5079 / 0.8108 | 0.5137 / 0.8157 |
| Raw width50 / width80 | 8.2007 / 15.1672 | 7.1562 / 13.2759 |
| Calibrated width50 / width80 | 8.7391 / 16.4382 | 7.7013 / 14.5404 |
| Raw P10/P90 absolute error | 6.4092 / 9.9135 | 6.5433 / 7.8845 |
| Calibrated P10/P90 absolute error | 6.6630 / 10.7145 | 6.9016 / 8.5497 |

Full per-quantile pinball (usable weighted):

| q | Fold 5 raw | Fold 5 calibrated | Fold 6 raw | Fold 6 calibrated |
| ---: | ---: | ---: | ---: | ---: |
| 0.010 | 0.14830 | 0.14830 | 0.10977 | 0.10977 |
| 0.025 | 0.31168 | 0.29500 | 0.24687 | 0.24770 |
| 0.050 | 0.55151 | 0.52505 | 0.45208 | 0.45250 |
| 0.100 | 0.92425 | 0.90563 | 0.80103 | 0.80114 |
| 0.150 | 1.25117 | 1.22798 | 1.10402 | 1.09843 |
| 0.200 | 1.52945 | 1.50443 | 1.36376 | 1.35793 |
| 0.250 | 1.75935 | 1.73846 | 1.58430 | 1.57885 |
| 0.300 | 1.94045 | 1.92988 | 1.76658 | 1.76296 |
| 0.350 | 2.08819 | 2.07941 | 1.91083 | 1.90928 |
| 0.400 | 2.23816 | 2.23066 | 2.02412 | 2.02324 |
| 0.450 | 2.34520 | 2.34549 | 2.10261 | 2.10259 |
| 0.500 | 2.39568 | 2.40073 | 2.14710 | 2.14774 |
| 0.550 | 2.39081 | 2.39933 | 2.16589 | 2.16499 |
| 0.600 | 2.36141 | 2.37956 | 2.14268 | 2.14176 |
| 0.650 | 2.31419 | 2.32771 | 2.08330 | 2.08421 |
| 0.700 | 2.18613 | 2.20899 | 1.98890 | 1.99147 |
| 0.750 | 2.03731 | 2.04656 | 1.84482 | 1.84811 |
| 0.800 | 1.78945 | 1.81080 | 1.65416 | 1.65783 |
| 0.850 | 1.51803 | 1.54336 | 1.40985 | 1.41582 |
| 0.900 | 1.17025 | 1.20785 | 1.10249 | 1.10837 |
| 0.950 | 0.71114 | 0.74884 | 0.68391 | 0.68834 |
| 0.975 | 0.41781 | 0.44784 | 0.41175 | 0.41444 |
| 0.990 | 0.20013 | 0.20013 | 0.20668 | 0.20668 |

Crossings are real on unsorted forest quantiles (expected for independent quantile regressors); sorting/monotone rearrangement is applied before CDF/draw construction and crossing counts are exposed as diagnostics. No equal adjacent quantile pairs appeared on development usable rows, while equal-quantile behavior is covered by unit tests. The development export's `rawQuantileCrossingCount` covers all usable rows (played and non-played, 19,529 cases / 39,252 crossings / max 8); filtering to played+usable reproduces the supplementary counts exactly (fold 5 3,639 cases / 7,678 crossings; fold 6 11,874 / 21,803).

## Bounded comparison with current simulator and recent-score baseline

`artifacts/part2_task2/simulator-comparison.json` — SHA-256 `04273acc5565159ad9faa87489999d467d6f88e1fc6e2635ce3b8f7a0bf34983` (internal elapsed 404.0 s, shell 407 s). **This is a bounded descriptive comparison, not the task 8 activation gate sample.** Its deterministic stratified cohort selects 14 evenly spaced development dates from `2026-10-20` to `2026-11-30`, lead-offset-1 origin only, uniform stride cap 100 cases/date: **1,268 matched cases = 1,268 distinct outcomes**, 7 week blocks (`2026-W43..W49`), weight sum 422.6667. Exclusions: non-lead1 origin 4,170; not played/missing outcome 1,782; coverage-unusable 140. Thresholds `[10.6, 16.5, 19.95, 22.35]` were frozen strictly before the cohort minimum date from 26,649 prior played outcomes. Direct arms use 1,000 draws; production arm uses the existing production-equivalent path `replay_origin.EvidenceIndex.evidence(..., policy="strict", calibration_mode="prefix")` + `attach_production_models` + `production_forecast` with 1,000 draws, all 1,268 available, `forecastBasis="assumes_playing"`, calibrationStatus `held_out_rank_adjustment` 463 / `preliminary` 805, and retrospective prefix calibration fit at each origin (not a new production fit). Production team/opponent identity was resolved from case/outcome identity and origin evidence without using target outcomes as predictors.

| Arm | CRPS | Strict-beat Brier | Cov50 / Cov80 | Width50 / Width80 | P10 / P90 signed error | Pinball q10 / q50 / q90 |
| --- | ---: | ---: | --- | --- | --- | --- |
| `directRaw` | 3.0403 | 0.1065 | 0.4905 / 0.7784 | 7.2907 / 13.5712 | −6.0064 / 7.5648 | 3.1667 / 3.0123 / 2.8578 |
| `directCalibrated` | 3.0469 | 0.1068 | 0.5181 / 0.8162 | 7.8143 / 14.8458 | −6.4537 / 8.3922 | 3.3178 / 3.1247 / 2.9316 |
| `productionSimulator` | 3.0867 | 0.1072 | 0.4322 / 0.7106 | 6.4560 / 12.2855 | −5.4494 / 6.8361 | 2.9985 / 2.8767 / 2.7550 |
| `recentEmpiricalBaseline` | 3.2652 | 0.1122 | 0.4621 / 0.7413 | 7.1784 / 13.4330 | −5.4961 / 7.9368 | 3.3673 / 3.0582 / 2.7491 |

Predicted strict-beat probabilities (realized frequencies all arms: `0.473975 / 0.236593 / 0.142744 / 0.094637` at the four thresholds): `directRaw` `0.497614 / 0.243235 / 0.141132 / 0.090446`; `directCalibrated` `0.499416 / 0.253266 / 0.151674 / 0.099062`; `productionSimulator` `0.470709 / 0.225839 / 0.136424 / 0.092901`; `recentEmpiricalBaseline` `0.509843 / 0.259850 / 0.151284 / 0.100262`. Per-threshold Brier values are in the JSON. Production has narrower intervals and better lower/median pinball on this small cohort while under-covering 50%/80%; direct arms cover closer to nominal and beat production on CRPS/Brier in this bounded descriptive set.

Paired week-block bootstrap (1,000 replicates, seed 20261220; A−B, lower is better; 7 week blocks; complete CIs for all metrics are in JSON):

| Pair (A − B) | CRPS Δ [95% CI] | Brier Δ [95% CI] | Cov50 Δ | Cov80 Δ | Width50 Δ | Width80 Δ | P10 Δ | P90 Δ |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `directRaw` − `productionSimulator` | −0.0464 [−0.0923, −0.0053] | −0.0007 [−0.0025, +0.0007] | +0.0584 | +0.0678 | +0.8347 | +1.2857 | −0.5569 | +0.7287 |
| `directCalibrated` − `productionSimulator` | −0.0399 [−0.0836, −0.0013] | −0.0004 [−0.0020, +0.0009] | +0.0860 | +0.1057 | +1.3583 | +2.5603 | −1.0042 | +1.5560 |
| `directRaw` − `recentEmpiricalBaseline` | −0.2249 [−0.2921, −0.1522] | −0.0057 [−0.0087, −0.0030] | +0.0284 | +0.0371 | +0.1124 | +0.1382 | −0.5102 | −0.3720 |
| `directCalibrated` − `recentEmpiricalBaseline` | −0.2184 [−0.2857, −0.1479] | −0.0054 [−0.0082, −0.0028] | +0.0560 | +0.0749 | +0.6359 | +1.4128 | −0.9575 | +0.4553 |
| `productionSimulator` − `recentEmpiricalBaseline` | −0.1785 [−0.2543, −0.1079] | −0.0050 [−0.0072, −0.0028] | −0.0300 | −0.0308 | −0.7224 | −1.1474 | +0.0467 | −1.1007 |
| `directRaw` − `directCalibrated` | −0.0066 [−0.0108, −0.0028] | −0.0003 [−0.0006, −0.0001] | −0.0276 | −0.0379 | −0.5235 | −1.2746 | +0.4473 | −0.8273 |

Pinball paired differences: raw vs production `+0.1682/+0.1355/+0.1028` (raw worse), calibrated vs production `+0.3193/+0.2480/+0.1766`, raw vs recent baseline `−0.2006/−0.0460/+0.1087`. Because this bounded cohort is not the predeclared task 8 sample and production uses retrospective prefix calibration, these numbers are descriptive only and do not release the candidate.

## Shared-ready development score-draw export for task 8

- **Artifact directory:** `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-track-p2-t2-20261220-073300/artifacts/part2_task2/dev-draws` (relative `artifacts/part2_task2/dev-draws`; ~24 MB, compact arrays, no massive raw training arrays). Shared directory was not modified; integrator/task 8 can copy or read this artifact from the track.
- **Files and hashes:**

| File | SHA-256 | Size (bytes) |
| --- | --- | ---: |
| `dev-draws/arrays.npz` | `b1b2c74af41827ebb4d88f3a5b19ac86483ba452d65a4590105f4a0705f7947e` | 23,849,190 |
| `dev-draws/payload.json` | `33605dedd69a39cc5161dc8ec1b39702712f521ca4aef9e83eb8b3069d2726eb` | 26,338 |
| `dev-draws/artifact_manifest.json` | file `974cd535b8831c1422c6951998202db3275ad2867baf9d5f1c0d54e84c488e11`; canonical `790e4695e83de233b4cab2ec0ef89c7bb258dcceeb32523a240302cc9857bd4e` | 1,531 |
| `dev-draws-summary.json` | `91e9c8f3d906efdec5bbd0534ba9c7d40f61559d2a8052631cb50e4ddb6b7e50` | 3,191 |

- **Readback:** `ml_replay.load_artifact(..., read_only=True)` succeeds; manifest canonical hash matches embedded `manifestSha256`; `readBackVerified=true`.
- **Coverage:** 25,047 development cases (fold 5 6,660 + fold 6 18,387) with canonical task 1 `caseId`s; 20,184 played verified cases; 8,349 distinct outcomes; 6,728 distinct played outcomes. `caseIdsSha256=febf69bae7ec7fe46b227df3f1a62c6f7cfa9f98ef12fcbbc1ccebcf01ede260`; `outcomeIdsSha256=667fa2c9722fddaa638bff650fdd21b651952a6dcfbf47fe2b3235526e3fc00a`. Raw and calibrated statuses: usable 24,147 / fallback 900; fallback reason labels `["coverage_unusable_for_played_modeling"]` with 1-based code 1 (code 0 = no fallback). Fallback rows have all-zero quantiles and draws.
- **Arrays (20 keys):** canonical IDs (`caseIds`, `outcomeIds`, `playerIds`, `gameIds`, `origins`, `targetDates`), `folds` uint8, `caseWeights` float64, `seeds` uint64, `playedVerified` uint8, `actualScoreCents` int32 (sentinel `-2147483648` for 4,863 unplayed/missing outcomes; played range `-115..6975` cents = `-1.15..69.75` FPTS), `rawDrawsCents`/`calibratedDrawsCents` int16 shape (25,047, 320) range `-252..5467` cents (`-2.52..54.67` FPTS), sorted `rawQuantiles`/`calibratedQuantiles` float32 (25,047, 23), `rawQuantileCrossingCount` uint8, and raw/calibrated status codes (`usable=1`, `fallback=2`, `excluded=3`) and fallback reason codes. `rawDrawsCents`/`calibratedDrawsCents` are deterministic 320-draw midpoint grids, quantized to cents with `ROUND_HALF_UP`; no negative truncation.
- **Quantile array semantics:** `rawQuantiles` and `calibratedQuantiles` are both per-case sorted ascending over the 23-point grid (monotone rearrangement; fallback rows zero), while `rawQuantileCrossingCount` reports descending adjacent pairs in the unsorted raw forest output before sorting (0 for fallback). Payload `quantileArrays` documents this explicitly. `sourceVersions` references final fold 5/6 raw manifest hashes and calibration canonical JSON hash.
- **Fold metadata:** fold 5 training cutoff `2026-09-30`; fold 6 training cutoff `2026-10-28`; each row carries its fold number and seed. `foldModelMetadata` records selected config and cutoffs.
- **Task 8 boundary:** this is task 2's full score-only predictive draws and calibrated variant for the two development folds. It is not a raw box-score component; it must never enter a rescoreable raw-stat box ensemble. Task 8 must combine it with task 3, task 7 and the unchanged baseline distributions under the task 8 protocol.

## Audit cases, contracts and tests

Implementation is `fantasy_projections/ml_direct.py` (2,788 lines; SHA-256 `0e171762b015490d2a16a709564c0352a66571927ddd9f228b548c9169a5f2d9`), tests are `fantasy_projections/test_ml_direct.py` (1,124 lines; SHA-256 `7ea8f91317737db5d8d0f62025f4e2049daf0c4878d3e8478399e1c186802352`). Tests were run with the pinned Python; targeted result: `Ran 18 tests in 5.312s OK` (rc 0, shell 6 s); full suite result: `Ran 342 tests in 20.395s OK` (rc 0, shell 21 s). `py_compile` passed for `ml_direct.py`, `test_ml_direct.py`, `__main__.py`, `ml_features.py`, `ml_replay.py`. Strict JSON parse (`parse_constant` rejecting NaN/Infinity) passed for all 17 JSON files under `artifacts/part2_task2`.

| Audit / contract check | Evidence / covering test |
| --- | --- |
| Quantile crossing diagnostic, sorted inference, deterministic draw grid, flat tails, linear inverse CDF | `test_draw_grid_interpolation_flat_tails_and_crossing_diagnostics`; supplementary crossing counts and `rawQuantileCrossingCount`; payload `interpolation` metadata |
| Equal predictions / midpoint plateau / monotone CDF | `test_draw_grid_interpolation_flat_tails_and_crossing_diagnostics`, `test_cdf_from_sorted_quantiles_is_monotone_with_midpoint_plateaus`; development equal adjacent pairs 0 |
| Monotone threshold probabilities and strict `>` threshold convention | `test_negative_fractional_scores_kept_and_threshold_probabilities_monotone`, `test_quantize_rounding_matches_half_up_and_tie_at_22`; 1,000-draw strict odds tables |
| Negative and fractional scores retained (no truncation) | `test_negative_fractional_targets_constant_target_and_tie_convention`, `test_negative_fractional_scores_kept_and_threshold_probabilities_monotone`, `test_draw_grid_...`; actual negative/fractional counts in supplementary and dev arrays |
| Tie at 22 / 0.01 ROUND_HALF_UP | `test_quantize_rounding_matches_half_up_and_tie_at_22`, `test_negative_fractional_targets_constant_target_and_tie_convention`; 3 and 15 exact tie cases in folds 5/6 retained, tie loses |
| All-constant training target | `test_negative_fractional_targets_constant_target_and_tie_convention` (constant 22.0 fit, no crossings, tie at 22 loses) |
| Sparse player / thin history usable | `test_missing_columns_invalid_features_override_and_unusable_coverage_fallback` (sparse history status fallback still predicts); thin-history subgroup table above |
| Future artifact / cutoff | `test_future_cutoff_fallback_unfitted_and_empty_training_fallback`, `test_cli_fit_replay_direct_summary_only_and_finiteness` (targetDate ≤ cutoff fallback; replay rejects artifact cutoff at/after eval start) |
| Missing columns / invalid features / feature-version mismatch / all-missing | `test_missing_columns_invalid_features_override_and_unusable_coverage_fallback`, `test_future_cutoff_fallback_unfitted_and_empty_training_fallback` |
| Official status override and coverage-unusable explicit fallback | `test_missing_columns_invalid_features_override_and_unusable_coverage_fallback`, `test_future_cutoff_fallback_unfitted_and_empty_training_fallback`; replay fallback counts |
| Unfitted / empty training fallback | `test_future_cutoff_fallback_unfitted_and_empty_training_fallback`, `test_fit_eligibility_outcome_weights_and_exclusions` |
| Altered league rules / different weights rescoring rejected | `test_rescore_rejection_alternate_weights_and_altered_league_rules`, `test_fit_shared_adapter_and_case_weight_validation` |
| Fit eligibility, played-only targets, DNP not zero, sample weights, exclusions | `test_fit_eligibility_outcome_weights_and_exclusions`, `test_fit_shared_adapter_and_case_weight_validation` |
| Score-only output contract, metadata tags, no box lines/minutes, deterministic draws | `test_prediction_output_contract_deterministic_and_no_box_or_minutes` |
| Artifact flat-tree roundtrip, tamper detection, read-only load, missingness-only `+inf` threshold regression | `test_artifact_roundtrip_tamper_detection_and_read_only`, `test_missingness_only_split_with_infinite_threshold_roundtrips`; fold 6 71 inf thresholds preserved |
| PIT calibration inverse map, monotonic knots, no evaluation leakage | `test_pit_calibration_inverse_map_and_no_evaluation_leakage`, `test_tuning_selection_and_oof_calibration_helpers`; calibration metadata `evaluationOutcomesUsed=false` |
| Tuning selection and earlier-fold OOF helpers | `test_tuning_selection_and_oof_calibration_helpers` |
| Compact dev score-draws handoff, canonical IDs, 1-based fallback codes, sorted quantiles/crossing count | `test_export_development_score_draws_compact_handoff`; artifact readback and array audit |
| CLI lazy imports/help, fit/replay summary-only, no score draws in replay stdout, finite JSON, fold trainingSplit cutoff metadata | `test_cli_help_new_commands_and_lazy_default_imports`, `test_cli_fit_replay_direct_summary_only_and_finiteness` |

## Integration handoff

- **New files to integrate:** `fantasy_projections/ml_direct.py` and `fantasy_projections/test_ml_direct.py` (tables above). They depend only on existing shared `ml_features.py` (`55189f74...`), `ml_replay.py` (`c1209b...`) and existing production modules; no changes were made or required in those shared modules (track copies are byte-identical to shared `code/` copies). No migrations, API schema, Lock-In, scoring, refresh-on-request, Sleight/pruning default, default simulator or production model files were changed.
- **CLI patch:** track `fantasy_projections/__main__.py` (674 lines; SHA `f225f029bfa86c6ca35306e0d907465d3dea3899d2c82775662683bc4295ccba`) is based on the shared task 1 CLI. Relative to `../fantasy-projections-p2-shared-20261220-073300/code/__main__.py`, the task 2 diff is **+69 / −4 lines (net +65)**: adds five experimental `ml` subparsers (`tune-direct`, `calibrate-direct`, `fit-direct`, `replay-direct`, `export-dev-draws`) and routes those actions to a lazy `from . import ml_direct` branch while preserving existing `ml_replay` routing for task 1 commands. Relative to main's pre-task-1 `__main__.py`, the track file reflects the shared task 1 CLI plus these additions (+111 lines, net task 2 patch is the +69/−4 diff against shared). Apply the task 2 diff after task 1 integration rather than overwriting main's CLI. Existing default imports remain lazy: importing normal production modules does not import `ml_direct`, `ml_replay`, `ml_features` or `sklearn`.
- **Shared task 8 artifact:** provide/copy track `artifacts/part2_task2/dev-draws/` and `dev-draws-summary.json` (hashes above) as the task 2 score-only development-fold distributions for task 8; do not put the 24 MB arrays into main production data or convert them into raw box lines. Task 8 must pair with task 3/task 7/base distributions and retain component identity, scoringVersion, origin, fallback policy and canonical case/outcome IDs.
- **Candidate status:** experimental/inactive; do not activate without the complete task 8 paired predictive gate and untouched confirmation block. Task 8 gate remains unrun: requires ≥500 distinct matched played outcomes over ≥8 weeks in chronological development, ≥200 distinct outcomes over ≥4 weeks in untouched confirmation, paired CRPS improvement ≥1% vs released model, strict-threshold Brier deterioration ≤+0.001 absolute averaged over frozen thresholds, |50%/80% coverage error| ≤2 percentage points worse than baseline, 2,000 paired week-block bootstrap replicates with upper 95% CRPS-difference CI <0, plus all component full predictive distributions and Lock-In/other launch criteria. Revised minima/tolerances must be predeclared on earlier development only.

## Blockers, limitations and remaining validation

- **Task 8 gate and untouched confirmation are not available/not run in this task.** Development folds are historical rolling development; the reserved_diagnostic block is historical diagnostic and not untouched; no prospective case exists. No promotion decision is made here.
- **Simulator comparison is descriptive only:** 14 selected dates / 1,268 lead-1 played cases / 7 week blocks, retrospective prefix calibration fit at origin, and team identity resolved from case/outcome identity. It is not the predeclared gate cohort and must not be used for activation.
- **Model findings:** Fold 5 direct raw/calibrated CRPS is slightly worse than the recent-score baseline and fold 6 clearly better (paired week-block CI below zero); the selected configuration/calibration is not uniformly dominant. Raw beats calibrated on CRPS/Brier in both folds, while calibration improves coverage toward nominal at cost of wider intervals (and slightly worse CRPS/Brier). Raw high-quantile pinball (q90) is worse than baseline; q10 is better; q50 mixed. Direct probabilities overpredict high thresholds in fold 5 and are closer in fold 6. These are development diagnostics, not a release claim.
- **Tail/distribution approximation:** flat clamp outside `.01/.99` means extreme tail probabilities are not extrapolated; linear interpolation between quantiles and deterministic midpoint draws are score-only distribution approximations, not physically coherent box scores. Raw forest quantile crossing is common (Fold 6 usable crossing cases 11,874/15,521); sorted monotone rearrangement is applied consistently for CDF/draws/calibration and crossing diagnostics are preserved.
- **Fallback semantics:** 774 fold 5 and 126 fold 6 evaluation predictions (338 and 70 played scored cases) fell back to explicit zero draws because `coverage.usableForPlayedModeling=false`; these are tagged fallbacks and remain in pooled metrics while usable-only subgroup metrics are reported separately. They are never DNP-as-zero training labels.
- **No full OOF distribution export for folds 1–4:** calibration JSON stores only knots/summary, not massive OOF records; development score draws are exported for task 8. Future work needing fold 1–4 full distributions would need a separate bounded export.
- **Environment/data only:** no optional role-event/advanced opportunity evidence was available in the shared dataset; model uses the frozen 262-column task 1 feature subset, and 2025-26 `scheduled_tipoff_unknown` is not used as a training exclusion reason.

## Reproduction commands and timings

All core commands used the pinned interpreter from the track root with `OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2`, `PY=/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python`, and `DS=../fantasy-projections-p2-shared-20261220-073300/dataset/full_prepared`.

```bash
# 1) Tuning (folds 1-4 only; rc=0; config fitSeconds 102.99/103.94/134.53/153.95)
"$PY" -m fantasy_projections ml tune-direct --input "$DS" --output artifacts/part2_task2/tuning.json

# 2) Earlier-block PIT calibration (folds 1-4 OOF only; rc=0; OOF fitAndPredictSeconds 90.77/121.35/141.23/163.61 = 526.11s)
"$PY" -m fantasy_projections ml calibrate-direct --input "$DS" --config-json artifacts/part2_task2/tuning.json --output artifacts/part2_task2/calibration.json

# 3) Fold 5 raw fit (rc=0; selected 15 leaves / 80 min leaf; summary sha c3e7b9...)
"$PY" -m fantasy_projections ml fit-direct --input "$DS" --fold 5 --config-json artifacts/part2_task2/tuning.json --output artifacts/part2_task2/fold5-raw --output-json artifacts/part2_task2/fold5-fit-summary.json

# 4) Fold 6 raw fit (final refit after metadata correction; elapsed 178s, rc=0, stderr empty; summary sha 724c90...)
"$PY" -m fantasy_projections ml fit-direct --input "$DS" --fold 6 --config-json artifacts/part2_task2/tuning.json --output artifacts/part2_task2/fold6-raw --output-json artifacts/part2_task2/fold6-fit-summary.json

# 5) Final development replays (draw-count 1000, bootstrap 1000; rc=0, stderr empty; elapsed 48s, 48s, 70s, 63s)
"$PY" -m fantasy_projections ml replay-direct --input "$DS" --artifact artifacts/part2_task2/fold5-raw --fold 5 --draw-count 1000 --bootstrap-replicates 1000 --output artifacts/part2_task2/fold5-raw-replay.json
"$PY" -m fantasy_projections ml replay-direct --input "$DS" --artifact artifacts/part2_task2/fold5-raw --calibration-json artifacts/part2_task2/calibration.json --fold 5 --draw-count 1000 --bootstrap-replicates 1000 --output artifacts/part2_task2/fold5-calibrated-replay.json
"$PY" -m fantasy_projections ml replay-direct --input "$DS" --artifact artifacts/part2_task2/fold6-raw --fold 6 --draw-count 1000 --bootstrap-replicates 1000 --output artifacts/part2_task2/fold6-raw-replay.json
"$PY" -m fantasy_projections ml replay-direct --input "$DS" --artifact artifacts/part2_task2/fold6-raw --calibration-json artifacts/part2_task2/calibration.json --fold 6 --draw-count 1000 --bootstrap-replicates 1000 --output artifacts/part2_task2/fold6-calibrated-replay.json

# 6) Compact task 8 development export (elapsed 83s, rc=0, stderr empty)
"$PY" -m fantasy_projections ml export-dev-draws --input "$DS" --fold5-raw artifacts/part2_task2/fold5-raw --fold6-raw artifacts/part2_task2/fold6-raw --calibration-json artifacts/part2_task2/calibration.json --output artifacts/part2_task2/dev-draws --output-json artifacts/part2_task2/dev-draws-summary.json

# 7) Supplementary 23-quantile diagnostics (temporary scratch script, removed after report; rc=0, shell 66s / internal 63.509s)
"$PY" /tmp/opencode/p2-t2-work/supplementary_quantiles.py --dataset "$DS" --fold5-raw artifacts/part2_task2/fold5-raw --fold6-raw artifacts/part2_task2/fold6-raw --calibration-json artifacts/part2_task2/calibration.json --draw-count-check 320 --threshold-draw-count 1000 --output artifacts/part2_task2/supplementary-quantiles.json

# 8) Bounded descriptive simulator comparison (temporary scratch script, removed after report; rc=0, shell 407s / internal 404.0s)
"$PY" /tmp/opencode/p2-t2-work/sim_compare.py --dataset "$DS" --db data/player-projections.sqlite3 --fold5-artifact artifacts/part2_task2/fold5-raw --fold6-artifact artifacts/part2_task2/fold6-raw --calibration-json artifacts/part2_task2/calibration.json --draw-count 1000 --bootstrap-replicates 1000 --bootstrap-seed 20261220 --date-count 14 --cap-per-date 100 --output artifacts/part2_task2/simulator-comparison.json

# 9) Validation (rc=0)
"$PY" -m py_compile fantasy_projections/ml_direct.py fantasy_projections/test_ml_direct.py fantasy_projections/__main__.py fantasy_projections/ml_features.py fantasy_projections/ml_replay.py
"$PY" -m unittest fantasy_projections.test_ml_direct -v                         # 18 tests, 5.312s, OK
"$PY" -m unittest fantasy_projections.test_projections fantasy_projections.test_form fantasy_projections.test_replay_origin fantasy_projections.test_thresholds fantasy_projections.test_advanced_stats fantasy_projections.test_lead_calibration fantasy_projections.test_form_replay fantasy_projections.test_ml_features fantasy_projections.test_ml_replay fantasy_projections.test_ml_direct  # 342 tests, 20.395s, OK
```

Strict JSON checks run in-process with `json.loads(..., parse_constant=reject)` over all 17 JSON files; manifest readbacks use `ml_replay.load_artifact(..., read_only=True)`; canonical manifest hashes verified equal to embedded `manifestSha256`.

## Final invariants and cleanup

- Track DB SHA-256 rechecked unchanged: `773fa1f4f08cc8210842f5dff3a146994655d67ce6ea27f05dbd2e26f06bcfde`.
- Track plan SHA-256 equals main plan: `bba598da82bb3c50c84c640a1a01f453e49cc61c33c47ededc942d5c3e27b63e`; no plan edits.
- Shared dataset manifest SHA unchanged `a8614d05e43d4a95332182bb51cdac117fd35ba358cc35909cef03026843eb5b`; shared task 1 `ml_features.py`/`ml_replay.py` copies identical to track; no shared files modified.
- Working changes confined to isolated track (`fantasy_projections/ml_direct.py`, `fantasy_projections/test_ml_direct.py`, additive `fantasy_projections/__main__.py`, artifacts under `artifacts/part2_task2/`, this report and generated implementation artifacts); main project untouched, no git repository.
- Temporary scratch `/tmp/opencode/p2-t2-work/` and any other `/tmp/opencode/p2-t2-*` directory/scripts/logs were removed after report generation; bulky raw training/test artifacts were not persisted; no background processes remain.
