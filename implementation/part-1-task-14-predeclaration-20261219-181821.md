# Part I task 14 predeclaration — lead-time calibration (pooled vs horizon-specific rank maps)

- **Predeclaration created (UTC):** `2026-12-19T18:18:21Z` (`20261219-181821`)
- **Plan entry:** [Next improvements](../plan/next-model-improvements.md), Part I task 14 ("Calibrate forecast distributions by time until tipoff"), including its implementation and audit checklist.
- **Track copy:** `/home/aether/Documents/fantasy/fantasy-projections-track-p1-t14-20261219-173500`
- **Frozen source baseline for this track:** `/tmp/fantasy-projections-merge-20261219-173500/baseline` (not modified)
- **Local store inspected read-only before this declaration:** track copy `data/player-projections.sqlite3`, SHA-256 `c4e07da2315916bfa9169c382cbb3a67411bc08c8cdb41103fc13c65f0c4571e`, SQLite `integrity_check = ok`; data cutoff `2026-12-15`; scoring version `37f110a6426b573b`.
- **No outcome metrics had been computed for this task when this file was written.** Only schema, timing coverage, sample sizes and data availability were audited to locate the holdout and its blockers.

## 1. Evidence audit before declaration

Saved pre-tip store:

- 10 snapshots (issued `2026-12-16T11:14:37+00:00` through `2026-12-17T10:27:02+00:00`), 6 model versions, one scoring version (`37f110a6426b573b`), 34,233 forecast game rows covering 95 distinct game IDs and 20,511 distinct `(player, game, model, scoring)` keys.
- Forecast bases: 33,540 `assumes_playing`, 693 `official_status_zero`.
- Stored tipoff present on all 34,233 rows; issued-to-stored-tipoff lead buckets `(0,48)` = 5,831, `[48,120)` = 9,404, `[120,∞)` = 18,998; no non-positive lead among saved snapshot rows.
- `schedule_revisions` = 0, `matchup_week_boundaries` = 0. All saved snapshot tipoffs are therefore **saved-snapshot / scheduled-time fallbacks, not verified actual starts**.
- `scorecard_inputs` = 0, `scorecard_records` = 0.
- All saved snapshot target game dates are `2026-12-16` or later. The latest final appearance date is `2026-12-15`. **Zero saved prospective player-game outcomes match the saved snapshot revisions today.** There is no prospective fit, tuning or untouched holdout cohort in this store yet. The prospective gate is therefore pending; no lead-specific candidate may be activated from this store before outcomes arrive and verified timing exists.
- The corrected Part I task 5 point-in-time origin/artifact cutoff replay harness is not present in this frozen track (no shared origin builder; `schedule_revisions` is empty). An integration hook will be supplied and any replay result will be labelled diagnostic/non-production until rerun with the corrected harness.

## 2. Lead definition, buckets, timing and revision selection

### Lead and buckets (frozen)

- `issuedAt` and target tipoff are parsed as timezone-qualified timestamps and normalized to UTC (`schedule.parse_timestamp`). A timestamp without an explicit timezone is rejected for lead calculations.
- Forecast-time lead = `(effective target tipoff known at issue - issuedAt)` in hours. The effective tipoff at issue is the scheduled tipoff from the schedule revision known by `issuedAt` (or the saved snapshot tipoff if no schedule revision is available). A later schedule change never rewrites this saved issue-time tipoff, lead, bucket or calibration version.
- Grading lead = `(grading effective tipoff - issuedAt)` in hours, where grading uses verified actual tipoff when an official schedule/final revision provides one; otherwise it uses a scheduled-time fallback and marks it provisional. Unknown tipoff, unresolved postponement/reschedule, missing tipoff and non-positive lead are excluded from calibration/grading and reported separately by reason.
- Buckets are exact half-open UTC-hour intervals:
  - `nearTip`: `0 < lead < 48` (also written `(0,48)`)
  - `twoToFourDays`: `48 <= lead < 120` (`[48,120)`)
  - `fivePlusDays`: `lead >= 120` (`[120,∞)`)
- Rest since the previous game is not an input to lead-bucket assignment.
- Timing status categories reported separately:
  - `verified_actual` — official verified actual tipoff available at grading;
  - `scheduled_fallback` — no verified actual tipoff; scheduled or saved snapshot tipoff used (provisional);
  - `unknown` — no usable tipoff;
  - `unresolved` — postponed/rescheduled game without resolved tipoff.

### One-forecast-per-key selection rule (frozen)

- For each `(player, game, scoringVersion, modelVersion, leadBucket, outcomeDate)` eligible key, select exactly one eligible forecast: the latest pre-tip `issuedAt` revision in that bucket; ties break by lexicographically smallest `forecastId` (or `issuedAt` string if no forecast ID). At least one distribution draw must be retained and the basis must be `assumes_playing`. Official status-zero revisions are retained as excluded evidence and are never converted into played-game training rows.
- The same player-game may appear in several legitimate lead buckets (different issue times). All bucket rows of one outcome remain in the same outcome-date/game-ID split; an eventual score may therefore never train on one horizon and be held out on another. Unavailable forecasts, non-appearances, unverified timing exclusions and expired draws are counted separately.

## 3. Splits and sample policy (frozen)

### A. Prospective saved-revision cohort (authoritative holdout; currently pending)

When saved revisions with outcomes become available, unique actual outcome dates from the eligible cohort are sorted chronologically. Outcome-date blocks (all game IDs on a date stay together) are assigned to fit/tune/holdout by cumulative eligible game-ID count: earliest 60% fit, next 20% tuning, final 20% holdout. No game ID or outcome date may cross splits. If date blocks cannot reach sample minimums, the gate is blocked rather than reshuffling. Fit map cutoff is the last fit outcome date/known-by timestamp strictly before the tuning block; tuning choices are frozen before the holdout block is opened. Holdout must be untouched by fitting or tuning, with at least 150 unique held-out played player-games overall, at least 40 unique held-out played player-games in every supported bucket, at least 4 distinct holdout weeks (or 6 distinct dates if week is unavailable), and at least 80% verified actual timing coverage overall and in every supported bucket. Saved-snapshot scheduled fallback is reported as provisional and cannot satisfy verified coverage.

### B. Historical diagnostic replay in this track (non-authoritative, cannot activate)

Because the saved store has zero eligible outcomes, a separate diagnostic reconstruction will be run only to exercise the implementation and publish development/diagnostic results:

- Outcome window: `2026-10-20` through `2026-12-15` (latest stored final cutoff), 2026-27 regular season only.
- Fit outcome dates: `<= 2026-11-15`.
- Tuning/validation outcome dates: `2026-11-16` through `2026-11-30`.
- Diagnostic holdout outcome dates: `2026-12-01` through `2026-12-15`. This block was already used by earlier Part I model release reports, so it is **diagnostic only, not a fresh untouched prospective holdout**; passing its metrics does not authorize activation.
- Target outcome selection: per outcome date, eligible played appearances with positive minutes sorted by `sha256("lead-calibration-v1:{gameId}:{playerId}")`, taking at most 8 outcomes per date (deterministic, outcome-free selection). Every selected outcome yields one row in each of the three buckets using reconstructed issue offsets of 24 h, 72 h and 168 h before the scheduled tipoff from the saved NBA schedule input (all UTC). This repeated player-game design is used for paired bucket evaluation.
- Reconstructed history at each origin uses only appearance rows dated strictly before the origin's US/Eastern calendar date and appearance revisions known by the origin timestamp; target rows are excluded. The saved NBA schedule input is a single current snapshot (not a point-in-time schedule revision), so all diagnostic timing is tagged `scheduled_fallback` and the replay is explicitly non-production. The diagnostic arm uses the core quarter simulator with deterministic per-case seeds and 96 draws; role/HMM/closing/count calibration is intentionally not claimed because the corrected task 5 harness is absent. Whole simulated lines are retained for reweighting; no quantile is edited directly.
- Scoring: league scoring weights from the latest saved snapshot; CRPS, median absolute error, 50% (p25–p75) and 80% (p10–p90) coverage/width, and strict `FPTS > threshold` Brier on thresholds frozen from fit-date played outcomes only (`calibration.score_thresholds` at .50/.75/.85/.90, deduplicated). No threshold uses tuning or holdout outcomes.
- Reconstructed origin rounds use fixed offsets; no network call, no refresh, no write to the track database; temporary DB copies only if persistence is needed.

## 4. Candidate transforms, grids and fallback (frozen)

- Base PIT for a case: randomized-rank PIT of the actual score against the sorted full-line simulated scores with deterministic jitter (`calibration.pit`), preserving discrete ties.
- Pooled baseline map: monotone empirical CDF of fit-date PITs on `GRID = linspace(0,1,21)` with uniform prior `prior = 100` (existing `calibration.fit_map` semantics). The pooled fit uses one eligible forecast per unique outcome `(player, game, scoring, model)`—the smallest-lead (latest-issued) eligible fit row—so repeated horizon rows do not duplicate an outcome in the pooled map.
- Bucket map: monotone weighted empirical CDF of fit-date PITs in that bucket on the same grid with prior grid `prior ∈ {50, 100, 200}`.
- Shrinkage toward pooled: `C_b_shrunk = (1 - λ) * C_pool + λ * C_b`, with `λ ∈ {0.25, 0.50, 0.75, 1.0}`. Convex combinations of monotone maps remain monotone; endpoints are pinned to 0 and 1 and any numerical non-monotonicity is repaired by cumulative maximum.
- Continuous lead adjustment (optional candidate arm): for a target lead in a bucket, reweight that bucket's fit PITs with a Gaussian kernel in log-lead space, bandwidth `bw ∈ {0.25, 0.50, 1.0}` (natural-log hours), requiring kernel effective sample size `>= 20`; otherwise the bucket-shrunk map is used. The kernel map is then shrunk toward pooled with the chosen `λ`. Grid choices are tuned only on tuning outcome dates; fit dates only supply maps/PITs.
- All hyperparameters `(prior, λ, continuous bandwidth or none)` are selected by mean tuning-date CRPS across arms eligible under the evidence rule, preferring pooled on ties within 0.1% and preferring simpler/no-continuous on equal CRPS. Holdout does not select hyperparameters.
- Minimum per-bucket support for a lead-specific map: at least `MIN_BUCKET_EVIDENCE = 40` unique played fit outcomes, at least `MIN_BUCKET_BLOCKS = 4` distinct fit outcome blocks (weeks if available, else dates), and for activation/evaluation gate at least 30 verified-timing cases in the bucket. If a bucket fails fit support, its map is absent and reliably falls back to pooled. If a bucket passes fit support but fails verified-timing support, activation is blocked and the bucket uses explicit pooled fallback.
- Explicit fallback reasons (never silent):
  - `POOLED_BASELINE_ACTIVE_CANDIDATE` — candidate not activated; published pooled map used;
  - `INVALID_LEAD` — missing, non-numeric or `<= 0` lead;
  - `MISSING_OR_UNRESOLVED_TIPOFF` — no usable/unresolved tipoff;
  - `SPARSE_BUCKET` — fit support below minimum or no bucket map;
  - `UNVERIFIED_LEAD_TIMING` — bucket lacks required verified-timing evidence for activation;
  - `CONTINUOUS_KERNEL_SPARSE` — continuous kernel ESS below 20, using bucket-shrunk map;
  - `NO_POOLED_MAP` — no fit evidence at all, uncalibrated distribution.
- Reweighting always selects whole coherent simulated line indices via systematic deterministic resampling (`calibration.weighted_draws` semantics); minutes, box-score components and score remain paired. Official status-zero remains zero and is never calibrated. Scoring changes invalidate artifacts keyed to another scoring version.
- Artifacts carry `calibrationVersion`, `modelVersion`, `scoringVersion`, `fitCutoff`, `knownFrom`/availability time, hyperparameters, pooled/bucket maps and support counts. An artifact is rejected when its keys mismatch, its fit cutoff is not strictly before the target origin/cutoff, or its availability time is after the origin. Earlier saved distributions are immutable.

## 5. Metrics, uncertainty and release gates (frozen)

Metrics per arm overall and per lead bucket: mean CRPS, mean absolute median error, 50% and 80% central interval coverage and mean width, and strict beat Brier averaged over the frozen fit-date thresholds (`FPTS > threshold`; ties do not count). Paired uncertainty: date/week block bootstrap over outcome blocks (`BOOTSTRAP_RESAMPLES = 1000`, deterministic seed derived from `sha256("lead-calibration-bootstrap-v1:{scoringVersion}:{modelVersion}")`), preserving all horizons of the same outcome in its block; report 95% percentile intervals of paired (candidate − pooled) metric differences. Overall and bucket-specific results are reported for both arms; exclusion and fallback counts are reported separately.

Candidate activation requires **all** of:

1. **Evidence/timing:** authoritative untouched prospective holdout with a fit cutoff strictly before holdout; all minimum sample and verified-timing coverage requirements in section 3A pass; no tuning/holdout leakage; artifact cutoff validation passes.
2. **Overall accuracy:** candidate overall CRPS `<= 0.995 × pooled` (at least 0.5% relative improvement) and paired 95% CI upper bound for `candidate − pooled` CRPS `< 0`.
3. **Bucket accuracy/non-inferiority:** at least one supported bucket has CRPS `<= 0.99 × pooled` with paired 95% CI upper bound `< 0`; every supported bucket has CRPS `<= 1.01 × pooled`, median MAE `<= 1.03 × pooled`, and strict beat Brier `<= 1.02 × pooled`.
4. **Overall strict beat Brier:** mean candidate Brier `<= 0.995 × pooled` with paired 95% CI upper bound `< 0`.
5. **Calibration/coverage and sharpness:** overall and every supported bucket 50% coverage in `[0.45, 0.55]`, 80% coverage in `[0.74, 0.86]`, and absolute coverage error no worse than pooled + 0.02; mean 50% and 80% widths `<= 1.10 × pooled` in overall and every supported bucket. Wider intervals alone never pass the gate because the CRPS/Brier improvement conditions are mandatory.
6. **No unsupported advancement:** any sparse bucket uses explicit pooled fallback and is reported separately; it cannot carry candidate promotion.

If any gate is blocked or fails, the published pooled default remains unchanged, the lead-specific candidate stays inactive, and the development/diagnostic results plus exact blockers are reported for future confirmation.

## 6. Implementation handoff contract (frozen)

- Additive forecast/lookup metadata: calibration version, lead bucket, issue-time lead, support sample sizes and fallback status. Existing response fields and manual refresh behavior remain unchanged; pruning remains off by default; raw play-by-play stays temporary-only.
- Task 5 origin/artifact hook: consume a shared point-in-time origin record `(caseKey, issuedAt, tipoff, tipoffStatus, historyCutoff, scheduleVersion, scoringVersion, modelVersion)` and artifact cutoff validation. Until that harness is merged, the track supplies the callable seam and marks reconstructed results non-authoritative.
- Task 13 metadata handoff: threshold probabilities computed from the same whole-line reweighted draws include calibration version, lead bucket, sample sizes and fallback status; strict Lock-In `>` remains separate from inclusive attainment thresholds.
- Task 1 replay handoff: effective selected model/calibration version must be recorded for every matched forecast origin and reported by the replay.
