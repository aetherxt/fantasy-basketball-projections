# Part I task 14 — lead-time calibration implementation, diagnostic replay and gate report

- **Report created (UTC):** `2026-12-20T00:40:11Z` (`20261220-004011`)
- **Task:** [Next improvements](../plan/next-model-improvements.md) Part I task 14, “Calibrate forecast distributions by time until tipoff”, including the implementation/audit checklist and Part I integration order. The plan was read only and was not edited; task 14 was not marked complete.
- **Working track copy:** `/home/aether/Documents/fantasy/fantasy-projections-track-p1-t14-20261219-173500`
- **Frozen predeclaration (unchanged):** `implementation/part-1-task-14-predeclaration-20261219-181821.md`, created `2026-12-19T18:18:21Z` before any outcome metrics were computed.
- **Frozen baseline:** `/tmp/fantasy-projections-merge-20261219-173500/baseline` (not modified).
- **Main working copy:** `/home/aether/Documents/fantasy/fantasy-projections` (not modified).
- **Outcome:** Implementation, additive integration, tests and a full non-authoritative diagnostic replay are complete. The authoritative prospective saved-revision holdout does not exist in this store yet, so **the pooled default remains active, the lead-specific candidate is inactive, and no artifact was stored in the track database**. All predeclaration gate and timing blockers are recorded below.

## 1. Files changed in the track copy

Comparison with the frozen baseline confirms only these task files differ (`data/`, `implementation/`, and bytecode are excluded):

| File | Change | Purpose |
|---|---|---|
| `fantasy_projections/lead_calibration.py` | new (1,692 lines) | UTC lead/bucket/timing resolution, Task 5 origin seam, weighted monotone rank maps, shrinkage and continuous kernel, artifact fit/validation/store/load/public summaries, selection/fallback metadata, coherent-line reweighting, strict threshold probabilities/payload for Task 13, metrics, paired block bootstrap, tuning and release gate. |
| `fantasy_projections/lead_calibration_replay.py` | new (779 lines) | Saved-revision/timing adapter and diagnostic historical replay CLI; records effective model/calibration provenance for Task 1; keeps reconstructed results explicitly non-authoritative and non-production. |
| `fantasy_projections/test_lead_calibration.py` | new (1,698 lines) | 20 targeted tests covering timing/bucket edges, schedule changes, fallback reasons, artifact validation/rejection, rank-map fitting, coherent-line reweighting, selection, metrics/uncertainty, tuning, release gate, model/service/scorecard integration, saved revisions, API/CLI/OpenAPI propagation. |
| `fantasy_projections/model.py` | modified | Selects the calibration map per forecast issue time, applies only whole-line indices to FPTS and box-score draws, preserves official status-zero/unavailable output, and adds additive calibration/lead metadata to every forecast. |
| `fantasy_projections/service.py` | modified | Resolves issue-time timing from saved schedule/snapshot fields, loads a stored artifact only at output time (never fits during refresh), exposes additive `leadCalibration` summaries in snapshots/public metadata, and adds the `scorecard_inputs.calibration_metadata` column with idempotent migration and legacy-row support. |
| `fantasy_projections/scorecard.py` | modified | Restores/persists saved-revision lead/calibration metadata and saved week-assignment provenance; preserves legacy 16-column scorecard input rows. |
| `fantasy_projections/openapi.json` | modified | Additive schema fields for Forecast lead-calibration output and top-level Roster/Player/History `leadCalibration` metadata; 19 schema components, 10 paths, valid JSON. |
| `implementation/part-1-task-14-predeclaration-20261219-181821.md` | frozen earlier | Dated predeclaration; not overwritten. |
| `implementation/part-1-task-14-lead-time-calibration-20261220-004011.md` | new | This durable report. |

No other track or shared files were edited. The track copy was originally read-only and was made writable for this track only; there is no git repository, so all changes are uncommitted filesystem edits.

## 2. Predeclaration summary (frozen protocol)

Full detail is in `implementation/part-1-task-14-predeclaration-20261219-181821.md`. In brief:

- Lead is `(target tipoff known at issue − issuedAt)` in UTC hours; grading uses verified actual tipoff when available and otherwise reports `scheduled_fallback`, `unknown` or `unresolved` separately. Buckets are exact `(0,48)`, `[48,120)` and `[120,∞)` hours; rest since the previous game is not an input.
- Saved-revision cohort selection uses one eligible forecast per `(player, game, scoring, model, bucket, outcome date)` (latest pre-tip issue; ties by smallest lead then smallest `forecastId`), with all horizons of one outcome kept in the same outcome-date/game split. Official status-zero and unavailable forecasts are excluded and reported separately.
- The authoritative prospective holdout requires sorted outcome-date blocks, an untouched final block, at least 150 held-out cases overall, 40 per supported bucket, 4 holdout weeks (or 6 dates if weeks are unavailable), and 80% verified actual timing overall and per supported bucket.
- Candidate family: pooled empirical rank map (prior 100) vs lead-specific weighted maps with `prior ∈ {50,100,200}`, shrinkage `λ ∈ {0.25,0.50,0.75,1.0}` toward pooled, optional Gaussian log-lead kernel bandwidth `∈ {0.25,0.50,1.0}` with ESS ≥ 20. Fit minimums: 40 unique outcomes, 4 blocks and 30 verified-timing cases per bucket. Tuning uses development dates only and falls back to pooled within 0.1% CRPS.
- Activation requires all authority/timing/artifact checks plus overall CRPS ≤ 0.995× pooled with paired 95% CI upper bound < 0, overall strict-beat Brier ≤ 0.995× pooled with CI upper bound < 0, at least one supported bucket CRPS ≤ 0.99× pooled with CI upper bound < 0, all supported buckets non-inferior on CRPS/median MAE/Brier, 50% coverage in `[0.45,0.55]`, 80% coverage in `[0.74,0.86]`, coverage error within 0.02 of pooled, and 50%/80% widths ≤ 1.10× pooled. Wider intervals alone cannot pass.

## 3. Implementation details and handoff contracts

### Core behavior (`lead_calibration.py`, `model.py`, `service.py`, `scorecard.py`)

- **Timing and buckets.** `resolve_issue_timing` resolves the schedule revision known at `issuedAt` and preserves that issue-time tipoff/bucket; `resolve_grading_timing` overlays actual schedule revisions and returns separate issue/grading timing. Timezone-qualified timestamps are normalized to UTC; naive/invalid timestamps are rejected. Missing/unresolved tipoffs, non-positive leads and schedule changes are reported explicitly. Tested edges include `47.999`, `48`, `119.999` and `120` hours, equivalent timezone offsets, zero/negative leads and a later tipoff change that does not rewrite the saved issue-time bucket/version.
- **Task 5 seam.** `build_origin_record` implements the shared point-in-time origin/artifact-cutoff hook contract `(caseKey, issuedAt, tipoff, tipoffStatus, historyCutoff, scheduleVersion, scoringVersion, modelVersion)`. `validate_artifact` checks model/scoring keys, digest version, monotone pinned CDF grids, `fitCutoff < origin`, `availableAt`/`knownFrom` availability, target-date causality and supported-bucket `candidateCdf`. Rejections preserve specific reasons and fall back to pooled.
- **Fitting and selection.** `fit_lead_artifact` fits the pooled map using one selected row per outcome and bucket maps shrunk toward pooled; sparse buckets are explicitly `SPARSE_BUCKET`. Fit-supported but unverified-timing buckets are stored as `UNVERIFIED_LEAD_TIMING` with `supported=False` and fall back in production; `allow_unverified_timing=True` is an explicitly `diagnosticOnly` sensitivity path that never activates a candidate. `select_calibration` never silently falls back. `reweight_lines`/`weighted_draws` resample whole coherent simulated line indices through FPTS ranks, and `model.forecast` applies those indices to box-score lines as well.
- **Preserved semantics.** Official Doubtful/Out forecasts remain status-zero (`projectedFpts = quantiles([0])`, `forecastBasis = official_status_zero`, `applicationStatus = official_status_zero`, `appliedToProjection = False`); unavailable forecasts remain `projectedFpts = None` with `applicationStatus = unavailable`. Existing form/role, Sleeper scoring bonuses, strict Lock-In `>` rule, on-request refresh behavior, pruning-off default and temporary-only raw play-by-play were not changed; the full existing suite passes.
- **Artifact loading and additive metadata.** `service.refresh` calls `_lead_calibration_output`, which only loads an already-stored artifact at the saved `issued` time and never fits during refresh. Absent artifacts expose a pooled-baseline summary (`calibrationVersion` from the pooled validation record, `fallbackStatus = pooled_baseline`, `fallbackReason = POOLED_BASELINE_ACTIVE_CANDIDATE`, per-bucket sample sizes `None`). Forecasts expose additive `calibrationVersion`, `leadBucket`, `leadHours`, `calibrationSampleSizes`, `calibrationFallbackStatus`, `calibrationFallbackReason` and `leadCalibration` (including `candidateVersion`, `candidateApplied`, `candidateActive`, `diagnosticOnly`, `effectiveCalibrationVersion`, `fallbackStatus`, `fallbackReason`, `timingStatus`, `scheduledFallback`, sample sizes and application status). API/CLI roster, player and history views propagate the fields, and `public_meta["leadCalibration"]` carries the snapshot-level summary. Saved revisions remain immutable and earlier saved distributions are unaffected.
- **Scorecard/Task 1 provenance.** `scorecard_inputs` stores additive `calibration_metadata` containing calibration version/bucket/lead/sample sizes/fallback status/reason, saved tipoff/date/week and saved week-assignment source/verified flags. `_input_revisions` restores those saved fields before re-resolution, and legacy rows without the column continue to load.

### Handoffs

- **Task 5 (pending corrected harness):** `build_origin_record`, `resolve_issue_timing`, `resolve_grading_timing` and artifact cutoff validation are ready. `lead_calibration_replay.collect_saved_revisions` consumes saved scorecard/snapshot revisions and saved timing. Because the shared corrected origin/artifact-cutoff harness is absent from this frozen track, all reconstructed replay output is labelled `diagnostic_non_authoritative`; rerun through the merged Task 5 harness is required before activation.
- **Task 13 (threshold probabilities):** `threshold_probabilities` computes probabilities from the same whole-line reweighted draws with `strict=True` defaulting to the Lock-In rule `FPTS > threshold` (inclusive attainment must be requested explicitly). `threshold_probabilities_payload` attaches calibration version, pooled version, lead bucket/hours, sample sizes, fallback status/reason, scoring version and model version. The Task 13 API/UI implementation is not present in this frozen track; this is the additive payload contract.
- **Task 1 (replay/model version reporting):** replay records `effectiveModelVersion` and `effectiveCalibrationVersion` per case and reports `effectiveCalibrationVersions` (`pooledBaseline`, `diagnosticCandidate`, `diagnosticArtifactVersion`, `productionActivated: null`); saved revisions persist calibration metadata through scorecard inputs. The Task 1 corrected production-equivalent replay is also absent from this frozen track, so matching is demonstrated by the adapter/tests rather than a production corpus rerun.

## 4. Read-only evidence audit (track DB)

Audit command was read-only (`sqlite3` URI `mode=ro`), and the same hash was confirmed after replay:

- `data/player-projections.sqlite3` SHA-256: `c4e07da2315916bfa9169c382cbb3a67411bc08c8cdb41103fc13c65f0c4571e`; `PRAGMA integrity_check = ok`.
- Main workspace DB SHA-256 remained `3590cf791f9d4c6e2aa3b323c5e7824ab616f8e1cb16e3eeab3b179487e5b7f4` (untouched).
- Row counts: `appearances` 42,546; `appearance_revisions` 70,010; `snapshots` 10; `inputs` 11; `schedule_revisions` 0; `matchup_week_boundaries` 0; `scorecard_inputs` 0; `scorecard_records` 0.
- Appearance date range: `2025-10-21` through `2026-12-15`. Snapshot issue range: `2026-12-16T11:14:37+00:00` through `2026-12-17T10:27:02+00:00`.
- Saved snapshots forecast target games on `2026-12-16` or later. Therefore **zero saved prospective player-game outcomes match saved snapshot revisions today**, and there is no prospective fit, tuning or untouched holdout cohort in the store.
- `schedule_revisions = 0` means all saved snapshot tipoffs are scheduled/saved fallback, not verified actual starts. The predeclaration blocker stands: no lead-specific candidate may be activated from this store until outcomes arrive and verified timing exists.

## 5. Diagnostic replay (non-authoritative)

A fresh temporary copy was created with SQLite backup from the read-only track DB:

- Temp DB `/tmp/opencode/p1-t14-full/replay.sqlite3`; SHA-256 identical to track DB: `c4e07da2315916bfa9169c382cbb3a67411bc08c8cdb41103fc13c65f0c4571e`.
- Exact replay command:
  - `python3 -m fantasy_projections.lead_calibration_replay --db /tmp/opencode/p1-t14-full/replay.sqlite3 --max-per-date 8 --draws 96 --bootstrap-resamples 1000 > /tmp/opencode/p1-t14-full/replay.json 2> /tmp/opencode/p1-t14-full/replay.err`
  - Result: exit 0; wall time `15.396s`; JSON `29,568` bytes; output JSON SHA-256 `076f1ed45bb6f18b8a953d074ce0efbd27612edc3dcc4b5b00c760851564687c`; stderr empty. The replay made no network calls and wrote only to the temporary DB copy.
- Top-level status: `diagnostic_non_authoritative`; `productionCandidateActivated: false`; `productionModelVersion: quarter-core`; diagnostic effective model version `quarter-core-diagnostic`; scoring version `37f110a6426b573b`.
- Design: outcome window `2026-10-20`..`2026-12-15`; fit `<= 2026-11-15`; tuning `2026-11-16`..`2026-11-30`; diagnostic holdout `2026-12-01`..`2026-12-15` (already used by earlier reports, not untouched); deterministic per-date selection of at most 8 played outcomes by `sha256("lead-calibration-v1:{gameId}:{playerId}")`; reconstructed issue offsets 24 h, 72 h and 168 h before scheduled tipoff; 96 quarter-core draws per case; 1,000 bootstrap resamples.
- Selection and counts: 53 eligible outcome dates, 424 selected outcomes (8 per date). Excluded `unavailableProfile = 31` cases. Bucket rows: `nearTip` 420, `twoToFourDays` 413, `fivePlusDays` 408. Case counts: fit 593 (204 distinct outcomes), tuning 270 (112 distinct outcomes; 66 tuning cases issued before artifact availability were counted and excluded), holdout 312 (104 distinct outcomes, 104 per bucket, 13 dates, weeks `{7, 8, 9}`). Thresholds frozen from fit-date actuals at `.50/.75/.85/.90`: `[10.32, 15.95, 19.53, 21.75]`.
- Versions: pooled baseline `pooled-rank-v1:40623e0af27f98fc`; diagnostic research artifact/candidate `lead-rank-v1:925a27bbe15cc87a`; `productionActivated: null`. Artifact validation at holdout start: `{"valid": true, "reason": null}`.

### 5.1 Timing coverage and sample sizes

All fit, tuning and holdout cases have `timingStatus = scheduled_fallback`; verified actual coverage is **0.0 overall and in every bucket**. No cases are `unknown` or `unresolved`.

| Split | Cases | Verified actual | Scheduled fallback | nearTip | twoToFourDays | fivePlusDays |
|---|---:|---:|---:|---:|---:|---:|
| fit | 593 | 0 | 593 | 204 (verified 0) | 197 (verified 0) | 192 (verified 0) |
| tuning | 270 | 0 | 270 | 112 (verified 0) | 96 (verified 0) | 62 (verified 0) |
| diagnostic holdout | 312 | 0 | 312 | 104 (verified 0) | 104 (verified 0) | 104 (verified 0) |

### 5.2 Strict predeclared arm

`strictPredeclaredArm` fits with the predeclared verified-timing minimum and `allow_unverified_timing=False`. All three buckets pass fit support (204, 197 and 192 unique outcomes; 4 blocks each; minimums 40 outcomes / 4 blocks / 30 verified cases) but fail verified-timing support (0 verified cases). Each bucket is therefore `source = pooled_fallback`, `supported = false`, `fitSupported = true`, `verifiedTimingSupported = false`, `fallbackReason = UNVERIFIED_LEAD_TIMING`; no supported bucket exists. Strict tuning selected `mode = pooled` with reason `NO_IMPROVEMENT_OVER_POOLED_WITHIN_0.1_PERCENT`. Its selections are identical to the pooled baseline metrics shown below.

### 5.3 Diagnostic sensitivity arm (NOT AN APPLICABLE CANDIDATE)

The secondary arm permits fit-supported buckets to use their candidate map only through the explicit `diagnosticOnly` unverified-timing path while retaining `supported = false` and the predeclared verified minimum. Its label is:

> `NOT AN APPLICABLE CANDIDATE: scheduled-fallback-only diagnostic sensitivity arm; fit-supported buckets use diagnostic-only maps while the predeclared verified-timing minimum still blocks support`

Artifact metadata: `diagnosticOnly: true`, `authoritative: false`, `notForProduction: true`, `verifiedTimingMinimumEnforced: true`, `unverifiedTimingUsedForDiagnosticSensitivityOnly: true`. The artifact was fitted once for the selected tuning candidate and was not mutated after versioning; it was never stored in the database or entered production output. `diagnosticCandidateAppliedToUnverifiedFitSupportedBuckets = true` is the expected sensitivity-arm flag and is itself a release-gate blocker.

Tuning over 48 hyperparameter combinations (`prior` 50/100/200 × shrinkage 0.25/0.50/0.75/1.0 × bandwidth None/0.25/0.50/1.0) selected `prior = 200`, `pooledPrior = 100`, `shrinkage = 1.0`, `continuousBandwidth = null`, reason `LOWEST_DEVELOPMENT_CRPS`, tuning CRPS `4.350129` vs pooled `5.821418`. Because each bucket's reconstructed fit leads are the single fixed offset for that bucket, all bandwidths produced identical tuning CRPS and the tie-break preferred no continuous kernel.

#### Diagnostic holdout (2026-12-01..15), paired week blocks = 3, 1,000 resamples, seed `10590030954673600655`

Pooled baseline:

| Scope | n | CRPS | Median MAE | 50% cov | 50% width | 80% cov | 80% width | Beat Brier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| overall | 312 | 5.971720 | 9.379167 | 0.233974 | 8.423478 | 0.657051 | 16.726923 | 0.235754 |
| nearTip | 104 | 6.053125 | 9.502404 | 0.240385 | 8.616106 | 0.663462 | 16.949519 | 0.238491 |
| twoToFourDays | 104 | 6.017458 | 9.441346 | 0.230769 | 8.601322 | 0.653846 | 17.183894 | 0.240561 |
| fivePlusDays | 104 | 5.844576 | 9.193750 | 0.230769 | 8.053005 | 0.653846 | 16.047356 | 0.228208 |

Diagnostic research candidate (NOT APPLICABLE):

| Scope | n | CRPS | Median MAE | 50% cov | 50% width | 80% cov | 80% width | Beat Brier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| overall | 312 | 4.584805 | 8.739904 | 0.432692 | 10.587861 | 0.753205 | 17.175801 | 0.176020 |
| nearTip | 104 | 4.685346 | 8.902885 | 0.442308 | 10.580409 | 0.750000 | 18.127404 | 0.180271 |
| twoToFourDays | 104 | 4.594197 | 8.787981 | 0.394231 | 10.698918 | 0.769231 | 17.176202 | 0.177719 |
| fivePlusDays | 104 | 4.474872 | 8.528846 | 0.461538 | 10.484255 | 0.740385 | 16.223798 | 0.170070 |

Paired difference (candidate − pooled, 95% block-bootstrap CI):

| Scope | CRPS | Median MAE | 50% cov | 50% width | 80% cov | 80% width | Beat Brier |
|---|---|---|---|---|---|---|---|
| overall | -1.386915 [-1.846180, -1.242940] | -0.639263 [-0.943750, -0.556250] | +0.198718 [+0.150000, +0.243056] | +2.164383 [+1.648750, +2.541927] | +0.096154 [+0.069444, +0.125000] | +0.448878 [+0.172396, +0.576736] | -0.059734 [-0.064072, -0.058068] |
| nearTip | -1.367779 [-1.768684, -1.218135] | -0.599519 [-1.031250, -0.465000] | +0.201923 [+0.125000, +0.270833] | +1.964303 [+1.587500, +2.422656] | +0.086538 [+0.062500, +0.125000] | +1.177885 [+1.020625, +1.310937] | -0.058220 [-0.060825, -0.056228] |
| twoToFourDays | -1.423261 [-1.905338, -1.225082] | -0.653365 [-0.778125, -0.618750] | +0.163462 [+0.125000, +0.187500] | +2.097596 [+1.368750, +2.674219] | +0.115385 [+0.083333, +0.187500] | -0.007692 [-0.448437, +0.110000] | -0.062842 [-0.068624, -0.058278] |
| fivePlusDays | -1.369705 [-1.864517, -1.274853] | -0.664904 [-1.021875, -0.558750] | +0.230769 [+0.175000, +0.270833] | +2.431250 [+1.990000, +2.826042] | +0.086538 [+0.000000, +0.150000] | +0.176442 [-0.345312, +0.424479] | -0.058139 [-0.062766, -0.055296] |

#### Development/tuning (2026-11-16..30)

Pooled baseline:

| Scope | n | CRPS | Median MAE | 50% cov | 50% width | 80% cov | 80% width | Beat Brier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| overall | 270 | 5.821418 | 9.434259 | 0.229630 | 8.519676 | 0.725926 | 16.785463 | 0.229739 |
| nearTip | 112 | 5.774593 | 9.406250 | 0.205357 | 8.549888 | 0.714286 | 16.549330 | 0.224385 |
| twoToFourDays | 96 | 5.628505 | 9.059375 | 0.270833 | 8.491667 | 0.729167 | 16.617448 | 0.223975 |
| fivePlusDays | 62 | 6.204711 | 10.065323 | 0.209677 | 8.508468 | 0.741935 | 17.472177 | 0.248333 |

Diagnostic research candidate (NOT APPLICABLE):

| Scope | n | CRPS | Median MAE | 50% cov | 50% width | 80% cov | 80% width | Beat Brier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| overall | 270 | 4.350129 | 8.706111 | 0.485185 | 10.739907 | 0.800000 | 17.232963 | 0.170405 |
| nearTip | 112 | 4.326718 | 8.664732 | 0.446429 | 10.723996 | 0.794643 | 17.669420 | 0.166058 |
| twoToFourDays | 96 | 4.226871 | 8.368229 | 0.500000 | 10.654557 | 0.812500 | 16.645833 | 0.166114 |
| fivePlusDays | 62 | 4.583270 | 9.304032 | 0.532258 | 10.900806 | 0.790323 | 17.353629 | 0.184899 |

Paired difference (candidate − pooled, 95% block-bootstrap CI):

| Scope | CRPS | Median MAE | 50% cov | 50% width | 80% cov | 80% width | Beat Brier |
|---|---|---|---|---|---|---|---|
| overall | -1.471290 [-1.636720, -1.046852] | -0.728148 [-0.747569, -0.650000] | +0.255556 [+0.125000, +0.274510] | +2.220231 [+1.957812, +2.399045] | +0.074074 [+0.041667, +0.088235] | +0.447500 [+0.344097, +0.592708] | -0.059334 [-0.064406, -0.032145] |
| nearTip | -1.447875 [-1.620027, -1.107064] | -0.741518 [-0.862500, -0.646429] | +0.241071 [+0.125000, +0.267857] | +2.174107 [+2.051116, +2.651562] | +0.080357 [+0.062500, +0.125000] | +1.120089 [+0.865625, +1.321354] | -0.058327 [-0.060663, -0.031460] |
| twoToFourDays | -1.401634 [-1.598511, -0.955241] | -0.691146 [-0.827500, -0.575000] | +0.229167 [+0.125000, +0.250000] | +2.162891 [+1.915625, +2.375521] | +0.083333 [+0.000000, +0.100000] | +0.028385 [-0.098437, +0.350000] | -0.057861 [-0.066756, -0.026072] |
| fivePlusDays | -1.621441 [-1.784257, -1.078251] | -0.761290 [-0.813542, -0.512500] | +0.322581 [+0.125000, +0.500000] | +2.392339 [+1.306250, +2.583594] | +0.048387 [+0.000000, +0.062500] | -0.118548 [-0.450000, +0.562500] | -0.063434 [-0.077221, -0.038903] |

### 5.4 Release gate result and exact blockers

Release gate output for the diagnostic research arm (`passed: false`):

```
[
  "EVIDENCE_NOT_AUTHORITATIVE_SAVED_HOLDOUT",
  "HOLDOUT_NOT_UNTOUCHED",
  "CORRECTED_TASK5_REPLAY_HARNESS_PENDING",
  "HOLDOUT_BLOCKS_BELOW_MINIMUM",
  "VERIFIED_TIMING_COVERAGE_BELOW_MINIMUM:overall",
  "CANDIDATE_APPLIED_TO_SPARSE_OR_UNVERIFIED_BUCKET",
  "NO_SUPPORTED_BUCKET_CRPS_IMPROVEMENT",
  "INTERVAL_50_COVERAGE_OUT_OF_RANGE:overall",
  "INTERVAL_50_WIDTH_WORSE_THAN_POOLED:overall"
]
```

- Blockers cover all of: non-authoritative/non-prospective evidence, non-untouched holdout, missing Task 5 corrected harness, only 3 holdout weeks (predeclared minimum 4), 0% verified timing coverage (minimum 80%), candidate applied to unverified-timing buckets, no supported bucket (strict verified-timing support is empty), overall 50% coverage `0.432692` outside `[0.45, 0.55]`, and overall 50% width `10.587861` exceeding `1.10 × 8.423478 = 9.265826`.
- Checks that passed were limited to fit cutoff before holdout, artifact keys/cutoff validation, no tuning on holdout, minimum holdout cases (312 ≥ 150), artifact validation at holdout start, overall CRPS/beat-Brier ratio and paired-upper-bound conditions, 80% coverage/error/width, and 50% coverage error vs pooled. Diagnostic CRPS/Brier gains on a previously used date block do not authorize activation; bucket-level metric checks were vacuous because `supportedBuckets = []`, and the gate explicitly fails closed.
- Provenance recorded: `authoritativeSavedProspectiveHoldout: false`, `untouchedHoldout: false`, `fitCutoffStrictlyBeforeHoldout: true`, `artifactKeysAndCutoffValid: true`, `noTuningOnHoldout: true`, `task5CorrectedReplayHarness: false`, `verifiedTimingMinimumEnforced: true`, `holdoutCases: 312`, `holdoutCasesByBucket: {nearTip: 104, twoToFourDays: 104, fivePlusDays: 104}`, holdout dates `2026-12-01..2026-12-15` (13 dates), weeks `{7, 8, 9}`, selection design `deterministic max 8 played outcomes/date across 3 horizons`.

## 6. Tests and validation commands

All suites were run in the track copy after the final code edits:

| Command | Result |
|---|---|
| `python3 -m unittest fantasy_projections.test_lead_calibration` | `Ran 20 tests in 0.951s` — `OK` |
| `python3 -m unittest fantasy_projections.test_form fantasy_projections.test_projections fantasy_projections.test_lead_calibration -q` (all three test modules in this track) | `Ran 138 tests in 2.809s` — `OK` |
| `python3 -m py_compile fantasy_projections/lead_calibration.py fantasy_projections/lead_calibration_replay.py fantasy_projections/model.py fantasy_projections/service.py fantasy_projections/scorecard.py fantasy_projections/test_lead_calibration.py` | exit 0; `py_compile_ok` |
| Python JSON parse of `fantasy_projections/openapi.json` | valid JSON; `components.schemas = 19`, `paths = 10` |
| Read-only track DB hash/integrity check before and after replay | SHA-256 unchanged `c4e07da2…c4571e`; `integrity_check = ok` |
| Replay CLI on fresh SQLite backup (command in section 5) | exit 0; 15.396s; 29,568-byte JSON; stderr empty |

Targeted tests cover all task audit edge cases: 47.999/48/119.999/120 edges, zero/negative/invalid leads, timezone-equivalent timestamps, changed/unresolved/missing tipoff with saved issue-time bucket preservation, Task 5 origin seam and artifact cutoffs, monotone/shrinkage/kernel ESS behavior, thin and empty buckets, repeated player-games across buckets, tie-break/duplicate outcome selection, discrete ties, official status-zero and unavailable forecasts, changed scoring version, artifact rejection (model/scoring/future/cutoff/key/digest/candidateCdf), earlier saved distribution invariance, deterministic fallback reproducibility and wider-intervals-alone gate rejection.

## 7. Blockers, pending confirmation and remaining work

1. **No authoritative prospective saved-revision holdout exists yet.** The track store has no appearances after `2026-12-15`, while all 10 saved snapshots target `2026-12-16` or later. Wait for actual outcomes for saved snapshots (and future saved snapshots), then collect the saved revision cohort with Task 5 point-in-time handling.
2. **No verified actual timing.** `schedule_revisions = 0`; every saved/reconstructed timing is scheduled fallback. Activation requires verified actual tipoffs with ≥80% coverage overall and per supported bucket and ≥30 verified cases per bucket. Until then every bucket remains explicit `UNVERIFIED_LEAD_TIMING` pooled fallback.
3. **Task 5 corrected origin/artifact-cutoff harness is absent** from this frozen track. Merge it and rerun the collection/replay through `build_origin_record` and cutoff validation; results remain `diagnostic_non_authoritative` until then. The pre-existing `schedule.py` duplicate `recorded_at` in `migrate` SQL was noted during the audit and deliberately not modified.
4. **Untouched holdout and block minimums are unconfirmed.** The diagnostic block `2026-12-01..15` was already used by earlier reports and has only 3 week blocks. The future prospective holdout must be untouched by fitting/tuning and satisfy ≥150 cases, ≥40 per supported bucket and ≥4 weeks (or 6 dates if week unavailable).
5. **Activation remains pending.** Only after all predeclared authority/timing/artifact/accuracy/calibration/sharpness gate checks pass may an active lead-specific artifact be stored via `store_artifact` and exposed by output-time loading. Until then the published pooled default is unchanged and the candidate is inactive (`productionCandidateActivated: false`; no artifact in the track DB).
6. **Consumer wiring remains** for Task 13 threshold-probability UI/API and Task 1 corrected production-equivalent replay once those tracks' implementations are merged; additive metadata/payload contracts and tests are supplied here.

Temporary artifacts created for this task under `/tmp/opencode/p1-t14-*` (the full replay DB/JSON directory and earlier smoke directory) are removed at task close; only the durable predeclaration and this report remain in the track copy.
