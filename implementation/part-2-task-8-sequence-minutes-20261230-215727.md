# Part II.8: shared sequence minutes benchmark — inventory, compact global model and bounded retrospective diagnostic

**Status:** retrospective / diagnostic only. `activationAllowed=false` for every
arm; no candidate enters the dashboard or serving defaults. This report is
descriptive evidence for the reviewer; it is not a release decision and cannot
qualify an arm for release.

- Plan: [Part II.8](../plan/tasks.md#8-shared-sequence-minutes-benchmark),
  [model experiments §3.6](../plan/model-experiments.md#3-later-experiments),
  [workflow](../plan/workflow.md), [coordinator contract](../implementation/prospective-2027/coordinator/contract.md)
- Deliverables: [`model/challenger_sequence.py`](../model/challenger_sequence.py) ·
  [`tests/test_challenger_sequence.py`](../tests/test_challenger_sequence.py) ·
  fixtures [`model/fixtures/prospective-2027/sequence/`](../model/fixtures/prospective-2027/sequence/) ·
  evidence [`implementation/prospective-2027/part-2-task-8/`](../implementation/prospective-2027/part-2-task-8/) ·
  handoff [`handoff.md`](../implementation/prospective-2027/part-2-task-8/handoff.md)
- Inventory: [inventory.json](../implementation/prospective-2027/part-2-task-8/inventory.json) ·
  [inventory.md](../implementation/prospective-2027/part-2-task-8/inventory.md) (SHA-256 `5a0cd36c…`)
- Diagnostic: [diagnostic-settings.json](../implementation/prospective-2027/part-2-task-8/diagnostic-settings.json) (predeclared before scoring) ·
  [minutes-diagnostic.json](../implementation/prospective-2027/part-2-task-8/minutes-diagnostic.json) ·
  [minutes-tables.md](../implementation/prospective-2027/part-2-task-8/minutes-tables.md) ·
  [diagnostic-run.json](../implementation/prospective-2027/part-2-task-8/diagnostic-run.json)
- Bounded coherent FPTS package: [diagnostic-store/](../implementation/prospective-2027/part-2-task-8/diagnostic-store/) (1,200 cases × 3 arms × 320 aligned draws, `retrospective_diagnostic`) ·
  [fpts-scorecard/scorecard.json](../implementation/prospective-2027/part-2-task-8/fpts-scorecard/scorecard.json) ·
  [fpts-subset.json](../implementation/prospective-2027/part-2-task-8/fpts-subset.json)

## 1. Inventory conclusion: sufficient legal input (no feasibility blocker)

Read-only sources (hashes in `inventory-hashes.json` and `hashes.json`):

| Source | Snapshot / hash | Coverage |
| --- | --- | --- |
| Task 2 source DB `data/eval/20261229/dec16-29/working/coverage.sqlite3` | sha256 `af3dfb9077…` (snapshot 2026-12-29T07:01:34Z) | 45,075 appearance rows = 37,247 played (0 with min=0) + 7,828 non-played (dnp 6,247, dnd 1,128, inactive 365, nwt 88); 1,720 games; 229 dates 2025-10-21..2026-12-28; 676 players; 3,422 team-game rows / 1,711 completed games; 1,711 finalized games; 1,258 injury editions (1,257 archive + 1 live refresh) |
| Main DB `data/player-projections.sqlite3` | sha256 `ce5e85d255…` (snapshot 2026-12-30T14:16:22Z) | 45,305 rows = 37,449 played + 7,856 non-played; 1,720 games; 230 dates through 2026-12-29; 1,720 finalized; 1,264 injury editions; used for coverage context only |
| Task 2 dataset `data/eval/20261230/online-role-updates/dataset` | manifest `c879f8fc…`; cases/outcomes/features match recorded source hashes | 135,225 cases / 45,075 outcomes / 283 origin-known features; 116,325 scored-block case labels (development is fit/tuning only; 18,900 warm-up cases unscored) |
| Retained Task 2 predictions | sha256 `1ae132e0…` | `recent_workload`, `pooled_fixed`, … usable for all 87,153 non-development cases, 320 aligned draws |

**Verified vs legacy observation times (reported explicitly as requested):**

- Every current `appearances` row carries only the snapshot import `known_from`
  (2026-12-29T07:01:34Z in the Task 2 source DB; 2026-12-30T14:16:22Z in the
  main DB). Pre-2026-12-16 bodies resolve through **42,546 legacy blank
  `known_from` revision bodies** (2025-10-21..2026-12-15): available by date
  cutoff but not a verified original ingestion vintage. The 70,010 nonblank
  revision bodies are migration/refresh writes at 2026-12-16T11:25:07Z
  (35,084) and 12:30:02Z (34,926), not original ingestion times; there are
  **0** appearance revisions on or after 2026-12-16.
- Final coverage: all 1,711 finalized games have `final_known_from`/
  `final_observed_at` equal to the archive import cutoff; no original final
  observation time exists. Archived injury editions carry the original
  `published_at` but were observed at the import cutoff (1,257 archive +
  1 live refresh at 2026-12-29T07:20:53Z).
- Live observed times exist only in the Part I prospective working capture
  (`data/eval/prospective-2027/working/coverage.sqlite3`): **40 live-observed
  appearance rows** on 2026-12-28 (44,931 at 10:29:11Z, 18 at 11:29:31Z, 22 at
  12:49:29Z) plus live injury refresh observations.
- **Legal basis:** date-cutoff availability under the strict noon-UTC
  known-date bound — a played appearance dated `d` is known at a noon-UTC
  origin `O` iff `d <= O - 1 day` (games finish before 12:00 UTC next day).
  This is the same basis as the Task 2 point-in-time dataset, and was verified
  against it: 11 sampled confirmation authoritative cases reproduce
  `hist_minutes_mean_l3`, `hist_minutes_mean_l8` and `history_played_count`
  with **0 mismatches**. The model uses no injury-status inputs.
- **Consequence:** only a retrospective diagnostic on already-inspected Task 2
  blocks is legal; no original-ingestion-verified or prospective claim is made.

**Per-player depth (Task 2 source DB):** played appearances per player min 0,
p10 5, p25 20, median 60, p75 87.25, p90 103, max 116; buckets 0: 18, 1: 10,
2–5: 42, 6–20: 100, 21–44: 113, 45+: 393; players with ≥1/5/10/20/45 played
games: 658/618/569/511/393. A 20% held-out slice (142 of 676 players = 21.0%)
is feasible: 23,715 held-out cases including 9,690 authoritative cases /
3,230 outcomes and 53 authoritative debut cases.

**DNP handling:** played rows only (`status=played` and minutes > 0; 0 played
rows with min=0). DNP/dnd/inactive/nwt rows are excluded from the minutes
sequence, lags, EWMAs and training targets; absence enters only through
missed-team-game / return-run / rest context. Accuracy labels are
authoritative played outcomes only (actuals present and > 0); verified DNP and
provisional played labels carry **no actuals** and are excluded from accuracy,
never zero-filled. Forecasts are issued for every eligible case so coverage is
counted over the full cohort.

**Compute / memory:** budget fit ≤ 60k rows, ≤ 25 min, ≤ 2.5 GB. Measured:
fit rows 7,428 (fold 1) and 23,835 (fold 2); end-to-end 181.9 s; peak RSS
**2,205 MB** (current RSS by phase ≤ 1,723 MB); 87,153 forecast cases.

## 2. Method (predeclared before scoring; see `diagnostic-settings.json`)

**Rolling-origin folds** (fit targets must be known before the earliest
forecast origin; fit blocks are development, forecast blocks are diagnostic):

| Fold | Fit blocks / target end | Fit rows / outcomes | Fit cutoff | Forecast blocks | Forecast cases / auth. cases |
| --- | --- | ---: | --- | --- | ---: |
| F1 `fold1_dev_to_confirmation` | development targets ≤ 2026-01-08 | 7,428 / 2,476 | 2026-01-09T12:00:00Z | confirmation | 48,738 / 18,654 |
| F2 `fold2_devconf_to_final` | development+confirmation targets ≤ 2026-04-13 | 23,835 / 7,945 | 2026-10-14T12:00:00Z | final_validation + diagnostic_repeat | 38,415 / 17,841 |

**Held-out player slice:** `sha256("seq-holdout-v1|<playerId>")[:8] % 5 == 0`
(142 players) excluded from every fold's fit rows; forecasts and evaluation
still include all cases, and held-out cases are reported as a separate control
slice against the controls.

**Model:** global panel one-step-ahead minutes model. 114 features = 73
origin-known dataset covariates (history means/stds/trends/EWMAs, starts/role
HMM, rest/back-to-back, team/opponent context, quarter/closing availability) +
34 date-cutoff DB sequence/context features (last 6 played minutes, 3-game and
10-game EWMAs, momentum, last-3 range, played-appearance count, days since
last played, missed-team-game counts and return run, played-in-last-team-game,
team rest/back-to-back and schedule density, high-minute teammate
availability) + 7 missingness indicators (core history, role HMM, matchup,
quarter/closing, advanced, schedule, team context). Injury-status and
outcome/future columns are excluded. All dataset covariates are origin-known;
DB features use only rows with `date <= origin_date - 1 day`. Model: 13
HistGradientBoosting quantile regressors (`q = .02,.05,.10,.20,.30,.40,.50,
.60,.70,.80,.90,.95,.98`; `max_iter=160`, `lr=0.06`, 31 leaves,
`min_samples_leaf=20`, `l2=1.0`, `random_state=20261231`), cumulative-max
monotone knots bounded to `[0.5, 58]` minutes; 320 case-seeded randomized
stratified quantile draws.

**Unseen / thin-history fallback:** fixed mixture `λ = 1/(1+n_prior)` for
`n_prior ≤ 5`, 0 above; `n_prior = 0` is pure pooled prior (unseen/debut).
Prior = fit-fold block prior (Task 2 `Confirmation`/`final_validation` pickles
at or before the earliest forecast origin): `rookiePool` for `n_prior = 0`,
league pool for 1–5 (truncated normal on `[0.5, 58]`). Usage over 87,153
forecast cases: pure pooled prior 1,615 cases, mixture 3,488, model-only
82,050. The pure-prior share on the authoritative accuracy slice is 356 cases
(0.98%): the 21+ bucket is 31,968/36,495 cases.

**Controls:** `recent_workload` = retained Task 2 EWMA draws (same simulator,
320 aligned draws, same case seed). `ii1_prior` = both II.1 blocks combined:
II.1 comparable-player opening-role prior artifact for the latest fit cutoff
strictly before the origin date (`dev_late` 2025-12-07 for 49,120 confirmation
cases; `final_validation` 2026-10-14 for 29,600 cases; `prior-artifact.json` /
`diagnostic_repeat` 2026-12-09 for 8,433 cases; 0 fallbacks), resolved via
`challenger_prior.resolve_prior(..., use_rookie_pool=n_prior==0,
return_case=return_flag)` and drawn as truncated normal minutes with case
seeds. Artifact hashes recorded in `diagnostic-run.json` (dev_late
`425e3af8…`, final_validation `99ca1526…`, prior-artifact `29d405c5…`).

**Evaluation:** paired minutes evaluation on authoritative played outcomes
with shared Task 2 formulas (sorted-draw CRPS identity — same formula as
`fptsCrps`; median MAE; central 50/80 coverage and width; case weight 1/3;
ISO-week block bootstrap 2,000 reps seed 20261220 with player-cluster
sensitivity) plus calibration (PIT deciles, mean PIT, PIT calibration error
`0.5·Σ|decile share − 0.1|`, 5% tail miss rates). Cross-checked against
`pe.evaluate_forecasts` in tests: CRPS, MAE, coverage, width and bootstrap
CIs match to 1e-10. All forecasts issued for all 87,153 eligible cases
(coverage 100% on authoritative; zero abstentions/fallbacks).

**Coherent FPTS subset:** bounded 1,200 authoritative cases = all 204
authoritative debut cases + 996 hash-ranked non-debut cases allocated across
blocks (571 confirmation, 537 final_validation, 92 diagnostic_repeat; 1,067
outcomes, 24 ISO weeks; 231 held-out; history depths 205 zero-history /
25 1–5 / 80 6–20 / 890 21+).
For each case the Task 2 profile builder (`online_role_eval.build_recent_profile`
with the same recent-workload parameters) supplies rates/conversion/counts
and, replacing only the normal minute grid, `sequence_minute_grid` supplies
quarter-grid rows/weights from the sequence head's 320 draws; the same
`online_role_eval.simulate_profile` simulator then draws coherent box lines
and FPTS with the case seed. `recent_workload` and `pooled_fixed` retained
draws are the paired controls. Contract store: 1,200 cases × 3 arms × 320
aligned draws, `retrospective_diagnostic`, manifest sha256
`e85adc86…`, scorecard SHA-256 `7e62ffeb…`.

## 3. Results — minutes first

Authoritative played sample: **36,495 cases / 12,165 outcomes / 24 ISO weeks**.
Excluded from accuracy: 15,513 verified-DNP cases and 35,145 provisional-played
cases (no actuals; not zero-filled). Debut coverage: 1,028 eligible debut
cases / 459 eligible outcomes, 204 authoritative cases / 100 outcomes; forecast
available 1,028/1,028 eligible and 204/204 authoritative for every arm.
Cold start (zero prior played appearances, DB `n_prior = 0`): 1,615 forecast
cases, 356 authoritative cases / 175 outcomes.

### 3.1 Overall (case-weighted)

| Arm | Min CRPS | Med MAE | Cov50 | Cov80 | W50 | W80 | Mean PIT | PIT cal err | Low tail 5% | High tail 5% | Pred. mean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `sequence` | **3.7188** | 5.2454 | 0.4372 | 0.7273 | 7.6805 | 14.7951 | 0.4851 | 0.0868 | 0.0803 | 0.0746 | 22.86 |
| `recent_workload` (control) | 3.7316 | **5.2157** | **0.5190** | **0.7987** | 9.0191 | 16.9858 | 0.4957 | **0.0351** | **0.0629** | **0.0498** | 22.58 |
| `ii1_prior` (prior-only control) | 5.5476 | 8.0045 | 0.4513 | 0.7660 | 12.9462 | 24.2028 | 0.5292 | 0.0938 | 0.0769 | 0.0407 | 21.78 |

Observed mean/median minutes: 22.35. `sequence` is narrower and
under-dispersed: 50% coverage 0.437 vs 0.519 nominal, 80% coverage 0.727 vs
0.799; both 5% tails over-miss (8.0%/7.5% vs 6.3%/5.0%); PIT calibration error
0.087 vs 0.035.

### 3.2 Paired contrasts (left − right; negative CRPS/MAE better; week-block 95% CI, 2,000 reps, seed 20261220)

| Contrast | Min CRPS Δ | Med MAE Δ | Cov50 Δ | Cov80 Δ | W50 Δ | W80 Δ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `sequence − recent_workload` | −0.0128 [−0.0510, +0.0284] (player-cluster [−0.0351, +0.0092]) | +0.0297 [−0.0263, +0.0860] (player-cluster [−0.0068, +0.0651]) | −0.0818 | −0.0714 | −1.3385 | −2.1907 |
| `ii1_prior − recent_workload` | +1.8160 [+1.7137, +1.9107] | +2.7888 [+2.6442, +2.9350] | −0.0677 | −0.0327 | +3.9271 | +7.2170 |

Overall the sequence head is **statistically indistinguishable** from
`recent_workload` on minutes CRPS (CI includes 0, point −0.013) and slightly
worse on median MAE (point +0.030, CI includes 0), with materially narrower
intervals and worse calibration. The prior-only II.1 control is far worse
overall (it ignores in-season form), as expected for a prior-only arm.

### 3.3 By history depth — the gain is a cold-start / thin-history effect

| History depth | Auth. cases / outcomes | `sequence` CRPS | `recent_workload` CRPS | `ii1_prior` CRPS | `sequence − recent_workload` CRPS Δ [95% CI] | MAE Δ [95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 debut (zero prior) | 356 / 175 | **6.780** | 7.850 | 7.058 | **−1.071 [−2.163, −0.109]** | −1.320 [−2.778, +0.171] |
| 1–5 early | 1,044 / 470 | **4.527** | 4.853 | 6.938 | **−0.326 [−0.622, −0.135]** | **−0.640 [−1.126, −0.304]** |
| 6–20 | 3,127 / 1,197 | **4.009** | 4.123 | 6.190 | **−0.114 [−0.195, −0.036]** | **−0.228 [−0.382, −0.081]** |
| 21+ established | 31,968 / 10,728 | 3.630 | **3.611** | 5.423 | +0.019 [−0.021, +0.064] | +0.092 [+0.024, +0.163] |

The sequence model's prior-shrunk head and pooled fallback improve cold
starts and thin history (0/1–5/6–20 buckets) but do not beat the EWMA control
for established players, where the point estimate is a small loss and the
under-dispersion is concentrated (21+ bucket 50% coverage 0.435 vs 0.530,
80% 0.730 vs 0.809).

### 3.4 By block (fold) — temporal instability across the season boundary

| Block (fold) | Auth. cases / outcomes | `sequence` CRPS | `recent_workload` CRPS | `ii1_prior` CRPS | `sequence − recent_workload` CRPS Δ [95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: |
| confirmation (F1, in-season) | 18,654 / 6,218 | **3.715** | 3.757 | 5.594 | **−0.0422 [−0.0753, −0.0113]** |
| final_validation (F2, cross-season) | 14,667 / 4,889 | 3.788 | **3.739** | 5.518 | +0.0489 [−0.0124, +0.1121] |
| diagnostic_repeat (F2, Dec window) | 3,174 / 1,058 | **3.423** | 3.548 | 5.411 | **−0.1250 [−0.1748, −0.1107]** |

The gain is not uniform: positive in the in-season fold and the inspected
December window, and slightly negative in the cross-season final-validation
block (the fit is from the prior season with a six-month gap). No pooled
claim of improvement is supported.

### 3.5 Held-out player control

| Slice | Auth. cases / outcomes | `sequence` CRPS | `recent_workload` CRPS | `sequence − recent_workload` CRPS Δ [95% CI] | MAE Δ [95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: |
| held-out players (142 players, never in fit) | 7,476 / 2,492 | 3.583 | 3.580 | +0.0029 [−0.0513, +0.0608] | +0.1264 [+0.0387, +0.2229] |
| in-fit players | 29,019 / 9,673 | 3.754 | 3.771 | −0.0168 [−0.0545, +0.0224] | +0.0048 [−0.0483, +0.0548] |

There is no evidence of a player-specific memorization benefit: on players
never seen in fit rows the candidate is neutral on CRPS and worse on median
MAE. The cold-start gains therefore come from the pooled prior and shrinkage
behaviour, not from fitting player identities.

### 3.6 Cohorts (authoritative played; cases / outcomes)

| Cohort | Cases / outcomes | `sequence` CRPS | `recent_workload` CRPS | `ii1_prior` CRPS | `sequence − recent` CRPS Δ [95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: |
| trueRookie | 4,239 / 1,413 | 4.106 | 4.230 | 5.829 | −0.123 [−0.233, −0.028] |
| earlyRookie | 764 / 295 | 5.104 | 5.609 | 7.188 | −0.505 [−1.068, −0.112] |
| debut (label cohort) | 204 / 100 | 7.183 | 8.421 | 7.452 | −1.237 [−3.113, +0.414] |
| injuryReturn | 8,829 / 2,943 | 3.667 | 3.737 | 5.397 | −0.070 [−0.128, −0.011] |
| roleChange | 15,163 / 6,305 | 3.803 | 3.743 | 5.277 | +0.060 [−0.020, +0.145] |
| stableRole | 14,893 / 6,200 | 3.613 | 3.633 | 5.760 | −0.020 [−0.048, +0.013] |
| teammateAbsenceOpening | 4,983 / 3,130 | 3.996 | 3.921 | 5.674 | +0.075 [−0.059, +0.191] |
| oneGameSpike | 2,349 / 1,872 | 4.122 | 4.158 | 5.369 | — |
| overtimeTrigger | 1,129 / 925 | 3.659 | 3.710 | 5.255 | — |
| hotShootingTrigger | 4,125 / 2,939 | 3.233 | 3.263 | 5.480 | — |

The label cohort `debut` (204 authoritative cases / 100 outcomes, 16 ISO
weeks; Task 2 true-career-debut definition) is a subset of the DB zero-history
cold-start bucket (356 cases / 175 outcomes); both are descriptive because of
sample size. The prior-only II.1 control is competitive only in the debut
bucket (7.45 vs 7.18 sequence / 8.42 recent_workload) and far behind once any
in-season history exists — it is an opening-role prior, not a standalone
minutes model.

### 3.7 Missing covariates

Missingness coincides with cold starts: `role_hmm`, `quarter_closing`,
`core_history` and `schedule` are missing for the 356 zero-history
authoritative cases (0.98%); `team_context` missing for 498 cases;
`matchup`/`advanced` available throughout (via static priors). On the 356
missing-covariate cases the candidate gains −1.071 CRPS [−2.163, −0.109]
(prior fallback); on the 36,139 complete-covariate cases the contrast is
−0.002 [−0.042, +0.041]. The model issues finite forecasts for every
missing-covariate pattern (NaN handled by the booster + explicit indicators).

### 3.8 Calibration detail

PIT deciles (uniform = 0.100 each), `sequence`: 0.168, 0.104, 0.099, 0.079,
0.084, 0.073, 0.090, 0.067, 0.099, 0.138 (cal err 0.087);
`recent_workload`: 0.123, 0.107, 0.088, 0.090, 0.095, 0.096, 0.097, 0.100,
0.103, 0.100 (cal err 0.035). The candidate's tails are too heavy near the
boundaries and its central intervals too narrow: the head needs a dispersion
calibration (fit on earlier folds) before it could be considered a
distributional improvement. Full decile/block tables are in
`minutes-tables.md` and `minutes-diagnostic.json`.

## 4. FPTS on the bounded coherent-simulator subset (secondary; after minutes)

1,200 authoritative cases / 1,067 outcomes / 24 ISO weeks. **Caveat:** the
subset deliberately includes all 204 authoritative debut cases, so debuts are
17% of the subset vs 0.6% of the full accuracy sample; these FPTS numbers
demonstrate the coherent-simulator path and the cold-start effect, and are
**not** a representative full-cohort FPTS estimate. Coherence: 1,200/1,200
FPTS draws rescore exactly from the simulated box lines (max abs diff ≤ 1e-6),
1,200/1,200 line minutes match the minute draws, 0 stat-identity violations;
minutes ∈ [6.5, 58.0], FPTS ∈ [1.8, 46.65].

| Arm (common matched) | FPTS CRPS | FPTS med MAE | FPTS cov50 | FPTS cov80 | Mean Brier | Min med MAE | Min cov50 | Min cov80 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `sequence` (coherent) | **3.125** | **4.457** | 0.469 | 0.784 | **0.1017** | 6.018 | 0.397 | 0.694 |
| `recent_workload` (retained) | 3.322 | 4.678 | **0.477** | **0.771** | 0.1070 | 6.265 | 0.478 | 0.775 |
| `pooled_prior` (retained `pooled_fixed`) | 4.008 | 5.662 | 0.455 | 0.730 | 0.1330 | 6.738 | 0.420 | 0.723 |

Paired contrasts (shared runner, week-block 95% CI): `sequence −
recent_workload` FPTS CRPS **−0.198 [−0.277, −0.121]**, mean Brier **−0.0053
[−0.0081, −0.0027]**, minutes median MAE −0.247 [−0.604, +0.097]; per block:
confirmation −0.203, final_validation −0.199, diagnostic_repeat −0.157 FPTS
CRPS. `pooled_prior − recent_workload`: +0.686 [+0.487, +0.899] FPTS CRPS.

Coherent-vs-head minutes on the subset: head CRPS 4.197 (MAE 6.001), coherent
grid 4.216 (MAE 6.018), `recent_workload` 4.411, `pooled_prior` 4.706 — the
0.5-minute grid quantization costs ≈0.02 CRPS, and the coherent simulation
preserves the cold-start advantage. The FPTS gain on this subset is
consistent with the minutes cold-start gains; it should not be extrapolated to
the full cohort (where minutes are neutral overall).

## 5. Audit checklist

| Requirement | Evidence |
| --- | --- |
| Cold starts | Pure pooled prior for 1,615 forecast cases (DB `n_prior=0`); 356 authoritative / 175 outcomes; label debut 204 / 100; 100% forecast availability on 1,028 eligible / 204 authoritative debut cases; cold-start CRPS −1.071 [−2.163, −0.109] vs recent_workload |
| Missing covariates | Explicit 7 missingness indicators; finite forecasts for all patterns; missing = zero-history cold starts here (356 cases), `team_context` missing 498; complete-covariate contrast −0.002 [−0.042, +0.041] |
| No DNP-as-played zeros | Played rows with min=0 = 0; DNP rows excluded from lags/EWMAs/targets (fixture: pA DNP lag1 = 35, not 0); fit rejects targets ≤ 0; 15,513 DNP cases excluded from accuracy and never zero-filled; unit tests prove mutating DNP draws leaves accuracy unchanged |
| Repeatable fit/forecast cutoffs | F1 fit targets ≤ 2026-01-08, cutoff 2026-01-09T12:00Z; F2 fit targets ≤ 2026-04-13, cutoff 2026-10-14T12:00Z; fit row-key digests and artifact hashes in `diagnostic-run.json`; two independent runs produced identical candidate forecast sha256 `f890744a…` and identical fit digests; rerun of deterministic fit in tests matches exactly |
| Held-out player control | 142 players (21.0%) excluded from fit; held-out slice 7,476 authoritative cases / 2,492 outcomes: CRPS +0.0029 [−0.0513, +0.0608], MAE +0.1264 [+0.0387, +0.2229]; in-fit CRPS −0.0168 [−0.0545, +0.0224] |
| Coverage | 87,153 cases issued by all arms; authoritative available 36,495/36,495; DNP 15,513 and provisional 35,145 only in coverage; debut eligible 1,028/1,028; zero abstentions/fallbacks |
| Shared runner use | Minutes formulas match `pe.evaluate_forecasts` (CRPS/MAE/coverage/width/bootstrap CIs to 1e-10); FPTS subset uses contract store + `pe.evaluate_store` + `pe.build_retrospective_record`/`retrospective_manifest` (`retrospective_diagnostic`, 320 aligned draws) |
| Loader/equivalent keys | Lightweight streaming loader verified against `pe.load_retrospective_envelope` on 120 cases / 13,680 feature cells: 0 key, cohort, actual, canonical or feature mismatches; source hash checks enforced |
| Bounded work | 181.9 s end-to-end; peak RSS 2,205 MB; fit rows 7,428/23,835; bounded store 39 MB total evidence dir (store records 22 MB, fits 16.7 MB) |

## 6. Gate recommendation (descriptive; no release)

- **No release or advance recommendation.** `activationAllowed=false`; the
  diagnostic cannot qualify an arm for release, and the pooled minutes result
  does not support one anyway.
- **Minutes:** the compact global sequence head is **neutral overall vs
  `recent_workload`** (CRPS −0.013 [−0.051, +0.028]; MAE +0.030 [−0.026,
  +0.086]) and is **under-dispersed/under-covered** (cov50 0.437 vs 0.519,
  cov80 0.727 vs 0.799; PIT calibration error 0.087 vs 0.035).
- **Where it helps:** cold starts and thin history — zero-history/debut CRPS
  −1.07 [−2.16, −0.11], 1–5 games −0.33 [−0.62, −0.14], 6–20 games −0.11
  [−0.20, −0.04]; true-rookie/early-rookie and injury-return cohorts improve.
  This is a prior/pooling effect, not player-identity learning (held-out
  players show no gain). The bounded coherent FPTS subset shows a matching
  −0.198 FPTS CRPS gain, but is debut-enriched and secondary.
- **Where it does not:** established players (21+ games: CRPS +0.019, MAE
  +0.092 [0.024, 0.163]), role-change and teammate-absence-opening cohorts,
  and the cross-season final-validation block (+0.049 [−0.012, +0.112]).
- **Next evidence needed before any stronger claim:** (1) dispersion
  recalibration on earlier folds (widen intervals; the under-dispersion is
  fixable and is the main distributional defect); (2) refit on the current
  season's earlier block rather than only the prior season, to test the
  cross-season fold; (3) if the aim is only cold starts, evaluate a
  prior-only/cold-start component against the strong simpler controls on fresh
  prospective origins under a separately versioned protocol; (4) full-cohort
  FPTS comparison is deferred until minutes dispersion is competitive.

## 7. Limitations and open dependencies

- Retrospective diagnostic on already-inspected Task 2 blocks (development
  fit, diagnostic forecast); no original-ingestion-verified observation times
  for pre-2026-12-16 appearance bodies or archived injury editions; no release
  or prospective claim.
- Only authoritative played labels carry actuals: accuracy sample 12,165
  outcomes in the diagnostic blocks; the label debut cohort is 100 outcomes
  (descriptive); 15,513 DNP + 35,145 provisional cases are coverage-only.
- Fit rows are authoritative played only (not DNP outcomes); the model is
  conditioned on playing like the Task 2 arms. DNP availability is not
  modelled.
- The FPTS subset is bounded and debut-enriched by design; its FPTS gain is
  not a full-cohort estimate. `ii1_prior` is a prior-only control; II.1's own
  full arm (prior + online update) is not re-run here (II.1 owns it).
- The candidate's poor dispersion calibration was not tuned on the diagnostic
  block; recalibration on earlier folds is the recommended next step.
- `ii1_prior` control requires `model/challenger_prior.py` and the II.1
  artifacts under `implementation/prospective-2027/part-2-task-1/`; when absent
  the arm falls back per case to retained `pooled_fixed` draws (exercised in
  tests; in the final run all 87,153 cases used the artifact, 0 fallbacks).
- Not edited: shared contract modules (`prospective_contract.py`,
  `prospective_eval.py`), `model/ml_*.py`, `model/online_role_eval.py`,
  data, plan docs. No commits.

## 8. Reproduction

From the project root with the pinned interpreter:

```sh
# inventory (read-only; ~25 s; writes inventory.json/md/hashes)
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python \
  -m model.challenger_sequence inventory

# bounded retrospective diagnostic (~3 min; rebuilds all evidence artifacts)
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python \
  -m model.challenger_sequence diagnose \
  --output-dir implementation/prospective-2027/part-2-task-8

# focused tests (23 tests, <2 s)
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python \
  -m unittest model.test_challenger_sequence
```

Smoke run (subsets only, not evidence): add `--smoke` and a temporary
`--output-dir`. The diagnostic is deterministic: repeated runs produce the same
candidate forecast SHA-256 `f890744af138d7d434859c7e793ef7bd52ff79fa4ca17d9764639ba16bab41af`
and the same fit row-key digests; only timestamps and derived hash manifests
change.

Source hashes: Task 2 source DB `af3dfb9077…`; main DB `ce5e85d255…`;
dataset manifest `c879f8fc…`; case labels `58d4ceb4…`; retained predictions
`1ae132e0…`; `model/challenger_sequence.py` `30df4643…`; tests `aa30a24b…`;
fixtures `mini_coverage.sqlite3` `98556be0…`, `fixture.json` `f299f665…`.
Full artifact manifest: [hashes.json](../implementation/prospective-2027/part-2-task-8/hashes.json).
