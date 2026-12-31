# Part II.8: shared sequence minutes benchmark — inventory, compact global model and bounded retrospective diagnostic

**Status:** retrospective / diagnostic only. `activationAllowed=false` for every
arm; no candidate enters the dashboard or serving defaults. This report is
descriptive evidence for the reviewer; it is not a release decision and cannot
qualify an arm for release.

> **Reviewer corrections applied (2026-12-31).** Independent review:
> [review-ii5-ii8.md](../implementation/prospective-2027/coordinator/review-ii5-ii8.md)
> §5 findings F1–F13 and §7 item 5. Corrections applied without changing the
> gate/decision (still **no release, no advance**): **(F1)** coherent-subset
> value ranges now aggregate over all 1,200 cases (minutes [0.5, 58.0],
> candidate FPTS [−2.7, 109.15]; recent [−2.1, 102.7]; pooled [−2.65, 119.15])
> with a regression test and regenerated evidence — the previous
> [6.5, 58.0]/[1.8, 46.65] was the first case only; **(F2)** §3.8 now lists the
> stored overall PIT histograms; **(F3)** missingness corrected
> (matchup/advanced 100% missing; full list in §3.7); **(F4)** held-out-by-depth
> cold-start split disclosed in §3.5 and "where it helps" softened in §6;
> **(F5)–(F10)** 1,711 source-DB games, 100 debut outcomes, II.1 artifact-use
> vs block counts, 142/669 = 21.2% holdout and all-block vs diagnostic slices,
> game-date revision semantics, and the 44,931 import batch + 40 live rows
> corrected; **(F11)** recorded timings/RSS updated; **(F12)** prior-appearance
> definition note added; **(F13)** II.1 independent-control verification marked
> pending. Candidate forecast SHA-256 is unchanged (`f890744a…`); coherence
> remains 1,200/1,200 exact.

- Plan: [Part II.8](../plan/tasks.md#8-shared-sequence-minutes-benchmark),
  [model experiments §3.6](../plan/model-experiments.md#3-later-experiments),
  [workflow](../plan/workflow.md), [coordinator contract](../implementation/prospective-2027/coordinator/contract.md)
- Deliverables: [`model/challenger_sequence.py`](../model/challenger_sequence.py) ·
  [`tests/test_challenger_sequence.py`](../tests/test_challenger_sequence.py) ·
  fixtures [`model/fixtures/prospective-2027/sequence/`](../model/fixtures/prospective-2027/sequence/) ·
  evidence [`implementation/prospective-2027/part-2-task-8/`](../implementation/prospective-2027/part-2-task-8/) ·
  handoff [`handoff.md`](../implementation/prospective-2027/part-2-task-8/handoff.md)
- Inventory: [inventory.json](../implementation/prospective-2027/part-2-task-8/inventory.json) ·
  [inventory.md](../implementation/prospective-2027/part-2-task-8/inventory.md) (SHA-256 `8e45b608ea5a8c2bb2d8ca760f0cc417cef5e253f90d45fceb93a853d65f770c`)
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
| Task 2 source DB `data/eval/20261229/dec16-29/working/coverage.sqlite3` | sha256 `af3dfb9077…` (snapshot 2026-12-29T07:01:34Z) | 45,075 appearance rows = 37,247 played (0 with min=0) + 7,828 non-played (dnp 6,247, dnd 1,128, inactive 365, nwt 88); **1,711 games**; 229 dates 2025-10-21..2026-12-28; 676 players; 3,422 team-game rows / 1,711 completed games; 1,711 finalized games; 1,258 injury editions (1,257 archive + 1 live refresh) |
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
  (35,084) and 12:30:02Z (34,926), not original ingestion times. There are
  **0** appearance revision rows for **game dates** on or after 2026-12-16:
  all 112,556 revision rows cover game dates 2025-10-21..2026-12-15.
- Final coverage: all 1,711 finalized games have `final_known_from`/
  `final_observed_at` equal to the archive import cutoff; no original final
  observation time exists. Archived injury editions carry the original
  `published_at` but were observed at the import cutoff (1,257 archive +
  1 live refresh at 2026-12-29T07:20:53Z).
- Live observed times exist only in the Part I prospective working capture
  (`data/eval/prospective-2027/working/coverage.sqlite3`): of its 44,971
  appearance rows, 44,931 are the 2026-12-28T10:29:11Z archive-import batch
  and **40 are live refresh observations** (18 at 11:29:31Z + 22 at
  12:49:29Z; 44,931 + 18 + 22 = 44,971); plus live injury refresh
  observations.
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
games: 658/618/569/511/393. The held-out rule is applied to the **669
case-label players** in the 116,325 scored-block cases: **142 of 669 = 21.2%**
held out (all 676 appearance players would give 144; 7 have no scored cases).
All scored blocks including development: 23,715 held-out cases / 9,690
authoritative cases / 3,230 outcomes / 313 eligible debuts / 53 authoritative
debuts. The diagnostic forecast slice (confirmation + final_validation +
diagnostic_repeat) is 17,841 cases / 7,476 authoritative cases / 2,492
outcomes / 281 eligible debuts / 47 authoritative debuts; §3.5 reports the
diagnostic slice.

**DNP handling:** played rows only (`status=played` and minutes > 0; 0 played
rows with min=0). DNP/dnd/inactive/nwt rows are excluded from the minutes
sequence, lags, EWMAs and training targets; absence enters only through
missed-team-game / return-run / rest context. Accuracy labels are
authoritative played outcomes only (actuals present and > 0); verified DNP and
provisional played labels carry **no actuals** and are excluded from accuracy,
never zero-filled. Forecasts are issued for every eligible case so coverage is
counted over the full cohort.

**Compute / memory:** budget fit ≤ 60k rows, ≤ 25 min, ≤ 2.5 GB. Measured in
the final corrected run: fit rows 7,428 (fold 1) and 23,835 (fold 2);
end-to-end 182.9 s; peak RSS **2211 MB** (current RSS by phase ≤
1730 MB); fits 9.9 s / 13.1 s (fold 1 / fold 2; run to
run ~9–15 s per fold); 87,153 forecast cases.

## 2. Method (predeclared before scoring; see `diagnostic-settings.json`)

**Rolling-origin folds** (fit targets must be known before the earliest
forecast origin; fit blocks are development, forecast blocks are diagnostic):

| Fold | Fit blocks / target end | Fit rows / outcomes | Fit cutoff | Forecast blocks | Forecast cases / auth. cases |
| --- | --- | ---: | --- | --- | ---: |
| F1 `fold1_dev_to_confirmation` | development targets ≤ 2026-01-08 | 7,428 / 2,476 | 2026-01-09T12:00:00Z | confirmation | 48,738 / 18,654 |
| F2 `fold2_devconf_to_final` | development+confirmation targets ≤ 2026-04-13 (declared; latest fit target is 2026-04-12) | 23,835 / 7,945 | 2026-10-14T12:00:00Z | final_validation + diagnostic_repeat | 38,415 / 17,841 |

Fit rows after excluding held-out players: F1 7,428 of 9,342 authoritative
played rows (1,914 held-out rows excluded; 354 fit players); F2 23,835 of
29,697 (5,862 excluded; 422 fit players). Fit targets are strictly before the
earliest forecast origin in each fold (F1 origin 2026-01-09T12:00Z; F2 origin
2026-10-14T12:00Z).

**Held-out player slice:** `sha256("seq-holdout-v1|<playerId>")[:8] % 5 == 0`
applied to the 669 case-label players: **142 held out (21.2%)**. Held-out
players are excluded from every fold's fit rows; forecasts and evaluation
still include all cases, and held-out cases are reported as a separate control
slice against the controls and, for cold starts, split by history depth in
§3.5.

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
DB features use only rows with `date <= origin_date - 1 day`. In practice 9 of
the 73 dataset covariates are all-NaN and 9 more are constant on the 36,495-case
accuracy slice (§3.7), so 55 varying dataset columns carry the dataset
information alongside all 34 DB sequence/context columns and the varying
missingness indicators. Model: 13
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
the II.1 comparable-player opening-role prior artifact for the latest fit
cutoff strictly before the origin date, resolved via
`challenger_prior.resolve_prior(..., use_rookie_pool=n_prior==0,
return_case=return_flag)` and drawn as truncated normal minutes with case
seeds; 87,153/87,153 cases used an artifact, 0 fallbacks. Artifact-use counts
are **not** block counts (review F7): `dev_late` (fitCutoff 2025-12-07, sha256
`425e3af8…`) served 49,120 cases = 48,738 confirmation + 382 final_validation
(origins on 2026-10-14, R7); `final_validation` (2026-10-14, `99ca1526…`) served
29,600 = 29,261 final_validation + 339 diagnostic_repeat (origins on
2026-12-09, R7); `prior-artifact.json` / `diagnostic_repeat` (2026-12-09,
`29d405c5…`) served 8,433 = 1,188 final_validation + 7,245 diagnostic_repeat.
The selection rule (latest `fitCutoff < origin_date`) is legal for every case;
`dev_early` (2025-11-15) was loaded but not needed for these origins. Exact
counts are in `diagnostic-run.json` (`ii1PriorControl.usedByArtifactByBlock`).

**Evaluation:** paired minutes evaluation on authoritative played outcomes
with shared Task 2 formulas (sorted-draw CRPS identity — same formula as
`fptsCrps`; median MAE; central 50/80 coverage and width; case weight 1/3;
ISO-week block bootstrap 2,000 reps seed 20261220 with player-cluster
sensitivity) plus calibration (PIT deciles, mean PIT, PIT calibration error
`0.5·Σ|decile share − 0.1|`, 5% tail miss rates; strata by block, fold, lead,
history depth, held-out player, held-out × history depth, cohorts and
missingness). Cross-checked against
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
`e85adc86d93bfd4bc7895407b23d9e3dffef15d6a53934f72dec85a45bf7bbd1`, scorecard SHA-256 `ba388cf3ef409b0e60c6d8ee021ca5bb86115bd2a1c58ed74455c44fe0d53811`. Value ranges over
all 1,200 subset cases (stored in `fpts-subset.json.subsetRanges` /
`minutes-diagnostic.json.coherentSubset.ranges`): candidate coherent minutes
[0.5, 58.0] (head draws [0.5001, 57.9992]), candidate coherent FPTS
[−2.7, 109.15]; `recent_workload` minutes [0.5, 58.0], FPTS [−2.1, 102.7];
`pooled_prior` minutes [0.5, 58.0], FPTS [−2.65, 119.15]. Minutes are bounded
[0.5, 58]; FPTS is not capped and can be negative.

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

Across the pooled depth strata the sequence model's prior-shrunk head and
pooled fallback show a cold-start/thin-history gain (0/1–5/6–20 buckets) but
do not beat the EWMA control for established players, where the point estimate
is a small loss and the under-dispersion is concentrated (21+ bucket 50%
coverage 0.435 vs 0.530, 80% 0.730 vs 0.809). **However, the 0/1–5 gains are
not reproduced on held-out players** (review F4; §3.5): the pure prior for
0-debut applies to everyone, and for 1–5 non-held-out players can have fit
rows in earlier blocks. Treat the cold-start signal as a component hypothesis,
not an established effect. Definitions: `0_debut` here is DB zero prior played
appearances (`n_prior = 0`, 356 cases / 175 outcomes); the label cohort
`debut` is 204 / 100. The 21+ count 31,968/36,495 uses the DB `n_prior`
definition; the label `priorVerifiedAppearances` gives 31,938 (different
definition; not an error).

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
MAE.

**Held-out by history depth (cold-start disclosure; review F4).** Cross-strata
`heldout_depth:*` in `minutes-diagnostic.json` (and `minutes-tables.md`):

| Slice | Depth | Auth. cases / outcomes | `sequence` CRPS | `recent_workload` CRPS | Δ CRPS [95% CI] | Δ MAE [95% CI] |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| held-out | 0 debut | 88 / 41 | 6.911 | 6.688 | +0.2225 [−1.5182, +1.3487] | +1.2903 [−0.9889, +2.7785] |
| in-fit players | 0 debut | 268 / 134 | 6.737 | 8.232 | −1.4956 [−2.4946, −0.5452] | −2.1776 [−3.4572, −0.7993] |
| held-out | 1–5 early | 226 / 103 | 4.288 | 4.195 | +0.0926 [−0.1358, +0.3497] | +0.1601 [−0.3085, +0.8081] |
| in-fit players | 1–5 early | 818 / 367 | 4.593 | 5.034 | −0.4412 [−0.8025, −0.2173] | −0.8612 [−1.4577, −0.4917] |
| held-out | 6–20 | 745 / 277 | 3.590 | 3.746 | −0.1557 [−0.3502, +0.0256] | −0.2433 [−0.5594, +0.0554] |
| in-fit players | 6–20 | 2,382 / 920 | 4.140 | 4.240 | −0.1008 [−0.1891, −0.0134] | −0.2236 [−0.3890, −0.0613] |
| held-out | 21+ | 6,417 / 2,152 | 3.512 | 3.497 | +0.0151 [−0.0481, +0.0811] | +0.1521 [+0.0453, +0.2635] |
| in-fit players | 21+ | 25,551 / 8,576 | 3.660 | 3.639 | +0.0201 [−0.0180, +0.0627] | +0.0767 [+0.0139, +0.1430] |

So the pooled 0-debut and 1–5 gains are driven by in-fit players: on held-out
zero-history cases the candidate is slightly worse than `recent_workload`
(+0.22 CRPS, CI spans 0) and on held-out 1–5 cases neutral (+0.09, CI spans
0). For 0-debut **no case** — held-out or not — has any fit rows (the fallback
is the pure pooled prior for everyone), so the in-fit/held-out difference
there reflects case composition and small-sample noise, not memorisation. For
1–5, non-held-out players can have fit rows in earlier blocks; the held-out
split shows that part of the pooled 1–5 gain is composition/fit exposure
rather than a general thin-history effect. The cold-start signal is therefore
a **component hypothesis, not an established generalisation**; it needs a
predeclared held-out-by-depth test on fresh origins.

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
minutes model. The prior-only advantage is not uniform by held-out slice
(§3.5): on held-out 0-debut cases the order is `recent_workload` 6.688,
`sequence` 6.911, `ii1_prior` 7.679; on in-fit 0-debut cases it is `sequence`
6.737, `ii1_prior` 6.854, `recent_workload` 8.232.

### 3.7 Missing covariates

Two covariate groups are **100% missing on the accuracy slice**, not available
throughout: `miss_matchup` = `miss_advanced` = 36,495/36,495 (constant 1).
`opponent_pace`, `opponent_off_rating`, `opponent_def_rating`,
`context_estimated_pace`, `context_opponent_defensive_rating`,
`closing_minutes_mean`, `closing_usage_rate` and all advanced-opportunity
columns are all-NaN; `team_pace`/`team_off_rating`/`team_def_rating` are
missing for 263 cases. `forecast_lead_hours` and `home_away` are also all-NaN.
Constant columns: `back_to_back` (dataset column; the DB `seq_b2b` carries the
real signal), `home_away_known`, `context_available`, `closing_available`,
`advanced_available`, `opportunity_available`, `target_opponent_known`,
`target_scheduled_tipoff_known`, `origin_schedule_matchup_confirmed`.
Starter-rate columns are missing for 34,306–34,323 cases (starter evidence is
unavailable before 2026-12-16); `role_hmm`, `quarter_closing`, `core_history`
and `schedule` are missing for the 356 zero-history cases; `team_context` is
missing for 498 cases; `current_team_games`/`team_spell_games` for 263;
`prior_team_minutes_mean` for 30,001. In total **9 of 73 dataset covariates are
all-NaN and 9 more are constant** on the accuracy slice; 55 vary, alongside
all 34 DB sequence/context columns and the varying missingness indicators.

The model issues finite forecasts for every pattern; all-missing columns are
carried as NaN (HistGB native handling) with constant indicators and
contribute no information. On the 356 missing-covariate cold-start cases the
candidate gains −1.071 CRPS [−2.163, −0.109] (prior fallback); on the 36,139
complete-covariate cases the contrast is −0.002 [−0.042, +0.041]. The
"missing covariates" audit is exercised by the 356 cold-start, 498
team-context and 263 team-rating cases; it does **not** demonstrate handling of
partially observed matchup/advanced/closing data because those groups are
absent for all accuracy cases in this retrospective dataset.

### 3.8 Calibration detail

Overall PIT deciles (uniform = 0.100 each), from the stored
`arms[*].all.pitHistogram` in `minutes-diagnostic.json` (the "all" rows of
`minutes-tables.md` match):

- `sequence`: **0.1345, 0.1056, 0.1115, 0.0929, 0.0857, 0.0708, 0.0870,
  0.0855, 0.0912, 0.1352** (PIT cal err 0.0868; mean PIT 0.4851; 5% tails
  8.03%/7.46%).
- `recent_workload`: **0.1092, 0.0908, 0.0929, 0.0975, 0.1040, 0.1068,
  0.1105, 0.1047, 0.0940, 0.0898** (PIT cal err 0.0351; mean PIT 0.4957; 5%
  tails 6.29%/4.98%).
- `ii1_prior`: 0.1230, 0.0760, 0.0740, 0.0765, 0.0863, 0.0946, 0.0987, 0.1180,
  0.1438, 0.1091 (PIT cal err 0.0938; mean PIT 0.5292).

The candidate's overall PIT has excess mass in both tails (0.1345 / 0.1352)
and its central intervals are too narrow: tails are too heavy while the centre
is under-covered. (The 1,200-case coherent subset is debut-enriched and has a
different, even heavier-tailed PIT — `coherentSubset.coherentMinutes.
sequence_coherent`: 0.1675, 0.1042, 0.0992, 0.0792, 0.0842, 0.0725, 0.0900,
0.0667, 0.0992, 0.1375, cal err 0.1092 — and must not be cited as the overall
calibration; the earlier §3.8 list mixed those values in.) Full decile/block
tables are in `minutes-tables.md` and `minutes-diagnostic.json`.

## 4. FPTS on the bounded coherent-simulator subset (secondary; after minutes)

1,200 authoritative cases / 1,067 outcomes / 24 ISO weeks. **Caveat:** the
subset deliberately includes all 204 authoritative debut cases, so debuts are
17% of the subset vs 0.6% of the full accuracy sample; these FPTS numbers
demonstrate the coherent-simulator path and the cold-start effect, and are
**not** a representative full-cohort FPTS estimate. Coherence: 1,200/1,200
FPTS draws rescore exactly from the simulated box lines (max abs diff ≤ 1e-6),
1,200/1,200 line minutes match the minute draws, 0 stat-identity violations.
Value ranges over **all 1,200 cases** (review F1: the earlier
[6.5, 58.0]/[1.8, 46.65] figure was the first case only; the aggregation is
fixed and regression-tested): sequence coherent minutes [0.5, 58.0] (head
draws [0.5001, 57.9992]), candidate coherent FPTS [−2.7, 109.15];
`recent_workload` minutes [0.5, 58.0], FPTS [−2.1, 102.7]; `pooled_prior`
minutes [0.5, 58.0], FPTS [−2.65, 119.15]. Minutes are bounded [0.5, 58];
FPTS is not capped and can be negative.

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
| Cold starts | Pure pooled prior for 1,615 forecast cases (DB `n_prior=0`); 356 authoritative / 175 outcomes; label debut 204 / 100; 100% forecast availability on 1,028 eligible / 204 authoritative debut cases; pooled cold-start CRPS −1.071 [−2.163, −0.109] vs recent_workload, but **not reproduced on held-out 0/1–5 slices** (§3.5): 0-debut held-out n=88 Δ+0.2225 [−1.518, +1.349] vs in-fit n=268 Δ−1.4956, 1–5 held-out n=226 Δ+0.0926 vs in-fit n=818 Δ−0.4412; component hypothesis only |
| Missing covariates | Explicit 7 missingness indicators; finite forecasts for all patterns; on the accuracy slice **9 of 73 dataset covariates are all-NaN and 9 more constant** (matchup and advanced 100% missing: 36,495/36,495; opponent/closing/`forecast_lead_hours`/`home_away` all-NaN; starter rates missing ~34,306; 356 zero-history, 498 team-context, 263 team-rating cases vary); complete-covariate contrast −0.002 [−0.042, +0.041] |
| No DNP-as-played zeros | Played rows with min=0 = 0; DNP rows excluded from lags/EWMAs/targets (fixture: pA DNP lag1 = 35, not 0); fit rejects targets ≤ 0; 15,513 DNP cases excluded from accuracy and never zero-filled; unit tests prove mutating DNP draws leaves accuracy unchanged |
| Repeatable fit/forecast cutoffs | F1 fit targets ≤ 2026-01-08, cutoff 2026-01-09T12:00Z; F2 fit targets ≤ 2026-04-13 (latest target 2026-04-12), cutoff 2026-10-14T12:00Z; fit row-key digests and artifact hashes in `diagnostic-run.json`; three independent full runs (implementation ×2, lead rerun) plus the corrected rerun produced identical candidate forecast SHA-256 `f890744a…` and identical fit digests `12fbb2d3…` / `6928d099…`; deterministic-fit rerun in tests matches exactly |
| Held-out player control | 142 of 669 case-label players (21.2%) excluded from fit; all-scored-block slice 23,715 cases / 9,690 authoritative / 3,230 outcomes / 53 authoritative debuts; diagnostic slice 7,476 authoritative cases / 2,492 outcomes: CRPS +0.0029 [−0.0513, +0.0608], MAE +0.1264 [+0.0387, +0.2229]; in-fit CRPS −0.0168 [−0.0545, +0.0224]; held-out × depth in §3.5 |
| Coherence | 1,200/1,200 subset cases rescore exactly from simulated box lines; 1,200/1,200 line minutes match minute draws; 0 stat-identity violations; ranges aggregate all cases: minutes [0.5, 58.0], candidate FPTS [−2.7, 109.15] (recent [−2.1, 102.7], pooled [−2.65, 119.15]) |
| Coverage | 87,153 cases issued by all arms; authoritative available 36,495/36,495; DNP 15,513 and provisional 35,145 only in coverage; debut eligible 1,028/1,028; zero abstentions/fallbacks |
| Shared runner use | Minutes formulas match `pe.evaluate_forecasts` (CRPS/MAE/coverage/width/bootstrap CIs to 1e-10); FPTS subset uses contract store + `pe.evaluate_store` + `pe.build_retrospective_record`/`retrospective_manifest` (`retrospective_diagnostic`, 320 aligned draws) |
| Loader/equivalent keys | Lightweight streaming loader verified against `pe.load_retrospective_envelope` on 120 cases / 13,680 feature cells: 0 key, cohort, actual, canonical or feature mismatches; source hash checks enforced |
| Bounded work | 182.9 s end-to-end; peak RSS 2211 MB (current RSS ≤ 1730 MB); fit rows 7,428/23,835; bounded store; 39 MB total evidence dir (store records 22 MB, fits 16.7 MB) |

## 6. Gate recommendation (descriptive; no release)

- **No release or advance recommendation.** `activationAllowed=false`; the
  diagnostic cannot qualify an arm for release, and the pooled minutes result
  does not support one anyway. **Keep the sequence model as a
  cold-start/thin-history research component, not as a replacement minutes
  model** (review §6.3); the gate is unchanged by the corrections.
- **Minutes:** the compact global sequence head is **neutral overall vs
  `recent_workload`** (CRPS −0.013 [−0.051, +0.028]; MAE +0.030 [−0.026,
  +0.086]) and is **under-dispersed/under-covered** (cov50 0.437 vs 0.519,
  cov80 0.727 vs 0.799; PIT calibration error 0.087 vs 0.035).
- **Where a pooled signal appears (component hypothesis only):** zero-history /
  debut CRPS −1.07 [−2.16, −0.11], 1–5 games −0.33 [−0.62, −0.14], 6–20 games
  −0.11 [−0.20, −0.04]; true-rookie/early-rookie and injury-return cohorts
  improve. This is a prior/pooling effect, not player-identity learning, **but
  it is not reproduced on held-out 0/1–5 slices** (§3.5): 0-debut held-out
  n=88 Δ+0.2225 [−1.518, +1.349] vs in-fit n=268 Δ−1.4956 [−2.495, −0.545];
  1–5 held-out n=226 Δ+0.0926 [−0.136, +0.350] vs in-fit n=818 Δ−0.4412
  [−0.803, −0.217]. For 0-debut every case uses the pure prior (no fit rows
  for anyone), so that split reflects composition/small-sample, not
  memorisation; for 1–5, non-held-out players can have fit rows in earlier
  blocks. The bounded coherent FPTS subset shows a matching −0.198 FPTS CRPS
  gain, but is debut-enriched and secondary.
- **Where it does not:** established players (21+ games: CRPS +0.019, MAE
  +0.092 [0.024, 0.163]), role-change and teammate-absence-opening cohorts,
  and the cross-season final-validation block (+0.049 [−0.012, +0.112]).
- **Next evidence needed before any stronger claim:** (1) dispersion
  recalibration on earlier folds (widen intervals; the under-dispersion is
  fixable and is the main distributional defect); (2) refit on the current
  season's earlier block rather than only the prior season, to test the
  cross-season fold; (3) a cold-start-scoped, predeclared held-out-by-depth
  comparison against `recent_workload` and II.1 on fresh H24 origins under a
  separately versioned protocol (the held-out-by-depth split must be reported
  and the 0/1–5 claim retested); (4) full-cohort FPTS comparison only after
  minutes dispersion is competitive.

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
- Cold-start/thin-history gains are pooled and **not reproduced on held-out
  0/1–5 slices** (§3.5); a fresh-origin cold-start protocol with
  held-out-by-depth reporting is pending.
- Matchup/opponent/closing/advanced evidence is absent for all accuracy cases
  in this retrospective dataset (9 of 73 dataset covariates all-NaN, 9 more
  constant; §3.7), so the model cannot use those groups here and the audit
  does not cover partially observed versions of them.
- II.1 independent-control verification is owned by the II.1 review and
  remains **pending** (review-ii1-ii4); II.8 consumes the II.1 prior artifact
  read-only as a retrospective prior-only control with artifact hashes and
  fit cutoffs verified (`dev_late` `425e3af8…`, `final_validation`
  `99ca1526…`, `prior-artifact` `29d405c5…`).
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
`1ae132e0…`; `model/challenger_sequence.py` `c1c61c3e32451ee2d92fce875c400211180d001e4d6f01c8676dc6c14c1454ad`; tests
`6a6db75019c298863e94d8f89fe434d50394305f4e3ff6ce8f0bb47509b2f0b9`; fixtures `mini_coverage.sqlite3` `98556be0…`, `fixture.json`
`f299f665…`; II.1 artifacts `dev_late` `425e3af8…`, `final_validation`
`99ca1526…`, `prior-artifact` `29d405c5…`. Full artifact manifest:
[hashes.json](../implementation/prospective-2027/part-2-task-8/hashes.json),
which records all 16 evidence artifacts (handoff.md is excluded to avoid
a circular hash) and the model source hash for the final corrected run;
report/handoff hashes are reported in the final handoff message.
