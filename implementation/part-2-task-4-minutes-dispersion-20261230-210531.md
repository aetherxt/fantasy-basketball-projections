# Part II.4 — Role- and lead-aware minutes dispersion

**Status:** bounded retrospective/diagnostic only. `activationAllowed=false`;
no serving default, dashboard artefact or release gate changes. Every contract
record carries `provenance.kind = "retrospective_diagnostic"` and
`diagnostic = true`; `releaseEligibleRate = 0.0`. No Git commit/push was made
(assignment-owned files only).

- **Task brief:** [plan/tasks.md Part II.4](../plan/tasks.md)
- **Shared contract:** [coordinator/contract.md](prospective-2027/coordinator/contract.md)
- **Evidence directory:** [implementation/prospective-2027/part-2-task-4/](prospective-2027/part-2-task-4/)
- **Handoff:** [handoff.md](prospective-2027/part-2-task-4/handoff.md)
- **Challenger module:** [model/challenger_dispersion.py](../model/challenger_dispersion.py)
- **Tests:** [tests/test_challenger_dispersion.py](../tests/test_challenger_dispersion.py) (`model/test_challenger_dispersion.py` symlink)
- **Fixtures:** [model/fixtures/prospective-2027/dispersion/](../model/fixtures/prospective-2027/dispersion/)
- **Fit parameters:** [fit/params.json](prospective-2027/part-2-task-4/fit/params.json)
- **Primary scorecard:** [scorecard/scorecard.json](prospective-2027/part-2-task-4/scorecard/scorecard.json) · [tables](prospective-2027/part-2-task-4/scorecard/scorecard-tables.md)
- **Secondary scorecard:** [scorecard-confirmation_late/scorecard.json](prospective-2027/part-2-task-4/scorecard-confirmation_late/scorecard.json) · [tables](prospective-2027/part-2-task-4/scorecard-confirmation_late/scorecard-tables.md)
- **Analyses:** [analysis-diagnostic_repeat.json](prospective-2027/part-2-task-4/analysis-diagnostic_repeat.json) · [analysis-confirmation_late.json](prospective-2027/part-2-task-4/analysis-confirmation_late.json)
- **Reproduction check:** [fit/reproduction-check.json](prospective-2027/part-2-task-4/fit/reproduction-check.json)
- **Hashes:** [hashes.json](prospective-2027/part-2-task-4/hashes.json)

Baseline source: Git HEAD `30e2a02d2ea26479b86b50e9a1836b2143285b49` at start
of the assignment (untracked assignment files listed in the handoff). Shared
modules actually used by the runs:
`model/prospective_eval.py` `dd835ed3…` (lead's envelope label-merge fix
landed during the task; the Checkpoint-0 hash in the contract was
`a363eb8d…`), `model/prospective_contract.py` `9e6c1046…`,
`model/online_role_eval.py` `4d46c0a8…` (unmodified).

## 1. What was implemented

`model/challenger_dispersion.py` extends the Task 2 symmetric dispersion
transform without touching `model/online_role_eval.py`:

```text
m' = clip(c + d * (m - c), lo, hi)        c = issued base median minutes
lo, hi = (0.5, 58.0)                      Task 2 form; configurable for audit
```

- **Transform.** `transform_draws` applies a per-case factor `d`, keeps the
  centre fixed on the case's issued base median, bounds exposure, and
  re-simulates chance counts conditional on `m'` from the same profile rates,
  conversion and Gamma–Poisson count parameters, using the same RNG stream
  (`[seed, DISPERSION_SEED]`) and fallback count scaling as Task 2.  For
  non-zero-dispersion cases with default centre/bounds it reproduces
  `online_role_eval.dispersion_lines` bit-for-bit (fixture + unit test).
  **Zero-dispersion guard:** when every base draw is identical (`range <=
  1e-9`) the factor cannot move exposure, so the transform is an identity
  (base lines/scores unchanged).  This intentionally differs from Task 2,
  which would re-simulate chance counts at the unchanged exposure; the
  confirmation-late audit showed that artifact raises FPTS CRPS from 5.793 to
  7.517 on 9 zero-dispersion cases (§5.3).
- **Strata** (`strata_for`, `DEFAULT_BINS`): actual forecast lead
  `leadHours` (`near <= 48 h`, `mid <= 120 h`, `far > 120 h`; fallbacks
  `forecast_lead_hours`, `leadOffsetDays`); role uncertainty from
  `hmm_predictive_p10/p50/p90` relative interval width
  `(p90-p10)/max(p50,1)` (`low < 0.5`, `mid < 0.9`, `high >= 0.9`, with
  normalised `hmm_state_*` entropy fallback); verified history depth from
  `history_played_count` (`thin < 20`, `medium < 60`, `deep >= 60`, with
  `hist_games_l20` / `hist_games_*` / `hmm_evidence_games` fallbacks).  The
  three axes form a 27-cell primary stratum `lead|role|history`.  `rest_days_gap`
  is recorded and binned separately (`short <= 3`, `medium <= 7`, `long > 7`)
  and is **not** used as forecast lead.
- **Variants/arms:** `raw` (base `hmm_current`, `d=1`), `pooled` (one fitted
  scale), `partially_pooled` (27-cell scales shrunk toward pooled),
  `partially_pooled_rest_gap` (sensitivity: same fit/shrinkage over
  `restGap|role|history`), `task2_dispersion_1p5` (existing Task 2 fixed
  factor reference).
- **Fit** (`fit_dispersion`): chronological earlier fold split by target date
  into fold A (fit) and fold B (held-out OOF).  Fold A selects pooled `d` and
  raw per-cell `d_hat`; shrinkage `k` is selected on fold B only using
  per-case candidate-grid metrics interpolated at fold-A-derived factors
  (out-of-fold final-draw residuals); final pooled/per-cell factors are then
  refitted on A+B with `d_cell = (n*d_hat + k*d_pooled)/(n + k)`, `n` = cell
  distinct-outcome count.  Selection rule matches Task 2 tuning: lowest
  weighted `(FPTS CRPS + minutes CRPS)`, tie-break weighted FPTS mean Brier;
  zero-dispersion cases are excluded from learning.  Sparse/unsupported cells
  fall back to the pooled transform.
- **Coherent rescoring adapter:** `rescore_lines` validates each transformed
  line through `model.scoring_line` (minutes stripped from the integer count
  dict) and rescores with `model.score`; `verify_rescoring` compares the exact
  released scorer against the fast score vector on every draw.
- **Evidence runner:** `implementation/prospective-2027/part-2-task-4/run_diagnostic.py`
  regenerates coherent `hmm_current` base lines/minutes/profile from origin
  evidence (`EvidenceIndex` strict, `attach_production_models(...,
  include_hmm=True, include_priors=True, fit_mode="retrospective_prefix_fit")`,
  same setup as `_evidence_for_origin`), stores bounded base-draw artifacts,
  builds contract-shaped records, and scores with the shared
  `prospective_eval.evaluate_store` runner (320 aligned draws, 2,000 week-block
  bootstrap reps, seed 20261220, outcome-level weights).

## 2. Data, chronology and cohorts

| Role | Slice | Targets | Cases / outcomes | Base usable | Basis |
|---|---|---|---:|---:|---|
| Fit / development fold | confirmation early–late Mar (13 origin groups) | 2026-03-20..2026-03-29 | 2,328 / 776 authoritative played; 2,308 learning cases | 2,308 | fold A `03-20..03-24` (788 usable, 265 outcomes); fold B `03-25..03-29` (1,507 usable, 505 outcomes); 13 usable zero-dispersion cases excluded; 20 unavailable `hmm_current` |
| Primary diagnostic | `diagnostic_repeat` (18 origin groups) | 2026-12-16..2026-12-28 | sampled 960 / 320 outcomes (of 3,174 played, 1,058 outcomes in block) | 960 | 3 ISO weeks (W51 390, W52 519, W53 51); deterministic outcome sample seed `part-2-task-4-diagnostic-repeat`; all 3 leads per outcome (R1/R3/R7 → 320 each); full block label-usable 3,169/3,174 = 99.84% |
| Secondary diagnostic | `confirmation_late` (13 origin groups) | 2026-04-05..2026-04-15 | sampled 960 / 320 outcomes (of 1,302 played, 434 outcomes) | 952 | 2 ISO weeks (W14, W15); 8 unavailable cases (true debuts/thin history) → 8 abstained cases per arm; near 320 / mid 317 / far 315 cases |

Fit config is frozen in `fit/params.json`; `fitCutoffUtc = 2026-03-29T00:00:00Z`
(all fit origins ≤ `2026-03-28T12:00Z`; diagnostic origins start
`2026-12-09T12:00Z`).  Each distinct player-game outcome carries total weight
1; origins of the same outcome are weighted equally (`1/n_origins`; equal to
Task 2's `1/3` when all three R1/R3/R7 origins are present).

**Why an earlier confirmation window rather than the development block?**
Development block history depth reaches only ~34–43 prior appearances
(q95 = 34) while `diagnostic_repeat` is deep-history (median 79, q95 = 104);
a development-fold fit would leave the deep-history cells empty.  The
Mar 20–29 confirmation window is still strictly earlier than both diagnostic
slices (Dec 2026 and Apr 2026) and supports all 27 cells (12–190 fit outcomes
per cell).  All blocks are inspected Task 2 blocks, so everything is labelled
development/diagnostic; no fresh prospective origins exist.

**Lead vs rest gap.** `forecast_lead_hours` is **missing for every row** in the
Task 2 envelope (`target_scheduled_tipoff_known = 0`, `home_away_known = 0`):
the replay dataset did not carry origin-known scheduled tipoffs, so the
origin-known lead feature cannot be reconstructed.  The challenger therefore
uses the envelope's actual replay-tipoff `leadHours` (near 29.0–39.5 h, mid
77.0–87.5 h, far 173.0–183.5 h); `forecast_lead_hours` and `leadOffsetDays`
fallbacks are implemented and fixture-tested.  `rest_days_gap` = target date
minus last prior played game date, so it mechanically includes the lead
window: far leads are 100% `long` (320/320 primary, 315/315 secondary), while
near-tip cases span short/medium/long (primary 39/113/168; secondary
262/44/14).  Primary Pearson correlation between `leadHours` and
`rest_days_gap` is 0.04 (0.35 secondary); the cross-tab, not the correlation,
shows the mechanical overlap.

## 3. Fit results (earlier fold, OOF final-draw residuals)

- **Pooled scale:** `d_pooled = 1.55` (fold A 1.40, fold B 1.55), close to
  Task 2's development-selected 1.50.
- **Shrinkage selection on held-out fold B** (fold-A factors only, 1,507 cases
  / 505 outcomes, objective = weighted FPTS CRPS + minutes CRPS):

| k | 0 | 10 | 25 | **50** | 100 | 200 | 400 | 800 | 1600 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| OOF objective | 7.2499 | 7.2496 | 7.2444 | **7.2390** | 7.2413 | 7.2428 | 7.2424 | 7.2422 | 7.2421 |
| OOF mean Brier | 0.11328 | 0.11324 | 0.11313 | **0.11307** | 0.11320 | 0.11324 | 0.11321 | 0.11319 | 0.11318 |

  Selected `k = 50` (out-of-fold objective better than raw cells `k=0` and
  near-full pooling `k=1600`).
- **Per-cell scales:** raw fold-A+B `d_hat` spans 1.00–2.00 (noisy: e.g.
  `far|mid|thin` 1.95, `mid|mid|thin` 2.00, all thin cells at 1.00);
  final shrunk factors span 1.309–1.726 with `shrinkWeight = n/(n+50)` between
  0.194 and 0.792 (mean 0.561); all 27 cells populated in the fit fold (12–190
  outcomes).  Full 27-cell table: `analysis-*.json` → `fitSummary.cellFactors`
  and `sparseBuckets.cells`.  Rest-gap sensitivity fit: pooled 1.55, `k = 50`,
  27 cells.
- **Fit-fold and OOF metrics** (final module; in-sample includes the 13
  zero-dispersion cases as identity, `fit/reproduction-check.json`; OOF fold B
  excludes zero-dispersion and was unchanged by the guard):

| Arm | In-sample FPTS CRPS | In-sample min CRPS | OOF fold-B FPTS CRPS | OOF fold-B min CRPS | OOF obj | OOF mean Brier | OOF fC80 | OOF mC80 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| raw | 3.0186 | 4.0704 | 3.0555 | 4.2863 | 7.3419 | 0.11262 | 0.699 | 0.526 |
| pooled (1.55) | 3.0471 | 3.9464 | 3.0828 | 4.1592 | 7.2420 | 0.11317 | 0.736 | 0.679 |
| partially_pooled (k=50) | 3.0451 | 3.9424 | 3.0803 | 4.1574 | 7.2377 | 0.11297 | 0.739 | 0.680 |
| task2_dispersion_1p5 | 3.0463 | 3.9474 | 3.0827 | 4.1501 | 7.2328 | 0.11329 | 0.753 | 0.706 |

  On the earlier fold, widening improved minutes CRPS strongly and coverage,
  while FPTS CRPS was roughly flat/slightly worse (OOF raw 3.0555 vs
  transformed 3.080–3.083); partial pooling was marginally best among the
  fitted transforms on OOF objective, Task 2's fixed 1.5 was marginally best
  on the combined objective, and all three were close.  This already foreshadows
  the small/unstable partial-pooling gains on the later slices.

## 4. Main diagnostic results

### 4.1 Primary: `diagnostic_repeat` (960 cases / 320 outcomes / 3 ISO weeks)

| Arm | FPTS CRPS | Min CRPS | FPTS med MAE | Min med MAE | FPTS cov50 | FPTS cov80 | FPTS w80 | Min cov50 | Min cov80 | Min w80 | Mean Brier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| raw | 2.9795 | 3.6712 | 4.2400 | 4.8526 | 0.4281 | 0.7333 | 12.047 | 0.3115 | 0.5792 | 9.004 | 0.10666 |
| pooled | **2.9691** | **3.5654** | 4.2584 | 4.8526 | **0.4750** | **0.7865** | 13.251 | **0.4573** | **0.7427** | 13.914 | 0.10664 |
| partially_pooled | 2.9706 | 3.5735 | 4.2386 | 4.8526 | 0.4677 | 0.7792 | 13.116 | 0.4500 | 0.7250 | 13.473 | 0.10664 |
| partially_pooled_rest_gap | 2.9647 | 3.5687 | 4.2402 | 4.8526 | 0.4656 | 0.7750 | 13.087 | 0.4510 | 0.7219 | 13.456 | 0.10646 |
| task2_dispersion_1p5 | 2.9707 | **3.5654** | 4.2518 | 4.8526 | 0.4740 | 0.7781 | 13.098 | 0.4458 | 0.7313 | 13.475 | 0.10663 |

Paired outcome-weighted differences (left − right; negative is better):

| Contrast | FPTS CRPS Δ | Min CRPS Δ | FPTS cov80 Δ | Min cov80 Δ |
|---|---:|---:|---:|---:|
| pooled − raw | −0.0104 | −0.1058 | +0.0531 | +0.1635 |
| partially_pooled − raw | −0.0089 | −0.0977 | +0.0458 | +0.1458 |
| partially_pooled − pooled | +0.0015 | +0.0081 | −0.0073 | −0.0177 |
| rest_gap − partially_pooled | −0.0059 | −0.0048 | −0.0042 | −0.0031 |
| task2_1.5 − raw | −0.0088 | −0.1058 | +0.0448 | +0.1521 |

The shared scorecard's week-block bootstrap (2,000 reps, seed 20261220) gives
`pooled − raw` FPTS CRPS −0.01036 [−0.02431, −0.00956], `partially_pooled − raw`
−0.00886 [−0.01399, −0.00517], `task2_1p5 − raw` −0.00878 [−0.01560, −0.00324];
all are small (−0.3% to −0.35% relative) but their reported week-block CIs
exclude zero (only 3 ISO weeks in this bounded slice, so interpret CIs
descriptively).

### 4.2 Secondary: `confirmation_late` (960 sampled cases; 952 usable / 320 outcomes / 2 ISO weeks)

| Arm | FPTS CRPS | Min CRPS | FPTS cov50 | FPTS cov80 | FPTS w80 | Min cov50 | Min cov80 | Min w80 | Mean Brier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| raw | 3.5220 | 4.9126 | 0.3235 | 0.6345 | 11.511 | 0.2616 | 0.4590 | 9.852 | 0.13197 |
| pooled | 3.5130 | **4.6645** | 0.3624 | 0.7006 | 12.965 | 0.3771 | 0.6471 | 15.243 | 0.13130 |
| partially_pooled | 3.5120 | 4.6823 | **0.3676** | 0.7006 | 12.878 | 0.3666 | 0.6429 | 14.787 | 0.13131 |
| partially_pooled_rest_gap | **3.5112** | 4.6803 | **0.3676** | **0.7027** | 12.869 | 0.3666 | 0.6429 | 14.814 | 0.13103 |
| task2_dispersion_1p5 | 3.5174 | 4.6758 | 0.3613 | 0.6943 | 12.831 | 0.3624 | 0.6408 | 14.758 | 0.13137 |

Paired differences: `pooled − raw` FPTS CRPS −0.0090 / min CRPS −0.2482;
`partially_pooled − raw` −0.0099 / −0.2304; `partially_pooled − pooled`
−0.0009 / +0.0178; `rest_gap − partially_pooled` −0.0009 / −0.0020;
`task2_1.5 − raw` −0.0046 / −0.2368.  Coverage: FPTS cov80 +0.0662
(pooled/partial), minutes cov80 +0.1880 / +0.1838.

### 4.3 Interpretation

- **Widening is clearly better than raw for interval calibration** on both
  slices: minutes 80% coverage rises from 0.579→0.743 and 0.459→0.647; FPTS
  80% coverage from 0.733→0.787 and 0.635→0.701.  Minutes CRPS improves by
  0.10–0.25 and FPTS CRPS by 0.005–0.010.
- **Pooled dispersion-only is the strongest simple arm overall.**  It has the
  best minutes CRPS in both slices and the best FPTS CRPS among calibrated arms
  in the primary slice; it matches Task 2's fixed 1.5 within noise and the
  refit `d = 1.55` is stable.
- **Partial pooling shows no reliable gain over pooled and is mixed:** worse
  than pooled on both CRPS in `diagnostic_repeat` (+0.0015 FPTS, +0.0081
  minutes) and better on FPTS CRPS by 0.0009 in `confirmation_late` but worse
  on minutes CRPS (+0.0178); its interval coverage is slightly lower in both.
  The role/lead/rest-gap cell effects estimated on the earlier fold are noisy
  and do not replicate consistently; the rest-gap sensitivity arm is
  essentially tied with the lead-based partial arm, so a lead-specific effect
  is not established by this bounded diagnostic.

## 5. Audit

### 5.1 Exact rescoring after transform

`verify_rescoring` validated every transformed line through
`model.scoring_line.validate_scoring_line` (complete 16-count identities,
two-point inequality, points/rebound identities) and rescored with the exact
`model.score` Decimal path under `PRIMARY_WEIGHTS`:

| Slice | Arm | Checked draws | Invalid lines | Out-of-bounds minutes | max abs diff | Within 1e-9 |
|---|---|---:|---:|---:|---:|---|
| diagnostic_repeat | all 5 arms | 307,200 each | 0 | 0 | 0.0 | yes |
| confirmation_late | all 5 arms | 304,640 each | 0 | 0 | 0.0 | yes |

Raw base lines also validate: 0 invalid, max diff 0.0 (primary and secondary).
The fast score vector equals the exact scorer to 0.0 on every transformed
draw in both slices.  Coherent count simulation keeps `min` aligned with
`new_minutes`, shooting identities hold, and opportunity counts track
exposure (fixture test: correlation of `fga` with transformed minutes > 0.7).

### 5.2 Centre, post-bound median drift, minute caps and exposure bounds

- Centre = issued base median; **median drift is zero on every case**:
  diagnostic_repeat 960/960 cases |shift| ≤ 7.1e-15; confirmation_late
  952/952 cases |shift| ≤ 7.1e-15; 0 cases with |shift| > 0.5 min.  Symmetric
  `d` around the median preserves the median even when bound clipping occurs
  in the tails.
- Bounds `(0.5, 58.0)` (Task 2 form; within contract [0, 72]).  Base draws
  include values below 0.5 (raw min 0.155 primary / 0.0083 secondary): 14
  cases/33 draws in `diagnostic_repeat`, 33 cases/73 draws in
  `confirmation_late`.  Transformed draws floored at 0.5: pooled 320 cases /
  3,820 draws (1.24% of draws) primary, 369 / 3,684 secondary; upper cap 58:
  6 cases/14 draws primary, 7 cases/13 draws secondary; `newMax = 58.0`,
  `newMin = 0.5`.  Capped-case medians did not move (0/960, 0/952 > 0.5 min),
  i.e. post-bound median shifts are nil.
- Raw max minutes 48.0 primary, 52.3 secondary; base draws above 48: 0 cases
  primary, 10 cases (5 outcomes, mean actual 34.99 min) secondary.

### 5.3 Zero dispersion

- `diagnostic_repeat`: 0 zero-dispersion cases (min base range 1.53 min).
- `confirmation_late`: 9 cases / 7 outcomes with identical base minutes;
  minutes median unchanged and minutes CRPS unchanged under every arm.
- **Audit finding and fix:** under Task 2-style re-simulation the 9
  zero-dispersion cases had FPTS CRPS 5.793 (raw) vs 7.517 (pooled/partial)
  even though their minutes cannot change; the zero-dispersion guard makes
  those cases identity, so all arms now score 5.793 and rescoring is exact.
  This is the only deliberate deviation from bit-for-bit Task 2 behaviour and
  only applies when `range(base minutes) <= 1e-9`; it never fires in the
  primary slice or fit learning (13 fit zero-dispersion cases are excluded
  from learning).

### 5.4 Sparse buckets and shrinkage

- Primary: 11 of 26 observed cells have < 20 outcomes (124 cases / 53
  outcomes); secondary: 7 cells (68 cases / 41 outcomes).  No cell fell back
  to pooled on the diagnostic slices (`fallbackCases = 0`): all cells had fit
  support, but 11 primary cells had fit support of only 12–39 outcomes
  (shrink weights 0.19–0.44), e.g. `near|low|thin` fit n=12 → weight 0.19;
  `far|low|thin` fit n=15 → 0.23; `far|mid|thin` fit n=32 → 0.39.
- Sparse-cell performance (primary): raw 3.072/4.213 (FPTS/min CRPS) → pooled
  3.050/4.057 → partial 3.060/4.080; minutes cov80 0.565 → 0.718 → 0.677.
  Secondary sparse cells: raw 3.478/6.968 → pooled 3.751/6.546 → partial
  3.748/6.608; minutes cov80 0.147 → 0.338 → 0.353.  Shrinkage behaves as
  designed (sparse cells sit between raw-cell and pooled factors), but raw
  per-cell optima are noisy and partial pooling still does not beat pooled
  on CRPS; in secondary sparse cells widening improves coverage but worsens
  FPTS CRPS (raw 3.478 vs pooled 3.751).
- Non-sparse cells: primary raw 2.966/3.591 → pooled 2.957/3.493 → partial
  2.957/3.498; secondary raw 3.525/4.755 → pooled 3.495/4.520 → partial
  3.494/4.534.

### 5.5 Near-tip vs multi-day leads

| Slice / stratum | Cases | Raw FPTS/min CRPS | Pooled | Partially pooled | Rest-gap partial |
|---|---:|---|---|---|---|
| primary near-tip ≤ 48 h | 320 | 2.984 / 3.650 | 2.963 / 3.544 | 2.964 / 3.557 | 2.958 / 3.548 |
| primary multi-day > 48 h | 640 | 2.977 / 3.682 | 2.972 / 3.576 | 2.974 / 3.582 | 2.968 / 3.579 |
| secondary near-tip ≤ 48 h | 320 | 3.494 / 4.842 | 3.507 / 4.618 | 3.519 / 4.637 | 3.514 / 4.630 |
| secondary multi-day > 48 h | 632 | 3.536 / 4.948 | 3.516 / 4.688 | 3.509 / 4.705 | 3.510 / 4.706 |

Minutes CRPS and coverage improve for both leads in both slices.  FPTS CRPS
improves at multi-day leads in both slices (primary −0.005, secondary −0.020
pooled) but at near-tip leads only in the primary slice; in
`confirmation_late` widening slightly worsens near-tip FPTS CRPS (raw 3.494 vs
pooled 3.507 / partial 3.519).  This lead interaction is not stable across
the fit and diagnostic windows (the fit fold's near-tip cell raw factors were
similar to other cells, 1.0–1.7, mean ≈ pooled), so the fitted partial arm
does not capture it.  Report this as an open, data-hungry lead effect rather
than evidence for the current partial arm.

### 5.6 Role uncertainty and history-depth strata (primary FPTS/min CRPS)

| Stratum | Cases | Outcomes | Raw | Pooled | Partially pooled | Rest-gap partial |
|---|---:|---:|---|---|---|---|
| role low (<0.5 rel width) | 282 | 157 | 3.374 / 3.071 | 3.355 / 2.983 | 3.355 / 2.985 | 3.354 / 2.984 |
| role mid | 383 | 235 | 2.931 / 3.478 | 2.922 / 3.380 | 2.922 / 3.384 | 2.914 / 3.374 |
| role high (≥0.9) | 295 | 153 | 2.665 / 4.495 | 2.661 / 4.363 | 2.666 / 4.382 | 2.658 / 4.380 |
| history thin (<20) | 77 | 27 | 3.025 / 4.437 | 3.017 / 4.351 | 3.036 / 4.365 | 3.015 / 4.354 |
| history medium (20–59) | 229 | 77 | 2.833 / 4.293 | 2.809 / 4.080 | 2.800 / 4.096 | 2.796 / 4.083 |
| history deep (≥60) | 654 | 218 | 3.025 / 3.363 | 3.020 / 3.293 | 3.023 / 3.297 | 3.018 / 3.296 |

High role-uncertainty cases benefit most in minutes CRPS (4.495 → 4.363
pooled) and have the widest base forecasts; thin-history cells are where the
partial arm does least well (FPTS CRPS 3.036 vs raw 3.025 / pooled 3.017),
consistent with sparse fit support and noisy cell optima.  Secondary strata:
role high 304 cases raw 3.052/5.948 → pooled 3.053/5.585; history thin 114
cases raw 3.177/6.900 → pooled 3.495/6.506 (FPTS CRPS worsens in thin-history
secondary cases while minutes CRPS/coverage improve).

### 5.7 Overtime audit

- `overtimeTrigger` cohort (prior trigger game went to OT): primary 33 cases /
  20 outcomes: raw FPTS/min CRPS 5.061/8.602 → pooled 5.014/8.136 → partial
  5.059/8.241; secondary 22 cases / 21 outcomes: raw 3.473/2.329 → pooled
  3.519/2.500 → partial 3.481/2.462.  Too few cases for a reliable OT cohort
  estimate.
- Origin-known OT tendency (`quarter_ot_game_rate > 0` or
  `quarter_ot_minutes_mean > 0`): primary 99 cases/46 outcomes raw 3.672/3.861
  → pooled 3.611/3.748 (minutes cov80 0.616 → 0.848); secondary 150/64 raw
  3.733/3.288 → pooled 3.726/3.261 (partial 3.708/3.259).
- **Base draws above 48 minutes** (forecast already allows OT exposure):
  secondary 10 cases / 5 outcomes, mean actual 34.99 min; raw FPTS/min CRPS
  4.524/1.124 → pooled 4.750/1.546 → partial 4.728/1.504.  Widening hurts
  cases whose base forecast already carries OT-range exposure.  Recommended
  follow-up (not applied here to keep the primary transform Task 2-shaped):
  suppress or cap upper-tail widening for base draws > 48 min, and audit
  against realised OT games once uncapped OT labels exist.
- **Label limitation:** authoritative Task 2 labels rarely exceed 48 minutes
  (whole confirmation block max 48.49 with 3 cases > 48; our primary and
  secondary slices have actual max 43.77 / 43.82 minutes; no realised >48
  games in either slice).  Realised target-game overtime exposure therefore
  cannot be scored on these bounded slices; OT findings rely on the trigger
  cohort, origin-known OT tendency and base draws above 48.

### 5.8 Lead vs rest gap, and what was held fixed

`rest_days_gap` mixes forecast lead with days between games (far lead ⇒ long
rest; near tip spans short/medium/long).  A rest-gap sensitivity arm uses the
identical fit/shrinkage machinery over `restGap|role|history`; it is nearly
identical to the lead-based partial arm (primary 2.9647/3.5687 vs
2.9706/3.5735; secondary 3.5112/4.6803 vs 3.5120/4.6823) and sometimes folds
in absence/return information (long rest).  It does not establish that rest
gap should replace forecast lead, and lead-specific behaviour is not stable
(§5.5).  The primary stratifier remains `leadHours` with `rest_days_gap` kept
separate and reported.

Held fixed: base minutes centre (issued median), base role/HMM opportunity
model and per-minute rates, conversion and count parameters (same profile
rates/conversion/countParameters for the conditional re-simulation), draw
budget (320 aligned draws), seeds (per-case prepared seed; same for all arms),
scoring revision `37f110a6426b573b`/primary weights, cohort and evaluation
weights.  Changed: only the exposure dispersion factor per case and the
resulting conditional count/shot draws and scores.

## 6. Gate recommendation (descriptive; no release)

**No candidate advances; `activationAllowed=false`; serving model unchanged.**
This is a bounded retrospective diagnostic on already-inspected Task 2 blocks,
not a prospective test.

- **Strongest simpler arm:** `pooled` dispersion-only (refit `d = 1.55`,
  matching Task 2's 1.5): consistent minutes CRPS/coverage gains on both
  slices and FPTS CRPS gains of −0.009 to −0.010 (about −0.3%); it is the
  recommended control/candidate for any future prospective comparison.
- **Partially pooled role/lead-aware variant:** not supported over pooled by
  the diagnostic evidence (mixed FPTS CRPS ±0.0015, worse minutes CRPS
  +0.008/+0.018, no coverage gain).  Sparse cells, unstable near-tip lead
  behaviour and noisy per-cell optima make the additional complexity
  unjustified at this sample size.
- **Follow-ups before any prospective test:** (1) upper-tail/OT guard for base
  draws > 48 min; (2) keep the zero-dispersion identity guard; (3) larger
  fit fold (more development weeks) and more diagnostic/confirmation ISO weeks
  if role/lead interactions are to be estimated; (4) freeze a separately
  versioned protocol with fresh eligible origins for pooled vs raw (and, if
  desired, a predeclared lead-only partial variant), plus an explicit
  label-evidence requirement for realised overtime minutes; (5) reviewer owns
  candidate selection and final release decisions.
- **No release gate is claimed**; the scorecard sample (320 outcomes / 3 weeks
  primary, 320 outcomes / 2 weeks secondary) is far below the protocol's
  headline minima and uses inspected blocks.

## 7. Tests, commands, runtime and reproduction

Tests (26 tests, all pass):

```bash
cd /home/aether/Documents/fantasy/fantasy-projections
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 \
  model/.venv/bin/python -m unittest model.test_challenger_dispersion -v
# Ran 26 tests in 0.33s — OK
```

Coverage: strata and source fallbacks, lead vs rest gap separation, overtime
flags, Task 2 bit-for-bit parity (scalar and per-quarter count-parameter
branches), golden transform fixture, centre/median drift, custom bounds,
zero-dispersion guard, coherent counts, exact rescoring (including corrupted
line/mismatch detection), out-of-fold fit/shrinkage golden fixture, rest-gap
sensitivity fit, deterministic fit, factor lookup/fallbacks, metric parity
with shared `prospective_eval` formulas, aggregation and diagnostics.

Commands used (run from the repository root; DB read-only immutable; 2 worker
processes; scratch under `/tmp` was not needed):

```bash
# 1. Fit fold base draws + parameters (2,308 usable cases; 16 origin groups)
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python \
  implementation/prospective-2027/part-2-task-4/run_diagnostic.py fit --workers 2

# 2. Primary diagnostic base draws (diagnostic_repeat, 960 cases; 18 groups)
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python \
  implementation/prospective-2027/part-2-task-4/run_diagnostic.py diag \
  --slice diagnostic_repeat --workers 2

# 3. Primary analysis: transform variants, contract store, scorecard, audits
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python \
  implementation/prospective-2027/part-2-task-4/run_diagnostic.py analyze \
  --slice diagnostic_repeat --reset-store

# 4. Secondary diagnostic slice (confirmation late weeks)
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python \
  implementation/prospective-2027/part-2-task-4/run_diagnostic.py diag \
  --slice confirmation_late --workers 2
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python \
  implementation/prospective-2027/part-2-task-4/run_diagnostic.py analyze \
  --slice confirmation_late --reset-store

# 5. Fixtures (only if regenerating)
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python \
  model/fixtures/prospective-2027/dispersion/build_fixtures.py
```

Runtime (wall clock, 2 workers, under concurrent multi-agent CPU load):
fit generation + fit **564.4 s (9.4 min)**; primary diagnostic generation
200.8 s; primary analysis 114.2 s → **fit + primary diagnostic 879.4 s
(14.7 min)**, inside the ~15 min bound.  Secondary diagnostic generation
128.9 s + analysis 107.9 s (3.9 min) → **total 1,116 s (18.6 min)** for both
slices including the earlier-fold fit.  Fit reproduction check took 315.9 s
(no DB; recomputed in-sample metrics and refit from saved grid arrays under
the final module).  Evidence size ≈ 108 MB (largest: two contract stores
36 MB + 35 MB; each 4,800 records); bounded and well under 1 GB.

Contract/store verification: both stores loaded and validated by
`prospective_contract.load_forecast_package` and scored by
`prospective_eval.evaluate_store`; primary 4,800 records (960 cases × 5 arms,
all `issued`), secondary 4,800 records (4,760 `issued` + 40 `abstained` for 8
unavailable cases × 5 arms); provenance kind `retrospective_diagnostic`,
`diagnostic=true`, `releaseEligibleRate=0.0`; primary coverage 960/960
authoritative played available (100%), secondary 952/960 (99.17%).

**Provenance note (fit snapshot).** `fit/params.json` was generated before the
final zero-dispersion guard and diagnostic-sampling fixes; its
`inputs.script.sha256` records that fit-stage script snapshot
(`fit/params.json` hash `86f51b9a…` is also the `fitParams` hash recorded in
the frozen store manifests).  The guard changes only zero-dispersion cases,
which are excluded from fit learning (13 cases).  `fit/reproduction-check.json`
re-runs `fit_dispersion` from the saved grid arrays with the final module:
pooled factor, selected `k`, all 27 `cellFactors`, OOF rows and rest-gap params
reproduce **exactly** (`fitReproductionAllTrue`), and the in-sample fit-fold
table in §3 is recomputed under the guard.  The OOF fold-B table is unchanged
(fold B excludes zero-dispersion cases).

## 8. Open dependencies and limitations

1. **Actual vs origin-known lead:** `forecast_lead_hours` is missing for all
   Task 2 envelope rows because scheduled tipoff was not origin-known
   (`target_scheduled_tipoff_known=0`); `leadHours` uses the *replay* tipoff.
   A true pre-tip implementation should use the origin-known scheduled tipoff;
   the `forecast_lead_hours` path is implemented and fixture-tested.
2. **History-depth shift:** fit fold is 32% deep (≥60) / 12% thin; primary
   diagnostic is 68% deep / 8% thin; secondary is 44% deep / 12% thin.  Thin /
   medium cells rely on 12–39 fit outcomes; deep diagnostic cases extend
   beyond fit max history (70 vs 100+).  Role/lead partial-pooling estimates
   are prior-dominated for thin cells and extrapolated for the deepest.
3. **Overtime labels:** realised target-game overtime exposure above 48
   minutes is almost absent from the authoritative Task 2 labels (max 48.49
   in confirmation; 0/960 primary and 0/952 secondary actual > 44 min); OT
   audit relies on trigger cohort, origin-known OT tendency and base draws
   > 48.  Needs uncapped OT label evidence before acting on §5.7.
4. **Sample size / blocks:** 320 outcomes per slice (primary 3 ISO weeks,
   secondary 2 ISO weeks) of already-inspected blocks; no fresh prospective
   origins, no release qualification.  Week-block bootstrap CIs are
   descriptive and narrow due to few weeks.
5. **Lead interaction instability:** near-tip FPTS CRPS worsens under widening
   in `confirmation_late` while improving in `diagnostic_repeat`; a lead-aware
   transform may be real but is not estimable from the Mar 20–29 fit window
   at this sample size.
6. **Fit snapshot / shared-module drift:** fit artifact predates the final
   zero-dispersion guard (reproduced exactly; see §7); lead's
   `prospective_eval.py` changed during the task (envelope label merge,
   `dd835ed3…`); shared contract modules were not edited by this task.
7. **Task 2 integration:** this challenger is not registered in any protocol
   or dashboard; `model/challenger_dispersion.py` exposes the transform/fit/
   factor/rescoring adapter for the coordinator/reviewer if a future
   prospective comparison is frozen.  `online_role_eval.py` was not edited;
   the `hmm_dispersion` arm remains the Task 2 1.5 arm.
