# Part II Task 2 — Signed median bias by player context and conditional center adjustment

- **Status:** bounded retrospective diagnostic only; `provenance.kind =
  "retrospective_diagnostic"`, `diagnostic = true`, `activationAllowed = false`.
  No serving default, dashboard artifact, frozen protocol, main database or
  candidate status changed. No arm is advanced or activated.
- **Owner / task:** Task 2 agent (`ii2-bias`), shared task board `task-1`
  (claimed and completed with this report).
- **Report date (UTC):** 2027-01-01T17:23:00Z (filename label `20270101-172300Z`; local 2027-01-02 01:25 HKT); content/evidence generated 2027-01-01T15:23Z–17:20Z UTC. **Baseline commit:** `c6a4104`
  (`c6a4104f6aae1accc4d4d7bdbb517d0a66dafe6f`); the working tree also carries
  unrelated concurrent Part I Fix 1/4/5 edits that this task did not touch.
- **Predeclaration (written before opening `diagnostic_repeat`):**
  [predeclaration.json](prospective-2027/part-2-task-2-bias/predeclaration.json)
  (SHA-256 `bee37872a770c913fc29b101334b0bed47228d28eb4f32c1ec369f43221990d8`,
  2027-01-01T15:23:02Z) and
  [predeclaration.md](prospective-2027/part-2-task-2-bias/predeclaration.md).
- **Evidence directory (new; the prior Part II.2 `part-2-task-2/` directory was
  not modified):**
  [part-2-task-2-bias](prospective-2027/part-2-task-2-bias/) — `probe.json`,
  `recurrence.json`, `fit-summary.json`, `scorecard.json`, `scorecard.md`,
  `adjustment.json`, `run.log`, `hashes.json`.
- **Handoff:** [handoff.md](prospective-2027/part-2-task-2-bias/handoff.md).
- **Code / tests:** [model/challenger_bias.py](../model/challenger_bias.py),
  [tests/test_challenger_bias.py](../tests/test_challenger_bias.py), symlink
  `model/test_challenger_bias.py`, fixtures under
  [model/fixtures/prospective-2027/bias/](../model/fixtures/prospective-2027/bias/),
  runner
  [run_diagnostic.py](prospective-2027/part-2-task-2-bias/run_diagnostic.py).

## 1. What was implemented

- **`model/challenger_bias.py`** (evaluation-only, module version
  `challenger-bias-1`; never changes serving defaults):
  - reproduced `PRIMARY_WEIGHTS`, `THRESHOLDS`, draw/bootstrap/seed constants
    and a vectorized scorer parity-checked against
    `model.scoring_line.score_scoring_line` / `model.model.score`;
  - signed-error metrics (`signedMedianError` = weighted mean of
    `actual − P50`, weighted median signed error, mean signed error,
    `medianMae`, fraction above P50), CRPS, 50%/80% coverage and width,
    strict-threshold Brier;
  - `season_to_date_median` arm with current-season pre-origin history,
    prior-season fallback and `unavailable` status; histories use only verified
    played positive-minute outcomes and never zero-fill DNP/provisional rows;
  - retained `recent_workload` store loading, caseKey matching, draw parity and
    P50/mean summarization;
  - origin-known context slicing (including Task 2 `returnHorizon` string
    normalization: `'0'`/`0`/`'h0'` → h0, `'1'..'5'` → later), outcome-balanced
    `1/n_leads` weights, ISO-week paired block bootstrap (2,000 replicates,
    seed `20261220`), R1-only sensitivity and scorecard aggregation;
  - predeclared recurrence assessment and shrinkage-weighted fit
    (`fit_center_adjustment`), and a conditional center-adjustment transform
    (`adjust_draws`) with coherent integer box lines, per-draw conversion held
    fixed via deterministic largest-remainder apportionment, exact league
    rescoring and identity/bounds/conversion/median-drift audits;
  - deterministic loaders/assembly helpers for the retained Task 2 and Part
    II.4 artifacts. The module does **not** import or call the concurrently
    edited `online_role_eval.py` builders (`build_pooled_profile`,
    `build_recent_profile`, `run_hmm_common` are never called by the
    diagnostic); base draws are the retained Part II.4 draws.
- **Fixtures** (`model/fixtures/prospective-2027/bias/`, synthetic only, not
  real evidence): `scorecard-example.json`, `adjustment-example.json` (golden
  adjusted lines for normal/identity/upper-clip/lower-clip cases),
  `recurrence-fit-example.json` (pass/fail recurrence + hand-computable
  shrinkage), `history-example.json` (DNP/on-origin/future/prior-season
  exclusions + fallback/unavailable), `workload-example.json` (store matching
  and parity), generated deterministically by `build_fixtures.py`.
- **Tests:** `tests/test_challenger_bias.py`, 44 tests, all passing
  (`python -m unittest model.test_challenger_bias`), including CRPS/Brier/
  coverage parity against the unchanged `challenger_dispersion._crps_row` /
  `_brier_row` / `_quantiles` and `prospective_eval.fpts_flat_metrics` /
  `minutes_flat_metrics`, horizon `'0'`/`'3'` cases, identity/bounds/coherence/
  conversion/rescoring audits, recurrence pass/fail, and runner assembly
  (`base_parity_audit`, `repeated_origin_audit`, `build_case_records`,
  `evaluate_adjustment_for_slice`, `assess_adjustment_gates`,
  `jamal_murray_example`, markdown renderer).
- **Runner:** `run_diagnostic.py probe|fit|evaluate|all`; outputs are
  deterministic and reproduce byte-identically (verified by a second full run).

## 2. Data, blocker and chronology

**Data-availability blocker (explicit).** The local raw-data workspace is not
present in this checkout: `model/subagent_work/data -> /home/aether/Documents/fantasy/data`
is a broken symlink, and there is no `data/player-projections.sqlite3`,
`data/eval/…` replay DB, prior-pool pickle or Task 2 `predictions-merged.npz`.
No raw data was fabricated or downloaded. The diagnostic therefore uses the
retained tracked artifacts listed in the coordinator input manifest; all input
SHA-256s were verified before and after every stage (all manifest hashes match;
`online_role_eval.py` was concurrently edited by unrelated Part I Fix 5b and is
recorded but not used by this diagnostic).

**Serving-path limitation.** Base draws are the retained `hmm_current`
simulator-core draws from Part II.4 (`base.npz`: aligned 320-draw
`counts`/`lineMinutes`/`baseMinutes`/`baseScores`/`usable`). They are labelled
`released_simulator_core` / `hmm_current`. The full calibrated serving path
`quarter-role-closing-6` is **not reconstructible** without the missing database
and is **not** evaluated; every bias statement below describes this simulator
core only, not the full serving path. `baseScores` equals
`fast_score_lines` of the reconstructed lines on 2,308/2,308 fit, 952/952
confirmation_late and 960/960 diagnostic_repeat usable cases (max |diff| 0.0).

**All three slices were already inspected by Part II.4** and are labelled
`retrospective_diagnostic`. No fresh prospective outcomes exist in this
checkout; nothing here can certify release or a prospective protocol.

| Slice | Targets | ISO weeks | Cases / outcomes / usable base | Role |
|---|---|---|---|---|
| `fit` | 2026-03-20..2026-03-29 | 2026-W12..W13 | 2,328 / 776 / 2,308 | recurrence check + adjustment fit only |
| `confirmation_late` | 2026-04-05..2026-04-12 | 2026-W14..W15 | 960 / 320 / 952 | earlier block for recurrence; intermediate diagnostic only |
| `diagnostic_repeat` | 2026-12-16..2026-12-28 | 2026-W51..W53 | 960 / 320 / 960 | later evaluation block; opened once after predeclaration + frozen fit |

Task 4 cases are verified-played authoritative outcomes only (no DNP, no
provisional, no unverified). Task 2 case records join 100% (`legacyCaseId ==
caseId`: 2,328 / 960 / 960) and Task 2 outcomes join 100%
(`targetDate|gameId|playerId`; `actualMinutes` and `fast_score_lines(boxScore)`
match `actualFpts` exactly on 2,328 / 960 / 960). Origin-known Task 2 case
labels provide context; Task 2 outcomes provide pre-origin histories (strictly
`targetDate < origin[:10]`, verified played positive minutes only). Outcomes
after an origin never enter a forecast or arm.

**Weighting.** Each distinct outcome in the analysed selection carries total
weight 1: per-case weight = `1/n_leads` within that selection (1/3 when all
three R1/R3/R7 leads are usable). For the full usable cohorts this is 1/3 when
three leads are present; fit has 6 outcomes with two usable leads and
confirmation_late has 2 with two plus 3 with one (base-unavailable cases), so
weights are recomputed as `1/n_usable_leads` (weight sum equals distinct
outcomes: 772 / 320 / 320). Subsets (slices, arm-matched sets, eligible
role-shift cohort) use the same outcome-balanced rule within the subset, so
arm-matched contrasts are not dominated by multi-lead outcomes. R1-only
sensitivity keeps R1 cases only with weight 1.

## 3. Predeclaration summary

Predeclared before opening `diagnostic_repeat`: three arms plus a conditional
`conditional_center_adjustment` attempted only if a recurrence/attempt gate
passes on the earlier blocks; `season_to_date_median` fallback rule (prior
season flagged `fallback`, else `unavailable`); recurrence rule R1 (fit and
confirmation pooled biases nonzero and same sign), R2 (all four earlier ISO
weeks same sign), R3 (combined |bias| ≥ 0.25 FPTS, 0.25 minutes, 0.05
opportunity/minute), R4 (fit ≥ 100 and confirmation ≥ 60 distinct outcomes),
with the attempt gate requiring **all three** channels; fit rule (direction
bias shrunk toward pooled with `w = n_d/(n_d+50)`, pooled-only if `n_d < 20`;
caps ±6 min / ±0.20 opportunity/min; fit on fit only); and diagnostic gates
D1–D7 for any advance recommendation (D1 recurrence, D2 paired CI on oriented
bias improvement, D3 FPTS CRPS relative harm limits, D4 coverage/Brier limits,
D5 audits, D6 ≥ 50 outcomes / ≥ 3 weeks, D7 chronology/identity).
`activationAllowed=false` for every arm; fresh-evidence gates cannot be met
(320 outcomes / 3 weeks vs project confirmation minimum ≥ 200 outcomes / ≥ 4
weeks and development ≥ 500 / ≥ 8).

## 4. Paired bias scorecard (released simulator core)

`signed median` = weighted mean of `actual − P50` (positive = underprojection);
`median signed` = weighted median of per-case errors; `mean signed` uses the
forecast mean; `MAE` = weighted mean |actual − P50|; `>P50` = weighted fraction
of actual above P50. Availability is over all records in the slice, followed
by analysed cases / distinct outcomes / weight sum.

**fit (2,308 usable cases / 772 outcomes / 2 weeks):**

| Arm | Avail / cases | Avail cases / outcomes | FPTS signed med | FPTS med signed | FPTS mean signed | FPTS MAE | FPTS >P50 | Min signed med | Min med signed | Min mean signed | Min MAE | Min >P50 |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `released_simulator_core` | 2,308 / 2,328 | 2,308 / 772 | +0.5671 | +0.1500 | +0.1436 | 4.2262 | 0.5104 | −0.0380 | −0.1750 | −0.0687 | 5.4020 | 0.4888 |
| `season_to_date_median` | 2,308 / 2,328 (0 fallback) | 2,308 / 772 | +1.2480 | +0.9000 | +0.7490 | 4.5041 | 0.5561 | +0.8890 | +0.3267 | +0.9595 | 5.8725 | 0.5235 |
| `recent_workload` | 63 / 2,328 | 63 / 57 | +1.5461 | +0.3750 | +0.8027 | 4.1284 | 0.5439 | −0.2067 | +0.2450 | −0.2897 | 4.8127 | 0.5088 |

**confirmation_late (952 usable / 320 outcomes / 2 weeks):**

| Arm | Avail / cases | Avail cases / outcomes | FPTS signed med | FPTS med signed | FPTS mean signed | FPTS MAE | FPTS >P50 | Min signed med | Min med signed | Min mean signed | Min MAE | Min >P50 |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `released_simulator_core` | 952 / 960 | 952 / 320 | +0.7019 | +0.1750 | +0.2573 | 4.9603 | 0.5083 | +1.1726 | +1.1500 | +1.0940 | 6.4367 | 0.5573 |
| `season_to_date_median` | 952 / 960 (0 fallback) | 952 / 320 | +1.2449 | +0.9000 | +0.7328 | 5.2307 | 0.5469 | +2.0526 | +1.7600 | +1.9383 | 6.8333 | 0.5792 |
| `recent_workload` | 40 / 960 | 40 / 39 | +1.7067 | +2.5750 | +0.9688 | 5.9112 | 0.6154 | +2.2415 | +2.8667 | +2.1071 | 6.7781 | 0.6410 |

**diagnostic_repeat (960 usable / 320 outcomes / 3 weeks; later evaluation block):**

| Arm | Avail / cases | Avail cases / outcomes | FPTS signed med | FPTS med signed | FPTS mean signed | FPTS MAE | FPTS >P50 | Min signed med | Min med signed | Min mean signed | Min MAE | Min >P50 |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `released_simulator_core` | 960 / 960 | 960 / 320 | +0.9297 | +0.8000 | +0.3722 | 4.2400 | 0.5323 | +0.7075 | +0.7167 | +0.7914 | 4.8526 | 0.5583 |
| `season_to_date_median` | 960 / 960 (3 fallback) | 960 / 320 | +1.2613 | +1.0500 | +0.8709 | 4.3407 | 0.5719 | +1.7035 | +1.4658 | +1.7171 | 5.1037 | 0.6104 |
| `recent_workload` | 124 / 960 | 124 / 116 | +1.1687 | +1.1000 | +0.3847 | 4.6912 | 0.5690 | +0.6132 | +1.0000 | +0.5486 | 5.1046 | 0.5733 |

Observation: the retained simulator core underprojects the median on FPTS in
all three slices (+0.57 / +0.70 / +0.93 FPTS), while its minutes signed bias is
mixed (−0.04 fit, +1.17 confirmation_late, +0.71 diagnostic_repeat).
`season_to_date_median` is more biased and has worse MAE than raw on every
slice for both FPTS and minutes. `recent_workload` has small signed-bias
differences from raw on its matched subset (FPTS abs/MAE slightly lower in fit
and confirmation_late, similar on diagnostic_repeat) but is available on only
63 / 40 / 124 of 2,328 / 960 / 960 cases (60 / 38 / 124 usable-base matches).

**Paired contrasts** (arm A − arm B; negative = A lower; 95% ISO-week block
bootstrap, 2,000 replicates, seed 20261220; paired cases/seeds):

| Slice | Contrast | FPTS signed med Δ [95% CI] | Min signed med Δ [95% CI] | FPTS MAE Δ | Min MAE Δ | Cases / outcomes / weeks |
|---|---|---|---:|---:|---:|---|
| fit | STD − raw | +0.6809 [+0.6468, +0.6919] | +0.9271 [+0.8629, +0.9477] | +0.2779 | +0.4705 | 2,308 / 772 / 2 |
| fit | RW − raw | +0.5786 [+0.5465, +0.6846] | +0.6352 [+0.5791, +0.6522] | −0.0379 | −0.0599 | 60 / 56 / 2 |
| fit | STD − RW | +0.2853 [−0.4942, +0.5209] | +0.5669 [−0.3855, +0.8548] | +0.2013 | +0.5558 | 60 / 56 / 2 |
| confirmation_late | STD − raw | +0.5430 [+0.5222, +0.6812] | +0.8800 [+0.8416, +1.1337] | +0.2705 | +0.3965 | 952 / 320 / 2 |
| confirmation_late | RW − raw | +0.4434 [+0.3961, +0.6958] | +0.3918 [+0.1101, +1.8944] | −0.0421 | −0.4071 | 38 / 38 / 2 |
| diagnostic_repeat | STD − raw | +0.3316 [+0.2825, +0.4569] | +0.9960 [+0.9282, +1.3353] | +0.1007 | +0.2511 | 960 / 320 / 3 |
| diagnostic_repeat | RW − raw | +0.0558 [−0.0176, +0.6500] | +0.0520 [−0.0395, +1.6222] | −0.0170 | +0.1016 | 124 / 116 / 3 |
| diagnostic_repeat | STD − RW | +0.1953 [−0.7167, +0.2564] | +0.8488 [−0.7200, +0.9056] | +0.0448 | +0.2149 | 124 / 116 / 3 |

R1-only sensitivity (weight 1 per outcome): STD − raw FPTS signed
+0.6733 / +0.5122 / +0.2560 on fit / confirmation_late / diagnostic_repeat;
RW − raw FPTS signed +1.2265 (n=17), +0.5125 (n=12), +0.0519 (n=107). Small
R1 RW subsets are descriptive only. Full contrast/interval tables (including
minutes MAE, fraction above P50 and all three arms) are in `scorecard.json`.

## 5. Context slices (origin-known labels; descriptive)

Raw-arm signed median bias (FPTS / minutes), usable cases; full table with STD
and RW columns in `scorecard.json` and `scorecard.md`.

| Slice | fit cases | fit raw FPTS / min | confirmation cases | conf raw FPTS / min | diagnostic cases | diag raw FPTS / min |
|---|---:|---|---:|---|---:|---|
| stable role | 876 | +0.522 / −0.233 | 352 | +1.428 / +1.844 | 478 | +1.002 / +1.316 |
| role change | 923 | +0.572 / +0.375 | 405 | +0.080 / +0.623 | 355 | +0.398 / +0.067 |
| expansion | 589 | +0.880 / +0.690 | 258 | +0.462 / +1.493 | 201 | +0.946 / +0.500 |
| contraction | 334 | +0.449 / −0.021 | 147 | −0.198 / +0.490 | 154 | −0.214 / −0.448 |
| first appearances ≤10 | 146 usable | +0.525 / −0.851 | 79 | +2.231 / +7.473 | 30 | −0.209 / −0.924 |
| first appearances ≤5 | 90 | +0.704 / −0.584 | 24 | +3.027 / +8.825 | 4 | −0.642 / −2.850 |
| injury return | 724 | +0.380 / −0.682 | 276 | +0.075 / +0.953 | 216 | +1.217 / −0.437 |
| injury return h0 | 186 | +0.020 / −2.703 | 60 | +0.111 / −1.260 | 45 | +0.979 / −3.221 |
| injury return later | 538 | +0.504 / +0.014 | 216 | +0.065 / +1.567 | 171 | +1.279 / +0.295 |
| control: hot shooting | 282 | +0.607 / +1.114 | 128 | +0.824 / +2.327 | 122 | +1.503 / +0.754 |
| control: overtime | 106 | −0.061 / −0.092 | 22 | +0.094 / −0.107 | 33 | +0.521 / +0.341 |
| control: one-game spike | 177 | +1.266 / +1.808 | 89 | +0.933 / +2.865 | 31 | +1.585 / +0.746 |
| control: teammate absence opening | 326 | +0.946 / +0.197 | 112 | +1.195 / +1.872 | 52 | +3.154 / +2.802 |

Role uncertainty / history bins (raw FPTS / min, full detail in
`scorecard.json`): roleBin low/mid/high fit +0.566/+0.482/+0.765 etc.; history
thin fit +1.235, confirmation +2.318, diagnostic +1.436 (small cells); the
role-shift direction signs are not stable (fit expansion +0.880 vs contraction
+0.449 for FPTS; diagnostic expansion +0.946 vs contraction −0.214; minutes
fit contraction −0.021, confirmation +0.490, diagnostic −0.448). Subgroups with
fewer than 50 distinct outcomes or fewer than 4 ISO weeks are descriptive only
(all slices are inspected diagnostics; no subgroup is a release claim).

## 6. Audits

- **Repeated origins.** fit 2,308 usable cases / 772 outcomes (leads per
  outcome: 3→765, 2→6, 1→1), weight sum 772 = distinct outcomes; confirmation
  952 / 320 (3→315, 2→2, 1→3), weight sum 320; diagnostic_repeat 960 / 320
  (all three leads), weight sum 320. All leads of an outcome stay in the same
  slice; weight formula = `1/n_usable_leads` holds everywhere; R1-only cases =
  772 / 320 / 320 (one per outcome). No repeated-origin inflation.
- **DNP / zero-history debut.** Full Task 2 `case-labels.jsonl.gz` (116,325
  rows): `authoritative_played` 47,538, `verified_dnp` 20,397,
  `provisional_played` 48,390; by block: development 11,043/4,884/13,245,
  confirmation 18,654/8,688/21,396, final_validation 14,667/5,730/10,434,
  diagnostic_repeat 3,174/1,095/3,315. **Zero** DNP and **zero** provisional
  rows carry `actualMinutes`/actuals (no zero-fill). `outcomes.jsonl.gz`
  (45,075 rows) = 37,247 verified played + 7,828 verified DNP; the history
  index used 37,247 played rows and excluded 7,828 DNP. Retained Task 4 slices
  are 100% authoritative played (0 DNP, 0 provisional). Zero-history/debut
  among usable cases is 0 in all slices; the 20 fit and 8 confirmation_late
  base-unavailable cases are the debut/thin-history cases (STD unavailable on
  them; `first_appearances_le10` 146/166 fit, 79/87 confirmation). STD
  fallbacks: 3 cases in diagnostic_repeat, 0 in fit/confirmation_late;
  unavailable: 20 fit (all 20 cases), 8 confirmation_late, 0 diagnostic_repeat
  (full-cohort availability 2,308/2,328; 952/960; 960/960).
- **Hot shooting / overtime (and other controls).** Full manifest trigger
  counts: hotShootingTrigger 11,296; overtimeTrigger 4,303; oneGameSpike 7,085;
  teammateAbsenceOpening 14,415; debut 1,131; earlyBucket 2,253; injuryReturn
  24,627; roleChange 42,768; stableRole 53,802. Retained cohorts: hot shooting
  282 / 128 / 122 cases, overtime 106 / 22 / 33 cases; raw biases in §5
  (hot-shooting and one-game-spike cohorts show positive FPTS bias in all
  slices; overtime cohort is small and mixed). All control slices are
  descriptive.
- **Provisional stat rows.** 48,390 provisional_played rows exist in the full
  manifest; none enters the retained slices, histories or any metric. No
  provisional outcome was used.
- **Base artifact parity.** Exact `baseScores` = `fast_score_lines` parity on
  all usable cases (max |diff| 0.0). Retained **usable-case** base draws below
  0.5 minutes: 141 draws fit, 73 confirmation_late, 33 diagnostic_repeat; the
  raw slice-wide counts 6,541 / 2,633 / 33 also include the 20×320 fit and
  8×320 confirmation_late zero-minute placeholder rows for base-unavailable
  cases (diagnostic_repeat has no unusable rows). Base draws above 48 minutes:
  26 / 17 / 0 draws (the `hmm_current` core is not clipped at 0.5; the
  adjustment transform would clip only adjusted draws).
- **Jamal Murray (player ID `1627750`; name from
  `model/nba-player-names.json`).** 15 retained cases (9 fit, 3
  confirmation_late, 3 diagnostic_repeat). `prior` = origin-known career
  verified appearances; STD `n` = current-season verified played games before
  the origin day; P50s in FPTS / minutes; signed error = actual − P50.

| Slice | Target | Lead | Role context | prior / STD n | Actual FPTS / min | Raw P50 | STD P50 | RW P50 | Signed err (raw / STD / RW) |
|---|---|---|---:|---:|---|---|---|---|---|
| fit | 2026-03-24 | R1 | stable | 67 / 67 | 17.7 / 37.94 | 23.15 / 36.64 | 23.85 / 36.12 | — | −5.45 / −6.15 / — |
| fit | 2026-03-24 | R3 | stable | 66 / 66 | 17.7 / 37.94 | 23.27 / 36.54 | 23.93 / 36.14 | — | −5.57 / −6.23 / — |
| fit | 2026-03-24 | R7 | contraction | 63 / 63 | 17.7 / 37.94 | 23.45 / 36.54 | 23.85 / 36.12 | — | −5.75 / −6.15 / — |
| fit | 2026-03-25 | R1 | stable | 67 / 67 | 44.4 / 41.27 | 22.65 / 36.14 | 23.85 / 36.12 | — | +21.75 / +20.55 / — |
| fit | 2026-03-25 | R3 | stable | 66 / 66 | 44.4 / 41.27 | 23.45 / 36.58 | 23.93 / 36.14 | 22.32 / 34.50 | +20.95 / +20.47 / +22.08 |
| fit | 2026-03-25 | R7 | stable | 64 / 64 | 44.4 / 41.27 | 23.20 / 36.12 | 23.70 / 36.10 | 20.57 / 33.00 | +21.20 / +20.70 / +23.83 |
| fit | 2026-03-27 | R1 | stable | 69 / 69 | 32.65 / 39.37 | 23.82 / 36.79 | 23.85 / 36.17 | — | +8.83 / +8.80 / — |
| fit | 2026-03-27 | R3 | stable | 67 / 67 | 32.65 / 39.37 | 23.10 / 36.09 | 23.85 / 36.12 | — | +9.55 / +8.80 / — |
| fit | 2026-03-27 | R7 | stable | 65 / 65 | 32.65 / 39.37 | 23.02 / 36.17 | 23.85 / 36.12 | — | +9.63 / +8.80 / — |
| confirmation_late | 2026-04-06 | R1 | stable | 73 / 73 | 20.1 / 38.30 | 25.00 / 37.25 | 23.85 / 36.54 | — | −4.90 / −3.75 / — |
| confirmation_late | 2026-04-06 | R3 | stable | 72 / 72 | 20.1 / 38.30 | 23.20 / 36.79 | 23.93 / 36.35 | — | −3.10 / −3.83 / — |
| confirmation_late | 2026-04-06 | R7 | stable | 71 / 71 | 20.1 / 38.30 | 24.95 / 36.79 | 23.85 / 36.17 | — | −4.85 / −3.75 / — |
| diagnostic_repeat | 2026-12-17 | R1 | stable | 98 / 23 | 33.2 / 39.12 | 22.55 / 35.33 | 23.65 / 35.75 | 21.85 / 35.00 | +10.65 / +9.55 / +11.35 |
| diagnostic_repeat | 2026-12-17 | R3 | stable | 97 / 22 | 33.2 / 39.12 | 22.48 / 35.75 | 23.70 / 35.81 | — | +10.72 / +9.50 / — |
| diagnostic_repeat | 2026-12-17 | R7 | stable | 95 / 20 | 33.2 / 39.12 | 22.48 / 35.67 | 23.70 / 35.81 | — | +10.72 / +9.50 / — |

The example is traceable from `caseKey`/`legacyCaseId` in `scorecard.json`
under `jamalMurray`; it shows the core's median both over- and under-projecting
the same player across games and how the matched STD and RW sample sizes differ
(STD uses 20–73 current-season games; RW is present on only 3 of 15 cases,
primary on 2 and secondary on 1).

## 7. Conditional center adjustment — evidence insufficient; no arm forced

The predeclared recurrence rule was evaluated only on the earlier blocks
(`fit` + `confirmation_late`), before opening `diagnostic_repeat`. Target cohort
= usable verified role-shift cases (`roleChange=true`, known `roleDirection`):
fit 923 cases / 404 distinct outcomes; confirmation_late 405 / 168 (both exceed
the R4 minima).

| Channel | fit bias | conf bias | combined | earlier ISO weeks (W12 / W13 / W14 / W15) | magnitude threshold | Rules failed | Passes? |
|---|---:|---:|---:|---|---:|---|---|
| minutes | +0.3752 | +0.6228 | +0.4479 | +1.0371 / +0.1935 / +2.5029 / +0.3395 | 0.25 | — | **yes** |
| opportunity rate | +0.0076 | +0.0109 | +0.0086 | +0.0216 / +0.0038 / +0.0610 / +0.0034 | 0.05 | R3 (magnitude) | no |
| FPTS | +0.5716 | +0.0797 | +0.4271 | +1.3999 / +0.3442 / +1.3106 / **−0.1057** | 0.25 | R2 (W15 sign) | no |

The table values are the final outcome-balanced weights within the evaluated
role-shift cohort (each distinct outcome total weight 1); an earlier first-pass
using the raw 1/3 full-cohort weights had given FPTS fit +0.780 / confirmation
+0.042, W15 −0.178 and opportunity rate +0.0114, with the same rule failures
(R2 on W15 sign and R3 on magnitude). The reweighted figures are the frozen
evidence in `recurrence.json` and `adjustment.json`.

**Attempt gate = false** (all three channels were required). Therefore, per the
predeclaration, **no conditional center adjustment arm was fitted or evaluated
on `diagnostic_repeat`**; `fit-params.json` was not written and no adjusted
metrics, CRPS/coverage/Brier contrasts or D2–D7 gate results are reported.
`adjustment.json` records the evidence-insufficient finding
(`channelsPassed=["minutes"]`, `channelsFailed={"fpts":["R2_..."],
"opportunity_rate":["R3_..."]}`; `diagnosticAdvance=false`;
`activationAllowed=false`). No arm was forced.

Why the evidence is insufficient: minutes bias recurs consistently, but the
per-minute opportunity-rate bias is an order of magnitude below the predeclared
non-trivial magnitude (0.0086 vs 0.05 opportunity/min), and FPTS bias flips
sign in confirmation week 2026-W15 (−0.1057); the role-shift direction signs
also disagree across blocks (e.g., contraction FPTS bias +0.449 fit, −0.198
confirmation). This is exactly the sparse/inconsistent case the brief asks not
to force.

**Transform and fit are still delivered as reusable, tested code** for a future
predeclared attempt: additive `deltaMin`/`deltaRate` at a verified role shift,
shrinkage `delta_{c,d} = w_d·b_{c,d} + (1−w_d)·b_c`, `w_d = n_d/(n_d+50)`
(pooled-only when `n_d < 20`), caps ±6 min / ±0.20 opp/min, identity for
non-role-shift or zero-effect cases, coherent integer lines, per-draw
conversion held fixed, exact rescan, bounds `[0.5, 58.0]`, conversion and
median-drift audits. Synthetic fixtures verify hand-computed shrinkage,
identity bit-for-bit, bounds clipping, physical identities and exact rescoring.

**Conversion-preservation review follow-up (explicit).** During review two
conversion issues were found and fixed: (i) `conversion_diagnostics` initially
summed makes/attempts for the two-point label instead of differencing
`fgm − fg3m` / `fga − fg3a` (fixed); (ii) independent per-draw half-up rounding
of makes produced systematic attempts-weighted cohort drift on real fit cases
(up to ~1.2 pp 2P and ~3.3 pp 3P under tested deltas, e.g. the reviewer's
`delta_rate=+0.02` case). Makes are now apportioned by a deterministic
largest-remainder rule over per-draw conversion targets, so cohort conversion
moves only with attempt-mix composition. On a 200-case real fit sample
(seed 20261220) with tested deltas (`rate+0.02`, `min+2`, `both+2/+0.02`,
`both−2/−0.02`, `fitlike −1.5/+0.01`), mean absolute per-case cohort drift
after the fix is 0.00007–0.00208 (2P), 0.00004–0.00132 (3P) and
0.00040–0.00336 (FT), but **low-attempt cases can still exceed the predeclared
0.005 per-case audit tolerance** (in the sample: 2P up to 12/200 cases,
3P up to 11/200, FT up to 31/200 depending on the delta; worst 0.022 2P,
0.018 3P, 0.100 FT when a case has only a handful of attempts and composition
shifts). The predeclared tolerance was **not** loosened; the audit would flag
such cases (`conversionPreserved=false`) if the adjustment were ever evaluated,
and any future protocol should predeclare a pooled-cohort conversion check or
an attempt-count floor. The real diagnostic never invoked the adjustment, so
this caveat does not affect any result in this report.

## 8. Decision and recommendation

- **`activationAllowed = false` for every arm; no arm advances; no release
  statement.** The serving model, dashboard, protocol and main database are
  unchanged; `hmm_dispersion` / `task2_dispersion_1p5` were neither used nor
  applied (Task 1 is separate).
- **Bias scorecard:** descriptive only. The retained `hmm_current` core
  underprojects its median on FPTS in all three inspected blocks (+0.57/+0.70/
  +0.93), and its minutes bias is mixed; `season_to_date_median` is uniformly
  more biased and worse in MAE; `recent_workload` is only sparsely available
  and its matched-subset differences from raw are small/uncertain in
  diagnostic_repeat (FPTS signed +0.056 [−0.018, +0.650]).
- **Conditional center adjustment:** **not justified** by the predeclared
  earlier-block recurrence rule; evidence is insufficient/inconsistent, so no
  adjustment arm is advanced. If reconsidered, the next evidence should
  predeclare a role-shift cohort with fresher/earlier blocks showing a
  non-trivial opportunity-rate magnitude and sign stability (especially not a
  confirmation-week sign flip), and a smaller/clipped/attempt-floor conversion
  audit policy. The implemented transform/fit/tests are ready for that future
  attempt but were not exercised on `diagnostic_repeat`.
- **Fresh evidence remains open.** No claim about fresh prospective outcomes or
  the full `quarter-role-closing-6` serving path can be made: raw data is
  absent, the full path is not reconstructible, and all retained slices are
  inspected diagnostics; `diagnostic_repeat` has 320 outcomes over 3 ISO
  weeks, below the project's confirmation/development minima.

## 9. Commands, tests, reproduction and runtime

Run from the project root with the pinned interpreter
(`PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python`):

```bash
# all 44 tests (OK, ~0.6 s)
model/.venv/bin/python -m unittest model.test_challenger_bias -v

# regenerate synthetic fixtures deterministically (optional; test checks round-trip)
model/.venv/bin/python model/fixtures/prospective-2027/bias/build_fixtures.py

# full diagnostic: probe -> fit -> evaluate (~81 s)
model/.venv/bin/python implementation/prospective-2027/part-2-task-2-bias/run_diagnostic.py all

# stages can be run separately (probe, fit, evaluate); fit never loads diagnostic_repeat
model/.venv/bin/python implementation/prospective-2027/part-2-task-2-bias/run_diagnostic.py fit
model/.venv/bin/python implementation/prospective-2027/part-2-task-2-bias/run_diagnostic.py evaluate

# fixture/manifest integrity (read-only)
model/.venv/bin/python -m model.fixture_integrity verify

# evidence byte hashes (paths are relative to the project root; run from root)
sha256sum -c implementation/prospective-2027/part-2-task-2-bias/SHA256SUMS
```

A second full `all` run produced byte-identical `probe.json`,
`recurrence.json`, `fit-summary.json`, `scorecard.json`, `scorecard.md` and
`adjustment.json` (see `hashes.json`). Input artifact SHA-256s were verified
before/after each stage; all coordinator-manifest hashes matched.

## 10. Open limitations / dependencies

1. Missing raw-data workspace and unreconstructible full serving path (above);
   all evidence is a bounded retrospective diagnostic on retained
   `hmm_current` core draws.
2. All three slices were previously inspected by Part II.4; no untouched
   holdout. `diagnostic_repeat` is 320 outcomes / 3 ISO weeks; week-block CIs
   are coarse and descriptive.
3. Evaluation slices contain verified-played outcomes only; DNP/provisional/
   unverified coverage is outside this diagnostic (audited separately from the
   full manifest; no zero-filled outcomes).
4. `recent_workload` matches are sparse (63/40/124 cases; 60/38/124 usable) and
   mostly R1-only from the Part II.2 store (92 of 124 diagnostic_repeat
   matches); the 7 in-cohort overlaps between Task 8 and Part II.2 stores are
   draw-identical. Three-arm matched subset: 60 / 38 / 124 usable cases.
5. The conditional adjustment was not evaluated on real data (attempt gate
   false); the transform's per-case conversion audit caveat above applies to
   any future use. `fit-params.json` was not produced.
6. Role/context labels are origin-known Task 2 case labels; realized sustained
   workload belongs to grading and was not used. Some Task 2 `returnHorizon`
   values are string integers (`'0'..'5'`), normalized here.
7. The concurrent Part I Fix 5b edits to `online_role_eval.py` and the
   Part I Task 2 case-manifest directory were not touched; hashes were verified
   before and after the run and matched the coordinator manifest snapshot
   (`online_role_eval.py` working-tree hash recorded in `hashes.json`).
8. No change to fixtures/tests/evidence outside this task's write scope; no
   git commit or push was performed (lead integrates).

## 11. Evidence index

| Artifact | Content |
|---|---|
| `predeclaration.json` / `.md` / `.sha256` | frozen split, arms, fallback, recurrence/fit rules, D gates; SHA-256 `bee37872…` |
| `probe.json` | retained-data metadata/availability probe, input/helper hashes, base parity, joins (no bias metrics) |
| `recurrence.json` | per-channel earlier-block recurrence table and rule outcomes (attempt gate false) |
| `fit-summary.json` | fit-stage summary (no parameters frozen) |
| `scorecard.json` / `scorecard.md` | per-slice arm summaries, availability/fallbacks, paired ISO-week contrasts, R1 sensitivity, slices, audits, Jamal Murray example |
| `adjustment.json` | attempt-gate decision, passed/failed channels, evidence-insufficient finding |
| `hashes.json` | baseline commit, input artifact hashes, helper hashes, module/test/fixture/runner/evidence hashes, predeclaration and report hashes |
| `handoff.md` | baseline, changed files, exact commands, tests, artifact hashes, counts, limitations |
