# Independent review — Part II.1–II.4 (opening-role prior, robust workload update, duration transitions, minutes dispersion)

Reviewer: `review-ii1-ii4` (shared task `task-17`). Date: 2026-12-31T04:45Z
(12:45 HKT). Scope: [plan/tasks.md](../../../plan/tasks.md) Part II intro +
II.1–II.4, [contract.md](contract.md), [plan/workflow.md](../../../plan/workflow.md),
and each task's report, handoff, module, tests, fixtures and saved evidence.
Read-only audit: no code, evidence, test, plan or fixture was modified; only
this file was written. Full suite was not run (lead runs it); only the four
focused test modules and independent read-only recomputations were run.
All commands below ran from the project root with
`PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python`.

## 1. Verdict summary

| Task | Verdict | Headline | Gate conclusion | Arms worth a future protocol |
| --- | --- | --- | --- | --- |
| II.1 opening-role prior | **Pass-with-findings** (minor) | Broad 3.1890 → strat 3.1733 CRPS (Δ −0.0156, 95% CI −0.037..+0.030); recent_workload 3.0345 stronger | Do not advance standalone; descriptive only | No (revisit combined with workload + origin-known position/bio) |
| II.2 robust workload | **Pass-with-findings** (moderate) | `recent_workload` 2.97384 vs `robust_workload` 2.98342 (Δ +0.00957, CI spans 0); minutes medMAE +0.0703 [0.035, 0.135] worse; trigger fires for 98.3% of players | Do not advance; keep frozen adapter/control | No; keep as control/adapter (II.3 uses it) |
| II.3 duration transitions | **Pass-with-findings** (minor–moderate) | fixed 2.9176 vs constant 2.9695 vs duration 2.9654; duration−constant −0.0041 (CI spans 0); late-horizon and teammate-return subsets favour duration descriptively; both below fixed | Do not advance; keep fixed workload adapter as control | No as-is; duration signal only, needs reshaped reversion emission + new origins |
| II.4 dispersion | **Pass-with-findings** (minor) | raw 2.9795 → pooled 2.9691 → partial 2.9706 CRPS; minutes CRPS −0.106 (raw→pooled), min cov80 0.579→0.743; pooled strongest simple arm | Do not advance partially pooled; `pooled` (d=1.55) strongest simpler arm | **Yes, pooled dispersion-only** as candidate/control vs raw in a future prospective protocol, with conditions (§6) |

Overall: **implementation and diagnostics for all four tasks are valid and the
descriptive conclusions are supported**; none fails. The lead's merge-log gate
recommendations match the evidence. Findings are reporting/evidence-hygiene
issues (one materially misleading II.2 contrast cell; one II.2 prose/table
contradiction; one II.3 magnitude misstatement; an unexplained stale traceback
in II.3 `run.log`; II.1 table transcription errors; II.4 unpersisted pre-guard
audit number) plus a small number of open caveats. None changes the
no-release / no-activation conclusion or the selection recommendation.

## 2. What was verified independently (not just read from reports)

For each task I re-derived the headline numbers from the saved 320-draw stores
and the shared envelope's authoritative actuals, rather than trusting
`scorecard.json` alone, and cross-checked report tables against artifacts.

- **II.1**: recomputed from `store/forecast-records.jsonl` + envelope actuals
  (n=550 matched, weight sum 183.333, 11 ISO weeks): broad CRPS **3.188973**,
  minutes medMAE **5.864152**, cov50/cov80 **0.4800/0.7582**, min cov50/80
  **0.470909/0.750909**; stratified CRPS **3.173348**, medMAE **5.848036**,
  cov50/cov80 **0.4818/0.7673**, min cov50/80 **0.470909/0.761818**. All match
  report §5 and the scorecard to 6 dp. Contrast recomputed −0.015625; scorecard
  week-block CI [−0.036730, +0.029770] matches report. By-block: 3.03398→2.99238
  (`diagnostic_repeat`), 3.35934→3.37228 (`final_validation`) — matches §5.
  Controls: retained `online_update` 3.18897 (Δ 0.00000 vs broad), `pooled_fixed`
  3.98844, `recent_workload` 3.03454; `recent_workload − broad` = −0.15443
  [−0.42959, −0.04132], −4.84% — matches §6. Reconstructed broad vs retained
  `online_update`: FPTS cov50 0.48000 vs 0.47455 (= 3/550 cases), consistent
  with the text.
- **II.2**: recomputed from the store (478 matched, 159.333 weighted, 2 weeks):
  retained 2.97384 / rebuilt 2.97384 / robust 2.98342 CRPS; medMAE 4.19806 /
  4.19806 / 4.22772; min medMAE 4.68725 / 4.68725 / 4.75754; cov50 0.4916 /
  0.4916 / 0.5021; cov80 0.7824 / 0.7824 / 0.7971 — all match §5. Contrast
  robust−recent CRPS +0.00957 [−0.02447,+0.02836] / cluster
  [−0.01458,+0.03428]; rebuilt−recent CRPS 0, Brier −0.00003
  [−0.00004,−0.00002]. **Rebuilt-vs-retained parity independently confirmed**:
  1,258/1,258 cases, 0 mismatches above 1e-5 FPTS, max |ΔFPTS| = 3.0e-6,
  max |Δminutes| = 0.0. Fit table re-read from `robust-params.json`: fit base
  9.05317 → robust 9.02875 (minutes 5.09389→5.06660, opportunity
  3.95928→3.96215); validation base 8.07213 → robust 8.09146 (minutes
  4.54931→4.53609, opportunity 3.52282→3.55536); selected clip 1.5,
  persistence 2, fast 7 d, slow 14 d, threshold 1.0. Episode table reproduced
  from `episode-summary.json` (253 episodes = 149 expansion + 104
  contraction; 250 evaluable; alerts 48/51 vs 49/52; false 27/35 vs 29/37;
  missed 13/3 vs 14/3; 3 censored; delay medians 3.5/5.0 vs 4.0/5.0). Per-game
  accuracy reproduced (recent minutes MAE 5.0188, medAE 4.0500, bias +0.0513,
  opp 3.5992/3.000/+0.0991; robust 5.0785/3.9317/+0.1700,
  3.6179/3.0169/+0.1162; within ±2 0.638/0.633). Trigger summary reproduced
  (1,237/1,258 = 98.3%; minutes 1,024; rate 1,207; OT rows 64,274/64,549 =
  99.57%, 275 flagged; robust−rebuilt m_hat mean +0.121, median +0.096,
  MAE 0.385).
- **II.3**: recomputed from store + `transition-audit.jsonl` + envelope actuals
  on the primary next-appearance slice (1,165 cases; 513 authoritative; 3
  weeks; role 764/355; early n=173, late n=182): fixed **2.9176**, constant
  **2.9695**, duration **2.9654**, composed **2.9900**; duration−constant
  FPTS CRPS **−0.0041**, medMAE **−0.0161**, Brier **−0.00037**;
  duration−fixed **+0.0477**, constant−fixed **+0.0518**; role-cohort
  2.8471 / 2.9221 / 2.9161 / 2.9321 (duration−constant −0.0059); early +0.0049;
  late −0.0163; teammate-returned −0.0361; absent-at-trigger −0.0349;
  no-teammate-evidence −0.0032. All match report §5 and `evaluation-summary`.
  **Fixed-vs-retained parity independently confirmed** against
  `predictions-merged.npz`: 1,400/1,400 cases, max |ΔFPTS| = 3.05e-6, minutes
  draws identical (0.0). Isolation artifacts re-read: identical all/pre
  emission profiles 1,400/1,400; weight = 1−hazard 916/916 active role-arm
  rows; stable cases identical across fixed/constant/duration 477/477; role
  cases differing constant vs duration 458/923, identical 465 = reverted
  before origin; composed hazard/weight identical to duration 1,400/1,400.
  Hazard fit re-read: constant coefficients (−0.322, +0.219, −0.067, +0.172),
  duration (0.015, −0.638, +0.187, −0.105, +0.241); validation NLL 713.04 vs
  692.98; fit-fold NLL 776.43 vs 761.48; refit NLL 1,486.17 vs 1,451.58;
  development 1,061 episodes (586/475), 963 events / 2,169 exposures,
  reversions 554/216/107/58/28, 98 censored all at t=5, 94 teammate-absent;
  folds 572/1,130/527 and 489/1,039/436; candidate table confirms
  `duration_log` (5 params, 692.98) chosen over `duration_log_t1` (6 params,
  692.91, 0.06–0.07 better) by the 0.25-NLL parsimony rule, and constant
  penalty 4 (713.04) selected. Curves match the report table; audit-case mHat
  values (17.97/16.90/16.68; 20.93/18.33/19.28; 18.87/17.50/17.58;
  20.53/18.48/19.09) and hazards/weights match `expected.json` and
  `hazard-params.json`.
- **II.4**: recomputed from both 320-draw stores + envelope actuals:
  primary (960 matched, 320 weight, 3 weeks): raw 2.9795 / pooled 2.9691 /
  partial 2.9706 / rest-gap 2.9647 / task2_1.5 2.9707 CRPS; medMAE 4.2400 /
  4.2584 / 4.2386 / 4.2402 / 4.2518; cov80 0.7333 / 0.7865 / 0.7792 / 0.7750 /
  0.7781; Brier 0.10666 / 0.10664 / 0.10664 / 0.10646 / 0.10663 — exact match
  to §4.1. Secondary (952 usable, 320 weight, 2 weeks): raw 3.5220 / pooled
  3.5130 / partial 3.5120 / rest-gap 3.5112 / task2 3.5174; cov80 0.6345 /
  0.7006 / 0.7006 / 0.7027 / 0.6943; Brier 0.13197 / 0.13130 / 0.13131 /
  0.13103 / 0.13137 — exact match to §4.2. Audit numbers re-read from
  `analysis-*.json` and match: fit cells 27, shrink 0.194–0.792 (mean 0.561),
  factors 1.309–1.726, raw factors 1.00–2.00, fit outcomes 12–190; OOF k grid
  k=50 best 7.2390 (k=0 7.2499, k=1600 7.2421); sparse cells 11/26 and 7;
  fallbackCases 0; primary sparse raw 3.072/4.213→pooled 3.050/4.057→partial
  3.060/4.080, min cov80 0.565→0.718→0.677; near-tip/multi-day, role/history
  strata, lead×rest-gap crosstab (far 100% long; near 39/113/168; Pearson
  0.04/0.35), caps (floor 320 cases/3,820 draws primary, 369/3,684 secondary;
  cap 6/14 and 7/13; 0 medians shifted >0.5), rescoring (307,200 and 304,640
  draws per arm; 0 invalid, 0 OOB, max diff 0.0), OT (primary 33/20, secondary
  22/21; base >48 secondary 10 cases/5 outcomes, mean actual 34.99; raw
  4.524/1.124 → pooled 4.750/1.546 → partial 4.728/1.504) — all match.
  **Zero-dispersion audit reproduced independently**: 9 cases/7 outcomes
  (base range ≤1e-9; primary 0); post-guard all five arms score **5.7934**;
  emulating the pre-guard re-simulation on those 9 cases via
  `challenger_dispersion._resimulate_lines` at d=1.55 with saved
  base/profile/seed gives **7.5167**, matching the report's 7.517.
  **Raw-arm parity (not claimed in the report) verified**: II.4 `raw` draws
  reproduce retained Task 2 `hmm_current` on 952/952 usable cases with
  max |ΔFPTS| = 3.05e-6 and max |Δminutes| = 2.1e-6 (float32).

Hashes/tests: II.1 `hashes.json` 42/42 entries and byte sizes match; II.2
module/tests/fixture/params hashes and store records/scorecard SHA match
`run-summary.json`; II.3 module, tests, hazard-params, store records and
canonical manifest hash match (`748847c3…` is the canonical manifest hash
carried in records/run-summary; file SHA is `c2452002…`); II.4 `hashes.json`
38/38 entries match. Stores validate: 3,000 / 3,774 / 5,600 / 4,800 + 4,800
records, 0 conflicts, all `retrospective_diagnostic` + `diagnostic=true`
(4,760 issued + 40 abstained in II.4 secondary; all other stores issued).
Targeted tests: **22 + 18 + 15 + 26 = 81 tests, all OK** in 0.77 s / 0.70 s /
1.52 s / 0.29 s.

## 3. Per-task detail

### 3.1 II.1 — comparable-player opening-role prior: pass-with-findings (minor)

**Required vs delivered.** Partially pooled prior implemented with
age band × verified draft band and a position component gated on an
origin-known map (position 0% covered in retrospective data — the brief says
"where supported"; clearly flagged, not overclaimed; position path
unit-tested). Effective-sample-size shrinkage (kappas for minutes, rates,
conversion; cold-start sigma scale) tuned on earlier development folds
(`dev_early`, `dev_late`), frozen and carried in each fold artifact. Minutes
and per-minute rates/conversion learned separately. Established per-minute
rates kept with exposure-based shrinkage for returns (h0 audit: 70% personal
rate share, 180-day return half-life; tested). Broad chain fallbacks to the
parent with exact draw-for-draw equality tests. Same update rule
(`oe.build_pooled_profile`) and simulator (`oe.simulate_profile`); broad
reconstruction reproduces retained Task 2 `online_update` to 0.00000 CRPS.
Audit cases: verified debut with zero personal history (1642865), thin-history
3rd appearance (1642927), return with 59 pre-injury rows (1629731), missing
draft/bio (1631131) — present in `audit-cases.json` and each asserted in
tests. Leakage audit: 1,500/1,500 fit cutoffs before origin, 35,586 donor rows
strictly before fit cutoff, 190/190 debuts with zero personal rows and
`priorVerifiedAppearances=0`, only static pre-tip bio fields; 0 violations.
Cohort coverage reported before matched accuracy on the full R1/all-lead
cohorts (12,805 R1 cases / 38,415 all-lead; 190 debuts all 2026 class; 22
missing-bio), with first-through-fifth buckets family, debut counts by rookie
class (27 matched only) and minutes calibration. `recent_workload` is the
stronger simpler control on the same slice (3.0345 vs 3.1733; Δ −0.154
[−0.430, −0.041]) and the report says so.

**Findings** (none gate-changing):
1. **[Minor] §6 controls table has two wrong "Min cov50" cells.** For
   `online_update` the table shows 0.4745 and for `recent_workload` 0.4636;
   those are their **FPTS** cov50 values. Actual minutes cov50 are **0.4709**
   and **0.5164** (scorecard-with-controls). The other rows use minutes cov50.
   The narrative ("only FPTS cov50 differs on 3/550 cases") is consistent, and
   the conclusion is unaffected — if anything `recent_workload` is stronger on
   minutes coverage than shown (0.5164 vs 0.4709; it is also not true that
   "only FPTS cov50 differs": mean Brier differs 0.09927 vs 0.09923, Δ −4e-5,
   and `online_update` FPTS cov50 0.48000 vs 0.47455 = 3/550 cases; so
   "agree to 5 decimals" is wrong for Brier).
2. **[Minor–moderate] §3 tuning table mis-transcribes the "Best" objective
   for 3 of 4 parameters**; the value shown is the *selected* candidate's
   objective, not the best's: `kappaMinutes` best 0 obj **8.6081** (report
   8.6237 = kappa 2); `kappaRateMinutes` best 120 obj **8.6052** (report
   8.6374 = kappa 240); `kappaConversionAttempts` best 0 obj **8.6172**
   (report 8.6377 = kappa 200); `coldStartSigmaScale` 8.6377 is correct. The
   best values themselves, the tied sets (0,1,2 / 0,60,120,240 /
   0,25,50,100,200 / 0,0.25) and the 0.5% band rule are consistent with
   `tuning-shrinkage.json`. **However**, for `kappaRateMinutes` (240 vs best
   120: +0.0322, CI [0.0069, 0.0484]) and `kappaConversionAttempts` (200 vs 0:
   +0.0205, CI [0.0004, 0.0471]) the paired bootstrap *excludes* zero; only
   `kappaMinutes` (the one CI the report quotes: +0.0156 [−0.0075, +0.0438])
   is statistically indistinguishable. So the stated rationale "ties broken
   towards stronger pooling ... when the data cannot distinguish it" is
   overstated for two parameters: the selected shrinkage is paired-
   significantly worse on the development tuning set, though within the
   predeclared 0.5% practical-equivalence band. Immaterial to the gate (the
   overall diagnostic effect is non-significant and the report treats
   development gains as optimistic).
3. **[Info]** "Outcome-blind" slice selection is defensible: `debut` /
   `earlyBucket` are derived from prior verified appearance count before the
   target (pre-tip), and the 190 debut cases include 126 DNP + 37 unverified,
   so selection does not condition on the target outcome. Wording
   "verified-debut" in §4 is slightly loose but explained by the counts.
4. **[Info / open]** shared `oe.build_pooled_profile` zero-history rate
   doubling (prior rate enters a debut at 2×) is flagged, inherited
   identically by both arms and the retained control; parity confirmed.
   Position coverage 0%, archived bios post-hoc; origin-known position/bio
   snapshot, fresh H24 debuts/early appearances, donor half-life decision and
   the `oe` quirk are listed as open dependencies. II.1→II.8: II.8's handoff
   and report show it consumed the real `dev_late` / `final_validation` /
   `prior-artifact` artifacts (0 fallbacks), so that dependency is met, not
   pending.

**Gate.** Descriptive only, no release; do not advance standalone; keep
`recent_workload` as stronger simpler control and test any prior arm combined
with the workload update against it. Coherent with evidence.

### 3.2 II.2 — robust online workload update: pass-with-findings (moderate)

**Required vs delivered.** Fast workload state with robust trigger: separate
regulation-minutes channel and nine per-minute opportunity channels; residuals
standardised by pooled fit-fold scales (5.569 min; per-rate scales from 2,337
residuals/channel); influence winsorised at `clip=1.5`; trigger evidence is the
raw standardised residual, requiring `persistence=2` consecutive same-direction
|z| ≥ 1.0 before fast forgetting at 7 d (slow 14 d; conversion stays slow in
both arms and is not a trigger channel); neutral/opposite resets the run.
Fitting on earlier chronological development folds only (fit 2025-11-22..12-05,
200 cases/167 played; validation 2026-01-02..01-15 report-only; test mutates
validation outcomes and selection is unchanged); persistence ≥ 2 enforced in
the 108-config grid; pooled scales fit on fit fold only. OT isolated via
quarter cells; 99.57% of rows verified, 0.43% flagged `otUnverified` and
slow-only; separate OT allowance. Actual exposure used; verified zeros are
zero events with exposure; missing opportunities leave the channel untouched
(bit-identical prefix test) while minutes still update. Streaming tracker:
duplicate idempotent, late final cannot change earlier-origin forecasts,
correction = prefix rebuild — all tested. Episode export: 3,774 one-step rows
(3 arms × 1,258), 253 episodes, 759 alert rows; `run_episode_grade` imports
the **real** `model.episode_grade` (`build_alerts_from_forecasts` +
`grade_episode_alerts`), `allow_stub=False` default, stub only on failed
import with explicit opt-in; `episode-summary.json` records
`engine="model.episode_grade"`, schema `role-episode-grade-1`; the diagnostic
runner never enables the stub. Response delay, missed sustained, false alerts
and per-game accuracy are all present and match the report. Base control
runnable for II.3: `recent_workload_rebuilt` verified numerically identical to
the retained arm (0 mismatches; max |ΔFPTS| 3e-6; minutes identical).
Injection fixture `injections.json` is exercised by tests for persistent
up/down, isolated OT, unverified OT, early exit, hot shooting, missing
attempts, verified zeros; duplicate/late/correction are tracker tests.

**Findings**:
1. **[Moderate] §5 contrast table: "FPTS med MAE Δ" for `robust − recent`
   is wrong and overstates significance.** Report shows `+0.07220
   [+0.0348, +0.1347] / cluster [+0.0184, +0.1231]`. Scorecard:
   **+0.02965**, week CI **[−0.05559, +0.07670]**, cluster CI
   **[−0.02035, +0.08124]**. The CI pairs printed are the **minutes** medMAE
   CIs (point +0.07029); the FPTS medMAE point (+0.02965) differs from both
   +0.07220 and +0.07029 (stale/duplicated cell). As written, the table claims
   FPTS median MAE degradation is significant when both intervals include
   zero. The prose only claims "slightly worse on ... FPTS median MAE" (true in
   point estimate) and correctly attributes interval significance to minutes
   MAE, and the gate conclusion (do not advance) is unchanged — but the cell
   must be corrected in the report.
2. **[Minor–moderate] §4 prose contradicts its own table/params**:
   "The robust state improves minutes MAE on both folds and opportunity MAE on
   the fit fold." Artifact: opportunity MAE worsens on **both** folds (fit
   3.95928→3.96215; validation 3.52282→3.55536); the fit objective gain
   (9.05317→9.02875) comes entirely from minutes MAE. The following sentence
   ("fit gain is small ... not evidence of reliable improvement") is correct
   and is what matters.
3. **[Minor] §6 "243–253 per arm had a usable forecast"**: both arms have
   **243/253** usable forecasts (145+98), 3 censored, 250 evaluable. Range
   wording should be "243/253". Alert counts in the same table are verified
   (48/47 vs 49/48 expansion; 51/50 vs 52/52 contraction).
4. **[Info] Substantive limitation, honestly stated**: at threshold 1.0 /
   persistence 2 the state-level trigger fires at some point for 1,237/1,258
   players (98.3%; minutes 81.4%, at least one rate 95.9%), so the intended
   "rare deliberate shift" regime is not achieved; robust differs from control
   mostly through the slower 14-day rate half-life, OT/prior treatment.
   Report §6/§9 says this explicitly and does not advance the arm. The fit
   objective is also weakly separated (top six grid points 9.0287–9.0334),
   acknowledged.
5. **[Info]** `recent_workload_rebuilt` parity verified (above); `recent_
   workload` remains the strongest simpler control on this slice. Audit
   fixture has no duplicate/late/correction scenarios (they are tracker unit
   tests) — acceptable, though the brief's "audit cases exist in tests or
   fixtures" is satisfied through tests.

**Gate.** Descriptive only; do not advance the fitted robust update; keep the
frozen module as auditable adapter/control (II.3 composition; II.5/II.3 may
consume). Any future robust variant should fit persistence/threshold on a
shift-labelled objective or larger fold and be compared against this frozen
version. Coherent with evidence.

### 3.3 II.3 — duration-aware role transitions: pass-with-findings (minor–moderate)

**Required vs delivered.** Constant vs discrete-time duration-dependent hazard
(both include direction and verified teammate absence/return; `duration_log`
selected over dummies/t1 by validation NLL + parsimony rule), fitted on
development block episodes with right-censored episodes in the person-period
likelihood (98 censored at window end; synthetic censoring test reproduces
3/13 intercept-only MLE). Identical emissions and workload baseline in both
role arms: same fixed recent-workload all-rows and pre-trigger profiles, same
moment-matched mixture `w·all + (1−w)·pre` with `w = 1−h`, same simulator,
seed and 320 aligned draws; stable/non-role origins get `all_profile`. Stable
vs temporary vs persistent roles resolved from as-of evidence (appearances
since trigger, verified teammate absence at trigger, verified returns strictly
before origin). Pooled duration curve used when no teammate evidence; sparse
teammate terms shrunk (penalty 4; SE 0.20–0.25). Own fixed-workload adapter
(`fixed_workload`) verified identical to retained `recent_workload`
(1,400/1,400, minutes identical, max |ΔFPTS| 3.05e-6); optional II.2
composition executed with frozen params `ad6a8848…` as `ii2_robust_duration`.
Audit cases: short rotation reverting after teammate return, durable midseason
increase, no teammate evidence, season-end censoring — all in
`audit-cases.json`/`expected.json` and asserted in tests; realized target
boxes and realized return dates are included in fixtures and ignored
(`audit_no_return_leakage`; no-leakage 923/923 trigger strictly before origin;
resolved age/direction match origin-known labels 923/923). Early/late horizons
reported separately (n=173/182) and duration effect isolated as
`duration_hazard − constant_hazard` with identical emissions; I independently
confirmed the isolation invariants and the contrasts (§2).

**Duration isolation validity.** Valid for the hazard mapping: both arms share
the same emission profiles, mixture rule, simulator and seed; only `1−h`
differs; stable cases identical 477/477; identical constant/duration cases are
exactly the reverted-before-origin cases (`w=0`). The bigger caveat is that
the *mixture emission itself* is the dominant error source (both role arms are
worse than fixed; pre-profile reversion is stale) — the report says this
explicitly (§8.1) and does not claim duration improves over fixed.
II.2-composition caveat: documented honestly in substance — the composed arm
is diagnostic-optional, not duration-isolated (no robust-only arm in the
store), and the run used the pre-04:22Z II.2 module; duration isolation uses
`duration − constant`, not the composed arm. Two wording defects below.

**Findings**:
1. **[Minor–moderate] §2 misstates the teammate-return hazard increment.**
   "Verified teammate return raises the hazard by ≈ +0.034 at age 1 relative
   to still-absent": artifact curves give returned **0.5377** vs still-absent
   **0.4775** = **+0.060** at age 1; +0.034 is returned vs the pooled/default
   hazard (0.5038). Constant arm: returned 0.446 vs absent 0.404 = +0.042
   (+0.026 vs default). Direction unchanged; magnitude relative to
   still-absent understated. Curves/coefficients/SEs themselves match
   `hazard-params.json`.
2. **[Minor–moderate] `run.log` is an unexplained crash traceback.** The
   retained 1.3 KB `run.log` ends with `KeyError: 'caseKey'` at
   `run_diagnostic.py` line 452 (`store_arm_map[...] = record`), a function
   absent from the committed script. Timeline: store+audit written 04:16;
   `evaluate_slices.py` mtime 04:35 (evaluation-summary 04:38); refactored
   `run_diagnostic.py` + `run.log` 04:44:46; finalize 04:45:59; run-summary
   04:47. The handoff (lines 120–122) discloses the refactor and that
   artifacts come from the 04:07–04:16 run followed by `evaluate_slices` and
   `finalize_artifacts`; `run-summary.runLog.note` says the same. The report
   §10 does not mention the initial failure and says `run_diagnostic.py`
   "calls `evaluate_slices.py` and `finalize_artifacts.py`" — true of the
   current script (`24692d2b…`, verified), not of the invocation that wrote
   the store/audit. Evidence is internally consistent and reproducible from
   the valid 5,600-record store; but a reviewer seeing `run.log` will think
   the run failed. Fix: replace/annotate `run.log` or add one sentence to
   §10 describing the 04:16 crash-after-store, evaluation delegation, and
   that the chained current script reproduces the same outputs. I did not
   re-run the 7-minute forecast chain (targeted-only instruction); store
   validates and every reported number re-derives from it.
3. **[Minor] II.2 composition hash wording is inconsistent/garbled.** §7 says
   "module sha then `aa7ba816…`; current sha `aa7ba816…`" and that
   "`build_robust_profile` behaviour [is] unchanged by ii2's later 04:22Z
   missing-count-prior cleanup"; §10 says "II.2 module at run `aa7ba816…`
   (current) vs pre-04:22Z build used at 04:07–04:16Z". II.2's handoff states
   the module changed after the run in slow-prior missing-count handling and
   `WorkloadTracker` revision handling (fitted params and signature unchanged;
   current sha `aa7ba816…`), i.e. at run it was **not** `aa7ba816`, and
   `build_robust_profile` behaviour *does* differ for missing-count rows.
   `run-summary` records only the current sha and the params sha, not the
   run-time module sha. Substantively disclosed (run used prior module;
   composition diagnostic-optional; not duration-isolated; isolate via
   `duration − constant`), and the composed arm's own metrics are not used in
   the gate; but the composed arm is not byte-reproducible from current
   sources and the missing-count emission difference is unquantified. Fix:
   record the run-time module sha, or rebuild the composed arm under
   `aa7ba816…` (or mark it non-reproducible/pending).
4. **[Info] Evidence-hygiene / wording.** Report's "manifest sha256
   `748847c3…`" is the canonical manifest hash (carried in records and
   `run-summary.manifestSha256`); the file SHA is `c2452002…`. Not a hash
   mismatch, but II.1/II.4 reports quote file SHAs — state which convention is
   used. `run.log` issue above. Selection (923 all role + 477 hash-sampled
   stable; 1,165 primary after excluding 235 intervening-appearance cases;
   sensitivity reported) is outcome-state-blind and well documented; 3 ISO
   weeks and 29/30 authoritative teammate subsets are honestly labelled
   exploratory. The 235-case exclusion is essential for horizon matching and
   the report explains it; sensitivity `intervening_excluded` shows the
   direction weakens there (+0.0096 duration−constant CRPS), which the report
   does not lean on.

**Gate.** No release/not eligible; do not advance duration or constant hazard
as standalone challengers; keep fixed workload (or frozen II.2 robust arm) as
simpler eligible control. Duration shows intended directional separation
(early more reversion; late/teammate-return more persistence) but is small,
locally resolved, and the pre/all mixture is the dominant error source. A
follow-up should reshape/shrink the reversion emission, tune the mixture on
earlier folds, and preregister fresh origins with more weeks and a
horizon-aware lead mapping. Coherent with evidence.

### 3.4 II.4 — role- and lead-aware minutes dispersion: pass-with-findings (minor)

**Required vs delivered.** Symmetric transform `m' = clip(c + d(m−c), 0.5, 58)`
in a new module (no edit to `oe`), bit-for-bit parity with
`oe.dispersion_lines` for non-zero-dispersion default cases, exact coherent
re-simulation/rescoring via `model.scoring_line` + `model.score` (all draws
validate; 0 invalid/OOB; max diff 0.0). Raw vs pooled vs partially pooled
(27-cell `leadHours|roleUncertainty|historyDepth`, shrunk to pooled with
`k=50`) fit on an earlier chronological fold (A 03-20..24 fit, B 03-25..29 OOF
for k selection; final refit A+B; `d_pooled=1.55`; zero-dispersion excluded
from learning). Strata: actual lead from `leadHours` (near ≤48 h, mid, far),
role uncertainty from `hmm_predictive` p10/p50/p90 relative width (entropy
fallback), history depth from `history_played_count` (hist fallbacks);
`rest_days_gap` recorded separately and **not** used as lead; lead vs rest-gap
crosstab/correlation reported (far ⇒ long 100%; near spans short/medium/long;
Pearson 0.04 primary / 0.35 secondary). `forecast_lead_hours` is missing for
every envelope row and the report states this, using actual replay-tipoff
`leadHours` with fallbacks fixture-tested — a real limitation, honestly
flagged. Sparse-group shrinkage behaves as designed; 0 fallback cases; 11/26
and 7 sparse cells. Centre = issued base median, median drift 0 (max
7.1e-15; 0 cases >0.5 min); bounds and post-bound shifts reported (floor 320
cases/3,820 draws and 369/3,684; cap 6/14 and 7/13; capped medians unchanged);
zero-dispersion guard identity; exact rescoring; OT audit (trigger cohort,
origin-known OT tendency, base draws >48 and the finding that widening hurts
the 10 secondary cases/5 outcomes with base >48; no realized >48 actuals in
these slices — label limitation stated); tail metrics exist in the analysis
JSONs. 50/80 coverage + width, median drift, FPTS CRPS, Brier, and Brier
thresholds reported; all verified (§2). Both stores validate; 4,800 records
each (secondary 4,760 issued + 40 abstained for 8 unavailable cases × 5 arms);
provenance `retrospective_diagnostic`, `activationAllowed=false`,
`releaseEligibleRate=0.0`. Fit snapshot caveat (params `86f51b9a…` generated
before the zero-dispersion guard and diagnostic-sampling fixes; script sha
`6ad18da9…`) disclosed; `fit/reproduction-check.json` re-runs the fit from
saved grid arrays with the final module: `fitReproductionAllTrue`; OOF fold-B
and in-sample table reproduced.

**Findings**:
1. **[Minor–moderate] The pre-guard "7.517" justification is not persisted as
   an artifact.** `analysis-confirmation_late.json` records only post-guard
   zero-dispersion metrics (all five arms 5.7934 on 9 cases/7 outcomes);
   "vs 7.517 before guard" appears only in the report, handoff and module
   comment. I reproduced it independently (7.5167 by emulating pre-guard
   `_resimulate_lines` at d=1.55 on the 9 cases from `confirmation_late/base.npz`
   + `profiles.jsonl` + envelope seeds), so the claim is true and reproducible;
   but the evidence directory should carry a small before/after audit row
   (or `zeroDispersion.task2StyleFptsCrps=7.5167`) so the deliberate deviation
   from Task 2 bit-for-bit behaviour is auditable without re-running custom
   code. The deviation itself is clearly disclosed (§1, §5.3, §8.6, handoff,
   code comment), unit-tested (`test_zero_dispersion_is_stable`), only applies
   when base range ≤ 1e-9, and never fires in the primary slice or fit
   learning.
2. **[Minor] Tail calibration is computed but not reported.** The brief asks
   to report tail calibration; `analysis-*.json` carries per-arm
   `fptsAbove90/95`, `fptsBelow05/10`, `minutesAbove90/95`, etc. (e.g. in
   `byStratum`, `sparseSummary`, `nonSparseSummary`), but the report tables in
   §4 only give cov50/cov80/widths/Brier. Add a compact tail table (at least
   overall per arm: below10/above90; ideally above95/below05).
3. **[Minor] Played-only, outcome-sampled slices should be explicit in the
   limitations.** Primary = 320 played outcomes sampled from 1,058 played in
   block (30%); secondary = 320 of 434 (74%); both slices contain only
   verified-played outcomes (no DNP/unverified cases), so 100% / 99.17%
   coverage is within the sampled played-outcome cohort; 8 secondary cases
   abstained. §2 gives the counts and §7 says "primary coverage 960/960
   authoritative played", but §8 should state plainly that metrics estimate
   accuracy on played outcomes only and that DNP/unverified outcomes were not
   in the evaluation slices. (Not outcome-value-selected; sampling is
   deterministic on the played-outcome pool.)
4. **[Info] Raw-arm control parity is not stated in the report, but holds**:
   `raw` reproduces retained `hmm_current` on 952/952 usable cases (max
   |ΔFPTS| 3.05e-6, max |Δminutes| 2.1e-6). Add this to §5/§7 for symmetry with
   II.1–II.3 control-parity claims.
5. **[Info / positive] Findings match artifacts and are appropriately
   hedged**: partial pooling is not supported over pooled (primary +0.0015
   FPTS / +0.0081 minutes CRPS; secondary −0.0009 / +0.0178; lower coverage
   both); rest-gap sensitivity arm is nearly tied with the lead-based partial
   arm; near-tip FPTS CRPS worsens under widening in secondary (3.494→3.507
   pooled) while improving in primary; high role-uncertainty cases gain most
   in minutes CRPS (4.495→4.363); thin-history partial arm does least well;
   OT findings (trigger cohort 33/20 and 22/21; origin-known OT tendency
   99/46 and 150/64; base >48 10/5 secondary) are labelled too-small/unstable
   and the >48 upper-tail guard is a recommended follow-up, not applied. The
   pooled arm's FPTS gain is small (−0.3%; −0.0104 primary, −0.0090
   secondary) and the week-block CIs exclude zero with only 3/2 weeks; the
   report says to interpret descriptively. `task2_dispersion_1p5` is
   essentially tied with `pooled` (2.9707 vs 2.9691), so the "new" content of
   `pooled` is mostly a refit of Task 2's fixed 1.5 transform — the report
   says this ("matches Task 2's fixed 1.5 within noise and the refit d=1.55 is
   stable"), and it should not be sold as a new mechanism in a future protocol.

**Gate.** No candidate advances; `activationAllowed=false`; `pooled`
dispersion-only is the strongest simpler arm and the recommended
control/candidate for a future prospective comparison; partially pooled
role/lead-aware variant not supported. Coherent with evidence.

## 4. Cross-task gates, provenance, dependencies

- **No release/activation anywhere.** Every report, store manifest
  (`protocol.status=draft`, `retrospectiveDiagnostic=true`), scorecard label
  (`activationAllowed=false`, `diagnosticOnly=true`) and every record
  (`provenance.kind=retrospective_diagnostic`, `diagnostic=true`) complies;
  no dashboard/serving/default changes claimed. II.4's "recommended
  control/candidate for any future prospective comparison" is a selection
  recommendation, not a release claim. No release-language violation found.
- **Bounded diagnostics:** 1,500 / 1,258 / 1,400 / 960+960 cases, all 320
  aligned draws, one origin-set per outcome or equal origin weights, earlier
  chronological folds, Task 2 inspected blocks labelled development/diagnostic
  (II.4's Mar-2026 fit fold is from the inspected `confirmation` block; it is
  chronologically earlier and labelled fit/development; disclosed), paired
  week-block (and, II.2, player-cluster) bootstrap 2,000 reps seed 20261220.
  II.1's slice is cohort-enriched (38.2% focal vs 4.8% in R1 blocks) — stated;
  II.2's is 2 ISO weeks; II.3's is 3 ISO weeks; II.4's is 3 and 2 ISO weeks —
  all stated.
- **Dependencies:**
  - II.1→II.8: **met** — II.8 consumed real II.1 artifacts (`dev_late`,
    `final_validation`, `prior-artifact`; 0 fallbacks per II.8 handoff/report);
    II.1's item 6 remains an interface/maintenance note, not a blocker.
  - II.2→II.3: **executed with caveat** — composed arm present, params
    `ad6a8848…`, prior II.2 module used; not duration-isolated; no robust-only
    arm in II.3 store; II.2 store is the reference for robust alone. Fix the
    run-time module hash/reproducibility wording (II.3 finding 3).
  - II.2 base control for II.3: **met** — `recent_workload_rebuilt` parity
    verified.
  - II.1 origin-known position/bio snapshot: **pending**; fresh H24
    debuts/early appearances: **pending**; season-open donor half-life
    decision: **pending**; `oe` zero-history rate doubling: **open owner
    review**.
  - II.4 origin-known scheduled tipoff (`forecast_lead_hours` missing for all
    rows): **pending**; uncapped/realized OT labels (>48 min): **pending**;
    larger fit fold / more ISO weeks: **pending**.
  - All prospective confirmation / release qualification: **pending** fresh
    H24 origins under a separately versioned protocol; no Part II arm is
    release-eligible.
  - II.3 composition owner/artifact: II.2 did not produce composition
    artifacts; II.3 owns them; mark composed arm non-reproducible until
    rebuilt or pinned.
- **Different bases across tasks:** II.1–II.3 evaluate around
  `recent_workload`/`fixed_workload`/`broad_pool`; II.4 applies dispersion to
  `hmm_current` (`raw`). None of II.1–II.3 tests dispersion, and II.4 does not
  test a workload-update base. Cross-task arm rankings are therefore not
  directly comparable; the common strongest simple controls observed are
  `recent_workload`/`fixed_workload` (II.1/II.2/II.3) and `raw hmm_current`
  (II.4 base). Any future protocol should evaluate combined arms on the same
  cohort.

## 5. Reviewer recommendation — future prospective protocol / additional control

1. **Advance only II.4 `pooled` dispersion-only (d≈1.55) as a candidate for a
   future prospective protocol** — and as the primary additional control
   against `raw`/retained `hmm_current` on fresh H24 origins. Rationale:
   consistent minutes CRPS/coverage gains on both inspected slices, stable
   refit d=1.55 (matches Task 2 1.5), exact coherent rescoring, clean
   audit trail; FPTS CRPS gain small (−0.3%). Conditions before freezing:
   (a) state that it is largely a refit/confirmation of Task 2's fixed-1.5
   transform (task2_1.5 essentially ties it); (b) apply the zero-dispersion
   identity guard (already in module) and add the >48-min upper-tail guard or
   predeclare it; (c) use origin-known scheduled tipoff once the producer
   supplies it (current `leadHours` is replay-tipoff); (d) preregister
   `pooled` vs `raw` with more ISO weeks and an actual pooled-vs-1.5
   comparison, plus a predeclared lead-aware partial variant only if powered;
   (e) persist the before/after zero-dispersion audit row.
2. **Do not advance II.1 standalone, II.2 fitted robust update, II.3 duration
   or constant hazard, or II.4 partially pooled / partial-rest-gap arms** on
   this evidence. Keep the frozen adapters (`challenger_robust_workload.py`
   `aa7ba816…`, `challenger_duration.py` `e044d538…`,
   `challenger_prior.py` `6e24177a…`, `challenger_dispersion.py`
   `e9436382…`) as auditable controls/adapters.
3. **Additional control for any future arm:** carry `recent_workload`
   (frozen retained or rebuilt-verified) as the strongest simpler control;
   where a dispersion transform is layered on a base, include
   `pooled-d=1.55-on-that-base` and `raw-on-that-base` so the workload and
   dispersion effects are separable. For II.2/II.3 variants, the control set
   should include `fixed_workload` (= retained `recent_workload`), not only
   `broad_pool`/`hmm_current`.
4. **Priorities before any re-run:** (i) origin-known static bio/position
   snapshot (II.1) and origin-known scheduled tipoff (II.4) from the Part I.3
   producer; (ii) resolve `oe` zero-history rate doubling (II.1); (iii) fit
   robust trigger parameters on a shift-labelled objective or larger fold
   (II.2) — the current fit yields an always-on trigger; (iv) reshape/shrink
   the duration reversion mixture and refit on earlier folds (II.3);
   (v) larger development fit folds and more ISO weeks for any partial-pooling
   claim (II.1/II.2/II.3/II.4), since all current week-block CIs rest on 2–3
   weeks (II.1 11 weeks but 3 in `diagnostic_repeat`).
5. **No arm is eligible for activation/release**; any prospective test must
   use a separately versioned protocol with fresh eligible origins and frozen
   fits/comparisons, and reviewer/lead own final selection and release
   decisions.

## 6. Reviewer limitations

- I did not run the full suite or the multi-minute diagnostic runners (lead
  runs full suite; brief says targeted only and the lead asked to wrap up).
  Full-chain reproducibility therefore rests on: valid contract stores,
  hashes, run-summary/run logs, and independent re-derivation of every
  headline metric from saved 320-draw records + envelope actuals (which I
  did). II.3's forecast chain was not re-run (392 s) — the store was written
  before the stale `run.log` traceback and validates cleanly; evaluation
  artifacts re-derive from it.
- II.4's pre-guard 7.517 was reproduced by emulating the pre-guard transform
  path, not by checking out a pre-guard module (none retained).
- II.1's "position" path and `oe` rate-doubling are assessed from source/tests
  and the audit artifact, not by refitting.
- Severity labels are this reviewer's judgement: **Moderate** = a report
  statement materially overstates a result or contradicts saved evidence
  (still non-gate-changing here); **Minor** = transcription/wording/evidence
  hygiene; **Info** = caveat/positive verification.
