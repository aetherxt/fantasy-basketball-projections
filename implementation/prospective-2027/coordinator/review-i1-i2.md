# Independent review — Part I.1 and Part I.2

**Reviewer:** `review-i1-i2` (shared task board `task-14`; read-only audit).
**Date (UTC):** 2026-12-31 (review performed 11:22–12:40 HKT).
**Scope:** Part I.1 erratum/timing and Part I.2 role-episode grading against
`plan/tasks.md` Part I.1/I.2 + merge instructions and `plan/workflow.md`.
**Method:** independent recomputation from raw retained labels/predictions and
the outcomes manifest (own scripts in `/tmp/review_i1/`), targeted tests, hash
and `git diff d84d5e8` audits. No code, evidence, test, plan or fixture was
edited. Full suite was not run (lead runs it); targeted tests were.

## Verdicts

| Task | Verdict | Gate / decision |
| --- | --- | --- |
| **I.1** Reconcile Task 2 reporting and repair elapsed timing | **pass-with-findings** | Frozen evidence intact; recomputations and criteria verdicts correct; timing bug/patch/batch verified. **Erratum needs corrections** (two substantive: §3.5 expansion/contraction eligible-case column; §5 row 15 stable-role CRPS own-vs-common mislabel; one wording error §5 row 4; minor §5 row 8 outcome count, rounding/typos). No decision change. |
| **I.2** Test role-episode grading | **pass** (minor doc nits only) | Grader/tests/fixtures/diagnostic verified; full independent recomputation of alerts, follow-up labels and frozen baselines matched; original 25% result and original decision carried forward; endpoint explicitly descriptive. Nits: handoff links a non-existent report timestamp (`…-202143.md`; actual `…-202751.md`); report parenthetical “original summary quoted 60.9–67.0% for role-expansion arms” is only the online range on all-leads (all arms 58.0–62.6% conf / 67.0–70.8% final). |

**Gate/decision conclusion:** no candidate earns a larger prospective test; the
original Task 2 decision stands (`online_update` fails CRPS ≥1%, paired upper
bound, minutes MAE and 25% false-breakout on both blocks; `hmm_dispersion`
fails final CRPS/Brier; `hmm_role_off` is a control and fails the 25% gate).
`activationAllowed=false`, serving `quarter-role-closing-6` unchanged. I.2’s
sustained-expansion endpoint is descriptive only; all arms are far above 25%
false-alert rate, and the report/handoff do not manufacture activation.

---

## Part I.1

### 1. Frozen evidence preservation — PASS

- `git diff d84d5e8 --` over `final-summary.md`, `evaluation-plan.md`,
  `freeze.json`, `source-hashes.json`, `replay-verification.json`,
  `predictions-summary.json`, `predictions-diagnostic-summary.json`,
  `predictions-initial-summary.json`, `case-manifest/`, `scorecard/` is
  **empty**; only untracked additions are `erratum-20261230-181325.md` and
  `erratum-timing/`.
- All 11 hashes in `erratum-timing/frozen-evidence-sha256.txt` verify with
  `sha256sum -c`; `predictions-merged.npz` and all 47 `source-hashes.json`
  entries were re-hashed independently. Every frozen Task 2 item matches
  `source-hashes.json`. Non-matching entries are only expected live changes:
  patched predictor (expected; below), plan docs (`plan/tasks.md`,
  `plan/plan.md`, `plan/model-experiments.md`, `plan/next-model-improvements-
  legacy.md` updated by the batch/concurrently), and a docstring-only
  `fantasy_projections`→`model` change in `tests/test_online_cohorts.py`.
- `plan/next-model-improvements-legacy.md` was updated concurrently during
  review (hash 01ecd4… → f0ee2b… → bebe…); its current Task 2 paragraph
  applies the erratum qualifications (online CRPS “worse in confirmation /
  slightly better in final, below required improvement on both blocks”;
  minutes error worsened; FPTS-width-only over-dispersion; diagnostic
  online−pooled week bound includes zero; erratum link + 99.02%/100%
  denominators). Those statements match my recomputations
  (diagnostic online−pooled week upper `+0.010514`; player CI
  `[-0.2442, -0.0887]`).

### 2. Independent recomputation (own `/tmp/review_i1/recompute.py`, `avail.py`)

Point estimates and 2,000-replicate, seed-20261220 week-block/player-cluster
bootstrap CIs reproduce the scorecard and erratum **exactly**:

| Quantity | Confirmation | Final validation |
| --- | ---: | ---: |
| `hmm_current` min median MAE | 5.361093481 | 5.276764794 |
| `hmm_role_off` min median MAE | 5.224830374 | 5.255582182 |
| Δ (role-off − current) | **−0.136263107 (−2.5417%)** | **−0.021182612 (−0.4014%)** |
| role-off week 95% CI | [−0.236990128, −0.058041598] | [−0.064628189, +0.018922591] |
| role-off player 95% CI | [−0.207065559, −0.068835792] | [−0.079153411, +0.031307112] |
| `hmm_current` FPTS CRPS | 3.174669116 | 3.211026960 |
| `online_update` FPTS CRPS | 3.183473406 | 3.179907383 |
| Δ (online − current) | **+0.008804290 (+0.2773% worse)** | **−0.031119576 (+0.9691% improvement)** |
| online week 95% CI | [−0.012669693, +0.031276280] | [−0.060546289, +0.001287634] |
| online player 95% CI | [−0.019251166, +0.038578098] | [−0.072045264, +0.008651140] |

- **Frozen criteria:** not met. Confirmation is worse on CRPS (−0.2773% vs
  required +1.0%; week upper `+0.031276` > 0); final improves 0.9691% < 1.0%
  (absolute improvement 0.0311196 vs required 0.0321103; shortfall 0.0009907)
  and upper bound `+0.001288` includes zero. `online_update` minutes MAE
  +1.6219% / +3.0864% (>0.5%); false breakout 60.89%/67.01% (>25%).
  `hmm_role_off` −1.4436%/−1.6493% CRPS, upper `−0.030276`/`−0.034444`; better
  on minutes; fails 25% gate (61.34%/70.00%). `hmm_dispersion` final CRPS
  +1.0260%, Brier +0.001492. All match erratum §2.3.
- **Availability denominators** (independent from `case-labels`): scored blocks
  87,153 cases / 36,495 authoritative; HMM usable 85,537/87,153 = 98.1458%
  all-eligible and 36,139/36,495 = 99.0245% authoritative; candidates 100%.
  Gate blocks 79,569 / 33,321; HMM 32,970/33,321 = 98.9466%; per block
  18,473/18,654 = 99.0297% and 14,497/14,667 = 98.8409%. Distinct outcomes
  scored authoritative 12,165; HMM ≥1 = 12,092 (99.400%), all = 11,990
  (98.561%), none = 73; all-eligible 29,051 / 28,679 / 28,321 / 372. Common
  matched = all-six-usable authoritative = HMM usable authoritative = 36,139
  (18,473 conf / 14,497 final / 3,169 diag; weights 6,157.667 / 4,832.333 /
  1,056.333; outcomes 6,179 / 4,856 / 1,057).
- **76.02% / 76.77% of 47,538:** correct as all-block authoritative ratios
  (36,139/47,538; 36,495/47,538), where the HMM denominator includes 11,043
  unpredicted development authoritative cases counted unavailable. They are
  not scored-block availability; frozen summary lines 64–70 misstate them as
  “on authoritative eligible cases”. Erratum row 3 correctly fixes this.
- **Focal cohorts (gate blocks):** debut 993 elig/447 outcomes, 199 auth/98;
  early1to5 1,640/737, 536/243; injuryReturn 16,224/5,408, 8,082/2,694, common
  7,939/2,661, HMM 97.80%/98.96%; roleExpansion 16,467/7,803, 7,690/3,725;
  roleContraction 13,500/6,386, 6,208/2,994. All match erratum §3.5 and
  scorecard, **except** the erratum table’s eligible-case cells for expansion
  and contraction (finding F1).
- **HMM unavailability:** 1,616 scored cases, all `NO_PLAYED_HISTORY`; 1,028
  debut + 588 non-rookie zero-history; non-debut 162 injuryReturn + 426 other;
  authoritative 356 = 204 debut + 152 non-debut. Matches erratum §3.6.
- **Other erratum rows spot-checked from raw:** row 5 opportunity errors
  (conf hmm FGA 2.8693 / AST 1.3835 / per-min 0.2421, 0.0990; online 2.9230 /
  1.3596 / 0.2886, 0.1094; final hmm 2.8095 / 1.4005 / 0.3450, 0.1134; online
  2.8814 / 1.3537 / 0.3872, 0.1183); row 6 debut own-present widths/coverage/
  MAE and pooled=online draws on all 1,028 scored debut cases; row 8
  sustained-opening-start own vs common (CRPS 3.571/3.562/3.644/3.907, min MAE
  4.34/4.43/5.02/7.33, min cov80 0.614/0.870/0.828/0.751); row 9 injury-return
  own vs common (CRPS 3.143/3.111/3.177/3.315, min MAE 5.17/5.11/5.35/5.54);
  row 10 absence buckets + h0/h5 (conf h0 online own 3.638 vs hmm common 3.219,
  common 3.240 vs 3.219; final 3.204 vs 3.074; h5 2.964/3.055 and 3.168/3.229);
  row 12 expansion/contraction; row 13 early response (409/960 etc.); row 14
  role-expansion case-level and controls; row 17 coverage errors
  0.187484→0.070774 / 0.215293→0.112306. All correct.
- **False-breakout parity (also relevant to I.2):** independently recomputed
  all 6 arms × 2 blocks role-expansion all-leads case-level counts/rates and
  controls (one-game spike, overtime, hot shooting, teammate absence;
  noRoleChange) — **all match** scorecard exactly (e.g. conf hmm 856/1,368 =
  62.57%; online 654/1,074 = 60.89%; final 815/1,177 = 69.24%, 648/967 =
  67.01%).

### 3. Erratum findings (I.1)

**Substantive — should be corrected before treating the erratum as the
authoritative reconciliation:**

- **F1 (§3.5 table rows roleExpansion / roleContraction):** the
  “Eligible cases” cells are wrong; they contain the *authoritative* case
  counts. Correct values: roleExpansion gate **16,467** (not 7,690) / scored
  **18,071** (not 8,408); roleContraction gate **13,500** (not 6,208) / scored
  **14,654** (not 6,755). The rows are internally impossible as printed
  (e.g. 7,690 cases vs 7,803 eligible outcomes). Other cells in those rows
  (distinct outcomes, authoritative cases/outcomes, provisional, DNP, usable,
  common matched) are correct, and the report prose and scorecard are correct.
- **F2 (§5 row 15, stable role):** erratum says the original stable-role CRPS
  pair is “per-block common matched and recompute[s] exactly (… stable-role
  3.092528/3.116991 conf, 3.176395/3.174421 final)”. This is wrong for
  `online_update`: `3.116991` / `3.174421` are **own-present** values (7,344 /
  6,082 cases), while common matched (7,309 / 6,058 cases) are
  **3.088580 / 3.149356**. The frozen summary sentence “on the common matched
  authoritative sets … Stable-role CRPS is 3.092 vs 3.117 confirmation and
  3.176 vs 3.174 final validation” therefore **mixes sets** (hmm common vs
  online own-present), and the ordering reverses in confirmation (common
  matched online 3.08858 is slightly better than hmm 3.09253; own-present
  online 3.11699 is worse). Row 15 should state both and correct the original
  sentence; the counts in row 15 (53,802; 36,098; 13,367; 5,662) are correct.
- **F3 (§5 row 4 wording):** the exception claim is right (hmm_dispersion −
  hmm_current final CRPS: week CI [−0.009196, +0.079136] includes zero;
  player CI [+0.004794, +0.063526] positive), but “for 11 of 12 rows both
  intervals exclude zero in the same direction” is inaccurate. For the 12
  CRPS contrast rows: **8** have both intervals excluding zero in the same
  direction (conf/final role_off, recent, pooled, online−pooled); **3** have
  both intervals including zero (conf dispersion, conf online−current, final
  online−current); **1** differs (hmm_dispersion final). So 11/12 agree on
  zero-exclusion (8 exclude both + 3 include both); only 1 disagrees. Suggested
  wording: “for 11 of 12 rows the week-block and player-cluster intervals agree
  on whether zero is excluded; in 8 rows both exclude zero in the same
  direction, in 3 rows both include zero, and the sole disagreement is …”.
- **F4 (§5 row 8):** “647 cases (143 matched outcomes; 31 cases excluded)” —
  143 is confirmation-only common outcomes; the cross-season common matched
  set has **220** distinct outcomes (143 conf + 77 final; 11 outcomes with 1–2
  usable origins; weight 215.667). Other row 8 numbers verified.
- **F5 (remaining uncorrected frozen sentence):** frozen summary lines
  334–336 (“Coverage vs accuracy: … the fixed rookie prior gives usable
  coverage but is over-dispersed relative to the recent-workload reference”)
  repeats the over-dispersion claim that erratum row 6 qualifies as FPTS-only.
  Row 6 cites only lines 156–169; §5 should also cover lines 334–336 (or state
  the row-6 correction applies to both occurrences).

**Cosmetic (documentation only):**

- §5 row 9: `recent_workload` common-matched FPTS 80% coverage is
  **0.800479 → 0.800**, not 0.801 (all other row-9 values match).
- §5 row 5: online confirmation FGA MAE exact 2.9230 (erratum lists 2.9231;
  summary prints 2.923); other opportunity values match.
- §3.4: “372 = 1.280%” is 1.2805% → 1.281% at 3 dp (also 98.720%/97.487% are
  correct).
- §4.3 patch snippet is garbled (shows duplicated `+elapsedSeconds`/
  `+evidenceSeconds` insertions); `timing.patch` and the working-tree diff are
  correct (5 insertions / 3 deletions, timing-only).
- §4.2 table row “predictions-summary.json / predictions-merged-summary.json
  (override)”: the merged summary nests both values under
  `runtimeBenchmark.baseRuntimeBenchmark.caseLoopSeconds = 311,157,060,562.538`
  and `…overrideRuntimeBenchmark.caseLoopSeconds = 34,173,318,851.689`; the
  stated numbers are right, the row label is slightly loose.

### 4. Timing defect, patch and batch — PASS

- `git diff d84d5e8 -- implementation/scripts/eval_online_20261230_predict.py`
  is exactly the documented timing-only patch: `started = perf_counter()`;
  `elapsedSeconds = perf_counter() - started`;
  `caseLoopSeconds = perf_counter() - case_loop_started`. No `time.time()`
  remains in the script; `evidenceSeconds`, per-arm timings and `main()` were
  already `perf_counter`. `git show d84d5e8:…predict.py | sha256sum` =
  `80c255…`; current = `fcac98…`; `timing.patch` = `b535ce…` — all match the
  erratum.
- `model.test_online_predict_timing`: **4 tests, OK** (monotonic-only clocks,
  backward wall jump, determinism, main aggregation).
- `erratum-timing/timing-batch/comparison.json`: pre-patch `caseLoopSeconds`
  3,597,294,841.845 (~1.7986e9/group) vs patched 1.761; all timings
  nonnegative/plausible; 134/134 arrays identical pre vs patched and patched
  vs retained merged for the 10 cases (max abs draw diff 0.0); npz SHA-256
  `ca8570…` identical.
- **Independent rerun** of `timing-batch/commands.sh` (scratch only; no
  evidence modified, exit 0): reproduced byte-identical pre-patch/patched npz
  (`ca8570…`), 134/134 arrays identical vs retained merged (maxAbsDrawDiff
  0.0), patched `caseLoopSeconds` 1.728 / elapsed 26.097, pre-patch
  `caseLoopSeconds` 3,597,294,841.819. Retained summaries independently
  confirmed: initial 311,157,060,562.538 / 173 groups; diagnostic
  34,173,318,851.689 / 19; merged elapsed 4,411.592 = 3,891.419 + 520.173;
  evidence 1,736.213 + 323.597 = 2,059.810; initial `failureCount = 4,393`
  (matches frozen code note).

---

## Part I.2

### 5. Grader, tests, API — PASS

- `PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python -m
  unittest model.test_episode_grade` → **Ran 24 tests, OK** (0.03 s).
- Hashes match the report: `model/episode_grade.py` `fe2bab9b…`;
  `episode-metrics.json` `cb3d95ed…`; `episode-tables.md` `d827f64c…`;
  `episode-alerts.jsonl.gz` `5693e698…`; `episode-labels.jsonl.gz`
  `52bf2bc7…`; `run_episode_diagnostic.py` `1d836f66…`; fixtures
  `8a3f888b…` / `a48dbe6d…`.
- API inspected: `EpisodePolicy`/`DEFAULT_POLICY`; `grade_next_game_metric`,
  `grade_early_response` (original metric); `build_episode_targets`,
  `build_alerts`, `grade_episode_alerts`, `grade_episode_endpoint` (new
  endpoint); `freeze_trailing_baseline`, `build_followup_label`,
  `resolve_label_revisions`, `classify_forecast_row`, `forecast_summary`.
  `build_alerts(episodes, targets, forecasts, …)` has no outcomes argument and
  its code path reads only episodes/targets/forecasts; outcomes enter only
  `grade_episode_alerts`/label functions. `freeze_trailing_baseline` uses rows
  strictly before the trigger date/game; triggers/containing rows excluded.
- **Censoring:** all 15,173 label rows satisfy `followupCensored ==
  (observed<3)`, `followupPartial == (3≤observed≤4)`, `followupComplete ==
  (observed==5)`, `evaluable == (observed≥3)`; totals 448 censored / 426
  partial / 14,299 complete / 14,725 evaluable.
- **One alert per episode/arm:** 91,038 alert rows = 6 × 15,173, unique
  `(arm, episodeKey)`, one row per episode/arm; alert statuses only
  `alert`/`no_alert` for role expansion; 0 consistency violations on
  `alertTargetOrdinal ∈ 1..5`, target/origin after trigger, trigger-threshold
  direction/channel deltas.
- **Original next-game parity:** own recomputation of the case-level
  role-expansion all-leads counts/rates for all 6 arms × 2 blocks and controls
  matches the scorecard exactly; primary 1-day-lead scorecard values match the
  report examples and ranges (conf 56.74–62.24%; final 65.35–71.56%; all arms
  fail the 25% gate).

### 6. Episode-level independent verification (2 arms + full labels)

From `episode-labels.jsonl.gz` + `episode-alerts.jsonl.gz` (joined by
`episodeKey`), recomputing false/evaluable/missed/response metrics for
`hmm_current` and `online_update` matches `episode-metrics.json` exactly for
roleExpansion, roleContraction and all five controls/stable-role:
roleExpansion `hmm_current` 651 alerts / 638 evaluable / 422 false (66.14%,
64.82% of all alerts) / 101 of 317 missed (31.86%); `online_update` 521 / 508 /
334 (65.75%, 64.11%) / 143 of 317 (45.11%). Controls: one-game spike
60.03%/58.31%, overtime 81.73%/76.92%, hot shooting 78.89%/75.74%, teammate
absence 70.44%/69.08%, stable role 70.63%/69.97%; contraction
48.64%/53.17%; all match `episode-metrics.json` and `episode-tables.md`.

**Independent recomputation from raw manifests/predictions (not the author’s
scripts):**

- **Follow-up labels and frozen baselines** from `case-manifest/outcomes.jsonl.gz`
  for all 1,398 role-expansion + 1,079 role-contraction episodes: observed
  count, censoring, partial/complete, `sustained`, `sustainedEither`,
  follow-up dates (next five verified played appearances strictly after the
  trigger, DNP/pending/missing skipped, never zero-filled), and prior-5 mean
  minutes / prior-8 mean opportunities from played rows strictly before the
  trigger (trigger and post-trigger rows excluded) — **0 mismatches**.
- **Alerts** from raw `predictions-merged.npz` + `case-labels.jsonl.gz` for
  `hmm_current` and `online_update` over all 1,398 role-expansion episodes
  (first five eligible H24-equivalent primary-lead targets, latest-origin
  representative, trigger channels, +3.0/+2.0 thresholds, symmetric
  contraction, earliest qualifying usable target): usable target counts,
  qualifying target counts, alert flag, alert target ordinal/date — **0
  mismatches**. This independently confirms one alert per episode/arm,
  earliest-among-first-five, target selection and the trigger rule.

### 7. Decision rule, carried-forward result, audit coverage — PASS

- Suggested decision rule (handoff §2 / report §6): false-alert rate among
  evaluable alerts ≤25% (same as original gate), missed rate among sustained
  not worse than `hmm_current`, predeclared per-arm minimum denominators
  (e.g. ≥50 evaluable alerts, ≥50 sustained with usable forecast), both gate
  blocks; censored follow-up excluded/reported; small cohorts descriptive;
  endpoint secondary/descriptive, no activation.
- Original 25% result carried forward as issued: all arms fail case-level
  role-expansion false breakout on both blocks (primary-lead ranges
  56.7–62.2% / 65.4–71.6%); original decision unchanged; `activationAllowed=false`;
  serving unchanged. New endpoint also far above 25% (role expansion 60.8–66.1%
  evaluable; even either-channel sensitivity 29.9–34.1%).
- Required audit cases covered by tests + fixtures (reviewed names/assertions
  and fixture README): durable change (900001/900007), isolated spike
  (900002, `test_role_expansion_alert_false_and_missed_rates`), repeated
  origins + one alert (900003, `test_repeated_origins_latest_origin_and_one_
  alert_per_episode`), late/corrected final + `as_of` + idempotent re-grade
  (900004, `test_corrected_final_followup_as_of_and_authoritative_sensitivity`,
  `test_repeated_grading_same_revision_is_idempotent`, plus case-level R5),
  DNP/pending/missing (900004/900005, `test_followup_labels_complete_partial_
  censored_and_skips`, `test_followup_state_denominators`), censored follow-up
  (900006, censored alert never false), freeze baseline excluding trigger and
  later rows (`test_freeze_trailing_baseline_excludes_trigger_and_later_rows`),
  H24 timestamp vs date trigger rule
  (`test_trigger_known_timestamp_rule_for_real_h24`), boundary +3.0/+4.0/+2.0.

### 8. Open items / corrections

1. I.1 erratum: fix F1–F5 above (and optionally the cosmetic items); the report
   and `plan/next-model-improvements-legacy.md` wording are already consistent
   with the corrected values, so this is an erratum-text correction, not a
   code/evidence change. No frozen bytes should be edited.
2. I.2: fix the handoff report link timestamp; optionally tighten the
   “original summary quoted 60.9–67.0%” parenthetical and note primary-lead vs
   all-leads scope when quoting the original 25% result.
3. No data/model/decision blocker found; full-suite and end-to-end integration
   checks remain with the lead/coordinator.

### Evidence inspected (main)

`plan/tasks.md`, `plan/workflow.md`; `implementation/part-1-task-1-erratum-and-
timing-20261230-181325.md`; `erratum-20261230-181325.md`; `erratum-timing/*`
(recompute-results, erratum-tables, frozen hashes, timing-batch); patched
`eval_online_20261230_predict.py`; frozen `final-summary.md`, `evaluation-plan.md`,
`freeze.json`, `source-hashes.json`, `replay-verification.json`, scorecard;
`case-labels.jsonl.gz`; `predictions-merged.npz`; `case-manifest/*`;
`part-1-task-1/handoff.md`; `part-1-task-2-role-episode-grading-20261230-
202751.md`; `model/episode_grade.py`; `tests/test_episode_grade.py`;
`model/fixtures/part1_task2/`; `part-1-task-2/*` artifacts + handoff;
`plan/next-model-improvements-legacy.md` (current working tree).
