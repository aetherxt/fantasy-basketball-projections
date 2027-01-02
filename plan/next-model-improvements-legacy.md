# Completed work

[Active tasks](tasks.md) · [Implementation records](../implementation/README.md)

## December evaluation and role HMM ablation

The December 27 diagnostic comparison used an uncalibrated reconstruction of the released model and failed the development gate. A post hoc direct-plus-forest blend scored 3.259383 CRPS versus 3.256126 for the three-arm blend on the same 12,050 development cases. The paired 95% week-block interval for the difference was [−0.001318, +0.009722]. The proposed prospective collection was canceled and closed as backtest-only. The original diagnostic and closeout reports are listed in [Git recovery](#recover-older-reports).

The December 29 evaluation refit through December 15 and scored eligible games from December 17–28. December 16 had no eligible post-freeze origin. Nine December 29 games were pending at the scoring cutoff. On 2,189 matched cases the frozen blend and composed model had the lowest diagnostic CRPS. The comparator used reconstructed inputs and the sample covered three ISO weeks, so the results support keeping `quarter-role-closing-6` as the serving model. The role HMM improved minutes median MAE from 5.195 to 5.075 and reduced nominal 80% interval coverage from 66.8% to 57.6%. The matched cohort had zero cases with no prior NBA appearances. [Frozen evaluation plan](../implementation/evaluation-run-20261229/dec16-29/evaluation-plan.md) · [Results](../implementation/evaluation-run-20261229/dec16-29/final-summary.md) · [Role HMM detail](../implementation/evaluation-run-20261229/dec16-29/role-hmm-detail.json)

## Online role-update research (Task 1)

Reviewed cross-domain and NBA methods for debut forecasts, injury returns and midseason role changes. The research shortlisted HMM dispersion and pooled online workload updates and defined the backtest controls. [Online role update research](../research-notes/online-role-updates.md) · [Cross-domain review](../research-notes/cross-domain-data-modeling.md)

## Online role-update backtest (Task 2)

The Task 2 retrospective backtest replayed six arms over two NBA seasons
(confirmation 2026-01-16..2026-04-15 and final validation
2026-10-21..2026-12-15, plus the previously inspected December 16–28
diagnostic repeat): the current role HMM in a common uncalibrated
configuration, its role-off ablation, a dispersion-only calibration transform,
a calendar-time recent-workload reference, a fixed pooled prior and the same
prior with online updates. Career starts were verified from archived NBA.com
bio pages; injury-return episodes used publication-timed archived reports.
No candidate met the predeclared advance criteria on both gate blocks.
`online_update` beat the same fixed prior on point estimates in every block
(the diagnostic repeat's paired week-block upper bound includes zero; both
gate-block upper bounds are below zero) and improved interval coverage
(large gains versus the HMM path, modest gains versus the same fixed prior).
Its FPTS CRPS was worse than the HMM path in
confirmation and slightly better in final validation, below the required
improvement on both blocks. It also worsened minutes median error and
exceeded the 25% role-expansion false-breakout limit.
`hmm_dispersion` passed the confirmation calibration checks but failed final validation on CRPS and Brier deterioration. The
current HMM path produced no usable debut forecasts, while candidate arms
covered all debuts; the fixed rookie prior had much wider FPTS intervals and
worse FPTS accuracy than the recent-workload reference, though its minutes
intervals were slightly narrower. The serving model remains `quarter-role-closing-6`.
The [erratum](../implementation/evaluation-run-20261230/online-role-updates/erratum-20261230-181325.md)
corrects the sign of the role-off minutes comparison (role-off is 0.136/0.021
minutes *better*; the role signal worsens minutes median MAE) and the
availability denominators (99.02% HMM / 100% candidates on scored-block
authoritative cases, not 76.02%/76.77% of 47,538); the original frozen report
and scorecard remain unchanged.
[Final summary](../implementation/evaluation-run-20261230/online-role-updates/final-summary.md) · [Frozen plan](../implementation/evaluation-run-20261230/online-role-updates/evaluation-plan.md) · [Scorecard](../implementation/evaluation-run-20261230/online-role-updates/scorecard/tables.md) · [Replay verification](../implementation/evaluation-run-20261230/online-role-updates/replay-verification.json)

## Prospective-2027 workload study and challengers (Parts I and II)

Completed 2026-12-30/31 from baseline commit `d84d5e8` and migration baseline
`f8a780c`. The batch published the shared producer/consumer contract and
envelope (`model/prospective_contract.py`, `model/prospective_eval.py`,
versioned example and synthetic envelope fixtures), repaired the Task 2
reporting and timing defect, delivered the role-episode grader, built the
pre-tip producer and grader, froze the H24 protocol, captured and graded the
first real prospective pair, and ran one bounded retrospective diagnostic for
each of eight challengers. The serving model remains
`quarter-role-closing-6`; no Part II candidate enters the dashboard and no
serving default changed. [Integration merge report](../implementation/merge-20261231-043000.md) · [Implementation index](../implementation/README.md#prospective-2027-workload-study-and-challengers) · [Coordinator contract and log](../implementation/prospective-2027/coordinator/merge-log.md)

| Work | Outcome and retained evidence |
| --- | --- |
| I.1 Task 2 erratum and elapsed timing | Recomputed role-off minus current minutes median MAE (−0.1363 confirmation / −0.0212 final validation; role-off is better, correcting a sign-reversed narrative sentence) and online-update minus current FPTS CRPS (+0.0088 / −0.0311; −0.28% / +0.97% improvement, failing the frozen 1% target and paired upper bound) from raw retained labels/predictions, with exact scorecard parity. Corrected forecast-availability denominators: 99.02% HMM vs 100% candidates on scored-block authoritative cases (36,139 and 36,495 of 36,495) rather than 76.02%/76.77% of 47,538 (which counted unpredicted development cases as unavailable). Documented the epoch-minus-monotonic `caseLoopSeconds` bug and patched both timing reads to monotonic; a 10-case timed batch shows plausible nonnegative elapsed values and byte-identical predictions (134/134 arrays). Frozen evidence untouched. [Erratum](../implementation/evaluation-run-20261230/online-role-updates/erratum-20261230-181325.md) · [Report](../implementation/part-1-task-1-erratum-and-timing-20261230-181325.md) |
| I.2 Role-episode grading | Added separately importable `model/episode_grade.py` with the original next-game metric (exact parity: 312 block×cohort×subset×arm checks, 0 mismatches; 48/48 early-response checks) and a separate sustained-expansion episode endpoint (one alert per player episode and arm from the first five eligible H24 targets, frozen pre-trigger baseline, next-five-verified-played follow-up, <3 censored, 3–4 reported separately). On retained role-expansion triggers (1,398 episodes, 1,368 evaluable): false-alert rate 60.8–66.1% across arms (hmm 66.1%, recent_workload 60.8%), 317 sustained episodes, missed 22.7–55.5%; controls show overreaction is not role-specific. Descriptive only: no threshold is justified; original 25% gate failure and no-advance decision carried forward; suggested future episode gate shape documented. [Report](../implementation/part-1-task-2-role-episode-grading-20261230-202751.md) · [Handoff](../implementation/prospective-2027/part-1-task-2/handoff.md) |
| I.3 Pre-tip producer and capture | Added `model/pretip_serving.py` (deployed baseline through the ordinary settings/calibration path via `ReleasedProductionComparatorProvider`/`production_forecast`; `recent_workload` pinned to Task 2 tuning, diagnostic prior pool, simulator and fallback) and `model/pretip_capture.py` (`preflight`, `capture`, `resume`, `fixture` CLI). Origin-known universe rule (origin schedule revision × roster snapshot/team spells, independent of arm coverage); 320 paired draws; same origin-known inputs/scoring/official Doubtful-Out rule; provenance/calibration logging; immutable atomic contract store; no main-DB writes (private snapshot `a5ec3230…`; main DB `ce5e85d2…` unchanged). 16 tests cover eligible pair, debut baseline abstention/candidate-only issue, official zero, revised tipoff, post-tip issuance, duplicate replay/conflict, interruption before publication, no target final exposure. First real pair captured at `2026-12-30T23:01:03Z` for slot `H24@2026-12-30T23:00:00Z` (game `0022600482`): 48 eligible cases / 96 records — baseline 47 declared `fallback` + 1 `abstained` (`abstained_no_personal_history`), candidate 48 `issued`; 0 official zeros from the 14:16Z snapshot (rule exercised by fixture/tests). [Report](../implementation/part-1-task-3-pretip-producer-20261230-231000Z.md) · [Handoff](../implementation/prospective-2027/part-1-task-3/handoff.md) |
| I.4 Prospective grader and frozen protocol | Added `model/prospective_protocol.py` and `model/pretip_grade.py` (`ingest-labels`, `grade`, `freeze`, `show`, `show-labels`), separate final-label packages with verified DB finals, schedule-change resolution before eligible revisions, corrected-final revisions, idempotent regrade, H24 ±30-minute rule, coverage categories separately from matched performance, paired week-block bootstrap, strata, and I.2 episode endpoint. Protocol v2 frozen at `2026-12-30T22:06:57Z` (SHA-256 `41e92e5d…`; rules `11f4fd7f…`) before the first eligible publication (v1 was re-frozen before any publication and never embedded). First-pair grade `grade-d0dd6f6d3bf03bd3` (content `9c02dd89…`, label package `lbl-53f1c103da8754a4`): 48/48 outcomes pending, 0 matched pairs, `comparator.valid=null`, `releaseConclusion=pending_no_verified_played_outcomes`, `releaseEligible=false`, `activationAllowed=false`; coverage baseline 47/48 = 97.92% usable, candidate 48/48 = 100%, `usableCoverageOverall` pass, focal cohorts inconclusive; 31 episodes → 13 fired alerts (baseline 8, candidate 5), follow-ups censored. Three grader-only post-freeze patches are logged; protocol rules, capture store and label content unchanged. 26 tests. Post-final regrade uses the same two commands on a DB snapshot with verified finals. [Report](../implementation/part-1-task-4-pretip-grader-and-frozen-h24-protocol-20261230-221500.md) · [Frozen protocol](../implementation/prospective-2027/protocol/protocol.json) · [Handoff](../implementation/prospective-2027/part-1-task-4/handoff.md) |
| II.1 Comparable-player opening-role prior | Added `model/challenger_prior.py`: partially pooled prior stratified by age band × verified draft band (position 0% origin-known, supported with fallback), effective-sample-size shrinkage fitted on development folds, minutes and opportunities fitted separately, established per-minute rates with exposure-based shrinkage for returns, broad fallbacks, same simulator/update rule. On a bounded 1,500-case diagnostic (550 matched outcomes, 11 ISO weeks): stratified CRPS 3.1733 vs broad 3.1890 (Δ −0.0156 [−0.0367, +0.0298]; diagnostic repeat −1.37%, final validation +0.39%); `recent_workload` remains stronger (3.0345). Debut minutes MAE did not improve; first-game-back (h0) and 6+ appearance rookies show descriptive gains. No advance; position/static-bio coverage and season-open donor weighting are open dependencies. [Report](../implementation/part-2-task-1-opening-role-prior-20261230-212800.md) · [Handoff](../implementation/prospective-2027/part-2-task-1/handoff.md) |
| II.2 Robust online workload update | Added `model/challenger_robust_workload.py` (separate minutes and per-minute opportunity states, earlier-pooled-scale residual standardization, clipped influence, persistence-gated fast forgetting, slower exposure-weighted conversion in both arms, OT isolation, verified-zero vs missing-attempt handling, prefix/correction equivalence). Fit selected clip 1.5, persistence 2, fast 7d, slow 14d on a development fold; rebuilt base matches retained `recent_workload` 1,258/1,258. Bounded 1,258-case diagnostic (478 matched authoritative): robust FPTS CRPS 2.98342 vs retained 2.97384 (+0.00957; week CI [−0.0245, +0.0284]); minutes median MAE 4.758 vs 4.687; episode grade (253 episodes, real I.2 grader): alerts 99 vs 101, false 62 vs 66, missed sustained 16 vs 17; trigger fired in 98.3% of cases (too permissive for rare shifts). No advance; keep as auditable adapter/control and preserve base control for II.3. [Report](../implementation/part-2-task-2-robust-workload-20261230-203027.md) · [Handoff](../implementation/prospective-2027/part-2-task-2/handoff.md) |
| II.3 Duration-aware role transitions | Added `model/challenger_duration.py`: episode construction with right-censoring, discrete-time survival fit (constant vs `duration_log` hazard with pooled curve and verified teammate return/absence terms), fixed recent-workload emissions and moment-matched reversion, aligned 320-draw adapter. Development fit: 1,061 episodes, 963 events, 98 right-censored; duration hazard h(1..5)=0.504/0.395/0.335/0.295/0.267 vs flat 0.420 (validation NLL 692.98 vs 713.04). Bounded 1,400-case diagnostic (513 matched authoritative, 3 ISO weeks): fixed workload strongest (CRPS 2.9176); duration 2.9654 vs constant 2.9695; duration−constant −0.0041 [−0.0097, +0.0299] ns, late-horizon minutes MAE −0.022 [−0.065, −0.007], teammate-verified-returned subset CRPS −0.0361 [−0.0446, −0.0293]. Duration effect isolated from emissions/update rule; no-realized-return-date leakage verified. No advance; II.2 composition executed and diagnostic-optional. [Report](../implementation/part-2-task-3-duration-transitions-20261230-205237.md) · [Handoff](../implementation/prospective-2027/part-2-task-3/handoff.md) |
| II.4 Role- and lead-aware minutes dispersion | Added `model/challenger_dispersion.py`: raw vs pooled vs partially pooled scale variants using earlier out-of-fold final-draw residuals, strata by replay lead time, role uncertainty and history depth (rest gap kept separate), OOF shrinkage toward pooled, issued-median centering, bounds, coherent regeneration and exact rescoring (307,200 primary / 304,640 secondary draws per arm: 0 invalid lines, 0 out-of-bounds, max rescore diff 0.0), post-bound median drift 0, zero-dispersion identity guard (documented Task 2 deviation), OT/upper-tail finding. Primary diagnostic (960 cases / 320 outcomes / 3 ISO weeks, fit on 2026-03-20..29): raw FPTS CRPS 2.9795 → pooled 2.9691 → partially pooled 2.9706; minutes CRPS 3.6712 → 3.5654 → 3.5735; minutes 80% coverage 0.579 → 0.743 → 0.743; secondary diagnostic (952 cases) similar. Pooled dispersion-only is the strongest simpler arm and recommended control; partial role/lead scaling not supported. No advance. [Report](../implementation/part-2-task-4-minutes-dispersion-20261230-210531.md) · [Handoff](../implementation/prospective-2027/part-2-task-4/handoff.md) |
| II.5 Shared team rotation and feasible minutes | Added `model/challenger_rotation.py`: origin-known team-scenario sampler (shared game-level OT draw, fitted availability), weighted water-filling projection onto 240 regulation + 25/OT minutes under per-player caps, residual rotation bucket, exposure-conditional coherent line regeneration with exact rescoring, structured infeasible-input errors, separate realized-lineup oracle. 43 tests cover competing open minutes, confirmed absence, bench missing, infeasible caps, no/shared OT, aligned IDs, fixture round trip and rescoring. Feasible rotation fixture: 11 team-games / 114 player-games / 320 aligned team draws (4 real 2025-12-02 games + 7 synthetic audit games) handed to II.6. Development diagnostic (20 team-games, 338 player-games, 217 authoritative played): team totals equal budget 1.0000, bounds 1.0000; mean absolute minutes transfer 3.90; feasible−independent FPTS CRPS +0.252 [0.225, 0.258], minutes median MAE +0.68, but minutes 80% coverage 0.645→0.779 and FPTS 50% coverage 0.488→0.562; separate realized-lineup upper bound CRPS 2.215 vs 2.978. No advance; keep as diagnostic component for II.6. [Report](../implementation/part-2-task-5-team-rotation-20261230-211358.md) · [Handoff](../implementation/prospective-2027/part-2-task-5/handoff.md) |
| II.6 Joint weekly and matchup draws | Added `model/challenger_joint_weekly.py`: rank-coupled whole player-game draws (same-game latent and cross-game role persistence, independently and combined), feasible-team combined arm joining the II.5 fixture, exact scoring/strict beat probabilities, legal-lineup selection from as-issued medians with settled slots fixed, schedule corrections and verified game sets. 31 tests; fixture audit 78/78 marginals preserved with 0 difference, same-game Spearman 0.007→0.280, cross-game −0.0016→0.431, one-game weeks identical, ties never beat, schedule-correction and settled-slot cases exact. Real diagnostic (6 matchups / 12 team-weeks, 182 supported player-weeks): weekly-high CRPS independent 3.3540, same-game 3.3507, role persistence 3.4862, combined 3.4911; mean Brier 0.1422/0.1426/0.1521/0.1526. II.5 feasible-team arm evaluated on its own 2 real 2025-12-02 games (0/539 overlap with the Task 2 2026-12 weeks; 68 player-games complete coherent lines; 44 played/7 DNP/17 unverified, never zero-filled). No arm recommended; real locked-choice grading deferred. [Report](../implementation/part-2-task-6-joint-weekly-20261230-213004.md) · [Handoff](../implementation/prospective-2027/part-2-task-6/handoff.md) |
| II.7 Adaptive ensemble | Added `model/challenger_ensemble.py`: fixed simplex fit on earlier chronological OOF exports (Task 2 confirmation; fit cutoff 2026-04-17T00:00Z strictly before first evaluation origin 2026-10-14T12:00Z), adaptive update using only forecasts whose labels were known before the next update, weight cap 0.55, prior pull, tuned decay/η on development weeks, deterministic missing-component fallback, score-only vs rescoreable mixtures, fit-cutoff ledger, resume and coverage checks. 31 tests. Frozen weights hmm_dispersion 0.1332, hmm_role_off 0.3722, recent_workload 0.4947. Bounded 2,499-case final-validation diagnostic (833 outcomes, 9 ISO weeks, 320 aligned draws): adaptive CRPS 3.18901, frozen 3.19307, best single component 3.20190, equal 3.21258; adaptive−best −0.01289 [−0.03830, +0.01619]; adaptive−frozen Brier −0.00038 [−0.00079, −0.00003]; mixtures under-cover vs best single (FPTS cov50 0.479 vs 0.505); dev tuning neutral. No advance; earlier real OOF exports and box-line components remain open. [Report](../implementation/part-2-task-7-adaptive-ensemble-20261230-213350.md) · [Handoff](../implementation/prospective-2027/part-2-task-7/handoff.md) |
| II.8 Shared sequence minutes benchmark | Inventory first: 45,075 appearance rows / 1,720 games / 229 dates / 676 players; verified original observation time exists only through import snapshots (pre-2026-12-16 bodies use legacy blank `known_from`); legal basis is date-cutoff strict origin knowledge, matching Task 2. Sufficient legal input, so a compact DeepAR-inspired minutes model was implemented: 114 origin-known + date-cutoff sequence/context features + missingness, bounded 13-quantile HistGB head, pooled fallback for unseen players, earlier chronological folds with held-out 20% player slice, retained `recent_workload` and II.1 prior as controls, repeatable fits/forecasts. Minutes diagnostic (36,495 authoritative cases / 24 weeks): sequence CRPS 3.7188 vs recent 3.7316 (Δ −0.0128 [−0.0510, +0.0284] ns; MAE +0.0297); cold-start/thin-history gains are concentrated in non-held-out players — zero-history overall −1.071 and 1–5 −0.326/6–20 −0.114, but held-out 0-debut n=88 Δ+0.2225 vs non-held-out n=268 Δ−1.4956 and held-out 1–5 n=226 Δ+0.0926 vs non-held-out n=818 Δ−0.4412 — while established (21+) suggests worse; under-covered (cov50 0.437 vs 0.519; cov80 0.727 vs 0.799); held-out player MAE +0.126. Bounded coherent FPTS subset (1,200 debut-enriched cases): sequence CRPS 3.125 vs recent 3.322 (Δ −0.198), exists/rescore checks exact; full subset ranges minutes [0.5, 58.0], FPTS [−2.7, 109.15] (range aggregation fixed after review); secondary evidence only. Reviewer corrections applied (coherent-range code fix + regression test + deterministic rerun with candidate SHA `f890744a…` unchanged; PIT deciles, missingness, counts corrected). No advance; next evidence is dispersion recalibration, current-season refit and a cold-start-scoped protocol with held-out-by-depth disclosure. [Report](../implementation/part-2-task-8-sequence-minutes-20261230-215727.md) · [Handoff](../implementation/prospective-2027/part-2-task-8/handoff.md) |

**Continuation and review corrections.** Four independent reviewer handoffs
(`implementation/prospective-2027/coordinator/review-*.md`) audited every
task and independently recomputed headline numbers; all tasks passed (I.2
clean; the rest pass-with-findings; no gate or selection conclusion changed).
Erratum revision 2 (`80829daa…`) corrected new erratum-only text; reviewer
corrections in Part II reports/handoffs/evidence are marked "Reviewer
corrections applied (2026-12-31)" and left metrics, stores and decisions
unchanged. The first-pair scorecard is **capture-conditional**: only the
captured `23:00Z` slot (48 cases) is in the coverage cohort, the held
`20:00Z`/`21:00Z` slots were not retro-published, and the `01:00Z`/`02:00Z`
windows passed uncaptured; 306 of 354 study-eligible cases through 02:00Z are
absent and are not counted. The review found that the frozen v1 protocol
needed a **v2** before the next capture (explicit missed slots /
`firstEligibleSlotUtc`, a pinned baseline fit floor or declared rolling rule,
fit-cutoff and leakage hard gates) plus a fresher DB snapshot and new store
version for targets after 2026-12-31. Fix 4 subsequently froze successor
protocol v2 (`5fd85b11…`, `frozenAtUtc 2027-01-01T16:19:58Z`,
`firstEligibleSlotUtc 2027-01-01T18:00:00Z`) with store
`prospective-2027-h24-v2` and archived the v1 artifact byte-identically
(`41e92e5d…`). The local data tree was later rebuilt from public sources and
the first v2 live slot was captured (`H24@2027-01-01T22:00:00Z`, 45 cases/90
records, `qualifiesForRelease=true`; v2 grade pending with baseline
calibration provenance denied because archived calibration artifacts are
absent from the rebuilt DB); the v1 original pair was regraded from tracked
evidence (27 verified played/21 missing, 27 release-eligible pairs,
`pending_headline_minimum`). The frozen v1 first pair remains valid as a
coverage-only 23:00Z record. [Open items](tasks.md#open-items-and-continuation)

**Decisions.** No prospective challenger is released or promoted; each diagnostic
is bounded, retrospective and descriptive, with `activationAllowed=false` and
the inspected Task 2 blocks labelled development/diagnostic. The frozen H24
pair (`released_baseline` vs `recent_workload`) is collecting on its own
schedule; the first pair is captured and the pre-final grade is pending. Any
further prospective protocol needs fresh eligible origins, frozen fits and
reviewer selection. [Open items](tasks.md#open-items-and-continuation)

## Prospective-2027 audit fixes (Part I.5 Fixes 2 and 3)

Completed 2026-12-31 from baseline commit `d3a568c` as the second half of the
capture/grading audit-fix batch. Fix 2 added a release-eligibility path to the
pre-tip grader that verifies frozen protocol identity/hashes, store and
capture-manifest links, slot universe/case-roster hashes and publication
evidence, actual issue/commit timing against the freeze, H24 window, origin
tipoff and resolved final tipoff, the v1 or declared successor fit-cutoff
policy, and label-leakage findings before forming release pairs. Diagnostic
cohorts, coverage, matched denominators and episode/strata reports remain
available with explicit per-package/per-slot denial reasons; a valid frozen
pair remains release-eligible while wrong or missing evidence zeroes only the
affected release count. Fix 3 made resume verify the requested slot's
records, universe and capture-manifest entry, recover an interrupted second
slot's missing metadata from valid staging or stored records while preserving
the first slot, original publication evidence and forecast record bytes, and
report explicit incomplete/conflicting states when evidence is insufficient.
Repeat resume is read-only, check-only writes nothing, and recovered and
unrecoverable packages were exercised through the grader. [Report](../implementation/part-1-fix-2-3-release-provenance-and-resume-recovery-20261231-180925.md) · [Active tasks](tasks.md#p5-prospective-capture-and-grading-audit-fixes)

## Prospective-2027 audit fixes (Part I.5 Fixes 1, 4 and 5)

Completed 2027-01-01/02 UTC from baseline commit `c6a4104` as the final Part I
audit-fix batch (Fix 1 live publication clock and freeze boundary, Fix 4
successor H24 protocol v2, Fix 5 rotation OT counts and zero-history prior).
All code, tests, protocol/fixture artifacts and synthetic evidence were
completed first; the gitignored local data was then rebuilt from reachable
public sources inside this checkout's `data/` tree, and the live Fix 4 run,
v1 regrade and rotation v2 regeneration were executed (details below). The
original replay coverage DB, Task 2 predictions/prior pickle and archived
calibration history remain absent, so no release-eligible baseline or full
Task 2 rerun is claimed. The serving model remains
`quarter-role-closing-6`; `activationAllowed=false`; no candidate advances.
[Integration log](../implementation/prospective-2027/coordinator/merge-log.md) · [Active tasks](tasks.md#p5-prospective-capture-and-grading-audit-fixes)

| Work | Outcome and retained evidence |
| --- | --- |
| I.5 Fix 1 live publication clock and freeze boundary | Live capture now samples the actual wall clock for the pre-write issue and the post-append commit, requires a frozen protocol with canonical `frozenAtUtc`, enforces issue/commit `> frozenAtUtc`, the protocol window and strict pre-tip cutoff on issue and commit, rejects `--now` outside an explicit fixture-only clock mode, treats fixture-clock and audited `--allow-outside-window` captures as diagnostic/never release-eligible, records commit evidence in the capture-manifest slot and staging publication (immutable records carry issue evidence only), and refuses fixture-clock use on live roots or live resume of fixture staging. A commit crossing the window/tipoff raises after recording non-qualifying manifest evidence. Reproduced the pre-fix defect (frozen 20:15Z, origin 20:00Z, `--now 20:01Z` published serving records with `withinPublicationWindow=true`; actual write at 2027-01-01T14:56Z) and confirmed the fix: forged `--now` live refused, issue at/before freeze refused, fixture-clock 20:20Z published only as diagnostic with 0 explicit/release pairs, audited override diagnostic, normal live H24 pair release-eligible (1/1) and replay preserving original issue+commit. 10 new `LivePublicationClockTests` (25 capture tests total, 1 data-dependent skip); `model.test_pretip_grade` (33) unchanged and green. [Report](../implementation/part-1-fix-1-live-publication-clock-20270101-161705Z.md) · [Handoff](../implementation/prospective-2027/part-1-fix-1/handoff.md) · [Timing contract](../implementation/prospective-2027/part-1-fix-1/timing-contract.md) · [Before/after comparison](../implementation/prospective-2027/part-1-fix-1/reproduction-comparison.json) |
| I.5 Fix 4 successor H24 protocol v2 | Froze successor protocol v2: `protocol.json` SHA-256 `5fd85b119a4096ef984f0afe238e732d67c4558029949e0caf20ae079e52bb93`, `rulesSha256 e569279a0febf82582bc65cfe59958c8419d1bc565e7b098897305fbaacdfa4b`, `version=2`, `frozenAtUtc=2027-01-01T16:19:58Z`, `firstEligibleSlotUtc=2027-01-01T18:00:00Z`, store `prospective-2027-h24-v2` at `data/eval/prospective-2027/capture-v2`; archived v1 byte-identically (`41e92e5d…`, manifest `57c2f70c…`). Declared a rolling fit-cutoff policy (floor `2026-12-09T12:00:00Z`; per-arm floors baseline `2026-12-15T00:00:00Z`, candidate `2026-12-09T12:00:00Z`; strictly before own origin, not after issue/commit) enforced by the grader; recorded missed slots separately from capture-conditional coverage (declared 10-slot predecessor gap, captured v1 23:00Z retained as immutable v1 evidence, label-derived missed slot `H24@2027-01-01T22:00:00Z`/2 cases lower bound, never in denominators or gates); extracted baseline component fallbacks (policy plus labelled first-pair historical evidence 47 fallback/1 abstained, closing 42/6, role 47/1, matchup 48/0; live counts pending data); made leakage a recursive hard gate; refreshed dry-run pins (`grade-2a5dea335f3ffd8d`, scorecard `558ba983…`, 8 diagnostic pairs/0 release pairs); added a deterministic 12-file successor fixture and 22 tests; frozen-v2 synthetic rehearsal shows 8 explicit pairs/5 release-eligible with exact denials `fit_cutoff_not_before_record_origin`, `publication_commit_outside_origin_window`, `fit_cutoff_before_declared_floor`. **Live run (2027-01-01T22:26:10Z):** after rebuilding the local data (Sleeper + public archive; see [implementation-agent notes](implementation-agent.md)), preflight passed and the first v2 slot `H24@2027-01-01T22:00:00Z` was captured (game `0022600493`, 45 cases/90 records; issue/commit `22:26:10Z`, `clockMode=live`, `qualifiesForRelease=true`; baseline 44 fallback + 1 abstain, candidate 45 issued), replay preserved original evidence, the v2 grade is `grade-e1c3ff80677e99e8` with 45 pending outcomes and `pending_no_verified_played_outcomes` (baseline calibration provenance denied release because archived calibration artifacts are absent from the rebuilt DB), and the original v1 pair regraded from tracked first-pair evidence under the archived v1 protocol is `grade-7603562ab76bdf77` (48 cases; 27 verified played, 21 missing, 27 release-eligible pairs, `pending_headline_minimum`). The earlier `18:00Z` v2 slot was missed and is not label-derivable; future outcomes await an archive update. [Report](../implementation/part-1-fix-4-successor-protocol-20270101-161958Z.md) · [Live-run report](../implementation/part-1-fix-4-successor-protocol-live-run-20270102.md) · [Handoff](../implementation/prospective-2027/part-1-fix-4/handoff.md) · [Runbook v2 commands](../implementation/prospective-2027/part-1-fix-4/runbook-v2-commands.md) · [Live evidence](../implementation/prospective-2027/part-1-fix-4/live-20270101/) · [Frozen v2 protocol](../implementation/prospective-2027/protocol/protocol.json) |
| I.5 Fix 5a rotation OT counts | Fixed the both-team double count with a DB-free `infer_ot_periods` helper (explicit verified period evidence → both-team 50 player-minutes/3000 s per period → one-complete-team 25 player-minutes/1500 s per period → team-minutes fallback → 0), verified for 0/1/2 OT periods; routed the builder's game OT, league prior, team histories and realized arm through it. Added 12 tests (67 in `model.test_challenger_rotation`), versioned identities (`rotation-fixture-2`, `…diagnostic-2`, `ot-period-inference-1`), `--replace-fixture` guard, and a deterministic synthetic-replay-DB rehearsal: target 1OT/2OT realized budgets, real fixture draws now `{0:257,1:36,2:27}` / `{0:260,1:29,2:31}` versus v1 `{0:294,2:26}` / `{0:318,2:2}`, `--check` reproducible, joint-weekly loader accepts v2 fixture unchanged. After the local data rebuild, the **real** v2 package was regenerated from the rebuilt archive-derived DB (`--db data/player-projections.sqlite3 --replace-fixture`; 68.24 s; `--check` reproducible; active fixture `prospective-2027-rotation-fixture-2`, `manifest.json` `fb442881…`, `fixtureDataSha256` `0174711d…`, real-game OT draws `{0:294,1:17,2:9}` / `{0:318,1:2}` per team vs v1 `{0:294,2:26}` / `{0:318,2:2}`), the active fixture was replaced and the v1 fixture archived byte-identically under `part-1-fix-5/rotation-fixture-v1/`; tests updated and green (98 rotation/joint-weekly tests). A partial Part II.6 v2 recheck ran (`rotation_v2_recheck.py` → `rotation-v2-recheck/`): fixture-evaluation counts/arms unchanged; `ii5-feasible-real-games` reproduces 68 player-games/44 supported with all 5 arms changed slightly (weekly-high CRPS 3.104713→3.113891, meanBrier 0.084984→0.085152; matchup home-win Brier changes per arm). The full rerun/re-pin (scenario A + diagnostic summary) remains blocked on missing Task 2 `predictions-merged.npz` and Dec 29 Sleeper run sources; archived II.6 outputs stay valid only for archived v1. The original Dec 16-29 replay DB remains absent, so v2 used the rebuilt DB (provenance disclosed). [Report](../implementation/part-1-fix-5-rotation-ot-20270101-162946.md) · [Handoff](../implementation/prospective-2027/part-1-fix-5/rotation-handoff.md) · [Version gate](../implementation/prospective-2027/part-1-fix-5/rotation-version-gate.json) · [II.6 recheck note](../implementation/prospective-2027/part-2-task-6/rotation-ot-fix-recheck.md) |
| I.5 Fix 5b zero-history prior | Corrected `build_pooled_profile` so the prior exposure enters exactly once for empty histories: rates equal the prior rates, count shapes `e0*prior_rate` over `beta=e0`, conversion unchanged, minutes/sigma unchanged; populated-history profiles are bit-identical to the pre-fix module; the challenger inherits the corrected rule. Versioned `EVAL_VERSION=online-role-eval-2` (`v2_single_empty`) with an explicit `v1_double_empty` legacy switch; archived predictor/verify scripts and `run_diagnostic.py` pin legacy by default so the archived Task 2/Part II.1 comparison remains reproducible (frozen evidence 11/11 checksums OK); synthetic prior fixtures regenerated data-free (debut FPTS median 49.7→22.25, other cases unchanged; `archivedV1` blocks retained); 5 new `test_online_role_eval` tests (10) and 23 `test_challenger_prior` tests. Real predictor/diagnostic reruns were not run (data-blocked); analytic impact is recorded without new metric claims. [Report](../implementation/part-1-fix-5-prior-empty-history-20270101-151653.md) · [Handoff](../implementation/prospective-2027/part-1-fix-5/prior-empty-history-fix-handoff.md) · [Correction record](../implementation/evaluation-run-20261230/online-role-updates/fix5-prior/correction-record.json) |

**Integration verification (2027-01-02 UTC).** `model.test_pretip_capture`
(25, 1 skip), `model.test_pretip_grade` (33), `model.test_prospective_protocol_successor`
(22), `model.test_prospective_contract` (18), `model.test_prospective_eval`
(18, 2 skips), `model.test_prospective_capture` (22),
`model.test_online_role_eval` (10), `model.test_challenger_prior` (23),
`model.test_challenger_rotation` (67), `model.test_challenger_joint_weekly`
(31), `model.test_online_predict_timing` (4), `model.test_episode_grade` (24),
`model.test_model_readiness` (30, 2 skips) and the broad Part I/II
integration run (418 tests, 5 data-dependent skips) all pass with the pinned
interpreter; `model.fixture_integrity verify` is `ok=true` with 0 problems;
both frozen protocol versions validate (v2 `5fd85b11…`/`e569279a…`, archived
v1 `41e92e5d…`/`11f4fd7f…`); the tracked first-pair evidence and the archived
rotation fixture/evidence, prior artifacts and Task 2 frozen evidence are
byte-unchanged. The two-slot interruption/recovery and grader flow, bad
timing and mismatched provenance denials, and replay byte/evidence
preservation were exercised on temporary roots; the live run and v1 regrade
were subsequently executed from the rebuilt workspace `data/` tree as
described below.

**Post-integration data rebuild and live run (2027-01-01/02 UTC).** The
gitignored local data was rebuilt from reachable public sources (Sleeper saved
inputs, the `basketball-data.billmill.org` Parquet archive through 2026-12-31,
a synthesized NBA schedule payload; NBA CDN and injury-report hosts return
403), using [fetch_local_data.py](../implementation/scripts/fetch_local_data.py)
and `model refresh --offline`; the recipe, digests, timings and gotchas are
recorded in [implementation-agent notes](implementation-agent.md). The first
v2 live H24 slot `H24@2027-01-01T22:00:00Z` (game `0022600493`) was captured
at `2027-01-01T22:26:10Z` (45 cases/90 records; live wall clock;
`qualifiesForRelease=true`; baseline 44 fallback + 1 abstain; candidate 45
issued); a second slot `H24@2027-01-02T00:00:00Z` (games
`0022600494`/`0022600495`) was captured at `2027-01-01T23:52:00Z` (85
cases/170 records; baseline 82 fallback + 3 abstained, candidate 85 issued;
live wall clock; `qualifiesForRelease=true`), followed by `00:30Z` (game
`0022600496`; 48 cases/96 rows; issue/commit `2027-01-02T00:51:45Z`) and
`01:00Z` (games `0022600497`/`0022600498`; 99 cases/198 rows; distinct issue
`00:55:24Z`/commit `00:55:25Z`). Replay preserved the original issue/commit
evidence and record bytes; the cumulative pending four-slot v2 grade is
`grade-ae2c936830217551` (`277` pending outcomes,
`pending_no_verified_played_outcomes`, accountancy captured 4 slots/277 cases,
predecessor gap 9 uncaptured slots/350 known cases). The v2 baseline is
**not release-eligible** because the rebuilt DB lacks archived calibration
artifacts/pooled maps (baseline served an uncalibrated fallback;
`non_authoritative_uncalibrated_diagnostic`), and the earlier `18:00Z` v2 slot
is missed and not label-derivable while uncaptured. The original v1 pair was
regraded from tracked first-pair evidence (scratch reconstructed store; hashes
matched `store-sha256-at-grade.txt`) with the rebuilt DB and archived v1
protocol: `grade-7603562ab76bdf77`, 48 cases, 27 verified played / 21 missing
(archive lacks status rows for those roster players), 27 matched and
release-eligible pairs, `pending_headline_minimum`, `activationAllowed=false`.
The diagnostic prior pool used for the live capture is a locally reconstructed
diagnostic-block pool (`312705d8…`, `rookiePoolStatus=fallback_league_pool`)
re-pinned in a local metadata copy, not the archived Task 2 pickle
(`2392b9ed…`); this is disclosed in the live evidence. The real rotation v2
package was subsequently regenerated from the rebuilt DB and the active
fixture re-pinned (v1 archived; II.6 rerun still blocked on Task 2
predictions/Sleeper sources); Task 2/Part II.1 reruns remain blocked on
historical artifacts; the full evidence is in
[the live-run report](../implementation/part-1-fix-4-successor-protocol-live-run-20270102.md)
and `implementation/prospective-2027/part-1-fix-4/live-20270101/`.

## Part II follow-up: signed median bias and teammate-absence redistribution

Completed 2027-01-01 UTC on baseline `c6a4104` (integrated on top of Part I
commit `43219ed`) as bounded **retained-evidence** diagnostics. At the time
of that run the local raw-data workspace was absent in this checkout
(`model/subagent_work/data` was a broken symlink; there was no
`data/player-projections.sqlite3`, replay DB, prior-pool pickle or Task 2
`predictions-merged.npz`); the Part I data rebuild later placed a rebuilt
main DB under this checkout's `data/` tree and repointed
`model/subagent_work/data -> ../../data`, but the retained-evidence Task 2
artifacts used here remain absent, so no fresh prospective outcomes or
full `quarter-role-closing-6` serving-path replay could be generated. Both
tasks used the retained Part II.4 `hmm_current` (`released_simulator_core`)
base draws, the Task 2 manifest/outcomes/episodes, the retained frozen
`recent_workload` stores and the Task 5 E1 cohort; every record is
`retrospective_diagnostic` with `activationAllowed=false`. No serving
default, dashboard, protocol or main database changed; **no arm advanced**.
[Coordinator brief](../implementation/prospective-2027/coordinator/part-2-tasks-2-3-brief.md) ·
[Input manifest](../implementation/prospective-2027/coordinator/part-2-tasks-2-3-input-manifest.json) ·
[Merge report](../implementation/merge-20270101-180500.md) ·
[Independent review](../implementation/prospective-2027/coordinator/review-ii-tasks-2-3-20270101-190917Z.md) ·
[Active tasks](tasks.md#open-items-and-continuation)

| Work | Outcome and retained evidence |
| --- | --- |
| II follow-up Task 2 signed median bias | Added `model/challenger_bias.py` (evaluation-only): outcome-balanced signed-error scorecard (`actual − P50`, median/mean signed error, MAE, fraction above P50), season-to-date median arm with prior-season fallback/unavailable rules and no zero-filled DNP/provisional rows, retained `recent_workload` matching/parity, origin-known context slices (stable role, first appearances, injury return h0/later, expansion/contraction, controls), ISO-week paired block bootstrap (2,000 reps, seed 20261220), R1-only sensitivity, repeated-origin audit and a shrinkage-weighted conditional center-adjustment transform with coherent integer lines, per-draw conversion preservation, exact rescoring and identity/bounds/conversion/median-drift audits. Retained cohort: 4,248 cases / 1,412 distinct outcomes across fit/confirmation_late/diagnostic_repeat (7 ISO weeks; 2,308/952/960 usable base). Released core FPTS signed median bias **+0.57/+0.70/+0.93** (MAE 4.23/4.96/4.24) and minutes **−0.04/+1.17/+0.71** (MAE 5.40/6.44/4.85); season-to-date median uniformly more biased and worse in MAE; retained `recent_workload` matched only 63/40/124 cases (60/38/124 usable; three-arm subset 222 cases / 210 outcomes) with small, uncertain differences in diagnostic_repeat. Predeclared recurrence gate on earlier blocks failed: FPTS sign flip in 2026-W15 (−0.106; fit/conf pooled +0.572/+0.080) and opportunity-rate magnitude 0.0086 < 0.05 (minutes passed), so no adjustment was fitted or evaluated on diagnostic_repeat and evidence was reported insufficient. Audits: repeated-origin weight sum = distinct outcomes, 0 DNP/provisional rows in retained slices (full manifest 20,397 DNP / 48,390 provisional cases carry no zero-filled actuals), 0 fast/exact score mismatches, recent_workload overlaps draw-identical; traceable Jamal Murray example (15 cases / 5 games; e.g., 2026-03-24 actual 17.70 FPTS / 37.94 min vs core P50 23.45 / 36.54, n=63 prior games). 44 tests; 0 arms advanced. [Report](../implementation/part-2-task-2-signed-median-bias-20270101-172300Z.md) · [Handoff](../implementation/prospective-2027/part-2-task-2-bias/handoff.md) · [Evidence](../implementation/prospective-2027/part-2-task-2-bias/) |
| II follow-up Task 3 teammate-absence redistribution | Added `model/challenger_absence.py` (evaluation-only): origin-known confirmed-absence selection from Task 2 report-confirmed episodes (`firstMissedDate <= origin day`; late/start-on-target reports excluded; dedupe, recipient/other-team/played-conflict exclusions), absent-teammate and recipient role bins, share-weighted partial pooling with chronological-fold out-of-fold shrinkage (fit k: minutes 160, FGA 40, AST 160, FTA 320; pooled effects +0.088 min, +0.031 FGA/min, −0.018 AST/min, −0.103 FTA/min secondary), unadjusted fallback when evidence is missing/unknown, coherent integer line transform preserving per-draw shooting conversion and exact rescoring, share/multiplicity no-double-count audits, and a self-contained deferred team-budget helper. Fit on 2,109 adjusted cases / 725 outcomes (147 no-absence controls / 60 outcomes; 52 fallbacks). Evaluated on confirmation_late (789 adjusted / 278 outcomes / 2 weeks) and diagnostic_repeat (854 adjusted / 295 outcomes / 3 weeks): raw FPTS CRPS **2.9888**, minutes CRPS 3.7072, minutes median MAE 4.879, minutes mean signed +0.816. The minutes arm overcorrected (mean signed −1.285; median MAE +0.256 [0.090, 0.485]; FPTS CRPS +0.010); attempts-only FPTS CRPS **−0.0219 [−0.0304, +0.0154]** and FGA-rate signed error −0.0185 [−0.0192, −0.0119] but the outcome-cluster CI included zero and FGA absolute error worsened; assists were effectively identity; combined worsened FPTS CRPS +0.0022. Predeclared gates: attempts-only passed G1, G2, G4, G5 and G6 but failed G3 (primary ISO-week upper bound +0.0154 not < 0); no arm passed all gates, so the unadjusted baseline is retained and the feasible-rotation budget ablation is deferred (retained slices lack full-team coherent draws). Task 5 E1 timing audit: 66 official zeros all report-known at E1 (65 out / 1 doubtful), 84 run-pairs known at E1, 17 start-on-target runs excluded at R1/R3/R7; 0 played-conflict/team-change exclusions; all physical-identity, share, bounds and exact-rescoring audits passed (6 arms × 252,480/273,280 draws; 0 invalid, max rescore diff 0.0). 50 tests; 0 arms advanced. [Report](../implementation/part-2-task-3-absence-redistribution-20270101-171520.md) · [Handoff](../implementation/prospective-2027/part-2-task-3-absence/handoff.md) · [Evidence](../implementation/prospective-2027/part-2-task-3-absence/) |

## Follow-up audit of the Jan. 1–2 implementation

The remote implementation checkout lacked the historical files. A subsequent
local audit verified the hashes of the original Dec. 29 replay database,
Task 2 prior and merged predictions. The local rotation gate test failed
because it asserted those paths were absent. The v1 regrade reproduced 27
matched pairs. The first v2 capture used a substitute prior created after
its scheduled origin and an uncalibrated baseline. Keep the four v2 slots
and earlier grades as diagnostic evidence. The original implementation
reports describe their own execution environment.
[Verified inputs and rebuild guide](implementation-agent.md#transfer-the-original-historical-dataset) · [Remaining verification](tasks.md#part-i-remaining-verification-and-fixes)

## Evaluation protocol

1. **Freeze the comparison.** Record the source/DB hashes, league, season, exact Sleeper scoring weights and bonuses, baseline and candidate versions, forecast horizons, scoring and outcome rules, fit cutoffs, case IDs, random seeds, thresholds and gates. Use `quarter-role-closing-6` through its ordinary production-equivalent path as the baseline. Start with the direct fantasy-score head, forest-weighted box model and composed model. Fit and test an ensemble after individual runs produce comparable distributions. Compare score-only forecasts and coherent box-draw models on league fantasy points. Use alternative weights and per-stat calibration only on arms with rescoreable box draws.
2. **Build one chronological case universe.** Identify each case by player, canonical game, forecast origin and scoring version. Use league-wide eligible players, and report coverage on the user's roster separately. Recover dated inputs as they were known at each origin, with separate verified final outcomes for grading. Keep all origins of the same realized player-game on the same side of a split. Use a common predeclared weighting rule for repeated origins, and report lead-time strata. Verify publication before tipoff for saved prospective forecasts and distinguish simulations from saved decisions.
3. **Build and verify earlier out-of-fold predictions.** Fit each fold only on observations and realized labels available by its cutoff. Use genuine earlier folds for component tuning and ensemble weights. The December evaluation used folds 1–4 for these fits. Build the released comparator and each candidate export on the same canonical IDs. Keep inspected periods in development diagnostics. Use a fixed baseline fallback wherever it is part of an arm's serving policy.
4. **Score two views.** Compare the paired intersection for the quality of forecasts on shared cases, and compare the anchored eligible universe with the frozen fallbacks for end-to-end usefulness. Report requested, eligible, evaluated, fallback and excluded counts with reason codes by model. Keep pending and unverified finals out of authoritative metrics. Evaluate conditional-on-playing forecasts on verified played outcomes. Report the current Doubtful/Out zero policy and availability exclusions separately from conditional accuracy.
5. **Measure distributions and decisions.** Use paired CRPS as the primary distribution score. Report median MAE, quantile pinball loss, empirical coverage and average width for 50% and 80% intervals, and strict-threshold Brier score and reliability at the frozen grid. Report paired differences with a fixed-seed week-block bootstrap. Check lead time, thin history, minutes/role, and schedule subgroups, with counts and week coverage. Grade weekly Lock-In chances against the same verified eligible game set and saved score to beat. Separate retrospective scenarios from independently verified contemporaneous decisions. Include one-game weeks and ties explicitly.
6. **Freeze the candidate before confirmation.** Set ensemble membership, weights, calibration and hyperparameters using earlier folds and development only. Run the declared confirmation and untouched holdout evaluation on the frozen candidate and released comparator. Insufficient authoritative data yields a pending result. Failed or inconclusive comparisons stay documented as such. Apply the [predeclared release gates](#historical-release-gates).
7. **Deliver a reproducible comparison.** Save the command, code/DB/artifact hashes, case and split manifests, producing fit cutoff and consumed-evidence ledger, prediction distributions or exact reconstructible draws, scorecard, paired uncertainty, exclusions and gate verdict. Keep large raw inputs in shared storage and use compact exports. The reviewer should independently recompute representative cases and the paired headline metrics before recommending an arm.

## Historical release gates

These are the gates for the earlier main-model challenger comparison. Freeze the metrics, sample and activation criteria for each new study before opening its evaluation outcomes. The reviewer independently checks the comparison and authorizes any serving change.

- **Part II task 8/7 gate thresholds.** Development requires at least 500 distinct matched played outcomes over at least 8 distinct NBA game weeks; confirmation and untouched holdout each require at least 200 outcomes over at least 4 weeks. Require paired mean CRPS improvement of at least 1% versus the released model, strict-threshold Brier deterioration no greater than +0.001 absolute averaged across the frozen threshold grid `[10.6, 16.5, 19.95, 22.35]` (strict `>` rule), absolute 50%/80% coverage error no more than 2 percentage points worse than baseline at either interval (report widths), and upper endpoint of the 95% paired week-block bootstrap CRPS-difference interval (2,000 replicates, frozen seed `20261220`) below zero. Subgroup claims require at least 50 distinct outcomes over at least 4 weeks; smaller cohorts are descriptive only. All secondary launch criteria, including median MAE, pinball relative deterioration, per-threshold strict Brier, Lock-In odds Brier/mean calibration error and worst subgroup results, must pass. Revised minima or tolerances may only be set on earlier development and documented before opening holdout.

## Completed implementation waves

| Work | Outcome and retained evidence |
| --- | --- |
| Runtime, player lookup and Lock-In | Added versioned scoring, form and weekly history, game-set and verified-final handling, scorecard retention, thresholds and experimental shared weekly paths. The current feature contract is in [API usage](../usage.md) and [OpenAPI](../model/openapi.json). |
| Forecast experiments | Added point-in-time feature datasets and direct, forest and composed distributions, followed by score and coherent-box blends. The retained [evaluation index](../implementation/README.md#model-comparisons) links to the runs and mechanisms for reproduction. |
| A–C corrective merges | Fixed point-in-time evidence selection, source authority, grading, candidate artifact provenance and portable fixtures. Reports in Git include `merge-20261222-210553.md`, `merge-20261223-101609.md`, and `merge-20261224-192318.md`. |
| D promotion and debugging | Promoted the integrated correction batch to main, repaired remaining fixture and code failures, and optimized repeat snapshot reads in D51. Reports in Git include `merge-20261226-163115.md`, `merge-20261227-051122.md`, and `merge-20261227-083143.md`. |
| Prospective-2027 batch | Published the producer/consumer contract and envelope, reconciled Task 2 reporting and elapsed timing, added the role-episode grader and H24 pre-tip producer/grader, froze the H24 protocol, captured and graded the first prospective pair, and ran bounded retrospective diagnostics for eight challengers (no arm advanced). [Merge report](../implementation/merge-20261231-043000.md) · [Outcomes](#prospective-2027-workload-study-and-challengers-parts-i-and-ii) |
| Part I.5 audit fixes (Fixes 1–5) | Enforced the live publication clock/freeze boundary and commit evidence (Fix 1), added release provenance and interrupted-slot recovery (Fixes 2–3), froze successor H24 protocol v2 with missed-slot accountancy, rolling fit policy, fallback accounting and leakage gate (Fix 4), and corrected rotation OT counts plus the zero-history prior with versioned compatibility (Fix 5). Deliverables, tests and synthetic evidence are complete; after the local `data/` tree was rebuilt inside the workspace from public sources, the live Fix 4 run, v1 regrade and rotation v2 regeneration executed; original replay DB/Task 2 artifacts/calibration history remain absent. [Completed work](#prospective-2027-audit-fixes-part-i5-fixes-1-4-and-5) · [Integration log](../implementation/prospective-2027/coordinator/merge-log.md) |
| Part II follow-up Tasks 2 and 3 | Completed a signed median bias scorecard with a conditional center adjustment (not justified: recurrence gate failed) and a confirmed-teammate-absence opportunity-redistribution evaluation (attempts-only passed five of six gates but failed the primary ISO-week uncertainty gate; no arm advanced). Both are bounded retained-evidence diagnostics because the raw `data/` tree is absent; 44 + 50 tests and synthetic fixtures are delivered. [Completed work](#part-ii-follow-up-signed-median-bias-and-teammate-absence-redistribution) · [Merge report](../implementation/merge-20270101-180500.md) |

## Recover older reports

Read the earlier reports or extract a historical checkout from commit `666004347481d883510f014605178e29db6927b5`. Run these from the project root.

```sh
git ls-tree -r --name-only 666004347481d883510f014605178e29db6927b5 -- plan implementation
git show 666004347481d883510f014605178e29db6927b5:implementation/evaluation-status-20261227.md
git show 666004347481d883510f014605178e29db6927b5:implementation/evaluation-run-20261229/backtest-completion-report.md
git show 666004347481d883510f014605178e29db6927b5:plan/corrective-d-legacy.md
git show 666004347481d883510f014605178e29db6927b5:plan/next-model-improvements-legacy.md
```

Use [the work archive inventory](../implementation/artifacts/historical-work-archive/README.md) when reproducing older runs that require a retained database or other files outside Git.
