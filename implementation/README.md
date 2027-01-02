# Implementation evidence

[Active tasks](../plan/tasks.md) · [Evaluation methodology and completed work](../plan/next-model-improvements-legacy.md)

## Prospective-2027 workload study and challengers

The prospective-2027 batch published the shared producer/consumer contract and
evaluation runner, repaired Task 2 reporting and elapsed timing, added the
role-episode grader, built the pre-tip H24 producer and prospective grader,
froze the study protocol, captured and graded the first real pair, and ran
bounded retrospective diagnostics for eight challengers. The Part I.5 audit
fixes followed: Fixes 1–5 corrected the live capture clock/freeze boundary,
release provenance and interrupted-slot recovery, the successor H24 protocol
v2, rotation OT inference and the zero-history prior. The gitignored local
data was then rebuilt from reachable public sources, and Fix 4's live steps
ran: a fresh snapshot, the first v2 H24 capture (`H24@2027-01-01T22:00:00Z`,
45 cases/90 records, live clock, release-qualified timing/store/universe),
replay verification, the pending v2 grade and the v1 original-pair regrade
from tracked evidence (27 verified played/21 missing, 27 release-eligible
pairs, `pending_headline_minimum`). The live v2 baseline is not
release-eligible (rebuilt DB lacks archived calibration artifacts), and Fix
5's real rotation/II.6 and Task 2/Part II.1 reruns remain blocked on
historical artifacts. **No candidate is
released; serving stays `quarter-role-closing-6`; `activationAllowed=false`;
no candidate enters the dashboard.** [Integration merge report](merge-20261231-043000.md) · [Completed work](../plan/next-model-improvements-legacy.md#prospective-2027-workload-study-and-challengers-parts-i-and-ii) · [Open continuation items](../plan/tasks.md#open-items-and-continuation)

### Shared contract and fixtures

- [Producer/consumer contract and workspace brief](prospective-2027/coordinator/contract.md) · [Checkpoint 0](prospective-2027/coordinator/checkpoint-0.md) · [Merge/evidence log](prospective-2027/coordinator/merge-log.md)
- [Reviewer handoffs](prospective-2027/coordinator/) (`review-i1-i2.md`, `review-i3-i4.md`, `review-ii1-ii4.md`, `review-ii5-ii8.md`)
- Contract module: `model/prospective_contract.py`; envelope/scoring/runner: `model/prospective_eval.py`
- Versioned example (normal pair, official zero, abstention): `model/fixtures/prospective-2027/contract/`; synthetic envelope: `model/fixtures/prospective-2027/envelope/`
- Tests: `model.test_prospective_contract`, `model.test_prospective_eval`

### Part I — prospective workload comparison

| Task | Report and retained evidence |
| --- | --- |
| I.1 Task 2 erratum and timing patch | [Erratum](evaluation-run-20261230/online-role-updates/erratum-20261230-181325.md) · [Timed-batch evidence](evaluation-run-20261230/online-role-updates/erratum-timing/) · [Report](part-1-task-1-erratum-and-timing-20261230-181325.md) · `model.test_online_predict_timing` |
| I.2 Role-episode grading | [Report](part-1-task-2-role-episode-grading-20261230-202751.md) · [Handoff](prospective-2027/part-1-task-2/handoff.md) · `model/episode_grade.py` · `model/fixtures/part1_task2/` · `model.test_episode_grade` |
| I.3 Pre-tip producer and capture | [Report](part-1-task-3-pretip-producer-20261230-231000Z.md) · [Handoff and runbook addendum](prospective-2027/part-1-task-3/) · [First pair](prospective-2027/part-1-task-3/first-pair/) · `model/pretip_serving.py`, `model/pretip_capture.py` · capture fixture `model/fixtures/prospective-2027/capture/` · `model.test_pretip_capture` |
| I.4 Prospective grader and frozen protocol | [Report](part-1-task-4-pretip-grader-and-frozen-h24-protocol-20261230-221500.md) · [Handoff and runbook addendum](prospective-2027/part-1-task-4/) · [Current frozen protocol](prospective-2027/protocol/protocol.json) (v2, SHA-256 `5fd85b11…`) · [Archived v1 protocol](prospective-2027/protocol/protocol.v1-frozen-20261230T220657Z.json) (SHA-256 `41e92e5d…`) · [First-pair grade](prospective-2027/part-1-task-4/first-pair/) · grading fixture `model/fixtures/prospective-2027/grading/` · `model.test_pretip_grade` |

### Part I.5 audit fixes — completed (data-free + live run; historical-artifact gaps noted)

[Integration report](merge-20270102-part1-fixes-1-4-5.md) · [Live-run report](part-1-fix-4-successor-protocol-live-run-20270102.md) · [Clean rebuild (2027-01-02)](clean-db-rebuild-20270102.md) · [Merge/evidence log](prospective-2027/coordinator/merge-log.md) · [Data rebuild and workflow notes](../plan/implementation-agent.md)

- Fix 1 live publication clock and freeze boundary:
  [Report](part-1-fix-1-live-publication-clock-20270101-161705Z.md) ·
  [Handoff](prospective-2027/part-1-fix-1/handoff.md) ·
  [Timing contract](prospective-2027/part-1-fix-1/timing-contract.md) ·
  [Before/after comparison](prospective-2027/part-1-fix-1/reproduction-comparison.json) ·
  `model/pretip_capture.py`, `model/pretip_serving.py`,
  `tests/test_pretip_capture.py` (`LivePublicationClockTests`, 10 new tests;
  25 capture tests total) · `model.test_pretip_grade` (33) unchanged.
- Fix 2 release provenance and Fix 3 interrupted-slot resume recovery:
  [Report](part-1-fix-2-3-release-provenance-and-resume-recovery-20261231-180925.md)
  · `model/pretip_grade.py`, `model/pretip_capture.py` ·
  `model.test_pretip_grade` (33 tests), `model.test_pretip_capture`
  (21 tests) · `model.fixture_integrity verify` ok.
- Fix 4 successor H24 protocol v2:
  [Report](part-1-fix-4-successor-protocol-20270101-161958Z.md) ·
  [Handoff](prospective-2027/part-1-fix-4/handoff.md) ·
  [Runbook v2 commands](prospective-2027/part-1-fix-4/runbook-v2-commands.md) ·
  [Frozen v2 protocol](prospective-2027/protocol/protocol.json)
  (`5fd85b11…`, `rulesSha256 e569279a…`, `frozenAtUtc 2027-01-01T16:19:58Z`,
  first eligible slot `2027-01-01T18:00:00Z`) ·
  [v1 archive](prospective-2027/protocol/protocol.v1-frozen-20261230T220657Z.json)
  (`41e92e5d…`) · `model/prospective_protocol.py`, `model/pretip_grade.py`,
  `tests/test_prospective_protocol_successor.py` (22 tests) · successor
  fixture `model/fixtures/prospective-2027/successor/` ·
  [frozen-v2 rehearsal](prospective-2027/part-1-fix-4/frozen-rehearsal-summary.json).
  **Live run (2027-01-01T22:26:10Z):** after rebuilding the gitignored local
  data from Sleeper + the public archive (see
  [implementation-agent notes](../plan/implementation-agent.md)), preflight
  passed and the first v2 slot `H24@2027-01-01T22:00:00Z` was captured
  (45 cases/90 records; issue/commit `22:26:10Z`; `qualifiesForRelease=true`),
  then slots `H24@2027-01-02T00:00:00Z` at `2027-01-01T23:52:00Z` (85
  cases/170 records), `00:30Z` (48 cases/96 records, issue/commit
  `2027-01-02T00:51:45Z`) and `01:00Z` (99 cases/198 records, distinct issue
  `00:55:24Z`/commit `00:55:25Z`), all `qualifiesForRelease=true`; replay
  preserved original evidence; the cumulative four-slot pending v2 grade is
  `grade-ae2c936830217551` (277 pending outcomes; baseline calibration
  provenance denied release because archived calibration artifacts are absent
  from the rebuilt DB); the v1 original pair regraded from tracked evidence
  under archived v1 protocol is `grade-7603562ab76bdf77` (27 verified
  played/21 missing; 27 release-eligible pairs; `pending_headline_minimum`).
  [Live-run report](part-1-fix-4-successor-protocol-live-run-20270102.md) ·
  [live evidence](prospective-2027/part-1-fix-4/live-20270101/).
- Fix 5a rotation OT counts:
  [Report](part-1-fix-5-rotation-ot-20270101-162946.md) ·
  [Handoff](prospective-2027/part-1-fix-5/rotation-handoff.md) ·
  [Version gate](prospective-2027/part-1-fix-5/rotation-version-gate.json) ·
  [II.6 recheck](prospective-2027/part-2-task-6/rotation-ot-fix-recheck.md) ·
  `model/challenger_rotation.py` (`infer_ot_periods`),
  `implementation/prospective-2027/part-2-task-5/build_diagnostic.py`,
  `tests/test_challenger_rotation.py` (67 tests) ·
  [synthetic rehearsal](prospective-2027/part-1-fix-5/rotation-synthetic/rehearsal-summary.json)
  (`{0,1,2}` OT draws). After the data rebuild, the real v2 package was
  regenerated from the rebuilt archive-derived DB
  ([v2 evidence](prospective-2027/part-2-task-5/diagnostic-2/);
  active fixture `fb442881…`/`0174711d…`; v1 archived byte-identically under
  `part-1-fix-5/rotation-fixture-v1/`), tests updated and green (98
  rotation/joint-weekly). Full Part II.6 rerun/re-pin remains blocked on
  Task 2 `predictions-merged.npz` and Dec 29 Sleeper sources; the original
  Dec 16-29 replay DB remains absent (provenance disclosed). Partial II.6 v2
  recheck: [rotation-v2-recheck](prospective-2027/part-2-task-6/rotation-v2-recheck/recheck-summary.json)
  (fixture arms unchanged; `ii5-feasible-real-games` 68 player-games/44
  supported, all 5 arms slightly changed; scenario A blocked).
- Fix 5b zero-history prior:
  [Report](part-1-fix-5-prior-empty-history-20270101-151653.md) ·
  [Handoff](prospective-2027/part-1-fix-5/prior-empty-history-fix-handoff.md) ·
  [Correction record](evaluation-run-20261230/online-role-updates/fix5-prior/correction-record.json) ·
  [Parity/impact evidence](prospective-2027/part-1-fix-5/prior-baseline-vs-fixed.json) ·
  `model/online_role_eval.py` (`online-role-eval-2`, `v2_single_empty`;
  `v1_double_empty` legacy switch), `model/challenger_prior.py`,
  `model/fixtures/prospective-2027/prior/` ·
  `model.test_online_role_eval` (10), `model.test_challenger_prior` (23) ·
  archived predictors pin legacy; real reruns data-blocked.

First pair (live, v1 protocol `41e92e5d…`): slot
`H24@2026-12-30T23:00:00Z`, game `0022600482`, issued
`2026-12-30T23:01:03Z`, 48 eligible cases / 96 immutable records; pre-final
grade `grade-d0dd6f6d3bf03bd3` with 48/48 outcomes pending and
`releaseConclusion=pending_no_verified_played_outcomes`. The v1 store, grade
and protocol archive are preserved and the v1 regrade commands are in the
[runbook](../plan/runbook.md#prospective-h24-capture-grading-and-first-pair-regrade)
and [Fix 4 runbook v2 commands](prospective-2027/part-1-fix-4/runbook-v2-commands.md).
After the local data rebuild, the original pair was regraded from tracked
first-pair evidence under the archived v1 protocol: `grade-7603562ab76bdf77`
(label package `lbl-07da86cccbd6b07a`), 48 cases, 27 verified played / 21
missing (the public archive lacks status rows for those roster players),
27 release-eligible pairs, `pending_headline_minimum`; tracked pending-grade
evidence and forecast bytes are unchanged. Successor v2 has one live capture
in the gitignored `data/eval/prospective-2027/capture-v2/` store
(`H24@2027-01-01T22:00:00Z`, 45 cases/90 records, grade
`grade-e1c3ff80677e99e8`, 45 pending outcomes) and evidence copies under
`prospective-2027/part-1-fix-4/live-20270101/`.

### Part II — prospective model challengers (bounded retrospective diagnostics)

Each task delivered a tested adapter, fixture, bounded diagnostic and a
descriptive report; inspected Task 2 blocks are labelled development or
diagnostic and records are `retrospective_diagnostic`. No arm advanced.

| Task | Report | Adapter / tests | Fixture | Diagnostic evidence |
| --- | --- | --- | --- | --- |
| II.1 Opening-role prior | [Report](part-2-task-1-opening-role-prior-20261230-212800.md) | `model/challenger_prior.py`, `test_challenger_prior` | `model/fixtures/prospective-2027/prior/` | [part-2-task-1](prospective-2027/part-2-task-1/) |
| II.2 Robust workload update | [Report](part-2-task-2-robust-workload-20261230-203027.md) | `model/challenger_robust_workload.py`, `test_challenger_robust_workload` | `model/fixtures/prospective-2027/robust_workload/` | [part-2-task-2](prospective-2027/part-2-task-2/) |
| II.3 Duration-aware transitions | [Report](part-2-task-3-duration-transitions-20261230-205237.md) | `model/challenger_duration.py`, `test_challenger_duration` | `model/fixtures/prospective-2027/duration/` | [part-2-task-3](prospective-2027/part-2-task-3/) |
| II.4 Role/lead-aware dispersion | [Report](part-2-task-4-minutes-dispersion-20261230-210531.md) | `model/challenger_dispersion.py`, `test_challenger_dispersion` | `model/fixtures/prospective-2027/dispersion/` | [part-2-task-4](prospective-2027/part-2-task-4/) |
| II.5 Shared team rotation | [Report](part-2-task-5-team-rotation-20261230-211358.md) | `model/challenger_rotation.py`, `test_challenger_rotation` | `model/fixtures/prospective-2027/rotation/` | [part-2-task-5](prospective-2027/part-2-task-5/) |
| II.6 Joint weekly and matchup draws | [Report](part-2-task-6-joint-weekly-20261230-213004.md) | `model/challenger_joint_weekly.py`, `test_challenger_joint_weekly` | `model/fixtures/prospective-2027/weekly/` | [part-2-task-6](prospective-2027/part-2-task-6/) |
| II.7 Adaptive ensemble | [Report](part-2-task-7-adaptive-ensemble-20261230-213350.md) | `model/challenger_ensemble.py`, `test_challenger_ensemble` | `model/fixtures/prospective-2027/ensemble/` | [part-2-task-7](prospective-2027/part-2-task-7/) |
| II.8 Sequence minutes benchmark | [Report](part-2-task-8-sequence-minutes-20261230-215727.md) | `model/challenger_sequence.py`, `test_challenger_sequence` | `model/fixtures/prospective-2027/sequence/` | [part-2-task-8](prospective-2027/part-2-task-8/) |

### Part II follow-up — signed median bias and teammate-absence redistribution (2027-01-01 UTC)

The local raw-data workspace is absent in this checkout (`data/` and
`model/subagent_work/data` are missing/broken), so follow-up Tasks 2 and 3
were completed as bounded **retained-evidence** diagnostics on the Part II.4
`hmm_current`/`released_simulator_core` base draws for
`fit`/`confirmation_late`/`diagnostic_repeat`, the Task 2
manifest/outcomes/episodes, the retained frozen `recent_workload` stores and
the Task 5 E1 cohort for the timing audit. Every record is
`retrospective_diagnostic` with `activationAllowed=false`; the full
`quarter-role-closing-6` serving path was not reconstructible and **no arm
advanced**. No serving default, dashboard, protocol or main database changed.
[Coordinator brief](prospective-2027/coordinator/part-2-tasks-2-3-brief.md) ·
[Input manifest](prospective-2027/coordinator/part-2-tasks-2-3-input-manifest.json) ·
[Merge report](merge-20270101-180500.md) ·
[Independent review](prospective-2027/coordinator/review-ii-tasks-2-3-20270101-190917Z.md)

| Task | Report | Adapter / tests | Fixture | Diagnostic evidence |
| --- | --- | --- | --- | --- |
| II follow-up Task 2 signed median bias | [Report](part-2-task-2-signed-median-bias-20270101-172300Z.md) | `model/challenger_bias.py`, `test_challenger_bias` (44 tests) | `model/fixtures/prospective-2027/bias/` | [part-2-task-2-bias](prospective-2027/part-2-task-2-bias/) |
| II follow-up Task 3 teammate-absence redistribution | [Report](part-2-task-3-absence-redistribution-20270101-171520.md) | `model/challenger_absence.py`, `test_challenger_absence` (50 tests) | `model/fixtures/prospective-2027/absence/` | [part-2-task-3-absence](prospective-2027/part-2-task-3-absence/) |

Task 2 found FPTS underprojection in the retained core (+0.57/+0.70/+0.93
across the three slices) with mixed minutes bias; the season-to-date median
was uniformly more biased, and the retained `recent_workload` arm matched only
63/40/124 cases. The predeclared recurrence gate failed (confirmation-week
FPTS sign flip and sub-threshold opportunity-rate magnitude), so no conditional
center adjustment was fitted or evaluated. Task 3 fit a share-weighted,
partially pooled absence adjustment on earlier games and evaluated it on
confirmation_late and diagnostic_repeat: the minutes arm overcorrected; the
attempts-only arm passed G1/G2/G4/G5/G6 but failed the primary ISO-week
uncertainty gate (upper bound +0.0154 not < 0); assists were effectively
identity; combined worsened FPTS CRPS. No arm passed all predeclared gates, so
the unadjusted baseline is retained and the separate feasible-rotation budget
ablation remains deferred. The Task 5 E1 timing audit verified all 66 official
zeros report-known at E1 and 17 start-on-target runs excluded at R1/R3/R7.

## Model comparisons

The Task 2 online role-update backtest compared the current role HMM, its
role-off ablation, a recent-workload reference, a workload-dispersion
calibration arm, a fixed pooled prior and the same prior with online updates
over two NBA seasons and the December diagnostic repeat. No candidate earned a
larger prospective test; serving defaults are unchanged.

- [Task 2 results and decision](evaluation-run-20261230/online-role-updates/final-summary.md)
- [Task 2 erratum: corrected arithmetic, availability denominators and timing](evaluation-run-20261230/online-role-updates/erratum-20261230-181325.md)
- [Frozen evaluation plan](evaluation-run-20261230/online-role-updates/evaluation-plan.md) · [Frozen run manifest](evaluation-run-20261230/online-role-updates/freeze.json)
- [Scorecard tables](evaluation-run-20261230/online-role-updates/scorecard/tables.md) · [Scorecard JSON](evaluation-run-20261230/online-role-updates/scorecard/scorecard.json) · [Case manifest](evaluation-run-20261230/online-role-updates/case-manifest/manifest.json)
- [Replay and runtime verification](evaluation-run-20261230/online-role-updates/replay-verification.json) · [Source hashes](evaluation-run-20261230/online-role-updates/source-hashes.json)

The December 29 backtest and role HMM ablation provide the comparison evidence for the next online-model study.

- [Results and HMM ablation](evaluation-run-20261229/dec16-29/final-summary.md)
- [Evaluation design](evaluation-run-20261229/dec16-29/evaluation-plan.md) · [Frozen inputs](evaluation-run-20261229/dec16-29/freeze.json)
- [Scorecard and reproduction commands](evaluation-run-20261229/dec16-29/scorecard-report.md#reproduction) · [Scorecard JSON](evaluation-run-20261229/dec16-29/scorecard.json) · [Role HMM detail](evaluation-run-20261229/dec16-29/role-hmm-detail.json)

The retained scripts reproduce this comparison with the local inputs under `data/eval/`. The portable replay fixtures, capture helpers, historical checksum example, and the tuning input are present for the commands and tests that read them. The proposed December 28 prospective capture was closed as backtest-only. Replaying that historical preparation requires its original Git snapshot.

[Recover earlier reports and artifacts from Git](../plan/next-model-improvements-legacy.md#recover-older-reports) · [Local pre-Git archive](artifacts/historical-work-archive/README.md)
