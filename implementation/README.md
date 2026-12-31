# Implementation evidence

[Active tasks](../plan/tasks.md) · [Evaluation methodology and completed work](../plan/next-model-improvements-legacy.md)

## Prospective-2027 workload study and challengers

The prospective-2027 batch published the shared producer/consumer contract and
evaluation runner, repaired Task 2 reporting and elapsed timing, added the
role-episode grader, built the pre-tip H24 producer and prospective grader,
froze the study protocol, captured and graded the first real pair, and ran
bounded retrospective diagnostics for eight challengers. **No candidate is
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
| I.4 Prospective grader and frozen protocol | [Report](part-1-task-4-pretip-grader-and-frozen-h24-protocol-20261230-221500.md) · [Handoff and runbook addendum](prospective-2027/part-1-task-4/) · [Frozen protocol](prospective-2027/protocol/protocol.json) (SHA-256 `41e92e5d…`) · [First-pair grade](prospective-2027/part-1-task-4/first-pair/) · grading fixture `model/fixtures/prospective-2027/grading/` · `model.test_pretip_grade` |

### Part I.5 audit fixes — completed

- Fix 2 release provenance and Fix 3 interrupted-slot resume recovery:
  [Report](part-1-fix-2-3-release-provenance-and-resume-recovery-20261231-180925.md)
  · `model/pretip_grade.py`, `model/pretip_capture.py` ·
  `model.test_pretip_grade` (33 tests), `model.test_pretip_capture`
  (21 tests) · `model.fixture_integrity verify` ok.

First pair (live): slot `H24@2026-12-30T23:00:00Z`, game `0022600482`,
issued `2026-12-30T23:01:03Z`, 48 eligible cases / 96 immutable records;
pre-final grade `grade-d0dd6f6d3bf03bd3` with 48/48 outcomes pending and
`releaseConclusion=pending_no_verified_played_outcomes`. Regrade commands are
in the [runbook](../plan/runbook.md#prospective-h24-capture-grading-and-first-pair-regrade).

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
