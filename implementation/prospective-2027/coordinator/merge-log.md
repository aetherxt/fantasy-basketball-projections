# Prospective-2027 batch — ordered merge and evidence log

Coordinator/lead: root agent (`lead`). Baseline commit at batch start:
`d84d5e8`. All agents share the working tree; the lead commits milestones
and owns shared files (`plan/tasks.md`, `plan/plan.md`,
`plan/next-model-improvements-legacy.md`, `implementation/README.md`,
`plan/runbook.md`, `usage.md`, `model/prospective_contract.py`,
`model/prospective_eval.py`).

## Ownership and write scopes

| Task | Owner | Primary files / evidence |
| --- | --- | --- |
| Checkpoint 0 baseline | `baseline-fix` | tests/docs rename; `coordinator/baseline-rename-handoff.md` |
| I.1 erratum + timing | `i1-erratum` | `implementation/scripts/eval_online_20261230_predict.py` timing; `implementation/evaluation-run-20261230/online-role-updates/erratum-*`; `tests/test_online_predict_timing.py`; report `part-1-task-1-*` |
| I.2 episode grader | `i2-episode` | `model/episode_grade.py`; `tests/test_episode_grade.py`; `model/fixtures/part1_task2/`; `implementation/prospective-2027/part-1-task-2/`; report `part-1-task-2-*` |
| I.3 pre-tip producer | `i3-capture` | `model/pretip_capture.py`, `model/pretip_serving.py`; `tests/test_pretip_capture.py`; `model/fixtures/prospective-2027/capture/`; `data/eval/prospective-2027/working/` + `capture/`; report `part-1-task-3-*` |
| I.4 grader + protocol | `i4-grader` | `model/pretip_grade.py`, `model/prospective_protocol.py`; `tests/test_pretip_grade.py`; `model/fixtures/prospective-2027/grading/`; `implementation/prospective-2027/protocol/`; `data/eval/prospective-2027/grading/`; report `part-1-task-4-*` |
| II.1 opening-role prior | `ii1-prior` | `model/challenger_prior.py`; `tests/test_challenger_prior.py`; `model/fixtures/prospective-2027/prior/`; evidence `part-2-task-1/`; report `part-2-task-1-*` |
| II.2 robust workload | `ii2-robust` | `model/challenger_robust_workload.py`; `tests/test_challenger_robust_workload.py`; `model/fixtures/prospective-2027/robust_workload/`; evidence `part-2-task-2/`; report `part-2-task-2-*` |
| II.3 duration transitions | `ii3-duration` | `model/challenger_duration.py`; `tests/test_challenger_duration.py`; `model/fixtures/prospective-2027/duration/`; evidence `part-2-task-3/`; report `part-2-task-3-*` |
| II.4 minutes dispersion | `ii4-dispersion` | `model/challenger_dispersion.py`; `tests/test_challenger_dispersion.py`; `model/fixtures/prospective-2027/dispersion/`; evidence `part-2-task-4/`; report `part-2-task-4-*` |
| II.5 team rotation | `ii5-rotation` | `model/challenger_rotation.py`; `tests/test_challenger_rotation.py`; `model/fixtures/prospective-2027/rotation/`; evidence `part-2-task-5/`; report `part-2-task-5-*` |
| II.6 joint weekly | `ii6-weekly` | `model/challenger_joint_weekly.py`; `tests/test_challenger_joint_weekly.py`; `model/fixtures/prospective-2027/weekly/`; evidence `part-2-task-6/`; report `part-2-task-6-*` |
| II.7 adaptive ensemble | `ii7-ensemble` | `model/challenger_ensemble.py`; `tests/test_challenger_ensemble.py`; `model/fixtures/prospective-2027/ensemble/`; evidence `part-2-task-7/`; report `part-2-task-7-*` |
| II.8 sequence minutes | `ii8-sequence` | `model/challenger_sequence.py`; `tests/test_challenger_sequence.py`; `model/fixtures/prospective-2027/sequence/`; evidence `part-2-task-8/`; report `part-2-task-8-*` |

## Ordered log

### Entry 0 — baseline and shared contract (2026-12-30)

- Baseline: Task 2 evidence at `d84d5e8`; package rename `fantasy_projections`
  -> `model` only partially migrated. Smoke set before repair: 142 tests,
  6 failures + 4 errors (all rename-caused). `baseline-fix` migrated live
  tests/live model code/live docs; smoke set after repair: 163 tests, OK.
  Full-suite result recorded below when complete.
- Shared contract published: `model/prospective_contract.py`,
  `model/prospective_eval.py`, versioned example at
  `model/fixtures/prospective-2027/contract/`, synthetic envelope at
  `model/fixtures/prospective-2027/envelope/`, tests
  `tests/test_prospective_contract.py` + `tests/test_prospective_eval.py`.
  Contract tests: 36 tests, OK.
- Defect fixed during dispatch: retrospective envelope loader did not merge
  Task 2 case-label/cohort fields; fixed and cache invalidated
  (`ENVELOPE_BUILD=envelope-build-2`); verified `env.select(cohorts=...)`.
- Shared task board: task-1 (baseline), task-2 (I.1), task-3 (I.2), task-4
  (I.3), task-5 (I.4), task-6..13 (II.1..II.8).

### Entry 1 — I.1 erratum and timing patch

(updated when handoff accepted)

### Entry 2 — I.2 episode grading

(updated when handoff accepted)

### Entry 3 — I.3/I.4 prospective producer, grader and protocol

(updated when handoff accepted; record freeze time/hash and first-pair status)

### Entry 4 — Part II challengers II.1–II.8

(updated as each handoff is accepted)

### Entry 5 — integration verification

(updated with full-suite run, bounded integrated run, cleanup and final commit)
