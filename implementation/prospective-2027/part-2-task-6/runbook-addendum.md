## Part II.6 joint weekly and matchup draws (experimental, inactive)

No production command, API route, default forecast, Lock-In odds, weekly path,
schema or migration changed. The experimental adapter and diagnostics are
reproduced from the repository root with the pinned interpreter:

```bash
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python -m unittest model.test_challenger_joint_weekly
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python implementation/prospective-2027/part-2-task-6/build_fixture.py
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python implementation/prospective-2027/part-2-task-6/run_diagnostic.py
```

Inputs are read-only: Task 2 `data/eval/20261230/online-role-updates/`
(retained `hmm_current` R7 draws, verified outcomes), main
`data/player-projections.sqlite3` (snapshot `people` mapping only, read-only),
and Sleeper refresh capture
`data/eval/20261229/dec16-29/refresh-runs/20261229T070133610379Z/sources/`.
II.5 fixture: `model/fixtures/prospective-2027/rotation/` (pinned by
`manifest.json` SHA-256 `7373bc82dfa86a20d25bbdc4bc7ea28ef883b87be41a8b36f1d191d3173f1d62`).
Weekly fixture: `model/fixtures/prospective-2027/weekly/` (synthetic).
Evidence: `implementation/prospective-2027/part-2-task-6/`. All evidence is
`retrospective_diagnostic`/`fixture`; `activationAllowed=false`; real
locked-choice grading remains deferred. Report:
`implementation/part-2-task-6-joint-weekly-20261230-213004.md`.
Independent review: `implementation/prospective-2027/coordinator/review-ii5-ii8.md`
§3 (PASS WITH FINDINGS, minor only); reviewer corrections applied 2026-12-31
(report §8; no metric/cohort/gate change; no release).
