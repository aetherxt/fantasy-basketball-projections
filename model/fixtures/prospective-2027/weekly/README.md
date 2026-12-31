# Weekly matchup and lineup fixture (Part II.6)

Synthetic contract fixture; **not real evidence**. See
`implementation/part-2-task-6-joint-weekly-*.md` and
`implementation/prospective-2027/part-2-task-6/handoff.md`.

Files:
- `weekly-fixture.json`: 4 teams (teamA/teamB = audit matchup,
  teamC/teamD = deterministic tie matchup), 45 players, week-9 verified
  schedule with a verified correction moved in (`gIn`), moved out
  (`gCorr`) and an unverified assignment (`gUnv`), complete-line
  supports, verified finals and one settled slot per side.
- `schedule.json`: the fixture's verified schedule (same object as
  `weekly-fixture.json.schedule`); validates through
  `model.weekly.schedule_fixture`.
- `decision-log.json`: Lock-In decision records validated through
  `model.weekly.decisions_fixture` (strict beats, ties that do not
  beat, one-game week, schedule-corrected game set).
- `rotation-stub.json`: identity/independent II.5-shaped feasible-team
  stub; replaced by `model/fixtures/prospective-2027/rotation/` when
  that fixture covers these player-games.
- `expected.json`: hand-audited expectations.
- `SHA256SUMS`: file hashes.

Rebuild: `PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python implementation/prospective-2027/part-2-task-6/build_fixture.py`.
