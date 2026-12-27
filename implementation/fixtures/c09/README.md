# C09 shared fixtures

Synthetic temp-SQLite contract fixtures for assignment C09
(`c09-final-completion-grading-1`). None are real evidence.

- `c09_completion_grade_contract_fixture.json` — copy of the canonical
  state/reason/consumer contract (`contract/c09-final-completion-grading-contract.json`).
- `c09_audit_repro_and_timeline_fixture.json` — exact generated outputs for
  the audit reproduction: p1 played/p2 unknown partial archive at Dec 2 12,
  p2 played Dec 3 10 without completion update -> Dec 3 12 blocked
  `verified_final_missing_player_status` (no saved grade, no evaluation
  played game); and after verified completion applied -> all consumers
  agree on 12.0; and appearance revision Dec 4 10 without completion update
  -> `coverage_appearance_revision_mismatch` pending, prior 12.0 only in
  audit history.
- `c09_edge_cases_fixture.json` — exact generated summaries for legacy
  absence (valid appearance-only path), failed later re-fetch with earlier
  still-valid verified result (`complete_failed_refetch_fallback`), explicit
  stale completion, unknown/incomplete coverage, and rescheduled verified
  game ID canonical identity.
- `c09_c05_asof_handshake.json` — shared time/as-of handshake for C05/C04
  consumers.

Regeneration script: `c09_fixture_probe.py` (run with the track source on
`PYTHONPATH` and the pinned venv; it only uses synthetic temp DBs and writes
these unique C09 shared paths). The checked-in JSON is the durable
reproducible record.
