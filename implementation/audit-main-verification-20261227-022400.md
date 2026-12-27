# Engineering verification on promoted main

The saved-data API smoke test returned HTTP 200 for health, roster projections, player projections with a Lock-In threshold, and player history. The roster and player forecasts used the same saved revision. The read-only SQLite quick check returned `ok` with ten saved snapshots. No refresh, candidate comparison or activation was performed. [Saved API smoke](artifacts/main-verification-20261227-022400/saved-http.log) · [Promotion and rollback report](merge-20261226-163115.md)

All 37 targeted D09, D11, D14 and D41 tests passed with local loopback enabled. They cover read-only behavior, Sleeper season discovery, OpenAPI validation over restored saved data, and refresh request validation against test fixtures. [API test log](artifacts/main-verification-20261227-022400/api-contract.log)

## Broad promotion regression run

The 50 D suites ran 549 tests on main with loopback enabled. The runner reported 44 failures, 15 errors and one skip. All 59 failing test or subtest identifiers also appear in the earlier broad staging trace. Another 22 staging failure identifiers were absent from the main failure report. This comparison matches identifiers, including subtest parameters. It does not establish identical causes or close individual findings. [Full main run](artifacts/main-verification-20261227-022400/d-suite.log) · [Earlier staging trace](artifacts/merge-d-20261226-144500/assignment-failures.txt)

| Failure area | Tests or subtests reporting failures |
| --- | ---: |
| Ensemble metadata, lead-release evidence and composed donor binding (D06, D10b, D23) | 27 |
| Weekly release and candidate identity (D04b–c) | 8 |
| Historical boundary, scoring provenance and snapshot cutoff (D25b, D26, D16) | 10 |
| Raw/archive box validation, discipline and corrections (D33, D34, D35, D35b) | 14 |

Use these groups to choose the smallest shared reproductions. Review expected contract behavior and fixture inputs before assigning a fix. The D16 cutoff error persists in the full run. D31b is a separate manual reproduction outside these counts.

Run the D suites from the main project root using a runner that permits local loopback sockets.

```bash
mkdir -p -m 700 /tmp/opencode
mapfile -t modules < <(printf '%s\n' fantasy_projections/test_d*.py | sed 's/\.py$//;s@/@.@g')
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
  PYTHONDONTWRITEBYTECODE=1 fantasy_projections/.venv/bin/python -m unittest -v "${modules[@]}"
```

## Confirmed archive defects

Both D31b findings reproduce on main. The single-game control retained ten starters. In the two-game fixture, the same teams contribute five starters per game and combined preparation withheld all 20. The as-of schedule reader correctly returned scheduled status 1 at the earlier cutoff. The archive coverage writer nevertheless recorded the game as a verified final and stamped it at the earlier cutoff using the later final observation. The archive importer should validate starters per game and resolve schedule evidence at the import cutoff. [Reproduction script](artifacts/main-verification-20261227-022400/reproduce-d31b.py) · [Output](artifacts/main-verification-20261227-022400/d31b.log)

Run the reproduction from the project root.

```bash
PYTHONPATH=. OPENBLAS_NUM_THREADS=2 fantasy_projections/.venv/bin/python \
  implementation/artifacts/main-verification-20261227-022400/reproduce-d31b.py
```

The archived D briefs preserve implementation context. [Open engineering work](../plan/tasks.md#open-debug-assignments) · [Promoted assignments](../plan/corrective-d-legacy.md)
