# Corrective D integration checkpoint

The 50 assignments are staged in `fantasy_projections/subagent_work/fantasy-projections-track-merge-20261226-140000`. The main merge is pending because the combined tests found failures. The [patch inventory](merge-log-d-20261226-144500.json) records the selected patch and SHA-256 for each assignment, the staged file hashes, and exact reverse-apply checks. All 149 paths named by the selected patches exist and differ from the frozen baseline or are new. This inventory verifies file presence. Behavioral verification remains in progress.

## Integration changes

- Resumed the interrupted staging work and applied D05, D14, D20, D24, D35b and D37–D41. Used the verified D28 patch stamped `20261226-111055` in the inventory.
- Reconciled the remaining overlapping D31, D32, D32b, D34b, D15 and D36 patches. Historical archive observations retain content and partition chronology. Per-game coverage checks incorporate physical participation and game completeness. Raw rejected hunks and the preparation history remain available in the staging copy for review.
- Combined D15 evidence eligibility, D34b conflict and clearance rules, and D36 fresh Sleeper precedence. Preserved actual source observation times from D12 and made same-content schedule re-observations compatible with publication retries. Removed read-path schema initialization exposed by the merged schedule consumers.
- Updated targeted fixture data where newer box-consistency and chronology rules required realistic minutes, coherent shot totals or a simulated clock. Existing unresolved assertions remain visible.

## Verification

- All 234 top-level staged Python files parsed.
- Staged API/CLI suites for D09, D11, D14 and D41 ran with local loopback enabled. 37 tests ran, 36 passed and one skipped.
- D34b/D36 injury suites passed all 34 tests in a targeted run. A later combined D12 retry and D36 run passed all 18.
- SQLite migration rehearsal on a temporary backup of the main database passed twice. Integrity returned `ok`, no foreign-key violations were reported, and both runs retained 10 snapshots, 42,546 appearance rows and 3,224 team rows. The Sleeper injury snapshot table was empty. The model version was `quarter-role-closing-6`.
- The earlier combined D assignment run covered 548 tests and reported 63 failures, 33 errors and two skips. Thirteen errors in that run came from denied loopback sockets. The 37-test loopback run resolved that environment restriction for its covered suites. The later loopback-enabled assignment run completed 548 tests with 62 failures, 19 errors and one skip. It was started before the final D04a fixture adjustment. See [the failure tracebacks](artifacts/merge-d-20261226-144500/assignment-failures.txt).
- Main database SHA-256 still matches the baseline, and all 282 tracked main source files match their frozen hashes. No main migration, refresh or activation was performed.

Run the assignment suites from the staging root with the pinned project interpreter and package-qualified module names.

```bash
mapfile -t modules < <(printf '%s\n' fantasy_projections/test_d*.py | sed 's/\.py$//;s@/@.@g')
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
  PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. \
  ../../.venv/bin/python -m unittest -v "${modules[@]}"
```

## Remaining checks before main merge

- Resolve weekly grades and candidate identity together across D04a–c and D24. D04a now passes all six isolated metric tests using coherent fixture boxes and the canonical resolver seam. D04b/D04c metadata and D24 integration still require reconciliation. Preserve production evidence gates and update fixture provenance or data where it no longer satisfies the combined contract.
- Reconcile D06 metadata identity and D10b lead-release evidence with the stricter fit/ledger checks. Verify actual retained donor binding across D23 instead of allowing fixture flags to stand in for source authority.
- Resolve D25b boundary availability and D03 history membership parity. Check exact reasons and the effective availability instant before grading or reusing a boundary. Rerun D26 provenance with a controlled wall clock and check actual observation separately from the forecast cutoff.
- Rerun D33–D35b with realistic full-game controls, while preserving truncated-data, conflict and attribution cases. Check whether each remaining error belongs to the shared source contract or an invalid integration fixture.
- Run the full suite on the final combined staging copy and verify main CLI/API behavior against a restored database before copying source or migrating the main database. Keep the frozen baseline, assignment tracks and implementation plan available until the merge passes.
