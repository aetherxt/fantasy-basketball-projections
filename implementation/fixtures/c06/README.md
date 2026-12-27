# C06 shared fixtures — historical replay response ordering/authority

Synthetic temp-SQLite contract fixtures for assignment C06
(`c06-replay-result-ordering-1`). None are real evidence; no real decisions,
results, model activation or scoring/default changes are produced.

- `c06_replay_response_order_fixture.json` — deterministic contract fixture
  (wall-clock execution stamps normalized) covering:
  - `earlierPersistedReplayAfterCurrent` — audit reproduction: persist D12
    historical replay after D13 current grade; immediate response is
    `resultOrder: 0`, `supersededByLaterResult: true`,
    `authoritativeCurrent: false`, `authoritativeAsOf: true`, matching dedup
    retry and list; 25-point grade remains current; two stored rows.
  - `middleHistoricalInsertThreeGrades` — D12/D14 stored, then persist D13:
    immediate `resultOrder: 1`, `supersededByLaterResult: true`,
    `authoritativeCurrent: false`, `authoritativeAsOf: true`, canonical list
    `[D12, D13, D14]` orders `[0, 1, 2]`; D14 current.
  - `sameCutoffDistinctEvidenceRevision` — same cutoff with new evidence
    revision appends revision 2, sorts after revision 1, becomes current;
    list and as-of agree.
  - `dnpCorrectionAndReadOnlyReplay` — DNP correction stays current excluded
    nonappearance with no fabricated zero; default D12 historical replay is
    read-only (`persisted: false`, `resultOrder: null`,
    `storedResultPresent: false`, `supersededByLaterResult: true`,
    `authoritativeCurrent: false`); persisted D12 replay has actual order 0,
    superseded/not-current immediately; equivalent UTC offset dedups.
  - `concurrentDistinctHistoricalInserts` — concurrent D12/D13 historical
    persists converge to canonical list `[D12, D13, D14]`; immediate order of
    each concurrent insert is subject only to the other later commit.
  - `cliImmediatePersistedReplay` — actual CLI JSON immediate `finalize
    --persist-replay` response and repeat/list; no lock-in HTTP route exposed.
- `c06_fixture_probe.py` — synthetic generator/probe. Run with the C06 track
  source on `PYTHONPATH` and the pinned venv:

  ```sh
  cd fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-c06-20261223-180348
  OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 \
    PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$PWD \
    ../../.venv/bin/python \
    ../fantasy-projections-goal-corrective-c-shared-20261223-180348/fixtures/c06/c06_fixture_probe.py
  ```

  It writes only this unique C06 fixture path from temporary DBs. Regenerating
  twice produces the same SHA-256.

## Consumer handoff

- **C04**: bind weekly events to stored results by `resultIdentity`; select
  current grade from canonical list `latestResult`/`authoritativeCurrent`,
  never a `supersededByLaterResult: true` historical replay; treat
  `authoritativeAsOf` as cutoff-relative and separate from global current
  authority. Preserve strict Lock-In `>`, Doubtful/Out zero, preferred
  bonuses and C09 grade eligibility.
- **C05**: C05 owns decision/evidence as-of resolution in `lock_in.py`;
  C06 owns persisted result ordering/authority response fields and edits only
  `_abort_result_transaction`, `_result_authoritative_as_of`,
  `_inserted_result_view`, `_result_dedup_response` (optional `history=`) and
  the `finalize` result persistence/response block. Reconcile by preserving
  C06's post-write canonical `_result_history` read inside the result
  transaction and using C05's `cutoff_iso` for identity/dedup/`authoritativeAsOf`.
  Never substitute `_latest_result` for a newly inserted historical row.
- **C09**: C09 completion/grading eligibility remains authoritative for
  pending/unavailable/stale/incomplete outcomes and DNP excluded
  nonappearance; C06 only reports canonical result row order/authority and
  preserves DNP/no-zero and strict tie semantics.

No lock-in HTTP route is exposed; CLI JSON is the public immediate response
path. No schema migration is required; existing B07 result columns/table are
retained. Real prospective decisions/results remain absent in main.
