# Goal Corrective C06 — Return accurate current/superseded and sorted-order fields after historical replay persistence

- **Assignment:** C06 — Return accurate current/superseded and sorted-order fields after historical replay persistence (second post-merge corrective goal). Brief: `plan/corrective-second-followup/c06-replay-response-order.md`; audit: `implementation/audit-followup-corrective-goal-20261223-165153.md#c06`.
- **Report timestamp (UTC):** 2026-12-24T04:23:25Z (`20261224-042325`).
- **Track (writable source/tests/docs):** `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-c06-20261223-180348`.
- **Baseline (read-only):** `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-c-20261223-180348` (`runStamp=20261223-180348`).
- **Baseline hashes:** baseline DB SHA-256 `0b3f8b7a8205bc03312904da81fcfafc675606450a8d447ca5ff39330f621987`; main raw DB SHA-256 `a5f342656247c9b13bef61624edf07a6d06453a551af69b5c4ab7b5f8128418e`; plan SHA-256 `4be4d68565b7d3b95990f45347c1b4dd916f9d2cb600454d2fe325997d0c9ac8` (all unchanged after verification).
- **Shared handoff root (unique C06 paths only):** `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-goal-corrective-c-shared-20261223-180348` (`fixtures/c06/*`, `manifest/c06-*`).
- **Focused patch:** `implementation/goal-corrective-c06-patch-20261224-042325.diff` (5 files, 90,026 bytes, SHA-256 `c21baf66999984400a54f691cb55d7d356958aad67a145f0abe1bdb1a7b14366`), baseline-relative; `patch --dry-run -p1` applied cleanly to baseline and to the current C05 track (lock-in hunks applied with offset 1411, all others clean).
- **Status:** Implemented and verified in the isolated track against synthetic temp-SQLite fixtures and a private copy of the frozen baseline DB. No main/baseline/plan/shared-existing edit, no real-data refresh, no schema migration, no scoring/default/activation change. No model activation; released default unchanged; existing scoring/defaults/constraints preserved.

## 1. Scope and defect

`lock_in.finalize` built the response for a newly inserted result row from pre-insert `history` state and hard-coded `resultOrder = len(history)`, `supersededByLaterResult = False`, `authoritativeCurrent = True`. When a historical replay (`persist_replay=True`) was persisted with a cutoff earlier than an existing current grade, the first response mislabeled the superseded historical row as current and gave it the wrong sorted position; the subsequent dedup retry and `lock_in.list_decisions` already reported the canonical values. The stored grade itself was correct (the later grade remained current), making this an immediate API/CLI response correctness defect.

Scope implemented: derive inserted-row ordering and authority from the same canonical `_result_history`/sort semantics used by deduplication and list, inside the result transaction; identify the exact inserted row by decision ID plus unique record stamp and persisted identity/revision; preserve true execution time (`recordedAt == executedAt`, never derived from cutoff), evidence cutoff, result identity, historical replay/read-only default and idempotent semantics; report cutoff-relative `authoritativeAsOf` separately from global `authoritativeCurrent` on persisted finalize/dedup responses; rollback safely on post-insert failure and race/retry safely. No schema migration, no scoring/outcome selection change, no new HTTP route.

Preserved constraints: strict Lock-In `FPTS > scoreToBeat` ties lose, official Doubtful/Out zero, Sleeper/preferred bonuses, refresh-on-request, pruning off by default, raw play-by-play temporary-only, no auto-fit, all candidates inactive, existing grade results/schema retained.

## 2. Reproduction before/after

Probe script `/tmp/opencode/c06/repro.py` (synthetic temp DB from `test_b07` helpers; saved 20-point appearance known Dec 12 06:00, corrected 25-point known Dec 13 06:00; finalize Dec 13 12:00 current, then finalize Dec 12 12:00 with `persist_replay=True`, then repeat; baseline vs track source).

**Before (baseline):**

```json
CURRENT: historicalReplay=false, persisted=true, appended=true, resultOrder=0,
  supersededByLaterResult=false, authoritativeCurrent=true, resultMode=current,
  gradeStatus=graded, beat=true; fpts=25.0
HIST_IMMEDIATE: historicalReplay=true, persisted=true, appended=true, resultOrder=1,
  supersededByLaterResult=false, authoritativeCurrent=true, resultMode=historical_replay,
  gradeStatus=graded, beat=false; fpts=20.0
HIST_RETRY: historicalReplay=true, persisted=true, appended=false, resultOrder=0,
  supersededByLaterResult=true, authoritativeCurrent=false, resultMode=historical_replay;
  fpts=20.0 (same identity/recordedAt as immediate)
LIST: [{fpts:20, resultOrder:0, superseded:true, current:false, authoritativeAsOf:false},
       {fpts:25, resultOrder:1, superseded:false, current:true, authoritativeAsOf:true}]
LATEST: fpts=25.0 authoritativeCurrent=true; ROWS: 2
```

Matches audit: immediate historical response claimed `authoritativeCurrent=True`, `supersededByLaterResult=False`, `resultOrder=1`; retry/list correctly said false/true/order 0; latest stored grade remained 25; two rows.

**After (C06 track):**

```json
CURRENT: historicalReplay=false, persisted=true, appended=true, resultOrder=0,
  supersededByLaterResult=false, authoritativeCurrent=true, authoritativeAsOf=true,
  resultMode=current, gradeStatus=graded, beat=true; fpts=25.0
HIST_IMMEDIATE: historicalReplay=true, persisted=true, appended=true, resultOrder=0,
  supersededByLaterResult=true, authoritativeCurrent=false, authoritativeAsOf=true,
  resultMode=historical_replay, recordedTimeSemantics=execution_time,
  recordedAt==executedAt (actual wall clock, not cutoff), gradeStatus=graded,
  beat=false; fpts=20.0
HIST_RETRY: appended=false, changed=false, persisted=true, historicalReplay=true,
  resultOrder=0, supersededByLaterResult=true, authoritativeCurrent=false,
  authoritativeAsOf=true; same resultIdentity, fpts=20.0, recordedAt as immediate
LIST (unchanged canonical): [{fpts:20, resultOrder:0, superseded:true, current:false,
  authoritativeAsOf:false}, {fpts:25, resultOrder:1, superseded:false, current:true,
  authoritativeAsOf:true}]
LATEST: fpts=25.0 authoritativeCurrent=true; ROWS: 2
```

The immediate persisted response now matches dedup retry and list on identity, score, record stamp, order and authority (only `appended`/`changed` differ), and 25 remains current.

## 3. Implementation

### Changed source/tests/docs (baseline-relative patch scope, 5 files)

| File | Track SHA-256 / bytes | Change |
| --- | --- | --- |
| `fantasy_projections/lock_in.py` | `fdf41f63b850f39fb6058d420d91f96b24ff28a2a1303aff1503efd5d5ea4195` / 282,559 | Added `_abort_result_transaction`, `_result_authoritative_as_of`, `_inserted_result_view`; updated `_result_dedup_response` (optional `history=`, adds cutoff-relative `authoritativeAsOf`); rewrote `finalize` result persistence/response block to compute canonical post-write history inside the transaction, locate exact inserted row by `recordedAt` + `resultIdentity` + `resultRevision`, derive order/authority from `_result_history`, and rollback on any failure; dedup/read-only branches now close transactions before return. Existing `_result_history`/`_result_sort_key`, `list_decisions` (`authoritativeCurrent` global + `authoritativeAsOf` cutoff-filtered), `grade_as_of` (`resultOrder: null`, read-only authority) semantics retained and reused. |
| `fantasy_projections/test_b07_finalization_idempotence.py` | `3279dc15f9be2965db78bef752d6062072d89eb6196eac86a4f995acc1fee1e7` / 85,197 | Extended B07 fixture assertions: immediate current insert metadata (`order=0`, current true, superseded false, `authoritativeAsOf=true`), persisted earlier replay immediate `order=0`/superseded true/current false/`authoritativeAsOf=true`, same on dedup retry and listed results, 25 stays current, two rows, CLI immediate JSON assertions, concurrent replay metadata assertions. |
| `fantasy_projections/test_c06_replay_response_order.py` | `42d557ff488fc014fa7727acae21f98f25fd5547909e895972c757f7b6cc8f31` / 48,502 | New 7-test C06 suite: audit earlier replay immediate/dedup/list/as-of; middle historical insert D13 between D12/D14 (`resultOrder=1`, superseded true, current false); same-cutoff distinct evidence revision + equivalent UTC cutoff; DNP correction + read-only default replay (no invented order) + persisted earlier replay; transaction rollback normal and savepoint; concurrent distinct historical inserts and retries; CLI JSON immediate persisted replay. |
| `README.md` | `20755121575e7b73879d7d2ef1c2ddf42e95c6ddcec94abc0b641d600850893b` / 74,787 | Documents canonical stored-result ordering `(finalizationCutoff, resultRevision, recordedAt)`, immediate/dedup/read-only authority fields and `authoritativeAsOf` separation. |
| `usage.md` | `979c47555baa8150d092b37d5c546683da7b1148dd29a4957e04d6fc9d083d13` / 41,414 | Documents persisted historical replay immediate fields, read-only default (`persisted=false`, `resultOrder=null`, `storedResultPresent=false`) and canonical ordering for `lock-in finalize`/`list`. |

### Schema / migration / API

- **Schema/migration:** none. Existing B07 append-only `lock_in_decision_results` table and columns (`finalization_cutoff`, `result_identity`, `result_mode`, `cutoff_source`, `result_revision`) remain unchanged; `lock_in_migrations.migrate` twice on a private restored baseline copy was idempotent (`resultSchemaVersion=1`).
- **API:** no Lock-In HTTP route is registered by `fantasy_projections.__main__` (`GET /api/v1/...` has evaluation/scorecard/schedule/closing/projections/history/refresh only). No `openapi.json` change. CLI `lock-in finalize`/`list` JSON outputs are the exposed response path and were verified immediately (not only via subsequent list).
- **Public behavior change:** immediate persisted `finalize` responses now carry canonical post-write `resultOrder`, `supersededByLaterResult`, `authoritativeCurrent`, plus additive cutoff-relative `authoritativeAsOf`; default read-only historical replay keeps `resultOrder: null`, `storedResultPresent: false`, `persisted: false`, `supersededByLaterResult: true`, `authoritativeCurrent: false` and invents no stored row/order. Same-cutoff distinct evidence revision appends the next `resultRevision`, sorts after the earlier revision and is current.

### C05 reconciliation notes

C05 owns effective as-of decision/evidence resolution (`_fetch_decision*`, `_decision_with_evidence`, `_compute_finalization` evidence selection, `list_decisions`/`grade_as_of` cutoff selection, result dedup identity inputs). C06's source slice is confined to:

- `_abort_result_transaction`
- `_result_authoritative_as_of`
- `_inserted_result_view`
- `_result_dedup_response` (`history=None` optional for reconciliation compatibility)
- `finalize` result persistence/response block (post-write `_result_history` lookup inside the transaction; transaction close/rollback structure)

C06 does not touch `_fetch_decision`, `_fetch_decision_evidence`, `_decision_with_evidence`, `_compute_finalization`, `list_decisions`, `grade_as_of`, `lock_in_migrations.py`, C03 verification helpers or scoring/outcome resolution. When merging with C05, preserve C05's cutoff-aware decision/evidence selection and use its `cutoff_iso` for identity/dedup and `authoritativeAsOf`; keep C06's post-write canonical `_result_history` lookup inside the result transaction and never substitute `_latest_result` for a newly inserted historical row. C05 as-of evidence changes payload/result identity only; ordering continues to come from `_result_history`. The C06 patch's dry-run application to the current C05 track applied cleanly (lock-in hunks at offset 1411).

## 4. Tests and verification

Pinned interpreter: `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python` (Python 3.14.10); threads env=2 (`OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2`); `PYTHONDONTWRITEBYTECODE=1`; scratch under `/tmp/opencode/c06*`; all write probes temporary DBs or private baseline copy (deleted after probe).

- **py_compile:** `py_compile` of `lock_in.py`, `test_b07_finalization_idempotence.py`, `test_c06_replay_response_order.py`, and shared `c06_fixture_probe.py` → `PY_COMPILE_OK` (exit 0).
- **Focused C06 + B07 verbose:** `python -m unittest fantasy_projections.test_b07_finalization_idempotence fantasy_projections.test_c06_replay_response_order -v` → **Ran 17 tests in 5.093s — OK** (includes all new C06 cases).
- **Targeted related suite:** `python -m unittest fantasy_projections.test_b07_finalization_idempotence fantasy_projections.test_c06_replay_response_order fantasy_projections.test_finalization_asof fantasy_projections.test_lock_in_evidence fantasy_projections.test_prospective_sample -q` → **Ran 69 tests in 10.943s — OK**.
- **Full suite (pinned venv, final code):**
  ```sh
  FANTASY_PROJECTIONS_BASELINE_DB=<baseline DB> \
    OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
    PYTHONDONTWRITEBYTECODE=1 TMPDIR=/tmp/opencode/c06-tmp PYTHONPATH=$PWD \
    /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python \
    -m unittest $(ls fantasy_projections/test_*.py | sed 's#/#.#g; s#\.py$##')
  ```
  Result: **Ran 1166 tests in 389.860s — OK (skipped=5)** (`EXIT:0`; 0 failures/errors). Skips are pre-existing optional/retained-fixture skips. (Track `implementation/fixtures` permission-only `chmod -R u+w` was applied for the known a06a read-only fixture temp-copy test issue, no content/hash change.)
- **Restored baseline DB probe (private copy `/tmp/opencode/c06-restored.sqlite3`, deleted after):**
  - copy SHA before/after read-only probe `0b3f8b7a...` unchanged; `lock_in_decisions/results/evidence/evidence_records/result_audit` counts all 0; `list_decisions(league="1411448359499075584")` returns 0 decisions with explicit insufficient prospective sample blockers; `result_audit` 0 rows; `PRAGMA integrity_check=ok`, `foreign_key_check=[]`.
  - `lock_in_migrations.migrate` twice: idempotent (`migrationIdempotent=true`, `resultSchemaVersion=1`), counts remain 0, integrity `ok`, FK `[]`.
- **Baseline/main DB integrity:** baseline DB SHA remains `0b3f8b7a8205bc03312904da81fcfafc675606450a8d447ca5ff39330f621987`; main DB remains `a5f342656247c9b13bef61624edf07a6d06453a551af69b5c4ab7b5f8128418e`; plan SHA `4be4d685...` unchanged.
- **Fixture probe determinism:** `c06_fixture_probe.py` run twice on temp DBs produced identical fixture SHA-256 `09d0dbde30dd9e0adecb60eabfafc75cddd37eac8cf64a4fef889f7926f4e1f3`.
- **Patch check:** `patch --dry-run -p1` against baseline applied all 5 files cleanly (`PATCH_DRYRUN_BASELINE_OK`); same dry-run against a temp copy of the current C05 track applied cleanly (`PATCH_DRYRUN_C05_TRACK_OK`, lock-in hunks offset 1411).

## 5. Shared fixtures and manifest

Unique C06 shared paths only (synthetic contract fixtures, not real evidence):

| Shared path | SHA-256 | Size |
| --- | --- | --- |
| `fixtures/c06/README.md` | `f766488c6163134305014e1fbcd0ec4e71089d9c85c2137c20cc8506eab47ff0` | 4,103 |
| `fixtures/c06/c06_fixture_probe.py` | `da1fdb3f1e0511c2e5641e7b20e9ef49794ec1e43fbd62a9104ee5c3e4e9c7e2` | 28,930 |
| `fixtures/c06/c06_replay_response_order_fixture.json` | `09d0dbde30dd9e0adecb60eabfafc75cddd37eac8cf64a4fef889f7926f4e1f3` | 47,289 |
| `manifest/c06-replay-response-order-manifest-20261224-041238.json` | `a607782dccbba3b544804cb85a24443e51c3a06607ef432f22ddb69345de031a` | — |
| `manifest/c06-replay-response-order-manifest-20261224-041238.json.sha256` | `1e47b0d2f7ae9fbc8dcc33eac288ef8dda43495bdc22a36f4535cd63d3fbc6bc` | — |

Fixture contract `c06-replay-result-ordering-1` includes deterministic normalized scenarios: `earlierPersistedReplayAfterCurrent` (audit repro), `middleHistoricalInsertThreeGrades` (D12/D13/D14 middle insert order 1/superseded/not current), `sameCutoffDistinctEvidenceRevision`, `dnpCorrectionAndReadOnlyReplay` (DNP excluded/no zero, read-only default no invented order, persisted earlier replay + equivalent UTC offset), `concurrentDistinctHistoricalInserts`, and `cliImmediatePersistedReplay` (actual CLI JSON). Manifest lists file hashes, baseline identity, consumers `C04/C05/C09`, synthetic-only classification and limitations.

## 6. Consumer handoff and limits

- **C04:** consume canonical stored result rows from `list_decisions` (`results`, `latestResult`) and persisted `finalize` responses; bind weekly events to stored results by `resultIdentity`; treat `authoritativeCurrent`/canonical latest result as current grade and never treat a `supersededByLaterResult=true` historical replay as current; `authoritativeAsOf` is cutoff-relative and separate from global current authority. Preserve strict `>`, Doubtful/Out zero, bonuses and C09 grade eligibility.
- **C05:** take C06's result helpers + `finalize` persistence/response block per `consumerHandoff.C05`/§3; preserve C05's as-of decision/evidence resolver and use the shared `cutoff_iso`; keep post-write history lookup inside the result transaction. `_result_dedup_response` accepts optional `history` for safe reconciliation. C05 owns evidence resolution; C06 owns output ordering fields.
- **C09:** C09 completion/grading eligibility remains authoritative for pending/unavailable/stale/incomplete outcomes and verified DNP excluded nonappearance; C06 only reports canonical row position/authority and preserves DNP/no-zero and strict tie rules. Fixture `dnpCorrectionAndReadOnlyReplay` covers this handshake.
- **Limitations/blockers:** all fixtures are synthetic temp-SQLite only; no genuine real Lock-In decisions/results exist in main (baseline tables all 0 rows), so real prospective evidence/gates remain absent and no activation/comparison claim is made. No Lock-In HTTP route exists (CLI JSON only). Wall-clock `recordedAt`/`executedAt` are normalized in fixture JSON and verified equal to actual execution time in tests. C03 independent verification and C05 as-of changes are in separate tracks and need normal integration reconciliation; C06 did not fabricate records or alter scoring/defaults/migrations. Temp copies `/tmp/opencode/c06-restored.sqlite3` and scratch verified/cleaned after use.
