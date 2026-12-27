# D28 — Publish compound schedule imports atomically

**Assignment:** D28 (corrective goal D; [dispatch brief](goal-corrective-d-dispatch-brief-20261225-181422.md), roadmap [`plan/next-model-improvements.md`](../plan/next-model-improvements.md) lines 182–186).
**Status:** implementation complete in isolated track; no main source/plan/DB edits; no candidate activation.
**Baseline:** run stamp `20261225-181422`; `fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-d-20261225-181422`; source tree SHA-256 `06697e766a6374be93e3655c5ffb99e4ddad8584ca7fd5cb6f9cc7c8a43f36dd`; plan SHA-256 `6cc08c85175fe881e3dec80a80f9b50f1386d06a0ad0868242137db95885d178`.
**Track:** `fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-d28-20261225-181422`.
**Focused patch:** `implementation/goal-corrective-d28-patch-20261226-111055.diff` (SHA-256 `1c22ae2c46a70b57a1eba8ab78c9ca15833a70731518d877eefc1968c3be96d9`; 2 changed files: 1 modified source file + 1 new test module). The pre-existing unverified patch `implementation/goal-corrective-d28-patch-20261226-030741.diff` (SHA-256 `a9cbfdc12cdcdab7444555d1fe163284b0af963f216915da039c29003bfea6b9`, 37,629 bytes) from the cancelled session is superseded by this fresh verified patch and was left untouched.
**Midway report:** `implementation/goal-corrective-d28-midway-20261226-031940.md` (from the cancelled session; resume record only).

## 1. Scope and defect fixed

**Observed before (baseline).** `schedule.import_contract_schedule` validated and wrote the league boundary revision first (`import_boundaries` committed its own transaction), then normalized/stored the NBA schedule revision. When the game payload was invalid (or the schedule ID conflicted), the call rejected the game/schedule but the boundary revision and its `matchup_week_boundaries` rows had already been committed. Reopening the DB showed a new verified boundary active while no new schedule revision was installed. Individual store calls also called `db.commit()` unconditionally, so a compound import could not span them atomically.

**Expected/after.** Both payload halves are validated before any row is written; both stores run inside one savepoint using the existing transaction helpers (`import_integrity.unit_savepoint`/`commit_own_transaction` and `revision_store.deferred_commit`). A rejected import — malformed boundary, invalid game, conflicting schedule ID, or a failure between the two stores — rolls back the entire compound import. Accepted prior revision pointers, boundaries, payload rows and evidence stay intact. Standalone library calls still commit their own writes; calls supplied an enclosing transaction/savepoint or a commit-suppressing proxy join that transaction.

**Reproduction probe** (synthetic contract-only fixture, temporary DB; run from the baseline root, then the track root after the fix):

```python
# /tmp/opencode/d28-verify/probe.py (synthetic contract-only probe)
import json, sqlite3, sys
from fantasy_projections import schedule

path = sys.argv[1]
db = sqlite3.connect(path, timeout=60)
fixture = {
    "scheduleVersion": "d28-probe-r1",
    "knownFrom": "2026-12-01T12:00:00Z", "season": "2026",
    "leagueId": "1", "source": "contract_fixture",
    "boundarySource": "sleeper_matchup_calendar",
    "boundaries": [{"week": 8, "startAt": "2026-12-07T00:00:00Z",
                    "endAt": "2026-12-14T00:00:00Z", "verified": True,
                    "leagueId": "1", "season": "2026"}],
    "games": [{"date": "2026-12-10", "week": 8,
               "tipoff": "2026-12-10T23:00:00Z", "home": "MIA", "away": "CHI"}],
}
try:
    schedule.import_contract_schedule(db, fixture, league="1")
except Exception as error:
    print("REJECTED", type(error).__name__, str(error))
finally:
    db.close()
reopened = sqlite3.connect(path, timeout=60)
reopened.row_factory = sqlite3.Row
try:
    boundary = schedule.boundary_revision_for_cutoff(
        reopened, league="1", season="2026", cutoff="2026-12-02T00:00:00Z")
    latest = schedule.latest_schedule_revision(reopened, season="2026")
    counts = tuple(reopened.execute(sql).fetchone()[0] for sql in (
        "SELECT COUNT(*) FROM schedule_revisions",
        "SELECT COUNT(*) FROM matchup_week_boundaries"))
    print("counts", counts)
    print("boundary", None if boundary is None else {
        "revisionId": boundary["revisionId"], "verified": boundary["verified"],
        "weeks": [row["week"] for row in boundary["boundaries"]]})
    print("latestSchedule", None if latest is None else latest["revisionId"])
    state = schedule.schedule_state(reopened, league="1", season="2026")
    print("state", json.dumps({"scheduleVersion": state.get("scheduleVersion"),
                               "boundaryRevisionId": state.get("boundaryRevisionId")},
                              sort_keys=True))
finally:
    reopened.close()
```

Command:

```bash
cd <baseline-or-track-root>
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. \
/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python \
/tmp/opencode/d28-verify/probe.py /tmp/opencode/d28-verify/baseline.db
```

Before (baseline):

```text
REJECTED ValueError game 0 lacks gameId
counts (1, 1)
boundary {'revisionId': 'bnd-2026-7a3da3ee0edba59f', 'verified': True, 'weeks': [8]}
latestSchedule None
state {"boundaryRevisionId": "bnd-2026-7a3da3ee0edba59f", "scheduleVersion": null}
```

After (track):

```text
REJECTED ValueError game 0 lacks gameId
counts (0, 0)
boundary None
latestSchedule None
state {"boundaryRevisionId": null, "scheduleVersion": null}
```

**Implemented.** In `schedule.py`: added `_owns_transaction` and `_atomic_schedule_write` (transaction-ownership context manager using `import_integrity.unit_savepoint`/`commit_own_transaction`, and `db.execute("BEGIN")` only for a proxy supplied without an active transaction so the owner retains commit/rollback); wrapped the revision insert in `store_schedule_revision` and the revision+boundary-row insert in `_store_boundary_revision`; reworked `import_contract_schedule` to validate payload shapes, season, boundaries and games before writing, migrate idempotently, then store both halves in one `_atomic_schedule_write` savepoint via a `revision_store.deferred_commit` view, populating the schedule payload's `boundariesRevisionId` from the boundary revision created in the same transaction.

## 2. Changed files

| Path | Change |
| --- | --- |
| `fantasy_projections/schedule.py` | Add `_owns_transaction`/`_atomic_schedule_write`; wrap standalone store inserts in atomic savepoints that join enclosing transactions; validate contract-fixture boundary/game inputs before writing; run boundary + schedule stores in one savepoint in `import_contract_schedule` with deferred-commit proxy. |
| `fantasy_projections/test_d28_atomic_schedule_import.py` | New focused regression suite (10 tests) covering the assignment checklist plus library-call transaction semantics, refresh-style and actual `service.refresh` integration, historical lookup and CLI integration. |

## 3. Implementation contract

- **Public entry points unchanged:** `import_contract_schedule(db, data, *, league=None, known_from=None, source="contract_fixture")` keeps its return shape (`scheduleVersion`, `knownFrom`, `season`, `source`, `games`, `boundaries`, `boundaryRevisionId`), explicit `scheduleVersion`/`knownFrom` preservation, boundary/game normalization, aliases (`gameIdAliases`, `identityAliases`, `gameIdReplacements`) and source/verification rules.
- **Validation before writes:** fixture object/list shapes for `boundaries` and `games` are checked (`ValueError` messages `schedule fixture boundaries must be a list`, `schedule fixture games must be a list`); season inference safely skips non-dict entries; boundaries are validated with the same `normalize_boundaries` call/settings as `import_boundaries` (including verified-source rejection, overlap and timezone checks); games are validated by `normalize_schedule_games`; `knownFrom` is still required. No rows are written when either payload fails validation.
- **Atomicity helpers:** `_atomic_schedule_write(db, name)` sets `owns_transaction = isinstance(db, sqlite3.Connection) and not db.in_transaction`. A plain standalone connection gets a nested `unit_savepoint` (outermost `RELEASE` publishes; `commit_own_transaction` is called on success); an already-open transaction/savepoint or a `revision_store.deferred_commit` proxy joins it without committing; a deferred-commit proxy supplied alone starts `BEGIN` so releasing its savepoint does not publish and the caller owns commit/rollback; exceptions roll back the savepoint (and the started transaction when owned by the helper) and re-raise. No new schema, migration, version bump or API field was added; existing `schedule_revisions`, `matchup_week_boundaries` and their `schedule.migrate(db)` idempotent DDL are reused (migration is invoked idempotently at import start).
- **Revision/ID and timestamp compatibility:** explicit schedule `revision_id` (`scheduleVersion`) behavior and content-derived IDs are unchanged; boundary IDs/dedupe and canonical UTC `knownFrom`/cutoff selection semantics are unchanged; no storage of new timestamp fields. This leaves D25a content/observation identity, D03 boundary availability and D25b snapshot eligibility contracts to their owning assignments (see §6).
- **Prior state:** rejected imports remove only rows inserted by the failed call; pre-existing revisions, boundaries, dedupe matches and snapshot pointers remain intact and resolvable at their original cutoffs.

## 4. Verification commands and results

All commands run from the track root with the pinned Python and environment prefix shown in the brief (synthetic fixtures only):

```bash
PY=/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. $PY -m py_compile \
  fantasy_projections/schedule.py fantasy_projections/test_d28_atomic_schedule_import.py
```

- `py_compile`: **PASS** (`PY_COMPILE_OK`).

```bash
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. $PY -m unittest \
  fantasy_projections.test_d28_atomic_schedule_import -v
```

- New D28 suite: **10 tests, OK** (0.423 s). Also run from the patched fresh baseline copy: **10 tests, OK** (0.437 s).

```bash
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. $PY -m unittest \
  fantasy_projections.test_import_integrity \
  fantasy_projections.test_projections.ScheduleAndGradingTest \
  fantasy_projections.test_projections.WeeklyPlayerOutputsTest.test_task6_fixtures_contract_and_validation \
  fantasy_projections.test_form.Task6ServiceHistoryTest \
  fantasy_projections.test_form.ClosingBackfillTest.test_player_history_uses_snapshot_boundary_revision_from_stored_calendar \
  fantasy_projections.test_form.ClosingBackfillTest.test_refresh_week_window_uses_ordered_boundary_calendar_with_provisional_fallback
```

- Closest existing modules/tests: **36 tests, OK (1 skipped)** (1.056 s). Skip is the pre-existing frozen-baseline-DB test (`frozen baseline database not present` in the isolated track). Includes transaction/savepoint helper tests, schedule resolver/fixture/grading tests, and Task 6 boundary/week-window tests.

```bash
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. $PY -m unittest \
  fantasy_projections.test_projections.PlayerScheduleCountsTest -v
```

- Player schedule counts module: **7 tests, OK** (0.882 s). One existing HTTP integration test needed the sandbox escalation (temporary localhost `127.0.0.1` bind); the earlier sandbox-only failure was `PermissionError` on socket creation, not a test assertion.

Patch verification on a fresh baseline copy:

```bash
cp -a <baseline> /tmp/opencode/d28-applycheck/fresh
cd /tmp/opencode/d28-applycheck/fresh && git apply --check <patch> \
  && git apply <patch> && diff -r /tmp/opencode/d28-applycheck/fresh <track>
```

- `git apply --check`: **PASS** (no output, exit 0); `git apply`: **PASS**; `diff -r` against track: **PASS** (identical).

## 5. Regression coverage

1. **Ordinary path + idempotent retry:** valid boundary + game fixture on a fresh raw connection (migration idempotent), explicit schedule/boundary IDs, cutoff before/at `knownFrom` selects neither/both halves, resolved week assignments verified, `schedule_fixture_for_snapshot` returns both halves, retry returns identical result with 2 revisions/2 boundary rows.
2. **Valid boundary + invalid NBA game:** game missing `gameId` rejects with `ValueError`, leaves 0 schedule revisions and 0 boundary rows after reopening; boundary/schedule lookup and state are empty.
3. **Malformed boundary cases:** missing timezone, unverified source claiming verified, overlapping weeks, non-list boundaries — each rejects before writes and leaves both tables empty after reopen.
4. **Conflicting existing schedule ID:** re-importing the same explicit `scheduleVersion` with different boundary/game payload raises, prior schedule and boundary selection/evidence remains, boundary starts and week assignment unchanged.
5. **Rejected update preserves prior selection/evidence:** prior accepted edition survives a malformed update; reopened historical lookup (`schedule_fixture_for_snapshot`, `resolve_game`) at the rejected update's `knownFrom` still returns the accepted schedule version, boundary revision, boundary start, verified week assignment and boundary provenance; cutoff before the first import returns `None`.
6. **Simulated failure between stores:** failure before and after `store_schedule_revision` (after the boundary store) rolls back the boundary and schedule rows completely; reopened DB has empty tables.
7. **Individual library calls:** `store_schedule_revision`/`import_boundaries` standalone commit their own rows; inside `import_integrity.unit_savepoint` on a plain connection or on a `deferred_commit` proxy they join and roll back with the enclosing transaction; releasing an enclosing proxy savepoint publishes both; a proxy supplied alone leaves the transaction open (`in_transaction=True`) and uncommitted to another connection until the owner commits/rolls back.
8. **Refresh-style transaction both-or-neither:** `SAVEPOINT a13a_refresh_build_*` + deferred-commit proxy: another connection sees neither half before release; rollback removes both; a rejected import inside the outer savepoint rolls back only its nested savepoint and the outer refresh can continue; release publishes both halves.
9. **Actual `service.refresh` + historical lookup integration (synthetic offline fixture):** rejected compound import with valid boundary leaves refresh snapshot `boundaryRevisionId=None` and fallback week source; valid compound import then refresh consumes both halves (`boundaryRevisionId` matches loaded revision, `boundariesVerified=True`, `currentWeekSource=sleeper_matchup_boundaries`), and `schedule_fixture_for_snapshot`/`resolve_game` at the snapshot cutoff resolve the same edition pair.
10. **CLI public entry point:** `python -m fantasy_projections --db ... schedule import-fixture` rejects invalid fixture without rows, imports valid fixture, retries idempotently (identical JSON, stable row counts), and rejects a later invalid update without altering prior state.

## 6. Limitations, handoff and merge instructions

- **Dependencies / shared-file collisions (coordinator):** D28 changes only `fantasy_projections/schedule.py` (+ new test module). It reuses `import_integrity.unit_savepoint`/`commit_own_transaction` and `revision_store.deferred_commit` unchanged. Collision points in `schedule.py`:
  - imports/helpers near `migrate`/`normalize_boundaries`: new `_owns_transaction`/`_atomic_schedule_write`;
  - `store_schedule_revision` insert block: `db.commit()` replaced by `with _atomic_schedule_write(...)`; **D25a** owns content/observation identity, alternate IDs and timestamp selection in this function — merge D25a's logic first (or reconcile at function level), keep D28's atomic insert wrapper and preserve D25a's idempotent/dedupe behavior;
  - `_store_boundary_revision` insert block: `db.commit()` replaced by `with _atomic_schedule_write(...)`; **D03** owns boundary availability/observation fields/ordering — reconcile inside the same function, preserving D03 availability metadata and D28's savepoint wrapper;
  - `import_contract_schedule`: D28 owns pre-validation and one-savepoint compound store; **D25a** and **D25b** did not edit it in their reported hunks, but **D03** may touch boundary helpers it calls; preserve D28's validate-before-write and single savepoint while integrating D03/D25a timestamp rules;
  - `resolve_game`, `schedule_fixture_for_snapshot`, `_lookup_schedule_game` were not modified by D28 (D27/D25b/D25a own those hunks).
  - Recommended integration order (consistent with D25a report): D03 → D25a/D27 → D28 → D25b. No main DB writes, schema migrations or fixture edits were made; `plan/next-model-improvements.md` and `d-goal-tools/` were not modified.
- **Coordinator checks to rerun:** full suite in the integrated tree; D28 tests plus `test_import_integrity`, `test_projections.ScheduleAndGradingTest`, `test_projections.PlayerScheduleCountsTest`, `test_form.Task6ServiceHistoryTest`/closing boundary tests and D03/D25a/D25b/D27 tests; verify merge collision resolution in `store_schedule_revision`/`_store_boundary_revision`/`import_contract_schedule`; confirm main DB/backups untouched and old unverified patch ignored or removed.
- **Portable reproduction command** (from integrated source root, pinned Python/PYTHONPATH):
  ```bash
  OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
  PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. <pinned-python> -m unittest \
  fantasy_projections.test_d28_atomic_schedule_import -v
  ```
  Expected: 10 tests OK; the probe in §1 reports `counts (0, 0)`, `boundary None`, `latestSchedule None` after the rejected import (baseline reports `counts (1, 1)` and a verified week-8 boundary).
- **Limitations:** all verification is synthetic/contract-only against temporary SQLite databases; no real NBA/Sleeper schedule feed or real historical evidence was fetched or validated (network unavailable). The migration tables are created idempotently before validation on a brand-new DB, so a rejected import can leave the empty schema (0 rows) while publishing no revisions/boundaries — this matches the existing idempotent `migrate` contract; if the coordinator prefers no schema creation on rejected input, move `migrate(db)` inside the savepoint after validation and rerun the fresh-DB test. D25a recurring A→B→A alternate IDs, D03 boundary availability semantics and D25b explicit snapshot boundary eligibility are not in this baseline track and must be verified after integration. The actual `service.refresh` integration test lazily imports `test_replay_origin.build_refresh_fixture` and skips gracefully only if that shared fixture is absent.

Only this report and the fresh focused patch were written in main `implementation/`; no main source, `plan/`, DB, backup, frozen baseline, other-track or `d-goal-tools/` edits were made. Temporary verification paths under `/tmp/opencode/d28-*` and the scratch partial-diff file were removed after verification.
