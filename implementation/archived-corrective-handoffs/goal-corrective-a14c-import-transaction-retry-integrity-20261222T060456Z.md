# A14c — Import transaction and retry integrity

- **Assignment:** corrective goal **A14c** (`plan/corrective-audit/refresh-and-final-completeness.md`, row A14c); shared-surface ownership: transaction/retry wrapping, one revision writer/refresh path with no duplicate migration/commits.
- **Track (writable):** `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-a14c-20261221-022627`
- **Frozen baseline (read-only):** `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-20261221-022627`
  - `data/player-projections.sqlite3` SHA-256 `28b9d07a1a2c5fe6a1c858c5ba2374b116fd650cbea5a48286b108bc3926a1c7`, `77,225,984` bytes (verified unchanged before/after)
  - `BASELINE.json` unchanged; baseline DB only read/copied to temp copies.
- **Pinned Python:** `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python`
- **Thread/env:** `OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 TMPDIR=/tmp/opencode`
- **Patch (baseline-relative, owned slice only):** `implementation/goal-corrective-a14c-patch-20261222T060456Z.diff`
  - SHA-256 `8956ea2e6d04242d01ccf53c3ea916d9bab285048ec4701bec8857056bde1f29`, `117,751` bytes
  - Files: `fantasy_projections/import_integrity.py` (new), `fantasy_projections/service.py` (modified), `fantasy_projections/test_import_integrity.py` (new). No `implementation/` reports, data, caches, DB copies or fixtures included.
- **Report timestamp:** `2026-12-22T06:04:56Z` (patch stamp; final track verification rerun after resume at `2026-12-22T10:00Z`).

## 1. Outcome and scope

A14c makes each archive season import one atomic unit inside a uniquely named SQLite
`SAVEPOINT`, committing data (A13a appearance/team revisions, A02a period groups,
A02b/A13b closing evidence, A14b injury-report editions), A14a coverage/source/backlog
metadata, archive `inputs` metadata and A14c import-unit retry metadata together only
after validation. Any failure rolls the whole unit back to its pre-unit state while
recording compact failure provenance **outside** the rolled-back savepoint. Retry is
idempotent; settled archive units are skipped unless retry state is pending; a
single-game known-game repair and single-season repair never trigger a full-history
archive import.

Delivered:

- **`fantasy_projections/import_integrity.py`** (new, 1,010 lines):
  - Contract `a14c-import-integrity-1`, schema version `1`, migration ledger name
    `a14c_import_integrity_v1`.
  - Additive tables (no existing table altered; `CREATE TABLE IF NOT EXISTS`):
    - `import_unit_migrations(version PK, name, applied_at, details)` — idempotent ledger.
    - `import_unit_attempts(attempt_id PK, unit_id, kind, subject, attempt, status,
      outcome, stage, error_code, error, source_revision, payload_hash,
      required_partitions, available_partitions, missing_partitions, row_count,
      expected_row_count, metadata_sha256, metadata_json, started_at, finished_at,
      retry_pending, rolled_back, provenance)` with `UNIQUE(unit_id, attempt)` and
      `(kind, finished_at)` index — append-only committed/rolled-back attempt audit.
    - `import_unit_state(unit_id PK, kind, subject, status, attempt, retry_pending,
      retry_reason, last_error, last_error_code, last_failed_stage, last_attempt_at,
      last_success_at, source_revision, payload_hash, required_partitions,
      available_partitions, missing_partitions, row_count, expected_row_count,
      metadata_sha256, metadata_json, provenance, updated_at)` with
      `(retry_pending, status)` index — persistent retry backlog + last known-good
      committed metadata (preserved on later failures; `status=ok/partial/failed`).
  - `migrate(db)` / `migration_status(db)` (idempotent; no `executescript` implicit commit).
  - Nested-safe `unit_savepoint(db, name)` with unique `a14c_<name>_<serial>` names and
    per-connection depth tracking; `commit_own_transaction(db)` never commits inside an
    outer savepoint or under A13a's `DeferredCommitConnection`.
  - `atomic_import_unit(db, unit_id, kind, *, subject, now, stage,
    required/available/missing_partitions, defer_commit=False)` yielding `ImportUnit`
    (`set_stage`, `set_partitions`, `set_counts`, `set_metadata`, `add_provenance`,
    `set_outcome`, `fail/require`). Auto-qualifies `status=partial` with
    `retry_pending=1` when required partitions are missing or `row_count <
    expected_row_count`; commits success state inside the savepoint; rolls back data
    on any exception (including `RuntimeError`, not just `OSError/ValueError`),
    records a rolled-back attempt + failed state outside the savepoint, preserves prior
    known-good metadata/source revision/last success fields, and re-raises.
  - `record_failed_unit` for source-download failures before unit entry;
    `load_state`, `unit_attempts`, `pending_units`, `unit_settled`, `unit_needs_retry`,
    `audit`, `metadata_digest`.
  - Import seams: `validate_archive_rows` (basic checks; delegates to A14a
    `final_coverage.validate_archive_rows` when present), `require_settled_partitions`,
    `ingest_archive_injury_stage` (A14b `load_archive_report_editions` +
    `ingest_edition` inside caller's savepoint with **no commit**; explicit additive
    no-op when A14b absent), `record_archive_failure_if_available`,
    `record_exception_audits` (re-records A13a/A02b/A13b dependency conflict/rejection
    audits after unit rollback, including nested `.featureError`/`.closingError`).

- **`fantasy_projections/service.py`** (A14c slice against baseline; 232 insertions,
  30 deletions relative to baseline):
  - Imports `import_integrity`; `connect()` calls `import_integrity.migrate(db)`
    once (idempotent; no duplicate commits).
  - `_import_archive` rewritten around `import_integrity.atomic_import_unit(
    "archive:{season}", "archive_season")`:
    - Source loading, validation, A13a/A02a appearance/team writes, A02b/A13b
      closing write, A14b injury edition ingestion, A14a coverage/backlog/observation
      metadata, period coverage metadata, archive `inputs` metadata and A14c unit
      state all occur in one savepoint.
    - Stage labels: `source`, `validate`, `appearances`, `team_games`, `closing`,
      `injury`, `coverage`, `period`, `metadata`.
    - Skip condition for older cached seasons additionally requires
      `import_integrity.unit_settled(db, "archive:{season}")` and (when installed)
      A02a period completeness + A14a `archive_source_settled`.
    - Catches `Exception` (not narrow source errors), re-records conflict/rejection
      audits, records A14a archive failure observation, commits provenance only if
      this unit owns the transaction (`commit_own_transaction`), returns
      `status="unavailable"` state, and never merges `reports` for a failed unit.
  - Helpers `_archive_period_complete`, `_archive_coverage_settled`,
    `_archive_period_metadata`, `_archive_record_success` (lazy optional dependency
    access so the baseline-relative patch is importable before dependencies are
    applied; in the integrated tree the same seams call A02a/A14a modules).
  - Added read/repair entry points: `import_integrity_audit(db)`,
    `repair_final_coverage(db, game_ids, *, now, fetch, schedule_games, season,
    batch_limit)` (A14a `final_coverage.catch_up_finals` bounded to supplied game ids;
    no archive read/import) and `repair_archive_season(db, season, *, now,
    archive_dir, offline, same_day_finals)` (single-season import call).

- **`fantasy_projections/test_import_integrity.py`** (new, 14 tests):
  migration idempotence/preservation; restored baseline copy preservation and retry
  ledger; nested savepoint rollback/unique names/deferred commit/atomic metadata
  abort trigger; per-stage failure rollback + retry idempotence for appearances,
  team_games, closing, metadata (plus period/injury/coverage when dependencies are
  installed); mid-stage source exceptions outside/inside unit; conflicting duplicate
  payload rollback with A13a conflict audit + retry; partial missing-partition/row
  count/empty payload qualification + retry; archived-unit skip gating settled vs
  failed state; nested archive unit inside outer savepoint; targeted single-game and
  single-season repair without full-history import; ordinary explicit `service.refresh`
  failed-archive rollback and retry with old snapshot preservation; manual-refresh-only /
  no auto fetch on read assertions.

No default/scoring/constraints/activation changes, no periodic refresh, no auto fetch
on read, pruning remains off by default, raw PBP remains temp-only, and existing rows,
snapshots and decision tables are preserved. No fabricated finals/editions were added.

## 2. Baseline reproduction (before/after)

Frozen baseline reproduction (`/tmp/opencode/a14c-work/repro.py`, run with
`PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=<baseline>` vs integrated dependency-composed
copy; script/DB cleaned after verification). A mocked archive loader returned two
players + two team rows; `service._save_closing_evidence` called the original then
raised `ValueError("simulated closing stage failure after prior writes")`; then
`db.commit()` simulated the next refresh/season commit.

| Measure | Frozen baseline (before) | A14c integrated (after) |
| --- | --- | --- |
| Returned state | `unavailable` with closing failure | `unavailable` with closing failure |
| Committed `appearances` for failed game (fresh connection) | **2** | **0** |
| Committed `team_games` for failed game | **2** | **0** |
| Archive `inputs archive:2027` metadata | absent | absent |
| Unit ledger / failure provenance | absent (no ledger) | `import_unit_state`: `status=failed`, `attempt=1`, `retry_pending=true`, `last_failed_stage=closing`, error captured |
| Retry after removing fault | `ok`; 2 appearances / 2 team_games / 0 revisions | `ok`; 2 appearances / 2 team_games / 0 revisions; `unit_state`: `status=ok`, `attempt=2`, `retry_pending=false`, metadata committed |
| Output JSON SHA-256 | `9f32e5fba6a1db2880897ad27cc508f000468f62e8087c0e9d1d13dc4aa5829e` | `930c130f24969d05d928726c4710070744398669fb6804cc582e99c9591ed574` |

This reproduces the reported defect on baseline: partial appearance/team writes from
a caught `ValueError` remained in the transaction and were committed by the next
commit with no `archive:2027` metadata. After A14c the failed unit is fully rolled
back, failure provenance is persisted outside the savepoint, and retry succeeds
idempotently.

## 3. Tests and exact commands/results

All commands use the pinned venv and thread env above.

### Track-only (frozen baseline + A14c patch)

1. `py_compile`:
   ```bash
   cd <track>
   $PY -m py_compile fantasy_projections/import_integrity.py \
     fantasy_projections/service.py fantasy_projections/test_import_integrity.py
   # PY_COMPILE_OK
   ```
2. Targeted A14c suite:
   ```bash
   TMPDIR=/tmp/opencode OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
   MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
     $PY -m unittest fantasy_projections.test_import_integrity
   # Ran 14 tests in 1.884s — OK (skipped=3)
   ```
   The 3 skips are dependency-only cases in the isolated track (A13a conflict payload,
   A14a targeted repair/coverage, full period/closing/coverage skip gating); all run
   and pass in the dependency-composed tree.
3. Full track suite:
   ```bash
   modules=$(ls fantasy_projections/test_*.py | sed 's#/#.#g; s#\.py$##' | tr '\n' ' ')
   TMPDIR=/tmp/opencode OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
   MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 $PY -m unittest $modules
   # Ran 481 tests in 43.741s — FAILED (failures=1, errors=1, skipped=3)
   ```
   Only the two pre-existing stripped-baseline/environment failures reproduced on
   baseline: `test_form_replay.ReplayRunnerTest.test_run_replay_short_circuits_unavailable_holdout_without_fitting`
   (missing baseline predeclaration sidecar) and `test_ml_components_real.RealComponentsIntegrationTests.setUpClass`
   (missing copied Part II fitted-head artifacts under `implementation/artifacts/part2/`).
   All 478 other tests pass.
4. Patch applicability:
   ```bash
   # fresh temp copy of read-only baseline fantasy_projections, git init/commit,
   git apply --check <track>/implementation/goal-corrective-a14c-patch-20261222T060456Z.diff
   # APPLY_CHECK_OK; files byte-identical to track sources.
   ```

### Integrated dependency-composed copy (A13a + A13b + A02a + A02b + A17a + A14a + A14b + A14c)

Constructed in `/tmp/opencode/a14c-composed` from baseline + read-only dependency
patches with the documented `service.py` merge seams below; used only for temporary
tests, then removed. Results recorded before cleanup:

- `py_compile` of owned + composed modules: OK.
- Dependency targeted suites:
  - `test_periods` + `test_closing_evidence`: **17 passed**.
  - `test_final_coverage`: **17 passed**.
  - `test_revision_store` + `test_result_evidence`: **36 passed**.
  - `test_injury_report_history`: **20 passed** (3 optional skips; isolated-track A11b adapter).
  - `test_feature_revisions`: 12/13 passed; remaining failure is a dependency fixture
    mismatch (its mocked archive appearance row lacks A14a-required box counts, so
    A14a validation rejects it before the closing conflict assertion; not an A14c
    regression — see limitations).
- A14c targeted in integrated tree:
  ```bash
  TMPDIR=/tmp/opencode OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
  MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 PYTHONPATH=$PWD \
    $PY -m unittest fantasy_projections.test_import_integrity
  # Ran 14 tests in 12.465s — OK
  ```
- Integrated full suite (all 21 test modules including dependency suites):
  ```bash
  modules=$(ls fantasy_projections/test_*.py | sed 's#/#.#g; s#\.py$##' | tr '\n' ' ')
  TMPDIR=/tmp/opencode OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
  MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 PYTHONPATH=$PWD $PY -m unittest $modules
  # Ran 584 tests in 56.591s — FAILED (failures=2, errors=1, skipped=3)
  ```
  Failures: the same two pre-existing baseline env failures plus the A13b minimal-row
  archive fixture vs A14a validation mismatch above. All A14c tests pass in the
  integrated tree, including failure in every stage (appearance, team_games, period,
  closing, injury, coverage, metadata), conflicting payload with persisted conflict
  audit, partial payload qualification/retry, savepoint nesting, atomic metadata
  abort/retry, retry backlog, normal explicit refresh failure/retry, targeted
  single-game repair with archive access forbidden, and restored baseline DB
  migration idempotence.

### Restored baseline copy

`test_restored_baseline_copy_preserves_rows_snapshots_and_retry_ledger` copied the
frozen baseline DB to temp, opened twice with `service.connect()` (which runs all
integrated migrations), and compared row tuples against read-only immutable baseline:

- `appearances` 42,546; `appearance_revisions` 70,010; `appearance_coverage` 42,546;
  `team_games` 3,224; `appearance/team revisions` preserved byte-for-byte; `snapshots`
  10 keys/bodies unchanged; `inputs` 11 unchanged; `lock_in_decisions` /
  `lock_in_decision_results` unchanged; `import_unit_migrations` exactly 1 row;
  `PRAGMA integrity_check = ok`. Reopening was a no-op. Baseline DB SHA-256 remained
  `28b9d07a...` / `77,225,984` bytes.

## 4. Fixtures, hashes and artifacts

- Real baseline DB: SHA-256 `28b9d07a1a2c5fe6a1c858c5ba2374b116fd650cbea5a48286b108bc3926a1c7`, size `77,225,984`.
- Test fixtures are generated at runtime in `TemporaryDirectory` (synthetic Parquet
  archives with PyArrow: player logs, team logs, events, rotations, optional
  injury-report table; synthetic payloads); no binary fixture or raw PBP committed.
- Owned file SHA-256:
  - `fantasy_projections/import_integrity.py`: `3f033193d4cda13f2526537df5868416b0b7ac123daf9265d4d8104fe5de0070`
  - `fantasy_projections/service.py`: `e58173602fbd039c670010ffb164f0a9e94390ea7a80c25076e506f712f984f3`
  - `fantasy_projections/test_import_integrity.py`: `e0a45fa36b5c9d2ccbb2a25c12054aee84ba85de4d50c0c8d6a442f80f462323`
- Patch SHA-256: `8956ea2e6d04242d01ccf53c3ea916d9bab285048ec4701bec8857056bde1f29` (`117,751` bytes).
- Read-only dependency patches used for integration testing (not included in patch):
  A13a `3e51670c…`, A13b `21a7605d…`, A02a `e8b75aa4…`, A02b `2c26387d…`, A17a
  `78055c09…`, A14a `goal-corrective-a14a-patch-20261222T033702Z.diff`, A14b
  `c58a4e02…`.

## 5. Apply order and integration seams

1. Apply prerequisites to frozen baseline in order: **A13a → A13b → A02a → A02b →
   A17a → A14a → A14b** (resolve their existing `service.py`/`sources.py`/`__main__.py`
   merge overlaps as documented in each report). A14c assumes those interfaces exist
   in the integrated tree.
2. Apply A14c patch (`fantasy_projections/import_integrity.py`,
   `fantasy_projections/test_import_integrity.py` add cleanly; `service.py` hunks are
   baseline-relative and **must be merged into the dependency-composed `service.py`**
   rather than overwriting it):
   - Add `from . import import_integrity` and call `import_integrity.migrate(db)` in
     `connect()` after the existing dependency migrations and before `db.commit()`.
   - In integrated `_import_archive` (A14a/A02a/A14b composed):
     - Keep A14a skip condition and add `and import_integrity.unit_settled(db,
       f"archive:{season}")` (unit state failed/partial must force retry).
     - Open `with import_integrity.atomic_import_unit(db, f"archive:{season}",
       "archive_season", subject=str(season), now=now, stage="source",
       required_partitions=required, available_partitions=available,
       missing_partitions=missing) as unit:` inside the `sources.archive_files`
       context after verifying `path.get("player_game_logs")`; load/validate/stage all
       inside:
       `source` → `sources.load_archive` → `validate` (`validate_archive_rows` +
       `require_settled_partitions`) → `appearances` (`_save_appearances`) →
       `team_games` (`_save_team_games`) → `closing` (`_save_closing_evidence`) →
       `injury` (`import_integrity.ingest_archive_injury_stage(db, paths, now=now)`;
       **remove A14b's pre-unit archive edition ingestion + `db.commit()` block**) →
       `coverage` (`final_coverage.record_archive_success`; update missing partitions
       and set outcome partial when observation partial) → `period`
       (`period_model.period_coverage_summary(rows)`) → `metadata` (`_put` archive
       metadata + `unit.set_metadata(...)` including source revision/payload hash).
     - After unit success only: merge `reports` and append state to `states`.
     - Catch `Exception` (all stage failures): if failure occurred before unit entry
       (`unit_started` false, e.g. `archive_files` download error) call
       `import_integrity.record_failed_unit(...)`; then
       `import_integrity.record_exception_audits(db, error)` (re-records A13a/A02b/A13b
       conflict/rejection audits preserved through rollback),
       `import_integrity.record_archive_failure_if_available(db, season, error, now,
       available/missing/required partitions)` and
       `import_integrity.commit_own_transaction(db)`; append `_source("unavailable",
       season=season, error=str(error))`.
   - Keep A13a/A02a/A14a writers and both A02b/A13b closing stores; the A14c patch
     does not change them. In the tested integration copy, A02b
     `closing_revisions.save_closing_evidence` remains the compatibility-row owner and
     A13b feature sidecar receives the same normalized body with a no-op legacy writer
     to avoid duplicate closing history; A02a/A14a `_save_appearances` skips
     `reconcile_row` when `merge_periods=False` for targeted period/closing backfills.
     Those dependency-reconciliation details are not part of the owned A14c patch and
     should be preserved by the coordinator.
   - Add wrappers `import_integrity_audit`, `repair_final_coverage` and
     `repair_archive_season` alongside A14a's wrappers. `repair_final_coverage`
     delegates to `final_coverage.catch_up_finals` for selected ids only (never
     calls `_import_archive`/`sources.archive_files`); `repair_archive_season` calls
     `_import_archive` with only `(season,)`.
3. Verify with the targeted + full commands above and restored DB test. Use only temp
   copies of the production DB; baseline DB is read-only.

## 6. Limitations, blockers and integration notes

- **Dependency-composed test fixture mismatch (not A14c):** A13b
  `test_archive_import_conflict_rolls_back_partial_rows_and_keeps_audit` mocks an
  archive row with no box counts; A14a `validate_archive_rows` correctly rejects it
  before reaching closing-conflict logic, so its `feature_revision_conflicts` count is
  0 in the composed tree. Fix belongs to coordinator/dependency test fixture (add box
  fields to that mocked row) or explicit A13b/A14a expectation reconciliation.
- **Dependency period helper edge (not A14c):** A02a `periods.period_coverage_summary`
  has a local name shadowing (`quarter_status` dict vs function) for played rows
  lacking `periodEvidence`; real A02a archive rows carry `periodEvidence`. A14c calls
  it through the existing seam; synthetic conflict fixtures include canonical
  `periodEvidence` to exercise the real import path. Coordinator may fix A02a's
  shadowing separately.
- **A13b/A02b closing store overlap:** both dependencies write closing evidence
  stores; tested composed tree reconciles them (A02b canonical compatibility/revision
  store + A13b feature sidecar synced with normalized bodies). Coordinator should
  retain one closing migration/commit path as noted in §5.
- **No live network/real source verification:** all archive/final/refresh tests use
  controlled synthetic Parquet/JSON fixtures on temp DBs; real source reachability
  remains as reported by A14a/A02b (NBA CDN HTTP 403 in this environment). No real
  finals/editions invented; baseline DB itself was never migrated or refreshed.
- **Existing historical gaps:** baseline had 0 closing rows and no dated historical
  archive vintages; A14c cannot restore missing history and does not fabricate
  provenance. Retry ledger records only units attempted by the patched code.
- **Manual-only behavior preserved:** no periodic job/auto-refresh/auto-fetch on read;
  pruning stays off by default; raw PBP remains temp-only; defaults/scoring/constraints
  unchanged; no experimental candidate activated.
- Temporary integration/apply/repro copies under `/tmp/opencode/a14c-*` were removed
  after recording results; track `__pycache__` removed; baseline DB hash re-verified
  unchanged.
