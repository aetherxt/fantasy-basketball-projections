# D09 — Keep ordinary project reads separate from migrations and backfills

**Assignment:** D09 ([dispatch brief](goal-corrective-d-dispatch-brief-20261225-181422.md); [roadmap](../plan/next-model-improvements.md) lines 70–76).
**Status:** implementation complete in isolated track; no main source/plan edits; no candidate activation; no main DB write.
**Contract version:** `d09-readonly-connection-1` (`service.DATABASE_CONNECTION_CONTRACT_VERSION`).
**Baseline:** run stamp `20261225-181422`; `fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-d-20261225-181422`; source tree SHA-256 `06697e766a6374be93e3655c5ffb99e4ddad8584ca7fd5cb6f9cc7c8a43f36dd`; plan SHA-256 `6cc08c85175fe881e3dec80a80f9b50f1386d06a0ad0868242137db95885d178`; main DB SHA-256 `f548e75e8bcf843764383670bcb01f878059915d5e4576bc40f0d13901cf01b3` (unchanged); backup SHA-256 `0b3f8b7a8205bc03312904da81fcfafc675606450a8d447ca5ff39330f621987` (unchanged).
**Track:** `fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-d09-20261225-181422`.
**Focused patch:** `implementation/goal-corrective-d09-patch-20261226-012953.diff` (SHA-256 `0a959d133138295f2542aaf0246c19491633ae4fd085702882e2bdeca789611d`; 15 changed/new files; own slice only).

## 1. Scope and defect fixed

Before D09 every CLI read and API GET route opened `service.connect()`, which created the file/parent directory when absent, ran `PRAGMA journal_mode=WAL`, executed schema creation/migrations (including the legacy appearance-coverage backfill `_backfill_appearance_coverage`) and committed. Several nested read helpers also called `migrate()` themselves (`schedule.schedule_state`, `schedule_fixture_for_snapshot`, `latest_schedule_revision`, `boundary_revision_by_id/for_cutoff`, `_lookup_schedule_game`, `final_coverage.audit`, `import_integrity` readers/audit, `role_events.migration_status`). Reads therefore mutated the DB, failed on read-only files, created absent DBs, and `form_validation.main` leaked its connection because a `with connection:` transaction context commits/rolls back without closing.

Reproduction probe (synthetic temp DB created with `service.connect`, snapshot + appearance saved then coverage row deleted; `form_validation.run_validation` stubbed; run from the frozen baseline with `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. fantasy_projections/.venv/bin/python /tmp/opencode/d09_probe.py`; probe script removed after capture):

Before (baseline):
```
writable_read: returncode 0, coverage 0->1, db_bytes_unchanged false
readonly_read: returncode 1 (chmod 0444 file/0555 dir), sqlite3.OperationalError: attempt to write a readonly database (at service.py connect PRAGMA journal_mode=WAL)
absent_read: returncode 1 ("No saved forecast..."), path_exists true, parent_exists true
api_get: status 200, coverage 0->1, db_bytes_unchanged false, payload_present true
form_validation_main: success_connection_closed false, failure_connection_closed false, exception_propagated "validation boom"
```

After (track):
```
writable_read: returncode 0, coverage 0->0, db_bytes_unchanged true, only probe.db left
readonly_read: returncode 0, coverage 0->0, db_bytes_unchanged true
absent_read: returncode 1, code DATABASE_NOT_FOUND, path_exists false, parent_exists false
api_get: status 200, coverage 0->0, db_bytes_unchanged true, payload_present true
form_validation_main: success_connection_closed true, failure_connection_closed true, exception_propagated "validation boom"
```

Implemented:

- Added `service.connect_readonly(path)` and precise read-selection errors; all ordinary CLI/API read routes now use it, while `service.connect` remains the writable/migrating owner (extracted as `service.initialize_schema(db)`), still used by refresh, explicit migration/write commands and tests. `_backfill_appearance_coverage` now runs only in that writable owner.
- Removed nested migrations from read helpers and added legacy optional-table/column fallbacks; readable old schemas work, unreadable/unmigrated/missing-column schemas return `DATABASE_MIGRATION_REQUIRED` with missing tables/columns; absent DBs stay absent.
- Fixed `form_validation.main` connection ownership: same writable transaction context/commit-on-success/rollback-on-exception semantics, connection always closed without masking the validation exception. Other directly invoked read/validation entry points (`schedule._main` show/parse/validate, `advanced_stats` probe/audit/lookup/team-rolling, `role_validation.main`, maintenance dry-run) use read-only/closed connections.

## 2. Changed files

| Path | Change |
| --- | --- |
| `fantasy_projections/service.py` | Added `DATABASE_*` constants, `DatabaseReadError`/`DatabaseNotFoundError`/`DatabaseMigrationRequiredError`, readable-schema validation, `connect_readonly()`, extracted `initialize_schema()` as explicit writable schema/migration/backfill owner; `connect()` delegates to it; `snapshot()` precise missing-table error; `closing_audit()` tolerates missing optional inputs/closing/appearances tables. |
| `fantasy_projections/__main__.py` | API GET handlers and CLIs for projections/lookup/search/history/evaluate/scorecard/schedule show/closing-audit/closing-evidence-at/final-coverage-audit/period-audit/lock-in reads/maintenance dry-run use `connect_readonly`; schedule parse-nba/validate-boundaries open no DB; POST refresh and writes keep `connect`; API error replies include `code`/`details`. |
| `fantasy_projections/form_validation.py` | `main()` owns/closes its writable transaction connection; preserves commit/rollback and original exception propagation. |
| `fantasy_projections/schedule.py` | Read helpers (`latest_schedule_revision`, `boundary_revision_by_id`, `boundary_revision_for_cutoff`, `_lookup_schedule_game`, `schedule_fixture_for_snapshot`, `schedule_state`) no longer call `migrate`; guard absent optional tables; `_main` show is readonly and parse/validate open no DB. |
| `fantasy_projections/final_coverage.py` | `audit()`, `_summary_counts()`, `_pending_backlog_rows()` and `pending_backlog()` tolerate absent final-coverage/backlog/observation tables without migrating. |
| `fantasy_projections/periods.py` | `period_audit()`/`_scan_table()` tolerate absent `appearance_revisions` and legacy `appearances` without `known_from`. |
| `fantasy_projections/revision_store.py` | `RevisionResolver._load` and `appearance_rows_at()` tolerate legacy `appearances` without `known_from` and absent `appearance_revisions`/`appearance_coverage`. |
| `fantasy_projections/role_events.py` | `migration_status()` is a pure read (no `ensure_schema`). |
| `fantasy_projections/import_integrity.py` | `load_state`, `unit_attempts`, `pending_units`, `audit` tolerate absent ledger tables without migrating. |
| `fantasy_projections/scorecard.py` | `_stored_grid`, `_grid_evidence`, `_threshold_metadata`, `_grid_for` tolerate legacy scorecard tables/columns and legacy `appearances` without `known_from`/missing table. |
| `fantasy_projections/player_schedule.py` | `_load_rows_from_db` falls back for legacy `appearances` without `known_from` and absent `appearance_revisions`. |
| `fantasy_projections/advanced_stats.py` | `_local_box_fallback` legacy schema fallback; `audit_database` tolerant min/max queries; CLI probe/audit/lookup/team-rolling use `connect_readonly` and close. |
| `fantasy_projections/lock_in.py` | Missing `lock_in_decisions` table on old schemas raises precise `DATABASE_MIGRATION_REQUIRED` for list/fetch reads instead of raw SQLite error. |
| `fantasy_projections/role_validation.py` | `main()` uses `connect_readonly` (closes in finally as before). |
| `fantasy_projections/test_d09_readonly_reads.py` | New 12-test focused regression module (synthetic contract-only). |

No fixture changes, no schema migrations/tables/columns added.

## 3. Implementation contract

- **Connection contract:** `DATABASE_CONNECTION_CONTRACT_VERSION = "d09-readonly-connection-1"`; codes `DATABASE_NOT_FOUND`, `DATABASE_MIGRATION_REQUIRED`, `DATABASE_UNREADABLE`. Errors subclass `LookupError` with `.code`, `.details` (path, contractVersion, missingTables, missingColumns, remediation, sqliteError as applicable) and `.cli_details = True`. CLI failures emit `{"error": ..., "code": ..., "details": ...}` on stderr; API errors preserve existing status mapping (LookupError 404) and add `code`/`details` to the JSON body.
- **`service.connect_readonly(path)`:** checks `path.exists()` before opening (never creates file or parent; absent -> `DatabaseNotFoundError`/`DATABASE_NOT_FOUND`). Clean DB with no non-empty `-wal` opens `file:<path>?mode=ro&immutable=1`; existing non-empty WAL opens `mode=ro` so committed WAL rows remain visible (immutable fallback if the ro open fails). Always sets `PRAGMA query_only=ON`; writes fail with SQLite readonly error. Never changes journal mode, migrates, or backfills; file bytes/mtime/directory contents remain unchanged. Opens/query errors -> `DatabaseReadError`/`DATABASE_UNREADABLE`.
- **Schema check:** requires at least one core read table (`snapshots`, `appearances`, `scorecard_inputs`, `scorecard_records`) and validates base columns for any of those plus existing optional tables known to the store (`appearance_revisions/coverage`, team tables, `inputs`, `role_events`, `form_states`, `scorecard_thresholds`, `scorecard_grid_evidence`). Newer additive sidecars (`closing_evidence_*`, `feature_revisions`, `final_*`, `schedule_*`, `lock_in_*`, `injury_*`, `import_unit_*`, `size/columns` added by migrations) are optional for reads. Legacy-compatible shapes (e.g. `appearances` without `known_from`, old `scorecard_inputs/records/thresholds` base columns, missing `appearance_revisions/coverage`) read normally; missing required tables/columns or an uninitialized DB raise `DatabaseMigrationRequiredError` with `details.missingTables`/`details.missingColumns` and remediation, without mutation. A `snapshots`-less DB still returns the precise migration-required error from `service.snapshot`.
- **Writable owner:** `service.initialize_schema(db)` contains the previous `connect()` schema DDL, all idempotent module migrations and `_backfill_appearance_coverage(db)`; `service.connect(path)` creates parent/DB, sets WAL, calls it and commits (closes on failure). Refresh/write/migration commands keep this path and existing manual-only refresh/saved-snapshot semantics.
- **Read-only entry points:** CLI projections, player-lookup, player-history, evaluate, scorecard, backtest, schedule show, closing-audit, closing-evidence-at, final-coverage-audit, period-audit, lock-in list/list-evidence/grade-as-of, maintenance dry-run, readiness (existing), role_validation.main, advanced_stats probe/audit/lookup/team-rolling; API GET evaluation/scorecard/schedule/closing/roster projections/players search/projections/history. POST refresh remains writable.
- **Legacy optional semantics:** missing additive tables are treated as empty/unavailable by read helpers; legacy `known_from` absence is treated as blank/legacy availability; lock-in decision listing on a legacy schema without `lock_in_decisions` returns the precise migration-required result (or works if the table exists).
- **`form_validation.main`:** opens writable `service.connect`, runs `run_validation` inside the connection transaction context (commit on success, rollback on exception), closes in `finally`; close errors do not mask the original validation exception.

## 4. Verification commands and results

All commands from the track root with pinned Python and `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.`.

- Static: `python -m py_compile fantasy_projections/*.py` -> `PY_COMPILE_ALL_OK`.
- New focused regression: `python -m unittest fantasy_projections.test_d09_readonly_reads -v` -> 12 tests, 12 pass (`OK`, ~16s).
- Related existing modules:
  - `test_final_coverage test_import_integrity test_periods test_revision_store test_closing_evidence test_history_window test_history_aggregates_c15b test_replay_labels_c16b` -> 106 tests, OK (skipped=2).
  - `test_advanced_stats test_form test_c24_league_season_scope test_c09_final_completion` -> 95 tests, OK.
  - `test_lock_in_evidence test_c15a_history_participation test_c16a_form_weekly_replay` -> 53 tests, OK.
  - `test_projections` -> 131 tests, OK.
  - `test_c16c_replay_scoring_evidence test_game_set_coverage test_replay_origin` -> 55 tests, 1 environment error: `test_game_set_coverage.test_openapi_and_docs_document_game_set_coverage_additively` reads `../README.md`, which is absent from the frozen baseline/track root layout (`FileNotFoundError`); the other 54 pass. Unrelated to changed code (baseline has the same layout omission).
  - `test_retention_utc test_input_retention test_source_coverage test_thresholds test_c10b_origin_context` -> 72 tests, OK (skipped=1).
  - `test_c05_decision_evidence_asof test_finalization_asof test_grading_consumers test_c11_prefix_fit_cache` -> 48 tests, OK.
- Patch verification: fresh baseline copy `/tmp/opencode/d09-applycheck`; `git apply --check` + `git apply` succeeded, `diff -r` against track `fantasy_projections/` printed nothing -> `PATCH_VERIFIED_MATCHES_TRACK`.
- Main DB/backup SHA-256 unchanged (`f548e75e...`, `0b3f8b7a...`).
- Cleanup: removed track `__pycache__`, `/tmp/opencode/d09-*` scratch/probe/applycheck.

## 5. Regression coverage

- Migrated DB missing an appearance coverage row: CLI read routes (projections, lookup by ID/name, history, evaluate, scorecard, schedule show, closing-audit/evidence-at, final-coverage-audit, period-audit, lock-in list-evidence) return the same saved projections as an explicitly backfilled reference copy while coverage count stays 0 and DB sha256/mtime/files/table counts are unchanged.
- HTTP GET routes at `ThreadingHTTPServer` boundary (8 routes) return 200 saved data and leave DB file/table state and missing coverage row unchanged.
- Actual read-only DB: `connect_readonly` rejects writes; chmod 0444 file / 0555 directory serves all read CLIs and HTTP GETs without state change; live committed WAL rows remain visible through the readonly connection.
- Absent DB remains absent (no file/parent creation) for CLI, API GET and `connect_readonly`, with code `DATABASE_NOT_FOUND`.
- Uninitialized SQLite file and incompatible schema missing required columns return precise `DATABASE_MIGRATION_REQUIRED` with `details.missingTables`/`missingColumns` on CLI, API and direct call, leaving file state unchanged.
- Legacy readable schema (base tables, no additive revision/schedule/closing/final/lock-in sidecars, `appearances` without `known_from`): all listed read CLIs and HTTP GETs succeed unchanged; direct `period_audit`/`final_coverage_audit`/`closing_audit`/`import_integrity_audit`/`schedule_state`/`player_history` tolerate absent optional tables; no optional tables created; lock-in list returns precise migration-required (or works if present).
- Explicit backfill on writable restored copy: `service.connect()` and direct `service.initialize_schema()` restore the missing coverage row with canonical earliest `known_from`; ordinary reads do not.
- Schedule `parse-nba`/`validate-boundaries` do not create an absent DB; `_main` show is readonly and write actions keep migrate.
- `form_validation.main`: stubbed successful validation writes commit and command-owned connection rejects queries as closed after return; validation exception rolls back writes, propagates original message and connection is closed without masking.

## 6. Limitations, handoff and merge instructions

- **Dependencies/ordering:** no code dependency on other D assignments; synthetic restored-fixture timing/order conventions should be coordinated with D07. Reconcile `service.py` connection/initialize hunks with D01b refresh owner and D12/D13 snapshot consumers; reconcile `__main__.py` `handle_api`/`reply_error` hunks with D41 API error-envelope work and D14 response-schema work; reconcile `final_coverage.py` `audit()` guards with D33/D34/D35/D31 owners; preserve `schedule.py` read guards when D25a/D27/D28 integrate schedule storage/identity; preserve `scorecard.py` read fallbacks with weekly/scorecard owners; `revision_store.py`/`role_events.py`/`periods.py`/`import_integrity.py`/`lock_in.py`/`player_schedule.py`/`advanced_stats.py` hunks are small and additive but should be merged before rerunning producer/consumer tests. Recommended order: merge D09's connection/read-helper layer early (before read-path tests for D07/D14/D41), then rerun full suite per coordinator.
- **Coordinator checks:** rerun `test_d09_readonly_reads`, `test_projections`, `test_final_coverage`, `test_import_integrity`, `test_periods`, `test_revision_store`, `test_closing_evidence`, `test_history_window`, `test_lock_in_evidence`, `test_advanced_stats`, `test_form`, `test_c24_league_season_scope`, `test_replay_labels_c16b` on the integrated copy; verify HTTP parity in a loopback-socket runner; verify removed-tree tests that need root `README.md` run from a writable mirror as before.
- **Portable reproduction:** from an integrated source root with the pinned environment: `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. fantasy_projections/.venv/bin/python -m unittest fantasy_projections.test_d09_readonly_reads -v`. The test module creates all fixtures under `/tmp/opencode` (or temp dir), including a migrated DB missing an appearance coverage row, a read-only copy, a legacy schema and a stubbed `form_validation.main`.
- **Limitations:** coverage is synthetic/contract-only (no real-data accuracy claim needed for connection ownership); SQLite WAL/Windows immutable fallback behaviour not exercised; legacy schema without `lock_in_decisions` reports precise migration-required rather than empty decisions; read-only WAL-dir fallback reads main DB via immutable if `mode=ro` is blocked by permissions; no main/plan/DB/other-track edits were made, and no schema migration was added.
- **Cleanup note:** only this report and the focused patch were written under main `implementation/`; main source, `plan/`, main DB, frozen baseline and other tracks were not modified.
