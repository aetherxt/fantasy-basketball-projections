# D05 — Run the restored role-event migration test after cleanup

- **Assignment:** D05 — Run the restored role-event migration test after cleanup
  ([roadmap](../plan/next-model-improvements.md#d05--run-the-restored-role-event-migration-test-after-cleanup),
  [dispatch brief](goal-corrective-d-dispatch-brief-20261225-181422.md),
  [audit](audit-corrective-c-20261225-044155.md)).
- **Status:** implementation complete in isolated track; no main source/plan edits; no candidate activation.
- **Baseline:** run stamp `20261225-181422`; path
  `fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-d-20261225-181422`;
  source tree SHA-256 `06697e766a6374be93e3655c5ffb99e4ddad8584ca7fd5cb6f9cc7c8a43f36dd`
  (282 files); plan SHA-256
  `6cc08c85175fe881e3dec80a80f9b50f1386d06a0ad0868242137db95885d178`;
  baseline pre-C backup SHA-256
  `0b3f8b7a8205bc03312904da81fcfafc675606450a8d447ca5ff39330f621987`
  (`106,127,360` bytes, same content as the frozen C baseline DB); main DB raw
  SHA-256 `f548e75e8bcf843764383670bcb01f878059915d5e4576bc40f0d13901cf01b3`
  (unchanged after run).
- **Track:** `fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-d05-20261225-181422`.
- **Focused patch:** `implementation/goal-corrective-d05-patch-20261226-010310.diff`
  (450 lines, 19,395 bytes, SHA-256
  `d47078e3206ac3c851cd1fb3a9ad3ed1019003e3abb203aff9274f1587bd6237`;
  2 changed files: 1 new, 1 modified).

## 1. Scope and defect fixed

The C17 restored-database migration test in
`fantasy_projections/test_role_event_revisions.py` (`RoleEventMigrationTest`)
hard-coded the deleted C assignment working copy
`.../subagent_work/fantasy-projections-baseline-goal-corrective-c-20261223-180348/data/player-projections.sqlite3`
and used a hard-coded `/tmp/opencode` scratch directory. After C cleanup it
silently skipped even when `FANTASY_PROJECTIONS_BASELINE_DB` was supplied and
the durable pre-C backup existed.

**Observed before (reproduction probe).** From the unmodified baseline-equivalent
track root with the pinned Python and the durable backup explicitly supplied:

```sh
cd fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-d05-20261225-181422
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. \
FANTASY_PROJECTIONS_BASELINE_DB=/home/aether/Documents/fantasy/fantasy-projections/data/backups/player-projections-main-backup-20261224-183136.sqlite3 \
/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python \
-m unittest -v fantasy_projections.test_role_event_revisions.RoleEventMigrationTest
```

```text
test_restored_db_migration_twice_preserves_legacy_rows_and_notes (...) ... skipped 'frozen baseline database unavailable'
----------------------------------------------------------------------
Ran 1 test in 0.000s

OK (skipped=1)
```

The same skip occurred from main with no replacement C tree present. Expected:
the test resolves a usable retained pre-C17 fixture, runs the conservative
role-event migration twice on a temporary restored copy, verifies preserved
rows/checksums/integrity, and leaves the source unchanged; it skips cleanly
only when no usable retained fixture exists; an explicitly bad override reports
its path and cause.

**Implemented.**

- Added the project's retained-baseline resolver helpers to
  `test_role_event_revisions.py`: `_baseline_fingerprint`,
  `_baseline_fixture_problem` and `_resolve_baseline_db`, plus
  `BASELINE_DB_ENV = "FANTASY_PROJECTIONS_BASELINE_DB"` and the project-relative
  `DEFAULT_BASELINE_DB = PROJECT_ROOT / "data/backups/player-projections-main-backup-20261224-183136.sqlite3"`.
- `RoleEventMigrationTest` now uses that resolver, portable scratch
  (`TemporaryDirectory(prefix="c17-role-events-")`), copies the source DB to a
  writable `0600` scratch file (`shutil.copyfile` + `os.chmod`), never opens the
  source for writing, keeps all source-sha/size and restored legacy-row,
  sidecar-row, semantic `body_sha256`, body-byte, migration-count, integrity and
  foreign-key assertions, and runs the migration twice (via `service.connect`
  then `role_events.migrate`).
- Added `test_d05_role_event_migration_fixture.py` with 12 focused regression
  tests covering default resolution, explicit override precedence, bad/unusable
  overrides, clean skip behavior, no source mutation/sidecar creation, and
  end-to-end runs of `RoleEventMigrationTest` against synthetic pre-C17
  fixtures through `service.connect`/`role_events.migrate`.

**Observed after.**

Main-like layout with the durable default backup and no `subagent_work` tree
(patched package copied to `/tmp/opencode/d05-mainlike`, `data/backups/...`
linked to the retained backup, environment unset):

```sh
cd /tmp/opencode/d05-mainlike
env -u FANTASY_PROJECTIONS_BASELINE_DB ... \
  /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python \
  -m unittest -v fantasy_projections.test_role_event_revisions.RoleEventMigrationTest
```

```text
test_restored_db_migration_twice_preserves_legacy_rows_and_notes (...) ... ok
----------------------------------------------------------------------
Ran 1 test in 1.817s

OK
```

Track root with an explicit override pointing at a copied pre-C backup
(`/tmp/opencode/d05-override/pre-c-backup.sqlite3`):

```text
test_restored_db_migration_twice_preserves_legacy_rows_and_notes (...) ... ok
----------------------------------------------------------------------
Ran 1 test in 1.847s

OK
```

With the default absent in the track and no override:

```text
skipped 'usable retained pre-C17 role-event baseline unavailable: retained baseline backup unusable at .../fantasy-projections-track-goal-corrective-d05-20261225-181422/data/backups/player-projections-main-backup-20261224-183136.sqlite3: missing'
```

With an explicitly bad override in the main-like layout:

```text
skipped 'FANTASY_PROJECTIONS_BASELINE_DB override unusable at /tmp/opencode/d05-override/does-not-exist.sqlite3: missing'
```

The retained pre-C backup SHA-256 stayed
`0b3f8b7a8205bc03312904da81fcfafc675606450a8d447ca5ff39330f621987`
before/after (`-shm` `fd4c9fda9cd3f9ae7c962b0ddf37232294d55580e1aa165aa06129b8549389eb`,
`-wal` `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` unchanged);
main DB SHA-256 stayed
`f548e75e8bcf843764383670bcb01f878059915d5e4576bc40f0d13901cf01b3`.

## 2. Changed files

| Path | Change | SHA-256 |
| --- | --- | --- |
| `fantasy_projections/test_role_event_revisions.py` | Replaced the deleted hard-coded C baseline path/`/tmp/opencode` scratch with retained-baseline resolver helpers (`FANTASY_PROJECTIONS_BASELINE_DB`, project-relative pre-C default backup, structural usability validation with path/cause diagnostics), portable `0600` temporary copies, and preserved source/restored row and checksum assertions. | `c4837fbfbf8302c21f5fde99dff1ea572875c8b4ba8231b136af3b4d7c43f4e0` |
| `fantasy_projections/test_d05_role_event_migration_fixture.py` (new) | 12 focused regression tests for the resolver and end-to-end migration test behavior on synthetic pre-C17 fixtures. | `88dc16c405b98b70f30722086ea0e2e3a8bcdfdf6b650eda05291a6a6e169254` |

No production module, schema, migration, fixture data, contract, plan or other
track file was changed.

## 3. Implementation contract

- **Constants/helpers (test-only, in `test_role_event_revisions.py`):**
  `PACKAGE_DIR`, `PROJECT_ROOT`, `BASELINE_DB_ENV`,
  `DEFAULT_BASELINE_DB`, `LEGACY_ROLE_EVENT_COLUMNS`,
  `C17_SIDECAR_TABLES`, `_baseline_fingerprint(path)`,
  `_baseline_fixture_problem(path)`, `_resolve_baseline_db()`.
- **Precedence:** `FANTASY_PROJECTIONS_BASELINE_DB` override is checked first
  when set and non-blank (blank/whitespace-only is treated as unset, matching
  the B09 convention). When the override is set it is authoritative: a bad
  override is not silently replaced by the default; `_resolve_baseline_db`
  returns `(None, reason)` and the test calls `skipTest(reason)` with the
  variable name, exact override path and cause. With the env unset, the
  project-relative durable pre-C backup is used. If no usable fixture exists,
  the skip reason includes the default path and cause.
- **Usable retained fixture:** regular readable file (not missing, broken
  symlink, directory or unreadable), valid SQLite database opened only via
  read-only `file:...?mode=ro&immutable=1`, containing the legacy
  `role_events` table with `player`, `effective_date`, `event_type`,
  `known_from`, `body` columns, and not already containing any C17 sidecar
  table (`role_event_versions`, `role_event_conflicts`,
  `role_event_rejections`, `role_event_migrations`). Causes distinguish
  missing, broken symlink, not a regular file, unreadable (OS error), invalid
  SQLite, missing legacy table, missing columns and already-migrated/post-C17
  databases.
- **Source/restored assertions preserved and strengthened:** source SHA-256 and
  file size are captured before the run and rechecked unchanged at the end
  (source is never opened for writes); the restored copy receives two synthetic
  legacy `role_events` rows; after the first `service.connect` migration the
  legacy rows/bodies, sidecar legacy/provenance/empty-observed-time fields,
  semantic `body_sha256`, exact body bytes, `role_event_migrations=1`,
  `PRAGMA integrity_check=ok` and empty `foreign_key_check` are asserted; the
  second open/explicit `role_events.migrate` asserts `applied=False`,
  `legacyRowsImported=0`, identical sidecar rows and single migration audit.
- **No schema or production migration change.** No application tables, API
  fields, model/scoring defaults or artifacts changed; no candidate activation
  was performed. Only the isolated test fixture resolution changed.

## 4. Verification commands and results

All commands used pinned
`/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python`
with `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.` (and
`PYTHONPYCACHEPREFIX=/tmp/opencode/d05-pycache`, removed before handoff).

- **Static compile:** `python -m py_compile fantasy_projections/test_role_event_revisions.py fantasy_projections/test_d05_role_event_migration_fixture.py` → `PY_COMPILE_OK`, exit 0.
- **New regression module:** from track,
  `FANTASY_PROJECTIONS_BASELINE_DB=/tmp/opencode/d05-override/pre-c-backup.sqlite3 python -m unittest -v fantasy_projections.test_d05_role_event_migration_fixture`
  → **Ran 12 tests in 0.203s — OK** (all 12 executed, 0 skips/failures/errors).
- **Owned existing module plus new module together:** from track with explicit pre-C override,
  `python -m unittest -v fantasy_projections.test_role_event_revisions fantasy_projections.test_d05_role_event_migration_fixture`
  → **Ran 25 tests in 7.111s — OK** (13 existing C17 tests + 12 D05 tests, 0 skips/failures/errors).
- **Default retained backup from main-like layout (temporary work area absent):** `env -u FANTASY_PROJECTIONS_BASELINE_DB` from `/tmp/opencode/d05-mainlike` running `RoleEventMigrationTest` → **Ran 1 test in 1.817s — OK** (executed, not skipped; default path resolved to `data/backups/player-projections-main-backup-20261224-183136.sqlite3`).
- **Explicit override from track (default absent):** `FANTASY_PROJECTIONS_BASELINE_DB=/tmp/opencode/d05-override/pre-c-backup.sqlite3` running `RoleEventMigrationTest` → **Ran 1 test in 1.847s — OK**.
- **Clean skip with no usable fixture:** track with env unset → `skipped 'usable retained pre-C17 role-event baseline unavailable: ...: missing'`; bad override → `skipped 'FANTASY_PROJECTIONS_BASELINE_DB override unusable at ...: missing'`.
- **Closest related retained-baseline convention module:** from track with the durable historical override,
  `FANTASY_PROJECTIONS_BASELINE_DB=.../data/backups/player-projections-main-backup-20261221-022627.sqlite3 python -m unittest fantasy_projections.test_injury_report_history`
  → **Ran 29 tests in 27.081s — OK**.
- **Source/DB preservation:** pre-C backup `sha256sum` before/after `0b3f8b7a8205bc03312904da81fcfafc675606450a8d447ca5ff39330f621987`
  (`sha256sum -c` OK, size `106,127,360` unchanged); backup `-shm`/`-wal`
  hashes unchanged; main DB `f548e75e8bcf843764383670bcb01f878059915d5e4576bc40f0d13901cf01b3`
  unchanged; no temp files left under the track.
- **Patch apply check:** fresh baseline copy at `/tmp/opencode/d05-applycheck`:
  `git apply --check implementation/goal-corrective-d05-patch-20261226-010310.diff` → exit 0 with no output; `git apply` succeeded; `diff -r --exclude='__pycache__'` against track package printed no differences (exact match).

## 5. Regression coverage

Checklist mapping:

- **Ordinary path:** default project-relative pre-C backup resolves from the main
  layout (`test_default_backup_path_and_env_constant`,
  `test_default_fixture_is_used_when_override_is_unset`,
  `test_migration_test_runs_twice_on_synthetic_default_fixture`) and the real
  default backup executes `RoleEventMigrationTest` successfully from the
  main-like layout.
- **Explicit override:** override takes precedence over default
  (`test_explicit_override_takes_precedence_over_default`,
  `test_migration_test_uses_explicit_override_with_default_absent`) and the
  real retained backup passes via explicit override from the track.
- **Negative/error edge cases:** bad override reports path and cause without
  falling back — missing, broken symlink, directory, non-SQLite file, missing
  `role_events` table, missing legacy columns, already C17-migrated database,
  unreadable permissions; missing/non-SQLite/migrated default reports path and
  cause; blank/whitespace override treated as unset; resolver does not modify
  source bytes/mtime or create SQLite sidecars.
- **Clean skip:** only when no usable retained fixture exists (both default
  unavailable and no override, or explicit override unusable), with path/cause
  reason; bad override integration run leaves the valid default untouched.
- **Integration through public service entry point:** every synthetic
  end-to-end test runs the actual `RoleEventMigrationTest`, which invokes
  `service.connect` (first migration), `role_events.migrate` (second
  no-op/idempotent migration), restored row/body/checksum/sidecar assertions,
  integrity/foreign-key checks, and source checksum/size assertions on a
  temporary writable copy.

## 6. Limitations, handoff and merge instructions

- **Dependencies:** none on other D assignments. No shared production files or
  schemas are touched; changed paths are exclusively
  `fantasy_projections/test_role_event_revisions.py` (owned by this assignment)
  and the new `fantasy_projections/test_d05_role_event_migration_fixture.py`.
  No collision with other D tracks is expected; apply with
  `git apply implementation/goal-corrective-d05-patch-20261226-010310.diff`
  from the project root.
- **Coordinator rerun checks:** from main (integrated source) with the temporary
  work area absent, run with `FANTASY_PROJECTIONS_BASELINE_DB` unset so the
  default resolves:
  `python -m unittest -v fantasy_projections.test_role_event_revisions.RoleEventMigrationTest`
  must report `ok` (not `skipped`) and exercise
  `data/backups/player-projections-main-backup-20261224-183136.sqlite3`;
  then run `python -m unittest fantasy_projections.test_role_event_revisions fantasy_projections.test_d05_role_event_migration_fixture`
  and the full suite. If the full suite sets `FANTASY_PROJECTIONS_BASELINE_DB`
  to an older pre-C backup (`...20261221-022627.sqlite3`), D05 accepts it as a
  structurally usable pre-C17 fixture; do not point the override at the
  post-C main DB (it is correctly rejected as already containing C17 sidecar
  tables with its path/cause reported). Portable reproduction from main:
  `env -u FANTASY_PROJECTIONS_BASELINE_DB PYTHONPATH=. .venv/bin/python -m unittest -v fantasy_projections.test_role_event_revisions.RoleEventMigrationTest`.
- **Support-file change in the new source manifest:** the coordinator's new D
  integration source manifest must record D05's source delta and support-file
  additions:
  - source files (tree changes): modified `fantasy_projections/test_role_event_revisions.py`
    (`c4837fbfbf8302c21f5fde99dff1ea572875c8b4ba8231b136af3b4d7c43f4e0`) and new
    `fantasy_projections/test_d05_role_event_migration_fixture.py`
    (`88dc16c405b98b70f30722086ea0e2e3a8bcdfdf6b650eda05291a6a6e169254`);
    source file count increases from 282 to 283 and the source tree hash must be
    recomputed.
  - support files added by D05: `implementation/goal-corrective-d05-patch-20261226-010310.diff`
    (SHA-256 `d47078e3206ac3c851cd1fb3a9ad3ed1019003e3abb203aff9274f1587bd6237`)
    and this report `implementation/goal-corrective-d05-restored-role-event-migration-20261226-010310.md`
    (compute its SHA-256 when building the manifest); support file count and
    support tree hash must be updated accordingly.
- **Unresolved limitations:** the migration test still needs a usable retained
  pre-C17 SQLite fixture on disk; if the durable backup is deleted and no valid
  override is supplied it now skips with an explicit path/cause diagnostic
  rather than silently referencing a deleted track. All verification was on
  temporary copies/synthetic fixtures; no real main-database migration or
  production write was performed (main remains post-C migrated and unchanged).
  No network or real-evidence/model claims are involved.

Only the report and patch above were written in main `implementation/`; no main
source, `plan/`, main database, frozen baseline or other-track edits were made.
