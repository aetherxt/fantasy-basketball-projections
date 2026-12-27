# B09 — Portable retained fixtures and cleanup verification

- **Assignment:** B09 — Remove remaining dependency on deleted temporary work paths
  ([brief](../plan/corrective-followup/b09-portable-fixtures.md),
  [audit](audit-corrective-goal-20261223-031327.md)).
- **Generated (UTC):** `2026-12-23T05:42:33Z` (`20261223-054233`).
- **Track (only writable workspace copy):**
  `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-b09-20261223-041941`
- **Frozen baseline (read-only, unchanged):**
  `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-b-20261223-041941`
  — `MANIFEST.sha256` `268/268 OK`; `data/player-projections.sqlite3` SHA-256
  `f98529d907c76bb13e90ce779d888662f7f18790eb7927477d831fdbcaeefff7`
  (`106,082,304` bytes) unchanged.
- **Pinned Python:** `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python`
  with `OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2`.
- **Focused patch:** `implementation/goal-corrective-b09-patch-20261223-054233.diff`
  (`261` lines, `24,274` bytes, SHA-256
  `2d2187c849d32bbdbe9dad04a6acdc1ed22a1ec19816317a50fc46eec05cea3d`).
- **Activation/defaults:** no production module, schema, migration, scoring,
  default-model, constraint, API or activation change. Experimental candidates
  remain inactive and the released default stays active. No network/refresh or
  production-database write was performed.

## 1. Outcome

`test_injury_report_history.py` no longer depends on the removed
`subagent_work/fantasy-projections-baseline-goal-corrective-20261221-022627`
directory or a hard-coded `/home/aether/Documents/fantasy/research` path. It now:

1. resolves the frozen historical baseline using `FANTASY_PROJECTIONS_BASELINE_DB`
   first, then the project-relative durable backup
   `data/backups/player-projections-main-backup-20261221-022627.sqlite3`;
2. checks fixture identity/availability (`77,225,984` bytes, SHA-256
   `28b9d07a1a2c5fe6a1c858c5ba2374b116fd650cbea5a48286b108bc3926a1c7`) before
   accepting a candidate, and skips with an explicit reason when missing,
   unreadable or mismatched;
3. hashes the original read-only by bytes and never opens the original SQLite
   file for writes; schedule reads and migration checks use chmod-600
   `TemporaryDirectory` copies;
4. derives the real research directory portably from
   `sources.WORKSPACE_ROOT / "research" / "week5-lineup-2026-11-16"` (works in
   both main and nested track layouts via the preserved workspace symlinks).

The three previously skipped real tests now execute and pass with the durable
fixture/tool set:

| Test | Result | Dependencies exercised |
| --- | --- | --- |
| `fantasy_projections.test_injury_report_history.InjuryReportHistoryTest.test_restored_baseline_copy_migration_twice_and_historical_reads` | **OK (executed)** | Frozen baseline DB identity (`28b9d07a…`, 77,225,984 bytes); two temporary restored copies; saved schedule 1,230 games / 162 report dates; no external tools. |
| `fantasy_projections.test_injury_report_history.InjuryReportHistoryTest.test_real_report_parser_counts_and_latest_injuries_opt_in` | **OK (executed)** | Frozen baseline DB; real text `research/week5-lineup-2026-11-16/injury-report.txt` (12,855 bytes, SHA-256 `2246e67b7091d8b775d8619db5bdaf9d1e4960a151b876fe2686e44f0624889a`); package player directory via workspace `fantasy-web`; optional real PDF (93,221 bytes, SHA-256 `f32a598536e830d19dbc79ea40ab45ac147f3e335c93005e826e6497ed94b5e2`) and `pdftotext 26.12.0` were present so the `latest_injuries(..., include_edition=True)` block executed. |
| `fantasy_projections.test_injury_report_history.InjuryReportHistoryTest.test_optional_real_a11b_adapter_payload_dedupes_live_parse` | **OK (executed)** | `source_coverage` module; frozen baseline DB; real PDF and text; `pdftotext 26.12.0` (both present so the adapter/live-parse dedupe executed). |

## 2. Files changed and patch

| File | Change | SHA-256 |
| --- | --- | --- |
| `fantasy_projections/test_injury_report_history.py` | Replaced removed baseline/research constants with `_resolve_baseline_db()`/`_baseline_fingerprint()` (override first, durable backup second, identity check, explicit skip reasons), parameterized `_baseline_schedule_games(baseline_db)`, and updated the three real tests to use resolved baseline + temporary copies + portable research path. | `245b51b061b8d38c234491dae94b4dba96d5aca5f9bcbf7d6b2455d02c05b70c` |
| `fantasy_projections/test_ml_scoring_line.py` | Removed the last active test reference to the deleted `fantasy-projections-goal-corrective-shared-20261221-022627` directory; now validates the durable packaged `fixtures/a17a/result_evidence_fixture.json` and the durable package/implementation `a16a` fixture copies. | `1b0afdf10e4f42d408f053216c530535b857cb1d4aab144eabee6debbd4675a5` |
| `README.md` | Documented the `FANTASY_PROJECTIONS_BASELINE_DB` → durable backup test convention, explicit skip behavior, and durable historical-work archive for retired worktrees; corrected stale claims that raw caches/datasets remain in source tracks and that cleanup is pending. | `6044597e16553c4ad79145f0d3f9741ae2c3f78659092919e81fe46ee7a8c0ec` |
| `usage.md` | Clarified pre-cleanup storage snapshot and retired-worktree/archive preservation wording. | `86f63a8160d239ad79ad97aafa9f06dedb76a78cbc45efb8065a4c4eec0ed9e8` |

Apply from the main project root with
`patch -p1 < implementation/goal-corrective-b09-patch-20261223-054233.diff`
after copying the patch from the track. The patch was dry-run/applied to a
baseline copy of the four files and matched the track bytes. No schema,
migration, manifest format or production contract changed.

## 3. Verification

### 3.1 Main-equivalent layout (work tracks absent)

A temporary main-like project copy was built at
`/tmp/opencode/b09-mainlike/fantasy-projections` from the patched package,
with `data/backups/player-projections-main-backup-20261221-022627.sqlite3`
copied in, sibling `research`/`fantasy-web` links, and **no `subagent_work`
tree**. With `FANTASY_PROJECTIONS_BASELINE_DB` unset:

```sh
cd /tmp/opencode/b09-mainlike/fantasy-projections
env -u FANTASY_PROJECTIONS_BASELINE_DB \
  OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
  PYTHONDONTWRITEBYTECODE=1 PYTHONPYCACHEPREFIX=/tmp/opencode/b09-pycache \
  /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python \
  -B -m unittest -v fantasy_projections.test_injury_report_history
```

Result: **Ran 20 tests in 10.865s — OK** (0 failures/errors/skips). The
explicit three-test invocation also returned **Ran 3 tests in 10.847s — OK**.
The durable backup SHA-256 remained `28b9d07a…` before/after; no temp copies
remained outside the temporary test directories.

### 3.2 Track targeted runs

```sh
cd <track>
FANTASY_PROJECTIONS_BASELINE_DB=/home/aether/Documents/fantasy/fantasy-projections/data/backups/player-projections-main-backup-20261221-022627.sqlite3 \
  ... python -B -m unittest -v fantasy_projections.test_injury_report_history
```

Result: **Ran 20 tests in 10.834s — OK**. Also
`fantasy_projections.test_ml_scoring_line`: **Ran 22 tests in 1.773s — OK
(skipped=1)**; the single skip is the pre-existing optional stale
`pit-ml-features-1` real-head artifact check (requires a `pit-ml-features-2`
rebuild; unrelated to B09).

### 3.3 Explicit absent/mismatch skip evidence

With the track default `data/backups`, both the environment override and
durable backup absent, the three tests skip with explicit reasons including:

- `frozen baseline DB unavailable: retained baseline backup missing at <track>/data/backups/player-projections-main-backup-20261221-022627.sqlite3`
- `real local report edition/baseline unavailable: frozen baseline DB unavailable: …`
- `real report/baseline fixtures unavailable: frozen baseline DB unavailable: …`

When an override points to a database with different identity (for example
the newer `f98529d9…` 20261223 baseline), the skip reports the candidate size
and SHA-256 mismatch rather than silently using it.

### 3.4 Full suite and compile

```sh
cd <track>
FANTASY_PROJECTIONS_BASELINE_DB=/home/aether/Documents/fantasy/fantasy-projections/data/backups/player-projections-main-backup-20261221-022627.sqlite3 \
  ... python -B -m unittest $(ls fantasy_projections/test_*.py | sed 's#/#.#g; s#\.py$##')
```

Result: **Ran 1065 tests in 423.862s — OK (skipped=2)**, exit 0. Log copied
to the shared handoff manifest (SHA-256
`f102a206e166915b219886cb57fa26c53708f0f8f105e5c038a3d2e9fb4152f3`).
The only skips are the two known optional stale-legacy real-head checks:

- `test_ml_components_real.RealComponentsIntegrationTests` — stale
  `pit-ml-features-1` artifact rejected; `pit-ml-features-2` rebuild required.
- `test_ml_scoring_line.HeadMinuteOutputsTest.test_real_components_export_independent_minute_rescore`
  — same stale legacy artifact reason.

`py_compile` on both changed Python files: **OK**.

**Track-copy permission note:** the first full-suite run in the track copy
reported six `test_ml_replay_runner` `PermissionError`s because the frozen
baseline copy's `implementation/` files/directories are mode `444/555`, and
`shutil.copytree` preserved those modes into temporary writable test copies.
Main's implementation files are mode `644/755`, so this is a baseline-copy
mode artifact, not a test/path defect. `chmod -R u+w` was applied only to this
track's `implementation/` copy (content hash before/after identical; baseline
left read-only); the six tests and the full suite then passed as above.

## 4. Other active temporary-path dependency audit

| Location | Finding | Disposition |
| --- | --- | --- |
| `test_ml_scoring_line.py` | Optional shared-root cross-check referenced deleted `fantasy-projections-goal-corrective-shared-20261221-022627`; `if exists()` silently skipped it. | Replaced with durable package `a17a` fixture and package/implementation `a16a` fixture checks; deleted shared root removed. |
| `test_input_retention.py`, `test_import_integrity.py` | Already use `FANTASY_PROJECTIONS_BASELINE_DB` override + project-relative durable `20261221-022627` backup. | No change; both ran in full suite with env override. |
| `test_history_window.py`, `test_prospective_sample.py`, `test_readiness.py` | Use project-relative `data/player-projections.sqlite3` read-only temporary copies (history also accepts `A15_BASELINE_DB`/`FANTASY_PROJECTIONS_TEST_DB`). No deleted-track path. | No change; durable main DB path, full suite passes. |
| `test_ml_components_real.py`, `test_ml_replay_runner.py`, `test_source_coverage.py`, `test_lead_calibration.py`, etc. | Remaining mentions are durable project paths, expected read-only artifact checks, temp scratch prefixes (`/tmp/opencode/...` created on demand), or negative-test banned-path strings. No runtime deleted-work-copy input. | No change; two expected stale legacy skips documented above. |
| `source_coverage.py` default report/cache paths | Workspace-relative `research/...` and `data/...` paths resolved from `sources.WORKSPACE_ROOT`; real files exist. | No change; portable in main and track. |
| `implementation/scripts/eval_task7_real_heads.py`, `eval_task8_real_components.py` | Manifest/argument driven; no hard-coded deleted track paths. | No change; replay-runner portability tests pass. |
| `fantasy_projections/fixtures/a03a/export_manifest.json` (`sharedDependencies`) | Historical publication manifest lists paths inside the retired shared directory; current `a03b` package fixture and the archived shared snapshot differ because A03b was later reconciled. No active code/test resolves these paths (only file/SHA256SUMS checks). Exact archived dependency bytes remain recoverable by hash from `implementation/artifacts/historical-work-archive/inventory.json` (`ada4f0aa…`, `2cdc37a0…`, `4a8d9380…`). | Left byte-for-byte as a frozen publication manifest; documented here rather than rewriting its pinned content. |
| `fantasy_projections/fixtures/a11c/readiness_summary.json`, `goal_corrective_a12b/real_audit_summary.json`, `implementation/fixtures/a09d_synthetic_bundle/fixture_summary.json` | Historical/synthetic recorded summaries retain original track/temp path strings (`sharedDir`, `resolvedPath`, `/tmp/opencode/a12b-run/full`). These are recorded outputs, not active inputs; A12b's full dataset was never retained and remains a documented real-evidence blocker. | Left intact; no runtime dependency; documented. |
| Predeclarations, merge/checkpoint/handoff JSONs, `candidate-artifact-copy-manifest-*.json`, archived handoff reports/patches | Retain original track paths/transcripts as historical provenance. Durable copies/archive inventory cover unique content. | Left intact per historical-preservation rule; no current CLI/test requires the deleted paths. |

## 5. Archived report/patch paths and archive hashes

Verified against the main project's durable archive (read-only):

- `plan/next-model-improvements-legacy.md`: **77** links into
  `implementation/archived-corrective-handoffs/` resolve (including **76**
  report/patch links); audit links into that directory also resolve; no
  current plan/audit/README/usage Markdown link targets a deleted
  `subagent_work` track path.
- `implementation/archived-corrective-handoffs/`: **76/76** files match the
  SHA-256 recorded in the historical archive inventory; zero mismatches.
- `implementation/artifacts/historical-work-archive/inventory.json`:
  **10,577** entries verified — **10,565** `archiveMember` entries (all zip
  member hashes match) and **12** `durableBackup` entries (all target hashes
  match); **0** mismatches.
- `completed-work.zip`: **1,341** members, SHA-256
  `d3203e29a2a0ead47115f4d50ed256382145077422c60f91ca9734dd112c6d3c`
  exactly matches `completed-work.zip.sha256`.

Preserved historical reports contain **16** internal Markdown links across
**13** archived reports and **6** internal links across **5** main merged
`goal-corrective-a07/a08/a09*` reports that point to plan briefs with original
track-depth relative paths; these are not report/patch path references and were
left unchanged to preserve archived/merged content and its recorded hashes.

## 6. Preservation and cleanup

Before/after hashes are identical:

- Main DB `data/player-projections.sqlite3`: SHA-256
  `cf735fab082458ae36fab7c4fb4e422d3219eb929bae6722f10d113312b62d31`
  (`106,082,304` bytes), WAL 0 bytes; no production DB/refresh change.
- Main pre-corrective backup
  `data/backups/player-projections-main-backup-20261221-022627.sqlite3`:
  `28b9d07a1a2c5fe6a1c858c5ba2374b116fd650cbea5a48286b108bc3926a1c7`
  (`77,225,984` bytes).
- Main baseline backup `…-20261223-041941.sqlite3`: `f98529d9…` (`106,082,304` bytes).
- Frozen baseline `data/player-projections.sqlite3`: `f98529d9…` unchanged;
  `MANIFEST.sha256` `268/268 OK`; baseline directory remains read-only.
- Track `data` symlink still points to the baseline `data` directory; no
  backup/research source was modified. Baseline/main/plan/shared existing/
  other tracks were not edited.

Temporary copies/logs created for probes (`/tmp/opencode/b09-*`, including
the main-like project mirror, patch-check copy, probe DB copies and pycache)
are removed before handoff; no temporary work copy or production DB artifact
was created under `subagent_work/`. Shared handoff files are limited to unique
`b09` fixtures/manifest paths.

## 7. Integration instructions and remaining blockers

1. Apply the focused patch to main (or integrated copy) with
   `patch -p1 < implementation/goal-corrective-b09-patch-20261223-054233.diff`.
2. From main, run `python -B -m unittest -v fantasy_projections.test_injury_report_history`
   with `FANTASY_PROJECTIONS_BASELINE_DB` unset; the three real fixture tests
   must execute and pass using `data/backups/player-projections-main-backup-20261221-022627.sqlite3`.
   Then rerun the full suite; expected skips remain only the two optional stale
   legacy real-head checks.
3. No blockers remain for B09 engineering work. Real-evidence blockers in the
   audit/active plan (authoritative datasets/calendars/closing/advanced/
   report-edition/decisions/OOF/comparator, future holdout) are unchanged and
   are not affected by this fixture-portability fix.
