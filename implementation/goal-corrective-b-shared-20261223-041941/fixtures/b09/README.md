# B09 fixture portability notes (`20261223-054233`)

Pinned environment: `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python`
with `OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2`.

## Retained historical baseline fixture

Resolution order in `fantasy_projections/test_injury_report_history.py`:

1. `FANTASY_PROJECTIONS_BASELINE_DB` if set and valid.
2. Project-relative `data/backups/player-projections-main-backup-20261221-022627.sqlite3`.

Identity required (both byte size and SHA-256):

- Path in main: `/home/aether/Documents/fantasy/fantasy-projections/data/backups/player-projections-main-backup-20261221-022627.sqlite3`
- Bytes: `77225984`
- SHA-256: `28b9d07a1a2c5fe6a1c858c5ba2374b116fd650cbea5a48286b108bc3926a1c7`
- Archived frozen baseline DB (`f98529d9…`, `106082304` bytes) is a different
  fixture and is rejected by this test with an explicit size/SHA mismatch
  reason.

The original baseline is only read as bytes for hashing/copying; SQLite
operations run on chmod-600 `TemporaryDirectory` copies. Schedule reads use
1,230 games / 162 report dates.

## Real research report fixtures

Portable root: `sources.WORKSPACE_ROOT / "research" / "week5-lineup-2026-11-16"`
(`/home/aether/Documents/fantasy/research/week5-lineup-2026-11-16` from main;
the nested track `subagent_work/research` symlink resolves to the same files).

- `injury-report-2026-11-16-0215ET.pdf`: `93221` bytes, SHA-256
  `f32a598536e830d19dbc79ea40ab45ac147f3e335c93005e826e6497ed94b5e2`
- `injury-report.txt`: `12855` bytes, SHA-256
  `2246e67b7091d8b775d8619db5bdaf9d1e4960a151b876fe2686e44f0624889a`
- `pdftotext`: `/usr/sbin/pdftotext`, version `26.12.0`
- Player names: workspace `fantasy-web` source resolvable by `sources.player_directory()`.

Neither research nor backup files were modified.

## Exact three real tests and dependencies

| Test | Status in main-equivalent layout (no `subagent_work`, env unset) | Actual dependencies present |
| --- | --- | --- |
| `fantasy_projections.test_injury_report_history.InjuryReportHistoryTest.test_restored_baseline_copy_migration_twice_and_historical_reads` | OK | Frozen baseline DB identity above; two temporary restored copies; 1,230 saved schedule games / 162 report dates. |
| `fantasy_projections.test_injury_report_history.InjuryReportHistoryTest.test_real_report_parser_counts_and_latest_injuries_opt_in` | OK | Frozen baseline DB; real text fixture; workspace player names; real PDF + `pdftotext` present, so the opt-in `latest_injuries(..., include_edition=True)` block also ran. |
| `fantasy_projections.test_injury_report_history.InjuryReportHistoryTest.test_optional_real_a11b_adapter_payload_dedupes_live_parse` | OK | `source_coverage` module; frozen baseline DB; real PDF + text; `pdftotext`. |

Main-equivalent verification: `/tmp/opencode/b09-mainlike/fantasy-projections`
(patched package copy with `data/backups/...20261221-022627.sqlite3`, sibling
`research`/`fantasy-web` links, **no `subagent_work`**), env override unset:
full `test_injury_report_history` **20/20 OK in 10.865s**; explicit three
tests **3/3 OK in 10.847s**.

Track verification with
`FANTASY_PROJECTIONS_BASELINE_DB=/home/aether/Documents/fantasy/fantasy-projections/data/backups/player-projections-main-backup-20261221-022627.sqlite3`:
`test_injury_report_history` **20/20 OK in 10.834s**; full suite **1065
tests OK in 423.862s (skipped=2)**. The two skips are the pre-existing
optional stale `pit-ml-features-1` real-head checks in
`test_ml_components_real.RealComponentsIntegrationTests` and
`test_ml_scoring_line.HeadMinuteOutputsTest.test_real_components_export_independent_minute_rescore`;
they require a `pit-ml-features-2` rebuild, not deleted paths.

## Skipped reasons when fixtures are genuinely absent

With both override and track-relative durable backup absent:

- `frozen baseline DB unavailable: retained baseline backup missing at <track>/data/backups/player-projections-main-backup-20261221-022627.sqlite3`
- `real local report edition/baseline unavailable: frozen baseline DB unavailable: …`
- `real report/baseline fixtures unavailable: frozen baseline DB unavailable: …`

With an override whose identity mismatches (for example the 20261223
baseline `f98529d9…`), the skip names the candidate size/SHA-256 mismatch and
also reports the missing retained backup.

## Other active path audit

- `test_ml_scoring_line.py` no longer references the deleted
  `fantasy-projections-goal-corrective-shared-20261221-022627` directory; it
  checks durable packaged `fixtures/a17a/result_evidence_fixture.json` and
  package/implementation `a16a` fixtures.
- `test_input_retention.py` and `test_import_integrity.py` already use the
  `FANTASY_PROJECTIONS_BASELINE_DB` + durable backup convention.
- `test_history_window.py`, `test_prospective_sample.py`,
  `test_readiness.py` use project-relative `data/player-projections.sqlite3`
  read-only copies (no deleted-track path); full suite passes.
- `source_coverage.py` defaults and runner scripts use workspace-relative or
  manifest-driven durable paths; no active deleted-track runtime input.
- Historical/frozen records left intact and documented in the B09 report:
  `fixtures/a03a/export_manifest.json` sharedDependencies (exact archived
  shared bytes recoverable by hash in historical-work-archive inventory),
  `fixtures/a11c/readiness_summary.json`, `goal_corrective_a12b/real_audit_summary.json`
  (A12b full dataset genuinely absent), `implementation/fixtures/a09d_synthetic_bundle/fixture_summary.json`,
  predeclarations/merge-checkpoint/handoff/copy manifests, and archived
  handoff reports. None is an active runtime input.

## Archive and handoff references

- B09 report (track): `fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-b09-20261223-041941/implementation/goal-corrective-b09-portable-fixtures-20261223-054233.md`
  SHA-256 `0f21ebbddf9d9af1939af61fe686535f833828b9c162042f8c7ce1de9ddb4313`.
- Focused patch (track): `…/implementation/goal-corrective-b09-patch-20261223-054233.diff`
  SHA-256 `2d2187c849d32bbdbe9dad04a6acdc1ed22a1ec19816317a50fc46eec05cea3d`.
- Full details, archive verification counts/hashes, preservation hashes and
  integration instructions are in those two files and in shared
  `manifest/b09-fixture-portability-20261223-054233.json`.
