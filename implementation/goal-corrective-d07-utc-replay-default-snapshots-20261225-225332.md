# D07 — Use canonical UTC order for replay defaults and snapshot selection

**Assignment:** D07 ([corrective goal D roadmap](../plan/next-model-improvements.md) lines 60–64; [dispatch brief](goal-corrective-d-dispatch-brief-20261225-181422.md); [audit finding](audit-pre-fix-release-replay-20261225-044641.md#d07--default-replay-grading-cutoff-uses-lexical-snapshot-and-appearance-order)).
**Status:** implementation complete in isolated track; no main source/plan edits; no candidate activation.
**Baseline:** `fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-d-20261225-181422`, run stamp `20261225-181422`, source tree SHA-256 `06697e766a6374be93e3655c5ffb99e4ddad8584ca7fd5cb6f9cc7c8a43f36dd`, plan SHA-256 `6cc08c85175fe881e3dec80a80f9b50f1386d06a0ad0868242137db95885d178`.
**Track:** `fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-d07-20261225-181422`.
**Focused patch:** `implementation/goal-corrective-d07-patch-20261225-225332.diff` (SHA-256 `8d68e2051d9b0f3967d9486f431ae597d2f18ec427f7ac5c1271a2323753b3c0`; 4 changed files: 3 modified source files + 1 new test module).

## 1. Scope and defect fixed

Before D07, three selection paths compared stored timestamp text instead of actual UTC instants:

- `replay_labels.default_grade_cutoff` used SQL `MAX(issued)` on `snapshots`, then SQL `MAX(known_from)` on `appearances`, then `appearance_revisions`. A snapshot at `2026-12-01T12:00:00+00:00` (noon UTC) lost to `2026-12-01T13:00:00+02:00` (11:00 UTC, lexically later), so the default replay grading cutoff was 11:00 UTC and an outcome first visible at 11:30 UTC was wrongly excluded from default replay labels while explicit noon included it. The same lexical maximum affected the appearance and appearance-revision fallbacks; a malformed current appearance timestamp (`not-a-timestamp`) instead crashed normalization after being selected as the SQL maximum.
- `final_coverage._priority_context` selected `SELECT issued, body FROM snapshots ORDER BY issued DESC LIMIT 24` before parsing. With 24 older offset-spelled rows (`2026-12-02T..+05:00`) and a genuinely newest UTC row (`2026-12-01T23:00:00+00:00`), the newest actual instant was excluded from the 24-row snapshot priority context, so its game/player priority fell back to lower ordinary classes.
- `absence_pilot.load_store` selected `ORDER BY issued DESC LIMIT 1` before parsing. The 11:00 UTC offset row was returned as `snapshotIssued` instead of noon UTC.

Observed before (frozen baseline) using the synthetic probe `/tmp/opencode/d07-repro.py`:

```bash
cd /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-d-20261225-181422
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python \
  /tmp/opencode/d07-repro.py "$PWD"
```

```text
SNAPSHOT_CUTOFF {"value": "2026-12-01T11:00:00+00:00", "raw": null, "source": "latest_snapshot_issued"}
EXPLICIT_CUTOFF 2026-12-01T12:00:00+00:00
APPEARANCE_FALLBACK {"value": "2026-12-01T11:00:00+00:00", "source": "latest_recorded_appearance_known_from"}
REVISION_FALLBACK ERROR ValueError Invalid isoformat string: 'not-a-timestamp'
REPLAY_INCLUSION {"defaultCutoff": "2026-12-01T11:00:00+00:00", "defaultStatus": "unavailable", "explicitStatus": "authoritative"}
FINAL_COVERAGE_NEWEST_IN_CONTEXT False True
ABSENCE_SNAPSHOT_ISSUED 2026-12-01T13:00:00+02:00
```

Expected/after (isolated track, same probe):

```text
SNAPSHOT_CUTOFF {"value": "2026-12-01T12:00:00+00:00", "raw": "2026-12-01T12:00:00+00:00", "source": "latest_snapshot_issued"}
EXPLICIT_CUTOFF 2026-12-01T12:00:00+00:00
APPEARANCE_FALLBACK {"value": "2026-12-01T12:00:00+00:00", "source": "latest_recorded_appearance_known_from"}
REVISION_FALLBACK {"value": "2026-12-01T12:00:00+00:00", "source": "latest_appearance_revision_known_from"}
REPLAY_INCLUSION {"defaultCutoff": "2026-12-01T12:00:00+00:00", "defaultStatus": "authoritative", "explicitStatus": "authoritative"}
FINAL_COVERAGE_NEWEST_IN_CONTEXT True True
ABSENCE_SNAPSHOT_ISSUED 2026-12-01T12:00:00+00:00
```

Implemented: all three paths now reuse the existing shared `utc_order` canonical parser/order helpers (no duplicate parser, no schema change). `replay_labels.default_grade_cutoff` selects from parsed UTC instants and preserves the original stored timestamp text in the result; `final_coverage` orders snapshot keys before applying the 24-row limit and retrieves each body with the original stored `(league, roster, issued)` key; `absence_pilot` returns the original stored `issued` identity of the newest valid snapshot. Explicit cutoffs keep their existing normalization/error behavior; date-only stored values keep their existing conservative end-of-day non-authoritative normalization semantics. Blank/malformed stored timestamps are skipped rather than promoted, ties are deterministic, and all-invalid/empty inputs preserve existing diagnostic fallbacks.

## 2. Changed files

| Path (relative to track root) | Change |
| --- | --- |
| `fantasy_projections/replay_labels.py` | Added `CUTOFF_SELECTION_CONTRACT_VERSION = "d07-utc-cutoff-selection-1"`, `utc_order` import, and `_latest_stored_timestamp`; rewrote `default_grade_cutoff` source selection to canonical UTC order for snapshots, appearances, appearance revisions and schedule fallback; added additive `rawValue`, `selectionContractVersion`, `invalidTimestampCounts` diagnostics; preserved explicit cutoff behavior. |
| `fantasy_projections/final_coverage.py` | Added `utc_order` import, `SNAPSHOT_CONTEXT_LIMIT = 24`, and `_recent_snapshot_context_rows`; `_priority_context` now selects the newest 24 valid snapshots after UTC parsing and retrieves bodies using original stored keys; malformed rows are skipped and all-invalid/empty inputs yield an ordinary empty snapshot context. |
| `fantasy_projections/absence_pilot.py` | Added `utc_order` import; `load_store` snapshot selection now fetches all matching snapshot `issued` values (no SQL `ORDER BY ... LIMIT 1`), orders valid values by parsed UTC instant descending with deterministic stored-text tie-break, returns the original stored `issued` identity as `snapshotIssued`, and skips malformed values. |
| `fantasy_projections/test_d07_utc_cutoff_snapshots.py` (new) | 9 focused regressions covering default cutoff snapshots/appearance/revision fallback, explicit-cutoff equivalence, replay inclusion, aliases/ties, malformed/date-only/missing inputs, final-coverage 24-row selection and diagnostics, absence-pilot selection/filter/limit, and a temporary restored-backup fixture. |

No fixture files, `openapi.json`, plan files, main source, main DB or other-track files were changed. No schema tables/columns or migrations were added.

## 3. Implementation contract

- **Cutoff selection contract:** `replay_labels.CUTOFF_SELECTION_CONTRACT_VERSION = "d07-utc-cutoff-selection-1"`. `default_grade_cutoff` keeps its existing preference order and `source` identifiers: `explicit_grade_cutoff`, `latest_snapshot_issued`, `latest_recorded_appearance_known_from`, `latest_appearance_revision_known_from`, `schedule_known_from`, `execution_clock_fallback`.
- **Additive cutoff result fields:** `rawValue` is the original stored timestamp text (or explicit value; `None` for execution-clock fallback) and `invalidTimestampCounts` has keys `snapshots`, `appearances`, `appearance_revisions`, `schedule` counting skipped blank/malformed stored values. `selectionContractVersion` records the selection contract. Existing fields (`value`, `boundary`, `effective`, `dateOnly`, `semantics`, `authoritativeCutoff`, `source`, `approximationLabels`) are unchanged in meaning.
- **Ordering/tie semantics:** valid values are ordered by parsed UTC instant descending using `utc_order.parse_instant` / `utc_order.sort_rows_by_timestamp`; equivalent UTC aliases tie deterministically by descending stored text; the selected original stored identity is preserved (not rewritten).
- **Date-only:** parsed at UTC midnight for ordering; the selected raw date-only text is still passed through `normalize_grade_cutoff`, so it retains existing conservative end-of-day, `dateOnly=True`, `authoritativeCutoff=False` semantics.
- **Malformed/missing:** blank or unparseable stored timestamps never win and are never selected; `default_grade_cutoff` skips them, counts them, and falls through to the next source or execution-clock fallback without raising. Explicit malformed cutoffs still raise as before. `final_coverage._recent_snapshot_context_rows(db, limit=24)` skips invalid rows and returns `[]` when none are valid (priority selection falls back to ordinary no-snapshot behavior). `absence_pilot.load_store` returns `snapshotIssued=None` when no valid snapshot exists (including missing table/empty/all malformed).
- **Snapshot identity/retrieval:** `final_coverage` selects keys `(league, roster, issued)` in UTC order and fetches bodies with the original stored key values; `absence_pilot` returns the original stored `issued` string in `snapshotIssued`; `replay_labels` exposes the original stored value in `rawValue` while using canonical `value` for cutoff comparison.
- **Schema/migration:** none added; existing `snapshots`, `appearances`, `appearance_revisions` columns and rows are read only. `utc_order` is reused from the existing baseline module (C22); no new shared contract/fixture version is required.

## 4. Verification commands and results

All commands used pinned Python `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python` with `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.` from the track root, unless noted.

- **Static compile:** `python -m py_compile fantasy_projections/replay_labels.py fantasy_projections/final_coverage.py fantasy_projections/absence_pilot.py fantasy_projections/test_d07_utc_cutoff_snapshots.py` → `PY_COMPILE_OK`.
- **New focused regression module:** `python -m unittest fantasy_projections.test_d07_utc_cutoff_snapshots -v` → `Ran 9 tests in 31.311s — OK` (9/9 pass; includes synthetic fixture tests and one optional restored-backup temporary-copy test).
- **Closest directly related existing modules (batch 1):** `python -m unittest fantasy_projections.test_d07_utc_cutoff_snapshots fantasy_projections.test_replay_labels_c16b fantasy_projections.test_final_coverage fantasy_projections.test_c16c_replay_scoring_evidence` → `Ran 61 tests in 36.802s — OK` (all pass; covers `replay_labels` adapter, final coverage priority/backlog, absence storage consumer).
- **Related cutoff/replay/completion batch (batch 2):** `python -m unittest fantasy_projections.test_c16a_form_weekly_replay fantasy_projections.test_retention_utc fantasy_projections.test_c15a_history_participation fantasy_projections.test_c09_final_completion` → `Ran 53 tests in 16.050s — OK` (all pass).
- **Form replay/readiness batch (batch 3):** `python -m unittest fantasy_projections.test_form_replay fantasy_projections.test_readiness` → `Ran 43 tests in 12.873s — FAILED (failures=1, skipped=1)`. The single failure is `test_form_replay.ReplayRunnerTest.test_run_replay_short_circuits_unavailable_holdout_without_fitting` asserting `report["predeclaration"]["sha256Matches"]`; the identical test fails identically when run against the unmodified frozen baseline track root (checked), so it is a pre-existing frozen-track fixture-path failure unrelated to D07. `test_readiness` and all other tests in the batch passed.
- **Patch generation:** `python3 .../subagent_work/d-goal-tools/make_patch.py <baseline> <track> implementation/goal-corrective-d07-patch-20261225-225332.diff` → `wrote ... (40955 bytes); 4 changed files` (`absence_pilot.py`, `final_coverage.py`, `replay_labels.py` modified; `test_d07_utc_cutoff_snapshots.py` added).
- **Patch apply check on fresh baseline copy:** copied baseline to `/tmp/opencode/d07-applycheck`, ran `git apply --check <patch>` → exit 0 (no output); `git apply <patch>` → succeeded; `diff -r --exclude=__pycache__ /tmp/opencode/d07-applycheck <track>` → `DIFF_MATCHES_TRACK`.
- **Patch SHA-256:** `8d68e2051d9b0f3967d9486f431ae597d2f18ec427f7ac5c1271a2323753b3c0`.
- **Main DB/backup integrity:** main DB `data/player-projections.sqlite3` SHA-256 `f548e75e8bcf843764383670bcb01f878059915d5e4576bc40f0d13901cf01b3` and backup `data/backups/player-projections-main-backup-20261224-183136.sqlite3` SHA-256 `0b3f8b7a8205bc03312904da81fcfafc675606450a8d447ca5ff39330f621987` — both match the baseline manifest and were not modified by D07; restored test used a temporary copy only.

## 5. Regression coverage

- **Ordinary path:** noon UTC snapshot vs `13:00+02:00` (11:00 UTC) snapshot → default cutoff is noon, `rawValue` keeps stored identity, source `latest_snapshot_issued`; explicit noon cutoff yields identical normalized cutoff fields and identical authoritative replay label for an outcome first visible at `11:30:00+00:00` between the two instants; explicit 11:00 cutoff excludes that outcome (`LABEL_KNOWN_AFTER_GRADE_CUTOFF`); explicit offset alias normalizes to noon.
- **Fallback appearance evidence:** `appearances` fallback selects noon from noon vs offset 11:00; `appearance_revisions` fallback selects noon and skips a malformed current appearance and a lexically maximal malformed revision; `invalidTimestampCounts` reports skipped rows.
- **Equivalent UTC aliases/ties:** `12:00Z` vs `13:00+01:00` (same noon instant) select the canonical instant with deterministic raw-text tie-break and preserve the selected original stored text; tested in default cutoff snapshots, appearance fallback, final-coverage context and absence-pilot selection.
- **Malformed/date-only/missing inputs:** malformed snapshot/appearance/revision/schedule values never promoted or crash; date-only stored value ordered at UTC midnight and normalized with conservative end-of-day non-authoritative contract; absent DB/empty tables/all-malformed inputs preserve execution-clock fallback with diagnostics; explicit date-only/malformed behavior unchanged.
- **SQL limits changed:** final-coverage 24 snapshot limit tested with 24 older lexically high offset rows plus 4 genuinely newest UTC rows (newest included, oldest actual excluded, malformed skipped, original keys preserved) and through `_priority_context`, `_priority_for_game` and `sync_schedule_coverage` backlog integration; absence-pilot single-snapshot selection tested with 24 older offset rows plus newest UTC row and malformed row, plus league/roster filtering and missing/all-malformed diagnostics.
- **Restored fixture with existing records:** temporary copy of retained backup `data/backups/player-projections-main-backup-20261224-183136.sqlite3` (or `FANTASY_PROJECTIONS_BASELINE_DB`) with synthetic noon/offset snapshots, synthetic appearance known at `11:30Z`, verified default cutoff noon, explicit-cutoff equality, authoritative replay inclusion versus early cutoff exclusion, and newest snapshot context selection; main DB/backup hashes unchanged.

## 6. Limitations, handoff and merge instructions

- **Dependencies:** uses existing baseline `utc_order` (C22). D07 is an input-stage assignment: merge before D01a integration checks per roadmap merge sequence (§2) and coordinate with D12 (publication availability/snapshot selection), D16 (snapshot resolver), D09 (read-only snapshot/evidence reads) and D01b (replay/refresh consumers) so their snapshot/cutoff contracts preserve the original stored snapshot IDs and canonical UTC ordering. No dependency on another D assignment's code is required for this patch.
- **Shared-file collision points:** `replay_labels.py` hunk is localized to imports/constant and `default_grade_cutoff` plus new `_latest_stored_timestamp` helper near lines 4910–5035 (keep any D12/D16/D01b label/cutoff changes around it). `final_coverage.py` hunk is localized to import, `SNAPSHOT_CONTEXT_LIMIT`/`_recent_snapshot_context_rows`, and the snapshot loop inside `_priority_context` around lines 2763–2829; preserve D31/D32/D33/D34/D35 changes elsewhere in the file. `absence_pilot.py` hunk is localized to import and the snapshot selection block in `load_store` around lines 365–384; preserve C24 scope arguments/filters and any D08/D09 customizations around it. No shared contract/fixture file or manifest change is needed from D07; integration coordinator should reconcile function-level hunks and rerun the tests below.
- **Coordinator rerun:** rerun `fantasy_projections.test_d07_utc_cutoff_snapshots` plus `test_replay_labels_c16b`, `test_final_coverage`, `test_c16c_replay_scoring_evidence`, `test_c16a_form_weekly_replay`, `test_c15a_history_participation`, `test_c09_final_completion`, `test_retention_utc`, `test_readiness`, and `test_form_replay` (verify the pre-existing `predeclaration.sha256Matches` failure against baseline), then the full suite and repaired/restored DB checks in dependency order.
- **Portable reproduction command (integrated root):**
  `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. FANTASY_PROJECTIONS_BASELINE_DB=/home/aether/Documents/fantasy/fantasy-projections/data/backups/player-projections-main-backup-20261224-183136.sqlite3 /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python -m unittest fantasy_projections.test_d07_utc_cutoff_snapshots -v` → expected `Ran 9 tests ... OK`. For the targeted restored-DB case, run `... -m unittest fantasy_projections.test_d07_utc_cutoff_snapshots.SnapshotSelectorUtcTest.test_restored_backup_cutoff_and_replay_inclusion_with_synthetic_rows -v`.
- **Limitations:** all new regression data are synthetic contract fixtures except the temporary restored backup copy; no real predictive validation, fit, candidate selection or activation was performed. The restored-backup test takes ~30 s on the retained 106 MB backup because three snapshot/replay label resolutions traverse existing legacy tables; it is skipped only if neither `FANTASY_PROJECTIONS_BASELINE_DB` nor the retained backup exists. Other non-snapshot raw SQL timestamp orderings outside D07's owned functions (e.g. `final_coverage` revision/backlog queries and other modules noted by C22) were reviewed but intentionally left unchanged for their owners. Malformed stored appearance revision timestamps encountered by `absence_pilot.load_store`'s appearance-version normalization were not altered beyond the owned snapshot selector; the default cutoff fallback is explicitly hardened and covered.
- **Docs/ownership note:** only this report and the focused patch above were written in main `implementation/`; no main source, `plan/`, main database/backups, frozen baseline or other-track edits were made.
