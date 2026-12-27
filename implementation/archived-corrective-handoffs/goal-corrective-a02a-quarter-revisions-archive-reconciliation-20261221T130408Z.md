# A02a — Quarter revisions and archive reconciliation

**Assignment:** Corrective goal A02a — persist/verify quarter/period evidence, revision provenance, archive reconciliation, backfill/audit, and the additive persistence seam for A13a/A01.
**Track:** `fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-a02a-20261221-022627`
**Baseline:** `fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-20261221-022627`
**Report UTC:** `2026-12-21T13:04:08Z`
**Patch:** `implementation/goal-corrective-a02a-patch-20261221T130408Z.diff` (SHA-256 `e8b75aa40ac9e5f68b79c249a91e6f8be07ce89e77f847465fc9379d49da2da3`, 2,725 lines)

## 1. Scope and outcome

Implemented without changing defaults, scoring, constraints, activation status, or the existing appearance schema:

- Verified quarter/period extraction on archive played rows in `sources.py`, with independent groups:
  - `quarter` = four regulation exposure/shooting cells + separate overtime aggregate cell at index 4;
  - `periodCounts` = six non-shot count vectors (`oreb`, `dreb`, `ast`, `stl`, `blk`, `tov`);
  - static `periodEvidence` metadata with `featureVersion = "quarter-period-1"` and explicit statuses `verified|partial|missing|rejected` (no timestamps inside the feature body).
- Added `periods.py` as the additive validation/merge/coverage/audit seam, including `PERSISTENCE_HOOK` for A13a/A01.
- Made appearance writes merge-aware and savepoint-protected; archive imports save period metadata/coverage and closing evidence atomically; existing legacy archive metadata keys stay intact.
- Added read-only `period_audit`/`closing_audit["periods"]` and targeted `backfill_period_evidence` that appends observation-time revisions without touching unrelated fields or archive metadata.
- Added `period-audit` and `period-backfill` CLI commands with timezone-aware `--now`.
- Added `test_periods.py` (9 tests) covering old snapshots, as-of boundaries, repeat/corrected imports, missing vs observed zero, overtime, partial/rejected stints, trades, backfill modes, rollback, archive completeness, refresh/CLI, and merge edges.

No migration was required; the existing `appearances`, `appearance_revisions`, `appearance_coverage`, `closing_evidence`, `inputs`, and related tables remain the persistence boundary.

### Baseline identity

- Baseline DB: `.../fantasy-projections-baseline-goal-corrective-20261221-022627/data/player-projections.sqlite3`
- Baseline DB SHA-256: `28b9d07a1a2c5fe6a1c858c5ba2374b116fd650cbea5a48286b108bc3926a1c7`
- Size: `77,225,984` bytes (unchanged before/after; verified again after cleanup).
- Baseline `MANIFEST.sha256` SHA-256: `05a1100e64d639bfb805c05d0f00ef6da3c65a05b1153af01002c823c3d9092f`
- Baseline `BASELINE.json` SHA-256: `e07b5ce853b1218a3401e028777a3eeeb2229dedcb03ffd9f2ab563bef60ae1a`
- Shared A01a package read-only: contract SHA-256 `12f3f272e61f5f38ea2a7d9936b9dc9eaefce6850fd2db96167bb20f393ca583`; manifest SHA-256 `671de7a6428843707cff98436e591d0e362a65ac962fcba08f373909bde3ae08`. No A13a handoff was present in the shared directory at report time.
- Pinned Python: `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python` (3.14.10), with `OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2`.

## 2. Before/after reproduction

All DB writes/imports/migrations/tests were performed on temporary copies under `/tmp/opencode/a02a-*`; the baseline/track `data/player-projections.sqlite3` symlink target was never written and the original hash stayed `28b9d07a…`.

### Before (baseline DB, read-only audit)

| Measure | Current `appearances` | `appearance_revisions` |
|---|---:|---:|
| Rows | 42,546 | 70,010 |
| Played rows | 35,084 | 70,010 |
| Rows with `quarter` | 34,926 | 69,852 |
| Rows with `periodCounts` | 34,926 | 0 |
| `periodEvidence` rows | 0 | 0 |
| Quarter status | verified 34,926 / missing 158 | verified 69,852 / missing 158 |
| Count status | verified 34,055 / partial 871 / missing 158 | missing 70,010 |
| OT rows / games | 888 / 69 | 1,776 / 69 |
| Date range | 2025-10-21 .. 2026-12-15 | 2025-10-21 .. 2026-12-15 |
| Known-from range | `""` .. `2026-12-16T12:30:02+00:00` | `""` .. `2026-12-16T11:25:07+00:00` |

Baseline table counts: `appearances 42,546`, `appearance_revisions 70,010`, `appearance_coverage 42,546`, `team_games 3,224`, `closing_evidence 0`, `inputs 11`, `snapshots 10`.

Baseline archive metadata (`periodFeatureVersion`, `periodSource`, `periodCoverage` all null; `periodArchiveComplete=false`):

- `archive:2026`: rows 32,167, quarterRows 26,648, periodCountRows 26,648, through `2026-04-12`.
- `archive:2027`: rows 10,379, quarterRows 8,278, periodCountRows 8,278, through `2026-12-15`.

Before this change, extraction wrote raw `quarter`/`periodCounts` arrays without per-group verification/status/reason provenance, archive metadata could not prove period completeness, period-only backfill did not exist, and appearance merge writes could replace an old row with an incoming row that had missing/unreconciled period data instead of preserving independently verified groups. Baseline revisions contained no `periodCounts` and no period evidence.

### After (temp restored copy + real archive, full import at `2026-12-21T12:00:00+00:00`)

Command shape (pinned venv, local parquet archive):

```bash
cd <track>
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
PY=/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python
$PY - <<'PY'
from datetime import datetime, timezone
from pathlib import Path
from fantasy_projections import service
db = service.connect('/tmp/opencode/a02a-real/full.sqlite3')
now = datetime(2026, 12, 21, 12, 0, tzinfo=timezone.utc)
reports, states = service._import_archive(
    db, (2026, 2027), now, Path('/tmp/opencode/a02a-archive'), True, same_day_finals=set())
PY
```

Real restored-DB full-import coverage (`availableFrom=2026-12-21T12:00:00+00:00`):

| Metric | 2026 archive | 2027 archive |
|---|---:|---:|
| Total rows | 32,167 | 11,421 |
| Played rows | 26,649 | 9,311 |
| Quarter rows (verified) | 26,648 (26,648 verified, 1 rejected) | 9,262 (9,262 verified, 49 rejected) |
| Period-count rows | 26,649 (25,923 verified, 726 partial) | 9,276 (9,102 verified, 174 partial, 35 rejected) |
| `periodEvidence` rows | 26,649 | 9,311 |
| Stat rows | ast 26,105, blk 26,619, dreb 26,495, oreb 26,500, stl 26,649, tov 26,647 | ast 9,192, blk 9,268, dreb 9,234, oreb 9,232, stl 9,262, tov 9,255 |
| OT rows / games | 687 / 54 | 225 / 17 |
| Reason counts | invalid_rebound_credit 298, period_count_total_mismatch 581, quarter_shot_totals_mismatch 1 | invalid_rebound_credit 64, period_count_total_mismatch 149, quarter_shot_totals_mismatch 14, stint_duration_mismatch 70 |
| Date range / through | 2025-10-21 .. 2026-04-12 | 2026-10-20 .. 2026-12-20 |
| Closing evidence | 26,648 rows, 1,230 games reconciled, 54 OT games | 9,151 rows, 423 games (417 reconciled, 6 rejected), 16 OT games |

Note: legacy 2026 metadata recorded 26,648 periodCountRows; the new extraction correctly reports 26,649 played rows with independently verified counts on all of them, while one row's quarter shooting fails validation (hence 26,648 quarter rows and 1 rejected quarter). The 2027 archive now includes dates through `2026-12-20` (baseline stopped at `2026-12-15`): +876 played rows and +1,042 total rows versus baseline (the 876 match the backfill `skippedMissingExisting` count).

Full-import current/revision/archive audit after import:

- Current: rows `43,588`, played `35,960`, quarterRows `35,910`, periodCountRows `35,925`, evidenceRows `35,960`, currentFeatureRows `35,960`, OT `912` rows / `71` games; quarter statuses verified `35,910` / rejected `50`; count statuses verified `35,025` / partial `900` / rejected `35`; reasons invalid_rebound_credit `362`, missing_period_count_stat `210`, period_count_total_mismatch `730`, quarter_shot_totals_mismatch `15`, stint_duration_mismatch `70`; date range `2025-10-21..2026-12-20`; known-from `"" .. 2026-12-21T12:00:00+00:00`; `closing_evidence` `1,653`.
- Revisions: rows/distinct `105,094` (= baseline 70,010 + 35,084 old bodies moved to revisions), rowsWithQuarter `104,778`, rowsWithPeriodCounts `34,926`, date range `..2026-12-15`, known-from range `"" .. 2026-12-16T12:30:02+00:00`; revisions carry prior bodies without new period evidence.
- Archives: both `archive:2026` and `archive:2027` now `periodArchiveComplete=true` with `periodFeatureVersion=quarter-period-1`, `periodSource=billmill-nba-archive:game_events+game_rotations+player_game_logs`, and full `periodCoverage` (including `availableFrom`).
- Repeat full import at the same observation (`now=2026-12-21T12:00:00+00:00`): status `ok`, current rows still `43,588`, revisions still `105,094` — byte-identical idempotence, no spurious revision.

### After (targeted period backfill on separate restored copy, `--now 2026-12-21T12:30:00+00:00`)

```bash
$PY - <<'PY'
from datetime import datetime, timezone
from pathlib import Path
from fantasy_projections import service
db = service.connect('/tmp/opencode/a02a-real/backfill.sqlite3')
report = service.backfill_period_evidence(
    db, archive_dir=Path('/tmp/opencode/a02a-archive'),
    now=datetime(2026, 12, 21, 12, 30, tzinfo=timezone.utc))
PY
```

Backfill totals:

- `archiveRows 43,588`, `playedRows 35,960`, `matchedRows 35,084` (all baseline played rows: 2026 `26,649` + 2027 `8,435`).
- `wouldPatchRows 35,045`, `patchedRows 35,045`, `unchangedRows 0`.
- `skippedMissingExisting 876` (new Dec 16–20 rows not in the restored DB), `skippedBoxLineMismatch 4`, `skippedMissingEvidence 35`, `skippedUnreadable 0`, `skippedOutOfOrder 0`.
- 2026: patched `26,649`; verifiedQuarter `26,648`, verifiedCounts `25,923`, partialCounts `726`, rejectedQuarter `1`.
- 2027: matched `8,435`, patched `8,396`; verifiedQuarter `8,385`, verifiedCounts `8,248`, partialCounts `148`, rejectedQuarter `11`; skipped missing-existing `876`, box mismatch `4`, missing evidence `35`.
- Totals: verifiedQuarter `35,033`, verifiedCounts `34,171`, partialCounts `874`, rejectedQuarter `12`.

Post-backfill audit:

- Current: rows `42,546`, played `35,084`, quarterRows `35,037`, periodCountRows `35,049`, evidenceRows `35,045`, currentFeatureRows `35,045`, OT `900` rows / `70` games; quarter statuses verified `35,037` / rejected `12` / missing `35`; count statuses verified `34,175` / partial `874` / missing `35`; reasons invalid_rebound_credit `354`, period_count_total_mismatch `705`, quarter_shot_totals_mismatch `12`; date range `2025-10-21..2026-12-15`; known-from range `"" .. 2026-12-21T12:30:00+00:00`.
- Revisions: rows `105,055` (= baseline 70,010 + 35,045 appended prior bodies), rowsWithQuarter `104,774`, rowsWithPeriodCounts `34,922`, known-from range `"" .. 2026-12-16T12:30:02+00:00`; earlier origins resolve the pre-backfill bodies.
- Archive metadata was intentionally not modified by backfill: still legacy (`periodFeatureVersion`/`periodSource` null, `periodArchiveComplete=false`, old `quarterRows`/`periodCountRows`) — a caller must run the full archive import/refresh path to refresh archive metadata and add the 876 newer rows.
- Second backfill dry run: `wouldPatchRows 0`, `unchangedRows 35,045`, `skippedMissingExisting 876`, `skippedBoxLineMismatch 4`, `skippedMissingEvidence 35` — idempotent.
- Per-season current arrays after backfill: 2026 played `26,649`, periodFeatureRows `26,649`, countsArrays `26,649`; 2027 played `8,435`, periodFeatureRows `8,396` (8385 verified + 11 rejected), countsArrays `8,400` and quarterArrays `8,389` include 4 box-mismatch rows that retain their prior legacy arrays without new evidence metadata. Audit folds those legacy arrays in by fallback, yielding the current totals above (verified quarter `35,037` / rejected `12` / missing `35`; verified counts `34,175` / partial `874` / missing `35`).

## 3. Implementation map

### `fantasy_projections/periods.py` (new, additive seam)

- Constants: `PERIOD_FEATURE_VERSION = "quarter-period-1"`, `PERIOD_SOURCE = "billmill-nba-archive:game_events+game_rotations+player_game_logs"`, `PERIOD_COUNTS`, `QUARTER_CELLS=5`, `EXPOSURE_TOLERANCE_SECONDS=2.0`.
- Validation: `validate_quarter(row, quarter)` (shape, non-negative, makes<=attempts, exposure/shots reconcile to box within tolerance); `validate_period_stat(row, stat, values, exposure)` (shape/values, box total match when count present, no count without exposure); `quarter_exposure`, `quarter_status`, `period_counts_status`.
- Merge: `merge_archive_row(old, incoming, replace=False)` (full observation: incoming base; preserve old verified groups when incoming group missing/unreconciled and target box line compatible unless `replace=True`; records `preserved`, `preservedFrom`, `incomingStatus`, `incomingReasons`, `preservedStats`; legacy both-no-evidence fast path remains byte-identical replacement); `merge_period_patch(old, incoming, replace=False)` (targeted patch preserving unrelated fields byte-for-value); `box_line_matches` guards date/min/box identity fields; `row_has_period_evidence`.
- Coverage/audit: `period_coverage_summary(rows)`, `period_archive_complete(metadata)` (current version/source, coverage matches top counts, nonnegative counts, positive rows when playedRows>0), `period_audit(db)` (current + revisions + archive metadata; statuses/reasons/stat/game/OT/evidence/dateRange/knownFromRange; legacy `rowsWithQuarter`/`rowsWithPeriodCounts` aliases for revisions).
- `PERSISTENCE_HOOK` (A13a/A01 boundary): row fields `quarter`, `periodCounts`, `periodEvidence`; merge helpers; revision tables `appearances`, `appearance_revisions`, `appearance_coverage`; writer rule "call merge before packing current/revision body; never rewrite prior bytes"; as-of resolver `replay_origin.EvidenceIndex`.

### `fantasy_projections/sources.py`

- Archive extraction computes structural period integrity from `closing.period_integrity_reasons(game)`; strict closing stint validation may fail while structurally valid stints (`validate_stints(..., require_reconciled=False)`) preserve independent quarter/count groups; missing events/stints yield missing status without fabricated zero arrays; rejection of overlapping/invalid stints yields rejected status.
- Quarter and count validation are independent: verified quarter can coexist with partial/rejected counts; observed zero events/box produce verified zero arrays; overtime periods 5+ are summed into cell index 4 (exposure, attempts, makes, counts).
- Quarter shot mismatch notes `quarter_shot_totals_mismatch` to closing but does not discard independently verified counts; no-events games report missing events rather than false shooting mismatch.
- `load_archive(..., return_evidence=True)` remains backward-compatible (caller accepts 3- or 4-tuple); closing extraction/behavior unchanged.

### `fantasy_projections/closing.py`

- Added `PERIOD_INTEGRITY_REASONS` (structural event/time/action/duplicate-order/shot-point/player-period/missing-period-4/team reasons; excludes closing-only score/box/window reasons and `event_not_box_reconciled`).
- Added `ClosingAccumulator.period_integrity_reasons(game)` returning `["missing_events"]` when absent; existing closing validation/feature behavior unchanged.

### `fantasy_projections/service.py`

- `_savepoint(db, name)`: nested savepoint rollback helper for appearance and archive writes (minimal; A14c retry internals untouched).
- `_save_appearances(db, rows, issued, *, merge_periods=True)`: wrapped in savepoint; merge-aware when old/incoming has `periodEvidence`; skips unchanged packed bodies; preserves prior body in `appearance_revisions` with old `known_from` and `known_until=issued`; backfill calls with `merge_periods=False` on already-merged rows.
- `_import_archive`: per-season savepoint around appearances/team/closing/metadata `_put`; commits before merging season reports; attaches `periodFeatureVersion`, `periodSource`, `periodCoverage` (with `availableFrom`) while preserving legacy archive metadata keys; skip condition when `archive_dir is None` additionally requires `_period_archive_complete(imported)`; existing closing metadata/savepoint semantics preserved.
- `period_audit(db)`: delegates to `periods.period_audit`.
- `backfill_period_evidence(...)`: requires timezone-aware `now`/ISO with offset (defaults observed UTC), defaults seasons from stored `inputs archive:%`, rejects `offline` without `archive_dir`, only existing played rows with matching box line, defaults to verified/partial incoming evidence, `include_missing=True` permits missing/rejected provenance, `replace_period_fields=True` drops old groups, `dry_run` writes nothing, appends revisions at issued timestamp via `_save_appearances(..., merge_periods=False)`, leaves archive metadata untouched.
- `closing_audit`: adds `"periods"` key (`period_audit(db)`), all existing keys unchanged.

### `fantasy_projections/__main__.py`

- `aware_now(value)` parses `Z` and rejects naive timestamps (`--now` must include offset).
- Added `period-audit` command and `period-backfill` (`--season` repeatable, `--archive-dir`, `--now`, `--offline`, `--replace-period-fields`, `--include-missing`, `--dry-run`); refresh remains user-requested, no automatic network/import activation.

### `fantasy_projections/test_periods.py` (new tests)

9 tests in `PeriodEvidenceTest` using synthetic multi-game archive fixtures built in `TemporaryDirectory`; see case matrix in section 6.

### Schema / additive fields

- No schema migration or incompatible change. Existing tables/columns unchanged.
- Appearance row body adds `periodEvidence` alongside existing `quarter` / `periodCounts`; old rows without these remain readable; merged bodies carry deterministic static evidence fields (no timestamps inside `periodEvidence`) so repeated identical observations do not create revisions.
- Archive `inputs` body adds `periodFeatureVersion`, `periodSource`, `periodCoverage` (with `availableFrom`) while keeping legacy keys (`rows`, `quarterRows`, `periodCountRows`, `closingRows`, etc.).
- `closing_audit` response additively includes `periods`; existing keys untouched.

## 4. As-of / origin evidence and model reachability (real restored DB)

Using unchanged `replay_origin.EvidenceIndex.evidence(...)` on `full.sqlite3`:

| Origin (UTC) | Target | Selected rows | Played | Quarter | Counts | Evidence rows | Max date | Current / revision selected | Future-known / future-dated excluded |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|
| `2026-12-16T12:30:02+00:00` | 2026-12-16 | 42,546 | 35,084 | 34,926 | 34,926 | 0 | 2026-12-15 | 7,462 / 35,084 | 105,095 / 1,041 |
| `2026-12-21T11:59:59+00:00` | 2026-12-21 | 42,546 | 35,084 | 34,926 | 34,926 | 0 | 2026-12-15 | 7,462 / 35,084 | 105,909 / 227 |
| `2026-12-21T12:00:00+00:00` | 2026-12-21 | 43,588 | 35,960 | 35,910 | 35,925 | 35,960 | 2026-12-20 | 43,588 / 0 | 105,094 / 0 |

- An earlier origin (`2026-12-21T11:59:59Z`) cannot see the later feature revision: it selects the old revision bodies (0 `periodEvidence` rows, max date 2026-12-15, no Dec 16–20 games).
- At the exact observation boundary (`2026-12-21T12:00:00Z`) and after it, current bodies with `periodEvidence`, verified/partial groups, and Dec 16–20 rows are visible, while all 105,094 old revisions are excluded as past-known.
- Model reachability example (`model.make_profile` + explicit joint config, no activation): player `1629021`, team `1610612751`, target date `2026-12-21`.
  - Old origin `2026-12-21T11:59:59Z`: 60 history rows, max date `2026-11-25`, 0 evidence rows, `quarterGames=52`, `countGames` `{oreb:52, dreb:52, ast:50, stl:52, blk:52, tov:52}`, all six `countParameters` present.
  - New origin `2026-12-21T12:00:00Z`: 62 history rows, max date `2026-12-20`, 55 evidence rows, `quarterGames=55`, `countGames` `{oreb:55, dreb:55, ast:53, stl:55, blk:55, tov:55}`, all six `countParameters` present.
  - `model.forecast(..., joint_config={"enabled": True, "mode": "joint", "countStats": ["oreb","dreb","ast","stl","blk","tov"]})`: `jointSimulator.appliedToProjection=true`, `reason=JOINT_RANK_REORDER_APPLIED`, `defaultEnabled=false`; explicit configuration only.
- `joint_validation.replay` (diagnostic only; `defaultModelChangedByReplay=false`):
  - `start=2026-12-17, end=2026-12-20, draws=32, max_cases=24`: sample `{cases:24, dates:4, players:24, jointAppliedCases:24, blendAppliedCases:24}`, gate `{promotedCandidate:"joint", defaultModelChangedByReplay:false, reason:"CANDIDATE_PASSED_PREDECLARED_GATE"}`, calibration `uncalibrated_fallback`, start origin `2026-12-17T12:00:00+00:00`.
  - `start=2026-12-16, end=2026-12-20, draws=32, max_cases=24`: sample `{cases:20, dates:5, players:20, jointAppliedCases:16, blendAppliedCases:16}`.
  - `start=2026-12-02, end=2026-12-20, draws=32, max_cases=24`: sample `{cases:34, dates:17, players:34, jointAppliedCases:8, blendAppliedCases:8}`.
  - Strict PIT caveat: because the real archive was observed at `2026-12-21T12:00Z`, replay target dates ≤2026-12-20 cannot see the newly imported rows at their date-local origins (they are future-known and correctly excluded); those replay arms exercise legacy origin-known revision bodies. The new current evidence is reachable at origins ≥2026-12-21T12:00Z, as shown by the profile above.
- Real newer verified example: game `0022600400`, player `1629021`, date `2026-12-20`, min `12.805`, quarter cells verified (5 cells), all six periodCounts verified, closing reconciled close scenario.
- Real overtime example: game `0022500001`, player `1627936`, date `2025-10-21`, quarter seconds `[200.4, 376.8, 395.0, 490.5, 348.1]` (index 4 = 348.1s OT aggregate), quarter[4] attempts `[2,2,0]` / makes `[0,0,0]`, closing `{overtime:true, overtimePeriods:[5,6], periods:6, close:true, reconciled:true}`, periodEvidence quarter/counts verified.

## 5. Tests and exact commands/results

Environment for every command below:

```bash
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
PY=/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python
cd /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-a02a-20261221-022627
```

1. `py_compile`:

```bash
$PY -m py_compile fantasy_projections/periods.py fantasy_projections/sources.py \
  fantasy_projections/service.py fantasy_projections/closing.py fantasy_projections/__main__.py \
  fantasy_projections/test_periods.py
# result: PY_COMPILE_OK
```

2. Targeted tests:

```bash
$PY -m unittest fantasy_projections.test_periods \
  fantasy_projections.test_form.ClosingBackfillTest \
  fantasy_projections.test_projections.RetentionTest -v
# result: Ran 43 tests in 1.561s — OK
# breakdown: 9 PeriodEvidenceTest + 11 ClosingBackfillTest + 23 RetentionTest
```

3. Full suite (explicit module list; `discover -s fantasy_projections` is not importable as a package start dir because the track directory name contains hyphens):

```bash
MODULES=$(ls fantasy_projections/test_*.py | sed 's#/#.#g; s#\.py$##' | tr '\n' ' ')
$PY -m unittest $MODULES -v
# result: Ran 476 tests in 39.447s — FAILED (failures=1, errors=1)
# 474 passing (465 pre-existing passing + 9 new test_periods; the same 2 failures/errors exist on baseline)
```

Pre-existing baseline/environment-only failures, reproduced on the untouched baseline tree with identical commands:

- `test_ml_components_real.RealComponentsIntegrationTests` setUpClass `ERROR`: missing copied Part II fitted artifacts under baseline read-only `implementation/artifacts/part2/...` (baseline `implementation/` is empty).
- `test_form_replay.ReplayRunnerTest.test_run_replay_short_circuits_unavailable_holdout_without_fitting` `FAIL`: `report["predeclaration"]["sha256Matches"]` false because baseline `implementation/part-1-task-1-predeclaration-20261219-180746.md` is not present in the baseline tree. Confirmed failing identically in baseline.

No other failures/errors; normal `ClosingBackfillTest`, `RetentionTest`, archive/refresh-path tests and all existing modules pass. The two failures are not caused by A02a source changes and cannot be fixed without writing outside this track to populate baseline artifacts/predeclaration.

## 6. Audit case matrix (synthetic tests in `test_periods.py`)

| Required case | Test coverage / assertion |
|---|---|
| Old snapshot without period fields → import | `test_old_snapshot_import_asof_boundary_and_model_inputs`: old rows stripped of period fields saved at 2026-12-11T10:00Z; before import origin `2026-12-12T11:59:59Z` selects revisions with 0 `periodEvidence`, no quarter/countParameters; after import origin `2026-12-12T12:00:00Z` selects current rows with evidence/quarter/counts and all six model `countParameters` |
| As-of boundary / earlier origin cannot see later revision | Same test: strict `boundary < origin` via unchanged `EvidenceIndex`; exact `known_from` selects current, one second earlier selects old revision; `currentRowsSelected`/`revisionRowsSelected` and absence of later fields verified |
| Repeat / duplicate import | `test_repeat_import_static_preserved_metadata_and_idempotence`: byte-identical repeat import keeps body/revision count/metadata/observed_at stable; stale archive metadata (`quarterRows=0`) marks incomplete while preserving row groups; corrected second import appends expected revision without duplicate |
| Corrected game | `test_corrected_game_revision_chain_and_incompatible_box_drop`: corrected observation creates revision chain; old body retained; incompatible changed box line drops stale old period groups (unless compatible preservation applies) |
| Missing quarter vs observed zero | `test_missing_vs_observed_zero_and_overtime_aggregation`: missing events/stints → status `missing`, no fabricated arrays; observed zero box/events → verified zero arrays/cells; missing period 4 handling verified |
| Overtime | Same test: 5-cell quarter with overtime exposure/shots summed into index 4 (`[720,720,720,720,300]` etc.), closing OT separate and period coverage OT counts |
| Partial counts / rejected stints | `test_partial_counts_rejected_stints_and_trade_preservation`: non-shot box mismatch yields partial counts (`ast` missing with reason, five stats verified) while quarter remains verified; overlapping stints rejected without dropping teammate; reconciliation-flag failure preserves structural period groups without closing |
| Trade / unrelated-field preservation | Same test plus `test_backfill_dry_run_repeat_include_missing_replace_and_unrelated_fields`: merge/patch preserve team/trade/unrelated fields; backfill asserts unrelated closing/starter/team/box fields stay unchanged |
| Backfill modes / idempotence / timezone | `test_backfill_dry_run_repeat_include_missing_replace_and_unrelated_fields`: dry run 0 writes; first patches expected rows; repeat unchanged; `include_missing` adds missing/rejected provenance rows; `replace_period_fields` drops old groups; naive `now` rejected; box-line mismatch skipped |
| Savepoint/atomic rollback | `test_savepoint_and_archive_import_rollback`: trigger-induced appearance failure rolls back both update+new row/revision/coverage and leaves connection usable; archive closing-save failure rolls back entire season import/input metadata |
| Archive completeness / audit / refresh / CLI | `test_archive_metadata_completeness_audit_refresh_and_cli`: `period_archive_complete` requires current version/source/count agreement/positive rows; `period_audit`/`closing_audit["periods"]` additive keys; refresh skip uses complete metadata; CLI `period-audit` and `period-backfill` dispatch, `--now` aware validation, offline guard |
| Validation helpers / merge edges | `test_validation_helpers_and_merge_period_patch_edges`: shape/negative/makes>attempts/shot exposure tolerance/count-without-exposure/invalid box stat; legacy both-no-evidence replacement; preserved metadata edges |

## 7. Shared contract compatibility and handoff

- A01a contract (`contract/pit-cutoff-contract-1.json`) requires strict `boundary < origin`, date-only inclusive end-of-UTC-day handling, and authoritative input evidence requiring recorded observation / verified publication / verified source artifact with explicit timestamp. A02a keeps `replay_origin.EvidenceIndex` and its strict cutoff semantics unchanged; period feature bodies are deterministic static row metadata without timestamps, while the authoritative observation timestamp is the existing row `known_from` and archive `periodCoverage.availableFrom` (explicit ISO timestamp, set to the import `now`). Earliest `known_from` remains in `appearance_coverage`; old revisions never see later period evidence; zero arrays/cells are observed values while absent fields are missing coverage.
- A13a handoff: no A13a package was published in the shared directory as of `2026-12-21T13:04Z`. A02a provides the documented additive contract in `periods.PERSISTENCE_HOOK` and module docstring: A13a's durable appearance/team revision writer should invoke `periods.merge_archive_row(old_row, incoming_row)` for archive observations or `periods.merge_period_patch(old_row, incoming_row)` for period-only repairs before packing current and superseded revision bodies, using existing `appearances`/`appearance_revisions`/`appearance_coverage` tables and never rewriting prior bytes.
- A02b closing evidence revisions: closing extraction/version/evidence behavior was not changed; closing-only failures no longer discard independently verified period groups, and `_import_archive` still writes closing evidence in the same per-season savepoint.
- A14c savepoint/transaction retry internals: untouched beyond adding local `_savepoint` helper in `service.py` for appearance/archive atomicity; no retry-policy changes.
- Defaults/scoring/constraints/activation: unchanged. Joint candidate remains `defaultEnabled=false`; test/replay explicitly enables it; no network activation or automatic refresh added.

## 8. Fixtures and hashes

Synthetic fixtures are generated at test runtime inside `TemporaryDirectory` (no binary fixture committed); real archive parquet files were downloaded only to `/tmp/opencode/a02a-archive/` for verification and hashes below, then cleaned. Baseline DB hash verified unchanged after cleanup.

Real archive parquet SHA-256 (2026/2027 tables):

| File | SHA-256 |
|---|---|
| `fantasy-game_events-2026.parquet` | `a13278165201500e99bfcdc4bbb54ee7dbf9e0cfc8e1b166e7e15d60ef770490` |
| `fantasy-game_events-2027.parquet` | `829e6caf259c18e30436a6edcb3b1b44ed030aaf31730a16fc77ceeb91c3c191` |
| `fantasy-game_rotations-2026.parquet` | `8c9038a633280c072d7dfbc004f5005210811c6a0883e32e00d6a16dd4796b44` |
| `fantasy-game_rotations-2027.parquet` | `5f826eea1cb99dc596bf9d35b1a3724d9104124e046f27ff41f3115de8b3f20a` |
| `fantasy-injury_report-2026.parquet` | `51be2de52c60a6a5fcc7754c31679825c8bc0a330e6d70ee02add7fa36329949` |
| `fantasy-injury_report-2027.parquet` | `c91c4ba3682af616ad48f622eb376e203c140b09ea7f580c569304965c7e6d65` |
| `fantasy-player_game_logs-2026.parquet` | `df9cd24ad752c306a08ef2dbd7bd9160335db507b96efa9ce1650d951392f801` |
| `fantasy-player_game_logs-2027.parquet` | `9ef4eb4fce9c16d49385747151d2ceb35b7b04399caf47c662aa451f35f0e8a8` |
| `fantasy-player_game_status-2026.parquet` | `7d4da8ad7858d39c8f1e0f270f09e7b78558666d432521f6a827dcf154b1867f` |
| `fantasy-player_game_status-2027.parquet` | `a7941eceb54bd4f506a4df4806fec379d728728598d0afb9456a9968087876ac` |
| `fantasy-team_game_logs-2026.parquet` | `78cb539ad03d9facac58837f0d1938e734fcd62b35d6e5f86206a570c645b2e3` |
| `fantasy-team_game_logs-2027.parquet` | `bedbaf438a4e05b4f65a75bdc36a9ebbee0f421d71cf6b9524872864463dbb0b` |

(2027 raw tables: 11,324 player log rows / 491 games dated `2026-10-03..2026-12-20`, 253,564 events, 37,793 rotation rows, 16,964 status rows, 982 team rows; 2026 archive through `2026-06-13`.)

## 9. Blockers and limitations

- No A13a handoff existed in the shared directory at report time; the additive hook is documented and compatible with existing schema, but A13a integration must still call it from its writer.
- Full suite has 2 pre-existing baseline/environment failures (`test_ml_components_real` missing fitted Part II artifacts; `test_form_replay` missing baseline predeclaration file). They are unrelated and reproduce unchanged on baseline; cannot be populated without writing outside this track.
- Real raw archive is retained only as hashes; verification DB copies and logs were cleaned. Because the new archive was observed at `2026-12-21T12:00Z`, strict PIT replay for target dates ≤2026-12-20 cannot use those newly imported rows at their earlier date-local origins; new evidence is visible from `2026-12-21T12:00Z` onward. No backdating is performed.
- The baseline `implementation/` directory is empty; report/patch were created only in this track's `implementation/`; no main/plan/shared edits, no activation.

## 10. Apply / integration instructions

1. Verify patch and baseline:
   ```bash
   sha256sum implementation/goal-corrective-a02a-patch-20261221T130408Z.diff   # e8b75aa4...
   # from baseline root (or a writable copy of baseline):
   patch -p1 --dry-run < <path-to-track>/implementation/goal-corrective-a02a-patch-20261221T130408Z.diff
   patch -p1 < <path-to-track>/implementation/goal-corrective-a02a-patch-20261221T130408Z.diff
   ```
   Patch contains only `fantasy_projections/{closing.py,__main__.py,service.py,sources.py}` modifications and new `fantasy_projections/{periods.py,test_periods.py}`; no data, implementation artifacts, caches, or fixture binaries.
2. Run verification with pinned venv/env from section 5 (`py_compile`, targeted 43 tests, full 476-test module list). Expect 474 passing and the same 2 baseline-only failures noted above.
3. Integrate A13a/A01:
   - A13a: call `periods.merge_archive_row(old_row, incoming_row)` (full archive observations) or `periods.merge_period_patch(old_row, incoming_row)` (period-only repair) before packing current/revision bodies; preserve `known_from`/`known_until` writer semantics and existing revision tables.
   - A01: consume `quarter`, `periodCounts`, `periodEvidence` from origin-resolved rows; treat absent fields as missing coverage and zero cells/vectors as observed zero production; use explicit `known_from`/`availableFrom` timestamps, not static feature metadata, for cutoff authority.
4. Operational ingestion (on a restored DB copy; do not write the read-only baseline DB):
   ```bash
   # targeted period-only repair after backing up the DB
   $PY -m fantasy_projections --db /tmp/restored-copy.sqlite3 period-backfill \
     --season 2026 --season 2027 --archive-dir /tmp/archive-2026-2027 \
     --now 2026-12-21T12:00:00Z --offline
   $PY -m fantasy_projections --db /tmp/restored-copy.sqlite3 period-audit
   ```
   `--now` must include a timezone offset; it becomes `known_from`/`issued` (never backdate). To ingest new rows and refresh archive metadata/closing evidence, use the normal user-requested full archive import/refresh path (`service._import_archive`/CLI refresh with `--archive-dir`), which now applies per-season savepoints, period evidence merge, archive period coverage metadata, and atomic rollback. `period-backfill --dry-run` previews counts without writes; `--include-missing` records missing/rejected provenance; `--replace-period-fields` explicitly drops stale old groups.
