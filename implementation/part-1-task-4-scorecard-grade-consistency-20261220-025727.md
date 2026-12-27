# Part I Task 4 — Keep scorecard grades consistent after forecast-draw expiry

- **UTC timestamp:** 20261220-025727
- **Track copy:** `/home/aether/Documents/fantasy/fantasy-projections-track-p1-t4-20261219-173500`
- **Scope:** Part I task 4 in `plan/next-model-improvements.md`: durable exact compact FPTS histogram evidence, provenance-aware shared regrading for persistent scorecard and direct evaluation, correction/DNP/timing invalidation and restoration, missing/corrupt evidence unavailable reporting, transactional maintenance ordering, idempotent additive migration, regression/audit tests, and database-size measurement.
- **Status:** implementation, audit verification, migration rehearsal, size measurement, and tests complete. The task is **not** marked complete in `plan/next-model-improvements.md`; no plan, research, shared parent, or other-track files were edited. All destructive/measurement work used temporary DB copies under `/tmp/opencode/p1-t4-*`.

## 1. Changes and contracts

Only the isolated track copy was edited. Changed production files:

| File | Change |
| --- | --- |
| `fantasy_projections/scorecard_migrations.py` (new) | Additive, idempotent task 4 schema migration (`SCHEMA_VERSION = 2`): `scorecard_inputs.draws_expired_at`, grade provenance columns on `scorecard_records`, new `scorecard_distribution_evidence` and append-only `scorecard_grade_audit` tables, `CREATE TABLE IF NOT EXISTS` for existing threshold/grid tables. |
| `fantasy_projections/scorecard.py` | Exact compact histogram builder/validator, exact weighted CRPS and strict threshold probabilities, distribution resolution order, shared outcome/regrade state machine, provenance/audit persistence, legacy stored-only handling, histogram/snapshot/expired/unavailable reporting for `update_scorecard`, `scorecard()` and summaries. |
| `fantasy_projections/evaluation.py` | Direct evaluation from exact candidate distributions and compact evidence; shares unavailable/correction/expired/histogram/snapshot counts, per-group partial/unavailable reporting, and custom-threshold status with scorecard validity. |
| `fantasy_projections/retention.py` | Migration via `ensure_schema`; maintenance runs schema migration only on non-dry runs, executes inside a `SAVEPOINT`, writes/repairs exact evidence and regrades/invalidates known finals before clearing draws and setting `draws_expired_at`, protects rows whose raw draws cannot be compacted and lack valid evidence, preserves pending/decision/status metadata, frozen grids and legacy counts, and adds evidence/audit summary counters. |
| `fantasy_projections/schedule.py` | `schedule.migrate` uses individual `db.execute` statements instead of `executescript` so maintenance's open savepoint is not implicitly committed; schedule resolution remains read-only during maintenance. |
| `fantasy_projections/test_projections.py` | 11 new task 4 `RetentionTest` audit/regression tests; 3 stale task 7 expectations updated to histogram-backed exact evaluation semantics. The test helper `add_retention_snapshot` accepts optional scoring weights for multi-scoring-version coverage. |

`fantasy_projections/service.py` and `fantasy_projections/__main__.py` did not need diffs: `service.connect()` already calls `retention.ensure_schema`, which now invokes the idempotent task 4 migration; maintenance CLI dry-run already opens the DB read-only without migrating. Pruning remains **off by default**.

### Schema contract (`schemaVersion: 2`)

- `scorecard_inputs.draws_expired_at TEXT NULL` marks rows whose full draw blob was compacted to the empty gzip list.
- `scorecard_records` adds:
  - `result_known_from TEXT` — verified appearance revision `known_from` timestamp used for the current grade.
  - `result_hash TEXT` — SHA-256 of the compressed appearance body (`appearances.body`) used for the current grade.
  - `resolved_timing TEXT` — JSON timing provenance including saved/resolved date, week, tipoff, lead hours, verification/source flags, schedule/boundary revision IDs, and whether an external resolver seam applied.
  - `evidence_source TEXT` — derivation source of the current grade (`draws`, `snapshot_draws`, `compact_histogram`, `stored_record`, `audit_snapshot`).
- `scorecard_distribution_evidence` is keyed by the full immutable revision identity `(league, roster, player, game, scoring_version, model_version, issued_at)` and stores `format_version`, `sample_count`, `precision`, compressed JSON `payload`, and `recorded_at` (gzip JSON via `service.pack`).
- `scorecard_grade_audit` is append-only (`audit_id INTEGER PRIMARY KEY AUTOINCREMENT`) with the revision identity, `grade_status`, `reason`, the complete historical grade snapshot (`forecast_id`, date/week/tipoff/lead, actual FPTS, quantiles, probabilities, CRPS, median absolute error, result provenance/timing/evidence source), `recorded_at`, and JSON `detail` (correction flag, message, current result provenance, maintenance marker).
- `scorecard_thresholds` and `scorecard_grid_evidence` remain intact for older schemas; migration only creates them if missing. No existing row is rewritten or deleted. Migration adds columns/tables only when `scorecard_inputs` and/or `scorecard_records` exist.

### Exact histogram evidence contract

- Payload fields: `formatVersion: 1`, sorted strictly increasing distinct float64 `scores`, positive integer `frequencies` of equal length summing to `sampleCount`, shortest-round-trip decimal `precision`, `precisionMode: "decimal_places_shortest_roundtrip"`, `valueType: "float64"`, `dimension: "fpts"`, `jointDependence: false`.
- Validation rejects non-mapping payloads, unsupported format versions, empty/non-strict support, non-finite/boolean values, mismatched frequency lengths, non-positive/boolean frequencies, frequency/sample-count mismatch, invalid precision, and column/payload metadata disagreement.
- CRPS is computed exactly from weighted support as `E|X−y| − 0.5 E|X−X′|` using prefix count/sum terms; tests compare it to the full-draw formula to 1e-12. Threshold probabilities count strict `P(FPTS > threshold)` only; ties do not beat. Quantiles preserve the stored convention: `projectedFpts` override when present, otherwise `np.quantile(..., [.10,.25,.50,.75,.90])`. The evidence is explicitly one-dimensional FPTS only and does not establish cross-stat/game or joint dependence.
- Distribution resolution order: full retained draws → exact compact histogram → retained snapshot draws → explicit unavailable reason. Evidence writes are idempotent: an unchanged valid stored histogram keeps its `recorded_at`; missing/corrupt/differing evidence is rewritten from exact draws and reported as written/repaired.

### Shared regrading and unavailable semantics

- `_resolve_revision_outcome` / `_grade_revision_state` resolve the latest verified appearance revision by game/player (`appearances.body` hash + `known_from`), recompute scoring from immutable saved scoring weights, and resolve timing through stored schedule/boundary revisions. Forecast revisions, issued distributions, scoring settings, quantiles, thresholds and frozen grids are never rewritten.
- A grade with matching result provenance, actual FPTS, quantiles/probabilities length and CRPS/MAE can be reused while its distribution evidence remains resolvable; a changed final, timing, DNP or unavailable distribution is regraded/invalidated through the same routine used by persistent scorecard, reads, evaluation and maintenance.
- `played → DNP` removes the current `scorecard_records` row and appends `removed_nonappearance` / `VERIFIED_NONAPPEARANCE` audit history; inputs and histogram evidence are untouched, so a later played correction restores the grade (with updated actual/provenance) from exact evidence.
- A moved verified tipoff/week updates resolved timing/date/week/lead provenance; if the resolved tipoff makes the saved revision timing-ineligible, the current grade is removed with `removed_timing_ineligible` / `TIMING_INELIGIBLE`, and scorecard/evaluate count `unverifiedTimingExcluded`. Correcting timing back restores the grade from preserved evidence.
- If an actual correction changes a final but exact evidence is missing or corrupt, the stale current grade is deleted and an `invalidated_evidence_missing`/`invalidated_evidence_corrupt` (or `unavailable_evidence_*` when there was no current record) audit row keeps the historical grade. The unavailable entry reports `CORRECTION_DISTRIBUTION_EVIDENCE_MISSING` / `CORRECTION_DISTRIBUTION_EVIDENCE_CORRUPT`, a correction-specific message, `correction: true`, `historicalGradeAvailable`, and the historical grade JSON; no stale CRPS/Brier is returned as current. Without a detected correction the base reasons `DISTRIBUTION_EVIDENCE_MISSING` / `DISTRIBUTION_EVIDENCE_CORRUPT` are used.
- Legacy record-only revisions (no saved scoring weights/input/snapshot) reuse a valid stored grade only when its result hash matches the verified final; pre-provenance rows with no hash also check `final.knownFrom > recorded_at`. Otherwise they report `CORRECTION_SCORING_FAILED` (or `CORRECTION_THRESHOLD_GRID_UNAVAILABLE` when frozen thresholds do not match stored probabilities) with the stored grade as historical audit record, instead of recomputing from empty settings.
- `scorecard()` and `evaluate()` agree on valid/unavailable samples, counts, groups and reasons:
  - Top-level/per-model `metricsStatus`: `available`, `partial_evidence_unavailable`, or `unavailable`; `distributionEvidenceComplete` is true only with zero unavailable revisions.
  - Counts/groups include `expiredDraws` / `expiredDrawByModel` / `expiredDrawByGroup`, `histogramEvaluated` / `histogramEvaluatedByModel` / `histogramEvaluatedByGroup`, `snapshotEvaluated` / `snapshotEvaluatedByGroup`, `unavailableDraws`, `unavailableByReason`, `unavailableByModel`, `unavailableByGroup`, `unavailableGroups`, and full `unavailableRevisions` entries.
  - Expired draws with exact histogram evidence remain fully evaluable (non-null CRPS/Brier; `thresholdBrierStatus: "available"`). Partial groups compute metrics on valid revisions and flag `partial: true` plus unavailable counts/reasons. Groups with no valid revisions are exposed with `metricsAvailable: false`, `playedGames: 0`, `validRecords: 0` and `crps`/`medianMae`/`intervals`/`thresholdBrier` `null` (never zero-valued metrics), while scorecard models also report `beatOdds: []`, `uncertainty: null`.
  - Evaluation `customThreshold` reports `available` / `partial_evidence_unavailable` / unavailable reason; `brier` is filled only when there is exactly one valid model group in the evaluation, otherwise `brierByModel` carries per-model values.

### Maintenance ordering and atomicity

- Dry-run remains read-only, including on legacy schema: no migration, schema, data, byte or marker changes.
- Actual run migrates schema first, then inside `SAVEPOINT p1t4_maintenance` processes eligible rows: derives exact histogram evidence from raw draws and stores/repairs it, regrades or invalidates any known final through the shared routine, then replaces the compact input draw blob with the empty list and sets `draws_expired_at`. Any failure rolls back evidence, grade, audit and draw changes together.
- If raw draws are missing/corrupt and no valid stored histogram exists, the row is protected (`invalidDistributionInputsProtected`) instead of destroying the only distribution copy. Protected pending inputs/decisions, non-playing status rows, frozen threshold grids/evidence, appearance/team history, and legacy `preserved` summary keys remain intact. Already-expired rows are skipped; repeated maintenance and repeated `update_scorecard` are idempotent and do not append duplicate audit rows.
- New maintenance summary counters: `wouldWriteEvidenceInputs`, `wouldRegradeKnownFinals` (dry-run), `evidenceRowsWritten`, `evidenceRowsRepaired`, `knownFinalsEvaluated`, `gradesUpdated`, `gradesRemoved`, `gradesInvalidated`, `gradesUnchanged`, `invalidDistributionInputsProtected`, `distributionEvidenceRows`, `gradeAuditRows`.

## 2. Tests and exact commands

All commands were run from the track copy.

```sh
# Targeted retention/task-4 suite
python3 -m unittest fantasy_projections.test_projections.RetentionTest -q
# -> Ran 22 tests in 0.655s
# -> OK

# Full suite
python3 -m unittest fantasy_projections.test_form fantasy_projections.test_projections -q
# -> Ran 129 tests in 2.048s
# -> OK

# Compile check on edited modules
python3 -m py_compile fantasy_projections/scorecard.py \
  fantasy_projections/scorecard_migrations.py fantasy_projections/retention.py \
  fantasy_projections/evaluation.py fantasy_projections/schedule.py \
  fantasy_projections/service.py fantasy_projections/__main__.py \
  fantasy_projections/test_projections.py
# -> exit 0
```

Baseline suite before edits was `Ran 118 tests ... OK`; 11 new task 4 tests were added (full suite 129). The 3 modified existing task 7 expectations now assert histogram-backed exact evaluation (expired draws with exact evidence are evaluable rather than `FORECAST_REVISION_EXPIRED`).

### New task 4 tests and audit assertions

1. **`test_task4_expired_draw_correction_matches_retained_reference`** — draws `[10,30]`, actual 25, expire, delete snapshot and raw input draws, correct to 45, compare with identical retained-draw DB:
   - Evidence row: `(format_version, sample_count, precision) == (1, 2, 0)`; unpacked payload `scores == [10.0, 30.0]`, `frequencies == [1, 1]`, `sampleCount == 2`, `precision == 0`, `formatVersion == 1`, `dimension == "fpts"`, `jointDependence == false`.
   - Initial grade CRPS 5.0; after expiry input draws unpack to `[]` and metadata (`scoring_weights`, `quantiles`, `issued_at`, `forecast_id`, `tipoff`, `lead_hours`, versions) unchanged.
   - Corrected expired record matches reference `(actual=45.0, CRPS=20.0, quantiles=[15.0,18.0,20.0,22.0,25.0], probabilities)`; probabilities equal strict `>` counts over frozen thresholds; same `result_known_from` and appearance `result_hash`; evidence sources `compact_histogram` vs `draws`.
   - Duplicate refresh keeps 1 current + 1 corrected audit row (audits unchanged), CRPS/median MAE/Brier and custom threshold match between scorecard/evaluate and between expired/reference DBs; expired `drawsStatus` is `partial_draws_expired` with `expiredDrawInputs=1`, `expiredDraws=1`, `histogramEvaluated=1`.
2. **`test_task4_histogram_exact_ties_negative_fractional_and_quantiles`** — draws `[-2.5,-0.25,0,0,7.25,7.25,10]`: support/frequencies `[1,1,2,2,1]`, sample 7, precision 2; histogram CRPS equals full-draw formula to 1e-12 across negative/zero/tie/fractional/high actuals; strict `>` probabilities at exact score ties `P(>7.25)=1/7`; `projectedFpts` override quantiles preserved; scoring with negative fractional weights (`tov: -0.25`) yields actual `-0.5` then `0.0` exact zero tie then fractional `7.25`; all regraded from histogram after expiry and snapshot deletion; evaluation custom threshold at exact tie has Brier `(1/7)^2`.
3. **`test_task4_played_dnp_played_cycle_preserves_evidence_after_expiry`** — played 25 expire → DNP removes current grade (`recordsRemoved=1`, `recordsInvalidated=0`, no unavailable draws) with audit `removed_nonappearance`/`VERIFIED_NONAPPEARANCE` and evidence/input bytes unchanged; DNP is `nonAppearancesExcluded=1` in both APIs; correction back to played 45 restores current grade from compact histogram with CRPS 20, updated `result_known_from`, unchanged evidence/input row, and audit current row.
4. **`test_task4_timing_corrections_after_expiry_use_shared_grade_state`** — verifies saved/resolved timing and lead through moved verified tipoff/changed week after expiry:
   - Initial tipoff `2026-12-11T23:00Z`, date `2026-12-11`, week 8, lead 35h.
   - Moved to verified `2026-12-14T12:00Z`, date `2026-12-14`, week 9, lead 96h; computed from `compact_histogram` with CRPS 5.0 and `resolved_timing` retaining saved date/week and new schedule revision ID.
   - Moved before issue → grade removed with `removed_timing_ineligible`/`TIMING_INELIGIBLE`; scorecard and evaluate both report `recordCount=0`/no models and `unverifiedTimingExcluded=1`.
   - Correcting timing back restores the grade from evidence (`compact_histogram`, CRPS 5.0, lead 96h) and both APIs count it again.
5. **`test_task4_missing_corrupt_histogram_partial_groups_match_evaluation`** — 3 revisions valid/missing/corrupt:
   - Correction invalidates 2 current grades with `CORRECTION_DISTRIBUTION_EVIDENCE_MISSING` and `CORRECTION_DISTRIBUTION_EVIDENCE_CORRUPT`; audit statuses `invalidated_evidence_missing`/`invalidated_evidence_corrupt` retain historical actual 25/CRPS 5 and correction detail message; current records contain only valid corrected 45/CRPS 20 histogram grade.
   - Scorecard and evaluate both report `metricsStatus: partial_evidence_unavailable`, `distributionEvidenceComplete: false`, expired draws 3, histogram evaluated 1, unavailable 2 with identical `unavailableByReason`, `unavailableByModel`, `unavailableByGroup`, `unavailableGroups` (`s1|m1`, 2 unavailable), `historicalGradeAvailable: true`; valid model metrics remain CRPS 20/MAE 25, `partial: true`; evaluate custom threshold `status: partial_evidence_unavailable`, `evaluable: true`, `partial: true`, `brier` and `brierByModel` populated, `unavailableReason: null`.
   - Deleting the last valid histogram then refreshing invalidates the remaining record with base `DISTRIBUTION_EVIDENCE_MISSING` and audit `invalidated_evidence_missing`; both APIs report `metricsStatus: unavailable`, `recordCount=0`, unavailable 3 with reason counts 1/1/1, model `playedGames=0`, `validRecords=0`, `metricsAvailable:false`, `crps/medianMae/intervals=null`, `beatOdds: []`, `uncertainty:null`; evaluation model also `thresholdBrier:null`, `thresholdBrierStatus: "evidence_unavailable"`; custom threshold `status: "evidence_unavailable"`, `evaluable:false`, `brier:null`, `brierByModel:{}`. Both responses JSON-serialize.
6. **`test_task4_multiple_scoring_versions_and_roster_evidence_isolation`** — same player/game/issued across `s1` (`pts:1`) and `s2` (`pts:1, fg3m:2, ast:0.5`) plus roster 8 with different draws `[20,40]`:
   - Full revision identity separates evidence and grades: corrected actual/CRPS `(45.0, 20.0)` for `(7,s1)`, `(52.0, 27.0)` for `(7,s2)`, `(45.0, 10.0)` for `(8,s1)`; all inputs have empty raw draws and evidence sources `compact_histogram`; evidence supports stay `[10,30]`, `[10,30]`, `[20,40]`; scorecard/evaluate agree on both rosters (`histogramEvaluated` 2/2/1, unavailable 0).
7. **`test_task4_maintenance_dry_run_writes_evidence_and_repeated_refresh_idempotent`** — deletes evidence from an already-updated input to simulate an older compact row:
   - Dry-run snapshot of all relevant tables/schema equals state before and after; reports `wouldExpireInputs=1`, `wouldExpireDrawBytes=29` (stored compressed draw blob length), `wouldWriteEvidenceInputs=1`, `wouldRegradeKnownFinals=1`; `expiredInputs=0`, `evidenceRowsWritten=0`, `knownFinalsEvaluated=0`.
   - Applied expiry writes evidence 1, evaluates 1 known final, leaves grade unchanged (`gradesUnchanged=1`, `evidenceRowsRepaired=0`), clears draws, sets `draws_expired_at`, preserves record; next maintenance reports `expiredInputs=0`, `alreadyExpiredInputs=1`, `evidenceRowsWritten=0`, `knownFinalsEvaluated=0`, audit rows unchanged.
   - Snapshot deletion + two repeated `update_scorecard` calls each report `recordsUpdated=0`, `recordsUnchanged=1`, `histogramEvaluated=1`, `expiredDraws=1`, `evidenceWritten=0`, unchanged audit count. Later correction to 45 updates once and duplicate refresh is unchanged.
8. **`test_task4_maintenance_protects_rows_without_exact_evidence`** — corrupts input draws and removes evidence/snapshot: maintenance protects row (`expiredInputs=0`, `invalidDistributionInputsProtected=1`, draw bytes/marker unchanged, no new evidence). Scorecard/evaluate report unavailable `DISTRIBUTION_EVIDENCE_MISSING` with `crps:null` and model `playedGames=0` instead of stale 25; refresh invalidates current record with audit `invalidated_evidence_missing` but exposes historical grade 25/CRPS 5.
9. **`test_task4_maintenance_rolls_back_evidence_and_grade_writes_on_failure`** — mocks `_persist_revision_state` to raise mid-maintenance: savepoint rollback leaves input draws/marker, record, evidence count (0), audit count, and snapshots unchanged; `PRAGMA integrity_check = ok`.
10. **`test_task4_migration_is_idempotent_on_restored_older_schema`** — restores an older schema (no `draws_expired_at`, no provenance columns, no evidence/audit tables) via SQLite backup API with existing input/record/threshold/grid rows; opens/migrates twice (`scorecard_migrations.migrate` returns `schemaVersion: 2` and table list; `ensure_schema` repeats without duplicating columns):
    - All old row counts and full `scorecard_thresholds`/`scorecard_grid_evidence` rows unchanged; input prefix unchanged, `draws` still unpacks `[10,30]`, `draws_expired_at` null; record prefix unchanged with null provenance; new tables empty; integrity ok.
11. **`test_task4_legacy_record_only_provenance_correction_and_threshold_mismatch`** — 4 pre-provenance stored-only rows: matching `p_ok` remains valid (record count 1, partial with 3 unavailable) while hash-mismatched `p_hash` and stale-by-timestamp `p_stale` report `CORRECTION_SCORING_FAILED` and probability-length-mismatched `p_grid` reports `CORRECTION_THRESHOLD_GRID_UNAVAILABLE`; all three expose historical grade 25/CRPS 5, scorecard/evaluate agree on statuses, sizes, groups and Brier; read-only grading does not mutate or audit legacy rows; JSON-serializable and integrity ok.

Existing retention tests continue to verify: pending/late finals, confirmed canceled games, `official_status_zero`/status rows, decision-linked input/snapshot protection, frozen threshold grids/evidence survival, dry-run/CLI opt-in and legacy byte-for-byte no-opt-in behavior, refresh orchestration, API validation, and multi-model retention. The `test_task4_*` suite plus those tests form the 22 `RetentionTest` cases.

## 3. Database-size measurement

### Method

- Copied the track database read-only via SQLite backup API to `/tmp/opencode/p1-t4-size/measure-copy.sqlite3`; the track database itself was not opened read-write. Pre-migration copy: **77,139,968 B** main file, `page_size=4096`, 18,833 pages, freelist 0, 0 scorecard rows, 10 snapshots.
- Connected through `service.connect()` to apply task 4 migration, then inserted a deterministic synthetic fixture in synthetic league `t4-measure`, roster `7`: 4 history appearances, **1,200** played final appearances and one snapshot with **320** Gaussian FPTS draws per revision rounded to 2 decimals (`np.random.default_rng(20261220)`), one model/scoring version. Called `update_scorecard` (1,200 inputs, records, evidence rows, audit rows, threshold/grid). Snapshot and synthetic fixture stayed in the temp DB across measurements.
- Ran maintenance at `2026-12-20T00:00:00+00:00` with `retention_days=14` for league `t4-measure`, roster `7` (all 1,200 tipoffs `2026-12-05` outside window). Captured `PRAGMA page_count/page_size/freelist_count`, `dbstat` table bytes, compressed draw/evidence blob sums, and main DB file bytes after `PRAGMA wal_checkpoint(TRUNCATE)`. Dry-run was also verified by SHA-256 digest over schema and relevant table contents.

### Measured results (main DB file bytes; temp copy only)

| Stage | Main DB bytes | Pages / freelist | `scorecard_inputs` dbstat | `scorecard_distribution_evidence` dbstat | `scorecard_grade_audit` dbstat | Draw blobs | Evidence blobs | Expired markers |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Pre-migration copy | 77,139,968 | 18,833 / 0 | 4,096 | table absent | table absent | 0 | 0 | 0 |
| Post-migration (`schemaVersion 2`), before synthetic fixture | 77,160,448 (+20,480 B, +5 pages) | 18,838 / 0 | 4,096 | 4,096 | 4,096 | 0 | 0 | 0 |
| After `update_scorecard` + synthetic snapshot/finals (draws retained) | 88,281,088 | 21,553 / 0 | 5,623,808 | 1,404,928 | 1,232,896 | 974,458 | 1,054,433 | 0 |
| Dry-run (retention 14d) | 88,281,088 | 21,553 / 0 | state digest unchanged | unchanged | unchanged | 974,458 | 1,054,433 | 0 |
| Applied maintenance (expired 1,200) | 88,281,088 | 21,553 / **1,200 (4,915,200 B)** | **708,608** | 1,404,928 | 1,232,896 | 26,400 | 1,054,433 | 1,200 |
| Repeated maintenance (idempotent) | 88,281,088 | 21,553 / 1,200 | state digest unchanged | unchanged | unchanged | 26,400 | 1,054,433 | 1,200 |
| Optional offline `VACUUM` on temp copy | 78,327,808 (-9,953,280 B, -2,430 pages) | 19,123 / 0 | 335,872 | 1,396,736 | 1,232,896 | 26,400 | 1,054,433 | 1,200 |

Observed details:

- Migration schema overhead on the realistic 77 MB track copy was **+20,480 B (5 pages)** with zero existing rows changed. Synthetic fixture data (including the synthetic snapshot and 1,200 grades/evidence/audit rows) raised the copy to 88,281,088 B before maintenance.
- Dry-run changed no table contents, schema, or main file bytes: `wouldExpireInputs=1200`, `wouldExpireDrawBytes=974,458`, `wouldWriteEvidenceInputs=1200`, `wouldRegradeKnownFinals=1200`; `expiredInputs=0`, `evidenceRowsWritten=0`, `knownFinalsEvaluated=0`.
- Applied maintenance: `expiredInputs=1200`, `expiredDrawBytes=974,458`, `expiredDrawInputs=1200`, `retainedFullDrawInputs=0`, `evidenceRowsWritten=0` (already present from `update_scorecard`; per-row evidence is written/repaired before expiry when missing), `evidenceRowsRepaired=0`, `knownFinalsEvaluated=1200`, `gradesUnchanged=1200`, `gradesUpdated=0`, `distributionEvidenceRows=1200`, `gradeAuditRows=1200`. Expired input blobs are 1,200 × 22 B empty gzip lists = 26,400 B.
- Active `scorecard_inputs` table pages fell from **5,623,808 B to 708,608 B (-4,915,200 B, -87.4%; 1,200 pages)** because full-draw rows in the `WITHOUT ROWID` table allocated overflow pages while compact expired metadata rows fit inline; those pages moved to the SQLite freelist. The main DB file stayed 88,281,088 B until page reuse or an offline `VACUUM`; maintenance never runs `VACUUM`. The temp-copy `VACUUM` shrank it by 9,953,280 B (including the 1,200 expiry-freed pages plus ~1,230 other free/compaction pages from the synthetic copy).
- Evidence/audit overhead is measurable and reported explicitly: in this synthetic fixture, 320 distinct Gaussian-derived `2-decimal` scores per revision made compressed histogram evidence slightly larger than compressed raw draws (**1,054,433 B total evidence payload, ~879 B/revision vs 974,458 B draws, ~812 B/revision**); evidence table active bytes were 1,404,928 B and append-only audit table 1,232,896 B for 1,200 grades (~1,027 B/grade). Real model FPTS draws have more ties/discrete support, and evidence is written before expiry regardless; the 4.9 MB active-input-page reduction is specific to this `WITHOUT ROWID` overflow-page behavior.
- After expiry, scorecard and evaluation still agree exactly with pre-expiry metrics: CRPS `3.4467`, median MAE `5.03674`; post-expiry `expiredDraws=1200`, `histogramEvaluated=1200`, `unavailableDraws=0`, `metricsStatus: available`; `PRAGMA integrity_check = ok`.
- Repeated maintenance reported `expiredInputs=0`, `alreadyExpiredInputs=1200`, `evidenceRowsWritten=0`, `knownFinalsEvaluated=0`, `gradesUpdated=0`, `gradesUnchanged=0`; table/state digest and file/page/freelist counts unchanged.

## 4. Handoff

- **Integration migration:** carry `fantasy_projections/scorecard_migrations.py` and the `retention.ensure_schema` call path. `service.connect()` and non-dry maintenance apply it idempotently; dry-run remains read-only. If the integration branch has a formal migration registry/version dispatcher, register `schemaVersion: 2` there as well. Existing schema version in this track is 2 for the scorecard migration; task 7 marker/columns are preserved.
- **Consumers:** use `metricsStatus` / `distributionEvidenceComplete` / per-group `partial`, `unavailableRevisions`, `unavailableByReason`, `unavailableByGroup`, and `historicalGradeAvailable`; do not treat `null` CRPS/Brier or empty `beatOdds` on unavailable-only groups as zero metrics. Evaluation custom threshold `brier` is only a single-valid-model convenience; use `brierByModel` when multiple models/scoring groups are present.
- **Maintenance/CLI:** opt-in behavior is unchanged (pruning off by default). Applied maintenance now also writes/repairs evidence and regrades known finals inside a savepoint before clearing draws; callers own the transaction and commit after successful apply (CLI does). `schedule.migrate` must keep using statement-by-statement execution or otherwise avoid implicit commits while called inside maintenance's savepoint.
- **Evidence limits:** the stored histogram is exact one-dimensional FPTS evidence only; it supports CRPS, quantiles and strict threshold probabilities after expiry but not cross-stat/joint/game dependence or minutes reconstruction. Task 13 or joint analyses needing those must preserve separate joint/minute evidence.
- **Historical audit:** missing/corrupt exact evidence intentionally never auto-restores an old metric as current; previous grades remain in `scorecard_grade_audit`/`historicalGrade`. Played→DNP→played and timing exclusions/restorations recover through the preserved immutable compact histogram evidence and inputs, not by resurrecting stale current rows.
- **Shared data:** the track `data/player-projections.sqlite3` was only inspected read-only; main/shared parent data and frozen baseline were not modified. After merge, the shared DB will receive the additive migration on the next `service.connect()` / actual maintenance run; run the task-4 tests and a read-only dry-run before opting into a live retention window, and decide separately whether an offline `VACUUM` is desired to return freelist pages to the OS.

## 5. Remaining work / limitations

- No work outside Part I task 4 was implemented (no plan completion edits, no other task changes, no live data mutation).
- The schema migration does not rewrite legacy rows; legacy record-only corrections after missing inputs/scoring settings intentionally surface explicit unavailable reasons rather than guessing, and pre-provenance stale detection relies on `known_from > recorded_at` when no result hash exists.
- Measurement used one synthetic fixture (1,200 revisions × 320 draws) on a temp copy; absolute page savings depend on draw support size, compression, model/scoring count and SQLite overflow-page behavior. Temporary `/tmp/opencode/p1-t4-*` files were removed after recording the results above.
- Blocker: none.
