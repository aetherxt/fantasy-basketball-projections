# A14b — Injury-report edition history and as-of readers

- **Generated (UTC):** `2026-12-21T18:00:53Z` (`20261221T180053Z`)
- **Assignment:** corrective goal **A14b** (Injury-report edition history) from [`plan/corrective-audit/refresh-and-final-completeness.md`](../../../../plan/corrective-audit/refresh-and-final-completeness.md)
- **Track (only writable area):** `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-a14b-20261221-022627`
- **Frozen baseline (read-only):** `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-20261221-022627`
  - `data/player-projections.sqlite3` SHA-256 `28b9d07a1a2c5fe6a1c858c5ba2374b116fd650cbea5a48286b108bc3926a1c7`, size `77,225,984` bytes (unchanged before/after)
  - `BASELINE.json` SHA-256 `e07b5ce853b1218a3401e028777a3eeeb2229dedcb03ffd9f2ab563bef60ae1a`
- **Pinned Python:** `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python`
- **Thread environment:** `OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=4 TMPDIR=/tmp/opencode`
- **Unified patch against baseline:** `implementation/goal-corrective-a14b-patch-20261221T180053Z.diff` (`5,268` lines, `256,785` bytes, SHA-256 `c58a4e02bcdc47256ec7c71ceb753adac4df3e9109ec2b90c0cf02d7f03a96f6`)
- **Track-only implementation content (excluded from patch):** this report and the unified patch. No database, cache or temporary artifact is included or modified.

## 1. Outcome and deliverables

A14b adds a compact, append-only, idempotently migrated injury-report edition history plus
origin-aware readers for A01/A12 and the Part I absence-validation handoff. The normal refresh
and archive-import paths save editions alongside the existing latest-report flow. The latest
report flow, official Doubtful/Out zero gating, default forecasts/odds, opt-in pruning and
temporary-only raw PBP handling are unchanged. No injury predictor, auto-refresh or fabricated
historical edition was added.

Changed/added files in the baseline-relative patch (4 files):

| File | Change | SHA-256 |
| --- | --- | --- |
| `fantasy_projections/injury_report_history.py` | New module: append-only schema + triggers, idempotent migration/A11b sync, normalization/canonical identity, ingestion/conflict/future audit, explicit clear derivation, as-of readers (`status_as_of`, `player_status_as_of`, `team_submission_as_of`, `replay_injuries_at`/`injuries_as_of`, `report_rows_as_of`, `absence_report_provider`, `coverage_report`), saved-schedule helper and CLI | `aeddda29c0d74e8e053b63116f7f0421b5fd3cfb1bb58bc7ad43b77e5fbf2099` |
| `fantasy_projections/sources.py` | Additive `parse_report_edition`, opt-in 4th edition value from `latest_injuries(..., include_edition=True)`, and `load_archive_report_editions`; existing `parse_report` body/return shapes preserved | `d2844711cb4ac976f67ce9aa6b0929b154a06aadd3828ddfa4dad94d04a6a157` |
| `fantasy_projections/service.py` | Wire migration in `connect()`, additive archive edition ingestion in `_import_archive`, and edition ingestion in the refresh injury block (including future-report rejection audit while retaining the existing cutoff error) | `7e7f2b3408e4b38ef1c72018e1a5b2064aedf4fa6b56bb4da5ec192ca65f9820` |
| `fantasy_projections/test_injury_report_history.py` | New 20-test suite for schema/migration, clear/conflict/future semantics, origin/availability invariance, legacy/missing editions, archive/A11b/absence/refresh integration, restored baseline copy and real local fixtures | `9306c2b9009aa41f5b3c99d92971537afa80f9b03e6ab3a99e49d4aadb60ffd1` |

## 2. Schema, migration and persistence

- Contract/schema: `CONTRACT_VERSION="a14b-injury-report-history-1"`, `SCHEMA_VERSION=1`,
  `MIGRATION_NAME="a14b_injury_report_history_v1"`, `A11B_EDITION_PREFIX="source_coverage:a11b:report_edition:"`.
- Append-only tables (all created with `CREATE TABLE IF NOT EXISTS`, indexes, and
  `BEFORE UPDATE`/`BEFORE DELETE` triggers that abort):
  `injury_report_history_migrations`, `injury_report_editions`,
  `injury_report_edition_observations`, `injury_report_edition_games`,
  `injury_report_team_submissions` (status CHECK: `submitted`, `not_yet_submitted`, `missing`,
  `conflict`, `unknown`), `injury_report_player_statuses`,
  `injury_report_unmatched_statuses`, `injury_report_clears`,
  `injury_report_edition_conflicts`, `injury_report_edition_rejections`.
- `migrate(db)` creates schema idempotently, syncs stored A11b payloads, writes one migration
  ledger row and returns counts/applied/alreadyApplied/a11b/changed. Repeated calls on an
  unchanged DB insert no rows (invalid stored payloads are audited once, not per call). No
  edition is fabricated for missing history.
- Canonical identity: UTC publication timestamps are parsed/canonicalized; semantic basis is
  canonical sorted JSON of `{publishedAt, games(normalized slots), matched statuses, unmatched
  statuses}` excluding observation/source/anomaly metadata; `semantic_sha256` is its digest and
  `edition_id = "ire-" + sha256(f"{publishedAt}|{semantic_sha256}")[:24]`. Full content is
  stored gzip-compressed for conflict audit.
- Every edition records published timestamp/text, observed timestamp/source, source,
  source edition id, stable game/team/player ids, report dates, counts, source-file evidence,
  anomalies, gaps and content digest. Each observation is separately appended with unique
  `(edition_id, source, source_edition_id, observed_at, content_sha256)`.
- Same publication instant: identical semantic content is an idempotent duplicate (new
  observation when source/observed differs); differing content appends a conflict row.
  `on_conflict` supports `raise` (default, records conflict then raises
  `ReportEditionConflictError`), `record_and_keep` (service path: records conflict/keeps
  existing) and `record_and_append` (migration/A11b path: stores both for explicit ambiguity).
  Readers include a non-stored conflict incoming content as a virtual same-time edition only
  when its observation is known at the origin (strict), surfacing `ambiguous=True`,
  `status=None`, `ambiguousStatuses`, and for same-status conflicts `sameTimeConflict=True`.
- Future rejection: a publication after the explicit `refresh_cutoff` appends a
  `future_report_edition` rejection (with `future_by_seconds`) and stores no edition.
  Default policy `raise` records then raises `FutureReportError`; `record` returns
  `rejected_future` (used by service to record audit then preserve the existing
  `"Injury report is newer than the refresh cutoff"` error and source-status behavior).
- Explicit clearing: after each new edition, canonical clear rows are derived in Python across
  editions and inserted append-only (`INSERT OR IGNORE`), never updated/deleted. A clear row
  exists only when a newer edition has an explicit `submitted` team slot for the player's
  team, the player was listed in a strictly earlier edition for that game/team, and the newer
  edition omits the player. `not_yet_submitted`, `missing`, `conflict`, `unknown` (including
  archive rows) never clear. A backfilled intermediate edition appends the newly discovered
  adjacency while retaining older audit rows. Legacy input rows never clear players.

## 3. Readers and handoff APIs

- `status_as_of(db, origin, *, availability="strict", include_legacy=False, game_id=None)`:
  strict availability requires `published_at <= origin` and earliest `observed_at <= origin`;
  `published_only` ignores observation timing and explicitly sets `strictPointInTime=False` and
  `availabilityBasis` text. Returns resolved `statuses`/`statusIndex`, `clears`,
  `teamSubmissions` (`game|team`), edition summaries, `gaps`, and `provenance` containing
  `status` (`available` or `unavailable_no_report_editions`), edition/clear counts, known vs
  available vs excluded counts and legacy inventory/usage. A resolved listing carries raw and
  normalized status, source, edition/observation provenance; a clear carries
  `status="not_listed"`, `cleared=True`, `derived=True`, prior/clearing edition refs and
  `clearingEligibleSubmission=True`; ambiguity has `status=None`, `ambiguous=True`.
- `player_status_as_of(db, player_id, origin, ...)`: latest statuses plus chronological
  listing/clear timeline with explicit same-time conflict flags.
- `team_submission_as_of(db, game_id, team, origin, ...)`: latest slot status
  (`submitted`/`not_yet_submitted`/`missing`/`conflict`/`unknown`/`no_edition`), explicit
  `clearingEligible` only for `submitted`, `ambiguousSlotStatuses` and `sameTimeConflict` for
  differing same-time slots.
- `replay_injuries_at(db, origin, ...)` / alias `injuries_as_of`: returns
  `(injuries[(game, player)], provenance)` shaped like `EvidenceIndex._injuries_at` with
  `status`, `statusSource`, `statusPublishedAt`, `team`, `detail` plus edition/clear/legacy
  provenance; derived clears expose `status="not_listed"` /
  `availabilityStatus="available"`; ambiguous status is `None`. Provenance includes
  `rowsKnown`, future/undated/invalid exclusions, `strictPointInTime`, `availabilityBasis`,
  `editionsKnown`, `derivedClearsKnown`, conflict and legacy counts.
- Legacy (`future_injuries`, `injuries`, `injuries:*`, `injury_reports:*`): never converted to
  editions; `include_legacy=True` merges rows with `statusPublishedAt <= origin` only when no
  newer/equal edition status exists, tagged `legacy=True`, `clearingEvidence=False`,
  `clearingEligibleSubmission=False`, `provenance="legacy_input_status_no_observation_history"`
  and `strictPointInTime=False`. Missing legs default unavailable explicitly.
- `report_rows_as_of` / `absence_report_provider(db, ...)`: emits all available listing rows
  per origin (preserving earlier Out followed by later non-Out for withdrawal
  classification), including same-time conflict variants, plus explicit derived clear rows
  mapped to `clear_status="available"` with `rawStatus="not_listed"`, `derived=True`. Team
  abbreviations map to numeric team ids through `team_id_lookup`, schedule teams, or lazy
  `advanced_stats.TEAM_ABBR_TO_ID`; archive numeric team ids pass through.
- `coverage_report(db, *, as_of=None, games=None, availability="strict")`: per-source edition
  and observation counts/ranges, slot totals, matched/unmatched counts, clears,
  conflicts/resolutions, rejection audit, legacy inventory, per-report-date coverage and
  schedule gaps. Report-date coverage counts schedule game dates with an edition issued that
  date (matching A11b's `editionDatesCovered` basis), and separately shows `coveringEditionIds`,
  `listedScheduleGameCount`, `submittedScheduleGameCount`, `missingReportDates`,
  `reportDateCoverageFraction`, and `gaps.note`; it never fabricates editions.
- CLI: `python -m fantasy_projections.injury_report_history --db <db> coverage|as-of|migrate`.

## 4. Before/after reproduction

| Check | Frozen baseline (before) | A14b track (after) |
| --- | --- | --- |
| Baseline DB schema/inputs | No `injury_report_*` tables; `inputs` has 11 keys including `future_injuries=[]`; `schedule` = 2-item `[schedule, issued]` | `service.connect` on a baseline copy creates the 10 append-only tables/triggers and one migration ledger row; baseline DB itself unchanged |
| Historical as-of read | No edition history/as-of API; only legacy dated `future_injuries` rows filtered by `statusPublishedAt <= origin` | `status_as_of` / `replay_injuries_at` return editions, slots, clears, ambiguity, gaps and explicit strict/published-only/legacy provenance; restored DB copy reopens with ledger still 1 and reads preserved |
| Normal refresh / archive path | Parses latest report only into `future_injuries`; archive `injury_report` rows used only for latest report dict | Refresh/archive normal paths additionally persist compact editions (service fixture verified: 1 edition, 2 slots, 1 matched status, 1 observation, Out forecast gating `official_status_zero`); archive import verified idempotent with `unknown` slots and no clearing |
| Real local edition, 2026-11-16 02:15 ET | Only one local report PDF/text exists, no durable edition/history or coverage report | Parsed/ingested real edition: `editionId=ire-0e355f4fb4bf25bb270f50e3`, published `2026-11-16T07:15:00+00:00`, observed `2026-11-16T08:37:13+00:00`, 13 games, 26 team slots (11 submitted, 15 NOT YET, 0 missing/conflict/unknown), 57 status rows (47 matched, 10 unmatched, 0 ambiguous), reportDates `2026-11-16`,`2026-11-17`; `contentSha256=4ea7d145ac50817f37e090067787436646f8bfad2287f45c21b3e93109958725` |
| Real schedule coverage | No coverage metric | Saved 2026-27 schedule: 162 game dates, 1,230 games. Edition issued on `2026-11-16` covers 1/162 report dates; **161/162 report dates missing**; 1,217/1,230 schedule games not referenced by an edition; 13 games referenced (8 on 11/16, 5 on 11/17 listed as NOT YET SUBMITTED); 0 clears derivable from the single edition; 0 conflicts/rejections; legacy baseline `future_injuries` rows 0 |
| Real origin snapshot | N/A | At `2026-11-16T08:00:00Z` strict: `unavailable_no_report_editions` (0 editions available, 1 observed-after-origin excluded); at/after `2026-11-16T08:37:13Z`: `available`, 1 edition, 47 statuses, 26 team slots, 10 unmatched rows, 0 clears |

Behavioral test coverage in `fantasy_projections/test_injury_report_history.py` (20 tests):
migration idempotence/append-only triggers; Out→Questionable→cleared with confirmed
submission; absent/NOT YET/missing/conflict/unknown slots never clear; submitted vs NOT YET
explicit team submission; out-of-order backfill adjacency + origin invariance; strict vs
published-only observation availability; same-time duplicate/conflict policies and ambiguity;
future rejection audit/default raise; missing/legacy provenance and never-clear; A11b sync
idempotence/cross-source dedupe/invalid audit; parser synthetic + real PDF/text counts;
archive loader/import entrypoint idempotence/no clearing; absence provider + absence_pilot
withdrawal classification; coverage/gaps; restored baseline copy migration twice and
historical reads; normal refresh entrypoint with latest flow/gating preservation and future
rejection; optional real A11b adapter payload dedupe (runs when A11b integration is present).

## 5. Fixtures, hashes and dependency artifacts

- Real local report PDF: `/home/aether/Documents/fantasy/research/week5-lineup-2026-11-16/injury-report-2026-11-16-0215ET.pdf`
  (`93,221` bytes, SHA-256 `f32a598536e830d19dbc79ea40ab45ac147f3e335c93005e826e6497ed94b5e2`)
- Real local report text: `/home/aether/Documents/fantasy/research/week5-lineup-2026-11-16/injury-report.txt`
  (`12,855` bytes, SHA-256 `2246e67b7091d8b775d8619db5bdaf9d1e4960a151b876fe2686e44f0624889a`)
- Baseline DB: SHA-256 `28b9d07a1a2c5fe6a1c858c5ba2374b116fd650cbea5a48286b108bc3926a1c7`,
  `77,225,984` bytes (verified unchanged after all work; temp copies only under `/tmp/opencode/a14b-*`).
- Read-only integration inputs tested:
  - A13a patch `goal-corrective-a13a-patch-20261221T102318Z.diff` SHA-256 `3e51670caef800ed1577a990235464d2764c11ef8812638f29a3b7185aefd06f`
  - A11b patch `goal-corrective-a11b-patch-20261221-100949.diff` SHA-256 `9c4b722ba04523047ecd90726716a1c6f4965c1f1dbd2ba696313ba4e47864e6`
  - A17a patch `goal-corrective-a17a-patch-20261221-082907.diff` SHA-256 `78055c09438dd3d9690f6390fcf3f48a91ca1efe58e229f4d8e9addd1c0c2fb4`
- All temporary migration/restore/refresh/archive/integration copies were created only under
  `/tmp/opencode/a14b-*` and were removed after verification; no real edition was fabricated.

## 6. Exact commands and results

All commands run from the A14b track root with the pinned Python and thread environment above
unless noted.

1. **Compile:**
   ```
   .venv/bin/python -m py_compile fantasy_projections/injury_report_history.py \
     fantasy_projections/sources.py fantasy_projections/service.py \
     fantasy_projections/test_injury_report_history.py
   ```
   Result: `PY_COMPILE_OK` (exit 0).

2. **Targeted suite:**
   ```
   python -m unittest fantasy_projections.test_injury_report_history \
     fantasy_projections.test_projections fantasy_projections.test_form \
     fantasy_projections.test_replay_origin
   ```
   Result: `Ran 223 tests in 8.505s` — `OK (skipped=1)` (the 1 skip is the optional real
   A11b adapter test when `source_coverage` is absent from the isolated A14b track; it runs and
   passes in the integrated track below).

3. **Full suite (all 18 test modules):**
   ```
   python -m unittest -v fantasy_projections.test_advanced_stats \
     fantasy_projections.test_form fantasy_projections.test_form_replay \
     fantasy_projections.test_injury_report_history fantasy_projections.test_lead_calibration \
     fantasy_projections.test_ml_components fantasy_projections.test_ml_components_real \
     fantasy_projections.test_ml_counts fantasy_projections.test_ml_direct \
     fantasy_projections.test_ml_ensemble fantasy_projections.test_ml_features \
     fantasy_projections.test_ml_forest fantasy_projections.test_ml_minutes \
     fantasy_projections.test_ml_replay fantasy_projections.test_ml_shooting \
     fantasy_projections.test_projections fantasy_projections.test_replay_origin \
     fantasy_projections.test_thresholds
   ```
   Result: `Ran 487 tests in 40.832s` — `FAILED (failures=1, errors=1, skipped=1)`, matching
   the frozen baseline's two pre-existing unrelated failures:
   - `test_form_replay.ReplayRunnerTest.test_run_replay_short_circuits_unavailable_holdout_without_fitting`
     (`predeclaration.sha256Matches` false; frozen fixture/artifact state),
   - `test_ml_components_real.RealComponentsIntegrationTests.setUpClass` (missing copied Part II
     fitted-head artifacts under `implementation/artifacts/part2/...`).
   No A14b test fails; all new tests pass.

4. **Dependency integration (temp copy `/tmp/opencode/a14b-integration/track`):**
   Applied in order with `patch -p1 --forward --batch`:
   - baseline → A13a patch: all files patched;
   - → A11b patch: all files patched;
   - → A14b patch: `injury_report_history.py` and `test_injury_report_history.py` added,
     `service.py` hunks applied with offsets `+1`, `+1`, `-59`, `+67`, `sources.py` patched.
   Then:
   ```
   python -m unittest fantasy_projections.test_injury_report_history \
     fantasy_projections.test_source_coverage
   ```
   Result: `Ran 34 tests in 11.020s` — `OK` (including the optional real A11b adapter payload
   vs live parser dedupe test: same `editionId`, 2 observations, 0 conflicts).
   A17a patch compatibility check on the integrated tree:
   `patch -p1 --dry-run --forward --batch < A17a patch` → exit `0` (sources hunks apply with
   offset 1; no overlap with A14b hunks).

5. **Restored baseline copy / real facts:** baseline copy `service.connect` migration ledger
   count 1; second `service.connect`/`history.migrate` no-op ledger still 1; real edition
   ingest/coverage facts in section 4; baseline DB hash/size re-checked unchanged
   (`28b9d07a...`, `77,225,984` bytes). CLI `python -m fantasy_projections.injury_report_history
   --db <tmp copy> coverage` / `as-of --origin ...` uses the same readers.

## 7. Real coverage and blockers (honest)

- Only **one** real official report edition exists locally (`2026-11-16 02:15 ET`,
  PDF/text above). No historical report-edition series exists in `data/research`; therefore
  **161 of 162 schedule game dates have no report edition issued on that date**, and
  **1,217 of 1,230 schedule games are not referenced by any stored edition** (13 games are
  referenced by the single edition: 8 on 11/16 with submitted/not-submitted slots and 5 on
  11/17, all `not_yet_submitted`). The 11/16 edition also lists 10 unmatched player rows.
- Because only one edition exists, no real clear transition (`newer confirmed submission omits
  a prior listing`) can be derived from real data: real clear rows = 0. Clear/backfill/
  ambiguity behavior is verified with explicit synthetic editions, not fabricated real rows.
- The real archive `injury_report` parquet was not downloaded; archive ingestion (including
  `unknown` slots never clearing and idempotent re-import) is verified with a synthetic
  Parquet archive through `service._import_archive` and `sources.load_archive_report_editions`.
- Baseline `future_injuries` is empty, so real legacy reads contain 0 rows; legacy merge,
  future/undated/invalid exclusion and never-clearing behavior are verified with synthetic
  stored legacy inputs.
- The A11b real adapter payload test is guarded on `source_coverage` availability; it is
  skipped in the isolated A14b track and passes in the A13a+A11b+A14b integration copy
  (real PDF/text/games, 47 matched statuses, 26 team slots).

## 8. Apply and integration instructions

1. Start from the frozen baseline track and apply prerequisites in order (A13a and A11b are
   integrated before/alongside this slice; verified order):
   ```
   patch -p1 --forward --batch < .../goal-corrective-a13a-patch-20261221T102318Z.diff
   patch -p1 --forward --batch < .../goal-corrective-a11b-patch-20261221-100949.diff
   patch -p1 --forward --batch < .../goal-corrective-a14b-patch-20261221T180053Z.diff
   ```
   The A14b patch contains only the 4 owned files above and excludes implementation/report,
   `data`, `__pycache__` and temp artifacts. A13a's `service.py` hunks and A11b's
   `source_coverage.py`/`advanced_stats.py` are unaffected by A14b's insertions (verified by
   clean apply with offsets). A17a's additive `sources.py` hunks also apply cleanly after A14b
   (dry-run offsets 1).
2. Migration is automatic in `service.connect(path)` (creates tables/triggers, ledger, syncs
   A11b `source_coverage:a11b:report_edition:*` payloads). For an explicit migration/audit run:
   ```
   python -m fantasy_projections.injury_report_history --db <path> migrate
   python -m fantasy_projections.injury_report_history --db <path> coverage
   python -m fantasy_projections.injury_report_history --db <path> as-of \
     --origin 2026-11-16T09:00:00+00:00 --availability strict
   ```
3. Verify with the targeted and full commands in section 6. Use only temp copies of the
   production DB for write/refresh/restore tests; the frozen baseline DB is read-only and
   remains hash-verified unchanged.
4. Rollback/safety: the schema is additive and append-only (no destructive updates/deletes;
   triggers abort mutation). Existing latest-report flow and gating remain active even if the
   additive history ingest encounters an unexpected payload error.
