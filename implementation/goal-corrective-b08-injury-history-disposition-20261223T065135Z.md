# B08 — Report and reconcile injury edition persistence failures

- **Generated (UTC):** `2026-12-23T06:51:35Z` (`20261223T065135Z`)
- **Assignment:** follow-up corrective goal **B08** ([brief](../plan/corrective-followup/b08-injury-refresh-evidence.md)); audit finding B08 in [audit-corrective-goal-20261223-031327.md](audit-corrective-goal-20261223-031327.md)
- **Track (writable):** `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-b08-20261223-041941`
- **Frozen baseline (read-only):** `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-b-20261223-041941`
  - `data/player-projections.sqlite3` SHA-256 `f98529d907c76bb13e90ce779d888662f7f18790eb7927477d831fdbcaeefff7` (matches `BASELINE.json` `baselineDbSha256`; read-only `0444`; unchanged)
- **Pinned Python:** `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python`
- **Thread environment:** `OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=4 TMPDIR=/tmp/opencode`
- **Focused patch against baseline:** [goal-corrective-b08-patch-20261223T065135Z.diff](goal-corrective-b08-patch-20261223T065135Z.diff) (`2,115` lines, `111,442` bytes, SHA-256 `9ae27900ecbbc983c673aac37fcac5a5e60ba4a83467de7ca287d076a85efb46`); `patch --dry-run -p1` against the frozen baseline succeeded for all 5 files.
- **Shared contract fixture/manifest:** `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-goal-corrective-b-shared-20261223-041941/fixtures/b08/injury-history-disposition-contract.json` and `manifest/b08-injury-history-disposition-manifest.json`.

## 1. Outcome and deliverables

The normal refresh/archive paths now consume the durable `ingest_edition` result/exception contract instead of swallowing persistence exceptions or ignoring `record_and_keep` conflict dispositions. Source fetch/parse success (`sources.injuries.status`, `publishedAt`, `rows`) is reported separately from durable history persistence/verification in top-level `sources.injuries.history*`, `sources.injuries.coverage` and the stored snapshot payload.

Changed files (5, baseline-relative):

| File | Change | SHA-256 |
| --- | --- | --- |
| `fantasy_projections/injury_report_history.py` | Normalized B08 disposition/result contract on all `ingest_edition` returns; `summarize_ingest_result` / `summarize_ingest_exception`; `edition_identity`, `live_report_view` (canonical accepted live status/submitted slots), `edition_history_summary` | `a56f615bc39f718ed70c7e074d721693c133fe35d3241c6e95936c1802e53b65` |
| `fantasy_projections/service.py` | Injury refresh ingestion helper with rollback savepoint; source-vs-history diagnostics; canonical accepted-evidence live merge/clearing on accepted/duplicate/conflict; conflict/write-failure diagnostics and fallback identity; offline/archive history disposition; archive `injuryHistory` metadata propagation | `1658913b79e92eddebc98f5e03fac9dc52deb0fdec1ce8b4c7358cdee84240c6` |
| `fantasy_projections/import_integrity.py` | Archive injury stage aggregates normalized dispositions and conflict-existing accepted edition ids; no API break | `1236feff909b4729045a3417d4b01369a71661fd4c981a227291c28530e27beb` |
| `fantasy_projections/openapi.json` | Additive `Roster.sources` diagnostics documentation and refresh description for injury history disposition/conflict behavior | `7d68f380aa13d25d35c0c548fe19b0b59372bef28885ab26983733c8948b8a38` |
| `fantasy_projections/test_injury_report_history.py` | New disposition/rollback/refresh tests and updated refresh duplicate/same-origin diagnostics assertion; B09 path lines left untouched | `7aee341459ab4418a1fd315c8d3e91277130e96f9891dd8bd2d26d095c7a4bd7` |

No changes to defaults, scoring weights, lock-in scoring, activation gates, refresh-on-request semantics, opt-in pruning, raw PBP handling, or the main database. `sources.injuries` remains the live source status (`ok` for a valid fetched/parsed report); durability failures are explicit rather than hidden.

## 2. Disposition/result contract

`ingest_edition` preserves every existing return field and adds:

- `disposition`: `accepted | duplicate | conflict | future_rejected | unavailable | transient_failure | explicit_error`
- `persistenceStatus`, `failureClass`, `retryable`, `retryableWhen`, `requiresNewerVerifiedCorrection`
- `accepted`, `durableEditionStored`, `canonicalEditionId`, `incomingEditionId`, `source`, `sourceEditionId` (plus existing conflict/rejection/observation/clearing fields)

| Outcome | Disposition | Failure/conflict class | Retryable | Durable canonical |
| --- | --- | --- | --- | --- |
| Created edition (incl. `record_and_append` conflict) | `accepted` (`conflict` if same-time appended) | `null` (`same_publication_conflict`) | `false` | Stored |
| Identical semantic edition | `duplicate` | `null` | `false` | Existing stored |
| `record_and_keep` same publication | `conflict` | `same_publication_conflict` | `false`; `requiresNewerVerifiedCorrection=true` | Existing accepted edition preserved |
| Publication after cutoff | `future_rejected` | `future_report_edition` | `true` (`after_refresh_cutoff`) | None stored; rejection audited |
| Persistence exception (`RuntimeError`, sqlite/OS error) | `transient_failure` | `persistence_failure` / `storage_error` / `storage_io_error` | `true` | None stored this call; partial writes rolled back |
| Invalid payload / explicit validation error | `explicit_error` | `invalid_report_edition` / `unexpected_persistence_error` | `false` | None stored |
| Schema unavailable / no durable fallback | `unavailable` | `history_schema_unavailable` / `no_durable_report_edition` / `source_fetch_or_parse_failed` | `false` | None stored |

`ReportEditionConflictError` maps to `conflict` (`conflict_rejected`) and `FutureReportError` to `future_rejected`. Contract fixture: `fixtures/b08/injury-history-disposition-contract.json` in the shared directory.

## 3. Refresh behavior and diagnostics

`sources.injuries` now stores/returns (`snapshot["sources"]["injuries"]` and refresh response):

- Top-level source fetch/parse fields unchanged/additive: `status`, `publishedAt`, `rows`, plus `historyStatus`, `historyDisposition`, `historyPersistenceStatus`, `historyFailureClass`, `historyRetryable`, `historicalEvidenceVerified`.
- `history`: normalized outcome + `attempted`, `recordedAt`, `liveStatusAvailable`, `liveGatingApplied`, `liveReportApplied`, `verifiedHistoricalEvidence`, `liveOnly`, `durableEditions`, `durableEditionsAvailableAtOrigin`, `durableEditionId`, `durablePublishedAt`, `fallback` (`editionId`, `publishedAt`, `observedAt`, `source`, `contentSha256`, counts) and `error`/`errorType`.
- `coverage`: `sourceFetch`, `sourceFetchSuccess`, `historyDisposition`, `failureClass`, `retryable`, `liveStatusAvailable`, `liveGatingApplied`, `liveReportApplied`, `historicalEvidenceVerified`, `liveOnly`, durable counts/ids/timestamps, `fallbackAvailable/EditionId/PublishedAt`, and explicit `note`.

Behavior guarantees implemented and exercised:

1. **Persistence failure (`RuntimeError('fixture persistence failure')`)** — Ingest runs inside a service savepoint (`b08_injury_history_ingest`); exception is classified, never swallowed. Live valid fetched report still produces the Out row/gating (`official_status_zero`) with `history.disposition=transient_failure`, `failureClass=persistence_failure`, `retryable=true`, zero durable editions, `verifiedHistoricalEvidence=false`, `liveOnly=true`, `liveReportApplied=true`. No historical evidence claim; strict `status_as_of` stays `unavailable_no_report_editions`; `include_legacy=True` exposes only explicit legacy rows (`legacy=true`, `clearingEvidence=false`).
2. **Retry** — A later accepted refresh stores the canonical edition (published at original report time, observed at retry), reports `accepted`/`verifiedHistoricalEvidence=true`/`liveOnly=false`, restores strict `status_as_of` at/after retry observation time, and never backfills the edition into the earlier strict origin. Original failure snapshot diagnostics remain immutable.
3. **Same-publication conflict (`record_and_keep`)** — Conflict audit recorded/reused; previous accepted edition count/content preserved. Live status and clearing/submission semantics use `live_report_view` from the accepted canonical edition, not rejected incoming content; diagnostics report `conflict`, `same_publication_conflict`, `retryable=false`, `requiresNewerVerifiedCorrection=true`, canonical/incoming ids, `conflictId`, `durableEditions=1`. A genuine later publication is accepted and updates both live status and strict history.
4. **Duplicate** — Canonical edition unchanged; observation appended for a new observation time; `duplicate` disposition agrees with live accepted view; no conflict/edition duplication.
5. **Newer clearing vs missing submission** — Accepted canonical edition submitted omission clears to `not_listed` in both live status and derived history clear rows (forecast becomes `assumes_playing`). Missing/not-yet/conflict/unknown team slots never clear the previous Out (forecast stays `official_status_zero`); otherwise official Doubtful/Out zero and assume-play semantics are unchanged.
6. **Future edition** — Rejection audited (`future_report_edition`), no edition stored, report not applied to live gating, previous accepted edition/fallback identity retained, `retryable=true` after cutoff.
7. **Partial write rollback** — Both ingest's internal savepoint and the service savepoint roll back partial edition/observation/game/slot/status/clear writes; previous accepted editions and fallback identity remain; live-only status is explicitly unverified; retry restores consistency without fabricating earlier editions.
8. **Explicit error** — `ValueError`/payload errors report `explicit_error`/`invalid_report_edition`, `retryable=false`, error type/message, zero durable editions; valid live gating remains explicit live-only; retry after correction restores coverage.
9. **Offline/archive fallback** — Offline `saved`/`archived` refresh reports history disposition/durable counts/fallback identity; a live-only saved status after failed persistence has `verifiedHistoricalEvidence=false`/`liveOnly=true` and strict history stays unavailable. When an existing durable edition is older than a failed live-only status, offline diagnostics detect the mismatch (`liveOnly=true`, note discloses strict-history mismatch). Archive stage dispositions propagate via `imported["injuryHistory"]`; archive conflicts preserve accepted canonical evidence in live status.
10. **Strict history** — `status_as_of`/historical reads only consume durable editions; failed live-only `future_injuries` rows are legacy-only and never independently verified evidence.

## 4. Tests and results

Targeted B08 suite (29 tests, 3 optional B09-path skips in default track):

```
python -m unittest fantasy_projections.test_injury_report_history
Ran 29 tests in 0.497s — OK (skipped=3)
```

New/updated coverage in `test_injury_report_history.py`:

- `test_ingest_result_disposition_contract_and_exception_classification` — result fields for accepted/duplicate/conflict/future + exception classifications (`ReportEditionConflictError`, `FutureReportError`, `ValueError`, `RuntimeError`, sqlite schema/locked).
- `test_ingest_transaction_failure_rolls_back_partial_edition_rows` — internal ingest savepoint rollback then retry.
- `test_refresh_persistence_failure_discloses_and_retry_restores_coverage` — required mock RuntimeError, zero durable rows, live Out zero, stored snapshot diagnostics, strict as-of before/after retry, no past fabrication.
- `test_refresh_same_publication_conflict_duplicate_and_later_correction` — same publication conflicting Questionable vs accepted Out preserves accepted live/gating; conflict audit idempotence; duplicate observation; later verified correction updates live/strict history.
- `test_refresh_newer_submission_clears_but_missing_submission_never_clears` — submitted clearing vs missing slot retention and clear-row/forecast differences.
- `test_refresh_future_report_preserves_previous_edition_identity` — rejection audit, previous edition/fallback identity, live fallback retained.
- `test_refresh_offline_and_archive_fallback_diagnostics` — saved offline after failure, archived fallback with durable archive edition, and offline live-only mismatch against older durable edition.
- `test_refresh_partial_injury_write_rolls_back_and_preserves_previous_edition` — wrapper writes then raises; prior edition/rows intact, fallback identity, live-only status, retry strict-origin check.
- `test_refresh_explicit_ingest_error_reports_and_retry_accepts` — explicit ValueError diagnostics/live-only gating then accepted retry.
- Existing normal/future refresh tests extended for duplicate diagnostics and future disposition/retryability; existing same-origin second refresh now expects one canonical edition but two duplicate observations because immutable snapshot payload diagnostics changed accepted -> duplicate (new allocated issue timestamp).

Targeted related modules:

```
python -m unittest fantasy_projections.test_injury_report_history fantasy_projections.test_import_integrity fantasy_projections.test_final_coverage
Ran 60 tests in 1.360s — OK (skipped=4)
```

Full track suite (all 56 test modules; inherited read-only `implementation/fixtures/a06a_portable_replay_bundle` files were made writable in the track copy only so existing A06a copy/write tests could run; no file content changed):

```
python -m unittest <all fantasy_projections.test_* modules>
Ran 1074 tests in 272.252s — OK (skipped=7)
```

Real parser/restore checks with the B09 durable baseline path (`.../fantasy-projections-baseline-goal-corrective-b-20261223-041941/data/player-projections.sqlite3`), executed by overriding the module's stale `BASELINE_DB` path at runtime without editing B09's lines:

- `test_restored_baseline_copy_migration_twice_and_historical_reads` — PASS
- `test_real_report_parser_counts_and_latest_injuries_opt_in` — PASS
- `test_optional_real_a11b_adapter_payload_dedupes_live_parse` — PASS

`py_compile` passed for all changed Python files; `openapi.json` parsed successfully; focused patch `patch --dry-run -p1` succeeded against baseline.

## 5. Integration seam and notes

- **B01/B02 seam:** `service.py` changes are scoped to injury helpers inserted immediately before `_refresh` (no changes inside `_refresh` publication/revision allocator, appearance/revision writers, final-coverage or schedule paths), the injury block inside `_refresh_build` (replacing only the old injury try/ingest/source-status section), and additive archive injury-stage metadata in `_import_archive`. Reconcile by retaining B01/B02 hunks in their areas and this injury-only block; no shared helper names collide.
- **B09 seam:** Left `BASELINE_DB` / skip path lines untouched in `test_injury_report_history.py`. B09's portable path update should be merged on top; real parser/restore checks were verified ready against the B09 durable baseline path. B09 is the only blocker to those three tests running without skip in the merged suite.
- **Archive import strictness:** `ingest_archive_injury_stage` still raises/rolls back the archive unit on failure and now returns normalized `dispositions` plus `conflictExistingEditionIds`; `_import_archive` stores `injuryHistory` on `archive:<season>` metadata. No historical edition is fabricated.
- **Known environment note:** frozen baseline files are read-only; the track copy's A06a fixture bundle was chmod u+w only to execute existing replay-runner tests. Content hashes and the focused patch are unaffected.
- **Cleanup:** Temp test directories were created under `TemporaryDirectory` and auto-removed; `/tmp/opencode/b08-full-suite.log` removed; no persistent probe database was created; baseline database remains unchanged at SHA-256 `f98529d907c76bb13e90ce779d888662f7f18790eb7927477d831fdbcaeefff7`.
