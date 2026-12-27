# D32 — Preserve current source observations on rejected historical final attempts

- **Assignment:** D32 ([dispatch brief](goal-corrective-d-dispatch-brief-20261225-181422.md); [roadmap](../plan/next-model-improvements.md#d32--preserve-current-source-observations-on-rejected-historical-final-attempts); [audit](audit-pre-fix-final-coverage-20261225-102136.md#d32--a-rejected-historical-fetch-failure-rewinds-the-current-source-observation)).
- **Status:** implementation complete in isolated track; no main source/plan edits; no candidate activation.
- **Baseline:** run stamp `20261225-181422`; `fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-d-20261225-181422`; source tree SHA-256 `06697e766a6374be93e3655c5ffb99e4ddad8584ca7fd5cb6f9cc7c8a43f36dd`; plan SHA-256 `6cc08c85175fe881e3dec80a80f9b50f1386d06a0ad0868242137db95885d178`; main DB SHA-256 still `f548e75e8bcf843764383670bcb01f878059915d5e4576bc40f0d13901cf01b3`.
- **Track:** `fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-d32-20261225-181422`.
- **Focused patch:** `implementation/goal-corrective-d32-patch-20261226-012511.diff` (2 changed files, 55,382 bytes; SHA-256 `70548ec65fecedc9635ae0b95de6bf4503426dfc7d2dbafdb8cd62b2ee6ae94a`).

## 1. Scope and defect fixed

Before D32, after a Dec 4 verified official final, `record_game_failure` for the same game observed Dec 2 passed through `_upsert_observation` unconditionally. Coverage revisions correctly rejected the out-of-order failure, but the `final_source_observations` row was overwritten to `status="failed"`, `observed_at=Dec 2`, empty available partitions and missing `["box", "status_roster"]` while retaining the Dec 4 last-success fields. Current coverage and source diagnostics disagreed, and the rejected failure had no separate audit record.

Implemented:

- Canonical observation-instant ordering in the shared source-observation projection (`_observation_instant`, `_observation_attempt_action`, `_upsert_observation`) for official-final success/failure and other observation callers.
- Rejected historical/same-time-conflicting attempts are retained in `details.rejectedAttempts` (chronologically sorted, deduplicated by `attemptKey`) without changing current status, observation time, last-success identity, partitions, coverage, backlog or attempts. Same-instant identical attempts are idempotent; a same-instant successful observation replaces a failed placeholder; conflicting same-instant observations preserve the existing current observation and audit the conflict
  (`observation_out_of_order` / `observation_same_timestamp_conflict`, plus the coverage conflict code when one was recorded).
- `record_game_failure` preflights observation ordering; rejected/idempotent historical failures do not mutate coverage rows/revisions, backlog attempts, partitions or observation counters. `final_coverage_conflicts` keeps the out-of-order/same-time coverage conflict audit once per rejected attempt. Genuinely later failures still update current failure state, reopen the retry backlog and keep the C09 failed-refetch fallback eligible; later successful retries restore current success/partitions and resolve the backlog.
- Current source audit projections (`audit`, `service.final_coverage_audit`, CLI `final-coverage-audit`) expose `rejectedAttempts` separately in game-level observations and summary units/totals while `byStatus` and `failed` reflect only the current observation. No schema or migration added.

Reproduction probe (synthetic temp SQLite; applies a valid two-team 5×48-minute official final at Dec 4 noon UTC, then calls `record_game_failure(..., TimeoutError("timeout"), Dec 2 noon UTC, code="fetch_error")`):

```
cd <baseline-or-track-root>
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
  PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. \
  /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python \
  /tmp/opencode/d32-probe.py
```

Before (baseline):

```
APPLIED {"coverageStatus": "complete", "sourceRevision": "nba_final_box:90e28504c86e9f4c", "status": "ok"}
FAILURE {"conflictReason": null, "idempotent": null, "rejected": null, "stateConflict": true, "status": "failed"}
COVERAGE {"coverage_status": "complete", "final_known_from": "2026-12-04T12:00:00+00:00", "final_revision": "nba_final_box:90e28504c86e9f4c", "stale": 0, "verified_final": 1}
OBSERVATION {"attempts": 2, "available_partitions": [], "error": "timeout", "last_success_at": "2026-12-04T12:00:00+00:00", "last_success_revision": "nba_final_box:90e28504c86e9f4c", "missing_partitions": ["box", "status_roster"], "observed_at": "2026-12-02T12:00:00+00:00", "rejectedAttempts": [], "status": "failed"}
BACKLOG {"attempts": 0, "reason": "complete", "state": "resolved"}
AUDIT_OBSERVATIONS {"byStatus": {"failed": 1}, "failed": 1, "rejectedAttemptsTotal": 0}
CONFLICTS {"available_from": "2026-12-02T12:00:00+00:00", "count": 1, "detail": "out-of-order coverage state cannot be placed in a half-open interval"}
C09_COMPLETION {"completionState": "complete", "eligibleForGrading": true, "finalRevision": "nba_final_box:90e28504c86e9f4c"}
```

After (track):

```
APPLIED {"coverageStatus": "complete", "sourceRevision": "nba_final_box:90e28504c86e9f4c", "status": "ok"}
FAILURE {"conflictReason": "final_coverage_out_of_order_observation", "idempotent": false, "rejected": true, "stateConflict": true, "status": "failed"}
COVERAGE {"coverage_status": "complete", "final_known_from": "2026-12-04T12:00:00+00:00", "final_revision": "nba_final_box:90e28504c86e9f4c", "stale": 0, "verified_final": 1}
OBSERVATION {"attempts": 1, "available_partitions": ["box", "status_roster"], "error": null, "last_success_at": "2026-12-04T12:00:00+00:00", "last_success_revision": "nba_final_box:90e28504c86e9f4c", "missing_partitions": [], "observed_at": "2026-12-04T12:00:00+00:00", "rejectedAttempts": [{"attemptKey": "f1eb616e4574c0f5d5fb5fb685a17b37e9ce7739cbedcd64c35eb19b5b15447c", "availableAt": null, "availablePartitions": [], "conflictReason": "final_coverage_out_of_order_observation", "coverageConflict": "final_coverage_out_of_order_observation", "currentObservedAt": "2026-12-04T12:00:00+00:00", "currentStatus": "ok", "disposition": "reject_out_of_order", "error": "timeout", "errorCode": "fetch_error", "knownFrom": null, "missingPartitions": ["box", "status_roster"], "observedAt": "2026-12-02T12:00:00+00:00", "payloadHash": null, "reason": "observation_out_of_order", "requiredPartitions": ["box", "status_roster"], "rowCount": 0, "source": "nba_final_box", "sourceRevision": null, "stateConflict": true, "status": "failed"}], "status": "ok"}
BACKLOG {"attempts": 0, "reason": "complete", "state": "resolved"}
AUDIT_OBSERVATIONS {"byStatus": {"ok": 1}, "failed": 0, "rejectedAttemptsTotal": 1}
CONFLICTS {"available_from": "2026-12-02T12:00:00+00:00", "count": 1, "detail": "out-of-order coverage state cannot be placed in a half-open interval"}
C09_COMPLETION {"completionState": "complete", "eligibleForGrading": true, "finalRevision": "nba_final_box:90e28504c86e9f4c"}
```

The probe script was a temporary synthetic fixture under `/tmp/opencode` and was removed after capture; the focused regression module contains the same reproduction plus the other checklist cases.

## 2. Changed files

| Path | Change |
| --- | --- |
| `fantasy_projections/final_coverage.py` | Canonical source-observation ordering (`_observation_instant`, `_observation_attempt_action`, attempt key/rejection helpers), reject/idempotent handling in `_upsert_observation`, ordered `record_game_failure`, and `audit` observation projections exposing `rejectedAttempts`. No schema/migration change. |
| `fantasy_projections/test_d32_observation_chronology.py` | New 6-test focused regression module using synthetic temp-SQLite DBs and D31-compatible two-team 5×48-minute regulation payloads. |

## 3. Implementation contract

- **Schema/version:** no schema migration, columns or tables added. `CONTRACT_VERSION` remains `b02-final-coverage-history-2`; `SCHEMA_VERSION` remains `2`.
- **Ordering:** compare canonical UTC instants of incoming `observed_at` and existing current observation instant (`observed_at`, falling back to `last_attempt_at`/`updated_at`/`first_attempt_at`). Equivalent offset spellings represent the same instant.
  - `incoming < current`: rejected (`disposition="reject_out_of_order"`, `reason="observation_out_of_order"`); current observation fields unchanged.
  - `incoming > current`: accepted normally (success updates current and last-success; failure updates current failure status/partitions, preserves last-success identity and reopens backlog).
  - `incoming == current`, identical success/failure attempt: idempotent no-op (no attempts/backlog/conflict duplication).
  - `incoming == current`, both successes: same content identity (`last_success_revision` + `last_success_payload_hash`) accepts status/partition updates; differing content is `reject_same_timestamp_conflict` / `observation_same_timestamp_conflict`.
  - `incoming == current`, successful observation over failed placeholder: succeeds and replaces the placeholder failure (attempt count increments).
  - `incoming == current`, failure against existing success/failure (or any other conflict): rejected same-timestamp conflict; existing current observation and audit conflict entry retained once per `attemptKey`.
- **Rejected attempt audit record:** stored in `details.rejectedAttempts`, sorted by canonical `observedAt` ascending then `attemptKey`; fields: `attemptKey` (SHA-256 of normalized attempt signature), `disposition`, `reason`, `conflictReason` (coverage conflict code when available, otherwise observation reason), `stateConflict`, `status`, `source`, `sourceRevision`, `payloadHash`, `observedAt`, `knownFrom`, `availableAt`, `requiredPartitions`, `availablePartitions`, `missingPartitions`, `rowCount`, `error`, `errorCode`, `currentObservedAt`, `currentStatus`, optional `coverageConflict` (`final_coverage_out_of_order_observation` or `final_coverage_same_timestamp_conflict`). Existing `details` keys are retained; older rows without the field behave as having no rejected attempts.
- **`record_game_failure` return:** existing keys `status`, `game`, `error`, `errorCode`, `stateConflict` preserved; additive `rejected`, `idempotent`, `observationUpdated`, and for rejected attempts `conflictReason`, `currentObservationStatus`, `currentObservedAt`. Rejected attempts leave coverage row/revisions, `final_retry_backlog`, partition fields, `attempts` and `last_success_*` untouched; a safe coverage-conflict audit row is written once (deduplicated via the rejected `attemptKey`). A genuinely later failure preserves existing failure/backlog/C09 behavior; a successful retry restores `status="ok"`, complete partitions, last-success time and resolved backlog while preserving rejected-attempt history.
- **Audit projections:** game-level `audit(db, game=...)["observations"][*]` includes decoded `rejectedAttempts`; summary `audit(db)["observations"]` adds `rejectedAttempts`, `rejectedAttemptsTotal`, and per-unit `rejectedAttempts` plus additive `lastAttemptAt`, `lastSuccessPayloadHash`, `requiredPartitions`, `availablePartitions`; current `byStatus`/`failed` reflect only the current observation. CLI `final-coverage-audit` and `service.final_coverage_audit` pass through this projection.
- **Edge behavior:** legacy coverage rows without any observation row are not overwritten with a rejected failure; if coverage state conflicts and no existing observation row exists, no failed current observation is installed (coverage remains preserved). Archive callers share the generic `_upsert_observation` guard; archive-specific provenance is left to D32b.

## 4. Verification commands and results

Pinned Python and env from the dispatch brief; all commands run from the track root unless noted.

- Static compile: `PYTHONPYCACHEPREFIX=/tmp/opencode/d32-pycache ... python -m py_compile fantasy_projections/*.py` → `PY_COMPILE_ALL_OK`.
- New focused regression: `... python -m unittest fantasy_projections.test_d32_observation_chronology -v` → `Ran 6 tests in 0.388s` — `OK`.
- Combined focused + closest existing modules:
  ```
  ... python -m unittest \
    fantasy_projections.test_d32_observation_chronology \
    fantasy_projections.test_final_coverage \
    fantasy_projections.test_c09_final_completion \
    fantasy_projections.test_import_integrity \
    fantasy_projections.test_finalization_asof \
    fantasy_projections.test_b07_finalization_idempotence \
    fantasy_projections.test_c15a_history_participation \
    fantasy_projections.test_grading_consumers \
    fantasy_projections.test_history_window
  ```
  → `Ran 109 tests in 18.997s` — `OK (skipped=2)` (existing optional baseline-DB skips). Individual groups also passed: 48 tests OK/1 skip for final coverage/C09/import integrity; 22 OK for finalization/B07; 11 OK for C15a; 22 OK/1 skip for grading consumers/history window.
- Patch apply check: fresh baseline copy `/tmp/opencode/d32-applycheck`; `git apply --check` and `git apply` both exited 0; `diff -r --exclude='__pycache__'` against the track matched (`PATCH_APPLY_AND_DIFF_OK`).
- Main DB/plan hashes rechecked after implementation: main DB `f548e75e…` and plan `6cc08c85…` unchanged. Baseline frozen tree untouched.

## 5. Regression coverage

- Dec 4 verified final followed by Dec 2 timeout: current observation `ok`, observed/known/available Dec 4, complete `["box","status_roster"]` partitions, `last_success_revision/payload_hash/at` aligned with coverage, `attempts` unchanged; coverage complete/verified, revision history single Dec 4 success, backlog resolved; rejected Dec 2 attempt separately inspectable in `details.rejectedAttempts`, coverage conflict table, game/summary audit, service/CLI audit; repeat timeout idempotent with no duplicate audit/conflict rows; C09 completion/as-of coverage still eligible/complete.
- Same-time conflict: equivalent offset instant `2026-12-04T07:00:00-05:00` recognized as Dec 4 12:00 UTC, rejected as `reject_same_timestamp_conflict` / `final_coverage_same_timestamp_conflict`; current success, coverage and backlog preserved; conflict recorded once and repeat idempotent.
- Genuine later failure (Dec 5 after Dec 4): current observation becomes failed with Dec 5 timestamp, empty available/missing box+status_roster partitions, preserved Dec 4 `last_success_*` and `known_from`/`available_at`; coverage stale/failed, backlog pending, audit current failed; C09 `complete_failed_refetch_fallback` eligible and scorecard grade remains eligible/unchanged grade audit; older Dec 3 failure after the Dec 5 failure is audited without rewinding current failure or backlog attempts; successful Dec 6 retry through `catch_up_finals` restores current success/partitions, resolves backlog, leaves three coverage revisions (success/failure/success) and preserves rejected-attempt audit.
- Same-time retry/success controls: identical same-instant failure retry idempotent; different same-instant failure conflicts and keeps current failure; same-instant successful retry replaces failed placeholder, increments attempts and preserves rejected audit; accepted failure first path still opens backlog.
- Out-of-order changed payload control: Dec 2 changed official payload after Dec 4 final raises `BackdatedRevisionError`, preserves newer current box (pts 10), coverage revision/known-from and observation with no rejected attempt.
- D31 fixture coordination: tests use two-team 5×48-minute regulation payloads with five starters per team (per-team 240 minutes) so D31 participation/starter validation remains compatible; no DNP-only team is used for a complete-final fixture.

All tests are synthetic/fixture/contract-only; no real-data refresh or real outcome evidence was obtained.

## 6. Limitations, handoff and merge instructions

- **Shared-file dependencies / merge order:**
  - **D32b (archive-season observation chronology/provenance):** implemented later on the same `final_coverage.py` source-observation helpers. D32 owns the shared projection contract (`_observation_instant`, `_observation_attempt_action`, `_upsert_observation`, `details.rejectedAttempts`, audit projections); D32b owns `record_archive_success`/`record_archive_failure` provenance, `known_from`/`available_at` content availability, partition transitions and `import_integrity.py` failure adapter. Merge D32 before D32b (roadmap order). D32b should reuse the helpers and may pass `conflict_code`/`force_reject` to `_upsert_observation`; its callers should keep archive-specific fields and known-from rules separate. Collision points: source-observation block above `_upsert_observation`, `record_game_failure`, `audit` observation projection. Do not blindly overwrite these functions with a later copy; reconcile function-level hunks.
  - **D31 (final validation/completeness):** edits `final_coverage.py` validation/evaluation/fixture behavior, not the observation helpers or `record_game_failure`. Merge D31 and D32 together per roadmap; rerun D31 valid/incomplete final tests plus all D32 tests. D32 tests intentionally use D31-compatible valid 5×48-minute two-team payloads.
  - **D24 (history consumers):** no source changes to history modules; C09/history consumers continue using current coverage state revisions, which remain aligned. Rerun history/scorecard consumers after integration (`test_c15a_history_participation`, `test_history_window`, `test_grading_consumers`, `test_b07_finalization_idempotence`).
  - **General shared-file note:** `final_coverage.py` is also touched by D31/D32b/D33/D34/D35; our only changes are in the source-observation block, `record_game_failure` and `audit`, with no validator/archive/revision-store changes.
- **Coordinator checks to rerun:** D32 focused module; `test_final_coverage`, `test_c09_final_completion`, `test_import_integrity`, `test_finalization_asof`, `test_b07_finalization_idempotence`, `test_c15a_history_participation`, `test_grading_consumers`, `test_history_window`; then D31/D32b focused suites and the full suite in the integration copy. Verify D32b archive chronology and D31 completeness checks against the composed observation writer.
- **Portable reproduction command (integrated source):**
  ```
  cd <integrated-root>
  OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
    PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. \
    /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python \
    -m unittest fantasy_projections.test_d32_observation_chronology -v
  ```
  Expected: 6 tests OK. For manual probe, apply a valid two-team official final at Dec 4 via `final_coverage.apply_official_final`, then call `final_coverage.record_game_failure(..., TimeoutError("timeout"), Dec 2, code="fetch_error")`; expect current observation `ok` with Dec 4 complete partitions and one `rejectedAttempts` entry (`reject_out_of_order`, `final_coverage_out_of_order_observation`).
- **Limitations / unverified:** all verification is synthetic temp DB; main DB currently has zero final coverage/source observation rows (audit), and no live official feed or restored production DB exercise was performed. No real grading/refresh evidence claim is made. Legacy coverage rows lacking a source observation are protected from rewind but not backfilled with a current observation by this assignment. No candidate activation, schema migration or main source/plan/DB edits were made.

Only the focused patch and this report were written in main `implementation/`; no main source, plan, database, backup, frozen baseline or other-track files were modified. Temporary probe files and `/tmp/opencode/d32-*` scratch were removed.
