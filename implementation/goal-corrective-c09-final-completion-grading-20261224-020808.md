# Goal Corrective C09 — Share verified final completion across scorecard, evaluation and Lock-In

- **Assignment:** C09 — Share verified final completion and correction state
  across scorecard, evaluation and Lock-In. Brief:
  `plan/corrective-second-followup/c09-scorecard-completion.md`; audit
  `implementation/audit-additional-corrective-findings-20261223-170733.md#c09`.
- **Track (writable source/tests/docs):**
  `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-c09-20261223-180348`
- **Baseline (read-only):**
  `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-c-20261223-180348`
  (`runStamp=20261223-180348`, `baselineDbSha256=0b3f8b7a8205bc03312904da81fcfafc675606450a8d447ca5ff39330f621987`).
- **Main raw DB hash (untouched):**
  `a5f342656247c9b13bef61624edf07a6d06453a551af69b5c4ab7b5f8128418e`
  (matches `BASELINE.json`; plan SHA-256
  `4be4d68565b7d3b95990f45347c1b4dd916f9d2cb600454d2fe325997d0c9ac8`).
- **Shared handoff root:**
  `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-goal-corrective-c-shared-20261223-180348`
  (unique C09 paths only: `contract/c09-*`, `fixtures/c09/*`,
  `manifest/c09-*`).
- **Status:** Implemented and verified in the isolated track against synthetic
  temp-SQLite fixtures and a private copy of the frozen baseline DB. No
  main/baseline/plan edit, no real-data refresh, no schema migration, no
  scoring/default/activation change. Main DB still has **0** final coverage
  rows; all completion history behavior below is synthetic/fixture-proven only
  and does not count as real evidence.
- **Focused patch:**
  `implementation/goal-corrective-c09-patch-20261224-020655.diff` (9 files,
  `221248` bytes, SHA-256
  `3a6bf02aa42ae628dfe569a9166d047e857059013cae21e81196eaea046ca4ec`);
  baseline-relative, `patch --dry-run -p1` applied all 9 files cleanly.

## 1. Scope and implementation

### Shared canonical completion / grade label contract

Contract version **`c09-final-completion-grading-1`** implemented in
`fantasy_projections/final_resolution.py`:

- `resolve_completion_for_grading(db, game_id, player_id, as_of, *, allow_failed_refetch_fallback=True)`
  wraps the B02 as-of resolver (`final_completion_at`) and classifies:
  - `complete`, `complete_legacy` (explicit legacy completion),
  - `complete_failed_refetch_fallback` (a failed later re-fetch with an
    earlier still-valid verified result; `failedRefetchFallback` records the
    failed attempt state revision/change reason and the effective earlier
    verified state/final revision),
  - `absent_legacy` (no coverage table/row, or an unobserved future non-final
    placeholder: valid existing appearance evidence remains usable with
    `legacyAbsent=true` / `legacyCoverage=true`),
  - `pending_completion` (`verified_completion_not_yet_observed`),
    `pending_player_coverage` (`verified_final_missing_player_status`),
    `pending_other` (other explicit `blocksScoring` reasons),
  - `stale` (`verified_final_stale`), `incomplete`
    (`verified_final_incomplete`), `failed` (`verified_final_failed` when no
    earlier verified state exists), `not_final`
    (`verified_final_not_complete` for postponed/cancelled/scheduled/unknown),
    `unverified` (`verified_final_unverified`), `legacy_unverified`
    (`verified_final_legacy_unverified`).
  - Always preserves the underlying B02 fields (`checked`, `present`,
    `verifiedFinal`, `blocksScoring`, `reason`, `finalKnownFrom`,
    `finalSource`, `finalRevision`, `coverageStatus`, `playerCoverage`,
    `stateRevision`, `available*`, `legacy`, `knownAtCutoff`,
    `futureKnown`) and adds `surfaceRevision` (`stateRevision`,
    `coverageRevision`, `finalRevision`, `availabilityFrom`,
    `failedAttemptStateRevision`) so every consumer reports the exact resolver
    reason and revision.
- `completion_check_at(db, game_id, player_id, as_of, *)` — compact normalized
  consumer hook (`eligibleForGrading`, `blockKind`, `completionState`,
  `reason`, `blocksScoring`, `legacy*`, `finalKnownFrom/finalRevision`,
  `stateRevision`, `coverageStatus`, `playerCoverage`,
  `failedRefetchFallback`, `surfaceRevision`) for
  C04/C05/C10a/C13/C15/C16.
- `resolve_grading_evidence_at(db, *, game_ids=None, requested_game_id=None,
  resolved_game_id=None, player_id, as_of, scoring_weights=None,
  allow_failed_refetch_fallback=True, schedule_resolution=None,
  appearance_resolver=None)` resolves canonical requested/rescheduled game
  identity (`resolvedGameId` first, requested fallback), as-of appearance
  revision through `resolve_appearance_at` (A13a revision store, never later
  bytes), B02 completion selection, coverage/appearance consistency, shared
  A17a/A17b outcome/scoring classification and grade labels
  (`gradingAllowed`, `blockKind`, `reason`, `resultState`,
  `gradeAvailability`, `gradeStatus`, `scoringEvidenceStatus`,
  `authoritativeFpts`, `provisionalFpts`, `computedFpts`, `classification`,
  `evidence`, `appearance`, `mismatch`, `verifiedCompletion`,
  `surfaceRevision`). It is read-only and never writes appearance, coverage,
  schedule, grade or audit rows.
- Coverage/appearance consistency: blocks as `pending` with exact evidence
  (`coverage_appearance_revision_mismatch` when appearance `knownFrom` is
  later than verified completion `finalKnownFrom`;
  `coverage_appearance_status_mismatch` when coverage canonical status
  disagrees with appearance classification; `coverage_appearance_missing`
  when verified player coverage says available but no appearance revision is
  observable at cutoff); retry succeeds once reconciled.
- `resolve_appearance_at` now also tolerates legacy schemas lacking revision
  sidecar tables/`known_from` and exposes `rawBodySha256` (SHA-256 of the
  selected stored appearance body blob) alongside the semantic
  `bodySha256`/`revisionId`, preserving existing scorecard `result_hash`
  semantics and historical-correction identity.

### Scorecard, evaluation, threshold grid and retention integration

- `scorecard._resolve_revision_outcome` now resolves canonical game/player,
  as-of appearance revision and completion state through
  `final_resolution.resolve_grading_evidence_at` before any authoritative
  grade. Completion-blocked outcomes never grade (`pending`/unavailable) and
  carry exact `completion`, `verifiedCompletion`, `completionState`,
  `completionReason`, `completionStateRevision`, `finalRevision`,
  `legacyCompletion`, `failedRefetchFallback` and `mismatch` provenance.
- `update_scorecard(db, league, roster=None, *, now=None, as_of=None,
  game_resolver=None)` treats `as_of` (or the existing `now` seam) as the
  evidence cutoff and records true wall-clock execution time separately in
  record/audit `recorded_at` and returned `recordedAt`/
  `evaluationExecutedAt`; returns `evaluationCutoff`/`asOf`,
  `evaluationClock`, `historicalView`, `readOnly=False`,
  `completionBlocked`, `completionBlockedByReason`,
  `completionBlockedRevisions`, `pendingCompletion`,
  `pendingCompletionByReason`, `pendingCompletionRevisions`. Identical retry
  preserves history; prior grades invalidated by later mismatch/stale
  coverage are removed from current records and retained in the append-only
  `scorecard_grade_audit` (`removed_unknown_evidence` for pending/mismatch,
  new `invalidated_completion_evidence` / `unavailable_completion_evidence`
  for explicit stale/incomplete/failed/unverified coverage). Existing
  statuses/columns/tables are unchanged (no schema migration).
- `scorecard.scorecard(..., as_of=None)` and
  `evaluation.evaluate(..., as_of=None, ...)` default to actual evaluation
  time for current scoring, bind historical `as_of` to source state, and are
  read-only historical views (`readOnly=true`, `historicalView=true` when the
  cutoff precedes execution) reporting additive `evaluationCutoff`/`asOf`,
  `evaluationClock`, `evaluationExecutedAt`, completion-blocked totals/
  reasons/revisions and per-model/per-row completion provenance.
- Threshold grid reconstruction (`_grid_for`) resolves each historical
  appearance at the grid cutoff through the shared contract and excludes
  completion-blocked/stale/incomplete rows (no future final leak), while
  `preserve_grid_evidence` retains its explicit opt-in grid-evidence write
  behavior and scorecard/evaluation reads no longer write grid evidence.
- `retention.run_maintenance` classifies as-of final evidence through the
  shared contract (and passes true maintenance cutoff), protecting draws for
  completion-blocked/pending/mismatched revisions; maintenance regrades use
  the same cutoff.
- Reusable A13a `RevisionResolver` instances are threaded through
  scorecard scans/updates, grid reconstruction and retention so the shared
  completion contract does not reload the appearance store per row (restored
  baseline copy update completes in 1m33s under concurrent load instead of
  becoming quadratic).
- CLI/API: `evaluate`/`scorecard --as-of <ISO>`; HTTP
  `GET /api/v1/leagues/{leagueId}/evaluation?asOf=<ISO>` and
  `/scorecard?asOf=<ISO>`; `openapi.json`, `usage.md` and `README.md`
  document the additive contract and semantics.

### Changed files (baseline-relative patch scope, 9 files)

| File | SHA-256 (track) | Change |
| --- | --- | --- |
| `fantasy_projections/final_resolution.py` | `d191743774f70649d37b1b0d8b0739f4355b371e971a5c3f65510b03877c1728` | Shared `c09-final-completion-grading-1` helpers (`resolve_completion_for_grading`, `completion_check_at`, `resolve_grading_evidence_at`), state/mismatch/legacy/failed-refetch taxonomy, raw appearance hash/provenance, resolver reuse/legacy schema fallback |
| `fantasy_projections/scorecard.py` | `a7b5a4220b65b4ff3458421d4475e1127a9573321606341aba3ed811582d2a66` | Completion-gated `_resolve_revision_outcome`, evaluation clock/as-of plumbing, true execution time, completion report fields/audit statuses, as-of threshold grid gating and read-only reads, resolver reuse |
| `fantasy_projections/evaluation.py` | `ad08f0bde2a9d13341bc1744fcf1073f7b0d6407754966a7ca83b0c3f382625490` | Added `as_of` read-only historical cutoff, completion fields on evaluation rows/report/results, shared selection |
| `fantasy_projections/retention.py` | `c409ddad5151007b45b762f6aa3af84be6cddc9ac522979dcb847a641abca9b3` | As-of shared completion gating for draw protection / maintenance regrade, resolver reuse |
| `fantasy_projections/__main__.py` | `a3b1decd6339faa92e28f12f4b9efb609176a29bcced016123f1c8608cf8ebb4` | CLI `--as-of` for evaluate/scorecard |
| `fantasy_projections/openapi.json` | `6a8b7f0503e722055c40a8b32eac83b35e43e21ec0b821676605e9928e1abe23` | Additive `asOf` query parameters and completion-gating documentation |
| `fantasy_projections/test_c09_final_completion.py` | `c6193b374360b2cd51d6c843cd0f6c738212f10187eebe43c2e445d542ba8823` | 8 acceptance tests (audit repro/verified agreement, invalidation/retry/as-of, failed-refetch/stale/unknown, late/DNP/read-only/no-zero, rescheduled ID, legacy/multiple scoring/missing histogram, threshold grid/retention, CLI/API) |
| `README.md` | `ea028827630fe1dec9dcf9ca7284a26a56b71f4f1cb2d20231e866cb660da54c` | Documentation of shared completion contract and as-of semantics |
| `usage.md` | `b43617d16b39cde566f146714044bbfd892559cab4b4cdcf8acb0f9f386a6cbf` | API/scorecard/evaluation usage note for `asOf`/completion labels |

## 2. Defect reproduction (before) and fixed behavior (after)

### Before (baseline track, temporary DB)

Audit fixture: forecast `g1`/`p2` weights `{'pts':1.0}`; `p1` played and `p2`
unknown at Dec 2 10:00; partial archive success Dec 2 12:00 with `p1` row only
(season 2027, player/team-game-log partitions, empty team/closing); coherent
`p2` played (12 pts) saved Dec 3 10:00 without completion update. At Dec 3
12:00 `final_completion_at` blocked with
`verified_final_missing_player_status` (`verifiedFinal=true`,
`coverageStatus=incomplete`, `playerCoverage.available=false`,
`stateRevision=final_game_state:001d56f4cee4f71b`). Baseline consumers:

```json
{
  "completion": {"blocksScoring": true, "reason": "verified_final_missing_player_status",
                 "finalKnownFrom": "2026-12-02T12:00:00+00:00",
                 "stateRevision": "final_game_state:001d56f4cee4f71b"},
  "update": {"written": 1, "recordsUpdated": 1, "recordsInvalidated": 0},
  "scorecard": {"recordCount": 1, "pendingFinalsExcluded": 0, "metricsStatus": "available"},
  "evaluate": {"models": [{"playedGames": 1}], "pendingFinalsExcluded": 0},
  "scorecard_records": [["p2", 12.0]],
  "audit": [["current", null]]
}
```

### After (C09 track)

Same fixture at Dec 3 12:00:

```json
{
  "completionCheck": {"completionState": "pending_player_coverage",
      "blockKind": "pending", "reason": "verified_final_missing_player_status",
      "eligibleForGrading": false,
      "surfaceRevision": {"stateRevision": "final_game_state:001d56f4cee4f71b",
                          "finalRevision": "archive:2027:cd1691810ecb8c4b"}},
  "resolveP2": {"gradingAllowed": false,
      "resultState": "missing_final", "gradeAvailability": "pending_missing_final"},
  "resolveP1": {"gradingAllowed": true, "completionState": "complete",
      "authoritativeFpts": 10.0},
  "update": {"written": 0, "completionBlocked": 1,
      "completionBlockedByReason": {"verified_final_missing_player_status": 1},
      "pendingCompletion": 1,
      "evaluationCutoff": "2026-12-03T12:00:00+00:00",
      "recordedAt": "<true execution time>", "historicalView": true},
  "scorecard": {"recordCount": 0, "pendingFinalsExcluded": 1,
      "nonAppearancesExcluded": 0, "completionBlocked": 1,
      "completionBlockedByReason": {"verified_final_missing_player_status": 1},
      "gradeAvailabilityCounts": {"authoritative": 0, "pending_missing_final": 1},
      "readOnly": true, "historicalView": true},
  "evaluate": {"models": [], "pendingFinalsExcluded": 1,
      "completionBlockedByReason": {"verified_final_missing_player_status": 1},
      "readOnly": true, "historicalView": true},
  "savedGradeCount": 0, "gradeAudit": []
}
```

No saved grade, no retained earlier grade used as current, no fabricated DNP
or zero. After applying verified completion with both `p1`/`p2` rows at Dec 3
12:00 and evaluating at Dec 3 13:00: `update` writes 1 record; DB actual
`12.0`; result hash equals SHA-256 of selected appearance body; scorecard
`recordCount=1`, `playedGames=1`; evaluation `playedGames=1`; both consumers
agree exactly on CRPS/median MAE (`card2.model[0].crps ==
evaluated2.model[0].crps`, same median MAE). A subsequent `p2` correction
(25 pts, Dec 4 10:00) without completion update blocks pending with exact
`coverage_appearance_revision_mismatch` evidence, removes the current record
and retains `[("current", null, 12.0),
("removed_unknown_evidence", "coverage_appearance_revision_mismatch",
12.0)]` in append-only audit history; identical retry creates no duplicate
audit row; reconciled completion at Dec 3 12:00 regrades to `25.0`; an
earlier as-of Dec 3 13:00 read still returns the Dec 3 `12.0`/CRPS state
read-only.

## 3. Tests and verification

Pinned interpreter:
`/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python`;
threads env=2; scratch under `/tmp/opencode` (unique temp subdirs). All write
probes used temporary SQLite DBs or a private copy of the frozen baseline DB
(`/tmp/opencode/c09-restored.sqlite3`, deleted after verification).

- `py_compile` changed source/test files: `PY_COMPILE_OK`.
- Focused C09 acceptance suite:
  `PYTHONPATH=$PWD ... python -m unittest fantasy_projections.test_c09_final_completion -v`
  → **Ran 8 tests in 1.789s — OK** (`EXIT:0`). Covers audit repro/verified
  agreement, earlier grade + partial correction + identical retry + historical
  as-of read-only + reconciled completion, failed refetch fallback + explicit
  stale/unknown/failed-no-prior, late appearance cutoff + DNP correction +
  historical read-only + no fabricated zero, rescheduled game ID canonical
  completion, legacy absence + multiple scoring versions + missing histogram,
  threshold-grid completion gating + retention protection, CLI/API `--as-of`/
  `asOf`.
- Focused retention/readiness/ML-runner/threshold integration run:
  `PYTHONPATH=$PWD ... python -m unittest fantasy_projections.test_c09_final_completion
  fantasy_projections.test_projections.RetentionTest
  fantasy_projections.test_ml_replay_runner
  fantasy_projections.test_readiness.ReadinessReportTest.test_scorecard_expiry_correction_and_threshold_reconstruction
  fantasy_projections.test_thresholds.ThresholdScorecardRetentionTest`
  → **Ran 45 tests in 18.181s — OK** (`EXIT:0`).
- Targeted earlier consumer regression run (pre-performance-refactor but same
  contract):
  `python -m unittest fantasy_projections.test_grading_consumers
  fantasy_projections.test_final_coverage fantasy_projections.test_finalization_asof
  fantasy_projections.test_thresholds fantasy_projections.test_c09_final_completion
  fantasy_projections.test_projections.ScheduleAndGradingTest
  fantasy_projections.test_projections.RetentionTest
  fantasy_projections.test_projections.VersionedIdentityAndMatchingTest
  fantasy_projections.test_projections.LockInDecisionTest`
  → **Ran 147 tests in 37.638s — OK** (before resolver-reuse optimization;
  full suite below covers final code).
- Full suite (final code):
  ```sh
  FANTASY_PROJECTIONS_BASELINE_DB=<baseline DB> \
    OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
    PYTHONDONTWRITEBYTECODE=1 TMPDIR=/tmp/opencode/c09-tmp2 PYTHONPATH=$PWD \
    /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python \
    -m unittest $(ls fantasy_projections/test_*.py | sed 's#/#.#g; s#\.py$##')
  ```
  Result: **Ran 1167 tests in 427.591s — OK (skipped=5)** (`EXIT:0`;
  0 failures/errors). The 5 skips are pre-existing optional/retained-fixture
  skips in this tree. This final-code run includes `test_c09_final_completion`
  (8 tests) and all scorecard/evaluation/retention/Lock-In/history/ML
  consumer suites.
- **Restored baseline DB probe** (private copy `/tmp/opencode/c09-restored.sqlite3`,
  copied from frozen baseline DB, chmod write on copy only; no main/baseline
  writes):
  - `scorecard.update_scorecard(db, "1411448359499075584", now=utc())` first
    call: `written=0`, `pendingInputs=1002`, persisted `1029` inputs,
    `recordsUpdated=0`, `completionBlocked=0`, `evaluationClock=requested_now`,
    `historicalView=false`; second identical retry: `written=0`,
    `pendingInputs=1002`, `recordsUpdated=0`, `recordsUnchanged=0` (no
    duplicate inputs/grades). Before/after counts: appearances 42,546
    unchanged, scorecard_records 0→0, scorecard_grade_audit 0→0,
    scorecard_inputs 0→1,029; `PRAGMA integrity_check=ok`,
    `foreign_key_check=[]`.
  - Read-only `scorecard`/`evaluate` on the restored copy:
    `recordCount=0`, `pendingFinalsExcluded=598`,
    `pendingEvidenceExcluded=0`, `metricsStatus=available`,
    `readOnly=true`, `completionBlockedByReason={}`; SQLite WAL/pragmas
    untouched by reads; ordinary CLI `scorecard --league 1411448359499075584
    --as-of 2026-12-16T12:00:00+00:00` and `evaluate --league ... --as-of ...`
    exited 0 with `readOnly=true`, `historicalView=true`,
    `evaluationClock=requested_as_of`, `metricsStatus=available`,
    `recordCount=0`/`pendingFinalsExcluded=0` at that historical cutoff.
  - Full execution time of the Python update/read probe: `real 1m33.495s`
    under concurrent test load (after resolver reuse fix).
- **Baseline/main DB integrity:** baseline DB SHA-256 remains
  `0b3f8b7a8205bc03312904da81fcfafc675606450a8d447ca5ff39330f621987`; main
  DB remains
  `a5f342656247c9b13bef61624edf07a6d06453a551af69b5c4ab7b5f8128418e`
  (both unchanged).
- **Patch check:** `patch --dry-run -p1` against a baseline copy applied all
  9 files cleanly (`PATCH_DRYRUN_OK`).
- Environment note (same as B02): in the frozen read-only track copy,
  `implementation/fixtures/a06a_portable_replay_bundle` inherited read-only
  file modes causing the 6 pre-existing `test_ml_replay_runner` temp-copy
  write tests to fail with `PermissionError`; a permission-only
  `chmod -R u+w` on that track fixture tree (no content/hash change; main is
  755/644) was applied before the passing full-suite run.

## 4. Shared fixtures, manifest and consumer handoff

Shared files written only under unique C09 paths:

- `contract/c09-final-completion-grading-contract.json` (SHA-256
  `52969661c1c6e36cc093192c3acf6342cad724a6d620036760fe563b7371e2d2`, 10,730 bytes)
- `contract/c09-final-completion-grading-contract.md` (SHA-256
  `97b527c8aaada3b8143c77f81c6c7ac08997013ab990f1b8f54f56795e4af009`, 9,862 bytes)
- `fixtures/c09/README.md` (SHA-256
  `8782f6fbcb11fbe906f9d7fde6db35e807c7d53fec71c123c56b51933c03f96b`, 1,494 bytes)
- `fixtures/c09/c09_completion_grade_contract_fixture.json` (same contract
  copy; SHA-256
  `52969661c1c6e36cc093192c3acf6342cad724a6d620036760fe563b7371e2d2`, 10,730 bytes)
- `fixtures/c09/c09_audit_repro_and_timeline_fixture.json` (SHA-256
  `860577210f0a70222b114e5aa1090f4207b9dd542d08edde4317b2d341a74e8e`, 186,884 bytes)
  — exact before/after audit reproduction, verified completion agreement and
  mismatch/invalidation timeline.
- `fixtures/c09/c09_edge_cases_fixture.json` (SHA-256
  `8ccefb18fbac9966bdeb09c1ca8249981ab28f023f3cffd33267bc15a3abad5f`, 31,204 bytes)
  — legacy absence, failed-refetch fallback, explicit stale, unknown/
  incomplete coverage, rescheduled canonical identity.
- `fixtures/c09/c09_c05_asof_handshake.json` (SHA-256
  `fed8ef275ea6d42c0083204faa8f17b7af5ac51e0ccf13f30c56a65b85e10903`, 5,403 bytes)
  — C05/C04 time & completion handshake, ownership boundaries and checklist.
- `fixtures/c09/c09_fixture_probe.py` (SHA-256
  `5e1102d58a1837b8368e5035d8f702f69ce0a7e3f3752d523d639af5476fff32`, 33,726 bytes)
  — synthetic fixture generator (writes only unique C09 shared contract/
  fixture paths from temp DBs).
- `manifest/c09-final-completion-grading-manifest-20261224-020722.json`
  (SHA-256
  `9a64104748c2b5d7382285f16af4cc739f604bce5a9d33a2263a26cc35310770`, 2,882 bytes;
  `.sha256` companion 125 bytes). Lists each shared file size/hash, baseline
  identity, synthetic classification and consumer notes.

**Consumer handoff:**
- **C04** consumes `resolve_grading_evidence_at`/`completion_check_at` for
  weekly event final/grade eligibility; blocked/stale/mismatch outcomes are
  excluded from authoritative regular comparisons while verified DNP remains
  separately known.
- **C05** shares the two-time contract (`asOf` evidence cutoff vs true
  execution `recordedAt`/`evaluationExecutedAt`, read-only historical view
  default) and `completion_check_at`; C05 owns `lock_in.py` and result
  ordering/dedup and should use the helper for explicit stale/disputed/
  mismatch distinction beyond raw `blocksScoring=false`. Handshake:
  `fixtures/c09/c09_c05_asof_handshake.json`.
- **C10a** uses `completion_check_at`/`completion_check` hook and
  `resolve_grading_evidence_at` for label pending/completion eligibility;
  authoritative labels require `eligibleForGrading` plus verified
  played/scoring evidence; completion-blocked labels remain pending and are
  never backdated.
- **C13/C15a/C15b/C16a/b/c** consume the same resolved completion/grade label
  contract for fit-case eligibility, participation vs score availability and
  replay scoring/cohorts; pending/unknown/missing remain null minutes/FPTS,
  never DNP/zero.

## 5. Limitations, blockers and evidence status

- **Real completion evidence absent:** main has 0 `final_game_coverage` /
  `final_player_coverage` rows and no genuine archive/official final refresh
  was performed; all C09 completion behavior is synthetic/fixture-proven.
  Actual main update/read smoke shows 598 pending finals and 0 saved grades,
  matching readiness blockers. Real predictive evidence and release gates
  remain outstanding; no candidate activated.
- **Cross-owner integration:** `lock_in.py` (C05), calibration/ML label
  ingestion (C10a/C16/C25) are owned by other assignments; C09 publishes the
  canonical contract/helpers and records handoff rather than duplicating
  source selection or editing those files.
- **Performance/scale:** `scorecard.update_scorecard` still resolves threshold
  grids across all historical appearances (42.5k on restored copy) and takes
  ~1.5 minutes under load; reusable A13a resolver reuse avoids quadratic
  reloading and preserves read-only semantics.
- **Defects/constraints preserved:** strict Lock-In `FPTS > scoreToBeat`,
  official Doubtful/Out zero, Sleeper bonuses, refresh-on-request, pruning off
  by default, raw PBP temp-only, no auto-fit and inactive experimental
  candidates remain unchanged. No main/baseline/plan edit; no synthetic rows
  in main DB.
- **Cleanup:** temporary probes, restored DB copy, logs and scratch temp dirs
  under `/tmp/opencode/c09-*` were removed after verification; track changes,
  tests, report/patch and shared contract/fixtures/manifest retained for
  integration.
