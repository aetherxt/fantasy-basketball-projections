# Goal Corrective B02 — Version official final completeness and historical reads

- **Assignment:** B02 — Version official final completeness and historical reads. Original A14a/A15/A17/A18b; audit finding B02.
- **Brief:** `plan/corrective-followup/b02-final-completion-history.md`; audit `implementation/audit-corrective-goal-20261223-031327.md`.
- **Track (writable source/tests/docs):** `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-b02-20261223-041941`
- **Baseline (read-only):** `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-b-20261223-041941` (`runStamp=20261223-041941`, `baselineDbSha256=f98529d907c76bb13e90ce779d888662f7f18790eb7927477d831fdbcaeefff7`).
- **Shared handoff root:** `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-goal-corrective-b-shared-20261223-041941`
- **Status:** Implemented and verified in the isolated track against synthetic temp DB fixtures and a byte copy of the frozen baseline DB. No main/baseline/plan edit, no real-data refresh, no synthetic records in real evidence gates, no model activation or default/scoring change. Real main DB still has 0 final-coverage rows (source data remains absent; synthetic fixture behavior only).
- **Focused patch:** `implementation/goal-corrective-b02-patch-20261223-082822.diff` (`3865` lines, `197376` bytes, SHA-256 `1178e37207c4e715a2b5427e82e963d5c9a6aec0b72cd110e8c1a71f13f1b4a8`), baseline-relative, 8 files; `patch --dry-run -p1` against the frozen baseline copy applied all 8 files cleanly.

## 1. Scope and implementation

### New durable schema/migration (v2)

`fantasy_projections/final_coverage.py`:

- Contract `b02-final-coverage-history-2`, schema version `2`, migration name
  `b02_final_coverage_history` (legacy v1 `a14a_final_coverage` row preserved).
- New tables:
  - `final_game_coverage_revisions` — per-game state intervals
    `[available_from, available_until)` with deterministic `state_revision`,
    material `state_digest`, `player_manifest_digest`,
    `change_reason`/`change_details`, completeness/coverage fields, final
    source/revision/payload hash, observed source ID/digest and explicit
    `legacy`/`availability_known`/`availability_basis` flags.
  - `final_player_coverage_revisions` — per-player state intervals with
    deterministic `state_revision`, `state_digest`, `row_manifest_hash`,
    status/result/DNP/box/optional-evidence completeness, source provenance and
    legacy availability flags.
  - `final_coverage_conflicts` — durable rejection audit for same-timestamp and
    out-of-order coverage states.
- Existing current tables (`final_game_coverage`, `final_player_coverage`,
  `final_source_observations`, `final_retry_backlog`) keep their shapes and
  APIs. Existing v1 rows are backfilled once; migration is idempotent and
  repeated migration never duplicates states. Legacy rows carry `legacy=1`
  and either declared legacy basis (`legacy_declared_final_known_from` /
  `legacy_declared_final_observed_at`) or explicit
  `availability_known=0` / `availability_basis=legacy_unknown` when no
  timestamp exists.
- Separate first verified availability from freshness/attempt bookkeeping:
  `final_known_from`/`available_from`/observation `known_from` are preserved
  for an identical verified final + player manifest; only
  `final_observed_at`, `last_success_at`, `last_attempt_at`, `attempts`,
  observation `observed_at`/`attempts` update.
- Material corrections append a new game revision and changed per-player
  revisions with half-open intervals, observed source revision/digest and
  changed-field reason; stale, incomplete, failed, corrected-DNP and older
  complete states remain preserved. Re-verifying the same verified state after
  a stale/failed interval appends a new interval but restores the original
  first `final_known_from` (tracked in `change_details`). Identical player
  states keep their original open interval during a player-only correction.
- Writers updated: `apply_official_final` (official box ingestion),
  `record_archive_success` (archive success/retry/correction),
  `sync_schedule_coverage` (schedule resync, canceled/postponed/rescheduled/
  scheduled/in_progress/unknown/stale), `mark_stale`, and
  `record_game_failure` (failed/stale attempt states). Same-timestamp differing
  verified state raises `FinalCoverageError(code='final_coverage_same_timestamp_conflict')`
  and records `final_coverage_conflicts` without overwriting the prior
  interval/current row; out-of-order differing state raises
  `final_coverage_out_of_order_observation`.
- As-of resolver shared contract:
  `final_coverage.FinalCoverageResolver(db)` with `resolve_game`,
  `resolve_player`, `resolve_players`, `resolve`; wrappers `resolve_at`,
  `resolve_game_coverage_at`, `resolve_player_coverage_at`,
  `coverage_history`. Selects only state known by `as_of`, never substitutes a
  later completion for an earlier pending observation, blocks when verified
  completion timestamp is not yet observed or a required player status is
  unavailable, hides future interval closure (`availabilityUntil=null`) in
  as-of output while retaining raw intervals in `coverage_history`, and falls
  back conservatively to current rows for minimal/legacy schemas.
- Resolver version `b02-final-resolution-2`; `final_resolution.final_completion_at`
  delegates to the shared resolver and maps legacy keys plus additive
  provenance (`stateRevision`, `coverageRevision`, `finalObservedAt`,
  `availabilityFrom`, `availabilityKnown`, `availabilityBasis`, `legacy`,
  `knownAtCutoff`, `futureKnown`, `playerCoverage`). `verifiedCompletion`
  exposes that provenance for Lock-In/replay/B05/B07.
- Historical grade path uses as-of completion (`lock_in.resolve_game_final` /
  `form_replay.replay_resolve_game_final` via `final_resolution.resolve_final_game`);
  official-final row provenance (`statusSource`/`boxSource`) is preferred over
  the revision-store writer label when classifying appearance evidence so
  `_payload()` official-final rows grade correctly.
- History/threshold/player-window consumers:
  `history_window._final_coverage_lookup` uses the shared resolver;
  `history_window.resolve_history_window` gates appearance and team-game
  entries as-of (completion pending, unavailable player, partial player
  coverage or coverage/status conflict -> `missing_outcome` with null
  minutes/FPTS, never zero; stale gap; canceled/postponed/scheduled/in-progress/
  unknown coverage excludes team games when verified schedule context is
  absent), adds `finalCoverage`/`playerFinalCoverage` to entries and a
  `finalCoverage` summary to window/source. `thresholds.history_statistics`
  accepts `db=` and passes it into the resolver; `model.history` exposes the
  additive coverage fields; `service.player_history` uses the same path.
- Scorecard continues to regrade from verified current appearances/revision
  store; verified identical re-fetch leaves scorecard record/audit unchanged
  and a verified DNP correction removes the record/audits nonappearance (no
  fabricated zero).

### Changed files (baseline-relative patch scope, 8 files)

| File | SHA-256 (track) | Change |
| --- | --- | --- |
| `fantasy_projections/final_coverage.py` | `d28a12b1c2120351775de469c53c77020834acc62563d9c419612deb29ffcc52` | Schema v2/migration/legacy backfill, interval state-writer and conflict handling, archive/schedule/stale/failure writer updates, shared as-of resolver and history/audit helpers |
| `fantasy_projections/final_resolution.py` | `febcd104550b51faf51d425958892c7016be85797292725d42763fd08f960939` | `final_completion_at` delegates to as-of resolver; additive provenance in `verifiedCompletion`; row provenance source precedence; resolver version/semantics |
| `fantasy_projections/history_window.py` | `42c4f1ec5db489723d58a55f7751818159fb96336a338c396dd74d92d334d1b4` | As-of `_final_coverage_lookup`, coverage gating for appearance/team windows, coverage public/source metadata |
| `fantasy_projections/thresholds.py` | `6d4a7ed67b12454fdf5cac267993c6c90ba70bd0fa0ce436257f74f1e13876d5` | Optional `db` pass-through for direct threshold history as-of lookup |
| `fantasy_projections/model.py` | `c036293766c5e18b41206f6ec31061be2bd827d2f059f237a92a1e287986e596` | Propagate entry final-coverage fields and top-level finalCoverage summary in history output |
| `fantasy_projections/test_final_coverage.py` | `e88928e03a29ce834ecf80f6f87d56a57b7acb28bb6073ddfa52d3d009b513cf` | 8 new B02 acceptance tests (timeline/refetch/correction, player-only, partial coverage, schedule/stale/canceled, archive retry, same-timestamp conflict, repeat legacy migration, scorecard stability) |
| `fantasy_projections/test_finalization_asof.py` | `cffbdf49cb136748cb90a579b1e46befb960443da6ae73808f7723189e4c0126` | Lock-In/replay historical completion stability, pre-Dec2 pending, Dec3 vs Dec6 DNP correction |
| `fantasy_projections/test_history_window.py` | `37fb00f318512b449cd472cb03e201ee7281450226df9777b678f354f37c53d2` | Ten-team-game history stability/refetch/correction, threshold direct DB lookup, coverage metadata/no-zero assertions |

## 2. Defect reproduction (before) and fixed behavior (after)

### Before (baseline track, temporary DB)

Using `test_final_coverage._schedule_game()`/`_payload()` with seeded `p1`
appearance known `2026-12-02T10:00:00+00:00`, `apply Dec 2 12:00`, read Dec 3:

```json
{"dec2Apply": "ok", "finalKnownFrom": "2026-12-02T12:00:00+00:00",
 "finalRevision": "nba_final_box:578653bb6134eb41",
 "dec3Before": {"blocksScoring": false, "finalKnownFrom": "2026-12-02T12:00:00+00:00"}}
```

After identical Dec 4 re-fetch (same payload/revision), baseline output was:

```json
{"dec4Refetch": {"status": "ok", "rechecked": 1, "corrections": 0,
                 "finalKnownFrom": "2026-12-04T12:00:00+00:00",
                 "finalRevision": "nba_final_box:578653bb6134eb41"},
 "dec3After": {"blocksScoring": true,
               "reason": "verified_completion_not_yet_observed",
               "finalKnownFrom": "2026-12-04T12:00:00+00:00"}}
```

This reproduces the audit finding exactly: the no-op re-fetch invalidates the
Dec 3 completion/pending state.

### After (B02 track)

Same fixture after B02 (`fixtures/b02/b02_completion_timeline_fixture.json`
contains full generated state):

- Dec 2 apply: one game revision and per-player revisions at
  `2026-12-02T12:00:00+00:00` (`legacy=0`, `availability_known=1`,
  `change_reason=official_final`, source/revision/payload hash observed).
- Pre-Dec 2 cutoff (`2026-12-01T12:00:00+00:00`): completion blocks with
  `verified_completion_not_yet_observed`; Lock-In/form replay remain pending;
  no future bytes/completion leak.
- Dec 3 cutoff: `blocksScoring=false`, `finalKnownFrom=2026-12-02T12:00:00+00:00`;
  Lock-In/replay grade played 10 FPTS beating 9 (strict `>`), snapshot/grade
  payload stable.
- Dec 4 identical re-fetch: still one game/player revision, open interval,
  `final_known_from=2026-12-02T12:00:00+00:00`,
  `final_revision=nba_final_box:578653bb6134eb41`; freshness/attempts updated
  (`final_observed_at`/`last_success_at=Dec 4`, attempts 2; observation
  `known_from=Dec 2`, `observed_at=Dec 4`, attempts 2). Dec 3 completion still
  unblocked with the same `finalKnownFrom` and `stateRevision`; Lock-In/replay
  Dec 3 payload unchanged.
- Dec 5 real played→DNP correction (p2 DNP→played): correction count 1; new
  game interval `[2026-12-05, ∞)` after closing `[2026-12-02, 2026-12-05)`;
  p1/p2 player intervals each two states (`p1 played→dnp`, `p2 dnp→played`);
  `change_reason` includes `material_correction`, `change_details.changedFields`
  includes `playerManifest`, observed source revision/payload hash recorded.
  Dec 3 cutoff still resolves Dec 2 played evidence (10 FPTS); Dec 6 resolves
  Dec 5 DNP (`status=dnp`, `resultState=verified_dnp`, `realizedFpts=null`,
  `beat=null`; Lock-In excluded `non_appearance`, replay excluded; never zero).
- Player-only correction test: changing only p2 DNP→played appends one game
  revision and one p2 revision; p1 retains its original Dec 2 open revision
  (`state_revision` unchanged).
- Partial player coverage: archive game verified final with p2 unknown status
  yields `p1` available / `p2` missing; p1 completion unblocked, p2 blocked
  `verified_final_missing_player_status`; history p2 entry downgraded to
  `missing_outcome` with null minutes/FPTS and `PLAYER_COVERAGE_UNAVAILABLE`
  gap while p1 remains played 2 FPTS.
- Canceled/postponed/rescheduled/unknown/stale states: revisions retain each
  state with half-open intervals; resolver returns the applicable state at
  Dec 2/Dec 3/Dec 4/Dec 6; history excludes canceled/postponed/scheduled/
  unknown completed-window candidates when no verified schedule context exists;
  stale games remain in history and `mark_stale` preserves the older complete
  state while a re-fetch restores the original first `final_known_from`.
- Same-timestamp conflict: differing corrected payload at Dec 2 12 raises
  `FinalCoverageError` code `final_coverage_same_timestamp_conflict`, writes a
  `final_coverage_conflicts` row, preserves the single prior revision and
  current `final_revision`/`final_known_from`; identical payload at that instant
  remains idempotent.
- Archive identical retry: service archive import Dec 2 then Dec 4 keeps
  `final_known_from=Dec 2`, original `final_revision`, one game revision and
  per-player revisions; archive observation `known_from=Dec 2` with
  `observed_at=Dec 4`, attempts 2. A real changed archive row appends a new
  interval/revision while preserving the old one.
- Legacy migration: v1 rows `g_known` (final_known_from Dec 2) and `g_unknown`
  (verified final, no timestamp) backfill once with `legacy=1`; known uses
  `legacy_declared_final_known_from`, unknown uses `availability_known=0` /
  `legacy_unknown`; current rows unchanged; resolver blocks before declared
  time and unknown timestamp; repeated migration returns `applied=false` with
  identical counts. A byte copy of the frozen baseline DB migrated with
  `PRAGMA quick_check=ok`, `foreign_key_check=[]`, 42,546 appearances / 70,010
  appearance revisions preserved, v1 row preserved, v2 applied, second
  migration `applied=false`.
- Scorecard: Dec 2 grade record/audit written once, identical Dec 4 re-fetch
  leaves record/audit counts unchanged (1), Dec 5 DNP correction removes the
  record and audits `removed_nonappearance` / `VERIFIED_NONAPPEARANCE`; no
  fabricated zero actual.
- Ten-team-game history: Dec 3 read selects 10 games (9 played + 1
  missing_final, null minutes/FPTS for missing), threshold/team summary
  denominator consistent; identical Dec 4 re-fetch leaves the Dec 3 full
  response byte-identical; Dec 5 DNP correction changes Dec 6 to 8 played +
  1 verified_dnp + 1 missing_final (still no zero for DNP/missing) while Dec 3
  remains byte-identical; g1 `finalCoverage.finalKnownFrom` is Dec 2 at Dec 3
  cutoff and Dec 5 at Dec 6 cutoff with different `stateRevision`; history
  lookup before Dec 2 returns `{}`.

## 3. Tests and verification

Pinned interpreter: `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python`; threads env=2; `TMPDIR=/tmp/opencode`.

- **Targeted B02/consumer suite**:
  ```sh
  python -m unittest fantasy_projections.test_final_coverage \
    fantasy_projections.test_finalization_asof fantasy_projections.test_history_window \
    fantasy_projections.test_thresholds fantasy_projections.test_grading_consumers \
    fantasy_projections.test_import_integrity
  ```
  Result: **Ran 95 tests in 76.423s — OK (skipped=1)** (`EXIT:0`); 1 skipped is the pre-existing optional legacy fixture skip in this tree.
- **Focused B02 module runs**: `test_final_coverage` 25 tests OK; `test_finalization_asof` 12 tests OK; `test_history_window.FinalCoverageHistoryWindowTest` OK; full `test_history_window` included in the 95-test run.
- **Full suite in the track**:
  ```sh
  FANTASY_PROJECTIONS_BASELINE_DB=<baseline DB> \
    OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
    TMPDIR=/tmp/opencode python -m unittest $(ls fantasy_projections/test_*.py | sed 's#/#.#g; s#\\.py$##')
  ```
  Result: **Ran 1075 tests in 293.634s — OK (skipped=5)** (`EXIT:0`; 0 failures/errors). The 5 skips are pre-existing optional/retained-fixture skips in this tree.
  Environment note: in the frozen read-only track copy, `implementation/fixtures/a06a_portable_replay_bundle` inherits read-only mode (`555/444`) from baseline packaging, causing the 6 pre-existing `test_ml_replay_runner` temp-copy write tests to fail with `PermissionError` on the first full run; the identical failure reproduces on the untouched baseline track. After a permission-only `chmod -R u+w` on that track fixture tree (no content/hash change; main has 755/644), the full suite above passed; `test_ml_replay_runner` independently ran 11 tests OK.
- `py_compile`: passed for all 8 changed source/test files (`PY_COMPILE_OK`).
- **Baseline/main DB integrity:** baseline DB SHA-256 remains `f98529d907c76bb13e90ce779d888662f7f18790eb7927477d831fdbcaeefff7`; main DB SHA-256 remains `cf735fab082458ae36fab7c4fb4e422d3219eb929bae6722f10d113312b62d31` (both match `BASELINE.json`). No baseline/main DB writes; all write probes used `/tmp/opencode` copies/temp DBs.
- **Patch check:** `patch --dry-run -p1` against the frozen baseline copy applied all 8 files cleanly; patch hash/size as listed above.

## 4. Shared fixtures/manifest handoff

Shared files written only under `fixtures/b02/` and `manifest/b02-*`:

- `fixtures/b02/README.md` — contract/consumer/integration notes.
- `fixtures/b02/b02_completion_history_contract.json` — schema/migration/resolver/consumer/B07/B05 contract.
- `fixtures/b02/b02_completion_timeline_fixture.json` — generated Dec 2/Dec 3/Dec 4/Dec 5/Dec 6 state/revision/completion/history outputs + grade expectations.
- `fixtures/b02/b02_legacy_migration_fixture.json` — legacy rows, backfill flags/bases, resolver expectations, repeat counts.
- `fixtures/b02/b02_edge_cases_fixture.json` — partial player coverage, canceled/postponed/rescheduled/unknown/stale, same-timestamp conflict, archive retry.
- `manifest/b02-final-completion-history-manifest-20261223-082740.json` (+ `.sha256`), SHA-256 `e60a5e4ec325464cb2142894395608608a1b2335a8b04062607137fc0c628419`, lists each file size/hash and B01/B05/B07 integration notes.

B07 handoff: consume `final_resolution.final_completion_at` /
`final_coverage.resolve_at` unchanged. Identity fields include
`stateRevision`/`coverageRevision`, `finalKnownFrom`, `finalSource`,
`finalRevision`, `availabilityFrom`/`availabilityKnown`/`availabilityBasis`,
`legacy`, `verifiedFinal`, `blocksScoring`, `playerCoverage`; as-of output
returns `availabilityUntil=null` so later interval closures do not change
earlier grade identity (raw closure audited by `coverage_history`).
B05 handoff: `verifiedCompletion` in grading exports carries the same
completion state revision/availability/source/verifiedFinal provenance;
verified DNP remains null-FPTS excluded, never fabricated zero.

## 5. Integration notes and blockers

- **B01 dependency:** B01 owns observation-time appearance/team reconciliation
  and `reconcile_row` / `apply_official_final` predecessor-provenance hooks in
  `final_coverage.py` (published in shared B01 contract). B02 owns final
  coverage schema v2, revision writers/resolver and history consumers; the
  coordinator must apply B01 then reconcile B02's `final_coverage.py` diff
  hunks rather than overwrite B01's provenance arguments/calls. All B02 tests
  run against the common baseline; no B01 code was copied into this track.
- **B08:** B02 does not modify `service.py`; B08 live injury/report disposition
  changes remain independent.
- **B09:** pre-existing `a06a_portable_replay_bundle` read-only permission issue
  in frozen track copies is environmental; B09 owns portable fixture cleanup.
- **Data limitation:** main DB still has zero final-game/player coverage rows
  and no real archive/official final refresh was run; all B02 behavior above is
  synthetic/fixture-proven only. No real predictive evidence, release gate or
  activation claim is made. Defaults/scoring/strict Lock-In/Doubtful-Out
  zero/bonuses/refresh-on-request/pruning off/raw-PBP temporary-only remain
  unchanged.
- **Cleanup:** temporary probe scripts, temp DB copies and logs under
  `/tmp/opencode/b02-*` removed after verification; shared fixtures/manifest,
  track source/tests and this report/patch retained for integration; no
  obsolete duplicate track/database copied into main.
