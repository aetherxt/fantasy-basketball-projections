# A13a — Appearance/team revisions and publication identity (durable handoff report)

- **Assignment:** A13a — Appearance/team revisions and publication identity ([plan entry](../plan/corrective-audit/durable-source-revisions.md#subagent-assignments); path `plan/corrective-audit/durable-source-revisions.md`)
- **Status:** Complete — implementation, migration, tests, report and unified patch delivered.
- **Completed at (UTC):** 2026-12-21T10:34:04Z (`20261221T103404Z`)
- **Track root:** `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-a13a-20261221-022627`
- **Unified source patch:** `implementation/goal-corrective-a13a-patch-20261221T102318Z.diff`
- **Contract version:** `a13a-revision-store-1` (`revision_store.CONTRACT_VERSION`)

All verification was performed on temporary restored database copies under `/tmp/opencode/a13a-*`; main, baseline, the shared contract directory, plan files and other tracks were not written. No production model/scoring default changed, no experimental candidate was activated, pruning remains **off by default**, refresh remains **on request**, and raw play-by-play was not copied or retained. The shared contract directory (`fantasy-projections-goal-corrective-shared-20261221-022627`) was empty at implementation time, so this track defines its contract in `revision_store.py` and documents the handoff below.

---

## 1. Scope delivered

1. **Durable appearance/team revision storage** (`fantasy_projections/revision_store.py`, new 2,197-line module):
   - Existing `appearances`, `appearance_revisions`, `appearance_coverage`, `team_games`, `team_game_availability`, `team_game_revisions`, `snapshots` and `form_states` tables remain the source of truth for bodies/intervals and keep their physical schemas (no `ALTER`; raw positional `INSERT OR REPLACE` test fixtures remain valid).
   - New sidecar tables store per-version metadata/semantic digest/revision identity/source/verified/legacy/backdated flags, conflict/rejection/expiry audit, team-game coverage, migration ledger and publication identity/conflicts.
   - Idempotent migration version 1 (`a13a_revision_store_v1`) is called from `service.connect()` after existing schema migrations. It canonicalizes keys and resolves collisions, backfills metadata/coverage/publication identity, preserves legacy blank semantics and all existing rows/snapshot keys, and no-ops on the second open.
2. **Canonical UTC known-from/availability semantics**:
   - All writer inputs and lookup comparisons normalize explicit timestamps to UTC (including `Z` and offset spellings that denote the same instant).
   - Blank legacy `known_from=''` is represented as `legacyBlank=True`, canonical key `''`, and sorts as the earliest/unbounded vintage.
   - Dates only enter through existing date-only readers with their documented inclusive meaning; writer timestamps require explicit timezone information.
3. **Writer rules for appearance and team-game observations**:
   - Forward correction closes the prior current row into `appearance_revisions`/`team_game_revisions` with interval `[old_start, new_start)` and replaces the current row.
   - Exact duplicate observations (including UTC-equivalent spellings at the same instant) are idempotent no-ops with no new rows.
   - Differing bodies at the same known-from instant are rejected explicitly (`RevisionConflictError`, a `ValueError` subclass) with a persisted `source_revision_conflicts` row retaining existing/incoming bodies, digests, sources, resolution and detail; existing evidence is never overwritten.
   - Unverified backdated observations are rejected explicitly (`BackdatedRevisionError`, a `ValueError` subclass) with a persisted `source_revision_rejections` row; no historical fact is silently created.
   - Verified backdated observations (`verified_backdated=True` or an explicit verified source) split the predecessor interval, insert the historical version `[incoming, successor_start)`, and leave the newer current row untouched; earlier versions survive later imports.
   - Batch validation/deduping completes before any revision-table mutation; identical duplicate items in one batch are deduped and counted in `unchanged`/`duplicates`; differing bodies for one key in a batch reject the entire batch atomically with audit evidence.
   - `_save_appearances` and `_save_team_games` in `service.py` delegate to the shared writer.
4. **Archive/import atomicity**:
   - `_import_archive` wraps each season's appearance/team/closing writes in a `SAVEPOINT`, rolls back partial writes on error, and re-records conflict/rejection audit rows after rollback using the mounted exception bodies/source metadata (`revision_store.record_exception_audit`).
   - Inside a refresh build the connection is a commit-suppressing proxy, so archive audit rows participate in the outer refresh build savepoint.
5. **Shared as-of resolver and readers**:
   - `RevisionResolver`, `resolve_at`, `revision_history`, `appearance_rows_at`, `appearance_coverage_at`, `coverage_report`, `publication_identity_rows`, `publication_conflicts`, `resolve_at`, `expired_history`.
   - Resolver statuses: `available`, `future_unknown`, `expired`, `missing`; returns `firstKnownFrom`, `revisionId`, `bodySha256`, `source`, `verified`, `legacyBlank`, `backdated`, `current`, interval bounds (`fromInclusive`/`untilExclusive`), expired-history audit and explicit reasons.
   - `appearance_coverage_at` returns `strictPointInTime`, `expiredCount`, `missingEvidence` and `firstKnownIndicators`.
   - `service._known_player_rows`, `service._history_role_priors`, `service.player_history` (`appearanceCoverage`), `scorecard._appearance_evidence_at_cutoff`/`_grid_for` and `replay_origin.EvidenceIndex` use the same revision/interval rules; readers tolerate raw inserts that lack sidecar metadata by synthesizing deterministic legacy metadata.
6. **Retention and expired-evidence handling**:
   - Removed the unconditional `scorecard.prune_appearance_revisions(db)` call from `service._apply_refresh_retention`. Normal refresh now retains all compact appearance/team revision rows regardless of the rolling 24-snapshot window or scorecard draw pruning being off.
   - The 24-snapshot window, scorecard evidence protections, snapshot pruning and raw draw pruning remain unchanged.
   - Historical appearance-revision expiry remains available only through the explicitly documented opt-in `scorecard.prune_appearance_revisions`; it calls `preserve_grid_evidence`, records every deleted version in `source_revision_expirations` (with digest/source/reason) via `revision_store.record_expired_revisions`, deletes matching sidecar metadata, and returns the deleted count. Unfrozen grids with unavailable evidence remain protected.
   - `scorecard` reports `incompleteHistory`/`missingEvidence`; `replay_origin` records expired provenance and sets `strictPointInTime=false` with approximation codes `APPEARANCE_HISTORICAL_REVISION_EXPIRED` / `TEAM_HISTORICAL_REVISION_EXPIRED` when required versions expired.
7. **Publication identity and atomic refresh**:
   - `service.snapshot(as_of=...)` parses stored `issued` timestamps into UTC instants in Python and selects the latest instant `<= asOf`, so equivalent offset spellings/legacy keys compare correctly.
   - Snapshot writes are immutable `INSERT` (no `INSERT OR REPLACE`); form-state writes moved out of the build into publication using `INSERT OR IGNORE` keyed by the effective issued timestamp.
   - `publication_identity` records the immutable digest and canonical instant for each `(league, roster, issued)` identity; identical retries are idempotent and differing payloads at the same canonical instant raise `PublicationConflictError` in direct helper use.
   - `_refresh` wraps `_refresh_build` in a commit-suppressed `SAVEPOINT` (`DeferredCommitConnection`). If a snapshot already exists at the candidate issue instant:
     - identical rebuilt payload → discard build side effects, return existing snapshot without rewriting any row or input;
     - differing payload → roll back build, record a `publication_conflicts` row, allocate a fresh free microsecond issue identity (`max(candidate, latest existing) + 1µs`, looping over occupied instants), rebuild, and publish.
   - `_refresh_build` no longer self-supersedes a forecast when the previous forecast ID equals the newly generated ID, so an exact same-second retry rebuilds deterministically and is recognized as identical.
   - Versioned `artifact:` keys in `replay_origin.artifact_key` retain fractional seconds when present (`%Y%m%dT%H%M%S.%fZ`), preventing same-second publications from colliding/overwriting immutable versioned inputs; legacy whole-second keys are unchanged for existing artifacts. Unversioned legacy cache keys remain mutable latest pointers.
   - Publication (`snapshots`, `form_states`, identity, `update_scorecard`, `_apply_refresh_retention`) and the build share one savepoint/transaction: a failure rolls back the candidate snapshot, form states, revisions, inputs and scorecard side effects while preserving prior snapshots, forecast IDs, decisions and supersedes links; explicit conflict/rejection audit rows are preserved. Refresh is serialized by the existing `.refresh.lock` advisory lock.
   - Old snapshot keys, snapshot rows, forecast IDs, supersedes links, scoring/model versions and league/roster scope are preserved by migration and subsequent publications.

---

## 2. Baseline and read-only verification

| Item | Value |
| --- | --- |
| Baseline root | `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-20261221-022627` |
| Baseline DB | `.../fantasy-projections-baseline-goal-corrective-20261221-022627/data/player-projections.sqlite3` |
| Baseline DB size / SHA-256 | `77,225,984` bytes / `28b9d07a1a2c5fe6a1c858c5ba2374b116fd650cbea5a48286b108bc3926a1c7` |
| Baseline DB integrity / pages | `PRAGMA integrity_check = ok`; `18,854` pages of `4,096` bytes |
| Baseline rows | `appearances` 42,546; `appearance_revisions` 70,010; `appearance_coverage` 42,546; `team_games` 3,224; `team_game_availability` 0; `team_game_revisions` 0; `snapshots` 10; `form_states` 579 |
| Track `data` symlink | `data -> .../fantasy-projections-baseline-goal-corrective-20261221-022627/data` (read-only target) |
| Track DB read-only recheck | SHA-256 unchanged at `28b9d07a1a2c5fe6a1c858c5ba2374b116fd650cbea5a48286b108bc3926a1c7` at end of work |
| Baseline writes | None; no baseline file has mtime later than the 2026-12-21 10:27 local freeze; baseline `plan/`, `README.md`, `usage.md`, `requirements.txt` unchanged |
| Source diff scope | Six files under `fantasy_projections/` (table below); no A02a/A14c/A13b feature modules edited |

All DB migrations, refresh tests and production reads/writes ran against copies under `/tmp/opencode/a13a-*`; those temporary copies and logs were removed after verification.

---

## 3. Files, patch, and hashes

### 3.1 Source and test files (six files in patch)

| File | Diff (+/-) | Size (bytes) | SHA-256 | Key changes |
| --- | ---: | ---: | --- | --- |
| `fantasy_projections/revision_store.py` (new) | +2,197 / -0 | 99,149 | `0ebb5db0a296783445550903e0c154744f2dc4390121481a1f97ca22a6c61c18` | Schema/migration `a13a_revision_store_v1`, writer API, conflict/rejection/expiry audit, `RevisionResolver`, as-of/coverage/expiry readers, publication identity/conflict/allocation/atomicity helpers, `DeferredCommitConnection`. |
| `fantasy_projections/replay_origin.py` | +171 / -38 | 115,491 | `c34a16fe041cc68e823ba3d3afe4d1bc5a3b5a1660aed60315a4cbfb128af698` | Shared resolver semantics in `EvidenceIndex`; future-known/expired evidence metadata; `strictPointInTime` false when required versions expired; `APPEARANCE_HISTORICAL_REVISION_EXPIRED`/`TEAM_HISTORICAL_REVISION_EXPIRED` provenance; fractional-second versioned artifact keys. |
| `fantasy_projections/scorecard.py` | +56 / -24 | 199,167 | `64e5e598cdead99273ef0f5cd808d74e185e6f58ab3c59bb18febaf22e729df8` | `_appearance_evidence_at_cutoff` delegates to `RevisionResolver` with date-only/full cutoff handling; `_grid_for` shares one resolver; `prune_appearance_revisions` records expiry audit and deletes expired metadata while retaining grid evidence protections. |
| `fantasy_projections/service.py` | +208 / -174 | 92,591 | `f528886438bc84c376de251861b08c0d19be2693de77a141f5678ef178eb9992` | Calls migration in `connect()`; snapshot as-of parsed UTC; writers delegate to `revision_store`; per-season archive savepoint + audit preservation; retention no longer prunes appearance revisions; refresh savepoint/DeferredCommitConnection/collision/idempotency/allocation/immutable publication; resolver-backed history readers and `appearanceCoverage`; no self-supersede on rebuild. |
| `fantasy_projections/test_projections.py` | +1 / -1 | 701,195 | `d080ed624d9203ac7e65082ed237574cdb7e086252c81665ecf3d7ed2e80fe4f` | Lock-in raw-update fixture now stamps the replacement correction at `2026-12-16T12:00:00+00:00` (after the raw `00:00` row) instead of colliding with its own raw timestamp; preserves the fixture's forward-correction intent under same-timestamp conflict protection. |
| `fantasy_projections/test_revision_store.py` (new) | +1,225 / -0 | 66,577 | `c87f11c3c8a7819cb3f09fc85a749026055cf39aa15f1eb32f52734580533e9a` | 13 acceptance tests for forward/backdated/team/legacy/UTC/batch/archive/retention/migration/publication/atomicity behavior. |

### 3.2 Unified patch

- Path: `implementation/goal-corrective-a13a-patch-20261221T102318Z.diff`
- SHA-256: `3e51670caef800ed1577a990235464d2764c11ef8812638f29a3b7185aefd06f`
- Size: `222,092` bytes / `4,485` lines; diffstat: **6 files changed, +3,858 / -237**
- Format: `git diff` unified patch with `a/fantasy_projections/...` / `b/fantasy_projections/...` paths; new files have `new file mode 100644`.
- Excluded: `implementation/` reports/artifacts, `data`, `__pycache__`/`.pyc`, temporary scratch, `BASELINE_PATH.txt` harness marker.
- Apply verification: created a clean temp copy of baseline `fantasy_projections`, reset to baseline, ran `git apply --check` and `git apply` on the patch, then `cmp` on all six files against the track sources — all identical. Marked `APPLY_VERIFIED`.

---

## 4. Schema and migration

### 4.1 New sidecar schema (idempotent `CREATE TABLE IF NOT EXISTS`)

| Table | Columns / keys | Purpose |
| --- | --- | --- |
| `source_revision_meta` | `kind, game, subject, known_from` PK WITHOUT ROWID; `known_until, date, body_sha256, revision_id, source, verified, legacy_blank, backdated, recorded_at` | Per-version digest/revision identity/source/verification/legacy/backdated flags and interval bounds for appearance (`subject=player`) and team_game (`subject=team`). |
| `source_revision_conflicts` | `id` PK; `kind, game, subject, known_from, existing_sha256, incoming_sha256, existing_body, incoming_body, existing_source, incoming_source, resolution, detail, recorded_at`; index `(kind,game,subject,known_from)` | Persisted evidence for rejected same-timestamp or same-batch differing bodies. |
| `source_revision_rejections` | `id` PK; `kind, game, subject, known_from, current_known_from, incoming_sha256, incoming_body, source, reason, detail, recorded_at`; index `(kind,game,subject,known_from)` | Persisted evidence for unverified backdated observations (no row mutation). |
| `source_revision_expirations` | `id` PK; `kind, game, subject, date, known_from, known_until, body_sha256, source, reason, pruned_at, detail`; index `(kind,game,subject,known_from)` | Explicit expiry audit recorded before opt-in historical revision deletion. |
| `team_game_coverage` | `game, team, first_known_from` PK WITHOUT ROWID | First-known indicator for team-game entities, mirroring `appearance_coverage`. |
| `revision_store_migrations` | `version` PK; `name, applied_at, details` | Idempotency ledger; version `1`, name `a13a_revision_store_v1`. |
| `publication_identity` | `league, roster, issued` PK WITHOUT ROWID; `body_sha256, issued_at_canonical, payload_issued_at, recorded_at, status` | One immutable payload identity per canonical `(league, roster, issued)` instant. |
| `publication_conflicts` | `id` PK; `league, roster, candidate_issued, existing_issued, existing_sha256, incoming_sha256, resolution, allocated_issued, recorded_at, detail` | Audit for same-second differing refreshes and allocated replacement identities. |

No existing table is altered; `appearances`, `appearance_revisions`, `appearance_coverage`, `team_games`, `team_game_availability`, `team_game_revisions`, `snapshots` and `form_states` keep their original primary keys and column order.

### 4.2 Migration verification (fresh baseline copy, run twice)

Procedure: copied the read-only baseline DB to `/tmp/opencode/a13a-final/db.sqlite3`, `chmod u+w`, opened with `service.connect()` twice (second open tests idempotency), recorded existing-table row-wise hashes before migration directly from a separate fresh baseline copy (`/tmp/opencode/a13a-inspect/db.sqlite3`, read-only SQLite connection with no `connect()`), after run 1 and after run 2; ran `PRAGMA integrity_check`; checkpointed WAL with `PRAGMA wal_checkpoint(TRUNCATE)` before measuring final file size/hash.

| Measure | Result |
| --- | --- |
| Run 1 | `applied` version 1 (`a13a_revision_store_v1`) at `2026-12-21T09:57:15.159334+00:00`; `connect()` elapsed `10.1055s` |
| Run 2 | Migration ledger already at version 1; `applied` remains the single run-1 record; `connect()` elapsed `0.0483s`; no core or sidecar row changes |
| Ledger details (run 1) | `appearanceCurrent=42546`, `appearanceRevisions=70010`, `appearanceMetadataRows=112556`, `teamCurrent=3224`, `teamRevisions=0`, `teamMetadataRows=3224`, `snapshots=10`, `formStates=579`, `appearanceConflictRows=0`, `teamConflictRows=0` |
| Sidecar row counts (both opens) | `source_revision_meta=115780`, `source_revision_conflicts=0`, `source_revision_rejections=0`, `source_revision_expirations=0`, `team_game_coverage=3224`, `revision_store_migrations=1`, `publication_identity=10`, `publication_conflicts=0` |
| Integrity | `ok` after both opens |
| Baseline file → migrated file | SHA-256 `28b9d07a1a2c5fe6a1c858c5ba2374b116fd650cbea5a48286b108bc3926a1c7` → `8537162c6483cf27ea65ed17226168f25b8b4426fb25d6586eb4df697e5efd98`; size `77,225,984` → `105,721,856` bytes |
| Snapshot keys | All 10 original keys preserved verbatim (same strings/order, see below); `publication_identity` has 10 rows and zero conflicts |

Existing-table row hashes: **identical in baseline, run 1, and run 2** for all eight tracked tables (`historicalUnchanged=true`, `run1EqualsRun2Core=true`, `snapshotKeysPreserved=true`):

| Table | Rows | SHA-256 (baseline = run 1 = run 2) |
| --- | ---: | --- |
| `appearances` | 42,546 | `9b1ee9be3a5bd593e8a495d710d4490c280cd973178bd6b661f97aacb260d3e1` |
| `appearance_revisions` | 70,010 | `a94c57d4387701d5e6275371b2a1698976562212ca3c52b9e19a782f8d192c39` |
| `appearance_coverage` | 42,546 | `24d05d77ee531f5ce66618589666ba534b6f04be9845f800b05772934ab75571` |
| `team_games` | 3,224 | `3439d9ff9c95dcd48489dc0f57ac15f5e12a0b839823f60250e7f83c9a37f29d` |
| `team_game_availability` | 0 | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `team_game_revisions` | 0 | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `snapshots` | 10 | `bbed7ddddc7fc218476cb61e2bdbe22f6195d3b98f8b0e8fa2d022d29eb96487` |
| `form_states` | 579 | `0c5e48490eee85e4b55b257997451dd32a947afbc457d4bc76ea39bf37c3781c` |

Preserved snapshot keys:

```
1411448359499075584/7/2026-12-16T11:14:37+00:00
1411448359499075584/7/2026-12-16T11:18:22+00:00
1411448359499075584/7/2026-12-16T11:19:56+00:00
1411448359499075584/7/2026-12-16T11:25:07+00:00
1411448359499075584/7/2026-12-16T11:31:17+00:00
1411448359499075584/7/2026-12-16T12:30:02+00:00
1411448359499075584/7/2026-12-16T12:31:32+00:00
1411448359499075584/7/2026-12-16T19:36:45+00:00
1411448359499075584/7/2026-12-16T19:38:50+00:00
1411448359499075584/7/2026-12-17T10:27:02+00:00
```

Coverage report after migration: appearance 42,546 entities / 112,556 versions (42,546 current, 70,010 historical, 42,546 legacy-blank, 42,546 entities with legacy blank, 0 expired, 0 missing coverage); team_game 3,224 entities / 3,224 versions (3,224 current, 0 historical, 3,224 legacy-blank, 0 expired, 0 missing coverage); conflicts/rejections/expirations 0.

### 4.3 Migration key canonicalization and snapshot compatibility

- `_canonicalize_kind_rows` canonicalizes appearance/team keys where needed, preserves legacy blank keys as `''`, normalizes intervals, handles canonical-key collisions deterministically and records conflict audit rows instead of overwriting evidence; no collisions existed in the baseline (`appearanceConflictRows=0`, `teamConflictRows=0`).
- `_migrate_snapshots_and_forms` leaves stored snapshot keys/rows verbatim and creates `publication_identity` rows with the original `issued` key plus canonical `issued_at_canonical`/payload `issuedAt`. If noncanonical keys collided at one UTC instant, migration audits them rather than rewriting snapshot storage; the baseline had none.

---

## 5. Acceptance mapping and tests

### 5.1 Acceptance cases and covering tests

All cases below are in `fantasy_projections/test_revision_store.py` (13 tests, all passing):

| Acceptance case | Test coverage |
| --- | --- |
| December 12 → December 11 overwrite / out-of-order protection | `test_backdated_rejection_verified_vintages_and_later_versions_survive` (25 pts at Dec 12, then unverified 15 pts at Dec 11 rejected with audit and 25-digit row preserved; verified backdated vintage inserted as historical interval without replacing newer current; later import leaves earlier versions intact); `test_forward_correction_intervals_idempotency_and_conflicts` |
| Both appearance and team revisions | `test_forward_correction_intervals_idempotency_and_conflicts`, `test_team_game_revisions_availability_and_legacy_blank_rows` (team forward correction intervals, as-of reads, legacy blank team rows, availability keys) |
| Duplicate items in one batch | `test_batch_duplicates_and_conflicting_batches_are_atomic` (identical duplicates deduped/counted; differing bodies for same key rejected atomically with audit rows; pre-validation leaves DB untouched) |
| Same known-from conflicting bodies | `test_forward_correction_intervals_idempotency_and_conflicts` (UTC-equivalent timestamp conflict raises `RevisionConflictError`, preserves old row, persists existing/incoming blobs/digests/resolution across reopen); batch conflict test |
| UTC-equivalent timestamps | `test_utc_equivalent_keys_and_dnp_to_played_reader_parity` (Z/offset canonicalization, DNP→played correction via same resolver, reader parity); `test_snapshot_as_of_uses_parsed_utc_instants` |
| Late correction / DNP→played | `test_utc_equivalent_keys_and_dnp_to_played_reader_parity`; `test_forward_correction_intervals_idempotency_and_conflicts` (as-of before/after update; future-unknown before first known) |
| As-of versions before/after update | `test_forward_correction_intervals_idempotency_and_conflicts` (`resolve_at`/`revision_history` intervals, statuses, first-known, metadata, legacy flags); `test_backdated_rejection_verified_vintages_and_later_versions_survive` |
| Later versions survive older source import | `test_backdated_rejection_verified_vintages_and_later_versions_survive`; `test_team_game_revisions_availability_and_legacy_blank_rows` |
| Missing/legacy evidence | `test_migration_is_idempotent_and_preserves_legacy_state_hashes`, `test_team_game_revisions_availability_and_legacy_blank_rows`, `test_forward_correction_intervals_idempotency_and_conflicts` (`future_unknown`), expiry test |
| Archive rollback preserves audit | `test_archive_conflict_rolls_back_season_but_keeps_audit_evidence` (archive conflict rolls back season rows/revisions/team games, season marked unavailable, rejection audit row persists across reopen) |
| Retention window/pruning off keeps evidence; opt-in prune exposes expiry | `test_normal_retention_keeps_revisions_and_opt_in_prune_reports_expiry` (normal `_apply_refresh_retention` keeps appearance revisions; explicit `prune_appearance_revisions` records `source_revision_expirations`, deletes metadata, `appearance_coverage_at` reports `expired`/`strictPointInTime=false`/`missingEvidence`) |
| Migration idempotency + key collisions + old snapshot keys | `test_migration_is_idempotent_and_preserves_legacy_state_hashes`; `test_migration_canonicalizes_colliding_keys_and_keeps_old_snapshot_key` |
| Snapshot as-of UTC resolution | `test_snapshot_as_of_uses_parsed_utc_instants` |
| Immutable publication identity | `test_publication_identity_is_immutable_per_canonical_instant` (canonical identity digest, idempotent retry, conflict error, microsecond allocation) |
| Same-second refresh + immutable associated decisions | `test_same_second_refresh_conflict_allocates_identity_and_keeps_decisions` (identical retry preserves snapshot/form/inputs; differing payload allocates `...000001+00:00`, preserves old snapshot/forecast ID, new forecast supersedes old, old decision replays idempotently on old forecast, new decision selects new forecast, old versioned `artifact:` inputs untouched) |
| Build/publication failure atomicity | `test_publication_and_build_failures_roll_back_atomically` (mid-build failure rolls back revisions/teams/inputs/forms/identity; publication failure after snapshot insert rolls back snapshot/identity/scorecard effects; prior data intact) |

### 5.2 Commands and results

Environment for all commands: pinned venv `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python`; `OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2`; `TMPDIR=/tmp/opencode`.

1. **Syntax check** — `py_compile` on all six changed modules: **OK**.
2. **A13a targeted suite**:
   ```bash
   cd /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-a13a-20261221-022627
   TMPDIR=/tmp/opencode OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
     /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python \
     -m unittest fantasy_projections.test_revision_store
   ```
   Result: **Ran 13 tests in 0.293s — OK**.
3. **Full suite** (run after the final patch, including all A13a/retention/grid/scorecard/replay tests):
   ```bash
   modules=$(ls fantasy_projections/test_*.py | sed 's#/#.#g; s#\.py$##' | tr '\n' ' ')
   TMPDIR=/tmp/opencode OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
     /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python \
     -m unittest $modules
   ```
   Result: **Ran 480 tests in 40.011s — FAILED (failures=1, errors=1)**. Both issues are pre-existing baseline-environment omissions, reproduced on the read-only baseline with the same interpreter and environment:
   - `test_form_replay.ReplayRunnerTest.test_run_replay_short_circuits_unavailable_holdout_without_fitting`: `predeclaration.sha256Matches` is `False` because stripped baseline/track `implementation/` lacks `part-1-task-1-predeclaration-20261219-180746.md`.
   - `test_ml_components_real.RealComponentsIntegrationTests.setUpClass`: `FileNotFoundError` for Part II copied fitted head artifacts under `implementation/artifacts/part2/...` absent from the stripped baseline.
   - Baseline reproduction command: `... -m unittest fantasy_projections.test_form_replay.ReplayRunnerTest.test_run_replay_short_circuits_unavailable_holdout_without_fitting fantasy_projections.test_ml_components_real.RealComponentsIntegrationTests` → `Ran 1 test in 0.022s — FAILED (failures=1, errors=1)` with the identical two messages. Both modules are untouched by this patch. All other 478 tests pass.
4. **Migration twice** — procedure and results in §4.2: run 1 `10.1055s` applied v1, run 2 `0.0483s` no-op; all eight existing tables' hashes equal baseline and each other; snapshot keys preserved; integrity `ok`; baseline DB SHA-256 unchanged.

Earlier targeted runs (before the final small archive-audit commit) also passed `test_projections` (124), `test_replay_origin` (22), `test_form`, `test_thresholds`, `test_advanced_stats`, `test_lead_calibration`, grid/retention and lock-in tests; the post-patch full suite run supersedes those results.

---

## 6. Disk footprint and evidence-retention requirements

Measured on the restored baseline copy after migration + WAL checkpoint:

| Measure | Baseline | After migration | Delta |
| --- | ---: | ---: | ---: |
| SQLite file bytes | 77,225,984 | 105,721,856 | +28,495,872 (+36.9%) |
| Pages (4,096 B) | 18,854 | 25,811 | +6,957 |
| SQLite logical size (`page_size * page_count`) | 77,225,984 | 105,721,856 | +28,495,872 |

Sidecar `dbstat` bytes after migration (`sqlite3` `dbstat`, including primary/index b-trees):

| Object | Bytes |
| --- | ---: |
| `source_revision_meta` | 28,352,512 |
| `team_game_coverage` | 102,400 |
| `publication_identity`, `publication_conflicts`, `revision_store_migrations`, `source_revision_conflicts` (+index), `source_revision_rejections` (+index), `source_revision_expirations` (+index) | 4,096 each (10 objects → 40,960) |
| **Total sidecar** | **28,491,776** |

Interpretation and exact retention requirements:

- One `source_revision_meta` row per current/historical version (115,780 rows: 112,556 appearance + 3,224 team) dominates footprint (~245 bytes/version, ~26.8% of the migrated file). It does not copy raw feeds; bodies remain once in the existing compact gzip rows. The sidecar digest/revision IDs/source/verified/legacy/backdated interval metadata are what prevent silent overwrite and make as-of reads auditable.
- **Must retain for point-in-time replay/reconstruction:** every `appearances`/`appearance_revisions` and `team_games`/`team_game_availability`/`team_game_revisions` row; `source_revision_meta` rows for those versions; `appearance_coverage` and `team_game_coverage` first-known indicators; `source_revision_expirations` audit rows; snapshots referenced by decisions or inside the 24-snapshot rolling window; corresponding `form_states`; versioned `artifact:` inputs and scorecard evidence/inputs needed for prospective grading.
- Normal refresh currently retains all of the above; only explicit opt-in `prune_appearance_revisions` expires closed appearance revisions before the oldest retained snapshot, after `preserve_grid_evidence`, and records each deletion in `source_revision_expirations` first. `appearance_coverage_at` and `replay_origin` surface expired/missing evidence and never mark such a replay strict point-in-time.
- A13c may introduce lossless compact archival/retention policies; A13a does not delete unique historical data. The +28.5 MB migration growth is the exact measured cost of the initial metadata backfill on the baseline.

---

## 7. Handoff

### 7.1 A13b — closing/opportunity/advanced feature revisions (out of A13a file scope)

A13a deliberately did not edit `opportunities.py`, `advanced_stats.py`, `closing.py` or their feature writers/readers; the acceptance demonstrations for opportunity v1-before-v2, advanced usage 15-before-30 and late closing correction belong to A13b and were not claimed here. Recommended A13b implementation contract:

- **Identity and versions:** use the same identity pattern as `revision_store.py` (`kind, game, subject, feature/source/version`, canonical UTC observed/available/known-from interval, semantic canonical JSON digest, deterministic revision identity, source, observed-vs-proxy flags, verified, legacy, backdated). Keep source definitions/denominators distinct in the key when they differ.
- **Writer rules:** validate/dedupe the entire batch before mutation; exact duplicate idempotent; differing body at same canonical known-from/time rejects explicitly with persisted conflict audit; unverified backdated rejects/labels and never creates a historical fact; verified backdated splits predecessor interval and leaves newer current untouched; never default a correction's availability to the underlying game date or use a next-day proxy as observed evidence (flag proxies explicitly as retrospective approximations). Reuse `parse_timestamp`, `canonical_timestamp`, `normalize_known_from`, `body_digest`, `revision_identity`, `record_exception_audit`, and the savepoint/deferred-commit pattern rather than introducing a second refresh commit path.
- **Closing evidence:** currently `_save_closing_evidence` writes one `closing_evidence` key per game/version and overwrites it; late closing corrections need append-only version intervals and cutoff readers in A13b/A02a ownership. Existing appearance `closing` payloads remain readable through `revision_store` without loss.
- **Readers:** resolve latest eligible revision at requested as-of for lookup, profile and replay; surface missing/expired/legacy statuses consistently with `RevisionResolver`; keep `strictPointInTime=false` when required evidence expired. Coordinate with A11b/A02b and A01a's published cutoff/identity interfaces (shared contract directory was empty for A13a).

### 7.2 A13c — retention and reproducibility

- Normal refresh no longer prunes appearance revisions; use `service._apply_refresh_retention` for snapshot/draw/form maintenance and leave compact input revisions intact unless a documented opt-in retention path is invoked.
- `scorecard.prune_appearance_revisions` is the existing explicit opt-in appearance-revision expiry and now records `source_revision_expirations` and removes matching metadata. A13c can build lossless compaction/archival and an explicit history-expiry policy on top of `RevisionResolver`/`appearance_coverage_at`/`source_revision_expirations`, preserving snapshot retention and scorecard grid protections.
- Disk baseline for A13c planning: +28.5 MB sidecar on the restored DB (§6), 115,780 metadata rows; no raw feeds copied.

### 7.3 A14c / A02a / A14a

- Refresh transaction wrapping is already in `service._refresh`: advisory refresh lock, outer `SAVEPOINT`, `DeferredCommitConnection` for build helpers, atomic publish + `update_scorecard` + retention, collision/idempotency handling and rollback on failure. A14c should reconcile rather than duplicate this wrapper; `_import_archive` uses a per-season `SAVEPOINT` and preserves conflict/rejection audit after rollback.
- Period/closing archive ingestion can call `save_appearances`/`save_team_games` with `verified_backdated=True` (or an explicit verified source) when importing authoritative historical vintages. Unverified historical imports will be rejected with audit; legacy blank rows are treated as earliest vintage and labeled `legacyBlank`.

### 7.4 Downstream resolver consumers

- Public helpers in `revision_store.py`: `resolve_at`, `revision_history`, `appearance_rows_at`, `appearance_coverage_at`, `coverage_report`, `expired_history` via `RevisionResolver`, `publication_identity_rows`, `publication_conflicts`, `record_expired_revisions`, `record_exception_audit`, `deferred_commit`.
- Direct SQL users that bypass `_save_appearances`/`_save_team_games` still work because readers tolerate missing sidecar rows (synthesized `legacy_unknown` metadata/deterministic revision ID), but such raw writes bypass conflict/backdating enforcement and audit; production writers should use the revision API.

---

## 8. Irrecoverable gaps and limitations

1. **No earlier timestamps than baseline legacy blanks:** every baseline appearance current/coverage row and team-game row has `known_from=''`; migration cannot invent observation/availability times before the first known vintage. These are preserved as earliest/unbounded versions with explicit `legacyBlank=true` and `firstKnownFrom=''`; any future point-in-time query before them sees `future_unknown` only when a later version start is known; missing evidence is reported explicitly, not fabricated.
2. **Previously deleted evidence cannot be recovered:** the baseline has 70,010 historical appearance revisions and zero team-game revisions/availability; revisions absent before the baseline (or already lost by the old refresh pruning hook) do not exist in the baseline and cannot be reconstructed. New retention behavior prevents further silent loss from normal refresh; explicit opt-in pruning records expiry audit but does not retain deleted bytes.
3. **Legacy unversioned input cache keys:** `form_hmm:*`, `role_priors:*`, `closing_model:*`, `validation:*` legacy keys remain mutable latest pointers for compatibility; versioned `artifact:` records are immutable and same-second safe going forward. Retroactively making legacy pointers immutable is outside A13a and not claimed. Existing `snapshots`/`form_states` rows preserve their original keys and bodies; noncanonical colliding keys would be audited rather than rewritten (zero collisions in baseline).
4. **A13b feature coverage:** opportunity/advanced/closing feature revision behavior and fixtures are not implemented in this track (§7.1).
5. **No live migration:** main database was not migrated or refreshed; verification was on restored temporary copies only. No model/scoring defaults changed and no candidate was activated.
6. **Test environment artifacts:** the two full-suite issues (missing Part I predeclaration file and Part II fitted-head artifacts in the stripped baseline `implementation/`) are pre-existing environment omissions reproduced on baseline, unrelated to A13a.

---

## 9. Reproducible verification commands

```bash
TRACK=/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-a13a-20261221-022627
BASE=/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-20261221-022627
VENV=/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python
cd "$TRACK"

# Syntax
"$VENV" -m py_compile fantasy_projections/revision_store.py fantasy_projections/replay_origin.py \
  fantasy_projections/scorecard.py fantasy_projections/service.py \
  fantasy_projections/test_projections.py fantasy_projections/test_revision_store.py

# Targeted A13a
TMPDIR=/tmp/opencode OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
  "$VENV" -m unittest fantasy_projections.test_revision_store

# Full suite (2 pre-existing stripped-baseline environment issues as documented in §5.2)
modules=$(ls fantasy_projections/test_*.py | sed 's#/#.#g; s#\.py$##' | tr '\n' ' ')
TMPDIR=/tmp/opencode OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
  "$VENV" -m unittest $modules

# Migration twice on a fresh writable restored copy (scratch under /tmp/opencode only)
mkdir -p /tmp/opencode/a13a-repro
cp -a "$BASE/data/player-projections.sqlite3" /tmp/opencode/a13a-repro/db.sqlite3
chmod u+w /tmp/opencode/a13a-repro/db.sqlite3
TMPDIR=/tmp/opencode "$VENV" - <<'PY'
from fantasy_projections.service import connect
from fantasy_projections import revision_store
for run in (1, 2):
    db = connect('/tmp/opencode/a13a-repro/db.sqlite3')
    print(run, revision_store.migration_status(db), revision_store.coverage_report(db))
    print('integrity', db.execute('PRAGMA integrity_check').fetchone()[0])
    db.execute('PRAGMA wal_checkpoint(TRUNCATE)')
    db.close()
PY
sha256sum "$BASE/data/player-projections.sqlite3"

# Patch apply check against a clean temporary baseline copy
mkdir -p /tmp/opencode/a13a-apply/fantasy_projections
chmod -R u+w /tmp/opencode/a13a-apply 2>/dev/null || true
cp -a "$BASE/fantasy_projections/." /tmp/opencode/a13a-apply/fantasy_projections/
chmod -R u+w /tmp/opencode/a13a-apply
cd /tmp/opencode/a13a-apply && git init -q && git add -A && git -c user.email=a@b -c user.name=a commit -qm baseline
git apply --check "$TRACK/implementation/goal-corrective-a13a-patch-20261221T102318Z.diff"
git apply "$TRACK/implementation/goal-corrective-a13a-patch-20261221T102318Z.diff"
```
