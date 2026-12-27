# B01 — Preserve observation-time appearance and feature intervals

- **Assignment:** B01 (corrective follow-up; audit finding B01)
- **Brief:** [`plan/corrective-followup/b01-backdated-revisions.md`](../../plan/corrective-followup/b01-backdated-revisions.md)
- **Status:** Engineering fix complete on synthetic/temporary databases; all targeted and full suites pass. Real historical closing/period/discipline coverage remains a data blocker; no model activation or main-data refresh was performed.
- **Track:** `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-b01-20261223-041941`
- **Report timestamp (UTC):** `2026-12-23T07:15:47Z` (`20261223-071547`)
- **Patch:** `implementation/goal-corrective-b01-patch-20261223T071547Z.diff` (SHA-256 `730216ff2bf33ff311e3220530f5042bd43cb20f9d5cca24bc991e82c2cbe55f`, 91,329 bytes)

All state-changing verification used temporary SQLite databases under `/tmp/opencode/b01-*`; those copies and track caches were removed after verification. Main, baseline, plan, shared existing files and other tracks were not modified. No production model, scoring, Lock-In, Sleeper bonus, refresh-on-request, pruning-off default or raw-play-by-play behavior changed.

## 1. Baseline and source identity

| Item | Value |
| --- | --- |
| Baseline root | `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-b-20261223-041941` |
| Baseline source manifest | `MANIFEST.sha256` (268 files), SHA-256 `bf57c1003c029b51d658609d5934ecce53fe219de6a58c76413765d3cc9e49a6` |
| `BASELINE.json` SHA-256 | `2d1720dfb06c6597851e642165bc7d1209626bd1dac4d3268b1287e429fddc72` |
| Baseline DB | `.../data/player-projections.sqlite3`, size `106,082,304` bytes, SHA-256 `f98529d907c76bb13e90ce779d888662f7f18790eb7927477d831fdbcaeefff7` |
| Track `data` symlink target | same baseline DB; hash rechecked unchanged after all runs |
| Baseline integrity | baseline manifest all 268 entries `OK` (`sha256sum -c MANIFEST.sha256`) |
| Track implementation permissions | track `implementation/` (copy of frozen baseline) was made owner-writable in the track only so the report/patch and portable replay fixture tests could write; baseline permissions/content untouched |

Changed files and exact hashes (also listed in §5):

| File | Diff (+/-) | Size | SHA-256 |
| --- | ---: | ---: | --- |
| `fantasy_projections/revision_store.py` | +268 / -134 | 104,610 | `99831d3f800f90d48f1320d3ac209b5c841b9394155767b464d24f860954876b` |
| `fantasy_projections/service.py` | +38 / -27 | 151,973 | `688e1358d6a28ac41d96030025718a3a4cad81af76acfb153c9d47d96fb8cec3` |
| `fantasy_projections/final_coverage.py` | +146 / -12 | 139,276 | `3c98a095c521da5fbb45f098ec7960fd758990c3f3e5436ff31ec1e1ddec3508` |
| `fantasy_projections/test_revision_store.py` | +617 / -9 | 100,265 | `60afd7025ffe6f74207f7b328d7ffa8979f8b6755d5429471b21cf6cf3e671e9` |
| `fantasy_projections/test_final_coverage.py` | +108 / -0 | 57,650 | `e0b39e01bc01989cffbbb0e3077926bc15023bab051a3898816f1bbc0e07a26d` |
| `fantasy_projections/test_periods.py` | +60 / -0 | 69,841 | `0eec0283e03498f947fb3604950a836708456fb191bfea1e00abe909f4495f34` |
| `fantasy_projections/test_replay_origin.py` | +68 / -2 | 125,252 | `d93f06c57092af6db5701cc3356e824d3f8632c6718b36675949247cad9bb8b0` |

Patch apply check: copied baseline `fantasy_projections/` to `/tmp/opencode/b01-apply-check`, `git apply --check` against the focused patch returned `APPLY_CHECK_OK`; excluded implementation reports/artifacts, data, caches.

## 2. Reproduction before and after

Reproduction (`test_revision_store.app_row`):

1. `_save_appearances(db, [app_row(19) + disciplineVerified=True, tf=0, ff=0], T3)` (`T3=2026-12-13T00:00:00+00:00`; `app_row` has `starter=True`).
2. `_save_appearances(db, [app_row(17) + fgm=6, disciplineVerified=False, tf=0, ff=0 without starter], T2, verified_backdated=True)` (`T2=2026-12-12T00:00:00+00:00`).
3. New game `g2/p2`: save an identical coherent row at `T3`, then the same row at `T2` with `merge_periods=False, verified_backdated=True`.

| Observation | Before fix | After fix |
| --- | --- | --- |
| Resolve `g1/p1` at `T2+12h` | points 17, fgm 6, **starter True**, **disciplineVerified True** (later T3 fields leaked) | points 17, fgm 6, **starter absent/None**, **disciplineVerified False**, no later quarter/period/closing |
| Resolve `g1/p1` at `T3+12h` | points 19, starter True, disciplineVerified True | unchanged: points 19, fgm 7, starter True, disciplineVerified True |
| History intervals `g1/p1` | `[T2,T3)` revision + `[T3,None)` current | same contiguous intervals; T2 body now observation-local |
| Coverage `g1/p1` | `T2` | `T2` |
| Identical coherent row `g2/p2` T3 then T2 | summary `unchanged=1, duplicates=1, backdated=0`; resolve at T2 `future_unknown`/`first_known_after_as_of`; coverage `T3`; no revision | summary `backdated=1`; resolve at T2 `available`, body equal, interval `[T2,T3)`, current row bytes at T3 unchanged, coverage `T2`, meta T2 `verified_backdated_import`/backdated=1 and T3 `import`/backdated=0 |

Additional reproduced edge cases now covered: identical current digest inside a different predecessor interval with intermediate conflicting body (splits predecessor and preserves intermediate), no predecessor, compatible future quarter/closing evidence (never leaks), verified compatible predecessor period/closing/discipline/starter inheritance, unverified earlier differing and identical observations (rejected with exact incoming audit bytes), same-time conflict, repeated verified import (including UTC-offset spelling), team-game helper, legacy uncertain provenance, strict `replay_origin` before/at/after cutoffs, and history API (`_known_player_rows`, `appearance_coverage_at`, `service.player_history`) interval selection.

## 3. Implementation changes

### `fantasy_projections/revision_store.py`

- Added provenance contract helpers/constants: `PROVENANCE_VERIFIED`, `PROVENANCE_LEGACY_UNCERTAIN`, `PROVENANCE_UNAVAILABLE`, `UNCERTAIN_SOURCE_NAMES`, `is_verified_observation`, `provenance_status`, `version_provenance`, and `resolve_observation_predecessor`.
- `RevisionResolver.resolve` and `.history` now expose `provenanceStatus` / `provenance_status` and structured `provenance` (`status`, `source`, `verified`, `legacyBlank`, `backdated`, `knownFrom`, `knownUntil`, `revisionId`, `bodySha256`, `current`) alongside existing fields. Existing legacy rows classify as `legacy_uncertain` (`legacy_pre_a13a`/`legacy_unknown`, verified=false or legacy blank); they are not rewritten or promoted.
- Rewrote `_save_versions` for shared appearance and team-game writes:
  - Exact same-observation same digest is deduplicated; same canonical instant differing bodies conflict with audit rows.
  - Time ordering precedes digest deduplication for earlier observations: unverified earlier observations are rejected (`BackdatedRevisionError`) even when identical to the later current body; verified earlier observations insert or extend real half-open intervals.
  - No predecessor: insert revision `[issued, successor)` with canonical metadata and update `first_known_from` to the earliest supported start; later current row untouched.
  - Predecessor with different digest: split predecessor interval at `issued`, insert new interval, preserve intermediate revisions and later current row.
  - Predecessor with identical digest: extend predecessor interval to successor when needed (gap repair) without inserting a duplicate body row; repair missing/later coverage to earliest supported start; if already covered no change.
  - `source_revision_meta` close/upsert and revision interval bounds stay aligned with body fields/known-from; source verification per item includes explicit `source`, `verified_backdated`, or verified row source name.
  - Forward corrections and initial inserts preserve existing interval/error/atomicity semantics; coverage calculation preserves earlier first-known indicators (including legacy blank/expired) and repairs missing/later indicators.
- No schema change or new migration was needed: existing `a13a_revision_store_v1` tables (`source_revision_meta`, `appearance_revisions`, `appearance_coverage`, `team_game_revisions`, `team_game_coverage`, audit tables) suffice. Baseline migration rows remain unchanged; no existing row is rewritten/certified.

### `fantasy_projections/service.py`

- `_save_appearances` now canonicalizes `issued` before reconciliation, resolves the predecessor applicable at that observation with provenance via a single `RevisionResolver`, and calls `final_coverage.reconcile_row(predecessor, row, old_provenance=resolved, observed_at=issued_canonical)` only for available predecessors.
- First backdated observation with no predecessor receives no reconciliation (no invented predecessor); unverified historical observations skip reconciliation so rejection audit rows capture exact incoming bytes; verified backdated observations reconcile only against the eligible earlier predecessor and its verified fields.
- Shared `_save_team_games` continues to delegate to the shared writer, which now has the same time-ordered interval rules. `_import_archive` continues to route appearance writes through `_save_appearances`; period/closing backfills already skip out-of-order current rows and pass `merge_periods=False` after current-row patches.

### `fantasy_projections/final_coverage.py`

- `reconcile_row(old_row, incoming_row, *, old_provenance=None, observed_at=None)` now accepts observation-time predecessor provenance and reports `oldProvenance`, `provenanceStatus`, `applied`, `preserved`, `invalidated`, `reasons`.
- Added `_filter_reconcilable_old`: only structurally valid verified period groups (or valid legacy arrays labeled `legacy-unversioned`), usable current closing features, explicit verified discipline true with matching tf/ff, and present non-null starter are eligible; explicit missing/rejected evidence remains absent/unknown. Incoming box/status fields always win.
- Legacy/uncertain historical predecessor (`current=false`, `legacy_uncertain`) is classified and skipped rather than used to enrich a backdated body; forward corrections may still preserve compatible field-level verified values from current rows and record provenance status.
- Audited final writer `apply_official_final`: it previously pre-reconciled official final records against current `_load_game_rows` outside `_save_appearances`. It now resolves each player's predecessor at `now_iso` with provenance (using `RevisionResolver`/`resolve_observation_predecessor`) and reconciles through the same observation-time path; reconciliation reports include provenance. Current rows/`prior_players` remain for retry/coverage bookkeeping only, not for body enrichment. Archive success/schedule sync writers evaluate coverage from current rows but do not rewrite appearance bodies; period/closing backfills are guarded forward-only.

## 4. Source and field provenance contract

- **Source/version provenance** (`revision_store`): `verified` = accepted metadata, known non-legacy source, explicit canonical known-from, not legacy blank; `legacy_uncertain` = migrated/raw legacy (`legacy_pre_a13a`, `legacy_unknown`, unverified metadata or blank legacy known-from); `unavailable` = no eligible version (future_unknown/expired/missing). Existing data is classified on read; baseline rows retain `verified=false`/`legacy_pre_a13a` after standard migration.
- **Interval semantics:** half-open `[knownFrom, knownUntil)`, inclusivity at start, exclusivity at end; `knownFrom=""` is legacy earliest; first_known_from is earliest actual supported availability, preserved if already earlier (including expired coverage).
- **Field provenance during reconciliation:** box/status/team always incoming observation; starter only from eligible verified predecessor when present/non-null; discipline only explicit `true` with matching tf/ff from eligible verified predecessor, false/missing remains unknown/unverified; quarter/periodCounts only structurally valid and evidence group status verified/partial (`periodEvidence.preservedFrom` labels source, including legacy-unversioned); closing only `closing.is_usable_closing` current-version reconciled and compatible with incoming box/quarter; historical legacy-uncertain predecessors do not contribute fields.
- **B02 consumption:** use `revision_store.resolve_observation_predecessor` / `RevisionResolver.resolve` at the observation instant and `provenanceStatus`/`provenance` for completion history. Shared fixture and full contract notes are published below.

## 5. Shared B01 fixture and B02 handoff

Shared root: `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-goal-corrective-b-shared-20261223-041941`

| Shared path | Size | SHA-256 |
| --- | ---: | --- |
| `fixtures/b01/resolver_provenance_fixture.json` | 21,639 | `573bcce33051a00895e444b3d1f3a87ef4cb6c9f84b3b86f8405eb35990616d6` |
| `fixtures/b01/contract.md` | 6,475 | `49dc4f50ee34626527a3a00891d0721118d22b1b33efba0c3ac39009e90fdcab` |
| `manifest/b01-resolver-provenance.json` | 1,384 | `917877eb6b60bf7dd71f4f5421f99f9c58e971a7219e5b4d26fe6a8226327b8b` |
| `manifest/b01-resolver-provenance.json.sha256` | 95 | sidecar for manifest; verifies OK |

Fixture is synthetic contract-only (not real coverage) and contains three cases with exact inputs and expected outputs: backdated reconciliation/no-later-enrichment, verified earlier identical no-predecessor interval/repeat, and legacy uncertain provenance classification. Contract notes document resolver semantics, provenance statuses, field provenance rules, integration order and migrations.

**B02 integration notes:** apply B01 before B02 (Checkpoint F1). B01 requires **no new database schema/migration**; keep existing `a13a_revision_store_v1` migration behavior. B02 owns new final-completion history schema/migrations; run them twice on a restored copy with integrity/FK and unchanged previous-row/snapshot checks. Reconcile B01's `service.py` changes with B08 (live injury/report disposition only) and B02's `final_coverage.py`/`final_resolution.py`/`history_window.py` changes; preserve public/legacy interfaces, no model activation, strict Lock-In, Doubtful/Out zero, Sleeper bonuses, refresh-on-request, pruning-off default, raw PBP temporary-only.

## 6. Verification commands and results

Pinned environment: `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python` with `OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2`.

- `python -m py_compile fantasy_projections/revision_store.py fantasy_projections/service.py fantasy_projections/final_coverage.py fantasy_projections/test_revision_store.py fantasy_projections/test_final_coverage.py fantasy_projections/test_periods.py fantasy_projections/test_replay_origin.py` — exit 0.
- Targeted combined run from track root:
  `python -m unittest fantasy_projections.test_revision_store fantasy_projections.test_final_coverage fantasy_projections.test_periods fantasy_projections.test_replay_origin fantasy_projections.test_input_retention -q`
  → **Ran 78 tests in 1.851s — OK (skipped=1)**.
- Portable replay runner check after track permission fix:
  `python -m unittest fantasy_projections.test_ml_replay_runner -q`
  → **Ran 11 tests in 5.165s — OK**.
- Full merged suite from track root:
  `python -m unittest $(ls fantasy_projections/test_*.py | sed 's#/#.#g; s#\.py$##')`
  → **Ran 1071 tests in 282.844s — OK (skipped=7)**, exit 0 (log retained during verification, then `/tmp/opencode/b01-*` removed).
- Focused new/changed tests cover: exact brief reproduction and observation-time predecessor reconciliation; compatible future quarter/closing no-leak; verified predecessor inheritance; verified identical intervals split/extend/repeat; same-digest/different predecessor with intermediate evidence; no predecessor; unverified backdate rejection; same-time conflict; team-game shared writer; legacy uncertain classification/no-certification; final writer observation-time reconciliation; period archive backdating; strict `replay_origin` cutoffs; history API (`_known_player_rows`, `appearance_coverage_at`, `service.player_history`); retention keeping backdated intervals and existing opt-in expiry test coverage.
- Baseline DB hash rechecked after all runs: `f98529d907c76bb13e90ce779d888662f7f18790eb7927477d831fdbcaeefff7` (unchanged). Baseline manifest `sha256sum -c MANIFEST.sha256`: all 268 entries OK. Patch `git apply --check`: `APPLY_CHECK_OK`.

## 7. Limitations and remaining work

- All verification is synthetic/temporary-DB contract testing; no real historical data was rewritten, refreshed, migrated in main, or certified. Real baseline rows remain `legacy_pre_a13a`/`legacy_uncertain` by classification; actual historical closing/period/discipline coverage and verified source vintages remain missing data blockers.
- `apply_official_final` now uses observation-time predecessor reconciliation, but final-game/per-player completion history intervals, repeated-final historical availability and stale/partial completion reads belong to **B02** (not implemented here).
- No model activation, scoring default change, candidate validation, pruning enablement or raw play-by-play persistence was performed. Model performance/real matched cohort claims remain out of scope and blocked as recorded in the active plan/audit.
