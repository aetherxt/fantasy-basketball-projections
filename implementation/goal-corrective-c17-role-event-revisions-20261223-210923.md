# C17 — Preserve documented role/restriction observation-time revisions

- **Assignment:** C17 (second post-merge corrective goal; audit C17 high)
- **Brief:** [`plan/corrective-second-followup/c17-role-event-revisions.md`](../../plan/corrective-second-followup/c17-role-event-revisions.md)
- **Status:** Engineering fix complete on synthetic/temporary databases; targeted and full suites pass. No model activation, scoring/default change, refresh change, retention/pruning enablement or main-data migration was performed.
- **Track (writes):** `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-c17-20261223-180348`
- **Shared handoff:** `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-goal-corrective-c-shared-20261223-180348`
- **Report timestamp (UTC):** `2026-12-23T21:09:23Z` (`20261223-210923`)
- **Focused patch:** `implementation/goal-corrective-c17-patch-20261223-210923.diff` (175,125 bytes; SHA-256 `e7860335c56df244832119e39801f26dad7d6e6e3140fb2f476d63ee17418570`; 13 files, `git apply --check` OK against the frozen baseline source slice)
- **Baseline source manifest:** `MANIFEST.sha256` (306 files, SHA-256 `0d295938a104956e41ee19c0c7dc0aa06992875be6cfeb6d9cd0e7118bc28f05`); `BASELINE.json` SHA-256 `879c156bfafc122edc8ee0c9784ab0034d8c2c4bebced3009f99bb2388193522`
- **Baseline DB:** `.../fantasy-projections-baseline-goal-corrective-c-20261223-180348/data/player-projections.sqlite3`, size 106,127,360 bytes, SHA-256 `0b3f8b7a8205bc03312904da81fcfafc675606450a8d447ca5ff39330f621987`; rechecked unchanged after all runs. Baseline `role_events=0`, `appearances=42,546`, `appearance_revisions=70,010`, `snapshots=10`, `schedule_revisions=0`, 74 pre-C17 tables; `sha256sum -c MANIFEST.sha256` = all 306 entries OK.

All state-changing verification ran on temporary SQLite databases under `/tmp/opencode/c17-*` (removed after verification). Main, baseline, plan, shared existing files and other tracks were not modified. No production model/scoring/Lock-In/Sleeper-bonus/refresh-on-request/pruning-off-default/raw-PBP behavior changed; candidates remain inactive.

## 1. Scope and preservation

Implemented the C17 corrective slice only:

- Append-only role/restriction event revision store with half-open UTC availability intervals, actual observation/recording timestamps separated from claimed publication time, source/provenance quality and explicit conflict/rejection audit.
- Conservative idempotent migration of existing `role_events` rows preserving original rows/notes/current documented restrictions.
- Shared as-of resolver used by `EvidenceIndex._role_events_at`, `service.player_history`, `form`/`player_outputs` restriction consumers, `player_schedule` membership/trades, `form_replay`, `calibration.replay_cases`, `ml_features` role-event provenance/features and `ml_minutes` optional cap events.
- Derived team changes use the earlier-known appearance revision and conservative availability `max(next-day-noon UTC, actual appearance revision known_from)` with source revision provenance.
- Published shared contract and synthetic fixture/manifest for C01/C08/C10b/C11/C15b/C22.

Preserved constraints: strict Lock-In `FPTS > scoreToBeat`, official Doubtful/Out zero, Sleeper bonuses, refresh-on-request, pruning off by default, raw PBP temporary-only, no automatic fitting/forecast mutation on reads, no activation, no new required coaching/injury inputs, local user notes retained.

## 2. Reproduction before and after

Reproduction DB: temporary `connect()` database under `/tmp/opencode/`; command used pinned venv (`OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1`).

Before fix (baseline code):

1. `add_role_event(player='1627750', event_type='minutes_restriction', effective_date='2026-12-10', known_from='2026-12-09T12:00:00+00:00', end_date='2026-12-10', note='one day')`
   - `_role_events_at(2026-12-11T12:00Z)` returned `endDate=2026-12-10`, `note='one day'`, `meta={'manualEventsKnown':1,'manualEventsMissingKnownFrom':0,'strictPointInTime':True}`.
2. Same identity/known time retried with `end_date='2026-12-20', note='extended'`
   - `role_events` had **1 row**; body was `endDate='2026-12-20'`, `note='extended'` (original overwritten).
   - `_role_events_at(2026-12-11T12:00Z)` now returned `endDate='2026-12-20'`, `note='extended'` with `strictPointInTime=True` — a later correction changed an earlier-origin historical restriction.
3. Direct legacy row with blank/NULL `knownFrom` inserted at `2026-12-11` was returned by `_role_events_at(2026-12-01T12:00Z)` as `[('minutes_cap', None)]` with `strictPointInTime=True`.

After fix (same scenario, explicit observations):

1. Original recorded with `observed_at='2026-12-09T12:05:00+00:00'`: `availableFrom=2026-12-09T12:05:00+00:00`, `observedAt=2026-12-09T12:05:00+00:00`, `recordedAt=2026-12-09T12:06:00+00:00`, `provenanceStatus=recorded_observation`, `evidenceQuality=recorded_observation`, `verified=false`, `revisionId=role-rev-de94afaee07fc51ec27885af`.
2. Correction same documented key `end_date='2026-12-20', note='extended'` with `observed_at='2026-12-23T12:00:00+00:00'`: appended `revisionId=role-rev-64ff1a54d7eb214d9a44f27d`, `availableFrom=2026-12-23T12:00:00+00:00`, `observedAt=2026-12-23T12:00:00+00:00`; original interval closed at `availableUntil=2026-12-23T12:00:00+00:00`; both bodies preserved (`role_event_versions` 2 rows); legacy `role_events` has 1 current mirror row `extended`.
3. Resolver/cutoffs: `2026-12-11T12:00Z` → original `endDate=2026-12-10, note='one day'`; `2026-12-23T11:59:59Z` → original; `2026-12-23T12:00Z` (inclusive boundary) → corrected `endDate=2026-12-20, note='extended'`; `2026-12-24T12:00Z` → corrected. Selected revision IDs/digest change only when the selected version changes.
4. Missing-time legacy row: preserved in `role_events` and migrated to sidecar with `known_from=''`, `legacy_blank=1`, `legacy=1`, `observed_at=''`, `recorded_at=''`, provenance `legacy_unknown_time`; resolver excludes it from timed events, reports `manualEventsMissingKnownFrom=1`, `strictPointInTime=false`, `reason=ROLE_EVENT_KNOWN_FROM_UNKNOWN_LEGACY`; evidence adds `ROLE_EVENT_KNOWN_FROM_UNKNOWN_LEGACY` approximation and reports `sources.roleEvents.strictPointInTime=false`; no invented predecessor/availability.

Additional verified edge cases through API/CLI/EvidenceIndex/player history: exact duplicate observation/content idempotent; same availability timestamp differing content raises `RoleEventConflictError` + `role_event_conflicts` row without overwrite; genuine later version has actual later availability; unverified earlier observation raises `RoleEventBackdatedError` + `role_event_rejections` row; verified backdated observation populates earlier interval while preserving later current version/legacy mirror; future publication hidden until `knownFrom`; event with effective date before later observation allowed and hidden until actual observation; invalid player/type/date/timezone/end-before-effective/known-after-effective (non-trade) rejected, same-date values and trade exception accepted; derived team change from corrected appearance revision hidden before actual revision availability and available with `knownFrom=availableFrom=observedAt=2026-12-10T12:00:00+00:00`, `sourceRevisionId`, `evidenceQuality=derived_conservative_bound`; weekly highs eligibility/floor reference and role comparison change only when correction becomes available; form HMM role context ignores future-known correction; `calibration.replay_cases` case origins resolve original vs correction at respective origins; CLI `role-event` with `--observed-at` records versions and rejects same-time conflict.

## 3. Implementation changes

### New module `fantasy_projections/role_events.py` (70,477 bytes, SHA-256 `9bfb87d46528f959d7477e37b8a080baec49570726d2406e03da16ee42df28b9`)

- Schema/migration (`ensure_schema`, `migrate`, `migration_status`, `ROLE_EVENT_STORE_VERSION=1`, migration `c17_role_event_revisions_v1`):
  - `role_event_versions` (`player, effective_date, event_type, claimed_known_from, known_from, known_until, observed_at, recorded_at, source, verified, legacy, legacy_blank, provenance, availability_basis, body_sha256, revision_id, body`; PK `(player,effective_date,event_type,claimed_known_from,known_from)`; indexes by player/time and time).
  - Audit tables `role_event_conflicts`, `role_event_rejections`, `role_event_migrations`.
  - Conservative idempotent migration copies unmirrored legacy `role_events` rows as `legacy=1` versions with preserved body/note; valid claimed times become unverified legacy intervals, missing/unparseable times stay unknown with diagnostic; legacy `role_events` rows untouched; repeated migration imports 0.
- Writer (`record_event`, validation `validate_event_inputs`, error classes `RoleEventError`, `RoleEventConflictError`, `RoleEventBackdatedError`, result/body identity helpers): claim vs observation separation; initial compatibility unverified documented claim; ordinary explicit observation `max(claimed, observed)`; later correction without observation uses actual recording time; verified backdated earlier interval; idempotent duplicates; same-time conflict/audit; unverified backdate reject/audit; forward append closes prior `known_until`; legacy mirror current latest; verified upgrade support; deterministic `role-rev-<24hex>` IDs and semantic `body_sha256`.
- Resolver (`resolve_model`, `resolve_records`, `resolve_rows`, `resolve_events`, `resolve_at`, `load_version_rows`, `revision_history`, `event_is_available`, `event_availability_timestamp`, `provenance_with_extra_events`, `derived_trade_available_from`, `decorate_derived_trade`): exact half-open UTC cutoff selection; unknown-time diagnostic exclusion; metadata-enriched selected events; provenance counts/digest/`eventVersions`; in-memory fixture/version support; derived trade decoration.

### Modified files

| File | Diff (+/-) | Size | SHA-256 |
| --- | ---: | ---: | --- |
| `fantasy_projections/role_events.py` (new) | +1607 / -0 | 70,477 | `9bfb87d46528f959d7477e37b8a080baec49570726d2406e03da16ee42df28b9` |
| `fantasy_projections/service.py` | +34 / -37 | 175,714 | `24ce720927138f530b73277a7b13922216567898be7c500d4347c9e7c132de1f` |
| `fantasy_projections/replay_origin.py` | +41 / -37 | 377,026 | `5b2ded9d840ff1d418ea1f30fab3dfbc17dbc77d3655a09a03d8aab211adb20b` |
| `fantasy_projections/form.py` | +14 / -3 | 86,547 | `40ca3f760250bc9a00d69740d6ae8cdc99e88957879ee12554c2e84eba4f6349` |
| `fantasy_projections/player_outputs.py` | +27 / -3 | 40,920 | `5a77f62f4132e5e4beca1075e5bcc6fb56f4eb18da6551ba293a96e67668a06b` |
| `fantasy_projections/player_schedule.py` | +45 / -17 | 102,837 | `fef0695e4b4f9f81ff56fd62fa176a83ed94e7bf17c48482d602fe29076035f3` |
| `fantasy_projections/revision_store.py` | +11 / -0 | 105,276 | `11c286003436d7cd35863eb26d3b9a7ffb642b180c7f763ab190a8089823e5a7` |
| `fantasy_projections/form_replay.py` | +29 / -11 | 186,428 | `bcc9d05c6543f0491105fdd7f733658e1327003a0c753e51b31ee4bba11e0885` |
| `fantasy_projections/calibration.py` | +6 / -6 | 27,552 | `7772b51c4ff4c3751d6be6d81d1666928d52297f68cb71e8c6c18f7c31c0a207` |
| `fantasy_projections/ml_features.py` | +80 / -24 | 378,388 | `d19f263739f73b8570a57469e4bb067d3e54e7f8efd9431577cd9897aa8b0451` |
| `fantasy_projections/ml_minutes.py` | +72 / -19 | 299,127 | `188a892efdb717a76f6a28a0c72319b5492419ccbce9e1bd6de8d150979a42b6` |
| `fantasy_projections/__main__.py` | +20 / -1 | 105,135 | `ffbc53488332128163400fca7088e6063d367e23ee04cff673363a9bee40c4f9` |
| `fantasy_projections/test_role_event_revisions.py` (new) | +958 / -0 | 51,324 | `f86169fc32644412a56b816d0713754c5c0e45a983f620270bbea2aae94f0f49` |

Function-level changes:

- `service.connect`: calls `role_events.migrate(db)` after revision-store migration; `service.add_role_event` delegates to `role_event_store.record_event` with new optional `observed_at`, `recorded_at`, `verified_backdated`, `source` and returns version metadata; `service._derived_trade_events` uses row `_known_from` + decorated conservative availability; `service.player_history` resolves events at snapshot `issuedAt`, adds additive `roleEventProvenance`.
- `replay_origin.EvidenceIndex._load_inputs`/`_role_events_at`: loads/uses shared resolver; evidence `roleEvents`/`sources.roleEvents` includes selected versions/digest/quality counts/unknown diagnostics and missing-time approximation; `_active_appearance_rows` attaches private `_revision_id`; `_derived_trade_events` uses row availability/source revision; `resolve_origin_membership` uses `event_is_available`.
- `form._event_known` + anchor/filter/state-hash paths use effective availability metadata; `player_outputs.normalize_restrictions` uses resolver availability, preserves unknown exclusion and enriches normalized restrictions with version/provenance fields; `player_schedule` carries `_known_from`/`_known_until`/`_revision_id`, resolves DB role events at `as_of`, uses availability for trade events and decorated derived trades.
- `revision_store.appearance_rows_at` attaches private `_known_from`/`_known_until`/`_revision_id` for downstream trade availability without changing public row content semantics.
- `form_replay.LocalRollingOriginBuilder` resolves all stored versions at exact issue time, annotates histories with row availability and reports role provenance selected IDs/digest.
- `calibration.replay_cases` resolves supplied event version rows at each case origin.
- `ml_features` `_role_event_member` uses selected availability/revision/body hash/quality; unverified documented/legacy claims map to non-authoritative `unknown` with explicit labels; stored selected revision ID maps to `roleEvents:<revisionId>`, derived trades keep historical member identity while exposing event-level revision/source metadata; `_role_events_features` uses availability and skips missing-time events; `_ROW_META_KEYS` strips revision metadata from body digests (preserving existing fixture hashes). `ml_minutes.load_role_event_cap_events`/`find_applicable_cap` load sidecar versions read-only and enforce availability intervals/superseded versions.
- `__main__.py` adds `--observed-at`, `--recorded-at`, `--source`, `--verified-backdated` to existing `role-event` CLI and passes them to service.

Schema/API summary: new tables `role_event_versions`, `role_event_conflicts`, `role_event_rejections`, `role_event_migrations`; existing `role_events` 5-column table unchanged; additive API options/result fields and additive response provenance fields.

## 4. Shared contract, fixture and manifest

Shared root: `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-goal-corrective-c-shared-20261223-180348`

| Shared path | Size | SHA-256 |
| --- | ---: | --- |
| `contract/c17-role-event-revisions.md` | 14,420 | `58f60bc6cd48e1133b12a2391a4a60757f8de6d46abe2b95b862dae8c9a020f3` |
| `contract/c17-role-event-revisions.json` | 6,596 | `31169918043cc88ae1c609a51c61b545b3b33e5b0d0f820f7d2dc536958a6e8a` |
| `fixtures/c17/role_event_revision_fixture.json` | 65,744 | `792a9cbb2b98b944443cd551d6bf5912fd0e324169671db1fbec56175956e4f2` |
| `manifest/c17-role-event-revisions.json` | 1,606 | `0c546972c423468eb0da7c7889bfa212fd7575ec0c07397425e0f08bab462a6d` |
| `manifest/c17-role-event-revisions.json.sha256` | 96 | `194f415206a639034183d32cf837fff16bb86d8893e38df6c6f7267d54a660eb` |

Manifest sidecar verify: `sha256sum -c c17-role-event-revisions.json.sha256` → `c17-role-event-revisions.json: OK`. Fixture contains four deterministic synthetic scenarios (`same_key_restriction_correction`, `observation_boundaries_errors_legacy`, `consumer_weekly_role_floor_timeline`, `derived_team_change_corrected_appearance_revision`) with exact inputs/expected revision IDs, bodies, cutoffs, provenance/digest, consumer aggregates and derived-trade availability. Synthetic contract-only; never real evidence or model authority.

## 5. Verification commands and results

Pinned environment: `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python` with `OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1`.

- `python -m py_compile fantasy_projections/role_events.py fantasy_projections/service.py fantasy_projections/replay_origin.py fantasy_projections/form.py fantasy_projections/player_outputs.py fantasy_projections/player_schedule.py fantasy_projections/revision_store.py fantasy_projections/form_replay.py fantasy_projections/calibration.py fantasy_projections/ml_features.py fantasy_projections/ml_minutes.py fantasy_projections/__main__.py fantasy_projections/test_role_event_revisions.py` → exit 0 (`PY_COMPILE_OK`).
- Focused targeted command from track root:
  `python -m unittest fantasy_projections.test_role_event_revisions fantasy_projections.test_replay_origin fantasy_projections.test_form_replay fantasy_projections.test_input_retention fantasy_projections.test_ml_replay_runner fantasy_projections.test_ml_origin_universe -q`
  → **Ran 94 tests in 43.368s — OK (skipped=1)**.
- Earlier targeted groups also passed: `test_form test_history_window test_input_retention test_origin_identity test_origin_feature_audit` (97 tests OK skipped=1), `test_replay_origin test_form_replay test_ml_features test_thresholds` (95 tests OK), `test_ml_minutes test_ml_replay test_role_event_revisions` (62 tests OK).
- Full suite from track root:
  `python -m unittest $(ls fantasy_projections/test_*.py | sed 's#/#.#g; s#\.py$##')`
  → **Ran 1172 tests in 751.827s — OK (skipped=7), exit 0** (log `/tmp/opencode/c17-full-suite-2.log`, removed after verification).
  - Initial full run exposed 6 track-permission failures/errors because the copied baseline `implementation/` tree was read-only (fixed only in track via `chmod -R u+w implementation`, matching B01's track-only discipline) and one hash regression because new private `_revision_id` metadata was not stripped by `ml_features._ROW_META_KEYS`; both fixed and the full suite rerun passed all 1172 tests.
- Restored-DB migration-twice regression included in `test_role_event_revisions` (`test_restored_db_migration_twice_preserves_legacy_rows_and_notes`): restored copy of baseline + 2 synthetic legacy `role_events` rows, first `connect` migration copies both preserving original bytes/notes, `role_event_versions` legacy rows/provenance/empty observed time, `role_event_migrations=1`, `PRAGMA integrity_check=ok`, `foreign_key_check=[]`; second open + explicit `role_events.migrate` returns `applied=False, legacyRowsImported=0` with identical sidecar rows and 1 migration audit; baseline DB hash rechecked unchanged.
- CLI/API regression included in `test_role_event_revisions`: normal `python -m fantasy_projections --db <tmp> role-event ... --observed-at ...` initial/correction success, earlier/later origin selection, same-time conflict CLI non-zero JSON error; `service.add_role_event`, `service.player_history`, `EvidenceIndex.evidence` and `EvidenceIndex._role_events_at` exercised; `test_form`/`test_projections` HTTP history/lookup regressions passed.
- Baseline invariant: `sha256sum data/player-projections.sqlite3` (track symlink target) = `0b3f8b7a8205bc03312904da81fcfafc675606450a8d447ca5ff39330f621987` before and after all verification; baseline `sha256sum -c MANIFEST.sha256` = 306 entries OK; baseline DB byte hash unchanged.
- Patch apply check: copied frozen baseline `fantasy_projections/` to `/tmp/opencode/c17-patch-repo`, `git apply --check implementation/goal-corrective-c17-patch-20261223-210923.diff` → OK.

## 6. Limitations, real evidence and blockers

- All verification is synthetic/temporary-database contract testing. The frozen baseline database has `role_events=0`; no real documented role/restriction events, real historical import/observation vintages, independently verified publications or real weekly/role/HMM/calibration cohorts exist here. Real-model effect and release-gate evidence remain absent; no claim of predictive improvement is made.
- Real baseline rows remain untouched; no main-data migration/refresh/fit was run. Reviewer real runs on genuine inputs remain required as recorded in the active plan.
- C17 changes retention schema semantics only as a contract handoff; no pruning/expiry policy change or `input_retention` registry edit was made. C22 must integrate UTC-instant ordering/protection for `role_event_versions` as documented (pruning remains off by default).
- No candidate activation, scoring/default parameter change, Lock-In rule change, Doubtful/Out handling change, Sleeper bonus change, refresh behavior change or raw PBP persistence was made.

## 7. Integration / consumer handoff

- **C01 (source identity/completeness):** consume selected role-event `revisionId` (`roleEvents:<revisionId>` in `_role_event_member` for stored versions; derived trades retain historical member identity with event-level `revisionId`/`sourceRevisionId`), `bodySha256`, `availableFrom`/`availableUntil`, `observedAt`, `verified`, `evidenceQuality`, `provenanceStatus`. `sources.roleEvents` exposes `eventVersions`, `selectedEventRevisionIds`, `selectedEventVersionDigest`, quality counts and unknown diagnostics. Ordinary user `knownFrom` alone and migrated legacy rows are non-authoritative (`documented_claim_unverified` → `unknown` with `ROLE_EVENT_CLAIMED_PUBLICATION_UNVERIFIED`); missing-time rows are excluded with `ROLE_EVENT_KNOWN_FROM_MISSING/UNKNOWN_LEGACY`; explicit verified sources only set `verified_publication`. No extra coaching data required.
- **C08 (injury context):** unaffected; no shared hunk overlap beyond `EvidenceIndex`/service functions. Keep C08 injury selection independent; role event resolver only supplies role evidence.
- **C10b (released calibration origin context):** resolve events per case origin via `role_events.resolve_model(db, origin)` or `resolve_rows(all_version_rows, origin)`; do not filter only by claimed `knownFrom` or reuse refresh-origin selected versions for earlier origins. `resolve_origin_membership`/derived trade availability and `calibration.replay_cases` now use shared availability semantics.
- **C11 (prefix-fit cache identity):** include `sources.roleEvents.selectedEventVersionDigest` (and selected revision IDs/body hashes for consumed events) in prefix/block caches; digest stable when a future correction only closes an older interval, changes when selected version identity/body/availability start changes; include in negative/failed cache entries too.
- **C15b (weekly/role aggregates):** use restrictions selected at snapshot/case cutoff (already wired through `service.player_history` → `model.history`/`player_outputs`); normalized restriction entries carry additive version/availability/provenance metadata. Exclude future-known corrections from qualifying weeks, floor reference and role comparison; unknown-time legacy events are never authoritative restrictions. Preserve existing response keys and local notes.
- **C22 (retention UTC):** `role_event_versions` is authoritative append-only revision store with entity key `(player, effective_date, event_type, claimed_known_from)`, half-open `known_from`/`known_until`, canonical UTC, body hash/revision ID; `role_events` legacy projection/notes must be preserved. Integrate UTC instant sorting, retention/protection of needed intervals and expiry audit; keep pruning off by default. C17 made no retention code changes.

## 8. Cleanup

After verification, temporary `/tmp/opencode/c17-*` probe/migration/apply-check files and track `__pycache__` artifacts were removed; shared contract/fixture/manifest and track report/patch remain. Baseline/plan/main/shared existing files untouched; track data symlink remained read-only.
