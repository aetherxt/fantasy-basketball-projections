# Corrective A13b — Durable feature revisions, cutoff readers and proxy provenance

UTC delivery timestamp: `2026-12-21T19:00:06Z`
Track: `fantasy-projections-track-goal-corrective-a13b-20261221-022627`
Baseline: `fantasy-projections-baseline-goal-corrective-20261221-022627`
Status: implementation + synthetic acceptance tests complete; shared baseline/report artifacts unchanged; no experimental candidate activated.

## 1. Scope and baseline integrity

Owned slice: append-only compact revisions for **closing evidence**, **opportunity features**, and **advanced player/team features**, a shared as-of resolver used by current/lookup/rolling/replay readers, explicit observation-vs-proxy and legacy labelling, conflict/rejection/expiry audit, additive idempotent migration, deterministic synthetic correction fixtures, and focused handoff patch.

Read-only inputs used: baseline source/tree, baseline SQLite DB (copied to `/tmp/opencode/a13b-*` for any write/migration test), A13a report/patch, A11b report, and the shared A01a `pit-cutoff-contract-1.json`. No baseline files or DB were modified.

Baseline DB identity (re-verified after all work):

- `data/player-projections.sqlite3` size `77,225,984` bytes
- SHA-256 `28b9d07a1a2c5fe6a1c858c5ba2374b116fd650cbea5a48286b108bc3926a1c7`
- Baseline feature table counts: `closing_evidence=0`, `opportunity_features=0`, `player_advanced_features=0`, `team_advanced_features=0`
- Baseline preserved row counts observed on temp copy: `appearances=42,546`, `appearance_revisions=70,010`, `team_games=3,224`, `snapshots=10`, `inputs=11`
- Baseline snapshots-content SHA-256: `573efe565aca521c87238594240ef63e42da86d7407a27575030f443ee5f90c1`

Dependency: A13a patch (handoff order: apply A13a first, then A13b):
`goal-corrective-a13a-patch-20261221T102318Z.diff` SHA-256 `3e51670caef800ed1577a990235464d2764c11ef8812638f29a3b7185aefd06f`.
A13b migration/readers do not import or require A13a tables; the integrated A13a+A13b tree was tested with the full suite.

## 2. Schema, migration and API

### New module

`fantasy_projections/feature_revisions.py` (self-contained; no import of baseline feature modules at module import time):

Schema (additive sidecar tables; physical legacy table schemas are untouched):

- `feature_revisions` — `WITHOUT ROWID`, PK `(kind, game, subject, feature_version, source, definition_key, available_from)`. Kinds: `closing` (`subject=''`), `opportunity` (team), `advanced_player`, `advanced_team`. Columns include `available_until` (exclusive), `date`, `body_sha256`, deterministic `revision_id`, gzip-JSON canonical `body`, `observed_at`, `computed_at`, `available_basis`, `evidence_quality`, `legacy`, `retrospective_approximation`, `verified_backdated`, `source_revision`, `recorded_at`. Indexes on `(kind, game, subject, feature_version, source, available_from)` and `(kind, date)`.
- `feature_revision_conflicts` — same-canonical-timestamp differing bodies (both body blobs, digests, sources, resolution, detail, recorded_at).
- `feature_revision_rejections` — unverified backdated imports (incoming body/digest, source, current version, reason, detail).
- `feature_revision_expirations` — explicit opt-in pruning expiration audit (revision, interval, digest, reason, pruned_at).
- `feature_revision_coverage` — first known/available, latest available, legacy/proxy indicators per logical `(kind, game, subject, feature_version, source, definition_key)`; retained after expiry so historical loss is explicit.
- `feature_revision_definitions` — definition-key provenance summary (feature version, source, provider, rowType, units, denominator/value keys).
- `feature_revision_migrations` — ledger version `1`, name `a13b_feature_revisions_v1`.

Migration `feature_revisions.migrate(db)` / `ensure_ready(db)`:

- Idempotent, additive, savepoint-protected; second call returns `{"applied": false, "version": 1, "name": "a13b_feature_revisions_v1"}` and writes nothing.
- Backfills existing legacy `closing_evidence`, `opportunity_features`, `player_advanced_features`, `team_advanced_features` rows into nonoverlapping sidecar intervals without changing legacy rows. Legacy rows receive `legacy=1`, explicit `evidence_quality` (`date_level_approximation` for next-day/game-date proxies, `unknown` otherwise), `retrospective_approximation=1`, and never become verified/backdated facts.
- Legacy duplicate timestamps with differing bodies are resolved deterministically during migration and written to `feature_revision_conflicts`.
- `service.connect()` triggers the migration through `advanced_stats.ensure_schema()` (which calls `feature_revisions.ensure_ready(db)` after all base/advanced legacy tables exist). No separate `service.connect` hunk was needed, which keeps the A13b patch cleanly applicable after A13a.

Canonicalization / identity / classification:

- Timestamps normalized to canonical aware UTC `+00:00`; equivalent `Z`/offset spellings are the same instant; explicit reader cutoffs are exact instants, date-only reader cutoffs cover the whole UTC day (`reader_cutoff`); writer date-only values resolve to UTC midnight.
- Semantic body digest strips reader-injected metadata (`revisionId`, `evidenceQuality`, `availabilityBasis`, `legacyEvidence`, `retrospectiveApproximation`, `verifiedBackdated`, `_availableFromStored`, interval keys) and ignores trace-only `computedAt`/`observedAt` for identity, so exact re-imports/idempotent updates retain one immutable revision/body. Stored bodies keep canonical timestamps.
- `revision_id = frev-<sha256(kind|game|subject|feature_version|source|definition_key|available_from|digest)[:24]>`.
- `definition_key` is derived from feature version/source/provider/units/denominator keys/value keys (or explicit `definitionKey`), keeping differing source definitions supplied at the same timestamp distinct instead of overwriting them.
- New availability classification:
  - next-day-noon proxy → `availableBasis=next_day_default_proxy`, `evidenceQuality=date_level_approximation`, `retrospectiveApproximation=true`;
  - game-date-or-earlier availability → `game_date_or_earlier_proxy`, date-level approximation/retrospective;
  - explicit later observation/correction availability (or a changed body whose omitted/default proxy availability is paired with a later `observedAt`, or later `computedAt` when availability was omitted) → saved at the actual observation/correction time, `explicit_revision_availability`, `recorded_observation`, non-retrospective;
  - verified backdated vintage (`verified_backdated=True` or verified source names `verified_backdated`, `verified_source_vintage`, `verified_backdated_source`, `verified_publication`) → `verified_source_vintage` / `verified_source_artifact` (or verified publication), `verifiedBackdated=true`, non-retrospective. When a verified source-name marker is passed but the feature already carries its own source, the marker acts as verification evidence and does not split provenance into a new source bucket.
- Writer behavior (`save_feature_revisions`):
  - validates/prepares the whole batch and plans interval changes before mutating; conflict/rejection batches write audit rows and raise before any sidecar/legacy revision mutation (wrapper commits the audit row when it owns the transaction).
  - exact duplicate (same key/definition/source/canonical timestamp/semantic content) is unchanged/idempotent.
  - same timestamp differing body raises `FeatureRevisionConflictError` (alias `RevisionConflictError`), writes `feature_revision_conflicts`, never overwrites issued evidence.
  - strictly older observation raises `FeatureBackdatedRevisionError` (alias `BackdatedRevisionError`) and writes `feature_revision_rejections` unless verified; verified backdated inserts into its matching interval (`available_from` sorted) and closes the predecessor at the new start without replacing a newer current version.
  - forward correction closes the predecessor interval (`available_until = new available_from`) and opens the new interval.
  - new/updated rows update `feature_revision_coverage` and definitions; current single-row legacy tables (`opportunity_features`, `closing_evidence`) are updated only by the newest accepted logical version (verified backdated rows do not overwrite newer current legacy rows); advanced legacy tables retain all timestamp-keyed rows.
  - raw legacy rows inserted after migration are visible to resolver fallback and are included in writer conflict/backdate planning; if superseded, they are materialized into the sidecar with a closed interval.
- Resolver API (`FeatureRevisionResolver`, `resolve_feature_at`, `feature_history`, `feature_coverage`, `feature_expired_history`, `resolved_feature_series`, `coverage_report`):
  - resolves one eligible version per logical entity/source/definition (`available_from <= cutoff` and `cutoff < available_until`), returning statuses `available`, `future_unknown`, `expired`, `missing` plus reason (`first_known_after_as_of`, `historical_revision_expired`, `no_evidence`).
  - supports optional `source`, `definition_key`, `all_sources`, version filters; default consumer loaders pick one deterministic latest eligible row per logical game/entity/feature so current/historical consumers see consistent rows.
  - returns bodies with injected metadata: `availableFrom`, `availableUntil` (when closed), `evidenceQuality`, `availabilityBasis`, `legacyEvidence`, `retrospectiveApproximation`, `verifiedBackdated`, `revisionId`, `bodySha256`, `observedAt`, `computedAt`, `sourceRevision`; advanced adds `_availableFromStored` for compatibility.
- Expiry helpers: `expire_advanced_legacy_rows`, `expire_sidecar_where` record expiration audit, delete matching sidecar rows, preserve coverage so readers report `expired` rather than silently missing; `prune_advanced_features(apply=True)` and explicit `prune_stale` use these. Normal refresh does not prune feature sidecars.
- Audit helpers: `record_exception_audit`, `has_exception_audit`, `is_feature_revision_error`. `service._record_feature_revision_import_error` re-persists an audit row after a season-savepoint rollback (A13a integration) or, when the writer's audit row is still in a standalone transaction, rolls back partial season writes before re-recording/committing the audit.

## 3. Files and functions changed

- **`fantasy_projections/feature_revisions.py`** (new, 2,645 lines): constants, exceptions, UTC/digest/identity/definition helpers, schema/migration/backfill, conflict/rejection/expiry audit, batch planner/writer/legacy sync hooks, resolver/status/coverage/history APIs, expiry helpers.
- **`fantasy_projections/advanced_stats.py`**:
  - imports `feature_revisions`; `ensure_schema` runs `feature_revisions.ensure_ready(db)` after creating legacy tables (normal `service.connect` entry point);
  - `store_player_features` / `store_team_features` delegate to `save_feature_revisions` with legacy writer `_advanced_legacy_writer` (keeps `ADV1` bodies and returned row counts);
  - `load_player_features` / `load_team_features` / `_load_records` read via `_resolved_advanced_records` (shared resolver, optional source/definition/all_sources), `load_all_revisions` uses resolver history; added `load_player_feature_history`, `load_team_feature_history`;
  - `_load_latest_game_records` uses the shared resolver while preserving `unavailableAtOrigin.excludedRecordRevisions` counting; rolling/lookup/profile/replay therefore use the same intervals as current/historical lookups;
  - `extract_advanced_features` explicit `prune_stale` removes legacy rows and records sidecar expiry;
  - `audit_database` adds `featureRevisionStore` coverage/conflict/rejection/expiry report;
  - `lookup_player` recent game summaries include evidence/proxy/revision metadata;
  - `prune_advanced_features(apply=True)` expires matching sidecar revisions and writes expiration audit before deleting legacy rows; dry-run unchanged and default refresh never calls it.
- **`fantasy_projections/opportunities.py`**:
  - imports `feature_revisions`; `store_features` adds optional `verified_backdated`, `source`, `available_basis`, `evidence_quality`, `retrospective_approximation`, `definition_key`, `commit` kwargs, delegates to sidecar writer, preserves legacy raw columns/row counts and `replace=False` IGNORE semantics;
  - `load_features` reads shared resolver with source/definition/all_sources support, preserves team/opponent filters and legacy missing-table behavior; added `load_feature_history`, `resolve_feature`;
  - `extract_archive_features` no longer deletes season history for a normal re-import; a tighter cutoff deletion is explicit and records sidecar expiry.
- **`fantasy_projections/service.py`**:
  - imports `feature_revisions`; `_save_closing_evidence` now appends revisions with unchanged-core idempotence, keeps one current legacy `closing_evidence` row, records `observedAt`/`availableFrom` at issued UTC, does not overwrite newer current with a verified backdated vintage; added optional verification/provenance kwargs;
  - added `load_closing_evidence`, `closing_evidence_history`, `_record_feature_revision_import_error`, `_closing_feature_revision_report`;
  - `_import_archive` catch path preserves feature conflict/rejection audit (minimal-context patch hunk compatible with baseline and A13a-applied tree);
  - `closing_audit` output adds `featureRevisions` coverage summary; existing legacy current counts/evidence fields unchanged.
- **`fantasy_projections/replay_origin.py`**:
  - `opportunity_features_at` reports `authoritativeRows`, `retrospectiveApproximationRows`, `legacyRows`; `strictPointInTime` is false when any proxy/legacy/non-authoritative row is present and status distinguishes `available_retrospective_proxy` / `available_authoritative`; empty behavior preserved. No default forecast/odds/optimal path changed.
- **`fantasy_projections/fixtures/a13b_feature_revisions_correction_fixture.json`** (new): synthetic-only versioned correction fixture manifest (`fixtureVersion a13b-feature-revisions-fixture-1`, `contractVersion a13b-feature-revisions-1`) covering opportunity/advanced/closing corrections, proxy/legacy labels, backdated rejection/acceptance and same-timestamp conflict; test reads and validates expected as-of results.
- **`fantasy_projections/test_feature_revisions.py`** (new, 848 lines, 13 tests): opportunity v1-before-v2/history intervals; advanced player+team 15-before-30; late closing correction/current+history/audit; same-timestamp conflict/UTC equivalence/idempotence/batch conflict; verified vs unverified backdated; additive twice-run migration with legacy labelling and preserved snapshots; restored DB current/historical reads; missing/future/DNP/proxy metadata distinction; raw legacy closing fallback; source/definition provenance; prune expiry/coverage/replay metadata; archive-import conflict rollback/audit durability; fixture manifest contract check.

## 4. Reproduction before/after (synthetic, temp DBs only)

Script: `/tmp/opencode/a13b-repro.py` SHA-256 `83664c1df1b0a02ab54ef2d2be35e62a15bc6358df57bd7353deac6ff822c5a5`.
Before output SHA-256 `c38379a4e706dfaff22f712bfffbf414ce1ec32cccf244bcadb002707830d998` (frozen baseline `PYTHONPATH`); after output SHA-256 `f35a1297a7f50fb649d8774ecf903f7b8929d3c29d99359062fef9e4269e8fbf` (track `PYTHONPATH`).

| Case | Before (frozen baseline) | After (A13b) |
| --- | --- | --- |
| Opportunity v1 Dec 2, v2 Dec 5; `load_features(as_of=Dec 3)` | visible before v2: `["g1"]`; after v2: `[]` (v1 removed) | before `["g1"]`; after v2 as-of Dec 3 `["g1"]`, as-of Dec 6 value `30.0`; raw legacy current available_from Dec 5; sidecar history intervals `[Dec2,Dec5)`/`[Dec5,∞)` |
| Advanced usage 15 (Dec 11 availability) → 30 (observed Dec 13); `as_of Dec 12` | before correction `15.0`; after correction `30.0` at Dec 12 and Dec 14 (Dec 12 mutated; one overwritten row available_from Dec 11) | before `15.0`; after correction Dec 12 still `15.0`, Dec 14 `30.0` at Dec 13 availability; two legacy rows with both intervals preserved |
| Closing reconciled Dec 2 → rejected Dec 3 | only legacy current row rejected; no feature revision history table; earlier query would return rejected/only current | as-of Dec 2 returns reconciled, as-of Dec 3 returns rejected; legacy current row count 1 rejected; sidecar history count 2 with interval closed at Dec 3 |
| Proxy flags on default next-day feature | `availableFrom`, `evidenceQuality`, `availabilityBasis`, `retrospectiveApproximation`, `legacyEvidence` all `null` | `availableFrom=2026-12-02T12:00:00+00:00`, `availabilityBasis=next_day_default_proxy`, `evidenceQuality=date_level_approximation`, `retrospectiveApproximation=true`, `legacyEvidence=false` |

## 5. Exact commands and results

Pinned Python used for every command:
`/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python`
with `OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2`, run from the track directory with `PYTHONPATH="$TRACK"`.

Compile check:

```sh
python -m py_compile fantasy_projections/feature_revisions.py fantasy_projections/opportunities.py \
  fantasy_projections/advanced_stats.py fantasy_projections/service.py fantasy_projections/replay_origin.py \
  fantasy_projections/test_feature_revisions.py
# PY_COMPILE_OK
```

Targeted acceptance tests:

```sh
python -m unittest -v fantasy_projections.test_feature_revisions
# Ran 13 tests ... OK
python -m unittest fantasy_projections.test_feature_revisions fantasy_projections.test_advanced_stats \
  fantasy_projections.test_form.ClosingBackfillTest \
  fantasy_projections.test_projections.JointAndOpportunityTest.test_opportunity_storage_version_metadata_and_point_in_time_filtering \
  fantasy_projections.test_projections.RetentionTest.test_closing_audit_cli_and_api_return_versioned_diagnostics
# Ran 40 tests ... OK  (verified on frozen baseline+patch and on A13a+patch trees)
```

Full suite (all 18 test modules, track):

```sh
python -m unittest fantasy_projections.test_advanced_stats fantasy_projections.test_feature_revisions \
  fantasy_projections.test_form fantasy_projections.test_form_replay fantasy_projections.test_lead_calibration \
  fantasy_projections.test_ml_components fantasy_projections.test_ml_components_real fantasy_projections.test_ml_counts \
  fantasy_projections.test_ml_direct fantasy_projections.test_ml_ensemble fantasy_projections.test_ml_features \
  fantasy_projections.test_ml_forest fantasy_projections.test_ml_minutes fantasy_projections.test_ml_replay \
  fantasy_projections.test_ml_shooting fantasy_projections.test_projections fantasy_projections.test_replay_origin \
  fantasy_projections.test_thresholds
# Ran 480 tests in 48.430s — FAILED (failures=1, errors=1)
```

The only two failures are pre-existing environment/baseline gaps (verified identically against frozen baseline source):

1. `test_form_replay.ReplayRunnerTest.test_run_replay_short_circuits_unavailable_holdout_without_fitting`: missing predeclaration manifest (`predeclaration.sha256Matches == false`).
2. `test_ml_components_real.RealComponentsIntegrationTests.setUpClass`: missing copied Part II fitted head artifacts under `implementation/artifacts/part2/...`.

Integrated A13a+A13b tree (A13a patch applied first, then A13b handoff patch): same full-suite command -> `Ran 480 tests in 50.326s — FAILED (failures=1, errors=1)` (same two pre-existing failures); targeted 40 tests -> `OK`.

Patch application verification (fresh temp git trees built from frozen baseline):

```text
git apply --check goal-corrective-a13b-patch-20261221T190006Z.diff   # frozen baseline: BASE_OK
git apply A13a.patch && git apply --check A13b.diff                  # A13a-applied tree: A13A_THEN_A13B_OK
```

Migration/disk/restored-DB measurement on temp copy `/tmp/opencode/a13b-baseline-copy.db` via `service.connect` (`feature_revisions.migrate` runs via advanced schema ensure), then explicit second `migrate` and reconnect:

```text
before_size 77,225,984 bytes; after close/checkpoint 77,279,232 bytes (+53,248 bytes = +13 x 4096-byte pages; transient WAL during connect ~181 KiB)
before_counts = after_counts = {appearances: 42546, appearance_revisions: 70010, team_games: 3224, snapshots: 10, inputs: 11, closing_evidence: 0, opportunity_features: 0, player_advanced_features: 0, team_advanced_features: 0}
snapshots content hash before == after == reopen: 573efe565aca521c87238594240ef63e42da86d7407a27575030f443ee5f90c1 (10 rows)
migration ledger rows after connect/reconnect: 1 (version=1, name=a13b_feature_revisions_v1, legacyRows=0, conflicts=0, all kind rows=0)
second migrate: {"applied": false, "version": 1, "name": "a13b_feature_revisions_v1"}; feature_revisions count unchanged
PRAGMA quick_check: ok
```

Fixtures/hashes:

```text
fixture manifest a13b_feature_revisions_correction_fixture.json (ce9a6064f577625001efc3dfc016b4e926884a3ae2ff6c07f2b903f01c97b9a2)
fixtureVersion a13b-feature-revisions-fixture-1 / contractVersion a13b-feature-revisions-1
feature_revisions.py c0ad503c5ca649f6f989c4f39593e197e95563ce25c73cb1d0d9e10947fc9167
test_feature_revisions.py 989513da7c3c1a8dde7acf8a5f10e007389d64f7639052532813fd1598e79986
patch goal-corrective-a13b-patch-20261221T190006Z.diff 21a7605d7f9d08c741d5c16fd08f2e302df7db2c7104d380e9b2da6dadc02394
modified file hashes: advanced_stats.py 6299cbc2cf5e2eb3753cb0c1973ed614e65e1143fdeb0770c70c8e487c673373;
  opportunities.py 2fa9dc217de6a8729305bf5a1b1278d09979e67256a08f1bd04ba02fa03b194a;
  replay_origin.py 6f506c5d76efdf3a0288fb86fdd7d4ee09941b92ebf661031b49e5432cd37995;
  service.py af37aff397df3b8d34072631d017825cc9c24f01a5b4b33479b9e27a75a43fb9
baseline DB SHA-256 28b9d07a1a2c5fe6a1c858c5ba2374b116fd650cbea5a48286b108bc3926a1c7
```

Patch file list (only A13b slice; no `implementation/`, data, or `__pycache__`):

```text
fantasy_projections/advanced_stats.py
fantasy_projections/feature_revisions.py
fantasy_projections/fixtures/a13b_feature_revisions_correction_fixture.json
fantasy_projections/opportunities.py
fantasy_projections/replay_origin.py
fantasy_projections/service.py
fantasy_projections/test_feature_revisions.py
```

## 6. Disk footprint, coverage, expiry and irrecoverable gaps

- Empty-schema A13b migration footprint on the real baseline DB copy: **+53,248 bytes** (13 pages) after SQLite checkpoint; transient WAL during `service.connect` was ~181 KiB; no bulk data copied, raw PBP remains temporary-only. Synthetic revision rows are compact gzip-JSON bodies; no raw feed storage added.
- Coverage/expiry: `feature_revision_coverage` records first-known/first-available/latest-available, legacy and proxy flags per source/definition group; `feature_revision_expirations` records explicit pruning losses. `resolve_feature_at`, `feature_coverage(as_of=...)` and `feature_expired_history` return `expired` / `historical_revision_expired` instead of silently treating a pruned revision as verified evidence; `replay_origin` does not claim authoritative strict point-in-time provenance when proxy/legacy rows are present. Explicit `prune_advanced_features(apply=True)` and explicit `prune_stale` remove sidecar history and preserve expiry audit; dry run and default refresh do not prune feature revisions.
- Normal refresh / retention: no automatic feature pruning or refresh trigger added; manual explicit refresh only; rolling 24-snapshot window logic untouched; historical feature sidecar survives snapshot window rollover. A13c owns deeper compact retention/archival choices and can call the expiry helpers or preserve sidecars with frozen manifests.
- Irrecoverable historical gaps: the shared baseline DB contains **zero** closing/opportunity/advanced feature rows and legacy physical schemas previously retained only one key/current row (opportunity/game-team-version, closing/game-version) or overwrote same availability keys (advanced). Therefore any earlier feature corrections that occurred before A13b against those legacy stores are already irrecoverable; migration can only label whatever rows exist as legacy retrospective approximations and cannot fabricate prior intervals. The baseline DB's appearance/team revision history remains in A13a tables unchanged. No real feature rows existed to backtest feature-history recovery; all acceptance fixtures are explicitly synthetic and not real evidence.
- Default forecasts, Lock-In odds, optimal features, and experimental candidate activation are unchanged; feature readers remain explanatory/audit/replay inputs only.

## 7. Apply, integration and handoff instructions

Apply order: integrate A13a patch first, then A13b patch against the frozen baseline:

```sh
git apply implementation/goal-corrective-a13a-patch-20261221T102318Z.diff
git apply implementation/goal-corrective-a13b-patch-20261221T190006Z.diff
```

In the integrated tree, `service.connect()` runs base schema, lock-in/schedule/retention schema, `advanced_stats.ensure_schema()` (which now runs `feature_revisions.ensure_ready`/migration), then A13a `revision_store.migrate`, then commits. A13b migration is independent of A13a tables; if integrating into a different branch, retain the call to `feature_revisions.ensure_ready` after advanced schema creation and preserve A13a's migration ordering.

Handoff notes:

- **A02b / origin & cutoff consumers**: use `feature_revisions.resolve_feature_at`, `feature_coverage(as_of=...)`, `feature_expired_history`, and `feature_history`; canonical UTC timestamps align with A01a contract; legacy/proxy rows are labelled (`evidenceQuality`, `availabilityBasis`, `legacyEvidence`, `retrospectiveApproximation`) and should be excluded from authoritative point-in-time gates/replay claims unless explicitly allowed.
- **A01b / cutoff contract & CI**: A13b contract version `a13b-feature-revisions-1`; fixture manifest `fixtures/a13b_feature_revisions_correction_fixture.json` version `a13b-feature-revisions-fixture-1` (synthetic, non-evidence); migration ledger name `a13b_feature_revisions_v1`; status/reason tokens (`available`, `future_unknown`, `expired`, `missing`, `first_known_after_as_of`, `historical_revision_expired`, `no_evidence`) are stable for validation gates.
- **A14a / comparison & replay runner**: consume resolved series/history through `feature_revisions` or the updated `opportunities`/`advanced_stats` loaders (same resolver for current, historical, lookup, profile and replay); report `expired`/proxy evidence explicitly rather than treating missing history as observed; default model/odds paths remain untouched.
- **A13c / retention**: feature sidecars are not pruned by normal refresh; `prune_advanced_features` and `prune_stale` record expirations. Deeper retention/archival should preserve `feature_revisions` rows for frozen manifests or use `expire_*` helpers and surface coverage/expiry through the resolver; do not delete sidecar rows without an expiration audit.

Temporary `/tmp/opencode/a13b-*` work files were used for copies/tests/measurements only and are cleaned before handoff; no production DB or baseline data was written.
