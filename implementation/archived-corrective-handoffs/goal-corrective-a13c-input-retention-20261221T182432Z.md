# A13c — Input retention and reproducibility (lossless compact replay history)

**Status:** Complete, isolated-track slice; no activation and no default/scoring/constraint changes.
**UTC handoff timestamp:** `2026-12-21T18:24:32Z`
**Track:** `fantasy-projections-track-goal-corrective-a13c-20261221-022627`

## Handoff artifacts and apply order

1. **Base:** frozen baseline `fantasy-projections-baseline-goal-corrective-20261221-022627` **plus A13a** handoff patch
   `fantasy-projections-track-goal-corrective-a13a-20261221-022627/implementation/goal-corrective-a13a-patch-20261221T102318Z.diff`
   (sha256 `3e51670caef800ed1577a990235464d2764c11ef8812638f29a3b7185aefd06f`).
2. **Apply A13c after A13a:**
   `goal-corrective-a13c-patch-20261221T182432Z.diff`
   (sha256 `9bde694e47a546ee17d230d4be6bb1afe1a7c9d7b605620f020c6c0314ade628`,
   4,153 lines, 6 files, +4,019 / −18 lines against baseline+A13a).
3. **Not delivered yet:** A13b feature-revision writers/store. A13c provides the lossless retention schema, generic discovery/registry contract and coordination rules below; no A13b table is required for this patch to apply or pass tests.

```
git apply --check <a13a-patch>
git apply <a13a-patch>
git apply --check <a13c-patch>
git apply <a13c-patch>
```

The patch contains only the A13c slice:

* `fantasy_projections/input_retention.py` (new)
* `fantasy_projections/test_input_retention.py` (new)
* `fantasy_projections/service.py` (A13c migration hook; refresh-retention doc note)
* `fantasy_projections/retention.py` (documentation and A13c wrapper exports only)
* `fantasy_projections/__main__.py` (separate opt-in maintenance flags and read-only dry-run/coverage path)
* `fantasy_projections/replay_origin.py` (expired compact-input provenance and strict-PIT flag propagation)

Verification: applied check on a fresh baseline copy + A13a + A13c produced a byte-identical `fantasy_projections/` tree to the tested work tree.

## Root cause reproduced (before/after A13a+A13c)

On a temp copy of the **pre-A13a frozen baseline source** (`service._apply_refresh_retention` still called `scorecard.prune_appearance_revisions` on every refresh):

* Saved appearance `pts=25` known `2026-12-11`, then `pts=30` known `2026-12-15` (`appearance_revisions` had 1 earlier version).
* Inserted one retained snapshot `2026-12-15T00:00:00+00:00`; ran `_apply_refresh_retention(..., retention_days=None)` (draw pruning off, snapshot count 1 ≤ 24).
* Result: `appearance_revisions` **1 → 0**, snapshots 1. The refresh silently destroyed the only prior box-score vintage even though no snapshot/draw window required deletion.

On the same fixture with baseline + A13a + A13c: `appearance_revisions` stays **1**, `source_revision_expirations` stays 0, snapshots stay 1, and `revision_store.resolve_at(appearance, g1, p1, 2026-12-12T12:00:00+00:00)` returns `status=available` (the old 25-point body). A13a removed the `prune_appearance_revisions` call from refresh; A13c keeps historical compact-input expiry on a completely separate, explicit opt-in path and leaves the legacy helper untouched for direct callers.

## Implementation

### 1. Lossless default and separate retention paths

`service.connect()` now runs `revision_store.migrate()` then `input_retention.migrate()` (idempotent ledger `a13c_input_retention_v1`) and creates:

* `compact_input_expirations` — append-only per-version expiry audit (kind, table, entity key/label, version key, valid-until, event date, preserved first-known, semantic body sha256, body bytes, reason, run id, expiry timestamp, JSON detail)
* `compact_input_pins` — persistent explicit protection pins
* `input_retention_runs` — applied-run summary (scope, cutoff, pin fingerprint, totals)
* `input_retention_migrations` — migration ledger

Normal refresh `_apply_refresh_retention` still only runs existing opt-in **draw** maintenance, rolling **24-snapshot** pruning, and existing form-state cleanup. It never calls compact-input expiry. Defaults are retained byte-for-byte:

* rolling snapshot window: unchanged (24); snapshots are separate from compact revisions
* raw draw expiry: unchanged (`retention.run_maintenance`, off by default)
* compact input expiry: **off by default**; only `input_retention.expire_compact_inputs(retention_days=...)`, CLI `--input-retention-days`, or `FANTASY_PROJECTIONS_COMPACT_INPUT_RETENTION_DAYS` enables it
* `scorecard.prune_appearance_revisions` legacy function and its tests are unchanged

### 2. Compact-input registry and A13b contract

Built-in descriptors cover:

| kind | table | strategy | expirable by default | notes |
| --- | --- | --- | --- | --- |
| `appearance` | `appearance_revisions` | explicit `known_from`/`known_until` revisions | yes | A13a sidecars/coverage preserved; syncs `source_revision_expirations` |
| `team_game` | `team_game_revisions` | explicit revisions | yes | same |
| `opportunity_features` | `opportunity_features` | single current row | no | A13b append-only writer not delivered |
| `player_advanced_features` / `team_advanced_features` | same | versioned by `available_from` | yes | `dateAware=false` (availability resolver, not game-date bound) |
| `closing_evidence` | `closing_evidence` | single current row | no | A13b append-only writer not delivered |
| `role_events` | `role_events` | versioned by `known_from` | yes | same-timestamp ties and blank vintages are never deleted |
| `schedule_revisions` | `schedule_revisions` | versioned by `known_from` | yes | body column `payload` |
| `form_states` | `form_states` | derived output | no | existing refresh cleanup unchanged |
| `inputs` | `inputs` | immutable compact inputs/artifacts/manifests | no | retained indefinitely |
| `matchup_week_boundaries` | `matchup_week_boundaries` | immutable | no | — |

**Generic discovery for future A13b tables** (no A13c schema change required):

* any non-builtin table ending `_revisions` with a compact `body` or `payload` column and a version column (`known_from`, `available_from`, `available_at`, `version_start`, `valid_from`);
* explicit validity-end column (`known_until`, `superseded_at`, `valid_until`, `version_end`) → revisions strategy (rows with valid ended interval are candidates; current/NULL/blank-end row protected);
* otherwise versioned by version-column order with PK-derived entity columns; the latest surviving row per entity is never expired, and blank legacy vintages or equal-timestamp ties are retained conservatively;
* candidate names in `REVISION_TABLE_CANDIDATES` map to base feature kinds: `opportunity_feature_revisions` / `opportunity_features_revisions`, `player_advanced_feature_revisions` / `player_advanced_features_revisions`, `team_advanced_feature_revisions` / `team_advanced_features_revisions`, `closing_evidence_revisions` / `closing_feature_revisions` / `closing_revisions`. Feature revision discovery sets `dateAware=false` so availability pin matching never applies an observed-game-date cutoff;
* A13b may alternatively call `register_input_kind({...})` before expiry/coverage and `unregister_input_kind(kind)` for tests; `registry_contract()` publishes the machine-readable convention and `input_kinds()` reports all descriptors.

**A13b coordination requirements:** when A13b lands append-only closing/opportunity/advanced stores, use the `_revisions` naming and schema convention above (compact body, normalized UTC availability/known-from, validity end where revision rows store history, PK including entity identity). Existing single-row tables stay non-expirable until replaced/migrated; no existing body can be silently expired. New feature readers should use the shared as-of resolver and expose expired/missing evidence; A13c replay integration automatically consumes generic expiry audit rows (`<BASEKIND>_HISTORICAL_REVISION_EXPIRED`).

### 3. Protection pins (collected before every expiry)

`collect_protection_pins()` protects versions needed by:

* **Frozen fitted artifacts** in `inputs` parsed via `replay_origin.parse_artifact_record`: `fitCutoff` (end of UTC day, exclusive next-day date bound) and `availableAt`;
* **Frozen manifests** in `inputs` (`manifest:`, `training_manifest:`, `predeclaration:`, `frozen_manifest:`) and JSON files passed via `extra_manifests` / CLI `--input-retention-manifest` (repeatable). Optional `<file>.sha256` sidecar is verified when present; mismatch raises `ValueError`. Supported manifest keys include `origins` (strings or `{origin: ...}` objects), `requiredOrigins`, `asOf`, `origin`, `frozenAt`, `availableAt`, `fitCutoff`, `trainingEnd`, `through`, `validThrough`, `asOfDate`, nested structures (depth ≤ 12). Date-only inclusive cutoff keys pin at `23:59:59Z` with next-day exclusive date bound; timestamp origins pin exactly with next-day refresh-conservative date bound;
* **Retained snapshots** (`snapshots.issued`) — every retained snapshot origin is pinned; snapshot pruning itself still uses the 24-slot policy;
* **Saved scorecard evidence**: `scorecard_inputs`, `scorecard_records`, `scorecard_distribution_evidence`, `scorecard_grade_audit` `issued_at` origins; exact `appearance` revision pins from saved `result_known_from` in `scorecard_records` and `scorecard_grade_audit`; unfrozen grid fallback pins (`gridEvidenceFallback`) at every `_unfrozen_grid_contexts` cutoff whose `scorecard_grid_evidence` is missing (including contexts derived from retained snapshot forecasts), with date bound `cutoff_day`. Existing frozen grids/materialized grid evidence remain authoritative;
* **Saved Lock-In decisions** (`lock_in_decisions`): `forecast_issued_at`, `decision_at`, and timestamp fields decoded from decision payload columns (`odds`, `game_inputs`, etc.);
* **Persistent pins** (`add_protection_pin`, `remove_protection_pin`, `list_protection_pins`) and one-shot `extra_pins`.

Pin matching uses half-open validity `[known_from, known_until)` (pin exactly at `known_from` protects; pin at `known_until` does not) and, for observed game tables (`appearance`, `team_game`), a conservative `dateBound` so only rows the snapshot/artifact could actually have used are protected. Feature/role/schedule/derived tables have `dateAware=false`. Pin summary exposes counts, sources/reasons, timestamp range and `pinsSha256`; applied run stores the pin fingerprint.

### 4. Explicit opt-in expiry (audited, selective, idempotent)

`expire_compact_inputs(db, retention_days=..., now=..., dry_run=..., kinds=..., extra_manifests=..., extra_pins=...)`:

* requires an explicit non-negative finite window (argument/env); absent → `ValueError`;
* cutoff = `now - retention_days`; only historical versions whose validity interval **ended at or before cutoff** and which match **no protection pin** are eligible;
* never deletes current rows, single-row tables, immutable `inputs`, derived `form_states`, or unknown/malformed legacy timestamps;
* `dry_run=True` performs reads only (no schema/migration/audit/deletion). CLI dry-run opens SQLite with `mode=ro`, so an attempted write fails;
* apply migrates if needed, opens a savepoint, writes the `input_retention_runs` row and per-version `compact_input_expirations` audit **before** deleting each row, records A13a `source_revision_expirations` for `appearance`/`team_game`, updates the run summary, releases the savepoint; any error rolls back audit + deletions + run row. Caller commits (CLI commits after maintenance);
* repeated same/empty runs are idempotent (0 expired, 0 new audit rows, another run record);
* reports per-kind and total `candidateRows/Bytes`, `protectedRows` (with reasons/sample), `expiredRows/Bytes`, `bodyBytesBefore/After`, `databaseBytesBefore/After/Delta`, audit row counts and run id.

**Audit row semantics:** semantic body digest (`revision_store.body_digest`), exact body byte length, entity key/label, version key, validity end, event date, preserved `firstKnownFrom`, reason `opt_in_compact_input_retention`, run id. No raw feeds are copied into audit or pins.

The legacy `scorecard.prune_appearance_revisions(db)` remains available as-is for explicit old callers; it is not called by refresh or by A13c's CLI/API expiry path.

### 5. Coverage, first-known indicators and replay PIT rejection

* `compact_input_coverage(db, as_of=..., kind=..., cutoff_date=..., include_first_known=..., include_pins=...)` (also `input_retention_status`, `retention.compact_input_coverage`): reports per-kind rows/body bytes/version/date ranges, audit expiry counts/bytes, lossless coverage flag, registry contract and pin summary. `appearance` as-of delegates to A13a `revision_store.appearance_coverage_at`; generic tables compute surviving half-open intervals plus expiry audit, including stale-fallback protection for versioned tables without stored validity ends (an older surviving row stretching across a deleted middle version does not hide the expired version). Outputs `availableRows`, `futureUnknown`, `expired`, `expiredCount`, `missingEvidence`/`expiredEvidence`, `strictPointInTime=false`, and `firstKnown` summary (full `indicators` for small maps or `include_first_known=True`; sample+truncated for huge maps). `first_known_indicators(db, kind)` returns the full map and merges surviving rows, coverage tables and audit-preserved first-known values (blank legacy values remain blank, never invented).
* `expired_evidence_at(db, as_of, bound_date=..., kinds=..., exclude_kinds=...)` returns lost compact evidence active at `as_of` with labels `<BASEKIND>_HISTORICAL_REVISION_EXPIRED`, first-known indicators and strict-PIT flag.
* **Replay integration (`EvidenceIndex.evidence`):** checks non-appearance/team expirable kinds relevant to requested inputs (`role_events`, `opportunity_features`/discovered revisions, `schedule_revisions` when schedule or team rows are requested, advanced/closing/future kinds). On loss it marks `roleEvents`, `opportunityFeatures`/`opportunityProvenance`, or `schedule` `strictPointInTime=false` with expired counts/evidence and reason label; adds `sources.compactInputs` + top-level `compactInputProvenance` and approximation labels; `strictProspective=false` (propagates through `attach_production_models`). Keys are added only when loss exists — no baseline evidence shape change on intact histories. A13a appearance/team expiry reporting remains unchanged.
* CLI `retention.revision_status` / forecast-revision expiry behavior unchanged.

### 6. CLI and environment

`maintenance` keeps legacy `--retention-days` draw path and adds independent compact-input flags:

* `--input-retention-days N` / `FANTASY_PROJECTIONS_COMPACT_INPUT_RETENTION_DAYS`
* `--input-retention-manifest PATH` (repeatable)
* `--input-retention-kind KIND` (repeatable; kind/base kind/table accepted)
* `--input-retention-coverage` with optional `--input-retention-as-of ISO_TS` (read-only)
* `--dry-run`: read-only for either/both draw and compact expiry; refuses opt-in absence as before (ValueError, DB bytes untouched); coverage-only is read-only without `--dry-run`.

When only compact flags are used, no draw maintenance runs and no draw result keys are fabricated beyond `dryRun/applied/retentionDays:null/inputRetentionDays` + `inputRetention`; when both draw and compact are supplied, both results are returned (`retention` legacy keys preserved + `inputRetention`, `inputRetentionDays`). Draw-only results keep their existing keys plus `inputRetentionDays: null` (existing CLI tests untouched and passing).

## Exact evidence-retention requirements

1. **Historical compact inputs are the source of truth; never prune on refresh.** All compact bodies for `appearance_revisions`, `team_game_revisions`, future feature/role/schedule revision tables, and `inputs` are retained indefinitely by default.
2. **Retained snapshots** (latest 24 per league/roster + protected pending decisions) pin every historical revision needed at their issue origins. Snapshot pruning can drop old snapshot blobs, but saved scorecard/decision evidence remains pinned independently.
3. **Saved scorecard/evidence** (`scorecard_inputs`, `scorecard_records`, `scorecard_distribution_evidence`, `scorecard_grade_audit`, frozen `scorecard_thresholds`, grid evidence) pins its issue origins and exact `result_known_from` appearance revision. Unfrozen grid cutoffs lacking materialized `scorecard_grid_evidence` pin required appearance revisions until evidence is materialized.
4. **Saved Lock-In decisions/results** pin `forecast_issued_at`, `decision_at` and payload timestamps; all decisions (not only pending) are pinned for compact inputs.
5. **Frozen artifacts** in `inputs` pin `fitCutoff` and `availableAt`. **Frozen training manifests** must be JSON with explicit `origins`/`asOf`/`origin` and/or inclusive `fitCutoff`/`through` fields (or a persistent pin/exact revision pin if a range of per-date origins is needed). Date-only cutoffs are inclusive end-of-UTC-day and exclusive next-day bound; exact historical origin lists are required to protect pre-cutoff revisions superseded within a training date span. Supply manifests with `--input-retention-manifest` or store them as `manifest:*`/`training_manifest:*` compact inputs. Sidecar hashes are optional verification.
6. **Explicit pins** cover custom readers/experiments (`add_protection_pin` / `extra_pins`); pin exact `(kind, entity, version)` or an as-of origin with date bound.
7. **Expiry must be explicit, audited, and reversible only by retaining audit evidence:** opt-in window only, digest/bytes/first-known audit written before delete, A13a expiry sidecar sync for appearance/team, and as-of readers must surface expired evidence and never claim strict point-in-time when required fragments are gone.
8. **Disk policy:** compact bodies are not duplicated into pins/audit; no massive raw feeds are copied. SQLite does not shrink its file on row deletion without `VACUUM`; deletion frees pages for reuse while semantic `bodyBytesBefore/After` and `expiredBytes` are reported per run.

## Frozen baseline inspection, size impact and irrecoverable gaps

Baseline DB `data/player-projections.sqlite3` (read-only): sha256 `28b9d07a1a2c5fe6a1c858c5ba2374b116fd650cbea5a48286b108bc3926a1c7`, **77,225,984 bytes**.

| Table | Rows | Body bytes |
| --- | ---: | ---: |
| `appearances` | 42,546 | 12,450,623 |
| `appearance_revisions` | 70,010 | 19,677,586 |
| `team_games` | 3,224 | 499,703 |
| `team_game_revisions` | 0 | 0 |
| `snapshots` | 10 | 20,617,956 |
| `form_states` | 579 | 2,281,954 |
| `inputs` | 11 | 824,524 |

Empty: `scorecard_inputs`, `scorecard_records`, `scorecard_thresholds`, `scorecard_grid_evidence`, `scorecard_distribution_evidence`, `scorecard_grade_audit`, `lock_in_decisions`, `role_events`, `player_advanced_features`, `team_advanced_features`, `opportunity_features`, `closing_evidence`, `schedule_revisions`, `matchup_week_boundaries`.

**Irrecoverable baseline gaps recorded (not fabricated):**

* 35,084 of 70,010 old appearance revision rows have legacy blank `known_from`; 34,926 carry `known_from=2026-12-16T11:25:07Z` (`known_until=12:30:02Z`); the 35,084 blank rows end `11:25:07Z`. All 42,546 `appearance_coverage` entries have blank `first_known_from`. Blank legacy vintages remain blank/earliest-legacy in readers and audit; exact first-known times cannot be invented.
* `team_game_revisions` is empty; no prior team corrections survive in the baseline. New team revisions are preserved from A13a onward.
* No append-only opportunity/closing/advanced/role/schedule history exists in the baseline (A13b not delivered); those tables are retained non-expirable/single-row until revision stores land. Any pre-A13a overwritten opportunity/advanced/closing values are unrecoverable.
* Scorecard and Lock-In tables are empty in baseline; protection paths are implemented and tested on synthetic saved evidence.
* Artifact inputs are legacy/unversioned (`archive:*`, `closing_model:*`, `form_hmm:*`, `validation:*`, etc.); no standalone JSON frozen training manifest was present in the baseline DB. Manifest pinning works for supplied JSON manifests; markdown-only predeclarations are not silently parsed as JSON.

**Restored baseline DB test measurement** (copy migrated through A13a+A13c, then 15 newer minimal snapshots inserted to exceed 24, fixture refresh with draw pruning off):

* snapshots 25 → **24** retained; latest inserted snapshot retained and readable;
* `appearance_revisions` **70,010 → 70,010** unchanged after refresh; old origin `2026-12-16T11:57:34.500000+00:00` resolves the selected pre-correction revision body (`0022500001` / `1627936`, digest equal); coverage as-of old origin `strictPointInTime=true`, `expiredCount=0`, `availableRows=42,546`;
* added one synthetic historical revision (`2020-01-01..2020-01-02`, 184-byte compact body): opt-in dry-run `wouldExpireRows=1`, `protectedRows=70,010` (pins from artifact cutoffs, retained snapshot/grid-fallback origins); applied run `expiredRows=1`, `expiredBytes=184`, `bodyBytesBefore=22,784,248`, `bodyBytesAfter=22,784,064`, audit rows **1 generic + 1 `source_revision_expirations` + 1 run**, `databaseBytesBefore=105,721,856` → `databaseBytesAfter=105,721,856` (delta 0; SQLite kept freed pages, no VACUUM), remaining appearance revisions **70,010**, snapshots still **24**, protected chosen revision row and digest unchanged;
* restored-copy file size after A13a+A13c migration and fixture snapshots: 77,225,984 → 105,721,856 bytes (A13a sidecar/meta migration + inserted fixture snapshot metadata; A13c adds only the small audit/pin/run/migration tables). Frozen baseline source DB sha256 remained `28b9d07a…3926a1c7` before and after all verification.

## Tests and verification

* Targeted new suite, baseline test without env (skipped): `python -m unittest fantasy_projections.test_input_retention -q` → **7 OK, 1 skipped** (0.8s with revision/replay modules: 43 tests OK, skipped=1).
* Restored-baseline test with `FANTASY_PROJECTIONS_BASELINE_DB=<frozen-baseline-db>`: `test_restored_baseline_db_exceeding_snapshot_window` → **OK (28.3s)**; full `test_input_retention` with env → **8 tests OK**.
* Existing revision/replay regression: `test_revision_store` + `test_replay_origin` → **35 tests OK**; with new suite 43 OK.
* Existing scorecard/grid/CLI/retention tests: `python -m unittest fantasy_projections.test_projections -q` → **124 tests OK** (6.45s).
* Full suite (`test_*.py` modules, `TMPDIR=/tmp/opencode`, 2-thread BLAS env): **488 tests in 40.5s — 1 failure, 1 error, 1 skipped**. Both failures are the known pre-existing isolated-track conditions, unrelated to A13c:
  * `test_form_replay.ReplayRunnerTest.test_run_replay_short_circuits_unavailable_holdout_without_fitting`: missing predeclaration sha256 fixture (`predeclaration.sha256Matches`).
  * `test_ml_components_real.RealComponentsIntegrationTests.setUpClass`: missing copied Part II fitted artifacts (`implementation/artifacts/part2/...`).
  * skipped = restored-baseline test when env var unset (it passed when env var set as above).
* `py_compile` on all six changed/new modules → OK.
* Tracks read-only policy respected: only own track `implementation/` received report/patch; track source copy unchanged; frozen baseline DB hash unchanged; all `/tmp/opencode/a13c-*` work/temp directories cleaned after handoff.

## Defaults / non-activation statement

No model activation, scoring weight, projection threshold, projection math, calibration, UI/API default, or retention default was changed. New expiry requires explicit API/CLI/env opt-in; existing tests and default refresh/maintenance paths remain unchanged.
