# D30 — Apply uniform protections and season scope to advanced-feature expiry

**Assignment:** D30 (corrective goal D; [dispatch brief](goal-corrective-d-dispatch-brief-20261225-181422.md), roadmap [`plan/next-model-improvements.md`](../plan/next-model-improvements.md) lines 192–196).
**Status:** implementation complete in isolated track; no main source/plan edits; no main DB write; no candidate activation.
**Baseline:** run stamp `20261225-181422`; `fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-d-20261225-181422`; source tree SHA-256 `06697e766a6374be93e3655c5ffb99e4ddad8584ca7fd5cb6f9cc7c8a43f36dd` (282 files); plan SHA-256 `6cc08c85175fe881e3dec80a80f9b50f1386d06a0ad0868242137db95885d178`; main DB SHA-256 `f548e75e8bcf843764383670bcb01f878059915d5e4576bc40f0d13901cf01b3` (unchanged); backup SHA-256 `0b3f8b7a8205bc03312904da81fcfafc675606450a8d447ca5ff39330f621987` (unchanged).
**Track:** `fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-d30-20261225-181422`.
**Focused patch:** `implementation/goal-corrective-d30-patch-20261226-132734.diff` (SHA-256 `9c54abeccc5de41538a0659a10c5b87f442183fc9b248c7e0397a0dabef4e081`; 4 changed/new files: 3 source files + 1 new test module).

## 1. Scope and defect fixed

**Observed before (baseline).**
- Standalone `advanced_stats.prune_advanced_features` ignored compact-input protection pins: it deleted every non-latest legacy row older than `before_date` and `feature_revisions.expire_advanced_legacy_rows` deleted matching sidecar revisions even when compact maintenance (`input_retention.expire_compact_inputs` dry-run) protected the revision via a retained snapshot, manifest cutoff or exact pin. It also grouped active revisions only by `(game, entity)` so a provider's active revision could be deleted merely because another provider had a later revision.
- `extract_advanced_features(..., prune_stale=True)` deleted legacy rows for selected seasons, but called `feature_revisions.expire_sidecar_where` without season scope, so a future-season sidecar revision (e.g. 2027 row during a 2026 extract) dated after the cutoff was deleted while its legacy row remained. It ignored protection pins, had no coordinated audit for legacy-only rows, and separate statements were not one atomic legacy/sidecar/audit transaction.
- Weighted rolling/forecast and replay consumers could not distinguish genuinely expired advanced-feature revisions from never-present (missing) or still-retained data: rolling lookup reported `no_advanced_records_for_player`/`no_advanced_team_records`, and the ML feature block reported `empty_or_unavailable_at_origin`.

**Synthetic reproduction probe** (temporary `/tmp/opencode/d30-probe.py`, removed after verification; uses `/tmp/opencode/d30-probe-<root-name>` temp SQLite DBs and the synthetic `test_advanced_stats.synthetic_archive` helper; no network or real data). It stores two pinned/control revisions, inserts a retained snapshot at `2026-12-11T12:00:00+00:00`, checks compact maintenance dry-run, then runs standalone prune; then stores a 2027 future-season team row dated `2026-12-20` and runs a `seasons=[2026]` extract with `cutoff="2026-01-16", prune_stale=True`.

```python
import json
import shutil
from pathlib import Path
from fantasy_projections import advanced_stats as adv
from fantasy_projections import feature_revisions as fr
from fantasy_projections import input_retention, service

root = Path("/tmp/opencode") / ("d30-probe-" + Path.cwd().name)
if root.exists():
    shutil.rmtree(root)
root.mkdir(parents=True)
db_path = root / "probe.sqlite3"
db = service.connect(db_path)


def player_feature(game, player, day, available, usage):
    return {
        "featureVersion": adv.FEATURE_VERSION, "rowType": "playerGame",
        "provider": adv.PROVIDER, "source": adv.SOURCE,
        "sourceRevision": "synthetic-probe",
        "game": game, "player": player, "team": "DEN", "opponent": "LAL",
        "observationDate": day, "season": 2027,
        "availableFrom": available,
        "units": "percent/per36/per100",
        "denominators": {"minutes": 30.0, "pbpFga": 10.0},
        "providerAvailability": {"llimllib": True, "ramiroPbp": True,
                                 "ramiroPossessions": True},
        "values": {"usgPct": usage, "minutes": 30.0, "fga": 10.0},
        "missingFields": [], "unavailableFields": [], "imputedFields": [],
    }


game = "0022600101"
player = "p30"
t0 = "2026-12-10T12:00:00+00:00"
t1 = "2026-12-11T12:00:00+00:00"
t2 = "2026-12-13T12:00:00+00:00"
adv.store_player_features(db, [player_feature(game, player, "2026-12-09", t0, 15.0)])
adv.store_player_features(db, [player_feature(game, player, "2026-12-12", t2, 30.0)])
snapshot = {
    "leagueId": "1", "rosterId": "7", "issuedAt": t1,
    "modelVersion": "m1", "scoringVersion": "s1",
    "scoringWeights": {"pts": 1.0}, "roster": [{"playerId": player}],
    "forecasts": {},
}
db.execute("INSERT OR REPLACE INTO snapshots VALUES (?,?,?,?)",
           ("1", "7", t1, service.pack(snapshot)))
db.commit()

compact = input_retention.expire_compact_inputs(
    db, retention_days=1, now="2026-12-25T00:00:00+00:00", dry_run=True)
kind_report = compact["kinds"]["player_advanced_features"]
print("compact_protected", kind_report.get("protectedRows"),
      "compact_candidates", kind_report.get("candidateRows"),
      "reasons", sorted((kind_report.get("protectedReasons") or {}).keys()))
legacy_before = db.execute(
    "SELECT COUNT(*) FROM player_advanced_features WHERE game=? AND player=?",
    (game, player)).fetchone()[0]
sidecar_before = db.execute(
    "SELECT COUNT(*) FROM feature_revisions WHERE kind=? AND game=? AND subject=?",
    (fr.ADVANCED_PLAYER, game, player)).fetchone()[0]
before = fr.resolve_feature_at(db, fr.ADVANCED_PLAYER, game, player, as_of=t1)
dry = adv.prune_advanced_features(db, before_date="2026-12-31")
print("prune_dry_protected", dry.get("protectedRows"),
      "prune_dry_eligible", dry.get("eligibleRows"),
      "legacy_playerRevisions", dry.get("playerRevisions"))
applied = adv.prune_advanced_features(db, before_date="2026-12-31", apply=True)
legacy_after = db.execute(
    "SELECT COUNT(*) FROM player_advanced_features WHERE game=? AND player=?",
    (game, player)).fetchone()[0]
sidecar_after = db.execute(
    "SELECT COUNT(*) FROM feature_revisions WHERE kind=? AND game=? AND subject=?",
    (fr.ADVANCED_PLAYER, game, player)).fetchone()[0]
after = fr.resolve_feature_at(db, fr.ADVANCED_PLAYER, game, player, as_of=t1)
print("before_status", before["status"], before.get("bodySha256"))
print("applied_expiredLegacyRows", applied.get("expiredLegacyRows"),
      "applied_expiredSidecarRows", applied.get("expiredSidecarRows"))
print("rows_after legacy_before", legacy_before, "legacy_after", legacy_after,
      "sidecar_before", sidecar_before, "sidecar_after", sidecar_after)
print("after_status", after["status"], after.get("reason"))

# Future-season row on an earlier-season extract with prune_stale=True.
from fantasy_projections.test_advanced_stats import synthetic_archive  # synthetic helper
src = root / "src"
synthetic_archive(src)
future_game = "0022600001"
future_day = "2026-12-20"
future_avail = "2026-12-21T12:00:00+00:00"
future_team = {"featureVersion": adv.FEATURE_VERSION, "rowType": "teamGame",
               "provider": adv.PROVIDER, "source": adv.SOURCE,
               "sourceRevision": "synthetic-future",
               "game": future_game, "team": "DEN", "opponent": "LAL",
               "observationDate": future_day, "season": 2027,
               "availableFrom": future_avail,
               "units": "team",
               "denominators": {"minutes": 240.0},
               "providerAvailability": {"llimllib": True},
               "values": {"pace": 100.0},
               "missingFields": [], "unavailableFields": [], "imputedFields": []}
adv.store_team_features(db, [future_team])
legacy_team_before = db.execute(
    "SELECT COUNT(*) FROM team_advanced_features WHERE game=? AND team='DEN'",
    (future_game,)).fetchone()[0]
sidecar_team_before = db.execute(
    "SELECT COUNT(*) FROM feature_revisions WHERE kind=? AND game=? AND subject='DEN'",
    (fr.ADVANCED_TEAM, future_game)).fetchone()[0]
adv.extract_advanced_features(
    db, [2026], source_dir=src, cutoff="2026-01-16",
    source_revision="probe", prune_stale=True)
legacy_team_after = db.execute(
    "SELECT COUNT(*) FROM team_advanced_features WHERE game=? AND team='DEN'",
    (future_game,)).fetchone()[0]
sidecar_team_after = db.execute(
    "SELECT COUNT(*) FROM feature_revisions WHERE kind=? AND game=? AND subject='DEN'",
    (fr.ADVANCED_TEAM, future_game)).fetchone()[0]
future_status = fr.resolve_feature_at(
    db, fr.ADVANCED_TEAM, future_game, "DEN", as_of=future_avail)
print("future_legacy", legacy_team_before, legacy_team_after,
      "future_sidecar", sidecar_team_before, sidecar_team_after,
      "future_status", future_status["status"])
db.close()
```

Command (run once from the frozen baseline root, then from the track root):

```bash
cd <baseline-or-track-root>
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. \
/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python \
/tmp/opencode/d30-probe.py
```

Before (baseline):

```text
compact_protected 1 compact_candidates 0 reasons ['retained_snapshot_origin@snapshot']
prune_dry_protected None prune_dry_eligible None legacy_playerRevisions 1
before_status available 42f79c87dc1443dddf40ec129db1f1342b1f9ec35ebe8d6a4d263198fc01590e
applied_expiredLegacyRows None applied_expiredSidecarRows None
rows_after legacy_before 2 legacy_after 1 sidecar_before 2 sidecar_after 1
after_status expired historical_revision_expired
future_legacy 1 1 future_sidecar 1 0 future_status available
```

After (track):

```text
compact_protected 1 compact_candidates 0 reasons ['retained_snapshot_origin@snapshot']
prune_dry_protected 2 prune_dry_eligible 0 legacy_playerRevisions 0
before_status available 42f79c87dc1443dddf40ec129db1f1342b1f9ec35ebe8d6a4d263198fc01590e
applied_expiredLegacyRows 0 applied_expiredSidecarRows 0
rows_after legacy_before 2 legacy_after 2 sidecar_before 2 sidecar_after 2
after_status available None
future_legacy 1 1 future_sidecar 1 1 future_status available
```

Observed vs expected: baseline protected the old revision in compact dry-run (`protectedRows 1`) yet standalone prune deleted both its legacy row and sidecar revision (`2 -> 1`), turning the exact origin `available` read into `expired historical_revision_expired`; the future-season sidecar count dropped `1 -> 0` during the earlier-season prune_stale extract. After the fix, dry-run reports the pinned revision protected (`protectedRows 2` = legacy + sidecar), standalone prune deletes nothing, historical availability and digest remain unchanged, and the future-season legacy/sidecar rows remain unchanged.

**Implemented.**
- Added protection-aware advanced-feature expiry planning/application in `feature_revisions.py`: collect compact-input pins through `input_retention.collect_protection_pins`, match legacy rows and sidecar revisions through `input_retention._row_protection` (descriptor identity includes kind/baseKind/table, season-independent entity tuple, source/definition awareness for pairing), preserve active latest revisions per provider/definition group and all pinned revisions, plan candidates scoped by selected season, feature version and exact `(game, subject, feature_version, available_from[, source])` revision, and apply legacy deletion + sidecar deletion + `feature_revision_expirations` + `compact_input_expirations` in one savepoint/transaction.
- Reimplemented `advanced_stats.prune_advanced_features` on that planner: added optional `seasons`, `extra_manifests`, `extra_pins`; read-only dry-run with protected/eligible row counts, reasons, per-kind samples and pin summary; applied run commits once after coordinated deletion. Added optional CLI `--season` and `--protection-manifest`; dry-run CLI prefers `service.connect_readonly` when D09 provides it.
- Reworked `extract_advanced_features(prune_stale=True)` to canonicalize cutoff to its UTC date, reuse the same pins and protection-aware plan for both advanced kinds scoped to selected `seasons` and `FEATURE_VERSION`, keep pinned rows, and apply legacy/sidecar/audit changes together; added additive `pruneStale` breakdown to the result. Default `prune_stale=False` and compact-maintenance opt-in defaults are unchanged.
- Added additive `expire_sidecar_where` options (`pins`, `season_codes`, `write_compact_audit`, `run_id`) and atomic savepoint handling; updated `expire_advanced_legacy_rows` to the same coordinated helper with optional `pins`/`run_id`.
- Added `advanced_stats.expired_feature_evidence` merging `feature_revision_expirations` and compact-maintenance `compact_input_expirations` (deduplicated per logical revision, active at origin). `rolling_player_features`/`rolling_team_features` now return `stateReason: "expired_evidence"`, `fieldStates: "expired"`, `expiredFields`, `expiredEvidenceCount` and `expiredEvidence` when no retained record exists but expired evidence covers the origin; `lookup_player` exposes `evidenceStatus`/`expired`/`expiredEvidenceCount`. `ml_features._advanced_block` reports `advancedStatus: "expired_evidence"` with expired counts/sample/approximation, and `_OPTIONAL_FALLBACK_STATUS_TOKENS` accepts expired optional fallback evidence. Replay provenance already consumes `input_retention.expired_evidence_at`, which now sees D30's compact audit rows too.

## 2. Changed files

| Path | Change |
| --- | --- |
| `fantasy_projections/feature_revisions.py` | Added D30 advanced-feature kind/table map, compact-pin collection and pin matching for legacy tables + `feature_revisions` sidecar, semantic revision readers/pairing, `plan_advanced_prune`, `plan_advanced_prune_stale`, atomic `apply_advanced_expiry_items` (legacy + sidecar + both audit tables in one transaction), updated `expire_advanced_legacy_rows`/`expire_sidecar_where` (additive `pins`, `season_codes`, `write_compact_audit`, `run_id`; savepoint rollback; exact revision scoping). |
| `fantasy_projections/advanced_stats.py` | `extract_advanced_features` prune_stale now season/version/exact-revision scoped, protection-aware, UTC-date cutoff canonicalized and returns `pruneStale` breakdown; `prune_advanced_features` reimplemented with protections/seasons/dry-run breakdown/atomic apply; added `expired_feature_evidence`; rolling/lookup expose expired vs missing/retained states; added `expired` state label; CLI `prune` adds `--season`, `--protection-manifest` and optional read-only dry-run connector. |
| `fantasy_projections/ml_features.py` | `_advanced_block` reports `expired_evidence` with `advancedExpired`, count, sample and approximation label; optional fallback status tokens include `expired`. |
| `fantasy_projections/test_d30_advanced_expiry.py` | New focused regression suite (11 tests) using synthetic temp SQLite/Parquet fixtures. |

## 3. Implementation contract

- **Functions/entry points:** `advanced_stats.prune_advanced_features(db, *, before_date=None, version=FEATURE_VERSION, apply=False, seasons=None, extra_manifests=(), extra_pins=())`; `advanced_stats.extract_advanced_features(..., prune_stale=False, extra_manifests=(), extra_pins=())`; `feature_revisions.plan_advanced_prune(db, kind, *, version, before_date=None, seasons=None, pins=None)`; `feature_revisions.plan_advanced_prune_stale(db, kind, *, version, seasons, cutoff, pins=None)`; `feature_revisions.apply_advanced_expiry_items(db, items, *, reason, pruned_at=None, run_id=None, compact_audit=True)`; `advanced_stats.expired_feature_evidence(db, table, key_value, *, as_of, version=FEATURE_VERSION)`.
- **Seasons/versions/revisions:** season end year `S` maps to game-id prefix `002{(S-1)%100:02d}` (e.g. `2026 -> 00225`, `2027 -> 00226`); `seasons=None` on standalone prune means all seasons, while `extract(prune_stale=True)` always scopes to its requested `seasons`. Every query is filtered by `feature_version` (`FEATURE_VERSION` for extract prune_stale). Legacy deletion matches the exact `(game, subject, feature_version, available_from[, source])` row; sidecar deletion matches the exact full primary key `(kind, game, subject, feature_version, source, definition_key, available_from)`.
- **Boundaries:** cutoff/before dates are canonicalized to their UTC calendar date (`_date_text`/`parse_timestamp`); standalone prune deletes dated rows with `date <= beforeDate`, `extract(..., prune_stale=True)` removes selected-season rows with `date > cutoff` (equal date retained). Dates after cutoff/before boundary are reported as `afterDateRows`; undated rows are retained and reported as `undatedRows`.
- **Active/pinned:** active latest revision per `(game, subject, feature_version, source, definition_key)` is never a standalone-prune candidate (disjoint provider/definition revisions keep their own active latest); pinned candidates (snapshot/scorecard/decision origins, frozen artifacts/manifests, persistent or extra exact/as-of pins via `collect_protection_pins`) are retained in standalone prune and prune_stale, covering both legacy row and paired sidecar revisions. Protection pins are matched by descriptor kind, baseKind and table name plus the 5-column discovered `feature_revision` descriptor tuple `(kind, game, subject, feature_version, definition_key)` and the legacy descriptor `(game, player|team, feature_version)`.
- **Dry-run/result:** `mode` is `dry_run` or `apply`; existing keys `playerRevisions`/`teamRevisions` remain eligible legacy row counts; `beforeDate`, `featureVersion`, `seasons`, `eligibleRows`, `eligibleLegacyRows`, `eligibleSidecarRows`, `protectedRows`, `protectedLegacyRows`, `protectedSidecarRows`, `protectedReasons` (`reason@sourceGroup` -> protected row count), `activeLegacyRows`, `activeSidecarRows`, `outOfSeasonRows`, `afterDateRows`, `undatedRows`, `pins` summary, and `kinds.<advanced_player|advanced_team>` with the same counts plus `eligibleSample`/`protectedSample` (max 10). Apply adds `expiredRows`, `expiredLegacyRows`, `expiredSidecarRows`, `featureAuditRows`, `compactAuditRows`; dry-run reports them as zero and performs only SELECTs (works on a `mode=ro` SQLite connection).
- **Audit/transaction:** every deleted sidecar revision or legacy-without-sidecar row inserts a `feature_revision_expirations` row (existing resolver contract, reason `prune_advanced_features` or `prune_stale_cutoff`); every deleted legacy row and deleted sidecar revision writes a `compact_input_expirations` row with kind `player_advanced_features`/`team_advanced_features`, entity JSON `[game, subject, feature_version]`, canonical UTC `version_key`/`valid_until`, digest/bytes and first-known indicator. Deletions and audits run inside one savepoint in the caller's transaction (a transaction is opened explicitly only when none is active so `RELEASE SAVEPOINT` cannot auto-commit); any failure rolls back legacy rows, sidecar rows and both audits.
- **Expired-evidence distinction:** `expired_feature_evidence` returns logical expired revisions active at `as_of` from `feature_revision_expirations` and compact-maintenance `compact_input_expirations` (legacy table or `feature_revision` descriptor), deduplicated and annotated with `auditSource`. Rolling features prefer retained window data (`observed_window`), then retained records outside window (`all_prior_records_unavailable_at_origin`), then genuinely expired evidence (`expired_evidence`, field state `expired`, `expiredFields`), then future-only revisions (`unavailable_at_origin`) and finally missing (`no_advanced_records_for_player`/`no_advanced_team_records`). `lookup_player` adds `evidenceStatus` (`available|expired|unavailable_at_origin|missing`), `expired`, `expiredEvidenceCount`, `expiredEvidence`. ML feature detail adds `advancedStatus: "expired_evidence"`, `advancedExpired`, `advancedExpiredEvidenceCount`, `advancedExpiredEvidence`, `advancedExpiredApproximation: "PLAYER_ADVANCED_FEATURES_HISTORICAL_REVISION_EXPIRED"`; replay evidence exposes `sources.compactInputs.status == "expired_evidence"` and the `PLAYER_ADVANCED_FEATURES_HISTORICAL_REVISION_EXPIRED` approximation.
- **Defaults/schema:** no schema migration or version bump was added; existing `feature_revision_expirations` and `compact_input_expirations` tables are reused (created lazily only on write if absent). Compact input expiry remains opt-in and off by default; normal refresh maintenance does not expire advanced features; `extract_advanced_features` default `prune_stale=False` and `prune_advanced_features` default `apply=False` are preserved. Result additions are additive; older snapshots/artifacts and legacy rows without sidecars remain readable.

## 4. Verification commands and results

All commands from the track root with pinned Python and `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.` (pinned Python `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python`).

- Static compile:
  - `python -m py_compile fantasy_projections/advanced_stats.py fantasy_projections/feature_revisions.py fantasy_projections/ml_features.py fantasy_projections/test_d30_advanced_expiry.py` -> `PY_COMPILE_OK`.
- New focused regression suite:
  - `python -m unittest fantasy_projections.test_d30_advanced_expiry -v` -> `Ran 11 tests ... OK`.
- Closest existing modules (not the full suite; rerun after final source changes):
  - `python -m unittest fantasy_projections.test_feature_revisions fantasy_projections.test_advanced_stats fantasy_projections.test_input_retention fantasy_projections.test_source_coverage fantasy_projections.test_replay_origin fantasy_projections.test_ml_features fantasy_projections.test_ml_core_source_completeness fantasy_projections.test_c16c_replay_scoring_evidence` -> `Ran 129 tests ... OK (skipped=1)` (one ResourceWarning from unrelated `lock_in_migrations.py`).
- Defect probe: command above; baseline/after outputs in §1.
- Patch verification (fresh baseline copy `/tmp/opencode/d30-applycheck`): `git apply --check goal-corrective-d30-patch-20261226-132734.diff` -> exit 0; `git apply` + `diff -r fantasy_projections <track>/fantasy_projections` -> `PATCH_VERIFIED_MATCHES_TRACK`.
- Main DB and backup SHA-256 rechecked unchanged (`f548e75e...`, `0b3f8b7a...`); baseline/plan/source tree were not edited.
- Cleanup: removed track `__pycache__`, `/tmp/opencode/d30-*` scratch/probe/applycheck temp files after verification.

## 5. Regression coverage

1. **Pinned row reproduction + dry-run breakdown** (`test_pinned_row_is_protected_by_standalone_prune_and_dry_run_breakdown`): compact dry-run protects pinned revision; standalone dry-run shows `protectedRows=2`, `eligibleRows=2`, `protectedReasons` with `retained_snapshot_origin@snapshot`, per-kind `protectedSample`/`eligibleSample`; applied prune preserves pinned legacy+sidecar digest/availability while expiring the unpinned control old revision with audits.
2. **Exact pins and manifest cutoff** (`test_exact_extra_pins_and_frozen_manifest_protect_revision`): exact extra pin `(kind=player_advanced_features, entity=[game,player,version], versionKey=T0)` protects revision with `exact_keep@extraPin`; frozen manifest `fitCutoff` protects the interval covering it; both dry-run/apply preserve rows.
3. **Future-season prune_stale isolation** (`test_future_season_row_on_earlier_season_prune_stale_is_unchanged`): 2027 future-season team row on a 2026 extract with `prune_stale=True` keeps legacy+sidecar and same resolvable availability/digest; snapshot-pinned stale row retained; unpinned 2026 stale row expiring coordinate legacy+sidecar+audit with `prune_stale_cutoff`; date==cutoff boundary row retained; `pruneStale` breakdown reports eligible/protected/outOfSeason/expired counts.
4. **Date/timestamp boundaries, season/version scope and CLI** (`test_date_boundaries_season_version_scope_and_cli_dry_run`): `date <= beforeDate` included, `date > beforeDate` excluded; `beforeDate` offset timestamp `2026-12-20T23:30:00-05:00` canonicalized to UTC date `2026-12-21`; selected `seasons` excludes out-of-season rows; other `feature_version` untouched; CLI `prune --before-date --season` dry-run emits breakdown and leaves DB unchanged.
5. **Disjoint provider revisions** (`test_disjoint_provider_revisions_preserve_active_per_provider`): provider A T0/T2 and provider B T1 same game/player/version; only A's old T0 deleted; B's only/active T1 and A's latest T2 preserved in legacy/sidecar and readable by source.
6. **Coordinated deletion + expired evidence distinction** (`test_coordinated_deletion_audits_forecast_replay_and_missing_states`): old legacy+sidecar deleted together with `feature_revision_expirations` + `compact_input_expirations`; resolver `expired/historical_revision_expired`; `expired_evidence_at` count/approximation; rolling/lookup/ML `_advanced_block`/replay `compactInputs` report `expired_evidence` vs missing player `no_advanced_records_for_player`/`missing`/`empty_or_unavailable_at_origin`; `_OPTIONAL_FALLBACK_STATUS_TOKENS` accepts expired fallback.
7. **Team rolling expired + legacy-only deletion audit** (`test_team_rolling_expired_and_legacy_only_deletion_audit`): team rolling reports expired state/fields; direct `expire_advanced_legacy_rows` on a legacy-only row deletes it and writes both audit trails.
8. **Legacy/sidecar helper options** (`test_legacy_sidecar_expiration_helper_scopes_seasons_and_pins`): `expire_sidecar_where` with `season_codes=["00226"]` expires only 2027 sidecar; with snapshot pins protects 2027 revision; atomic helper avoids cross-season leakage.
9. **Rollback on failure** (`test_rollback_on_apply_failure_restores_rows_and_audits`): injected compact-audit failure on the second item rolls back legacy/sidecar rows and both audit tables for `prune_advanced_features(apply=True)`; injected failure also rolls back `extract_advanced_features(prune_stale=True)` deletions/audits.
10. **Compact-run defaults + read-only dry-run** (`test_compact_run_defaults_and_read_only_dry_run`): `expire_compact_inputs` requires explicit days; `service._apply_refresh_retention(retention_days=None)` leaves advanced rows; `prune_advanced_features` dry-run succeeds on `mode=ro` SQLite connection without changing DB bytes.
11. **Compact maintenance expired evidence** (`test_compact_maintenance_expiry_reports_expired_not_missing`): `expire_compact_inputs` expiry of advanced legacy+sidecar rows is deduplicated to one expired logical revision and surfaces as `expired_evidence` in rolling/lookup/ML/replay instead of missing.

## 6. Limitations, handoff and merge instructions

- **Dependencies and order:** roadmap merge order requires **D29 before D30**: D30 reuses `input_retention.collect_protection_pins` (including D29 exact fit-information cutoff / component cutoff / precise retained member pins after merge) and `input_retention._row_protection`/`_version_info`/`_date_only`; D30 does **not** edit `input_retention.py` (D29 owns it). In this isolated track tests exercise snapshot, exact pins, and manifest `fitCutoff`; after D29 integration the coordinator must rerun D30 tests plus D29 tests and confirm `fitInformationCutoff`/retained version-reference pins protect advanced revisions through the same helper (descriptor kinds accepted: legacy table names `player_advanced_features`/`team_advanced_features`, resolver kinds `advanced_player`/`advanced_team`, and discovered `feature_revision` 5-column entity tuple). No other assignment's code is required for D30.
- **Shared-file collisions:**
  - `fantasy_projections/advanced_stats.py`: **D09** also edits this file (read-only connection selection in `main` for probe/audit/lookup/team-rolling and read-helper behavior). D30 edits `definitions` state labels, `extract_advanced_features`, rolling/lookup/expired helpers, `prune_advanced_features`, CLI parser/import/prune branch. Reconcile at function level: preserve D09's read-only connector selection and add D30's optional `connect_readonly` use on `prune` dry-run; keep D30's `--season`/`--protection-manifest` additions and parser changes. Recommended order: integrate D09 then D30 (or reconcile `main` hunk manually), rerun `test_d09_readonly_reads` plus D30 tests, and verify `advanced_stats.main(["prune", ...])` dry-run on a read-only DB.
  - `fantasy_projections/ml_features.py`: **D02** owns this shared file (training binding/source evidence). D30 changes only `_advanced_block` (2 hunks: expired detail branch + `_OPTIONAL_FALLBACK_STATUS_TOKENS` add `"expired"`). Integrate after D02 or reconcile those two hunks; rerun D30 tests, `test_ml_features`, `test_ml_core_source_completeness`, and D02 tests.
  - `fantasy_projections/feature_revisions.py`: no other assignment is named as owner in the roadmap; D30 owns the advanced expiry/planning helpers and modified `expire_advanced_legacy_rows`/`expire_sidecar_where`. Keep additive signatures backward-compatible for `opportunities.py` (`expire_sidecar_where` call without new kwargs remains equivalent).
- **Coordinator checks to rerun:** full test suite; integration order D29 → D09/D30 → D02/D30 reconciliation; run `test_d30_advanced_expiry`, `test_feature_revisions`, `test_advanced_stats`, `test_input_retention`, `test_source_coverage`, `test_replay_origin`, `test_ml_features`, `test_ml_core_source_completeness`, `test_c16c_replay_scoring_evidence`; perform restored-DB maintenance dry-run/applied with exact fit pins and mixed NBA seasons (ensure compact opt-in default still off and ordinary safe reclamation still works); verify default forecasts/candidate activation unchanged; inspect `compact_input_expirations`/`feature_revision_expirations` rows after standalone prune and prune_stale.
- **Portable reproduction command (integrated source):**
  ```bash
  cd <integrated-source-root>
  OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
  PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. <pinned-python> -m unittest \
      fantasy_projections.test_d30_advanced_expiry -v
  ```
  Expected: `Ran 11 tests ... OK`; the main defect scenario asserts protected old revision digest/availability unchanged and future-season sidecar count remains 1.
- **Limitations:** synthetic contract-only fixtures and temporary databases; no real-data/network verification was performed or required. D29's `fitInformationCutoff` / retained version-reference pin parsing is not present in this isolated baseline, so that exact spelling is covered by the documented `collect_protection_pins` dependency rather than a local test; the coordinator must run the D29+D30 cross-check. Compact-input maintenance (`input_retention.expire_compact_inputs`, owned outside D30) audits advanced legacy and sidecar rows separately in `compact_input_expirations`; D30's `expired_feature_evidence` deduplicates them for rolling/lookup/ML/replay reporting, while `FeatureRevisionResolver.resolve` itself continues to read `feature_revision_expirations` (existing contract).

Only this report and the focused patch were written in main `implementation/`; no main source, plan, DB, backup, frozen baseline, d-goal-tools or other-track edits were made.
