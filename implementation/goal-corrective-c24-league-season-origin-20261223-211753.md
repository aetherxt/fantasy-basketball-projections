# C24 — Scoped league/season origin scoring, identity and calendar resolution

**Assignment:** C24 (second post-merge corrective goal; [brief](../plan/corrective-second-followup/c24-league-season-origin.md), [audit](audit-candidate-training-and-retention-20261223-172815.md#c24--historical-scoring-and-calendar-selection-are-insufficiently-scoped-by-league-and-season-high)).
**Status:** implementation complete in isolated track; no model/candidate activation; no main/plan edits.
**Contract version:** `c24-league-season-scope-1` (`replay_origin.SNAPSHOT_SCOPE_CONTRACT_VERSION`).
**Baseline:** `fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-c-20261223-180348`, run stamp `20261223-180348`, plan SHA-256 `4be4d68565b7d3b95990f45347c1b4dd916f9d2cb600454d2fe325997d0c9ac8`; baseline backup DB SHA-256 `0b3f8b7a8205bc03312904da81fcfafc675606450a8d447ca5ff39330f621987`; main DB raw SHA-256 `a5f342656247c9b13bef61624edf07a6d06453a551af69b5c4ab7b5f8128418e` (unchanged after run).
**Track:** `fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-c24-20261223-180348`.
**Focused patch:** `implementation/goal-corrective-c24-patch-20261223-211753.diff` (SHA-256 `e5bc5a97be2fdcf1a73dafede735374bacf16fd2b6e5b1dc10b8af2f01353d5d`; 21 changed files, own slice only).

## 1. Scope and defect fixed

Before C24, `EvidenceIndex.scoring_at` and `_identity_maps` selected the newest snapshot across all leagues regardless of the requested league/season/roster, so league-specific historical replay could certify another league's scoring (including a later league's snapshot) and foreign roster/identity rows. `_boundary_at_origin` selected the latest league revision before filtering season, losing an older requested season even when a matching revision existed. Explicit `scoring_weights` could mark `strictPointInTime=True` solely from a non-fallback caller provenance string.

Implemented:

- Canonical scoped origin snapshot resolver `EvidenceIndex.select_snapshot_at(origin, *, league=None, season=None, roster=None, purpose=..., require_scoring=False, allow_future=False, ignore_season=False)` used by `scoring_at`, `_identity_maps`, `resolve_weeks_at`, ML origin-universe enumeration, form/weekly/lead snapshot config and comparator/provider paths.
- Scope rules: origin-eligible (`issued <= origin`), lemma-filtered by requested league with row/body league consistency, season filtered by declared season/content-inferred season/explicit provisional legacy fallback, deterministic latest-issuance roster tie-break preferring requested roster, same-league other-roster fallback labelled, ambiguity when no requested league and multiple eligible leagues, conflict rejection for same-issuance differing scoring weights without roster disambiguation, and exact scoring weights/version validation + canonical weights SHA-256.
- Provenance records source league, season (+ declared/content/provisional basis), roster, requested scope, snapshot issued time/model/scoring version, scoring weights hash, snapshot digest/revision, observation digest, selection/candidate rejection summary and strict flag. Explicit scoring input is always non-strict alternate/experiment mode (caller strings cannot certify strictness) and live refresh remains supported via structured live API observation mode. Predeclared fallback weights are labelled non-strict with the selection reason.
- Identity maps use only the scoped origin snapshot; stable later team-ID map fallback is restricted to the same requested/effective league and labelled. No foreign league people/ownership/identity leakage.
- `_boundary_at_origin` now delegates to canonical `schedule.boundary_revision_for_cutoff`/`boundaries_for_cutoff` (league AND season filtered before latest revision selection), preserving revision/source/verified/provisional/observed-at/source version/hash/gaps/timezone and calendar scope metadata. `schedule_at` exposes boundary fields and cache keys include requested scope + calendar revision token. `_schedule_at_uncached` continues to use `schedule.assign_game_week` for postponement verified-tipoff crossing and one-game-week calendars, with explicit missing-calendar reasons and no fabrication.
- Threaded explicit `league`/`season`/`roster` scope through `EvidenceIndex.evidence`, `scoring_at`, `weights_and_meta_from_snapshot`, `build_origin_evidence`, `fit_block_prefit`, service live refresh, ML `FeatureDatasetBuilder`/`build_dataset_from_db`/`build_corrected_dataset_from_db`/`audit_restored_database` (+ cache keys, optional roster CLI), `ReleasedProductionComparatorProvider`, calibration `replay_cases`/`fit_release`, form replay (`LocalRollingOriginBuilder`, `load_snapshot_config`, `run_replay`, CLI), weekly validation (`_load_schedule`, `_read_task5_boundaries`, `_load_config`, `replay`, CLI), role/form/short/thin/absence/joint/advanced/backtest/lead/opportunity/readiness callers and their CLI arguments where present.
- Case input provenance preserves the new scoring/identity/schedule scope fields and labels through `_canonicalize_input_entry` passthrough for C01/C10b/ML consumers. No database schema migration was added (existing `snapshots`, `schedule_revisions`, `matchup_week_boundaries` tables reused; additive API/provenance fields only). Existing single-league snapshot/username refresh compatibility preserved.

## 2. Reproduction before/after

Probe script (`PYTHONPATH=. python` in baseline vs track, temporary SQLite DB): league 1 snapshot Dec 1 10:00 pts=1, league 2 snapshot Dec 1 11:00 pts=3; `EvidenceIndex.evidence('2026-12-02T12:00:00Z', target_date='2026-12-02', league='1', season='2026', calibration_mode='none', include_team=False, include_role_events=False, include_injuries=False, include_schedule=False)`. Also import league-1 season-2025 boundary (known 2025-11-01) and season-2026 boundary (known 2026-11-01); `_boundary_at_origin('2026-12-02T12:00:00Z','1','2025')` vs `schedule.boundaries_for_cutoff(db, league='1', season='2025', cutoff=...)`.

Before (baseline):
```
SCORING {"pts": 3.0}
PROV {"leagueId": null, "rosterId": null, "season": null, "snapshotIssuedAt": "2026-12-01T11:00:00+00:00", "source": "origin_snapshot", "strictPointInTime": true}
BOUNDARY_2025 null
CANONICAL_2025 [1]
```

After (track):
```
SCORING {"pts": 1.0}
PROV {"leagueId": "1", "rosterId": "R1", "season": "2026", "snapshotIssuedAt": "2026-12-01T10:00:00+00:00", "source": "origin_snapshot", "strictPointInTime": true}
BOUNDARY_2025 [1]
CANONICAL_2025 [1]
```

## 3. Changed files and key functions

- `fantasy_projections/replay_origin.py` — C24 scope helpers (`nba_season_for_day`, `_snapshot_scope_record`, `_scope_provenance_from_record`, `_snapshot_content_season`), `EvidenceIndex.from_data`/`_load_inputs` snapshot digests + `revision_token`, `select_snapshot_at`, `scoring_at`, `resolve_weeks_at`, `_boundary_at_origin` (canonical delegation), `schedule_at`/`_schedule_at_uncached` boundary metadata/cache token, `_identity_maps`, `evidence` scope/roster/explicit override/evidenceScope, `fit_block_prefit` prefix calibration scope, `build_origin_evidence`, `weights_and_meta_from_snapshot`, `ReleasedProductionComparatorProvider` scoped key/evidence/output provenance.
- `fantasy_projections/ml_features.py` — scoped `FeatureDatasetBuilder` (roster, cache key, origin-universe snapshot selection via canonical resolver), `_identity_roster_input_entry`/`_schedule_input_entry`/`_scoring_input_entry` provenance fields/revision IDs, `_canonicalize_input_entry` passthrough, `enumerate_origin_universe` schedule/identity/provenance exposure.
- `fantasy_projections/ml_replay.py` — roster/scope kwargs and manifest scope metadata in `build_dataset_from_db`, `build_corrected_dataset_from_db`, `audit_restored_database`; CLI wiring.
- `fantasy_projections/service.py` — structured live-refresh scoring provenance, scoped evidence/schedule boundary metadata, scoped calibration fit call; snapshot lookup remains league/roster scoped.
- `fantasy_projections/calibration.py` — scope/scoring provenance in `replay_cases`/`fit_release` case provenance, cache and replayProvenance.
- `fantasy_projections/form_replay.py` — `load_snapshot_config` canonical scoped selection, `run_replay` season/roster/config provenance labels, `LocalRollingOriginBuilder` scope provenance, `fit_origin_artifacts` scope pass-through with legacy 4-arg hook compatibility, CLI scope args.
- `fantasy_projections/form_validation.py`, `weekly_validation.py`, `role_validation.py`, `short_game.py`, `thin_history.py`, `absence_pilot.py`, `joint_validation.py`, `advanced_validation.py`, `backtest.py`, `lead_calibration_replay.py`, `opportunity_validation.py`, `readiness.py` — scope threading to evidence/scoring/snapshot/calendar resolution, scoped weekly boundary resolver/config, callers' provenance fields and CLI args where present; single-league compatibility retained.
- `fantasy_projections/__main__.py` — `--roster` on ML build commands, `--league/--season/--roster` on corrected-audit, backtest league pass-through.
- `fantasy_projections/test_c24_league_season_scope.py` — new 16-test focused regression module (reproduction, corrections before/after, ambiguity/absent league, roster selection/conflicts, explicit override/claimed strict rejection, season mismatch/legacy inference, 2025/2026 boundaries/canonical equivalence/earlier cutoff/older corrections/different league/missing calendar/postponements/one-game weeks, identity cross-league isolation, caller threading/cache keys, corrected dataset/dataset/comparator/live refresh/lookup under two league scoring configs, strict bonus/threshold and Doubtful/Out-zero preservation).
- `fantasy_projections/fixtures/goal_corrective_b03b/origin_universe_fixture.json` — updated three frozen expected provenance-derived hashes (`pregameMembershipSha256`, `pregameInputProvenanceSha256`, `outcomeAttachmentManifestSha256`) because the C24 expanded input provenance contract intentionally changes those digests for the same 24-case synthetic fixture; all counts/case IDs/other expected fields unchanged. See limitation/handoff note.

No main code, plan, shared-existing, or other-track files were edited. No schema migrations/tables/columns were added or changed. No real candidate fit/activation was performed.

## 4. Shared scoped contract, fixture and manifest deliverables

Published under unique C24 paths in `fantasy_projections/subagent_work/fantasy-projections-goal-corrective-c-shared-20261223-180348/`:

| File | SHA-256 |
| --- | --- |
| `contract/c24-league-season-scope-contract.md` | `909fa90ea073a64588acfc5fcaa1a237e31dc97962920dc72603f9860832652c` |
| `contract/c24-league-season-scope-contract.json` | `1f3fa15331e025528353957893ec5a358fdfce77420b06536663f062885ae22f` |
| `fixtures/c24/README.md` | `7750b07917583900411346344ce8abd7d869b47699b829ef9af1ea735f327e4e` |
| `fixtures/c24/c24-scoped-league-season-fixture.json` | `9cc51bce234a11117ff06dbc9c7b8b3858d951d29f4de53db715684a025378b7` |
| `manifest/c24-scoped-league-season-manifest-20261223-204949.json` | `38180e1cbab884a878abbb16b7c6fb5c25595503d5abe4fc5bb1059979cf7b90` |
| `manifest/c24-scoped-league-season-manifest-20261223-204949.json.sha256` | `6b635c387dd3e89407ca2c9e5173a42224d56fa0f119b44f4f4f468a4e782706` (sidecar records manifest digest `38180e1c…`) |

Fixture is synthetic contract-only (`syntheticOnly=true`, `authoritative=false`, `fixtureClassification=contract_fixture`); includes league/season scoring cases, same-league later correction, roster fallback, ambiguity/fallback, explicit override rejected strict claim, legacy season cases, scoped boundary/schedule/postponement/one-game-week/missing-calendar cases, identity cases and consumer requirements.

## 5. Verification commands and results

All commands used pinned Python `fantasy_projections/.venv/bin/python` with `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1`.

- Static: `python -m py_compile fantasy_projections/*.py` → `PY_COMPILE_ALL_OK`.
- Focused new regression: `python -m unittest fantasy_projections.test_c24_league_season_scope -v` → 16 tests, 16 pass (`OK`).
- Shared fixture consistency probe loaded the shared fixture in a temp DB and verified all 9 scoring cases and calendar expected cases against track code → `ALL True`.
- Replay/identity/ML targeted modules (e.g. `test_replay_origin`, `test_origin_identity`, `test_ml_features`, `test_ml_origin_universe`, `test_ml_corrected_dataset`, `test_origin_feature_audit`, `test_form_replay`, `test_form`, `test_game_set_coverage`, `test_exact_weekly_probability`, `test_ml_candidate_fallbacks`, `test_ml_scoring_adapters`, `test_closing_evidence`, `test_replay_origin_a03b`, `test_released_score_export_a03a`, `test_lead_calibration`, `test_readiness`, `test_advanced_stats`, `test_revision_store`, `test_ml_forest`, `test_ml_forest_oof`) → pass; `test_form_replay` 27/27 after legacy 4-arg `calibration.fit_release` hook compatibility fix.
- Full suite (61 test modules, 1175 tests executed including skips; 7 skips; 0 failures/errors after the two reruns below):
  - Batches G1 (`test_advanced_stats`…`test_form`, 179 tests) pass; G3 (ML components/counts/direct, 140 tests run, 1 class skip) pass; G4 (ML direct OOF/ensemble/features/forest/minutes, 161 tests) pass; G6 (origin/periods/fixtures/prospective/readiness/released export/replay/revision/source/thresholds, 221 tests) pass; G7 (`test_projections`, 131 tests) pass.
  - G2 `test_form_replay` initially errored on a mocked 4-argument calibration hook; fixed compatibility and reran `test_form_replay` 27/27 pass; all other G2 modules pass (179 tests total batch).
  - G5 `test_ml_replay_runner` failed with `PermissionError` writing inside copied fixture bundle because the frozen track `implementation/` tree is read-only; the identical baseline module fails the same way. Reran `test_ml_replay_runner` from a writable mirror of the track package/fixture files → 11/11 pass; all other G5 modules pass (164 tests total batch including runner in mirror).
  - Command pattern used per batch: `PYTHONPATH=. python /tmp/opencode/c24_run_group.py <group> <test modules...>` from track root; the 7 skipped results are existing optional legacy-artifact/fixture skips (plus `test_ml_components_real` class skip when optional real-head artifacts are absent).
- Baseline/main DB integrity: main DB SHA-256 `a5f342656247c9b13bef61624edf07a6d06453a551af69b5c4ab7b5f8128418e`; main backup and baseline DB SHA-256 `0b3f8b7a8205bc03312904da81fcfafc675606450a8d447ca5ff39330f621987` — unchanged.
- Shared manifest sidecar verified: `cd shared/manifest && sha256sum -c c24-scoped-league-season-manifest-20261223-204949.json.sha256` → `OK`.
- Cleanup: temporary probe DB/copy, `/tmp/opencode/c24-*` scratch/mirror and track `__pycache__` removed; baseline data symlink untouched; no probe DB left in track.

## 6. Limitations and blockers

- **Real authoritative calendar/source evidence remains missing (explicit blocker).** Restored main DB still has zero `schedule_revisions` / `matchup_week_boundaries`; C24 did not acquire or fabricate real Sleeper calendar rows, real postponements, or verified actual-start revisions. `_boundary_at_origin`/`schedule_at` now correctly report scoped absence (`NO_MATCHUP_BOUNDARY_REVISION_FOR_REQUESTED_SCOPE` etc.) and are ready for real imports through the normal authorized process (`schedule import-boundaries` / BKA/canonical workflow), but real historical replay/release gates still require genuine calendar/source evidence.
- **Legacy snapshot season metadata.** Existing baseline snapshots lack declared `season`; they resolve by stored content-date inference or explicitly labelled provisional same-league fallback. Conflicting declared/inferred seasons and far/outside-window conflicts are rejected; provisional-season provenance must not be presented as confirmed declared-season evidence by downstream consumers.
- **Synthetic fixtures.** Shared `fixtures/c24` and existing Goal B03b fixture are contract-only; they are not real evidence, OOF folds, comparator pairing or release-gate samples. The B03b fixture's three provenance-derived expected hashes were updated to match the expanded C24 provenance contract; integration coordinator should preserve this intentional fixture update (C07 checksum policy owner should include it when regenerating active manifests).
- **No activation.** No candidate was fitted, selected, promoted or activated; default released model/inactive candidates/pruning-off/raw-PBP-temp-only constraints preserved.
- **Track layout note.** Track `implementation/` fixture tree is a read-only baseline copy, so `test_ml_replay_runner`'s copy-and-mutate fixture tests require a writable mirror (baseline exhibits the same permission failure); this is an environment/track-copy limitation, not a C24 code defect.

## 7. Integration and consumer handoff

- **G1 merge order:** reconcile `replay_origin.py` function hunks first (C24 owns `select_snapshot_at`/`scoring_at`/`_identity_maps`/`_boundary_at_origin`/`schedule_at`/`evidence`); then `ml_features.py`/`ml_replay.py` provenance passthrough and cache keys; then caller/CLI hunks; preserve other tracks' function-level changes (especially C08/C17/C18/C09/C01/C02/C10b). Include the fixture expected-hash update or regenerate it from the merged contract with coordinator/C07.
- **C01:** validate scoring/identity/schedule source entries from case `inputProvenance` using `source`, `leagueId`, `season`, `scoringWeightsSha256`/`scoringVersion`, `snapshotIssuedAt`/`snapshotDigest`/`observationDigest`, `strictPointInTime`, `seasonProvisional`, and explicit mode classification; reject explicit/fallback/alternate modes as actual historical league setting unless explicitly declared. Shared contract JSON lists required fields.
- **C10b/ML:** call `EvidenceIndex.scoring_at(..., league=..., season=..., roster=...)` and `resolve_weeks_at`/`select_snapshot_at`; never silently take cross-league latest snapshot; use `FeatureDatasetBuilder` scoped builder and corrected dataset CLI `--league/--season/--roster`; preserve `origin_snapshot` provenance in artifacts/manifests.
- **Historical replay/comparator consumers:** thread case/snapshot `league/season/roster`; comparator `ReleasedProductionComparatorProvider._evidence_key` includes scope + index revision token; form/weekly/lead `load_snapshot_config`/`_load_config` return deterministic scoped configs and `None`/fallback labels under ambiguity; calibration passes scoped scoring provenance to `fit_release`; adapters should expect additive provenance fields.
- **C04/C15/C16 calendar consumers:** consume `sources.schedule`/`schedule_at` boundary fields (`boundaryRevisionId`, `boundarySource`, `boundaryVerified/Provisional`, `boundaryObservedAt`, `boundarySourceVersion/Hash`, `boundaryReason`, `calendarScope`) and delegate to canonical `schedule.boundary_revision_for_cutoff`/`boundaries_for_cutoff`; do not re-query latest league revision before season filtering; propagate provisional/missing calendar labels honestly into gate evidence.
- **C07:** include new shared c24 contract/fixture/manifest files and the updated B03b fixture hash when performing final live checksum/manifests; keep historical reports/checksums intact.

## 8. Cleanup checklist

- Removed `/tmp/opencode/c24-probe`, `/tmp/opencode/c24-repro.py`, before/after captures, patch scratch, group logs/scripts/mirror, and track `__pycache__`.
- Baseline, main DB, backup and track data symlink preserved unchanged; only new report/patch files added to main `implementation/` and new unique `c24-*` files added to shared directory.
