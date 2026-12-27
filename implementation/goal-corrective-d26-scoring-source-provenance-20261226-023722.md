# D26 — Keep scoring configuration provenance from the source actually used

**Assignment:** D26 (corrective goal after the C merge; [roadmap](../plan/next-model-improvements.md#d26--keep-scoring-configuration-provenance-from-the-source-actually-used), [dispatch brief](goal-corrective-d-dispatch-brief-20261225-181422.md), [pre-fix audit](audit-pre-fix-schedule-provenance-20261225-050941.md#d26--offline-scoring-provenance-invents-a-live-sleeper-observation)).
**Status:** implementation complete in isolated track; no main source/plan edits; no candidate activation.
**Baseline:** frozen goal-D baseline `fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-d-20261225-181422`, run stamp `20261225-181422`, source tree SHA-256 `06697e766a6374be93e3655c5ffb99e4ddad8584ca7fd5cb6f9cc7c8a43f36dd`, plan SHA-256 `6cc08c85175fe881e3dec80a80f9b50f1386d06a0ad0868242137db95885d178`; main DB SHA-256 `f548e75e8bcf843764383670bcb01f878059915d5e4576bc40f0d13901cf01b3` (unchanged after run).
**Track:** `fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-d26-20261225-181422`.
**Focused patch:** `implementation/goal-corrective-d26-patch-20261226-023722.diff` (SHA-256 `59cf1dd12d59b00a1da65ca91305f029da3be46ac2d5d9a375b0a2604d6edf06`; 7 changed files, own slice only; `git apply --check` and post-apply `diff -r` verified on a fresh baseline copy).

## 1. Scope and defect fixed

Before D26, `service._refresh_build` unconditionally sent `scoring_provenance` as a live Sleeper API observation (`mode=live_league_api_scoring_observed_at_refresh`, `configurationClass=live_league_api_fixed_scoring_at_refresh`, `observedAt=issued`) even when `offline=True` used saved offline settings or when an online failure fell back to cached/saved settings. The snapshot payload did not persist scoring source provenance, and later `EvidenceIndex.scoring_at` rebuilt it as `source=origin_snapshot`, `configurationClass=historical_origin_snapshot`, `strictPointInTime=True` without distinguishing a saved/offline, stale cached or legacy body. An offline snapshot body was therefore certified as a historical official scoring observation merely because the replay snapshot had been published.

Implemented:

- `service._refresh_build` now tracks the actual Sleeper input source used and builds a canonical D26 scoring source record before calling the origin builder: `fresh_official_league_api` (online `league_inputs` success), `saved_offline_settings` (`offline=True` saved inputs or online failure with no cache falling back to `saved_inputs`), or `dated_cached_fallback_settings` (online failure reusing the cached `sleeper:<league>:<user>` input, retaining the previous successful refresh timestamp as `observedAt`). The record carries source category, original observation timestamp and timestamp source, exact scoring weights SHA-256/version, league/season/roster scope, source identity and availability/freshness/verification flags.
- The refresh forecast evidence (`EvidenceIndex.evidence(policy="refresh")`) receives the structured record through a private trusted-refresh sentinel; saved offline is labelled saved and non-strict, cached fallback is labelled stale/non-fresh and non-strict with its dated original observation, and only a fresh successful online fetch is `strictPointInTime=True` / `scoringSourceVerified=True`. External caller-supplied weights (including caller dicts that claim live/fresh/strict) remain non-strict fixed alternate inputs (C24 rule preserved).
- Snapshot payloads now persist `scoringProvenance` and mirror it in `sources.scoring` (plus `status`/`fetchedAt`), and `public_meta` exposes the additive `scoringProvenance` field. `service.snapshot`, refresh responses and lookup views therefore report the saved/source classification in forecast metadata.
- `replay_origin` validates embedded snapshot scoring provenance on load (`_normalize_embedded_scoring_provenance`): recomputes weights hash/version, checks scope and declared strict claims, classifies source, availability, observation timestamp and verification, and preserves actual snapshot weights for reproducible grading/threshold replay even when provenance is conflicting/unverified. Legacy snapshots without embedded provenance are handled conservatively using stored `sources.sleeper` (`saved` -> saved offline non-strict; `stale` -> dated cached non-strict; `ok` with `fetchedAt` -> inferred fresh observation; `ok` without timestamp -> conflict/unverified); legacy snapshots with no scoring/sleeper source metadata keep C24 `strictPointInTime` compatibility but expose `scoringSourceVerified=False`, `availability=legacy_snapshot_unverified`, `scoringSourceClass=legacy_snapshot_unverified`.
- `scoring_at` returns the explicit source, observed timestamp, hash/version, scope/source identity, availability, freshness and verification flags; `configurationClass` reflects the actual source configuration for new snapshots while `resolutionClass=historical_origin_snapshot`. Predeclared fallback/unavailable paths also carry the D26 fields.
- Additive propagation was wired into `ml_features._scoring_input_entry` (only when D26 provenance is available, preserving legacy fixture digests), `weekly_validation._load_config`, `form_replay.load_snapshot_config` and `lead_calibration_replay._latest_scoring`.

### Reproduction before/after

Probe (`synthetic/contract-only`, temporary SQLite DB built from the saved offline fixture via `ServiceRefreshCandidateFixtureTest._seed_fixture_db`):

```bash
cd <root>
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python \
/tmp/opencode/d26/probe.py
```

The probe runs `service.refresh(..., offline=True, now=2026-12-02T12:00:00+00:00)` with the saved offline fixture, spies the `EvidenceIndex.evidence(policy="refresh")` scoring provenance, then calls `EvidenceIndex.scoring_at("2026-12-04T12:00:00+00:00", league=..., season="2026", roster="7")`.

Before (frozen baseline):

```
SNAPSHOT_SLEEPER_SOURCE {"fetchedAt": null, "status": "saved"}
SNAPSHOT_SCORING_PROVENANCE_PRESENT False
REFRESH_EVIDENCE_SCORING_PROVENANCE {"approximation": "EXPLICIT_LIVE_LEAGUE_API_SCORING_INPUT", "configurationClass": "live_league_api_fixed_scoring_at_refresh", "liveLeagueApiObservation": {"observedAt": "2026-12-02T12:00:00+00:00", "persistedByRefreshSnapshot": true, "strictPointInTime": false, ...}, "source": "sleeper_league_inputs_at_refresh", "strictPointInTime": false, ...}
SCORING_AT_WEIGHTS_PRESENT True
SCORING_AT_PROVENANCE {"configurationClass": "historical_origin_snapshot", "source": "origin_snapshot", "snapshotIssuedAt": "2026-12-02T12:00:00+00:00", "strictPointInTime": true, ...}
```

After (track):

```
SNAPSHOT_SLEEPER_SOURCE {"fetchedAt": null, "status": "saved"}
SNAPSHOT_SCORING_PROVENANCE_PRESENT True
REFRESH_EVIDENCE_SCORING_PROVENANCE {"approximation": "SCORING_FROM_SAVED_OFFLINE_LEAGUE_SETTINGS_UNVERIFIED_AT_REFRESH", "configurationClass": "saved_offline_league_scoring_at_refresh", "observedAt": null, "observedAtSource": "unavailable_saved_offline_file", "scoringSourceClass": "saved_offline_settings", "strictPointInTime": false, "scoringSourceVerified": false, ...}
SCORING_AT_WEIGHTS_PRESENT True
SCORING_AT_PROVENANCE {"configurationClass": "saved_offline_league_scoring_at_refresh", "observedAt": null, "scoringSourceClass": "saved_offline_settings", "scoringSourceVerified": false, "source": "origin_snapshot", "strictPointInTime": false, ...}
```

Observed vs expected: expected saved input to be labelled saved in both forecast and later origin scoring metadata with no invented official observation timestamp, while still returning the exact snapshot weights; the track produces that result.

## 2. Changed files

| Path | Change |
| --- | --- |
| `fantasy_projections/replay_origin.py` | D26 constants/builders (`SCORING_SOURCE_PROVENANCE_VERSION`, `build_scoring_source_provenance`, `scoring_weights_sha256`), snapshot provenance validation/normalization and legacy inference, trusted refresh structured provenance support in `evidence()`, D26 fields in `select_snapshot_at`/`scoring_at`, fixed-alternate/untrusted-claim handling. |
| `fantasy_projections/service.py` | Track actual Sleeper input source in `_refresh_build` (offline saved, fresh online, cached fallback, saved fallback), build/pass D26 scoring provenance into refresh evidence, persist `scoringProvenance` + `sources.scoring` in snapshot payload, expose `scoringProvenance` in `public_meta`. |
| `fantasy_projections/ml_features.py` | Conditional additive D26 scoring provenance fields in `_scoring_input_entry`, canonical input provenance passthrough list, and returned metadata (only when `provenanceAvailable` is true; legacy fixture digests unchanged). |
| `fantasy_projections/weekly_validation.py` | Propagate `scoringSourceClass`, source identity, availability, observed timestamp, verification status and actual `configurationClass` into weekly snapshot scoring metadata. |
| `fantasy_projections/form_replay.py` | Propagate D26 scoring source classification/observed timestamp/availability/verification and configuration class in `load_snapshot_config`. |
| `fantasy_projections/lead_calibration_replay.py` | Propagate D26 scoring source classification/identity/availability/observed timestamp in diagnostic latest-snapshot provenance. |
| `fantasy_projections/test_d26_scoring_source_provenance.py` | New 10-test focused regression module (offline saved, fresh online, stale cached, saved fallback, future-known scoring change/scoped configs, fixed alternate/untrusted claim, legacy/no provenance, legacy sleeper-status inference, tampered/conflicting provenance reproducibility, scorable snapshots/stable scorecard grouping). |

No schema migration, table, column, `openapi.json` or fixture changes were added. No main source, plan, main DB, backup, baseline or other-track files were edited.

## 3. Implementation contract

- **Version:** `replay_origin.SCORING_SOURCE_PROVENANCE_VERSION = "d26-scoring-source-provenance-1"`; C24 scope contract remains `c24-league-season-scope-1`.
- **Source classes (`sourceClass` / `scoringSourceClass`):** `fresh_official_league_api`, `saved_offline_settings`, `dated_cached_fallback_settings`, `fixed_alternate_scoring`, `legacy_snapshot_unverified`, `predeclared_fallback_weights`, `unavailable`.
- **Snapshot payload fields:** top-level `scoringProvenance` and `sources.scoring` carry `contractVersion` (`d26-scoring-source-provenance-1`), `provenanceContractVersion`, `provenanceAvailable`, `provenanceInferred`, `source`, `sourceClass`/`scoringSourceClass`, `mode`/`sourceMode`, `configurationClass`/`sourceConfigurationClass`, `availability`/`scoringAvailability`, `observedAt`, `observedAtSource`, `availableAt`, `freshAtRefresh`, `officialLeagueApiObserved`, `verifiedAtObservation`, `verifiedAtRefresh`, `strictPointInTime`, `scoringSourceVerified`, `strictEvidenceBasis`, `strictClaimRejected`, `scoringProvenanceStatus`, `provenanceConflicts`, `scoringVersion`, `scoringWeightsSha256`, `leagueId`/`season`/`rosterId`, requested scope fields, `sourceIdentity`, `approximationLabels`, `fallback`, `snapshotIssuedAt` (stored snapshot record), optional `liveLeagueApiObservation` and `error`. `sources.scoring` additionally carries `status` (`ok`/`saved`/`stale`) and `fetchedAt`.
- **Refresh source semantics:**
  - Online `sources.league_inputs` success: `sourceClass=fresh_official_league_api`; `observedAt=issued` (`observedAtSource=refresh_issue_timestamp`), `availability=fresh_official_observation`, `freshAtRefresh/officialLeagueApiObserved/verifiedAtObservation/verifiedAtRefresh/strictPointInTime/scoringSourceVerified=true`.
  - `offline=True`: `saved_offline_settings`; `observedAt=null`, `observedAtSource=unavailable_saved_offline_file`, `availability=saved_offline`, strict/verified false, label `SCORING_FROM_SAVED_OFFLINE_LEAGUE_SETTINGS_UNVERIFIED_AT_REFRESH`.
  - Online failure with cached Sleeper input: `dated_cached_fallback_settings`; `observedAt` = previous cached refresh `issued` timestamp (`observedAtSource=cached_previous_refresh_issue_timestamp`), `availableAt=current issued`, `availability=stale_cached_fallback`, `officialLeagueApiObserved/verifiedAtObservation=true` (at the old timestamp), `freshAtRefresh/verifiedAtRefresh/strictPointInTime/scoringSourceVerified=false`, `fallback=true`, label `SCORING_FROM_STALE_CACHED_LEAGUE_SETTINGS_FALLBACK`. `sources.sleeper.status=stale`.
  - Online failure without cache -> `sources.saved_inputs`: `saved_offline_settings` with `source=saved_offline_league_settings_fallback`, `availableAt=issued`, `availability=saved_offline_fallback`, `observedAt=null`, `fallback=true`, labels saved + saved-fallback; `sources.sleeper.status=saved`.
- **Resolver (`EvidenceIndex.scoring_at` / `weights_and_meta_from_snapshot`):** returns actual snapshot weights regardless of provenance conflict/unverification, with `scoringWeightsSha256`, `scoringVersion`, `source=origin_snapshot`, `scoringMode=origin_snapshot`, `resolutionClass=historical_origin_snapshot`, actual `configurationClass`, `scoringSourceClass`, `scoringSource`, `scoringSourceIdentity`, `availability`, `observedAt`, `observedAtSource`, `availableAt`, freshness/verification flags, `provenanceAvailable`, `provenanceInferred`, `provenanceConflicts`, `scoringProvenanceStatus`, `snapshotScoringProvenance`, and merged `approximationLabels`. Only a fresh, complete, scope-consistent official API record yields `strictPointInTime=true` / `scoringSourceVerified=true`; saved offline/cached/fixed alternate/legacy/conflicted records are false. Legacy snapshots with no provenance/sleeper metadata preserve C24 `strictPointInTime=true` for compatibility but expose `scoringSourceVerified=false` and `legacy_snapshot_unverified`; legacy snapshots storing `sources.sleeper.status=saved/stale/ok` are classified conservatively as saved/cached/fresh-inferred respectively (`provenanceAvailable=false`, `provenanceInferred=true`).
- **Conflict/tamper handling:** hash mismatch, scoring version mismatch, league/season/roster scope mismatch, invalid/missing fresh observation timestamp, unrecognized source class, or a declared strict claim on a non-verified source become `provenanceConflicts` + `provenance_conflict_unverified` / `SNAPSHOT_SCORING_PROVENANCE_CONFLICT`, never an exception, and weights remain reproducible for grade/threshold replay.
- **Explicit/fixed alternate and fallback:** caller-supplied explicit weights (including any caller-claimed live/fresh record outside the trusted refresh call) are `fixed_alternate_scoring`, `availability=fixed_alternate_scoring`, `provenanceAvailable=false`, strict/verified false; `userAuthorized`/supplied provenance is retained under `suppliedProvenance` and `scoringSourceIdentity`. Predeclared fallback is `predeclared_fallback_weights`; unavailable is `unavailable`.
- **Missing value/edge behavior:** `observedAt`/`observedAtSource` are `null` when no dated observation exists; saved offline never invents an observation timestamp; `scoring_at` weights are still returned when provenance conflicts; legacy preference to C24 contract fields is preserved. No migration added.

## 4. Verification commands and results

All commands used the pinned Python `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python` with `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.` from the track root.

- Static: `python -m py_compile fantasy_projections/*.py` → `PY_COMPILE_ALL_OK`.
- New focused regression: `python -m unittest fantasy_projections.test_d26_scoring_source_provenance -v` → **10 tests, 10 pass (`OK`)**.
- Closest related existing modules:
  - `python -m unittest fantasy_projections.test_c24_league_season_scope -v` → 16/16 pass.
  - `python -m unittest fantasy_projections.test_replay_origin -v` → 26/26 pass.
  - `python -m unittest fantasy_projections.test_d26_scoring_source_provenance fantasy_projections.test_c24_league_season_scope fantasy_projections.test_replay_origin fantasy_projections.test_lead_release_selection fantasy_projections.test_c08_injury_origin_history fantasy_projections.test_injury_report_history` → 110 tests, pass (4 skips).
  - `python -m unittest fantasy_projections.test_form_replay fantasy_projections.test_c16a_form_weekly_replay fantasy_projections.test_c16c_replay_scoring_evidence` → 55 tests, 54 pass, 1 failure (`test_run_replay_short_circuits_unavailable_holdout_without_fitting`: `predeclaration.sha256Matches` false). The identical test fails the same way on the unmodified frozen baseline copy (verified separately), so it is a pre-existing baseline/environment issue unrelated to D26; the other modules pass.
  - `python -m unittest fantasy_projections.test_ml_features fantasy_projections.test_ml_origin_universe fantasy_projections.test_origin_feature_audit fantasy_projections.test_ml_corrected_dataset` → 71/71 pass.
  - `python -m unittest fantasy_projections.test_thresholds fantasy_projections.test_lead_calibration fantasy_projections.test_calibration_target_labels` → 49/49 pass.
  - `python -m unittest fantasy_projections.test_c11_prefix_fit_cache fantasy_projections.test_calibration_selection_gate fantasy_projections.test_readiness fantasy_projections.test_c16c_replay_scoring_evidence` → 54 tests pass (1 skip).
- Patch apply check: `cp -a <baseline> /tmp/opencode/d26-applycheck && cd /tmp/opencode/d26-applycheck && git apply --check <patch>` → exit 0/no output (`APPLY_CHECK_OK`); `git apply <patch>` + `diff -r` against track → `TREE_MATCH_OK`.
- Main DB integrity: `sha256sum data/player-projections.sqlite3` → `f548e75e8bcf843764383670bcb01f878059915d5e4576bc40f0d13901cf01b3` (matches baseline manifest, unchanged). No DB writes were made outside temporary databases under `/tmp/opencode/d26*`.

## 5. Regression coverage

- Offline saved refresh: saved source status and `sources.scoring` saved; forecast evidence `sourceClass=saved_offline_settings`, no live observation block/timestamp, non-strict, saved label; later `scoring_at` preserves saved class, null `observedAt`, saved availability, exact weights hash/version/scope, weights equal snapshot; `public_meta`/refresh response exposes it. (Reproduction defect.)
- Successful online fixture: `sourceClass=fresh_official_league_api`, `observedAt=issued`, `observedAtSource=refresh_issue_timestamp`, `availableAt=issued`, freshness/official/observation/refresh verification true, strict true, identity endpoint/cache key, exact hash; forecast evidence live observation block verified; later `scoring_at` strict/verified with true observation.
- Stale cached fallback: original prior online refresh timestamp preserved as `observedAt` (not current issue time), `availability=stale_cached_fallback`, `freshAtRefresh=false`, `verifiedAtRefresh=false`, `strictPointInTime=false`, `officialLeagueApiObserved/verifiedAtObservation=true`, cached label, `sources.sleeper` stale; forecast evidence and later `scoring_at` agree; weights remain usable.
- Saved fallback after online failure without cache: `sources.sleeper` saved/fetchedAt null, saved offline class with `availability=saved_offline_fallback`, `fallback=true`, saved + saved-fallback labels, no observation timestamp, non-strict; later resolver preserves it.
- Future-known scoring change: Dec 4 origin resolves the Dec 2 snapshot weights A (not the Dec 6 change B); Dec 8 resolves B with distinct hash/issuance; saved classification retained.
- Two league/season configurations with distinct weights: scoped resolver returns each league/season/roster configuration, distinct hashes/versions, correct provenance scope; mismatched season uses declared fallback with non-strict fallback provenance.
- User-authorized fixed alternate: explicit weights + fixed-alternate/user-authorized provenance labelled `fixed_alternate_scoring`, non-strict, no observation/availability fabricated, hash/scope preserved, authorization preserved; forged caller-supplied fresh/live D26 record rejected as unverified fixed alternate with `strictClaimRejected`.
- Scorable saved snapshots and stable scorecard grouping: three saved snapshots (two distinct league/season configs with saved offline provenance, one legacy snapshot) are all graded by `update_scorecard`/`scorecard`; model groups keep distinct `scoringVersion` values and repeated reads are stable; weights still resolve for threshold replay despite unverified provenance.
- Legacy/old artifacts: snapshot without provenance/sleeper metadata returns exact weights for threshold replay with legacy-unverified metadata (C24 strict selection compatibility kept); legacy snapshots with `sources.sleeper` saved/stale/ok/fetchedAt-missing are classified conservatively as saved/cached/fresh-inferred/conflict respectively.
- Tampered/conflicting provenance: wrong weights hash, strict claim on saved offline, incomplete fresh observation metadata, and league/season/roster scope mismatches all remain reproducible (actual weights returned) while flagged `provenance_conflict_unverified`/`SNAPSHOT_SCORING_PROVENANCE_CONFLICT` with precise conflict codes and non-strict verification flags.

## 6. Limitations, handoff and merge instructions

- **Dependencies / integration order:**
  - **D01a (`calibration.py`, `calibration_origin.py`):** consume `evidence["scoringProvenance"]` D26 fields (`scoringSourceClass`, `availability`, `observedAt`, `freshAtRefresh`, `verifiedAtObservation`, `verifiedAtRefresh`, `scoringSourceVerified`, `strictPointInTime`, `provenanceConflicts`, `scoringWeightsSha256`) for live fit eligibility. Only `fresh_official_league_api` with `scoringSourceVerified=true`, no conflicts and `observedAt` present should qualify a live fit; saved offline, stale cached, fixed alternate, legacy and conflicted scoring must stay non-authoritative/diagnostic. D26 did not edit D01a files.
  - **D12 (refresh/publication observation time):** fresh online `observedAt` currently uses the refresh issue clock (`issued`, tagged `observedAtSource=refresh_issue_timestamp`); cached fallback uses the cached prior refresh issue timestamp. D12 should replace the fresh-online observation timestamp with the actual fetch/request observation time so a backdated request cannot imply earlier observation, preserving `observedAtSource` and snapshot provenance validation. Snapshot scoring provenance acceptance already tolerates any canonical `observedAt` and keeps strictness gated on fresh/official/verified flags.
  - **D14 (`openapi.json` + response-contract tests):** `public_meta` now includes additive nullable `scoringProvenance` and snapshot `sources.scoring` is present on new snapshots; legacy snapshots may return `null`/omit it. D14 should document these additive public fields in the published OpenAPI schemas. D26 deliberately did not edit `openapi.json`.
  - **D38/other scoring consumers:** backtest/case provenance already forwards `evidence["scoringProvenance"]`; additive D26 fields flow through without changing scoring values. `ml_features._scoring_input_entry` adds D26 fields only for snapshots with `provenanceAvailable=true`, so existing legacy fixture digests were not changed.
- **Shared-file collision points:**
  - `replay_origin.py`: D26 adds constants/helpers after `_scope_digest`, extends `_scope_provenance_from_record` observation only when embedded provenance exists, extends `_validate_snapshot_scoring`/`select_snapshot_at`/`scoring_at`, adds `_trusted_scoring_source` kwarg and trusted/untrusted branches in `evidence()`. Reconcile function-level hunks with D01b (replay_origin artifact consumption), D07/D12/D16 snapshot selection/availability and C24 base changes; keep C24 legacy expectations intact.
  - `service.py`: D26 changes `_refresh_build` input source classification (replacing the unconditional live provenance block), evidence call kwargs, payload `scoringProvenance`/`sources.scoring`, and `public_meta`. Merge against D01b/D12/D15/D36 hunks carefully; preserve D12 timing fields and D01b artifact/fallback gates.
  - `ml_features.py`: small conditional `_scoring_input_entry`/passthrough hunk; reconcile with D02/D17/C25 changes and preserve fixture digests.
  - `weekly_validation.py`, `form_replay.py`, `lead_calibration_replay.py`: small metadata propagation hunks; reconcile with their primary owners and rerun their modules.
- **Checks coordinator must rerun after merge:** full `py_compile`, new `test_d26_scoring_source_provenance`, `test_c24_league_season_scope`, `test_replay_origin`, refresh fixtures (`test_lead_release_selection`, `test_c08_injury_origin_history`, `test_injury_report_history`, `test_final_coverage`), `test_thresholds`, `test_lead_calibration`, `test_ml_features`, `test_ml_origin_universe`, `test_origin_feature_audit`, `test_ml_corrected_dataset`, `test_form_replay`/`test_c16a_form_weekly_replay`/`test_c16c_replay_scoring_evidence`, `test_c11_prefix_fit_cache`, `test_calibration_selection_gate`, `test_readiness`, plus D01a/D12/D14 integration checks and an HTTP schema validation on refreshed and legacy snapshots. Re-run restored-DB refresh/read checks with a writable restored copy; keep `openapi.json` changes with D14.
- **Portable reproduction command** (from integrated source):
  `PYTHONPATH=. <pinned-python> -m unittest fantasy_projections.test_d26_scoring_source_provenance.OfflineAndOnlineRefreshProvenanceTest.test_offline_refresh_labels_saved_in_forecast_and_origin_scoring -v`
  (uses temporary synthetic SQLite DBs and mocked/saved local fixtures only; expected `OK` and assertions that saved offline is labelled saved in forecast and later origin scoring metadata).
- **Unresolved limitations / missing real-data verification:** no real network Sleeper fetch or real-data refresh was performed; online/cached paths are synthetic contract fixtures with mocked `sources.league_inputs`/`http_json`/`latest_injuries`. The fresh-online true wall-clock observation timestamp remains D12's contract; current offline validation matches the refresh issue clock pattern. Main DB was only read in one read-only query to inspect legacy snapshot shapes; no main DB writes. Candidate activation and real predictive/release evidence remain separate and untouched.

Only the report and patch files were written in main `fantasy-projections/implementation/`; no main source, `plan/`, DB, backup, frozen baseline or other-track edits were made.
