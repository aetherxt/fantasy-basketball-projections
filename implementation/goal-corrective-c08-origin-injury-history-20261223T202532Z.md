# C08 — Durable origin-known injury edition history selection and provenance

- **Generated (UTC):** `2026-12-23T20:25:32Z` (`20261223T202532Z`; run stamp `20261223-180348`)
- **Assignment:** second post-merge corrective goal **C08** ([brief](../plan/corrective-second-followup/c08-origin-injury-history.md)); audit finding C08 in [audit-additional-corrective-findings-20261223-170733.md](audit-additional-corrective-findings-20261223-170733.md)
- **Track (writable):** `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-c08-20261223-180348`
- **Frozen baseline (read-only):** `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-c-20261223-180348`
  - `data/player-projections.sqlite3` SHA-256 `0b3f8b7a8205bc03312904da81fcfafc675606450a8d447ca5ff39330f621987` (`BASELINE.json` `baselineDbSha256`; read-only `0444`; unchanged)
  - Main raw database SHA-256 `a5f342656247c9b13bef61624edf07a6d06453a551af69b5c4ab7b5f8128418e` (read-only probe before/after unchanged)
  - Baseline source hashes: `injury_report_history.py` `a56f615bc39f718ed70c7e074d721693c133fe35d3241c6e95936c1802e53b65`, `replay_origin.py` `3f95a5ceb6685658e5cd5a304b937b313ed322c3919d1236755666cc60120d50`, `ml_features.py` `4dccdf4b72841fe574c09e96e946eeccdc50ed5be3300fdfd2126385f38d01d5`, `model.py` `c036293766c5e18b41206f6ec31061be2bd827d2f059f237a92a1e287986e596`, `service.py` `7c21f3bd515367e54bd6e30912efb2848e66983e05a923b1f33a278f4ec1e770`
- **Pinned Python:** `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python`
- **Thread environment:** `OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2`
- **Focused patch:** `implementation/goal-corrective-c08-patch-20261223T202532Z.diff` (`2405` lines, `125101` bytes, SHA-256 `e1ab512774380b7f59218babc311d98a3d24419782a51f943fe9edd7ebd902cf`); `patch --dry-run -p1` against frozen baseline succeeded for all 9 files.
- **Shared contract/fixtures/manifest:** `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-goal-corrective-c-shared-20261223-180348/`
  - `contract/c08-injury-origin-replay-contract.json` SHA-256 `107cd90f8a5910d399bebe4d1d3766b21d01a234f4be9e06248e07151a93163b`
  - `fixtures/c08/injury-origin-editions-fixture.json` SHA-256 `a10e97ac211eb79d114ded9dede9f49272f832f902fd23037295d1dcf26cd1c1`
  - `fixtures/c08/injury-origin-live-only-fixture.json` SHA-256 `5658fa3e787b87d4719d097dc4e0ff0b957a1185b552ef1a4d96bcc4a688cab8`
  - `manifest/c08-injury-origin-history-manifest.json` SHA-256 `0f30776c945321bab16a6f58a461670a90a01ecb4c2066eb9708ba8a986127c1` (+ `.sha256` sidecar)

## 1. Outcome and scope

`EvidenceIndex._injuries_at` no longer reads latest-only `future_injuries`/legacy inputs with publication-only filtering. DB-backed origin evidence now uses the durable `injury_report_history.replay_injuries_at` adapter in explicit `durable_strict` mode: an injury edition is eligible only when both publication and earliest recorded observation are at or before the origin (equality included). Exact edition/clearing identity, publication, observation, selected availability (`max` required observation/publication timestamps), source, content hash, ambiguity and clear proof are carried into injury entries, `injuryProvenance`, `sources.injuries` and ML case input provenance.

Live refresh preserves B08 behavior: a valid fetched Out/Doubtful report can still gate the live forecast to zero when durable persistence fails; source diagnostics report `historyDisposition`/`liveOnly`, and the live override remains separate from strict durable history. Raw live-only/legacy rows never make `strictPointInTime` true or yield authoritative ML `injuries` provenance, even in the same refresh. Ambiguous `status=None` entries are normalized explicitly to unknown and never trigger Out/Doubtful zero; `model.forecast` and the origin forecast path no longer call `.casefold()` on `None`.

No defaults, scoring weights, Lock-In `>` rules, Sleeper bonuses, refresh-on-request, opt-in pruning, raw PBP temp-only behavior, no-auto-fit rules or inactive candidate states were changed. No model candidate was activated. No main/plan/shared-existing edits; no SQL schema migration or OpenAPI/API endpoint change was needed.

### Changed files (baseline-relative)

| File | Change | Track SHA-256 |
| --- | --- | --- |
| `fantasy_projections/injury_report_history.py` | Enriched as-of status/submission/clear/ambiguity provenance with exact edition/clear IDs, content hash, observation count, selected availability and clear proof; `replay_injuries_at` returns complete provenance; strict `strictPointInTime` reflects durable data availability | `fbfdd4cb9b4081c312f3527787ee0c4c836a24f905e7d721c303e8ee7f2f1ae3` |
| `fantasy_projections/replay_origin.py` | Explicit `pit-injury-replay-1` policy (`durable_strict` default DB path, opt-in `legacy_retrospective_diagnostic`), durable adapter wiring, content digest/cache identity helpers, prefix cache injury component, safe forecast injury provenance | `b3a1996984d4630dbc6dd3829f715aaeaba14c01707d02bfb88e9dc7a8311284` |
| `fantasy_projections/ml_features.py` | Durable-strict vs legacy-diagnostic injury input entries, exact edition/clear/observed/selected-availability/ambiguity provenance, authoritative quality `recorded_observation`, non-authoritative legacy labels, safe ambiguity status handling, passthrough and source observation updates | `a458f1d798a0e5ae7e71573bb001438181e0a42600adf6f06e0c60df208be17b` |
| `fantasy_projections/model.py` | `forecast` normalizes missing/ambiguous status to explicit unknown without `.casefold()` crash; Out/Doubtful zero only for verified non-empty status | `a6e2c255e061cb5a0183be21553dc4ebca4db570c055aab4b9700b114d3da94f` |
| `fantasy_projections/service.py` | Safe live injury status/out-map handling for missing/ambiguous status; keeps live refresh override separate from durable origin evidence | `8498c430d4df6599e8345ae8098727f2f25e3588e9462fbfef70d3e6d45b4fb2` |
| `fantasy_projections/test_c08_injury_origin_history.py` | New 20-test C08 regression module (new file) | `7c8ed72dc6d2fa7418a740140f570ed0e27bdbbac6894c0ed9e9fca8074fa0b1` |
| `fantasy_projections/test_replay_origin.py` | Revision invariance test seeds durable editions instead of latest-only `future_injuries`; normalized lowercase adapter statuses | `ffa2ac9dcb674b4d68ab32f2b1a984c1074d7afcd2c33f96be7017217fdf7aac` |
| `fantasy_projections/test_ml_origin_universe.py` | Fixture DB seeds durable injury edition via `ingest_edition` instead of legacy `future_injuries` array | `a339e4eb536097d3aa67ff6a6ffdf6c88ec66e467fe86a0a5993bb9ba06e256d` |
| `fantasy_projections/fixtures/goal_corrective_b03b/origin_universe_fixture.json` | Updated expected pregame membership / input provenance / outcome-attachment manifest hashes after corrected injury provenance | `4779830d412c99399adf726237e7604b2c5c66b869db8ea6a9381a47a75f06e9` |

`test_injury_report_history.py` was left byte-identical to baseline (RefreshEntrypointTest helpers are reused by the new C08 test module).

### Changed functions / helpers / contract surface

- `injury_report_history.py`: new `_selected_availability`; enriched `_resolve_statuses(..., availability)`, `_resolve_team_submissions(..., availability)`, `_edition_summary`, `_legacy_status_entry`, `status_as_of`, `replay_injuries_at`. No schema or migration change.
- `replay_origin.py`: new `INJURY_REPLAY_POLICY_VERSION="pit-injury-replay-1"`, `INJURY_REPLAY_MODES`, `_injury_selected_availability`, `injury_replay_revision_digest`, `injury_cache_identity`; `EvidenceIndex.__init__`, `EvidenceIndex.from_data`, rewritten `EvidenceIndex._injuries_at`, optional `injury_mode` on `EvidenceIndex.evidence`, prefix calibration cache key injury component, `production_forecast` safe injury provenance fields.
- `ml_features.py`: new `_injury_entry_is_durable_strict`, `_injury_evidence_provenance`, `_injury_input_entry`; rewritten `_injury_status`; updated `build_case_input_provenance`, `_canonicalize_input_entry` passthrough, `canonical_source_observations`.
- `model.py`: `forecast` start availability/status normalization.
- `service.py`: safe injury status test in refresh out-map and safe `statusPublishedAt` filter.
- Additive internal evidence/ML provenance fields only; no change to public HTTP/OpenAPI schemas or database migration version. Optional `injury_mode` argument defaults to existing sentinel (`None` -> `durable_strict` for DB; diagnostic only for pure `from_data` legacy fixture arrays).

## 2. Reproduction before/after

Fixture: `RefreshEntrypointTest._seed_refresh_fixture`; force `history.ingest_edition` to raise `RuntimeError('persistence failed')`; report publication `18:00`, refresh `2026-12-10T18:30:00+00:00`, query origin `2026-12-10T18:15:00+00:00`.

**Before (frozen baseline):**
- `sources.injuries`: `status=ok`, `historyDisposition=transient_failure`, `liveOnly=true`.
- `EvidenceIndex.evidence["injuries"][('0022600902','12345')]` = `{'status': 'Out', ..., 'statusPublishedAt': '2026-12-10T13:00:00-05:00'}`; `sources.injuries.strictPointInTime=True`; note `stored injury rows filtered by statusPublishedAt <= origin`.
- Durable adapter `replay_injuries_at` returned `{}` but `provenance.status='unavailable_no_report_editions'`, `strictPointInTime=True`.
- ML case `knownStatus={'reported': True, 'category': 'out', 'override': True, ...}`, `coverage.statusOverride=True`, `sources.injuries.status='used'` (authoritative-looking).
- Full origin forecast `forecastBasis='official_status_zero'`, availability status `Out`.

**After (track):**
- Same live refresh diagnostics and live snapshot forecast remain `official_status_zero` (B08 live-only behavior preserved).
- `EvidenceIndex.evidence["injuries"]` has no entry for `0022600902|12345`; `injuryProvenance`: `mode='durable_strict'`, `status='unavailable_no_report_editions'`, `strictPointInTime=False`, `authoritative=False`, `legacyInputsIgnored=True`, `latestOnlyInputsUsed=False`, `liveStatusUsed=False`, `rowsKnown=0`.
- Durable adapter `replay_injuries_at` returns `{}` with `status='unavailable_no_report_editions'`, `strictPointInTime=False`.
- ML case `knownStatus.reported=False`, `coverage.statusOverride=False`, `status_override=0`, `status_reported=0`, `inputProvenance.sources.injuries.strictPointInTime=False`, no `injuries` input entry.
- Full origin forecast `forecastBasis='assumes_playing'`, availability status `unknown`.

Additional matrix verified in `test_c08_injury_origin_history.py` (20 tests): accepted edition observed at 18:30 queried before (18:15, 18:29:59) and at equality (18:30); retry at 18:35 never backfills 18:15/18:30; duplicate observation preserves edition/content/selected availability; newer derived clear with submitted team slot does not overwrite historic Out and survives failed latest-only Out update; missing/not_yet_submitted/conflict/unknown team slots never clear; same-publication conflict/append ambiguity yields explicit unknown no zero/no `.casefold()` crash; legacy-only DB row and pure fixture legacy arrays are diagnostic-only non-authoritative; future/later-observed reports excluded; absent durable history unknown/assumes-play; content/cache identity deterministic and changes with vintage; read-only main DB probe non-mutating.

## 3. Exact commands and results

All Python commands use pinned `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python` with thread env `OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1`.

- `python -m py_compile fantasy_projections/injury_report_history.py fantasy_projections/replay_origin.py fantasy_projections/ml_features.py fantasy_projections/model.py fantasy_projections/service.py fantasy_projections/test_c08_injury_origin_history.py fantasy_projections/test_injury_report_history.py fantasy_projections/test_replay_origin.py fantasy_projections/test_ml_origin_universe.py` — passed (`py_compile-ok`).
- Targeted C08/new + affected modules:
  `python -m unittest fantasy_projections.test_c08_injury_origin_history fantasy_projections.test_injury_report_history fantasy_projections.test_replay_origin fantasy_projections.test_ml_features fantasy_projections.test_origin_feature_audit fantasy_projections.test_origin_identity fantasy_projections.test_ml_components fantasy_projections.test_ml_components_real fantasy_projections.test_ml_replay fantasy_projections.test_ml_corrected_dataset fantasy_projections.test_ml_ensemble_evidence fantasy_projections.test_ml_candidate_fallbacks fantasy_projections.test_ml_prediction_contract fantasy_projections.test_ml_origin_universe`
  — `Ran 276 tests in 49.030s — OK (skipped=4)`.
- New C08 module alone: `Ran 20 tests in 2.539s — OK`.
- `test_ml_replay_runner` after marking track A06a fixture bundle files writable (existing baseline files were read-only; content/hashes unchanged): `Ran 11 tests in 20.233s — OK`.
- Full track suite (all 57 test modules):
  `Ran 1179 tests in 750.866s — OK (skipped=7)` (exit 0)
  Note: first full run had 6 environment-only errors/failures in `test_ml_replay_runner` because the copied A06a fixture bundle under the track was read-only (`PermissionError`); after `chmod u+w` only on that track fixture bundle (content unchanged), the rerun passed.
- Read-only main DB probe (`sqlite3 file:...?mode=ro`, `EvidenceIndex.evidence(..., policy='strict', include_injuries=True)`): main raw SHA-256 unchanged `a5f342656247c9b13bef61624edf07a6d06453a551af69b5c4ab7b5f8128418e`; `injury_report_editions=0`, observations/statuses/clears `0`; `future_injuries` input present; strict injury evidence `0` rows, `status='unavailable_no_report_editions'`, `strictPointInTime=False`, `legacyInputsIgnored=True`, `latestOnlyInputsUsed=False`, `liveStatusUsed=False`.
- Shared fixture/manifest hash verification: `sha256sum -c` / manifest values below.

## 4. Integration and consumer handoff

- **C01:** contract publishes the `injuries` source family authority rules, exact revision identity payload (`editionId`/`clearingEditionId`/`priorEditionId`/content hash/observed/selected availability/ambiguity/clear proof), explicit unavailable proof at origin, and non-authoritative legacy/live-only labels. C01 still owns the requirement-completeness mapping and validator binding to frozen rows.
- **C10b:** use `EvidenceIndex.evidence(origin, policy='strict', include_injuries=True)` per origin or `replay_origin.injury_cache_identity`/`injury_replay_revision_digest`; never use target-day current fetch or latest-only `future_injuries` as pregame input. Published fixture `fixtures/c08/injury-origin-editions-fixture.json` covers accepted boundary, newer clear/missing submission, same-publication ambiguity and legacy-only cases.
- **C11:** `injuryCacheIdentity` fields are published in the contract and exposed by `replay_origin.injury_cache_identity(evidence)`; `EvidenceIndex.evidence` `prefix_calibration` key now includes `("injury", policyVersion, policy, availability, revisionDigest)`. C11 still owns the full consumed-state prefix fit cache rewrite (`fit_prefix_models` object-id keys, team/role/calibration variation) and must preserve this injury component. Fixture `fixtures/c08/injury-origin-live-only-fixture.json` covers failed live-only vs accepted retry observation boundary.
- **Live refresh/B08 seam:** `service.py` keeps `sources.injuries.history*` diagnostics and live-only override; strict evidence builder ignores raw latest-only/live inputs. Reconciliation should preserve both sides of this separation.
- **Fixture note:** `test_ml_origin_universe.py` setup now seeds a durable synthetic edition rather than legacy `future_injuries`; its B03b expected membership/input-provenance/outcome-attachment hashes were updated accordingly (3 hash fields). `test_replay_origin.py` invariance setup uses durable editions; adapter statuses are normalized lowercase (`out`/`questionable`).

## 5. Limitations, evidence gaps, and blockers

- **Real source/evidence gap:** the frozen main database has **zero** durable injury report editions/observations/statuses/clears and an empty `future_injuries` legacy input. No real historical injury edition timeline or observation history exists to replay at origin. Therefore no real historical injury-based forecast/calibration/ML evidence is claimed; all new tests and shared fixtures are synthetic contract tests only.
- **No actual injury forecast training** was performed (not required by C08); no release gate/activation state changed.
- **C01/C10b/C11 integration remains downstream owner work:** C01 completeness validator wiring, C10b released calibration origin injury consumption and C11 full prefix-fit cache key replacement are not claimed complete by C08; handoff contract/fixtures and current-code seams are published.
- **ML validation origin equality note:** `EvidenceIndex`/durable adapter allow origin equality (`published <= origin`, `observed <= origin`) and ML provenance sets `availableAt=max(published, observed)`; the existing C01/A01b `validate_case_input_provenance` strict-cutoff validator continues to require input availability strictly before origin unless C01 revises that contract, so equality-origin ML validation remains labelled diagnostic under existing validation rule.
- **Known baseline environment note:** track copies inherit read-only `implementation/` files; report/patch creation requires making the track `implementation/` directory writable (track-only metadata), and `test_ml_replay_runner` requires the track A06a fixture bundle files to be writable. No file contents/hashes changed for A06a bundle.
- **Cleanup:** temp probes/logs under `/tmp/opencode/c08-*` removed; baseline DB and main DB hashes unchanged; track `__pycache__` removed.
