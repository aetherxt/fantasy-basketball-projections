# C10b — Released calibration origin-known target identity and historical input revisions

**Assignment:** C10b (second post-merge corrective goal; [brief](../../plan/corrective-second-followup/c10b-calibration-origin-context.md); [audit](../audit-additional-corrective-findings-20261223-170733.md#c10b--released-calibration-predicts-using-actual-target-day-team-and-opponent-high))
**Status:** Implementation and synthetic contract tests complete in isolated track; real authoritative schedule/roster/outcome evidence remains an explicit external blocker; no model/candidate activation, no main/plan edits, no scoring/default changes.
**Generated (UTC):** `2026-12-24T08:04:26Z` (`20261224-080426`)
**Track (writes):** `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-c10b-20261223-180348`
**Baseline (read-only):** `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-c-20261223-180348`
**Shared handoff root:** `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-goal-corrective-c-shared-20261223-180348`
**Focused patch:** `implementation/goal-corrective-c10b-patch-20261224-074500.diff` (268,167 bytes, 5,491 lines, SHA-256 `04f375f5506ba9a0299e42487e64bd44f7aa742897a6e4608e74e74796550f6e`; own slice only: 3 modified source files + 2 new files)

## 1. Scope and preservation

Fixed the released calibration prediction/context producer so retrospective released calibration cases use a fixed pregame opportunity identity (game/player/team/opponent/home/away/origin/tipoff/week) built from origin-known schedule/roster/team-spell evidence, and resolve each case origin's historical inputs from the shared revision-aware `EvidenceIndex` rather than fit-time current rows or outcome identity.

Implemented:

- New module `fantasy_projections/calibration_origin.py`:
  - deterministic retrospective pregame opportunity builder using `EvidenceIndex` + `ml_features.enumerate_origin_universe` (corrected B03b origin-universe helper) + origin-certified schedule/roster/team-spell/trade resolver;
  - per-origin prediction context using active earlier appearance/team revisions (including reconstructed superseded rows), origin-known team pace/team history/matchup/closing, role-event versions (C17 resolver or equivalent half-open fallback), durable strict injury editions (C08 `injury_report_history.replay_injuries_at`, Out/Doubtful official zero, clear/unknown assumes play), scoped scoring (C24 `EvidenceIndex` origin snapshot resolution; explicit overrides labelled non-strict), and released model helpers (`make_profile`, `role_forecast_context`, `TeamHistory.context`, `pregame_close_probability`, `samples`, `score`);
  - block-prefix role HMM/role priors/closing models fitted at the block origin only from origin-known rows and cached by a deterministic digest of consumed rows/team rows/pace/role revisions/scoring/model versions (`c10b-block:<sha256>`), avoiding per-origin blind refits and fit-time pace/role/closing maps;
  - independent outcome/label attachment using the C10a seam fields (`predictionOrigin`, `fitInformationCutoff`, `labelAvailableAt`, revision id/hash/source, label status/eligibility/authority, `targetLabel`, optional `label_hook` for the merged C10a resolver), `grading_evidence.classify` status checks, and explicit out-of-universe diagnostics when actual team/opponent disagrees with the fixed pregame opportunity while prediction profile/seed/draws stay identical;
  - explicitly labelled legacy outcome-row fallback (`opportunitySource=legacy_outcome_row_retrospective`, `fixedPregame=false`, `authoritative=false`, `diagnosticOnly=true`, approximation `OPPORTUNITY_FROM_LEGACY_OUTCOME_ROW_RETROSPECTIVE`), never eligible as an authoritative calibration case;
  - legible coverage/provenance (`opportunitySourceCounts`, `outcomeAttachmentCounts`, `missingOlderRevisionsCases`, `revisionRowsSelected`, `legacyBlankKnownFromRows`, `missingOlderRevisions`, `diagnosticActualTargetMatching`) plus JSON-safe `origin_context_contract()`.
- `calibration.py`: `replay_cases` / `fit_release` accept `evidence_index`, `opportunities`, `origin_context`, target date/range/origins, cutoff/source/label/diagnostics kwargs and dispatch to the shared `calibration_origin` producer; legacy path cases/fits are explicitly labelled retrospective diagnostic (`legacy_outcome_row_retrospective`; legacy `fitMetadata.authoritativeFitEligible=false`); baseline revision-aware team-row dedupe and origin team-pace selection (`_pace_for_origin` / prefix pace from prefix team rows) prevent fit-time pace leakage.
- `replay_origin.py`: `EvidenceIndex.evidence` accepts `roster` scope, prefix calibration fit calls the shared producer (`evidence_index=self`, explicit origin cutoff/source/label/db scope/diagnostics), prefix cache key includes origin + `c10b-origin-context-1` interim guard, and `fitAttempt` is attached to unavailable selection/unavailable entries.
- `service.py`: normal `_refresh_build` fit passes `evidence_index=index`, `fit_information_cutoff=issued`, `fit_cutoff_source="refresh_issued"`, `label_source=db`, league/season/roster and captures diagnostics; unavailable fit retains the released fallback and records additive `fitAttempt`/`fitStatus`/`refitPending` on snapshot validation; no calibration artifact is fabricated; successful fit artifact strictness reflects fit metadata labels.
- New regression module `test_c10b_origin_context.py` (12 tests).

**Preserved constraints:** strict Lock-In `FPTS > scoreToBeat`, official Doubtful/Out zero, Sleeper bonuses, refresh-on-request, pruning off by default, raw play-by-play temporary-only, no auto-fit, inactive experimental candidates and default released model `quarter-role-closing-6`. No main source, plan, existing shared file, or other track was edited. No database schema/migration or HTTP/OpenAPI endpoint change. New/changed APIs are internal/additive Python fields and keyword arguments.

## 2. Baseline hashes

- `BASELINE.json` SHA-256: `879c156bfafc122edc8ee0c9784ab0034d8c2c4bebced3009f99bb2388193522`
- Baseline/main source hashes:
  - `calibration.py` baseline:`6a8fd9f3b4636e7414e40b8afa020de5f20ddda9673ddb80ecbaaca12b664b83`
  - `replay_origin.py` baseline:`3f95a5ceb6685658e5cd5a304b937b313ed322c3919d1236755666cc60120d50`
  - `service.py` baseline:`7c21f3bd515367e54bd6e30912efb2848e66983e05a923b1f33a278f4ec1e770`
  - `test_replay_origin.py` baseline:`d93f06c57092af6db5701cc3356e824d3f8632c6718b36675949247cad9bb8b0`
- Baseline DB SHA-256 (before and after all runs, unchanged): `0b3f8b7a8205bc03312904da81fcfafc675606450a8d447ca5ff39330f621987` (106,127,360 bytes; backup `data/backups/player-projections-main-backup-20261223-180348.sqlite3` same SHA-256)
- Main raw DB SHA-256 (read-only checks, unchanged): `a5f342656247c9b13bef61624edf07a6d06453a551af69b5c4ab7b5f8128418e`
- Track changed-file SHA-256:
  - `calibration.py`: `2ba267a2acfcd39d7197ec0876b7e467c9c727c369b57f39b630d17e98890ad7`
  - `replay_origin.py`: `2de0db13e77e5f1aa0f7184e7531ef7c661f8908da0406b8ad759fa1269d329d`
  - `service.py`: `450596e69327f407dff3d6aefb9449581502f295779984619b98c2c8872714f1`
  - `calibration_origin.py` (new): `89a6c41dca7a95df301d19a02d11e5f3ee1971ae3b899223819a82bc54b3da8c`
  - `test_c10b_origin_context.py` (new): `1aa4e6fcd1c1331ebb3af5eb482157de88c8cf18564c2ec4b760e9831be647fe`

## 3. Reproduction before/after

### Before (baseline defect reproduction)

Command (pinned venv, `PYTHONPATH=.`, threads=2), 20-game fixture via `test_replay_origin.make_row` every two days from 2026-10-01: first ten DEN games 20 min 3/8 FGM/FGA; games g10–g18 LAL 40 min 12/25; target g19 DEN/LAL 40 min 12/25, mutated only target team/opponent to LAL/DEN; `production=False`, `STANDARD_WEIGHTS`, `calibration.replay_cases(..., max_cases=20)`:

```text
actual 41.7 last 2026-11-08
DEN 6 25.61145833333333 ['2026-10-29', '2026-10-31', '2026-11-02', '2026-11-04', '2026-11-06', '2026-11-08']
LAL 6 39.752083333333324 ['2026-10-29', '2026-10-31', '2026-11-02', '2026-11-04', '2026-11-06', '2026-11-08']
```

Target forecast mean changed from **25.6114583** to **39.7520833** while actual fantasy score stayed **41.7** — outcome identity changed the simulated feature path.

### After (corrected producer; same inputs and legacy diagnostic preserved separately)

Using `build_pregame_opportunities` on the same origin-known schedule revision + 2026-09-30 snapshot with `fallback_weights=STANDARD_WEIGHTS`, `fit_information_cutoff=2026-11-10T12:00:00+00:00`:

```text
opportunityCount 19, diagnosticCandidates 1 (g0 provisional roster membership), opportunitySetDigest 6d92087d0e98f6b395300329318d22af853d8c884aaefb73be682c75ec767054
g19 opportunity: team=1610612747 (LAL), opponent=1610612743 (DEN), home=1610612743, away=1610612747, predictionOrigin=2026-11-08T12:00:00+00:00, tipoff=2026-11-08T23:00:00+00:00, authoritative=true, fixedPregame=true
g19 seed 670194732789493463, profileSourceDigest b058ce26f937cabcaaad488356c704a6304f7b3703cf467cc5c2abc9797fc06e, baseMean 39.752083333333324, actual 41.7
original outcome (DEN/LAL): outcomeAttachment.status=out_of_universe, labelStatus=legacy_diagnostic, authoritativeCases=5
mutated outcome  (LAL/DEN): outcomeAttachment.status=matched, labelStatus=authoritative, authoritativeCases=6
base arrays identical: true
removed g19 outcome: candidateOpportunities=19, pending=1, casesReturned=5, opportunitySetDigest unchanged
released production_forecast same pregame inputs: forecastBasis=assumes_playing, opponent=1610612743, projectedFpts quantiles {p10:29.2,p25:32.7,p50:38.45,p75:45.45,p90:53.7} == case base quantiles
legacy direct replay (no opportunities) remains labelled retrospective diagnostic with means 25.6114583/39.7520833 (diagnosticOnly=true, fixedPregame=false, authoritative=false)
```

Additional verified reproductions (tests): trade first observed after origin flips DEN→LAL membership only at later origin; call-up absent at early origin; missing schedule yields zero authoritative opportunities and labelled legacy fallback; later appearance/period + team pace correction (100→115) first observed 2026-11-01T12:00Z leaves early origin 2026-10-31T12:00Z base/matchup arrays unchanged and selects earlier g14 revision (fgm=7, min=30, pace=100) while late origin 2026-11-02T12:00Z uses corrected row (fgm=12, min=40, pace=115); role-event correction selects per-origin version/note; durable injury Out edition produces official_status_zero only between report and derived clear, clear/unknown assumes play; early UTC same-day tipoff rejects noon origin with `PREDICTION_ORIGIN_NOT_BEFORE_TIPOFF` and succeeds with prior-day explicit origin on a one-game week boundary; 120-game history works and expired earlier-revision coverage is reported; normal refresh fit and `EvidenceIndex` prefix fit both invoke the shared `calibration_origin.replay_cases_origin_report` producer (spy call_count=1 each) with `originEvidenceAuthoritative=true` and 19 candidates / 6 authoritative cases in fixture; no calibration artifact fabricated when insufficient sample.

## 4. Changed files, functions, schema and API

- `fantasy_projections/calibration_origin.py` (new, 3,608 lines):
  - constants `ORIGIN_CONTEXT_VERSION="c10b-origin-context-1"`, `ORIGIN_OPPORTUNITY_VERSION="c10b-pregame-opportunity-1"`, `ORIGIN_OPPORTUNITY_SOURCE`, `LEGACY_OPPORTUNITY_SOURCE`, error/approximation labels;
  - `OriginContextProducer.evidence_at`, `_scoring_at_origin`, `_role_events_at`, `_injuries_at`, `_schedule_game_dates`, `_resolve_target_dates`, `build_opportunities`, `_block_models_at`, `_block_schedule_for`, `build_case_context`, `forecast_opportunity`;
  - `resolve_role_events_at` (C17 `role_events.resolve_model` or equivalent revision interval fallback), `resolve_injuries_at` (C08 durable strict `injury_report_history.replay_injuries_at` with labelled legacy fallback for in-memory fixtures), `_select_role_event_versions`, `_normalize_scoring_provenance`, `_profile_source_rows_digest`, `_opportunity_digest`, `_opportunity_set_digest`;
  - `build_legacy_diagnostic_opportunities`, `_build_outcome_index` (outcome rows selected as-of fit cutoff from explicit rows/histories/`EvidenceIndex` records), `_outcome_identity_attachment` (out-of-universe diagnostic), `_classify_legacy_label` (shared `grading_evidence` classifier + cutoff filtering), `replay_cases_origin_report` (full report/counts/sourceCounts/fitMetadata/coverage, optional `label_hook`), `replay_cases_origin`, `fit_release_origin`, module wrappers `build_pregame_opportunities`, `forecast_opportunity`, `origin_context_contract`.
- `fantasy_projections/calibration.py` (+197/-11): `replay_cases`/`fit_release` origin-context kwargs and dispatch; legacy case provenance opportunity/diagnostic labels; legacy fitMetadata/replayProvenance/diagnostics; `_team_rows_at` revision dedupe; `_pace_for_origin`; prefix pace prefers prefix team rows over fit-time map; role context uses origin pace; legacy `fit_release` success/failure diagnostics.
- `fantasy_projections/replay_origin.py` (+34/-3): `EvidenceIndex.evidence(..., roster=None)` signature; prefix `fit_release` shared producer call with explicit origin cutoff/source/label/db scope/diagnostics; prefix cache key origin + `c10b-origin-context-1`; `fitAttempt` attachment and prefix artifact approximation labels.
- `fantasy_projections/service.py` (+38/-5): `_refresh_build` fit call passes shared producer index/cutoff/source/label/scope/diagnostics; unavailable fit attaches `fitAttempt`/`fitStatus`/`refitPending` to validation without storing an artifact; fitted artifact strictness/approximation labels derive from fit metadata.
- `fantasy_projections/test_c10b_origin_context.py` (new, 1,423 lines): 12 focused tests covering target identity mutation invariance (DB + in-memory fixed opportunities + legacy diagnostic), out-of-universe diagnostic, removed/corrected outcome invariance, released simulator context/score comparison, missing schedule/legacy fallback, trade/call-up/one-game week, same-day tipoff restriction, later appearance/period + team pace revision, role event revisions, durable injury report/clear, long history/expired revision coverage, refresh + prefix shared producer and fit metadata assembly.

No new database tables/columns/migrations; no public HTTP/OpenAPI schema change; no plan/main edit; no activation flag/default change.

## 5. Shared contract, fixtures and manifest (unique C10b paths only)

Published under `fantasy_projections/subagent_work/fantasy-projections-goal-corrective-c-shared-20261223-180348/`:

| Shared path | Size | SHA-256 |
| --- | ---: | --- |
| `contract/c10b-origin-context-contract.json` | 5,373 | `e652d5645995038da5f6725c04b57ff13807b11c5f57381901e8f46a0aabdebd` |
| `contract/c10b-origin-context-contract.md` | 7,815 | `41294e791e0679ccae9b5e60b89116af550b70a29e0600223d6419f3570df352` |
| `fixtures/c10b/c10b-origin-context-fixture.json` | 145,946 | `8d2530eec0127c490e6e6f01a10d1c44eea1df96fa7e68b46365e666f5c369e8` |
| `fixtures/c10b/README.md` | 1,195 | `6a57d1cae423d5eca0b22a0e7898c81bea1f0479162242d1c9b742b86c59042c` |
| `manifest/c10b-origin-context-manifest-20261224-073500.json` | 1,850 | `c6ff2222068e4814b83e25e28c8f7657d0fa8ca6b2b7807e1e8a450dd6f3531b` |
| `manifest/c10b-origin-context-manifest-20261224-073500.json.sha256` | 116 | `f388ff4fe69ccd90f8c6d369cf8c98f45f1556b8842982c331660bdc8da118e9` |

Manifest sidecar verify (`cd shared/manifest && sha256sum -c c10b-origin-context-manifest-20261224-073500.json.sha256`): `c10b-origin-context-manifest-20261224-073500.json: OK`. Fixture is explicitly `fixtureOnly=true`, `notRealEvidence=true`, `classification=synthetic_contract_only_not_real_evidence`; contains actual origin-known schedule revision, roster/scoring snapshot, appearance/team rows including a later verified appearance/period + team pace correction, role-event revisions, durable injury editions, and six scenarios (`targetIdentityScenario`, `revisionScenario`, `roleEventScenario`, `injuryScenario`, `sameDayAndOneGameWeekScenario`, `missingScheduleScenario`). Shared fixture validation probe re-built the target fixture DB from JSON data and matched `opportunityCount=19`, `opportunitySetDigest`, `baseMean=39.752083333333324`, `profileSourceDigest`, seed, and `pending=1` removal behavior.

## 6. Exact verification commands and results

All commands used pinned `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python` with `PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1` unless noted.

1. Static compile:
   `python -m py_compile fantasy_projections/calibration_origin.py fantasy_projections/calibration.py fantasy_projections/replay_origin.py fantasy_projections/service.py fantasy_projections/test_c10b_origin_context.py` → `PY_COMPILE_OK` (exit 0).
2. New focused regression:
   `python -m unittest fantasy_projections.test_c10b_origin_context -v` → `Ran 12 tests in 1.755s — OK`.
3. Broader targeted regression:
   `python -m unittest fantasy_projections.test_c10b_origin_context fantasy_projections.test_replay_origin fantasy_projections.test_form_replay fantasy_projections.test_replay_origin_a03b fantasy_projections.test_ml_origin_universe fantasy_projections.test_ml_features fantasy_projections.test_ml_corrected_dataset fantasy_projections.test_injury_report_history fantasy_projections.test_revision_store fantasy_projections.test_projections -q` → `Ran 324 tests in 47.049s — OK (skipped=3)`.
4. Full suite (all `fantasy_projections/test_*.py` modules, 61 modules incl. 12 new):
   `python -m unittest $(ls fantasy_projections/test_*.py | sed 's#/#.#g; s#\.py$##' | tr '\n' ' ')` (stdout to `/tmp/opencode/c10b_full_suite.log`) → `Ran 1171 tests in 557.994s — OK (skipped=7)` (exit 0).
5. Shared fixture/manifest checksum and validation:
   - `sha256sum -c c10b-origin-context-manifest-20261224-073500.json.sha256` → `OK`.
   - Rebuilt temporary DB from `fixtures/c10b` target data; probe verified `SHARED_FIXTURE_TARGET_SCENARIO_OK 19 39.752083333333324` and `SHARED_FIXTURE_METADATA_OK`.
6. Patch dry-run against frozen baseline source slice:
   copied baseline `calibration.py`, `replay_origin.py`, `service.py` to `/tmp/opencode/c10b-patchcheck/fantasy_projections/` and `patch --dry-run -p1 < .../goal-corrective-c10b-patch-20261224-074500.diff` → all 5 files check cleanly (new files included).
7. DB preservation/hashes:
   `sha256sum data/player-projections.sqlite3 data/backups/player-projections-main-backup-20261223-180348.sqlite3 .../baseline/data/player-projections.sqlite3` → main raw `a5f34265…8418e`, backup/baseline `0b3f8b7a…1987` unchanged before/after all runs; `BASELINE.json` `879c156b…3522` unchanged.
8. Cleanup: temporary `/tmp/opencode/c10b-*` probes, patch-check copy, fixture-generation/validation scripts/logs, and track `__pycache__` removed; track data symlink untouched; no probe DB left in track; shared existing files untouched (only unique c10b paths added); track `implementation/` directory made writable only to add this report and patch (metadata only, content of baseline/implementation fixture files unchanged).

## 7. Limitations, blockers and missing real evidence

- **Real authoritative source/evidence blocker (recorded explicitly):** the frozen main/baseline DB has zero `schedule_revisions` / `matchup_week_boundaries` rows and no historical origin roster snapshots; there is no real authoritative origin-universe opportunity evidence, no verified closing/period revision history, and no verified historical outcome/discipline cohort sufficient for authoritative released calibration release gates. C10b did not fabricate schedules, rosters or outcomes. All new fixtures/tests are synthetic contract-only and never real coverage, OOF folds, comparator pairing or release-gate evidence. Released fallback configuration remains in force until genuine inputs exist; no claim of newly verified calibration is made.
- **C10a label authority remains C10a-owned at merge:** this track's built-in label attachment implements the shared seam/fields and `grading_evidence` status checks plus `fitInformationCutoff` filtering and out-of-universe diagnostics; the merged C10a `replay_cases_report`/`_TargetLabelResolver` (C09 completion, revised earlier-revision retention/expiry) should own label resolution via `label_hook`/integration described in §8, keeping C10b prediction context independent.
- **C08/C17/C24/C18 merges:** producer calls the published C17 `role_events.resolve_model` API (with baseline-safe fallback), C08 durable `replay_injuries_at` strict adapter, C24-scoped `EvidenceIndex.evidence` (scope kwargs are threaded and recorded; baseline pre-C24 single-league behavior applies in this isolated track), and C18 `model.make_profile` (validated donor path arrives with the merged model.py; additive `profileIdentity`/`donorCoverage` fields are carried when present). The isolated track tests validate the synthetic contract seams; integration must reconcile shared function hunks and re-run affected tests.
- **C11 cache identity:** block-prefix models are cached by consumed evidence digest and the prefix cache key includes origin + `c10b-origin-context-1` as an interim guard; full consumed-state cache identity (including all input source revisions/opportunities/injuries) remains C11's implementation, which should bind the published C10b digests.
- **C12 selection/gate:** authoritative opportunity membership is fixed and legacy diagnostic fallback can never enter authoritative fit cases; chronological selection vs untouched release-check remains C12's work. No activation.
- **Read-only track metadata note:** track `implementation/` and some copied fixture bundle files inherit read-only modes from the frozen baseline; track-only `chmod` was used for test/report/patch writes without changing baseline/main/shared existing file contents or hashes.

## 8. Integration and consumer handoff

- **G3 merge order / C10a reconciliation:** keep C10b's new `calibration_origin.py` standalone; in merged `calibration.py`, retain C10a's `replay_cases_report` label/target resolution and call `OriginContextProducer(index, ...)` / `build_case_context(opportunity)` for per-case prediction context (profile/role/matchup/closing/scoring/injury) when `evidence_index`/origin context is supplied, or pass C10a's label resolver as `label_hook(opportunity=..., context=..., outcome_row=..., fit_information_cutoff=..., scoring=...)` to `calibration_origin.replay_cases_origin_report`. Keep C10b `fit_release_origin` report fields (`authoritativeCases`, `fitMetadata`, counts) aligned with C10a's authoritative-only fit. In `service._refresh_build` and `EvidenceIndex.evidence(calibration_mode="prefix")`, preserve C10a's explicit cutoff/label-source/diagnostics wiring plus C10b's `evidence_index=...` producer call; reconcile function-level hunks in `calibration.py`, `replay_origin.py`, `service.py` without replacing other tracks' changes.
- **C11:** include `ORIGIN_CONTEXT_VERSION`, opportunity set digest, block model consumed evidence digest inputs (selected history/team row body digests + knownFrom/knownUntil, pace map, role event selected revision digest, scoring/model versions), profile `sourceDigest` and per-origin opportunity/injury/scoring provenance in prefix/profile cache keys and negative-fit entries. Replace the interim cache key guard; preserve C08 injury cache identity and C17 role digest components.
- **C12:** consume `replay_cases_origin_report(... )["authoritativeCases"]` and `fitMetadata.originEvidenceAuthoritative`/`legacyDiagnosticFallback`/`diagnosticActualTargetMatching`; freeze authoritative fixed-pregame opportunity membership before untouched release-check; never use legacy actual-matched diagnostics or fixture data as gate evidence. `choose_count_stats`/`fit` selection split remains C12's slice.
- **C16a/b/c:** consume fixed pregame opportunity identity (`opportunity`/`originIdentity`/`opportunityEvidence`/`weekAssignmentSource`) and per-case origin context/coverage (`roleEventProvenance`, `injuryProvenance`, `blockModels`, `profileIdentity`, `missingOlderRevisions`) for replay labels/diagnostics; keep legacy outcome-row matches explicitly labelled retrospective diagnostic.
- **C08/C09/C17/C18/C24/C01/C07:** C08 injury provenance and durable strict policy are preserved and consumed per origin; C09 completion can be wired through C10a `label_hook`; C17 selected revision IDs/digest are exposed in opportunity/context; C18 `profileIdentity`/`donorCoverage` carried additively; C24 scope provenance per origin scoring/identity/schedule carried in opportunity/context; C01 may consume opportunityEvidence revision/availability/digest fields; C07 should include the new unique shared c10b contract/fixture/manifest paths in final live manifest/checksum verification (historical checksums unchanged).

## 9. Cleanup checklist

- Removed `/tmp/opencode/c10b_*` probes/scripts/logs/patch-check copies and fixture validation temp dirs; removed track `__pycache__`.
- No temp DB or probe left in track; baseline/main DB hashes rechecked unchanged; plan/main/other tracks/shared existing files untouched; only new unique `c10b-*` shared deliverables and track report/patch remain.
