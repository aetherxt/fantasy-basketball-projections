# C21a — Direct quantile tuning/PIT uses only actual earlier-known outcome revisions

**Assignment:** C21a (second post-merge corrective goal)
**Run/merge stamp:** `20261223-180348`
**Track:** `fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-c21a-20261223-180348`
**Status:** implemented in isolated track; synthetic contract fixtures only; no real evidence/activation claims; no main/plan edits.

## Scope and baseline

- Brief: `plan/corrective-second-followup/c21a-direct-tuning-label-cutoffs.md`
- Audit: `implementation/audit-candidate-training-and-retention-20261223-172815.md` (C21a/C21b)
- Active plan SHA-256: `4be4d68565b7d3b95990f45347c1b4dd916f9d2cb600454d2fe325997d0c9ac8`
- Baseline path: `.../subagent_work/fantasy-projections-baseline-goal-corrective-c-20261223-180348`
- Baseline DB SHA-256: `0b3f8b7a8205bc03312904da81fcfafc675606450a8d447ca5ff39330f621987`
- Main raw DB SHA-256 before/after: `a5f342656247c9b13bef61624edf07a6d06453a551af69b5c4ab7b5f8128418e` (unchanged; no DB copies were needed)
- Shared C09/C10a/C24 contracts consumed under `.../fantasy-projections-goal-corrective-c-shared-20261223-180348/`.

Changed source slice: `ml_direct_oof.py` (tuning cache/selection, calibration selection, block prediction metadata, fit manifests, export/loader validation), `ml_direct.py` (`fit_pit_calibration`, calibration v2 validation/summary, direct candidate prediction metadata), plus existing direct/OOF fixture tests and a new focused label-cutoff test module. Defaults, scoring, constraints, inactive candidates and activation flags are unchanged.

## Defect reproduction (before)

Using baseline/track before fix with block origin `2026-11-01T12:00:00+00:00`, earlier fold 1 target `2026-10-10`, `outcomeRevisionKnownFrom=2026-11-10T12:00:00+00:00`, actual `20`, finite raw quantiles `10+i`:

```text
earlier_block_pit 2026-10-10 1 2026-10-10
```

`_build_calibration_for_block` accepted the record, emitted `mode='earlier_block_pit'`, `sourceCaseCount=1` and declared `calibrationInformationCutoff='2026-10-10'` even though the label was observed Nov 10. Tuning selection also filtered only by target date and tuning cache stored `actual` with prediction arrays; `_collect_block_predictions` emitted `oofRecords` with current outcome actuals and no observed-label metadata.

## Implemented fix

### Earlier-known label resolution and cutoff semantics (`ml_direct_oof.py`)

- Added `latest_information_cutoff_before_origin(origin)`: exact resolved cutoff = canonical origin minus 1 microsecond via shared `replay.resolve_cutoff`, strictly before origin; records boundary/semantics/date-only/latest included date/source. Same-origin equality is ineligible.
- Added `resolve_earlier_label_for_cutoff(...)`: frozen `OutcomeRevisionStore.resolve_as_of(require_authoritative=True, include_diagnostic=False)` + shared `grading_evidence.ml_outcome_classification`/`is_authoritative_played`; optional C09-compatible `completion_check(game, player, as_of)`. Never consults the current outcomes map.
  - Later corrections after cutoff never substitute their score; retained earlier eligible revisions are selected with `laterCorrectionExcluded=true` and `preservesEarlierRevision=true`; otherwise explicit unavailable reasons (`label_known_after_information_cutoff`, `earlier_revision_expired_unavailable`, `missing_frozen_revision_store`, `missing_label_timestamp_or_source_proof`, completion pending, provisional, DNP, scoring unavailable).
  - Blank/date-only observed timestamps, missing revision IDs/hashes/sources or non-authoritative flags never count as authoritative.
- Added `prediction_content_sha256` binding canonical case identity, fold, origin and raw quantile vectors (with quantile grid/config where applicable).

### Tuning prediction cache and selection

- `_build_tuning_cache` predicts only from `_tuning_prediction_dataset` (no outcome/label lookup), stores prediction-only records and per-config `predictionsContentSha256`, `predictionSetId`, `fitIdentitySha256` and artifact/version identity. Cache contains no actual scores.
- `_select_tuning_for_block` derives the exact policy cutoff (`sourceInformationCutoff`) and chronological `sourceThroughDate`, resolves each earlier record's outcome revision at that cutoff, rejects same/later folds and evaluated outcome overlaps, verifies cached prediction content hashes, normalizes repeated-origin weights per outcome after filtering, and records in membership:
  - policy cutoff fields, `sourceThroughDate`, exact source case/outcome membership and hashes, `sourceLabelEvidence` (per-case revision id/hash/source/availableAt/knownUntil/label value/flags), `sourceLabelEvidenceSha256`, `sourceLabelRevisionIds`, `sourceLabelRevisionHashesByOutcome`, `maxConsumedLabelAvailableAt`;
  - `predictionEvidence` + hash (prediction basis, `issuedHistoricalForecast=false`, reconstruction execution timestamp, per-fold/config prediction set/content hashes, fit identities), `excludedLabelCounts`/records + hash, `weightNormalization`, diagnostic markers (`diagnosticOnly`, `syntheticOnly`, `notRealEvidence`, `authoritativeTuningEvidence`);
  - original tuning quantiles/grid, tie-break and predeclared default fallback preserved; no eligible earlier labels gives default config with explicit reason/excluded counts.

### PIT calibration block and `fit_pit_calibration` (`ml_direct.py`, `ml_direct_oof.py`)

- `fit_pit_calibration` now requires an explicit `information_cutoff` (or explicit legacy diagnostic `through_date`); maximum target date can never define a cutoff. Strict caller records are validated for canonical identity/prediction binding, observed revision ID/hash/source/exact timestamp, authoritative status, label value consistency, resolution cutoff equality, retained-earlier-correction proof, prediction content hash recomputation, fit/model hashes and issued-forecast claims. Legacy records are accepted only with explicit `allow_legacy_diagnostic=True` and marked diagnostic.
- Calibration artifacts use `calibrationVersion='direct-pit-calibration-2'`, `evidenceContractVersion='c21a-earlier-label-cutoff-1'`:
  - `calibrationInformationCutoff` = actual maximum consumed label availability (`maxConsumedLabelAvailableAt`), never maximum target date;
  - `labelResolutionInformationCutoff` = exact policy cutoff strictly before earliest evaluated origin;
  - `labelEvidence` with per-case/outcome revision IDs/hashes/sources/availability/prediction binding/weights, hashes/counts and preserved-correction counts; `predictionEvidence` with reconstruction basis/execution timestamp and prediction set/fit/model membership; frozen `calibrationArtifactSha256`; `authoritativeFitEligible`/`diagnosticOnly`/`syntheticOnly`/`notRealEvidence`.
- `_validate_calibration_block(block, require_authoritative=False)` validates all v2 cutoffs, evidence hashes, cohorts, artifact hash and flags. Legacy v1/date-only artifacts are returned only as explicit diagnostic maps and are rejected when authoritative fit is requested. `_validate_calibration_membership`, `_validate_exported_arrays_and_membership` and `load_corrected_oof_export(require_authoritative=True)` reject tampered/non-authoritative calibration evidence.
- `_build_calibration_for_block` uses summary/none mode with `calibrationInformationCutoff=null`, policy cutoff fields, `excludedLabelCounts`/records, explicit `reason` and `no_eligible_earlier_known_labels` blockers when no earlier labels are eligible.
- `_collect_block_predictions` now emits prediction-only `oofRecords` (no actual label) bound to canonical case/fold/origin/scoring, `predictionContentSha256`, `predictionSetId`/sha, `rawFitManifestSha256`, `modelStateSha256`, reconstruction timestamp and `issuedHistoricalForecast=false`; exported evaluation rows retain grading actuals. Export payload/run manifest/summary record per-block prediction availability and tuning/calibration evidence hashes and add explicit blockers for unavailable non-fold-1 tuning/calibration labels.
- `_build_corrected_fit_manifest` records tuning/calibration evidence in raw/calibrated manifests (cutoff, `maxConsumedLabelAvailableAt`, per-case label revisions/prediction evidence, calibration artifact/evidence hashes, `predictionAvailability` with `issuedHistoricalForecast=false`). Calibration cutoff validation permits earlier-fold calibration labels observed after model trainEnd but strictly before evaluated origin; fit cutoff happens to remain fold-validated separately.
- Direct candidate `predict` metadata gains `predictionBasis`, `issuedHistoricalForecast`, `reconstructionExecutionTimestamp`, and calibration artifact/authority/max-consumed-label fields.

### Schema / API changes (additive unless noted)

- `ml_direct.fit_pit_calibration(records, *, through_date=None, quantile_grid=..., fit_metadata=None, information_cutoff=None, prediction_evidence=None, allow_legacy_diagnostic=False)` — strict input validation; no max-target-date fallback; v2 blocks.
- `ml_direct_oof.fit_and_export_corrected_oof(..., completion_check=None)` — optional C09 completion hook threaded to tuning/PIT resolution.
- `ml_direct_oof` new public helpers: `latest_information_cutoff_before_origin`, `resolve_earlier_label_for_cutoff`; `ml_direct` new helpers `prediction_content_sha256`, `calibration_label_evidence_sha256`, `calibration_prediction_membership_sha256`, `_calibration_artifact_hash`.
- Export payload/sidecars/manifests add tuning/calibration evidence, per-block prediction availability, blockers and `historicalIssuedForecastClaim=false`; existing array schema and membership index arrays unchanged.
- Shared contract: `contract/c21a-earlier-label-cutoff-contract.md` / `.json` under the shared dir.

## Reproduction after fix / test coverage

- Audit reproduction with real `OutcomeRevisionStore`: `_build_calibration_for_block` returns mode `none`, `sourceCaseCount=0`, `calibrationInformationCutoff=null`, `maxConsumedLabelAvailableAt=null`, policy `sourceInformationCutoff='2026-11-01T11:59:59.999999+00:00'`, excluded reason `label_known_after_information_cutoff`; never declares Oct 10 cutoff.
- New focused suite `fantasy_projections/test_ml_direct_label_cutoffs.py` (9 tests) covers: audit reproduction/no-store; missing/date-only timestamp caller rejection; retained earlier revision replacement + expired revision unavailable + later cutoff legitimately uses correction; later target date excluded; same-origin equality; fold overlap; tuning outcome overlap; competing configs/PIT/draws invariant to post-cutoff label; membership weight normalization; frozen artifact hash/tamper rejection; legacy date-only non-authority; completion-check pending/verified; normal fixture-only OOF fit/export + grading diagnostic markers/no real authority; no-store export default/no-calibration blockers.
- Existing direct and OOF suites updated only to supply genuine-structure fixture revision data to the normal export (and explicit legacy diagnostic flag where testing old caller compatibility); all assertions on fold separation, membership, reconstruction, determinism and grading remain.

### Targeted tests (pinned venv)

```bash
cd <track>
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python -m unittest \
  fantasy_projections.test_ml_direct_oof fantasy_projections.test_ml_direct \
  fantasy_projections.test_ml_direct_label_cutoffs \
  fantasy_projections.test_ml_ensemble_evidence \
  fantasy_projections.test_ml_ensemble_a10b fantasy_projections.test_ml_ensemble \
  fantasy_projections.test_ml_replay fantasy_projections.test_ml_prediction_contract
```

Result: `Ran 145 tests in 34.557s — OK` (log copied to `implementation/goal-corrective-c21a-targeted-tests-20261224T073933Z.log`).

### Full suite (pinned venv, all modules)

Command run with `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1` and the pinned `.venv/bin/python -m unittest <all fantasy_projections/test_*.py modules>`. A first run hit six pre-existing `test_ml_replay_runner` fixture-copy permission errors because the isolated track snapshot's `implementation/fixtures` was copied read-only; making only the track implementation writable (`chmod -R u+w <track>/implementation`, not baseline/shared/main) fixed the fixture permissions and `test_ml_replay_runner` passed (11 tests). Full-suite final rerun result: `Ran 1168 tests in 557.654s — OK (skipped=7)`. Log: `implementation/goal-corrective-c21a-full-suite-20261224T073933Z.log`.

### Syntax / patch / fixture validation

- `py_compile` on `ml_direct.py`, `ml_direct_oof.py`, `test_ml_direct.py`, `test_ml_direct_oof.py`, `test_ml_direct_label_cutoffs.py`: OK.
- Focused patch applies cleanly with `patch -p1 --dry-run` against baseline copy (5 files; new test file included).
- Shared fixture probe generated `fixtures/c21a/c21a-earlier-label-cutoff-fixture.json` (10 scenarios, synthetic only); manifest hashes verified with `sha256sum -c`.

## Fixtures, contract and manifest hashes

Shared root: `.../subagent_work/fantasy-projections-goal-corrective-c-shared-20261223-180348`

- `contract/c21a-earlier-label-cutoff-contract.md` — SHA-256 `d373823ea8e98fc2a58175484245a7b80b2d55de799125fb25960a22c43117ce` (14454 bytes)
- `contract/c21a-earlier-label-cutoff-contract.json` — SHA-256 `6b777b551046c67843713f2f293ca888c700a4d16c05506b253a4048da9b662e` (9050 bytes)
- `fixtures/c21a/README.md` — SHA-256 `4186099d9546ec9ae2f0c094d933792eaa8ee8e32ad0a107d79a807fbf7a6e71`
- `fixtures/c21a/c21a-earlier-label-cutoff-fixture.json` — SHA-256 `242cb2ddbd08df0b5858929f8ec4a196dc73035065c77e915c54ed4cbe77585c` (37911 bytes)
- `fixtures/c21a/c21a_fixture_probe.py` — SHA-256 `1a278aa99a987a3391a787ebb5135969c82ee38ec3e361c5ed83630a0c86ce90`
- `manifest/c21a-earlier-label-cutoff-manifest-20261224-073409.json` — SHA-256 `67ca2263dabb8c5829bc9f74588477d2e5f47b85f1cfc5c2c2a83337eb0f6ef4`
- Manifest sidecar `.sha256` verified `OK`.

Track patch: `implementation/goal-corrective-c21a-patch-20261224T073933Z.diff` (SHA-256 `d81f1ad1c1bf944a4e3f64474922cf4bfa0f554b2a0a8b0519ecd033396e969c`).

## Limitations, evidence blockers and cleanup

- **Real evidence remains blocked/missing:** baseline/main has no genuine frozen historical outcome-revision store with verified final completion/discipline evidence for all scorable outcomes; synthetic fixture revisions are structurally valid but marked synthetic-only/diagnostic and cannot claim real authority or activity. Real export still fails closed on non-authoritative manifests/comparator; no candidate activation/default/scoring changes.
- C09 final completion is supported via optional `completion_check(game, player, as_of)`; the integrated C10a/C09 label adapter should supply this hook and reconcile field names per shared contract. Completion not supplied records `checked=false` and does not fabricate final verification.
- Tuning/PIT calibration labels from earlier folds may be observed after the model `trainEnd` while strictly before evaluated origin; calibrated fit-manifest validation applies the evaluation-origin/target bound to calibration evidence and separately validates the training cutoff against the fold. Downstream ensemble evidence validation still applies its existing fold trainEnd check to component record `calibrationCutoff`; current fixture timing (max consumed label before trainEnd) passes, but arbitrary gap fixtures may need downstream reconciliation (C21b/B04 handoff).
- B04 ensemble ledger remains separate downstream; this slice only exports cutoff-bound component tuning/calibration evidence and diagnostic markers for it.
- No main/plan/shared-existing edits were made; only new shared C21a contract/fixture/manifest paths were added. Track temp probes used synthetic in-memory data; `/tmp/opencode/c21a-*` working logs copies were cleaned after copying logs into this track's `implementation/`. Baseline DB hashes rechecked unchanged.

## Integration / consumer handoff

- **C21b:** reuse `latest_information_cutoff_before_origin`, `resolve_earlier_label_for_cutoff`, prediction-content binding, `sourceLabelEvidence`/`predictionEvidence`, and diagnostic/authority fields for forest tuning; cache prediction distributions without labels and recompute matched metrics at selecting block cutoff.
- **C23b:** bind residual rows to saved earlier OOF prediction identity (`predictionSetId`, content hash, fit manifest/model state) and resolve outcome revisions at current fit cutoff with the same policy/actual-label split, earlier-revision retention or explicit unavailable reason; reject missing timestamp/fold/target overlap.
- **C25:** provide independently verified frozen outcome revision source/store (and C09 completion check); do not use current outcome maps/fallback dicts. C21a refuses labels without a frozen `revision_store`.
- **C09/C10a:** consume shared label field semantics; wire `completion_check` to C09 `completion_check_at` and replace local classifier adapter with integrated C10a resolver while preserving `c21a-earlier-label-cutoff-1` fields/version.
- **B04/C02/C07:** B04 ledger consumes exported cutoff-bound evidence; C02 markers propagate (`syntheticOnly`, `notRealEvidence`, `diagnosticOnly`, `evidenceKind`, `fixtureVersion`); C07 should include shared C21a manifest/fixture hashes in integrity checks.
