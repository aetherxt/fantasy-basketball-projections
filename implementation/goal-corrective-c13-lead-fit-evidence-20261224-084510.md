# C13 — Verify lead-time calibration timing, label, model/scoring and fit evidence ledger

**Assignment:** C13 (second post-merge corrective goal)
**Date (UTC):** 2026-12-24T08:45:10Z
**Track:** `fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-c13-20261223-180348`
**Baseline (read-only):** `fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-c-20261223-180348`
**Shared root:** `fantasy_projections/subagent_work/fantasy-projections-goal-corrective-c-shared-20261223-180348`
**Focused patch:** `implementation/goal-corrective-c13-patch-20261224-084510.diff` (5,768 lines; SHA-256 `982d7e2519807a56a729eae98552e5e10a94926282b01fab8e335c194cbb2bfb`)
**Status:** Implementation and synthetic/contract-fixture tests complete; real evidence remains unavailable and no candidate is activated. Main source, plan, shared existing files, baseline and other tracks were not edited.

## Scope

Implemented the canonical C13 lead-fit case evidence ledger and bound `lead_calibration.fit_lead_artifact`, `tune_lead_calibration`/evaluation call sites, `lead_calibration_replay.build_lead_fit_ledger`, artifact validation/metadata and production selection to it:

1. **Canonical ledger** (`fantasy_projections/lead_fit_evidence.py`, re-exported by `lead_calibration`):
   - saved pre-tip forecast revision identity/hash (`forecastRevisionId`, `forecastRevisionHash`) and exact reconstructible distribution (`distributionHash` over the exact sorted score multiset from raw draws, snapshot draws or compact histogram reconstruction; `distributionSource`, `sampleCount`);
   - exact UTC origin/issue timing and verified schedule/actual tipoff evidence (`timingEvidence` with `scheduleRevisionId`, `scheduleRevisionSource`, `scheduleRevisionKnownFrom`, `tipoffSource`, proof hash); supplied `timingStatus` is never treated as proof;
   - recomputed lead `(tipoff - issuedAt)` in UTC hours (strictly positive, tolerance `1e-6` against supplied `leadHours`, exact bucket comparison against supplied bucket);
   - C09 completion evidence (`completion_check_at` / `resolve_grading_evidence_at` when present; compatible `final_completion_at` + `resolve_appearance_at` fallback) and C10a label/classification evidence (nested `targetLabel` or flattened fields accepted) at or before the exact fit cutoff;
   - league/player/game/date/model/scoring/policy matching, outcome revision ID/hash, true outcome/label availability, completion/final/state revisions, immutable `caseId`/`outcomeKey`/`entryHash`;
   - PIT recomputed from the same saved draws and verified authoritative FPTS with the deterministic SHA-256 jitter, or accepted only with a verified `pitProof` bound to draws/actual/jitter/formula; invalid/out-of-range/mismatched PIT rejected;
   - C02 evidence-kind disposition per case and ledger (delegates to `ml_evidence_kind` when merged, conservative local fallback otherwise) with fixture/contract/diagnostic marker propagation and marker-over-verifier precedence;
   - fixture/legacy arithmetic retained only as explicitly diagnostic (`authoritativeEligible=false`, `diagnosticOnly=true`, `activationAllowed=false`).
2. **Cutoff/timing contract**:
   - aware `datetime`/timestamp cutoffs preserve exact UTC microseconds (`fitCutoff`, `fitCutoffBoundary`, `fitCutoffSemantics="inclusive_utc_timestamp"`); date-only inputs use conservative inclusive end-of-UTC-day `T23:59:59.999999+00:00` (`inclusive_end_of_utc_day`, `fitCutoffDateOnly=true`);
   - `availableAt` before fit cutoff rejected; artifact `maxInputAvailability` checked <= fit cutoff; outcomes/forecasts known after the actual fit cutoff rejected even when before artifact publication; publication/execution separated from consumed information availability; tune/evaluation ledgers use an explicit `evaluation_cutoff`;
   - cutoff/origin/target-date causal checks preserved in `validate_artifact`.
3. **Fit/evaluation/tuning**:
   - predeclared bucket boundaries, support minimums (`40` outcomes, `4` blocks, `30` verified timing), shrinkage/candidate grids and release gates preserved (below-minimum values still rejected);
   - canonical dedup by `(canonical outcomeKey, bucket)` for bucket/evaluation rows and canonical outcome across pooled fitting, ignoring arbitrary caller `outcomeKey` aliases; duplicate aliases counted and cannot inflate support;
   - production fit consumes only authoritative ledger rows, otherwise returns an explicit pending artifact (`PENDING_AUTHORITATIVE_LEAD_OUTCOME_SUPPORT`, zero usable rows, all buckets unsupported, `activationAllowed=false`, `releaseRequired=true`);
   - `diagnostic_mode=True` / `validation_mode="contract_fixture"` is explicitly labelled non-authoritative arithmetic; evaluation/tuning use the same ledger policy via `ledger`/`tune_ledger`/`evaluation_cutoff`;
   - artifact schema bumped to `2` (`lead-rank-v2`), `productVersion=lead-rank-v2`, `cdfVersion=empirical-rank-grid-v1`, `evidenceContractVersion=c13-lead-fit-evidence-1`, `ledgerVersion=c13-lead-fit-ledger-1`, `fitManifestVersion=c13-lead-fit-manifest-1`;
   - ledger and `fitManifest` include exact memberships (sorted outcome keys/revision IDs/entry hashes/by-bucket membership + `membershipDigest`), `maxInputAvailability`, immutable IDs/hashes, counts and diagnostic reason counters, `ledgerHash`, and `cacheKeyComponents` for C11;
   - `select_calibration(..., diagnostic_mode=False, release_proof=None)` rejects diagnostic/fixture artifacts, non-authoritative artifacts, and authoritative artifacts lacking an explicit valid release proof bound to the exact `calibrationVersion`/`ledgerHash`; `active=True` alone never activates. Explicit `diagnostic_mode=True` is the only path applying diagnostic arithmetic. `validate_artifact` validates metadata/manifest/ledger consistency and cutoffs; `public_artifact_summary`/selection metadata expose real eligibility, diagnostic flags, cutoff/timestamp contract and release requirement for C14.
4. **Saved revision adapter**: `lead_calibration_replay.build_lead_fit_ledger` delegates to the canonical DB builder; the existing diagnostic replay calls fit/tune/compare under explicit `diagnostic_mode=True` with `evaluation_cutoff`s; existing diagnostic adapter tests remain intact.

Preserved constraints: strict Lock-In `FPTS > scoreToBeat`, Sleeper bonuses, official Doubtful/Out zero, refresh-on-request, pruning off by default, raw PBP temp-only, no auto-fit, inactive candidates, unchanged default model `quarter-role-closing-6`, no activation and no new calibration arm promoted. Canonical default forecast digests are unchanged (verified by existing A16b/A03a parity tests).

## Baseline hashes

- Baseline DB SHA-256 (unchanged): `0b3f8b7a8205bc03312904da81fcfafc675606450a8d447ca5ff39330f621987`
- Main raw DB SHA-256 (unchanged): `a5f342656247c9b13bef61624edf07a6d06453a551af69b5c4ab7b5f8128418e`
- Plan SHA-256: `4be4d68565b7d3b95990f45347c1b4dd916f9d2cb600454d2fe325997d0c9ac8`
- Baseline changed-file SHA-256:
  - `lead_calibration.py`: `ef79e35f9b712bdafd496b6d591ae6e61146001dead601c74268077df4eb2769`
  - `lead_calibration_replay.py`: `cd9bf0637c7382acb63141ac20e597367b88ead95f32e9ac4e3aadc3f6185e07`
  - `test_lead_calibration.py`: `57cafc6cbbc0cc4c6e7497b9a467b26773caa9e4d2b54dd391d5c1de6ebca421`
- Track changed-file SHA-256:
  - `lead_calibration.py`: see patch; new module `lead_fit_evidence.py` and `test_lead_fit_evidence_c13.py` added; full diff in focused patch.

## Reproduction before/after

### Baseline defect probe (before)

Command (pinned venv, threads=2):

```bash
PYTHONPATH=<baseline-root> OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  fantasy_projections/.venv/bin/python /tmp/opencode/c13_repro_baseline.py <baseline-root>
```

Using `test_lead_calibration.fit_cases_for(48,buckets=('nearTip',))` with `issuedAt=tipoff`, `leadHours=3.0`, `modelVersion='unrelated'`, `scoringVersion='unrelated'`, omitted `outcomeKnownAt`, fit `m1/s1` active=True and select Dec 2 12:00 → Dec 2 15:00:

```text
usableRows 48 uniqueOutcomes 48
nearTip supported True fitSupported True
candidateApplied True leadBucket nearTip leadHours 3.0 status applied
cdf_equals_nearTip True
```

### Corrected implementation probe (after)

Same 48 rows through the C13 track, default production mode (stored in `fixtures/c13/c13-audit-reproduction.json`): 

```text
usableRows 0 uniqueOutcomes 0
realEligibleRows 0 authoritativeEligibleRows 0 diagnosticEligibleRows 0
nearTip supported False fitSupported False verifiedTimingSupported False
nearTip source pooled_fallback candidateCdf None
candidateApplied False leadBucket nearTip leadHours 3.0 status pooled_fallback
cdf_equals_pooled True
fitStatus PENDING_AUTHORITATIVE_LEAD_OUTCOME_SUPPORT pending True
diagnosticOnly True authoritativeEligible False productionEligible False activationAllowed False
reasons: leadNotPositive=48, leadHoursMismatch=48, modelVersionMismatch=48,
         scoringVersionMismatch=48, missingOutcomeAvailability=48,
         missingCompletionEvidence=48, missingDistribution=48,
         timingAuthorityMissing=48, missingLeague=48, missingScoringPolicy=48,
         independentlyVerifiedSourceIdentityRequired=48,
         missingRealProvenanceBinding=48
fitCutoff 2026-11-30T23:59:59.999999+00:00 (date-only inclusive end-of-day)
```

## Isolated defect fixtures and genuine-structure fixture

Generated by `fixtures/c13/c13_repro_and_fixtures_probe.py` into shared `fixtures/c13/` (all synthetic/contract-fixture only):

- `c13-isolated-defect-fixtures.json` — baseline genuine-structure fixture is `structuralEligible=true` but non-authoritative/diagnostic (`authoritativeEligible=false`, `activationAllowed=false`); each defect is isolated in a separate fixture and rejected with explicit reason counters:
  - wrong model (`modelVersionMismatch`), wrong scoring (`scoringVersionMismatch`), scoring-policy version mismatch (`scoringPolicyMismatch`);
  - valid positive lead inconsistent with timestamps (`leadHoursMismatch`, legacy `invalidLead`), bucket inconsistent (`bucketMismatch`), equal tipoff (`leadNotPositive`) and after tipoff (`leadNotPositive`);
  - missing outcome availability (`missingOutcomeAvailability`); outcome known after exact fit cutoff but before publication (`knownAfterFitCutoff`; exact cutoff preserved incl. microseconds and same-date after-time rejected; exact equality accepted);
  - forecast available after cutoff (`forecastKnownAfterFitCutoff`), timing revision known after cutoff (`timingKnownAfterFitCutoff`, `maxInputAvailabilityAfterFitCutoff`);
  - PIT out-of-range high/low, non-numeric, boolean (`invalidPit`), invalid jitter (`invalidPitJitter`), unbound mismatch (`pitMismatch`); independently verified stored PIT + matching `pitProof` accepted with `pitDerivation=verified_stored_proof`;
  - mutated distribution hash (`distributionHashMismatch`), mutated forecast hash (`forecastHashMismatch`), mutated draws without hash update (both detected);
  - duplicate outcome aliases: 48 rows / 24 canonical outcomes deduped (`diagnosticEligibleRows=48`, `duplicateOutcomeRows=24`, `outcomeAliasMismatch=24`, `uniqueDiagnosticOutcomes=24`, nearTip `fitOutcomes=24 < 40` → unsupported `SPARSE_BUCKET`);
  - unverified discipline provisional and authoritative-claim variants rejected (`unverifiedDiscipline`, `provisionalActual`); partial final pending (`partialFinal`); DNP/nonappearance (`nonAppearanceDnp`); expired/empty distribution (`expiredOrEmptyDraws`);
  - fixture-marker conflict with a mock verifier returning verified remains non-authoritative with markers/blockers propagated.
- `c13-genuine-structure-fixture.json` — temp synthetic SQLite DB with 6 saved snapshots / 48 forecast rows across 6 date blocks, verified actual schedule tipoffs, appearance revision known 2026-11-07T10:00Z, C09-style verified final completion known 12:00Z, verified schedule revision known 13:00Z, exact fit cutoff `2026-11-10T12:00:00Z`, publication `2026-11-11T00:00:00Z`:
  - ledger production/contract_fixture counts: `inputRows=48`, `structuralEligibleRows=48`, `diagnosticEligibleRows=48`, `authoritativeEligibleRows=0`, `uniqueDiagnosticOutcomes=48`, `maxInputAvailability=2026-11-07T13:00:00+00:00`, all entries verified timing/PIT recomputed/authoritative label shape;
  - production fit on saved DB ledger: zero authoritative rows, all buckets unsupported, `fitStatus=PENDING_AUTHORITATIVE_LEAD_OUTCOME_SUPPORT`, `pending=true`, blockers include `independently_verified_source_identity_required`/`missing_real_provenance_binding`;
  - diagnostic/contract-fixture fit: `support.usableRows=48`, nearTip `fitOutcomes=48`, `fitBlocks=6`, `verifiedTimingCases=48`, `fitSupported=true`, `supported=true`, `diagnosticSupported=true`, `authoritativeSupported=false`/`productionSupported=false`, `diagnosticOnly=true`, `authoritativeEligible=false`, `productionEligible=false`, `activationAllowed=false`, `fitStatus=diagnostic_test_mode`; deterministic `calibrationVersion` repeated identically;
  - threshold classification: thresholds from verified unique outcomes (`thresholdsFromVerifiedUniqueOutcomes`), strict `>` tie probability 0.25 and Brier 0.0625;
  - validation at origin 2026-11-11/ target 2026-11-12 valid structurally, `authoritativeEligible=false`, `diagnosticOnly=true`;
  - production selection rejects diagnostic artifact (`ARTIFACT_REJECTED_DIAGNOSTIC_ONLY`, `candidateApplied=false`, CDF equals pooled); explicit `diagnostic_mode=True` selection applies nearTip bucket map (`candidateApplied=true`, `calibrationVersion` matches artifact, `selectionSource=lead_specific_bucket`);
  - diagnostic tuning over 4 candidates (`prior` 1×sm 2×bw 1, `prior_grid=(50,100)`, `shrinkage_grid=(0.5,1.0)`) remains `diagnosticOnly=true`, `authoritativeEligible=false`, `productionEligible=false`, `activationAllowed=false`, candidate artifact `diagnosticOnly=true`/`activationAllowed=false`; no arm promoted;
  - missing-final-coverage variant keeps explicit pending (`structuralEligibleRows=0`, `diagnosticEligibleRows=0`, blockers non-empty, production selection not applied, production tuning pooled/pending).
- `c13-diagnostic-artifact-fixture.json` — diagnostic-only synthetic fit artifact with compact ledger and fitManifest for C14 deployment-selector tests (must be rejected in production; non-activatable).

## Changed files / functions / schema / API

- New `fantasy_projections/lead_fit_evidence.py`:
  - constants `LEDGER_VERSION`, `CONTRACT_VERSION`, `FIT_MANIFEST_VERSION`, `PRODUCT_VERSION`, `CDF_VERSION`, `PIT_DERIVATION`;
  - cutoff/time helpers `parse_timestamp`, `normalize_cutoff`, `cutoff_metadata`, `parse_availability`;
  - hash/identity helpers `distribution_hash`, `forecast_revision_hash`, `scoring_weights_hash`, `deterministic_jitter`, `canonical_outcome_key`, `case_identity_hash`;
  - C02 seam `inspect_evidence`, `merge_dispositions`, `disposition_summary` (delegates to `ml_evidence_kind` when merged; conservative local fallback);
  - ledger builders `classify_case`, `ledger_from_cases`, `build_lead_fit_ledger_from_db`, `build_lead_fit_ledger`; public/serialization helpers.
- `fantasy_projections/lead_calibration.py`:
  - schema/version constants bumped; `SCHEMA_VERSION=2`, `VERSION_PREFIX="lead-rank-v2"`, product/CDF/evidence/ledger/manifest versions; new fallback reasons (`FALLBACK_ARTIFACT_DIAGNOSTIC`, `FALLBACK_ARTIFACT_NOT_AUTHORITATIVE`, `FALLBACK_ARTIFACT_METADATA`, `FALLBACK_ARTIFACT_RELEASE_REQUIRED`); fit statuses;
  - re-exports `build_lead_fit_ledger`, `ledger_from_cases`, `normalize_fit_cutoff`;
  - `fit_lead_artifact` signature extended with `scoring_weights`, `league`, `diagnostic_mode`, `validation_mode`, `source_verifier`, `requested_evidence_kind`, `ledger`; production/diagnostic ledger selection; artifact ledger/fitManifest/cacheKeyComponents/flags/pending status; `support` extended (`realEligibleRows`, `authoritativeEligibleRows`, `diagnosticEligibleRows`, `reasonCounts`, `counts`, flags); buckets extended (`authoritativeSupported`, `productionSupported`, `diagnosticSupported`, `structuralSupported`);
  - `validate_artifact` validates schema/metadata/manifest/ledger/cutoff/availability/origin/target and returns evidence metadata;
  - `_validate_release_proof` new; `select_calibration` adds `diagnostic_mode`/`release_proof` with production diagnostic/non-authoritative/release-proof rejection and C14 metadata; default no-artifact metadata keys preserved so default forecast digests are unchanged;
  - `public_artifact_summary` adds `diagnostic_mode`/`release_proof` and C14/eligibility/cutoff fields; `baseline_calibration_summary` additive contract fields;
  - `evaluate_arm`/`compare_arms`/`tune_lead_calibration` add ledger/cutoff/diagnostic parameters, shared policy selection and evidence metadata; `tune_hyperparameters` compatibility alias;
  - `_cdf_for_case` propagates diagnostic mode.
- `fantasy_projections/lead_calibration_replay.py`:
  - `build_lead_fit_ledger` canonical DB builder wrapper;
  - diagnostic replay fit/tune/compare calls explicitly labelled `diagnostic_mode=True` with `evaluation_cutoff`;
  - saved-revision diagnostic adapter behavior retained.
- `fantasy_projections/test_lead_calibration.py`:
  - updated synthetic diagnostic-mode wrappers/calls for explicit diagnostic arithmetic and production rejection expectations; added coherent timestamps for dense-kernel test; existing constraints/threshold/gate coverage preserved.
- New `fantasy_projections/test_lead_fit_evidence_c13.py`: 17 C13 tests covering reproduction, each isolated defect category, fixture marker/verifier override, cutoff precision/date-only/availableAt/late input, release proof contract, C09 resolver mismatch hook, C10a nested target label consumption, and the genuine-structure temp DB fixture (fit/tuning/validation/production vs diagnostic selection/threshold/dedup/pending).

## Commands and test results

Pinned Python: `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python` with `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1`.

```bash
cd <track>
PYTHONPATH=. <pinned-python> -m py_compile fantasy_projections/*.py
# PY_COMPILE_OK

PYTHONPATH=. <pinned-python> -m unittest \
  fantasy_projections.test_lead_calibration \
  fantasy_projections.test_lead_fit_evidence_c13
# Ran 37 tests in 14.672s — OK

# Full suite (all 61 test modules):
MODULES=$(for f in fantasy_projections/test_*.py; do b=$(basename "$f" .py); printf 'fantasy_projections.%s ' "$b"; done)
PYTHONPATH=. <pinned-python> -m unittest $MODULES
# Ran 1176 tests in 490.788s — FAILED (failures=1, errors=5, skipped=7)
# 1,163 passed; only 6 pre-existing read-only fixture-permission tests in
# fantasy_projections.test_ml_replay_runner failed/error (copytree inherits
# read-only baseline implementation/fixtures bundle dirs; reproduced on
# baseline: test_main_vs_integration_layout_pathbase_and_project_root; same
# class noted in C02 merge state "6 read-only fixture-permission failures
# reproduced on baseline"). No lead/fit/scoring/default regression.
```

Baseline-configuration verification for the full-suite permission class:

```bash
cd <baseline>
PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  <pinned-python> -m unittest \
  fantasy_projections.test_ml_replay_runner.FixtureBundleAndPortabilityTest.test_main_vs_integration_layout_pathbase_and_project_root
# FAILED (errors=1) PermissionError ... /tmp/a06a-.../main-layout/implementation/config
```

Default forecast/scoring parity rechecked after metadata fix:

```bash
PYTHONPATH=. <pinned-python> -m unittest \
  fantasy_projections.test_ml_scoring_adapters.A16bScoringAdaptersTest.test_default_forecast_unchanged_and_canonical_scoring_parity \
  fantasy_projections.test_released_score_export_a03a.FixturePublicationTest.test_fixture_manifest_checksums_parity_and_rescore_expectations
# Ran 2 tests — OK
```

Main DB probe (read-only baseline DB copied to `/tmp/opencode/c13-main-probe.sqlite3`, removed after probe):

```text
Static inventory: snapshots=10 (league 1411448359499075584, roster 7,
  issued 2026-12-16..17, 34,233 forecast rows), final_game_coverage=0,
  scorecard_inputs=0, appearances=42,546, appearance_revisions=70,010,
  schedule_revisions=0.
Synthetic copy probe: build_lead_fit_ledger(..., revision_limit=1000,
  fit_cutoff=2026-12-24T00:00:00Z, available_at=2026-12-25T00:00:00Z)
  counts: inputRows=1000, structuralEligibleRows=0,
          diagnosticEligibleRows=0, authoritativeEligibleRows=0;
  reasons include expiredOrEmptyDraws=1000, missingCompletionEvidence=1000,
          missingOutcomeAvailability=1000, missingPit=1000,
          independentlyVerifiedSourceIdentityRequired=1000,
          missingRealProvenanceBinding=1000, officialStatusZero=27,
          modelVersionMismatch=821, afterFitCutoff=289, invalidLead=896;
  authoritativeEligible=False, diagnosticOnly=True;
  service._lead_calibration_output: artifact=None,
  fallbackStatus=pooled_baseline (valid default preserved).
```

(The full 34k-row builder scan is prohibitively slow on the restored main DB; the sample plus static zero-final-coverage/zero-scorecard-input inventory establishes no real saved lead outcome support. Temp DB copy was deleted; baseline/main DB hashes re-verified unchanged.)

## Fixtures, contract and manifest hashes

Shared contract:
- `contract/c13-lead-fit-evidence-contract.md` — SHA-256 `813e133a928812d37225e3dcedb8678ff0564e3cf1674a751eeee8d6ff5a04a1` (16,575 bytes)
- `contract/c13-lead-fit-evidence-contract.json` — SHA-256 `dd9d0c314293237830d9383679bc4a042b019a49932b61e6d622a87dac72a833` (5,845 bytes)

Shared fixtures (`fixtures/c13/`, all synthetic contract-fixture only):
- `README.md` — `afaa8a59be1208b03c411ecfcfd52410658b48ffaa4b6bec8153bb7034ff1641`
- `SHA256SUMS` — `b5e8e21abd3d615d9413b90a5d62396b980a17caa5b51f6a03721436c4956e32`
- `c13-audit-reproduction.json` — `2dcdf3a5a560b2518927b299fbc18413b31cb20ad2409c75131523c19bd73fd2`
- `c13-isolated-defect-fixtures.json` — `60b8829181f6c0dfaa2636a856e132fc4e1442df7a5e5e25b43c4db222f64192`
- `c13-genuine-structure-fixture.json` — `0d026c4e9cf9e48d8e85ba2df48d51b694426442b598e8dff7ce75e089979d51`
- `c13-diagnostic-artifact-fixture.json` — `c3f66c908fd1a2576fb2c4604e51b4d31667d5c24ff5b0b887ab5c17b9166da4`
- `c13_repro_and_fixtures_probe.py` — `feec72c93eee73c112f014944aaced005818351dc2ca9cc02bc2d078ec911a49`

Shared manifest:
- `manifest/c13-lead-fit-evidence-manifest-20261224-084420.json` — SHA-256 `e94ce45b29fe3eb164ffc0270e0f958e01b154ddbb0e115dbdf395c1c7c6e1b4` (3,048 bytes)
- `manifest/c13-lead-fit-evidence-manifest-20261224-084420.json.sha256` — SHA-256 `3afeae1d8c39225360eecd1cac5be8872d184bcea6d77840652084d3c1b8d85d`

Generator reproduction (only writes shared `fixtures/c13/` outputs):

```bash
cd <track>
PYTHONPATH=. OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
  <pinned-python> <shared>/fixtures/c13/c13_repro_and_fixtures_probe.py \
  --track-root . \
  --baseline-root <baseline-root> \
  --out-dir <shared>/fixtures/c13
```

Patch dry-run applied cleanly to a temporary copy of baseline changed files (`patch --dry-run -p1` → `PATCH_OK`).

## Limitations / blockers

- **No real authoritative lead outcome evidence:** main/baseline DB has zero `final_game_coverage` rows, zero `scorecard_inputs`/`scorecard_records`, zero schedule revisions in the restored snapshot scan and no independently verified frozen lead source identity. Production fit/tuning/selection remain explicitly pending (`PENDING_AUTHORITATIVE_LEAD_OUTCOME_SUPPORT`, zero real eligible rows, all buckets unsupported, default pooled behavior unchanged); no candidate is activated.
- All C13 fixtures are synthetic contract fixtures and explicitly diagnostic; none counts toward real coverage, OOF folds, release gates or activation. No fabricated real data was created.
- C13 uses the local conservative C02 disposition fallback in this frozen track; after merge, `ml_evidence_kind.inspect_evidence`/`merge_dispositions` will be imported automatically and its dispositions/markers propagated. C09/C10a APIs are consumed when present (`completion_check_at`, `resolve_grading_evidence_at`, C10a `targetLabel`/label fields); frozen-track fallbacks are compatible and covered by tests including a mocked C09 mismatch hook.
- Full suite has 6 pre-existing read-only fixture-permission failures in `test_ml_replay_runner` caused by read-only baseline `implementation/fixtures` directories preserved by `shutil.copytree`; reproduced on baseline and noted in C02 merge state. No lead/scoring/default regression; all 37 targeted lead tests pass.
- Release proof/pointer/deployment selection separation is handed to C14: C13 requires an explicit reviewer-approved release proof bound to `calibrationVersion`/`ledgerHash` (plus gate/product/manifest/timestamp) and leaves `store_artifact` immutable research storage; C14 owns the authorized live release pointer and must not rely on `active=True`.

## Integration / consumer handoff

- **C14:** consume `artifact["fitManifest"]` / `artifact["ledger"]` membership, `ledgerHash`, `maxInputAvailability`, exact `fitCutoff*` semantics, `productVersion`/`cdfVersion`/`evidenceContractVersion`/`fitManifestVersion`, eligibility/diagnostic/blocker fields and `cacheKeyComponents`. Production `select_calibration` rejects diagnostic/fixture/non-authoritative artifacts; only authoritative artifacts with a valid `release_proof` (or authorized release-binding metadata) may apply. `fixtures/c13/c13-diagnostic-artifact-fixture.json` is a ready synthetic rejection fixture; `fixtures/c13/c13-genuine-structure-fixture.json` includes expected production rejection and diagnostic selection results. Preserve previously approved releases/default pooled behavior and historical as-of lookup.
- **C11:** key prefix-fit caches with `fitManifest.cacheKeyComponents`/`ledgerHash` plus produced cutoff/model/scoring/weights/opportunity/context state; do not use date/origin alone.
- **C01/C02/C09/C10a:** use the ledger builders/C02 seam; keep fixture/legacy rows diagnostic, never authoritative; real evidence requires independently verified frozen source identity; completion/label availability cutoffs are exact/inclusive with conservative date-only boundary.
- **Patch slice:** claims only `lead_fit_evidence.py` (new), `lead_calibration.py`, `lead_calibration_replay.py`, `test_lead_calibration.py`, `test_lead_fit_evidence_c13.py` (new). No main/plan/baseline/other-track/shared-existing edits. Temp DB copies/probe artifacts cleaned; baseline/main DB hashes verified unchanged.
