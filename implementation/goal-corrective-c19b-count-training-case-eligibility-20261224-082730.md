# C19b — Enforce canonical count-head training and prediction eligibility

**Assignment:** C19b ([brief](../../plan/corrective-second-followup/c19b-count-training-case-eligibility.md), audit [C19a/C19b](audit-candidate-training-and-retention-20261223-172815.md#c19ac19b--real-forest-and-count-training-selectors-bypass-the-shared-case-universe-eligibility-critical-for-training-integrity))
**Report timestamp (UTC):** 2026-12-24T08:27:30Z
**Status:** implementation complete in isolated track; synthetic structural tests only; **no real authoritative count fit/OOF export or activation**; no main source/plan/shared-existing edits.

**Baseline (read-only):** `fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-c-20261223-180348`
- Baseline DB SHA-256: `0b3f8b7a8205bc03312904da81fcfafc675606450a8d447ca5ff39330f621987` (unchanged after work; `sha256sum -c MANIFEST.sha256` = 306/306 OK)
- Main DB SHA-256 (unchanged, not written): `a5f342656247c9b13bef61624edf07a6d06453a551af69b5c4ab7b5f8128418e`
- Baseline manifest file count: 306; run stamp: `20261223-180348`
- Baseline changed-file SHA-256:
  - `ml_counts_oof.py`: `b4f25aa9e25592ef84067c2862f789478d77e62f240c056699f6f95fbe0dd6e5`
  - `ml_components_a09d.py`: `de054715077c0a5ee91e4e2143b928012db01006b267e79ae393cd6dd14005ae`
  - `test_ml_counts_oof.py`: `8db1b636a42b0a8066cb0300e7069ac6d374bcc2a2d166a33c304fd817671009`

**Isolated track:** `fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-c19b-20261223-180348`
**Focused patch:** `implementation/goal-corrective-c19b-patch-20261224-082730.diff` — SHA-256 `87f3d2ab5851ed0fa3f55c089a86c8d68675712afa25f994cf52436eff319b06`; 4 files (`ml_counts_oof.py`, `ml_components_a09d.py`, `test_ml_counts_oof.py`, new `test_ml_counts_case_eligibility.py`), source/tests only; verified `patch -p1 --dry-run` against frozen baseline.
**Shared contract/fixture/manifest:** unique C19b paths under `fantasy_projections/subagent_work/fantasy-projections-goal-corrective-c-shared-20261223-180348/` (hashes in §5).

## 1. Defect reproduction (before/after)

Read-only probe `/tmp/opencode/c19b-repro.py`: `build_synthetic_fold_fixture(players_per_date=1)`, earlier snapshot cutoff `2025-12-20`, remove `caseUniverse` and `coverage` from one selected row, run shared `ml_replay._classify_case_input` and actual `ml_counts_oof._select_training_rows(... require_authoritative=True)`.

Before (frozen baseline):
```json
{"caseId":"2025-10-26T12:00:00+00:00|2025-10-27|900000|0022600000","outcomeId":"2025-10-27|0022600000|900000","sharedClassifierCategory":"case_universe_invalid","sharedClassifierReason":"missing_case_universe","sharedUniverseStatus":"missing_case_universe","selectorRows":1,"selectorIncludedCases":1,"selectorIncludedCaseCount":1,"caseExclusionReasons":{},"outcomeExclusionReasons":{"no_cases_for_outcome":6},"validSelection":{"rows":1,"authoritativeRows":[true],"allOutcomeWeightSumsOne":true}}
```

After (C19b track):
```json
{"caseId":"2025-10-26T12:00:00+00:00|2025-10-27|900000|0022600000","outcomeId":"2025-10-27|0022600000|900000","sharedClassifierCategory":"case_universe_invalid","sharedClassifierReason":"missing_case_universe","sharedUniverseStatus":"missing_case_universe","selectorRows":0,"selectorIncludedCases":0,"selectorIncludedCaseCount":0,"caseExclusionReasons":{"case_universe_invalid":1},"outcomeExclusionReasons":{"no_eligible_cases_for_outcome":7},"validSelection":{"rows":1,"authoritativeCases":1,"authoritativeRows":[true],"allOutcomeWeightSumsOne":true}}
```

The shared classifier already reported `case_universe_invalid`; the real-policy selector ignored it and selected one row. C19b excludes it with explicit `case_universe_invalid`, while the intact real-shaped case still selects one authoritative row. `_validate_prediction_evidence` had the same narrow provenance gap; it now rejects removed/contradictory universe, wrong canonical IDs/feature hashes and missing sources (`§3.3`).

## 2. Scope and preserved contracts

- Real count OOF fit/export/CLI and prediction now consume C01 canonical case classification/required source/feature row identity, C24 league/season/scoring version/hash scope, C25 label snapshot source binding seam (strict snapshot authority/cutoff checks), C02 evidence-kind disposition and C20 opportunity-consumed-ledger seam.
- No model statistical formula, head targets/dispersion/opportunity fallback policy, scoring version/weights, exposure contract, representation/columns, cutoff semantics, fallback reasons, or training/exposure data was altered. No database migration/schema change, no model file/DB write, no default model change, no candidate activation, no main/plan edits.
- Diagnostic/synthetic fixture paths remain explicit and non-authoritative; fixture/synthetic defaults never become real evidence or activation proof.

## 3. Implemented correction

### 3.1 Canonical training selection — `ml_counts_oof._select_training_rows`

- Calls shared `ml_replay._classify_case_input(case, origin=..., allow_diagnostic=...)` (C01 input provenance/required-source/feature-row/identity + independent origin-universe classification) and runs independent `mf.validate_case_universe` precedence so missing/contradictory/retrospective/unknown universe is always reported as `case_universe_invalid` (even if C01 provenance mismatch is also present).
- Requires canonical `caseId`/`outcomeId`, exact outcome record identity (outcomeId/gameId/playerId/targetDate), valid current feature version/vector, optional frozen `featureRowDigest`/`featureRow` hash agreement (C01 `canonical_case_feature_row_digest` when present; deterministic standalone fallback only before C01 integration), and finite feature row.
- Consumes C24 scope: checks case scoringVersion against actual scoring weights version and source provenance `leagueId`/`season`/`scoringVersion`/`scoringWeightsSha256`/non-strict override/fallback markers (`scoring_version_mismatch`, `scoring_weights_hash_mismatch`, `source_scope_*`, `non_authoritative_scoring_scope`).
- Checks snapshot `fitInformationCutoff` equals actual fold cutoff (`training_label_snapshot_cutoff_mismatch` blocker) and rejects explicitly non-authoritative snapshots in strict selection (`non_authoritative_training_label_snapshot`); consumes C25's source-bound/authoritative snapshot boundary.
- Consults C02 evidence disposition (`ml_evidence_kind.inspect_evidence` when integrated; standalone compatibility scan only when C02 module is absent): strict real selection excludes case/outcome fixture markers (`synthetic_real_evidence_conflict`); explicit diagnostic/fixture selection (`diagnostic_fixture=True`/`require_authoritative=False`) may include marked rows but records `authoritative=false`, `diagnosticOnly=true`, evidenceKind and disposition with no authoritative claims. Hard-invalid cases (identity, leakage, missing required source, invalid universe, feature hash) remain excluded in diagnostic mode.
- Duplicate caseIds are excluded (`duplicate_case_id`, `duplicateCaseCount`) rather than double-counting repeated origins; per-outcome weights are recomputed as `1/eligible_origins` over remaining eligible repeated origins and verified to sum to 1 (`allOutcomeWeightSumsOne`). Preserves eligibility/exclusion/fallback reason accounting and row summaries.

### 3.2 Count fit/export/ledger — `fit_fold_count_head`, `fit_fold_count_oof_bundle`, `write_fold_bundle`, `verify_fold_bundle`

- Fit computes C02 disposition over cases/outcomes/exposure evidence before selection. Production real mode (`require_authoritative=True`, not `synthetic_only`, `validation_mode="production"`) rejects fixture/diagnostic markers (`synthetic_real_evidence_conflict`, fixtures override a mock verifier) and requires `source_verifier` verified frozen source identity; default fails closed with `independently_verified_source_identity_required`. Explicit diagnostic fixture mode (`synthetic_only=True` / CLI `--synthetic-fixture` / metadata `syntheticOnly=true`, or internal `validation_mode="contract_fixture"`) runs structural fits with non-authoritative disposition; `validation_mode="contract_fixture"` is not CLI-exposed.
- Diagnostic fits append an explicit non-authoritative `count_head_evidence_disposition` input so `validate_fit_manifest` computes `authoritative=false`; fit manifest carries `evidenceDisposition`, `evidenceKind`, `syntheticOnly`, `notRealEvidence`, `diagnosticOnly`, `fixtureOnly`, `contractFixtureOnly`, `structuralValidationOnly`, `markerNames`, `blockerCodes`, `activationAllowed=false`, `defaultModelUnchanged=true`.
- New canonical binding `countHeadTrainingBinding` (`countHeadTrainingBindingSha256`) in fit manifest binds:
  - exact selected canonical case IDs/outcome IDs (`selectedCaseIds`, `selectedCaseIdsSha256`, `selectedCases` with identity/weights/authority), exact `selectedCaseDataSha256`;
  - per-case canonical feature row digest, input provenance digest/sha, caseUniverse digests, coverage digest, outcome label data digest/revision ID/known-from/source;
  - recomputed `outcomeWeights` (case IDs, origins, weight sum, equal recomputation, sum-one) and `allOutcomeWeightSumsOne`;
  - source revision entries hash/count, label snapshot hash/data hash/inputs hash, feature columns version/hash, scoring version/weights/weights hash, validation mode;
  - stat fallback modes/reasons, opportunity fallback summary/rows/rejection reasons and optional C20 opportunity consumed-input ledger hash (`C20ConsumedInputLedgerPresent`/`Sha256`), C02 disposition summary/hash, exclusion reasons/duplicate count, exposure evidence hash/count.
- Binding is stable against later revisions outside the cutoff: outcome label digests cover canonical label fields (not later-store revision-chain metadata) and snapshot data digest covers selected outcome label digests/stable counts/inputs; verified by existing `test_later_outcome_mutation_and_late_revision_invariance` and byte-reproducibility tests.
- Bundle `write_fold_bundle` propagates merged disposition/authority, `countHeadTrainingBindingSha256`, `evidenceDisposition`, `syntheticOnly`, `authoritative`, `diagnosticOnly` per artifact/fold/report and bundle; `verify_fold_bundle` rejects fixture markers claiming real/authority, authoritative manifests with non-authoritative artifacts, binding hash mismatch, and `require_authoritative=True` on fixture/diagnostic bundles. `fit_fold_count_oof_bundle` propagates `validation_mode`/`source_verifier` and reports disposition/binding.

### 3.3 Prediction evidence and model/artifact consumers

- `FoldCountHeadModel._validate_prediction_evidence` now validates feature schema, canonical identity (`case_id_mismatch`/`outcome_id_mismatch`), frozen feature row hash, C01 provenance with full case context, fold/validation window, existing fit-manifest cutoff/outcome-overlap consumer evidence, **training binding** (including training-case membership conflict), C24 scope/scoring version, canonical case classifier (requires authoritative classification for authoritative artifacts; `case_universe_invalid` for missing/contradictory universe; `missing_required_input_sources`/`non_authoritative_input` for narrower evidence), and C02 case/artifact evidence disposition (`synthetic_real_evidence_conflict` if a fixture/diagnostic artifact claims authority). Returns enriched validation metadata (`canonicalCaseId`, `featureRowDigest`, `caseAuthority`, `caseEvidenceKind`, binding/artifact disposition).
- Prediction/exposure path: `validate_shared_exposure_for_case` consumes C02 markers and rejects fixture/diagnostic exposure on authoritative prediction (`synthetic_real_evidence_conflict`); diagnostic fixture models remain non-authoritative. Existing Doubtful/Out official-status-zero override behavior is preserved unchanged.
- `_populate_model_from_payload`/`load_fold_artifact` inspect artifact manifest/payload with C02, reject fixture markers claiming authority, require and validate the case binding/hash, verify feature/scoring/model consistency, and reject missing/tampered binding (`missing_count_case_binding`, `invalid_count_case_binding`); diagnostic fixture artifacts remain loadable only non-authoritatively and rejected by `require_authoritative=True`.
- `component_descriptor`, `artifact_payload`, `source_versions` and `training_metadata.foldMembership` carry binding hash/evidence disposition/selected case IDs/authority/fallback hashes. `ml_components_a09d.A09dCountsAdapter` now raises a structured `ComponentUnavailableError(code="COUNTS_EXCLUDED")` with `details={"reason": ...}` when the count head returns an excluded prediction (previous `details=` kwarg was unsupported by `ml_components.ComponentUnavailableError`), so component consumers see the canonical exclusion contract.
- CLI `fit-counts-oof`/`verify-counts-oof`/`predict-counts-oof`: `--synthetic-fixture` is explicit diagnostic fixture mode only; output reports/bundle carry non-authoritative disposition; `verify --require-authoritative` rejects synthetic bundles; real-claim input with fixture-marked outcomes fails closed; predict output includes artifact/case authority/evidence fields.

### 3.4 C01/C02/C24/C25/C20 coordination

- **C01:** consumes `mr._classify_case_input`, `validate_case_input_provenance(case=case)`, C01 feature-row digest when present, required-source derivation and identity checks; standalone fallback only when C01 constants/functions are absent. In combined C01 integration, removing `caseUniverse`/`coverage` left C01's fixture provenance mismatch category `input_provenance_invalid` while `universeValidation.status=missing_case_universe`; C19b's independent universe check guarantees selector/prediction exclusion reason `case_universe_invalid`, and all C19b acceptance tests pass in combined tree.
- **C02:** canonical `ml_evidence_kind.inspect_evidence` used when present; marker/disposition vocabulary is not duplicated in normal integrated path (minimal fallback only for standalone baseline test execution). Fixture markers always win over verifier authority; `contract_fixture` validation mode always remains non-authoritative.
- **C24:** consumes scoring/league/season scope fields and explicit/fallback scoring non-authority; preserves C24 provenance shape and snapshot/cutoff contracts.
- **C25:** consumes authoritative snapshot/source-bound labels: snapshot cutoff equality, explicit non-authoritative snapshot rejection in strict selection, stable label snapshot/outcome revision binding hashes; no fallback authority manufacture. Real C25-produced diagnostic snapshots are usable only in diagnostic fixture mode; authoritative real fits remain fail-closed.
- **C20:** leaves opportunity denominator extraction/specs untouched; binding hashes opportunity fallback summary/extensions and any C20 consumed-input ledger fields returned in opportunity summary/extensions, so C20 can add its verified denominator/unit ledger without overwriting C19b's C01 case binding.

## 4. Changed files, functions, schema/API

| File | Changes |
| --- | --- |
| `fantasy_projections/ml_counts_oof.py` | New C19b helpers/constants (§3.1); rewritten canonical `_select_training_rows`; `classify_count_outcome` unchanged; `_c19b_outcome_label_digest`/`_c19b_label_snapshot_data_digest`/binding builder+validator; `fit_fold_count_head` disposition/binding/non-authoritative manifest inputs; `FoldCountHeadModel._validate_prediction_evidence`, `component_descriptor`, `artifact_payload`, exposure validation; `_populate_model_from_payload` binding/C02 validation; bundle write/verify disposition/binding; `fit_fold_count_oof_bundle` validation_mode/source_verifier + reports; CLI fit/predict evidence fields; A09a exposure path C02 check. |
| `fantasy_projections/ml_components_a09d.py` | `A09dCountsAdapter.predict_fragment` raises structured `ComponentUnavailableError` with `details` attached after construction (two excluded branches); no membership/authority logic weakened. |
| `fantasy_projections/test_ml_counts_oof.py` | Existing tests updated for explicit synthetic fixture diagnostics (authoritative false fit manifest/non-auth evidence input; snapshot outcomes for authoritative selector tests; missing-opportunity case provenance rebuilt consistent with C01/C19b; blocker code tuple includes explicit fixture conflict). |
| `fantasy_projections/test_ml_counts_case_eligibility.py` (new) | 16 focused acceptance tests: audit reproduction, contradictory flags/future identity, feature row/hash/missing source, synthetic marker/diagnostic separation, duplicate origins/recomputed weights, snapshot cutoff/non-auth snapshot, scoring scope mismatch, prediction evidence rejections, adapter/consumer membership, binding manifest shape, tampered/absent binding, bundle/CLI diagnostic fixture and authority refusal, C02 contract fixture mode/real fail-closed/mock verifier fixture override, missing real data blocker. |

No database tables/migrations/columns, no OpenAPI route changes, no model file format version bump; additive artifact/manifest/diagnostic fields only (`countHeadTrainingBinding`, `countHeadTrainingBindingSha256`, `evidenceDisposition`, `evidenceKind`, `syntheticOnly`, `notRealEvidence`, `diagnosticOnly`, `fixtureOnly`, `contractFixtureOnly`, `structuralValidationOnly`, `markerNames`, `blockerCodes`, `activationAllowed=false`, `defaultModelUnchanged=true`; model `evidence_disposition`/`training_binding`). New optional internal kwargs: `validation_mode`, `source_verifier` on count fit/bundle; `diagnostic_fixture`, `validation_mode`, `source_verifier`, `evidence_disposition` on `_select_training_rows`; `require_authoritative` on `validate_shared_exposure_for_case`.

Track changed-file SHA-256 (after final edits):
- `ml_counts_oof.py`: `e6372766ec5aee9935d850ff523e36960b0c35588a79f264466bc77188ec2e9f`
- `ml_components_a09d.py`: `d6144d3cde331b5d653e0c128572ffaaec327f2afcc1ef211aea9c2b19ecaecc`
- `test_ml_counts_oof.py`: `4264bb9b3470e5f4bc323f27bd54049c75a948e630232c4b9ab8fe62f5da322e`
- `test_ml_counts_case_eligibility.py` (new): `64dfe928c44aea461129bf13d559694ae7db95826928c9060b66c1ade6959d42`

## 5. Shared contract, fixtures and manifest

Published under unique C19b paths (nothing existing modified; all synthetic/contract-only, `syntheticOnly=true`, `notRealEvidence=true`, `activationAllowed=false`):

| Artifact | Shared relative path | Bytes | SHA-256 |
| --- | --- | ---: | --- |
| Contract JSON | `contract/c19b-count-training-case-eligibility-contract.json` | 5632 | `e4f286ee6b258a3fa908f65d7f239ba9644d5f8514460b784e7aff24de2d1f31` |
| Contract Markdown | `contract/c19b-count-training-case-eligibility-contract.md` | 3731 | `d0c40335253a61ef7d9dbd43a27dd8fc3a51f9750ee011b57be30c01ebfbdc84` |
| Contract fixture | `fixtures/c19b/c19b-count-eligibility-fixture.json` | 5473 | `d40f8d980410b95324d0979b569badf3768c781b12f54da8aa0fc20190de8f36` |
| Fixtures README | `fixtures/c19b/README.md` | 363 | `2e4428fd215272d1b923e0a1ec7d369cb34060c84915365a53e8e17723209cde` |
| Shared manifest | `manifest/c19b-count-training-case-eligibility-manifest-20261224-081408.json` | 1332 | `60fa6fb338b6d9b6a048f53452d43381ca1e2ce76b9a5b3f57555eee5fcedf1f` |
| Manifest sidecar | `manifest/c19b-count-training-case-eligibility-manifest-20261224-081408.json.sha256` | 133 | `bad746f613f1c8d90425694c2b6f6d44957170caebdf46ff1b9d335128826322` (records `60fa6f…`) |

Sidecar verified: `cd shared/manifest && sha256sum -c c19b-count-training-case-eligibility-manifest-20261224-081408.json.sha256` → `OK`.

## 6. Verification commands and results

Environment: pinned `fantasy_projections/.venv/bin/python` (3.14.10), `OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1`, `env -u FANTASY_PROJECTIONS_BASELINE_DB`, `TMPDIR=/tmp/opencode/c19b-tmp`.

- `python -m py_compile fantasy_projections/ml_counts_oof.py fantasy_projections/ml_components_a09d.py fantasy_projections/test_ml_counts_oof.py fantasy_projections/test_ml_counts_case_eligibility.py` → `PY_COMPILE_OK`.
- Focused C19b acceptance module:
  `python -m unittest fantasy_projections.test_ml_counts_case_eligibility` → **Ran 16 tests in 13.036s — OK**.
- Existing count OOF module:
  `python -m unittest fantasy_projections.test_ml_counts_oof` → **Ran 26 tests in 29.251s — OK**.
- Count + component consumer targeted modules:
  `python -m unittest fantasy_projections.test_ml_components_a09d fantasy_projections.test_ml_components_real fantasy_projections.test_ml_candidate_fallbacks fantasy_projections.test_ml_counts fantasy_projections.test_ml_counts_case_eligibility` → **Ran 67 tests in 161.926s — OK (skipped=1)**.
- Full suite (all `fantasy_projections/test_*.py` modules + `fixtures.pit_revision.test_contract` + `fixtures.pit_cutoff.test_contract`) from a writable mirror of the track (`/tmp/opencode/c19b-suite-mirror`, because the track `implementation/` fixture tree is read-only and `test_ml_replay_runner` mutates temp copies; same environment pattern as C24):
  `python -m unittest $(ls fantasy_projections/test_*.py | sed 's#/#.#g; s#\.py$##') fantasy_projections.fixtures.pit_revision.test_contract fantasy_projections.fixtures.pit_cutoff.test_contract` → **Ran 1196 tests in 427.585s — OK (skipped=7), exit 0**.
- Combined integration smoke with C01 + C02 + C24 patches applied in `/tmp/opencode/c19b-combined` (C01 fixture-builder/test-hunk conflicts resolved by keeping C01 fixture updates + C19b new selector/prediction logic; C24 had two non-C19b fixture/ml_features hunk rejects from applying dependency patches directly; no dependency files were edited in tracks/main):
  - `test_ml_counts_case_eligibility` → **Ran 16 tests in 30.288s — OK** (latest track code).
  - `test_ml_counts_oof` → **Ran 26 tests in 96.856s — OK** (before final minor C20-seam binding hash field addition; new-test suite revalidated after).
  - Dependency-only C01/C02 combined tests show the known C01/C02 interaction failures (`case_manifest_*`/contract-fixture-vs-C02-marker ordering) documented in C01/C02 handoffs; not C19b regressions; coordinator reconciles those tracks separately.
- Baseline integrity after work: baseline DB `0b3f8b7a8205bc03312904da81fcfafc675606450a8d447ca5ff39330f621987` unchanged; `cd baseline && sha256sum -c MANIFEST.sha256` exit 0 (306/306 OK); main DB `a5f342656247c9b13bef61624edf07a6d06453a551af69b5c4ab7b5f8128418e` unchanged.
- Real DB copy probe (`/tmp/opencode/c19b-db-copy.sqlite3`, SHA-256 identical to baseline `0b3f…`, read-only URI):
  - table inventory: `appearances=42546`, `appearance_revisions=70010` (35084 blank `known_from`, empty min, max `2026-12-16T11:25:07+00:00`), `appearance_coverage=42546`, `team_games=3224`, `team_game_revisions=0`, `snapshots=10`, `inputs=11`, `role_events=0`, `player_advanced_features=0`, `opportunity_features=0`, `schedule_revisions=0`, `matchup_week_boundaries=0`.
  - `OutcomeRevisionStore` summary: `revisionCount=112556`, `currentRowCount=42546`, `historicalRevisionRowCount=70010`, `recordedKnownFromCount=70010`, `blankOrApproximateKnownFromCount=42546`; `build_training_label_snapshot(require_authoritative=True)` for cutoffs `2026-11-15`/`2026-12-10` returned `authoritative=False`, `outcomes=0` (diagnostic candidates 5382/6592 only). No genuine authoritative count training labels/cases exist; real OOF fit remains blocked, not converted to a synthetic success.
- Cleanup: removed `/tmp/opencode/c19b-*` probes/copies/mirrors/logs, shared generator script, track `__pycache__`/`.pyc`; baseline data symlink untouched; no probe DB left in track.

## 7. Limitations and blockers

- **Missing real evidence (separate blocker, not engineering acceptance):** baseline DB has zero `schedule_revisions`/`matchup_week_boundaries`/`team_game_revisions`/`role_events`/`player_advanced_features`/`opportunity_features`; real `build_training_label_snapshot(require_authoritative=True)` yields 0 authoritative outcomes; no independently verified frozen source identity/verifier or genuine earlier-fold count OOF export exists. Production real count fit therefore fails closed (`independently_verified_source_identity_required` or `no_eligible_training_rows`/`synthetic_real_evidence_conflict`). Reviewer real runs remain required; no real comparison/activation claim is made.
- **Fixture-only proof:** C19b tests and shared fixture are synthetic structural contract fixtures; passing tests establish rejection/selection/binding semantics, not predictive performance, real coverage, OOF folds or release-gate acceptance.
- **C01/C02/C24/C25/C20 integration** remains coordinator-owned; see handoff notes. In particular C01's combined fixture provenance embeds universe buckets so removing case fields can surface C01 category `input_provenance_invalid`; C19b explicitly enforces `case_universe_invalid` in selector/prediction. C24 dependency patch had two unrelated fixture-hash/ml_features hunk rejects in the naive combined tree; reconcile by function. C25 is still running; C19b requires its authoritative snapshot/source binding for strict real selection and never manufactures authority when absent. C20 remains owner of denominator authenticity/units; C19b only hashes its ledger fields when present.
- **Historical prebuilt count fixture artifact:** `implementation/fixtures/a09c_fixture_artifacts/` (baseline read-only synthetic bundle) predates the new mandatory case binding; the new loader rejects artifacts missing `countHeadTrainingBinding` (`missing_count_case_binding`, including non-authoritative loads) so downstream consumers cannot bypass evidence binding. It is not used by tests; if a durable historical synthetic bundle is needed, regenerate it with C19b (or retain only as archived non-loadable fixture). No main fixture files were regenerated in this assignment.
- **No activation:** default model `quarter-role-closing-6` unchanged; candidates inactive; official Doubtful/Out zero, strict Lock-In `>`, Sleeper bonuses, refresh-on-request, pruning-off default, raw-PBP temp-only preserved.

## 8. Integration and consumer handoff

- **Merge order (G4):** integrate C25 label snapshot binding and C01/C02/C24 first; apply `goal-corrective-c19b-patch-20261224-082730.diff`. Function-level reconciliation needed in `ml_counts_oof.py` selector/prediction validation where C01's old `validate_case_input_provenance` hunk targeted the pre-C19b loop: keep C19b canonical classifier/universe precedence (pass `case=case` in prediction provenance validation) and preserve C01 fixture-builder/test updates (`source_complete_provenance_for_case`, `build_synthetic_fold_fixture` source-complete provenance). Reconcile `test_ml_counts_oof.py` by keeping C01's complete provenance for missing-opportunity case; our `ml_components_a09d.py` two-line exception fix must be kept alongside C02's `_artifact_identity` changes (C02 hunk touched different functions/lines; combined build applied cleanly).
- **C02:** after merge, `ml_counts_oof` delegates all marker classification to `ml_evidence_kind.inspect_evidence` (the fallback in this track only runs when C02 module is absent). Persisted fit manifest/binding/artifact/bundle diagnostics carry `evidenceDisposition`, marker names/blockers, `structuralValidationOnly` and non-authority; `save`/`load`/`verify` reject fixture markers with real/authority claims. No fixture marker may be cleared by a verifier; mock verifier tests assert fixture conflict.
- **C20:** preserve `_opportunity_value_from_outcome`/`extract_verified_opportunity_exposure`/opportunity spec ownership. Add C20's verified consumed-input ledger to row/opportunity summary or dedicated keys; `_c19b_build_training_binding` hashes opportunity summary + extensions + `C20ConsumedInputLedgerSha256` when present. Do not weaken C01 case binding or per-outcome weights.
- **C25:** integrate label snapshot source binding in `ml_features.build_training_label_snapshot`/`ml_replay._fallback_training_label_snapshot`; C19b strict selector checks exact snapshot cutoff and rejects non-authoritative snapshot, binding hashes stable label snapshot/outcome revision data. Diagnostic fixture revision-store snapshots must remain explicitly non-authoritative; real fit requires C02 `source_verifier` verified source identity.
- **C19a:** forest selector has analogous eligibility/binding; keep shared C01/C02/C24 contracts aligned; no shared file overlap beyond `ml_replay`/`ml_features` contracts (C19b does not edit them).
- **C09/C10a/C23a/C23b/C21a/C21b count consumers:** count fit manifest now exposes `countHeadTrainingBinding*, evidenceDisposition` and selected case/outcome/source hashes; consumers must validate/retain binding and non-authority flags instead of reading only `trainingOutcomeIds`. A09d adapter/component tests pass; `require_authoritative=True` rejects fixture/diagnostic artifacts.
- **C07:** no main fixture checksum files changed by this patch (new shared c19b files are outside active fixture manifests); C01/C02/C24 fixture updates and C07 final live checksum pass remain coordinator/C07-owned.
- **CLI/API:** `fit-counts-oof --synthetic-fixture` remains diagnostic-only; normal `verify-counts-oof --require-authoritative` rejects non-authoritative/synthetic bundles; `predict-counts-oof` returns evidence/authority fields; ordinary default forecast/lookup paths are unchanged and do not import/fit count OOF.
