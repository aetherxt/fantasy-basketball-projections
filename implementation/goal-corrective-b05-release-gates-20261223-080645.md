# B05 — Enforce corrected chronological development blocks and frozen release criteria

**Assignment:** B05 ([brief](../../plan/corrective-followup/b05-release-gates.md)); audit finding [B05](../../implementation/audit-corrective-goal-20261223-031327.md); active plan [next-model-improvements](../../plan/next-model-improvements.md).

**Report timestamp (UTC):** 2026-12-23T08:06:45Z
**Baseline (read-only):** `fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-b-20261223-041941`
**Isolated track:** `fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-b05-20261223-041941`
**Shared contract fixtures (unique B05 paths):** `fantasy_projections/subagent_work/fantasy-projections-goal-corrective-b-shared-20261223-041941/fixtures/b05/` and `manifest/b05-*`.

All test packages, manifests and events described here are deterministic **synthetic contract fixtures**. No real evidence, fitted model, comparison or activation claim is produced. The released default (`quarter-role-closing-6`) is unchanged and every candidate remains inactive.

## 1. Defect reproduction and scope

Baseline reproduction (read-only from baseline track):

```
baseline dec1 rejected: case 'dec1' dated 2026-12-01 is outside predeclared development block 2026-10-01..2026-11-30 (1 offender(s))
baseline split version: pit-ml-split-manifest-2 pit-ml-predeclaration-2
baseline ensemble versions: part2-task8-ensemble-2 part2-task8-ensemble-weights-2
```

Confirmed defects in the baseline:

* `ml_ensemble.PREDECLARED_BLOCKS['development']` and `_validate_activation_block_dates` used Oct 1–Nov 30, rejecting corrected Dec 1–15 development extension cases; corrected split manifest v2 declared development through Dec 15.
* `run_package_pipeline` (legacy and A10b) accepted caller `minDrawCount`/`bootstrap_replicates`/`bootstrap_seed`/threshold grids without binding them to the frozen predeclaration; non-real evidence could pass block checks with caller minima (and tests monkeypatched `PREDECALRED_GATE`).
* Real activation did not require saved weekly Lock-In evidence when `requireSavedWeeklyLockIn` was omitted/false; unverified/partial events could be silently skipped; synthetic source labels were accepted by the weekly event evaluator.
* Corrected split manifest lacked immutable declared case/fold/outcome membership digests and B03 binding fields, allowed consumers to accept legacy summary manifests, and did not explicitly reject superseded corrected v2 artifacts.
* Real fits could produce non-authoritative weight/calibration artifacts, and old ensemble metadata had no frozen gate-policy binding.

Implemented corrections (no production default/API/data changes):

1. **Versioned corrected split/predeclaration and membership** in `ml_replay.py` / `ml_features.py`:
   * New corrected versions: `pit-ml-split-manifest-3`, `pit-ml-predeclaration-3`, `pit-ml-replay-3`; historical `part2-task1-split-manifest-2` and superseded `pit-ml-split-manifest-2` / `pit-ml-predeclaration-2` are preserved as historical declarations for old reports only and are explicitly rejected as active artifacts.
   * Corrected development block: Oct 1–Dec 15 with preserved original Oct 1–Nov 30 window and Dec 1–15 diagnostic subset (`subsetOf=development`, `countedSeparately=false`, `doubleCountingAllowed=false`, `neverUntouchedEvaluation=true`). Confirmation remains Dec 16–Jan 31 and untouched holdout Feb 1–Mar 31; no `reserved_diagnostic` active split.
   * `build_corrected_split_manifest` emits `membershipDeclaration` with canonical raw/eligible/exported case, outcome, fold and split digests (`declarationSha256`), per-fold/spilt membership entries, duplicate/cross-split/cross-fold rejection, `canonicalCaseManifestBinding` (B03 seam), gate policy version/criteria digest and `predeclarationSha256`.
   * Added `historical_predeclaration_reference`, `corrected_development_diagnostic_subset`, `canonical_fold_for_day`, `case_membership_rows`, `build_declared_membership_declaration` and `validate_corrected_split_manifest(manifest, cases=..., outcomes=..., require_membership=..., require_exact_cases=...)`.
   * `validate_corrected_split_manifest` rejects old/incompatible v1/v2/legacy manifests and predeclarations with explicit reasons; rejects duplicate cases/outcomes, cross-split outcome overlap, cross-fold validation duplication, tampered self-hash/declaration digest, wrong windows/flags, folded/split-changed cases, omitted/substituted cases and missing B03 binding. Exported package membership may match either full raw membership or the exact exported membership (folds 1–6 + corrected development/confirmation/holdout; pure training rows excluded) without omitting/substituting cases.
   * Corrected split contract is consumed by direct (`ml_direct_oof._validate_manifest_contract`), forest (`ml_forest_oof.validate_corrected_forest_manifest`), minutes (`ml_minutes_oof.load_corrected_manifest`), shooting (`ml_shooting.fit_shooting_folds` split-manifest validation), A09d common case manifest (`ml_components_a09d.build_common_case_manifest`), comparator export validation/binding (`replay_origin.validate_comparator_export/build_comparator_export` + `ml_direct_oof.grade_corrected_oof_export`), ensemble intake (`ml_ensemble_evidence.validate_ensemble_package`) and evaluator/pipeline (`ml_ensemble.validate_split_predeclaration_binding`, `evaluate_activation_candidate`, `ml_ensemble_a10b.evaluate_candidate_a10b`/`run_package_pipeline`). Old split manifests are rejected explicitly at each consumer; comparator production exports must bind v3 (stub fixtures remain diagnostic).

2. **Frozen release-gate criteria and fixed real pipeline** in `ml_ensemble.py` / `ml_ensemble_a10b.py`:
   * Added immutable `mr.FROZEN_RELEASE_GATE_CRITERIA` and `RELEASE_GATE_POLICY_VERSION = "part2-task8-release-gate-policy-b05-1"` with canonical digest `8a99172c7c95415f05f0dcbc16fd75b6305394b1ec0ece992adc63664c451e7e` (`frozenReleaseGateCriteriaSha256` in the shared contract JSON). `ml_ensemble.PREDECLARED_GATE` remains a public compatibility mapping but all real gate decisions read a deep copy of the frozen criteria; mutating public dict values cannot weaken a real gate.
   * Real criteria enforced: development ≥500 distinct matched played outcomes over ≥8 distinct NBA weeks; confirmation and holdout each ≥200 over ≥4 weeks; ≥320 draws per relevant forecast/representation; strict grid `[10.6, 16.5, 19.95, 22.35]`; ≥1% CRPS improvement; average absolute strict Brier deterioration ≤0.001; 50%/80% coverage error deterioration ≤2 percentage points; paired 95% week-block bootstrap upper endpoint <0 with 2,000 replicates and seed 20261220; subgroup claim eligibility ≥50 outcomes/4 weeks; frozen secondary gates (median MAE, pinball relative, per-threshold strict Brier, Lock-In Brier/calibration); frozen lambda multipliers.
   * Real evidence rejects caller/package weakening of bootstrap count/seed, threshold grid, min draws/draw counts, subgroup minima, gate tolerances, lambda multipliers and diagnostic options. `validate_real_gate_parameters` and `validate_real_draw_counts` enforce this before fit/evaluation; `run_package_pipeline`/CLI reject real `minDrawCount` <320 (1/319), `bootstrap_replicates=1`, wrong seed/grid, non-frozen lambda grid and synthetic provenance relabeled real. Non-real/synthetic runs remain explicitly `diagnosticMode=true` with optional `diagnostic_options` minima and can never activate.
   * Real fits require **authoritative B04 fit/calibration artifacts**: `_validate_artifact_manifest_against_eval` accepts `require_authoritative`, `fit_weights_on_earlier_folds` and `build_calibration_artifact` require authoritative fit manifests/ledger inputs for real evidence; A10b pipeline rejects non-authoritative supplied/output weight/calibration artifacts with explicit reason. This is the B04 seam (B04 may replace ledger construction; B05 enforces authoritative provenance regardless).
   * Real evidence requires a validated corrected split/predeclaration manifest v3 and exact block membership (`validate_block_membership` rejects duplicates, cross-block duplicate outcomes, wrong dates/splits/folds, missing/tampered declared entries and invalid repeated-origin weights); evaluator calls `validate_real_draw_counts` on block cases.
   * Ensemble versions bumped to `part2-task8-ensemble-3`, weights/calibration/input `-3`; A10b pipeline `part2-task8-ensemble-a10b-pipeline-2`/run manifest `a10b-ensemble-run-manifest-2`. `load_ensemble_metadata` rejects old weight/calibration versions and missing/mismatched frozen `gatePolicyVersion`/`gateCriteriaSha256`; metadata/calibration payloads carry split/predeclaration/gate-policy/historical declaration fields.

3. **Verified prospective weekly Lock-In evidence** in `ml_ensemble_a10b.py` / `ml_ensemble.py`:
   * `evaluate_weekly_lock_in_events` for real evidence counts only non-empty saved events satisfying B06 independent verification, B02/B07 completion/grade/revision and complete outcome coverage: independent contemporaneous verified class, authoritative/prospective eligibility true, no prospective/verification blockers, durable source identity + record ID + 64-hex artifact digest + supported adapter verification method, pre-cutoff decision/observation timestamps, verified final/grade status, canonical result/evidence revision, exact saved-vs-graded game set, no unresolved/partial coverage, strict `actualWeeklyBest > scoreToBeat` (ties do not beat), saved + baseline probabilities present, and original frozen secondary checks (saved Lock-In odds strict Brier deterioration ≤0.001, mean calibration error deterioration ≤0.01). Historical proxies, synthetic/fixture events, assertion-only/manual claims (`claim_only_declaration`, no backing artifact), legacy v1 declarations, retrospective evidence, unverified/partial record IDs, mismatched game sets, missing baseline probabilities and dependence variants without separate predeclaration are rejected.
   * Accepts both normalized B05 fields and B06-native `prospectiveSample`/`evidenceVerificationDisposition` fields (`prospectiveCategory=independently_verified_contemporaneous`, `authoritativePreOutcomeEligible`, `evidenceRecordVerification.verifiedRecordIds`/`allVerified`, `evidenceVerificationBlockers`, `evidenceSourceIdentity`, `evidenceArtifactDigest`, `evidenceVerificationMethod`, `verifiedSourcePublishedAt`) plus B07 result identity/revision/cutoff fields (`resultIdentity`, `resultRevision`, `recordedAt`, `finalizationCutoff`/`evidenceCutoff`, `evidenceVerificationDisposition`).
   * Partial evidence reports `partial=true`, usable/rejected/pending counts, `partialGateStatus` (`partialChecksPass`, `fullRequiredEvidencePass`, `activationAllowedWhilePartial=false`), and keeps `passed=false`/`fullEvidencePass=false`; real activation requires full verified pass.
   * Activation always requires saved weekly evidence for real candidates; omitted field or `requireSavedWeeklyLockIn=false`/`weeklyLockInRequired=false` cannot bypass (explicit false raises). Candidate status separates pending, partial/unverified, failed secondary weekly gate and full pass.
   * Verified fixture events are published at shared `fixtures/b05/b05_verified_weekly_lockin_events_fixture_20261223-075505.json` and rejected examples at `b05_rejected_weekly_lockin_examples_20261223-075505.json`.

## 2. Shared contract fixtures and manifest (published to coordinator)

| Artifact | Path | SHA-256 |
| --- | --- | --- |
| B05 contract JSON | `.../shared/fixtures/b05/b05_release_gate_contract_20261223-075505.json` | `c46fa3ffa095a94817e124a3ce92d37989d2cb0363cbbd6191ff1a756e72d5b1` |
| Corrected split/predeclaration manifest fixture | `.../shared/fixtures/b05/b05_split_predeclaration_manifest_fixture_20261223-075505.json` | `09f7ec5be05357212579e4b9ed76aed8a9dc7d88d416456d0cc609ec5c68fb8b` |
| Matching synthetic case rows | `.../shared/fixtures/b05/b05_split_predeclaration_cases_fixture_20261223-075505.json` | `82c353dac9f1f8336292f29d4d7348f81ae490f730c766e2c2aa2b5da449d235` |
| Verified weekly Lock-In events | `.../shared/fixtures/b05/b05_verified_weekly_lockin_events_fixture_20261223-075505.json` | `a9eca726f05d64f6b6807387e584e73a380bb2cfb47c07636eed27319a0ad44c` |
| Rejected weekly Lock-In examples | `.../shared/fixtures/b05/b05_rejected_weekly_lockin_examples_20261223-075505.json` | `de70693b72492936bce458802ab91da9ea78ceca8f76e3a17565db900573bbe5` |
| Shared manifest | `.../shared/manifest/b05-release-gate-contract-manifest-20261223-075505.json` (+ `.sha256`) | `c3544fff0d78cc1840d82768b2c17eda46aa934f09a15a34e26666fc8195601e` |

Fixture manifest details:
* `splitManifestVersion=pit-ml-split-manifest-3`, `predeclarationVersion=pit-ml-predeclaration-3`, generated manifest SHA `5b20d9d8e637e025618d88af05f8f59d4fcd48e9baaddd202188462316a7960e`; `membershipDeclaration.declarationSha256` `0a1375aeb473e4c33afe518d8e72c44b72b635f8f127da68ab855ead57c07b87` binds raw/eligible/exported membership; fixture validation passes `validate_corrected_split_manifest(..., cases=..., require_exact_cases=True)`.
* `frozenReleaseGateCriteriaSha256` is `8a99172c7c95415f05f0dcbc16fd75b6305394b1ec0ece992adc63664c451e7e` in the contract JSON; version constants and consumer entry points are listed there for B04/reviewer.
* All B05 shared files are synthetic-only (`syntheticOnly=true`, `notRealEvidence=true`); no existing shared files were modified.

Fixtures are immutable durable JSON files under the unique shared B05 paths above; the temporary generator script was removed during cleanup. Contract fixture content is also exercised by the in-track tests (`test_ml_release_gates_b05.py`).

## 3. Changed files, functions and versions

Focused patch: `implementation/goal-corrective-b05-patch-20261223-080645.diff` (SHA-256 `c1a29929bfcd732151aebbbc0074dba17b689d00c008e12fb2bc769ee8f88ebf`). Apply from track root with `patch -p1 < implementation/goal-corrective-b05-patch-20261223-080645.diff` (no Git repository; unified diff against frozen baseline).

Source changes (baseline SHA-256 before → track SHA-256 after shown for primary modules):

| File | Key changes |
| --- | --- |
| `ml_replay.py` | Version bump v3; frozen release-gate criteria/version/hash; historical declaration reference; corrected diagnostic subset; canonical fold/membership helpers; `build_declared_membership_declaration`; `validate_corrected_split_manifest`; manifest v3 fields (membershipDeclaration, gate binding, predeclaration hash) |
| `ml_features.py` | Corrected development/confirmation/holdout window constants and `split_for_corrected_date`; historical `split_for_date` unchanged for old reports |
| `ml_ensemble.py` | Version bumps; frozen `FROZEN_GATE_CRITERIA`/`GATE_POLICY_VERSION`; corrected `PREDECLARED_BLOCKS` + historical declarations; `validate_real_gate_parameters`, `validate_split_predeclaration_binding`, `validate_block_membership`, `validate_real_draw_counts`; strict real gate orchestration; weekly required/verified status; metadata loader rejects old versions/gate policy; CLI compact summary fields |
| `ml_ensemble_a10b.py` | Version bumps; frozen criteria in block/candidate gates; split manifest required/validated hard; real raw draw count checks; authoritative B04 fit/calibration enforcement; frozen thresholds/provenance binding; weekly Lock-In verification/completion/strict-coverage/partial contract and native B06/B07 fields; `requireSavedWeeklyLockIn` bypass rejection; metadata gate/split bindings |
| `ml_ensemble_evidence.py` | Corrected split manifest v3 validation and exact membership binding in package intake; explicit rejection of old v2/legacy split manifests and missing real split manifest; summary includes predeclaration/membership/gate fields |
| `ml_direct_oof.py` | Corrected manifest validation uses v3 membership contract/explicit old rejection; comparator split binding blockers and production binding requirement |
| `ml_forest_oof.py`, `ml_minutes_oof.py`, `ml_shooting.py`, `ml_components_a09d.py` | v3 validation/old rejection; member validation at manifest intake/export entry points |
| `replay_origin.py` | Comparator export split-manifest version/sha256 validation and optional build binding; incompatible old versions rejected |
| `fixtures/pit_revision/contract.json`, `SHA256SUMS` | Bumped corrected split/predeclaration/replay version constants for contract test |
| Tests | Added `test_ml_release_gates_b05.py` (17 tests); updated `test_ml_ensemble.py`, `test_ml_ensemble_a10b.py`, `test_ml_ensemble_evidence.py`, `test_ml_direct_oof.py`, `test_ml_scoring_line.py`, `test_ml_scoring_adapters.py` for v3/frozen/weekly behavior and metadata hash refresh |

No schema migrations or database writes were added. `ml_replay_runner.py` was deliberately not changed (stdlib-only preflight fixture path remains unchanged; old fixture-placeholder bundle remains readable).

Version changes: corrected split manifest `pit-ml-split-manifest-3`, predeclaration `pit-ml-predeclaration-3`, corrected replay `pit-ml-replay-3`, ensemble `part2-task8-ensemble-3`, weights `part2-task8-ensemble-weights-3`, calibration `part2-task8-calibration-3`, input contract `part2-task8-ensemble-input-3`, A10b pipeline `part2-task8-ensemble-a10b-pipeline-2`, A10b manifest `a10b-ensemble-run-manifest-2`, gate policy `part2-task8-release-gate-policy-b05-1`.

## 4. Validation, tests and results

Pinned Python: `fantasy_projections/.venv/bin/python` (3.14.10); threads env=2.

Targeted B05 + affected module run (100 tests, all pass):

```
cd .../subagent_work/fantasy-projections-track-goal-corrective-b05-20261223-041941
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 .../.venv/bin/python -m unittest \
  fantasy_projections.test_ml_release_gates_b05 \
  fantasy_projections.test_ml_ensemble_a10b \
  fantasy_projections.test_ml_ensemble \
  fantasy_projections.test_ml_ensemble_evidence \
  fantasy_projections.test_ml_corrected_dataset \
  fantasy_projections.fixtures.pit_revision.test_contract
# Ran 100 tests in 34.102s — OK
```

Specific new B05 tests cover:
* Exact boundaries Nov 30 / Dec 1 / Dec 15 / Dec 16 / Jan 31 / Feb 1 / Mar 31 and outside windows; historical Oct 1–Nov 30 declaration preserved only for old reports; original vs corrected versions; v2/legacy rejection in split validator, direct, forest, minutes, A09d, comparator and ensemble intake.
* Dec extension accepted only in corrected development; diagnostic subset not double counted/never untouched; seven-week development still fails; Dec extension reaches ≥8 weeks; duplicate cases/outcomes/dates/folds rejected; omitted/substituted/tampered membership rejected; manifest self-hash tamper rejected.
* Real gate pass with 500 distinct development outcomes over 8 weeks, 200/4 confirmation and 200/4 holdout with 320 draws, 2,000 bootstrap seed 20261220 and frozen grid; 499 outcomes, 7 weeks, 199 outcomes and 3 weeks fail; frozen minima not weakened by monkeypatching public `PREDECLARED_GATE`.
* Real draw count 1/319 rejected (unit + pipeline/CLI), 320 accepted; bootstrap 1, wrong seed, wrong grid, weak tolerances, subgroup minima <50/4, non-frozen lambda multipliers, real `diagnostic_options` and synthetic relabel rejected; non-authoritative B04 fit artifact/ledger rejected; old metadata weight/calibration version and missing gate policy rejected.
* Synthetic metrics can never promote (including diagnostic pass with valid split manifest and verified-event-shaped fixture); no weekly events blocks real activation even with all blocks passing; `requireSavedWeeklyLockIn=false`/`weeklyLockInRequired=false` rejected; unverified/manual/legacy/synthetic/partial events rejected; missing source/hash/verification method/completion/result revision/game coverage rejected; bad secondary probabilities yield failed weekly gate and no activation; native B06 prospective-sample/B07 result fields accepted; verified events let contract fixture reach candidate-only pass while default model remains `quarter-role-closing-6` and unchanged.
* CLI `ensemble-fit` synthetic diagnostic works/loads new metadata inactive; real CLI/pipeline parameter weakening and synthetic relabel fail closed.

Full track suite command (all 57 `test_*.py` modules + `fantasy_projections.fixtures.pit_revision.test_contract`):

```
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
  .../.venv/bin/python -m unittest <57 modules> fantasy_projections.fixtures.pit_revision.test_contract
# Ran 1089 tests in 301.244s — FAILED (failures=1, errors=5, skipped=7)
```

The only 6 failures are in `test_ml_replay_runner` and are pre-existing environment/read-only fixture copy `PermissionError` failures (read-only `implementation/fixtures/a06a_portable_replay_bundle` copied with read-only modes into `/tmp`); one representative failure was reproduced identically on the read-only baseline track (`test_missing_inputs_fail_before_any_write`), and all other 1,076 non-skipped tests pass. This is outside B05 scope (portable fixture ownership is B09). Full log: `.../shared/manifest/b05-full-suite-20261223-080645.log`; targeted log: `.../shared/manifest/b05-targeted-tests-20261223-080645.log`.

`py_compile` passed for all changed/new Python modules (ensemble/replay/features/evidence/direct/forest/minutes/shooting/a09d/replay_origin/tests). Baseline DB probe (temp copy `/tmp/opencode/b05-db-probe.sqlite3`, removed): 70 tables, 42,546 appearances, 70,010 appearance revisions, max appearance date 2026-12-15, 0 Lock-In decisions/results/evidence rows; baseline DB SHA-256 `f98529d907c76bb13e90ce779d888662f7f18790eb7927477d831fdbcaeefff7` unchanged before/after. No LLM/DB writes, no temp files retained under `/tmp/opencode` after cleanup.

## 5. Handoff, dependencies and blockers

* **B03a/B03b seam:** B03a's published contract/fixtures still reference `pit-ml-split-manifest-2` and a canonical `caseManifest` binding. B05 bumps active corrected manifest/predeclaration to **v3** and publishes the v3 manifest fixture + `membershipDeclaration`/`canonicalCaseManifestBinding`/`exportedMembership` schema; the coordinator must reconcile B03a's manifest version/sha generation to v3, keep `caseManifest.splitManifestSha256` bound to v3's `immutability.generatedManifestSha256`, and run B03a's exact case/provenance/universe checks together with `validate_corrected_split_manifest` (which B05 already calls in ensemble intake/real gate). B03b's dataset builder should emit v3 manifests and the exact membership declaration; old v2 corrected artifacts are rejected.
* **B04 seam:** B05 requires B04's authoritative fit/calibration ledger (`fitManifest.authoritative=true`, actual recorded input availability strictly before earliest evaluated origin, exact training outcomes disjoint from evaluation, real weight/calibration artifacts authoritative). B04's changes to shared `ml_ensemble.py`/`ml_ensemble_a10b.py` must reconcile around B05's `validate_real_gate_parameters`, `validate_split_predeclaration_binding`, `validate_block_membership`, `validate_real_draw_counts`, weekly evidence, and frozen gate-policy metadata fields; coordinator owns final shared-file merge.
* **B06/B07/B02 seam:** B05 accepts native B06 `prospectiveSample`/`evidenceVerificationDisposition` fields (prospectiveCategory, authoritativePreOutcomeEligible, evidenceRecordVerification.verifiedRecordIds, evidenceVerificationBlockers, evidenceSourceIdentity, evidenceArtifactDigest, evidenceVerificationMethod, verifiedSourcePublishedAt), B07 result identity/revision/cutoff fields (`resultIdentity`, `resultRevision`, `recordedAt`, `finalizationCutoff`/`evidenceCutoff`, `evidenceVerificationDisposition`), and B02 verified final/completion evidence. Weekly event exporters should include saved eligible/graded game sets, score-to-beat, actual weekly best, saved and baseline strict-beat probabilities and path model version; partial/missing events are reported explicitly and never activate.
* **Real evidence blockers (unchanged by this engineering work):** main/track has no authoritative frozen corrected dataset/package, no genuine earlier-fold OOF/head exports, no genuine released comparator package, no authoritative B04 fit/calibration artifacts, no saved verified prospective Lock-In decisions/events, and no future confirmation/holdout outcomes (DB cutoff 2026-12-15). No candidate was promoted; `activationAllowed=false` default/`defaultModelUnchanged=true`. Reviewer comparison must wait until genuine frozen inputs exist; historical thresholds/gate values can only be revised via a new reviewer predeclaration recorded before opening untouched outcomes (this implementation accepts no such override).
* **Cleanup:** temporary probe DB `/tmp/opencode/b05-db-probe.sqlite3*` removed; no writes outside the isolated track implementation/report/patch and unique shared `fixtures/b05/`/`manifest/b05-*` paths. Track `implementation/` mode was made owner-writable solely to write this report/patch (baseline/other tracks untouched).
