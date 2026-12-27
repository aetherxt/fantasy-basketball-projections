# D19 — Bind direct tuning and calibration inputs to producing fit evidence

**Assignment:** D19 (corrective goal D; [dispatch brief](goal-corrective-d-dispatch-brief-20261225-181422.md), roadmap [`plan/next-model-improvements.md`](../plan/next-model-improvements.md) lines 132–136).
**Status:** implementation complete in isolated track; no main source/plan edits; no candidate activation.
**Baseline:** run stamp `20261225-181422`; `fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-d-20261225-181422`; source tree SHA-256 `06697e766a6374be93e3655c5ffb99e4ddad8584ca7fd5cb6f9cc7c8a43f36dd`; plan SHA-256 `6cc08c85175fe881e3dec80a80f9b50f1386d06a0ad0868242137db95885d178`.
**Track:** `fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-d19-20261225-181422`.
**Focused patch:** `implementation/goal-corrective-d19-patch-20261226-134649.diff` (SHA-256 `aa6e2f70ceab0ec7e06af805d0bd5bd8107b434dd86582cedef6ed02677e4f34`; 4 changed files: 2 source files, 1 new test module, 1 focused update to an existing test module).

## 1. Scope and defect fixed

**Observed before (baseline).** The direct OOF tuning cache stored only a minimal `predictionArtifactIdentity` (candidate, fold, config hash, tuning quantiles) and the earlier-block calibration records carried a fit-manifest hash/state hash without proving which fit produced each prediction set. Neither the selector (`ml_direct_oof._select_tuning_for_block`), the strict selection consumer (`ml_direct_oof._validate_tuning_selection_membership` / exported-package validation), nor strict earlier-quantile calibration (`ml_direct.fit_pit_calibration` / `_validate_calibration_v2_block`) verified the producing fit's chronology, feature/case/scoring/config identity, training-label membership, freeze time or max-input availability. A synthetic tuning prediction set with a **Nov 5** producing-fit cutoff (and Nov 4 max input) could be used for an **Oct 9** prediction and selected at a **Nov 1** selecting origin; the same leaky identity was accepted as authoritative by strict calibration.

**Expected/after.** Every tuning-cache prediction set and every earlier-block calibration source prediction set carries a `producerFitEvidenceVersion = "d19-producing-fit-evidence-1"` identity with the exact producing fit manifest, feature/case identity, scoring and weights identity, configuration, training-label membership, freeze/execution timestamp and max input availability. The selector recomputes cached prediction hashes/identities and proves the producing fit predates each prediction origin and the selecting block cutoff/origin before ranking. The strict consumer re-validates all per-prediction-set identities in a persisted selection (including leading/trailing source folds). Strict calibration records and calibration blocks validate the identity and reject overlap/missing/malformed proof; synthetic/legacy records without identity become explicitly labeled diagnostic fallback (`authoritativeFitEligible=false`, `diagnosticOnly=true`, legacy counts) instead of authoritative evidence.

**Reproduction probe.** Temporary synthetic contract-only script (created under `/tmp/opencode/d19-work/probe.py`, removed after verification) built one fold-1 tuning prediction (target `2026-10-10`, origin `2026-10-09T12:00:00+00:00`, game `0022600101`, player `92101`) and a fold-2 selecting block with origin `2026-11-01T12:00:00+00:00`. It compared a genuine earlier producing fit (`2026-10-01T12:00:00+00:00` cutoff) against the leaky fit (`2026-11-05T12:00:00+00:00` cutoff, `2026-11-04T12:00:00+00:00` max input) while keeping the prediction vectors and `predictionsContentSha256` unchanged. Command (same script run from the baseline root and the track root with the pinned Python):

```bash
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. \
/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python \
/tmp/opencode/d19-work/probe.py
```

Before (baseline):

```text
genuine_earlier_selector: ACCEPTED {"maxLeafNodes": 2, "minSamplesLeaf": 1}
selector: ACCEPTED leaky producing fit
strict_consumer: ACCEPTED leaky producing fit -> True
calibration_helper: ACCEPTED leaky producing fit; authoritativeFitEligible= True diagnosticOnly= False
```

After (track):

```text
genuine_earlier_selector: ACCEPTED {"maxLeafNodes": 2, "minSamplesLeaf": 1}
selector: REJECTED tuning_fit_cutoff_leakage
strict_consumer: REJECTED tuning_fit_cutoff_leakage
calibration_helper: REJECTED ValueError - calibration producing fit rejected: calibration prediction producing fit: producing fit leakage: calibration prediction
```

**Implemented.** (1) In `ml_direct.py`: added the D19 producing-fit evidence contract (`PRODUCING_FIT_EVIDENCE_VERSION`, required producer fields, calibration evidence fields), `canonical_scoring_weights_sha256`, `prediction_records_sha256` and `validate_producing_fit_identity`; strict calibration record validation now verifies the identity hash/producer/chronology (own origin and selection cutoff), rejects partial proof, and carries the full identity + hash into label revisions; `fit_pit_calibration` records producing-fit evidence counts and gates authoritative eligibility on all producing fits being validated and authoritative; `_validate_calibration_v2_block` re-validates label-revision producer fields/identity/chronology and refuses authoritative claims without validated authoritative producing-fit proof. (2) In `ml_direct_oof.py`: added `_build_producing_fit_identity` and `_training_membership_from_prep`; `_build_tuning_cache` builds an exact producing fit manifest for each fold/config, validates it against the earliest prediction origin, rejects training/prediction and training/validation outcome overlap, and attaches the identity to every cached prediction set; `_select_tuning_for_block` recomputes and verifies identity hashes, feature/scoring/config/quantile-order/weight identity, training membership and chronology before ranking and emits `fitEvidenceValidation`/`sourceFits`/diagnostic fallback labels; `_collect_block_predictions` attaches producing-fit identities to calibration source records; `_build_calibration_for_block` validates identities or rejects partial/leaky/mismatched/missing proof on real evidence; `_validate_tuning_selection_membership` re-validates every config prediction set (including leading/trailing source folds) and propagates scoring weights through package validation; `fit_and_export_corrected_oof` passes prepared membership and evidence kind into the tuning cache and calibration record collection. (3) Added focused tests in `test_d19_producing_fit_evidence.py` and updated the existing direct label-cutoff test fixture to supply a D19-valid producing-fit identity for its authoritative positive control.

## 2. Changed files

| Path | Change |
| --- | --- |
| `fantasy_projections/ml_direct.py` | Added `PRODUCING_FIT_EVIDENCE_VERSION = "d19-producing-fit-evidence-1"`, `PRODUCING_FIT_REQUIRED_FIELDS`, `PRODUCING_FIT_CALIBRATION_EVIDENCE_FIELDS`, `canonical_scoring_weights_sha256`, `prediction_records_sha256`, `validate_producing_fit_identity`; bound strict calibration records (`_validate_strict_calibration_record`) to producing-fit identity/chronology and stored identity+hash in label revision entries; added producing-fit counts/authority gating in `fit_pit_calibration`; re-validated label-revision identities and authority consistency in `_validate_calibration_v2_block`. |
| `fantasy_projections/ml_direct_oof.py` | Added `PRODUCING_FIT_EVIDENCE_VERSION` alias, `DIRECT_TUNING_PREDICTION_VERSION = "d19-direct-tuning-prediction-1"`, `DIRECT_OOF_CALIBRATION_PREDICTION_VERSION = "d19-direct-oof-calibration-prediction-1"`, `_build_producing_fit_identity`, `_training_membership_from_prep`; `_build_tuning_cache` attaches/validates producing fit manifests and identities per fold/config; `_select_tuning_for_block` validates all cached prediction-set identities before ranking and reports `fitEvidenceValidation`/`sourceFits`/fallback labels; `_collect_block_predictions` attaches identities to calibration source records; `_build_calibration_for_block` validates/excludes identity proof; `_validate_tuning_selection_membership` re-validates all config prediction sets (leading/trailing folds, quantiles, config, weights, chronology, authority) and `_resolve_fit_membership_for_case`/`_validate_exported_arrays_and_membership` propagate scoring weights. |
| `fantasy_projections/test_d19_producing_fit_evidence.py` | New focused regression suite (10 tests): defect probe, selector/consumer rejection, calibration block validation/tampering, changed identity with unchanged vectors, genuine earlier fit, labeled diagnostic fallback, quantile order/weights/alternate scoring/retained arrays, later label revision/reused outcome, leading/trailing source folds and confirmation boundaries, public export/load integration, tampered package validation and builder overlap rejection. |
| `fantasy_projections/test_ml_direct_label_cutoffs.py` | Added `_attach_producing_fit_identity` helper so the existing authoritative strict-calibration-record positive control carries a D19-valid producing-fit identity; handcrafted legacy tuning-cache overlap test now declares `evidence_kind="synthetic_fixture"` so it continues to assert `tuning_outcome_overlap` on the legacy diagnostic path. |

No fixture files, no schema migrations and no database changes were added.

## 3. Implementation contract

- **Versions / field names.** `producerFitEvidenceVersion = "d19-producing-fit-evidence-1"` on every prediction-set identity and `producerFit` record; `predictionContractVersion` is `"d19-direct-tuning-prediction-1"` for tuning-cache prediction sets and `"d19-direct-oof-calibration-prediction-1"` for raw fold prediction sets that feed earlier-block calibration. `producerFit` requires: `fitManifestVersion`, `fitInformationCutoff`, `fitInformationCutoffBoundary`, `fitInformationCutoffSemantics`, `fitInformationCutoffDateOnly`, `fitInformationCutoffLatestIncludedDate`, `maxInputAvailability`, `maxInputAvailabilitySource`, `maxInputAvailabilityEvidenceQuality`, `trainingOutcomeIdsSha256`, `trainingOutcomeCount`, `trainingOutcomeDateRange`, `inputsSha256`, `executionTimestamp`, `fitType`, `retrospective`, `authoritative`, `candidateId`, `candidateVersion`, `modelVersion`, `preprocessingVersion`, `featureVersion`, `featureContractVersion`, `featureColumnsSha256`, `scoringVersion`, `scoringWeightsSha256`, `modelConfigSha256`, plus `evidenceKind`, `fold`, `blockId` and optional training-membership fields (`trainingCaseIdsSha256`, `trainingCaseCount`, `snapshotSha256`, `snapshotOutcomeIdsSha256`, `snapshotOutcomeCount`).
- **Identity fields.** Each `predictionArtifactIdentity` carries `producerFitEvidenceVersion`, `predictionContractVersion`, `predictionBasis` (reconstructed, `issuedHistoricalForecast=false`), `fold`, `blockId`, `producerFitId`/`fitId`, `producerFitManifestSha256`/`fitManifestSha256`, `producerFit`, `producerFitSha256`, `fitManifestAuthoritative`/`fitAuthoritative`, `trainingCutoff`/`fitInformationCutoff`/boundary/semantics, `fitMaxInputAvailability`, `fitExecutionTimestamp`/`fitFreezeTimestamp`, `config`/`modelConfig`/`modelConfigSha256`/`configKey`, `featureVersion`/`featureContractVersion`/`featureColumnsSha256`, `scoringVersion`/`scoringWeightsSha256`, `predictionCount`, `caseIdsSha256`, `outcomeIdsSha256`, `predictionRecordsSha256` (case/outcome/fold/origin/weight canonical hash), `predictionsContentSha256`/`predictionDigest`/`predictionSetSha256`, `predictionSetId`, `reconstructionExecutionTimestamp`, training membership hashes and (for tuning) `tuningQuantiles`/`quantileLabels`.
- **Semantics.** `validate_producing_fit_identity` checks canonical identity hash, producer hash, required non-empty fields, placeholder/date-only cutoffs, cutoff boundary/semantics/latest-included-date consistency, exact max-input availability ≤ cutoff allowed availability, feature contract/columns, scoring version/weights hash, config hash/configKey, quantile order and labels, prediction digest/set ID/count/case/outcome/record hashes, training membership agreement, and chronology: the producing fit cutoff and max input must be strictly before every prediction origin (`prediction_origins`) and before the selecting origin/cutoff when supplied. `authoritative` requires an authoritative fit manifest and authoritative input-evidence quality; date-only producing cutoffs cannot qualify as authoritative.
- **Missing/edge behavior.** Real-evidence paths reject missing proof: tuning cache raises `tuning_fit_evidence_missing` (or `fit_cutoff_leakage` when a producing fold fit manifest is late, matching the existing test contract), calibration source records with missing identity are excluded with reason `missing_producing_fit_evidence` and real-kind calibration cannot produce authoritative blocks, and strict calibration records without identity are accepted only as labeled diagnostic fallback (or raise `missing producing fit evidence` when `fit_metadata.requireProducingFitEvidence` is true). Synthetic/legacy tuning caches without D19 identity return a labeled diagnostic fallback (`legacyDiagnosticFitEvidence=true`, `diagnosticFallbackReason="legacy_diagnostic_missing_producing_fit_evidence"`, `selectionFitEvidenceStatus` set, `authoritativeTuningEvidence=false`); non-authoritative producing fits yield `diagnosticFallbackReason="non_authoritative_producing_fit_evidence"`, `diagnosticOnly=true`, `syntheticOnly=false` for real kind. Tuning outcome/validation overlap raises `tuning_outcome_overlap`; producing-fit training vs prediction overlap raises `tuning_training_outcome_overlap`; calibration overlap raises `calibration_outcome_overlap`. Identity mismatch/leakage codes include `tuning_fit_cutoff_leakage`, `calibration_fit_cutoff_leakage`, `tuning_fit_identity_hash_mismatch`, `tuning_fit_identity_mismatch`, `invalid_calibration_fit_evidence`, `calibration_fit_identity_mismatch`, `non_authoritative_fit_evidence`.
- **Older-artifact compatibility.** Older diagnostic calibration artifacts with `authoritativeFitEligible=false` remain readable/validatable; older blocks that claimed `authoritativeFitEligible=true` without producing-fit evidence are rejected as authoritative (they can no longer claim authority). Legacy tuning selections remain accepted only as labeled diagnostic fallback (and are rejected under `require_authoritative`). Existing direct fit manifests, export schema versions, score arrays, draws and scoring weights are unchanged; calibration label revisions now retain the full producing-fit identity (payload size grows slightly). No schema or migration was added.

## 4. Verification commands and results

All commands were run from the track root unless noted, using the pinned Python and thread limits from the dispatch brief. Synthetic fixtures only; no network and no main DB writes.

- **Static compilation** (all changed/new modules):
  ```bash
  OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
  PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. \
  /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python \
  -m py_compile fantasy_projections/ml_direct.py fantasy_projections/ml_direct_oof.py \
  fantasy_projections/test_ml_direct_label_cutoffs.py fantasy_projections/test_d19_producing_fit_evidence.py
  ```
  Result: exit 0 (`PY_COMPILE_OK`).

- **New focused suite**:
  ```bash
  OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
  PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. \
  /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python \
  -m unittest fantasy_projections.test_d19_producing_fit_evidence -v
  ```
  Result: **Ran 10 tests — OK** (3.6 s). Includes the public `fit_and_export_corrected_oof` / `load_corrected_oof_export` integration test over the synthetic fixture.

- **Closest existing modules** (chosen because they directly exercise `ml_direct` calibration helpers, direct label cutoffs, release-gate calibration consumption and C25 training-label source binding):
  ```bash
  ... -m unittest fantasy_projections.test_ml_direct \
      fantasy_projections.test_ml_direct_label_cutoffs \
      fantasy_projections.test_ml_release_gates_b05 \
      fantasy_projections.test_c25_training_label_source_binding
  ```
  Result: **Ran 59 tests — OK** (76.3 s; includes direct 19, label cutoffs 9, remaining 31 across the two shared-consumer modules).
  ```bash
  ... -m unittest fantasy_projections.test_ml_direct_oof
  ```
  Result: **Ran 11 tests — OK** (19.6 s). The full suite was not run (per brief; integration coordinator runs it).

- **Defect probe** (synthetic script, baseline vs track): command and before/after output recorded in §1. Baseline accepted the leaky producing fit in selector, strict consumer and calibration; track rejects all three while still accepting the genuine earlier fit.

- **Patch generation and verification**:
  ```bash
  python3 fantasy_projections/subagent_work/d-goal-tools/make_patch.py \
    fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-d-20261225-181422 \
    fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-d19-20261225-181422 \
    fantasy-projections/implementation/goal-corrective-d19-patch-20261226-134649.diff
  sha256sum .../goal-corrective-d19-patch-20261226-134649.diff
  rm -rf /tmp/opencode/d19-applycheck && \
    cp -a .../fantasy-projections-baseline-goal-corrective-d-20261225-181422 /tmp/opencode/d19-applycheck && \
    cd /tmp/opencode/d19-applycheck && \
    git apply --check .../goal-corrective-d19-patch-20261226-134649.diff && \
    git apply .../goal-corrective-d19-patch-20261226-134649.diff && \
    diff -r -x '__pycache__' /tmp/opencode/d19-applycheck/fantasy_projections \
      .../fantasy-projections-track-goal-corrective-d19-20261225-181422/fantasy_projections
  ```
  Result: patch written (177876 bytes; 4 changed files: M `ml_direct.py`, M `ml_direct_oof.py`, A `test_d19_producing_fit_evidence.py`, M `test_ml_direct_label_cutoffs.py`); SHA-256 `aa6e2f70ceab0ec7e06af805d0bd5bd8107b434dd86582cedef6ed02677e4f34`; `git apply --check` exited 0 with no output; `git apply` succeeded; `diff -r` printed nothing (`DIFF_R_IDENTICAL`); the new test module also passed **10 tests OK** from the freshly applied baseline copy.

## 5. Regression coverage

Mapped to the D19 assignment checklist:

1. **Oct 9 prediction with Nov 5 producing-fit cutoff and Nov 1 selecting origin (selector + strict consumer + calibration helper).** `test_oct9_prediction_with_nov5_fit_and_nov1_selection_rejected` — genuine earlier fit accepted (`tuningpred` config 2x1 selected); leaky fit rejected with `tuning_fit_cutoff_leakage` by `_select_tuning_for_block` and `_validate_tuning_selection_membership` with identical prediction vectors/hash; the same leaky identity is rejected by `fit_pit_calibration` (`leakage`) while the earlier identity is `authoritativeFitEligible=true`.
2. **Changed fit identity with unchanged vectors.** `test_changed_fit_identity_with_unchanged_vectors_rejected` — stale producer-fit timestamp (`tuning_fit_identity_hash_mismatch`); rehashed identity with changed training-outcome membership (`tuning_fit_identity_mismatch`, "training membership"); rehashed identity with changed config (`tuning_fit_identity_hash_mismatch`, "configuration"); persisted-selection consumer tamper; missing `producerFit`/required field (`tuning_fit_evidence_missing` / ValueError "missing scoringVersion"); changed cached vectors without updating hash (`tuning_prediction_hash_mismatch`).
3. **Genuinely earlier fit + labeled diagnostic fallback.** `test_genuine_earlier_fit_and_diagnostic_fallback_labels` — authoritative earlier identity passes `validate_producing_fit_identity(..., require_authoritative=True)`, selector accepts; non-authoritative producing fit yields `diagnosticOnly=true`, `syntheticOnly=false`, `diagnosticFallbackReason="non_authoritative_producing_fit_evidence"`, consumer rejects `require_authoritative`; legacy minimal-identity cache yields `legacyDiagnosticFitEvidence=true`, `diagnosticFallbackReason="legacy_diagnostic_missing_producing_fit_evidence"` for synthetic kind and is hard-rejected (`tuning_fit_evidence_missing`) for `evidence_kind="real"`; consumer rejects legacy under `require_authoritative`.
4. **Changed later label revision / changed earlier label availability.** `test_changed_later_label_revision_and_reused_outcome` — selection uses the retained earlier label revision (`laterCorrectionExcluded=true`, `preservesEarlierRevision=true`); changing the later revision's value and availability leaves selected config, prediction-evidence hash and source label evidence unchanged; an earlier label first available after the selection cutoff is excluded (`label_known_after_information_cutoff`) and the predeclared default is retained; repeated outcome across two prediction origins normalizes weights to 0.4/0.6 with per-record producing-fit evidence.
5. **Leading/trailing source folds and confirmation boundary cases.** `test_leading_trailing_source_folds_and_confirmation_boundaries` — two earlier folds `[1,2]`: both leading fold-1 and trailing fold-2 prediction-set identities are validated, stale tamper of either is rejected in selector and consumer; a trailing fold whose producing fit postdates its own prediction origin is rejected as `tuning_fit_cutoff_leakage`; confirmation-window edge targets `2026-12-16` and `2027-01-31` are excluded from a pre-confirmation block's calibration sources with `target_date_not_strictly_before_evaluated_block`; integration export contains no confirmation/untouched targets or blocks and `prospectiveOutcomesEvaluated=0`.
6. **Reused outcome/overlap rejection.** `test_changed_later_label_revision_and_reused_outcome` (tuning source outcome overlapping block validation → `tuning_outcome_overlap`; calibration source outcome overlapping block validation → `calibration_outcome_overlap`); integration `test_builder_rejects_overlapping_evaluated_outcome` (`_build_tuning_cache` rejects a producing fit whose training outcome is also a tuning prediction outcome → `tuning_training_outcome_overlap`).
7. **Quantile order, weights, alternate score identity, retained exact arrays without a new fit.** `test_quantile_order_weights_alternate_score_and_retained_arrays` — selector runs with `md._fit_one_quantile` patched to fail (proving no refit); cached prediction arrays are unchanged and recompute to `predictionsContentSha256`; `tuningQuantiles`/`quantileLabels` reorder rejected; cached record weight change rejected via `predictionRecordsSha256`; alternate `scoringWeightsSha256` mismatch rejected; selection reports exact `scoringWeightsSha256` and quantile order.
8. **Calibration block validation/authority tampering.** `test_calibration_block_validates_producer_identity_and_rejects_tampering` — valid strict block is authoritative with validated identity/producer flags and passes `_validate_calibration_block(..., require_authoritative=True)`; flattened producing-fit cutoff tampering with recomputed block hashes still fails chronology leakage; identity hash tampering rejected; non-authoritative producing fit cannot be flipped to authoritative; legacy strict record without identity becomes diagnostic with `legacyMissingProducingFitEvidenceCount=1`, cannot be flipped to authoritative, and `requireProducingFitEvidence=True` rejects missing proof.
9. **Public package entry point validation.** Integration `test_export_and_public_load_attach_producing_fit_evidence` verifies every exported tuning selection and calibration map carries producing-fit evidence after `fit_and_export_corrected_oof` + `load_corrected_oof_export`, with matching quantile order/weights, validated identities and synthetic diagnostic labels; `test_export_package_validation_rejects_tampered_identity` verifies exported-package validation rejects stale identity tampering, reordered quantiles and a recalibrated-hash leaky calibration revision (`invalid_calibration_membership`).

## 6. Limitations, handoff and merge instructions

- **Dependencies.** D17 (shared `ml_replay.load_artifact`/origin chronology and strict loading contract): D19 calls `replay.resolve_cutoff`, `replay.validate_information_cutoff`, `replay.make_fit_manifest` and `replay.validate_fit_manifest` and depends on D17's stricter chronology/quarantine behaviour remaining compatible; no D17 code is copied here. D18 (forest producing-fit evidence shape): D19 uses an analogous `producerFit`/`predictionArtifactIdentity` shape with the shared version marker `d19-producing-fit-evidence-1` in the direct predictor only; D18 owns `ml_forest*.py` and they do not share files, but the coordinator should reconcile any shared consumer field naming when unifying direct and forest evidence. D02/D06 source authority conventions: authoritative producing fits require the existing `authoritative` manifest and authoritative input-evidence quality contract; real authoritative production remains subject to the broader D02/D17 real-evidence gates and reviewer validation.
- **Shared-file collision points.** `fantasy_projections/ml_direct.py` is also edited by D17 (artifact loading/strict origin validation); D19's additions are at module constants near line 73 and in `_validate_strict_calibration_record`, `fit_pit_calibration`, `_validate_calibration_v2_block` (plus new helpers before `_validate_calibration_v2_block`). Apply D17 first (or reconcile hunks in `ml_direct.py` function-by-function) and rerun both D17 and D19 tests. `fantasy_projections/ml_direct_oof.py` and `test_ml_direct_label_cutoffs.py` are D19-only in this baseline (no other assignment owns them). No `ml_replay.py`, `replay_origin.py`, `ml_features.py`, `service.py`, `calibration.py` or schema files were changed by D19.
- **Recommended integration order.** Merge D02/D06/D17 strict chronology/source-authority changes before authorizing D19, then apply D19; D18 can be integrated independently (separate forest files) and its shared evidence naming reconciled afterwards. After merging, rerun `test_d19_producing_fit_evidence`, `test_ml_direct_oof`, `test_ml_direct`, `test_ml_direct_label_cutoffs`, `test_ml_release_gates_b05` and `test_c25_training_label_source_binding`; run the full suite in the coordinator's integration copy. Confirm no direct export schema/version change, no default candidate activation and no write to the main DB.
- **Coordinator checks.** Inspect the `ml_direct.py` merge collision with D17; verify `PRODUCING_FIT_EVIDENCE_VERSION`/`validate_producing_fit_identity` remain intact if D17 also touches `ml_direct.py`; confirm existing direct OOF export/load and grading still pass (tested here on synthetic fixture only); confirm calibration consumption in release gates/C25 still accepts validated synthetic diagnostics and correctly rejects unbound real claims; check payload size/hash changes for calibration blocks with retained full identities; verify older direct diagnostic artifacts remain readable.
- **Portable reproduction command** (from the integrated source root with the pinned Python/PYTHONPATH):
  ```bash
  OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
  PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. <pinned-python> -m unittest \
  fantasy_projections.test_d19_producing_fit_evidence.D19ProducingFitEvidenceTest.\
  test_oct9_prediction_with_nov5_fit_and_nov1_selection_rejected -v
  ```
  Expected: `OK` (1 test); on the old baseline the same synthetic leaky setup accepted the selector/consumer/calibration helper. Run the full module (`fantasy_projections.test_d19_producing_fit_evidence`) for the 10-test focused suite (expected `OK`).
- **Limitations / missing real-data verification.** All evidence here is synthetic/contract-only (no network, no real historical fit artifacts, no main DB). The D19 identity is built from the retained fit manifest, inputs, training membership and prediction records/cached arrays in-process; the persisted selection/calibration package retains identity hashes/fields and per-record content hashes, but the strict consumer cannot recompute the full `predictionRecordsSha256` over non-kept/excluded prediction records from `sourceLabelEvidence` alone (the selector does recompute it from the retained cache). No independent external source verifier analogous to D18's forest verifier was added; real-evidence authorization remains with the reviewer gates and D17/D02 contracts. Full test suite was not run per dispatch brief. Older pre-D19 calibration artifacts that claimed `authoritativeFitEligible=true` without producing-fit evidence are now rejected as authoritative (diagnostic-only legacy artifacts remain readable), an intentional contract tightening.

Only this report and the focused patch were written in main `implementation/`; no main source, plan, DB, backup, frozen baseline, d-goal-tools or other-track edits were made. Temporary scratch files under `/tmp/opencode/d19-*` were removed after verification.
