# D18 — Verify earlier forest predictions and labels before tuning

**Assignment:** D18 (corrective goal D; [dispatch brief](goal-corrective-d-dispatch-brief-20261225-181422.md), roadmap [`plan/next-model-improvements.md`](../plan/next-model-improvements.md) lines 127–131). Resumed from the stopped-run midway report [goal-corrective-d18-midway-20261226-031940.md](goal-corrective-d18-midway-20261226-031940.md).
**Status:** implementation complete in isolated track; no main source/plan edits; no candidate activation.
**Baseline:** run stamp `20261225-181422`; `fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-d-20261225-181422`; source tree SHA-256 `06697e766a6374be93e3655c5ffb99e4ddad8584ca7fd5cb6f9cc7c8a43f36dd`; plan SHA-256 `6cc08c85175fe881e3dec80a80f9b50f1386d06a0ad0868242137db95885d178`.
**Track:** `fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-d18-20261225-181422`.
**Focused patch:** `implementation/goal-corrective-d18-patch-20261226-112241.diff` (SHA-256 `0ac539700cd772a5fa1b55d9ef8d4b685a9c254db905783013f56573ecd3cd9d`; 186295 bytes; 4 changed files: 2 source modules + 1 new focused test module + 1 existing-test fixture adjustment).

## 1. Scope and defect fixed

**Observed before (baseline).** Forest OOF tuning froze only a hash (`fitManifestSha256`) plus three flat fit fields in cached prediction metadata, and `select_frozen_config_for_block` accepted `authoritativeTuningEvidence` straight from the caller-supplied `evidence_disposition["authoritativeEligible"]`. There was no validation that a cached earlier-fold prediction's producing fit predated every evaluated pregame origin or the selecting block's cutoff, no check that held-out outcomes were disjoint from the fit's `trainingOutcomeIds`, no check of the fit's `maxInputAvailability`, and no requirement that producing fits, cached distributions or label revisions be independently resolved. `forest_evidence_disposition(..., source_verified=True)` fabricated a verifier returning `verified=True, sourceIdentityVerified=True` from a boolean caller assertion. `_evaluate_candidate_draws_for_tuning(label_evidence=<raw mapping>)` treated a partial label mapping as `cutoff_bound_supplied_label_evidence` with `labelCutoffEnforced: True` and inherited `authoritativeEligible` from the caller disposition. Missing raw `scoreDraws` was lumped into capture-status exclusion labels instead of a specific invalid-prediction reason, and exported OOF rows/blocks did not freeze producing-fit identity.

**Reproduction probe** (`/tmp/opencode/d18-probe.py`, synthetic contract-only; constructed a two-config fold-1 tuning ledger via `replay.make_fit_manifest` and `fo._prediction_artifact_metadata` with row origin `2026-01-04T12:00:00+00:00`, target `2026-01-05`, fit cutoff `2026-02-01T12:00:00+00:00`, max input `2026-01-30T12:00:00+00:00`, selecting cutoff `2026-01-28T23:59:59.999999+00:00`, selecting origin `2026-01-29T12:00:00+00:00`; called `select_frozen_config_for_block(..., evidence_disposition=AUTH)`, `forest_evidence_disposition(evidence_kind="real", source_verified=True)`, and `_evaluate_candidate_draws_for_tuning(label_evidence={"c1": {"eligible": True, "labelValue": 20.0}}, evidence_disposition=AUTH)`):

```bash
cd <baseline-or-track-root>
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. \
/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python \
/tmp/opencode/d18-probe.py
```

Before (frozen baseline):

```text
== probe 1: Jan 4 prediction from Feb 1 fit, Jan 30 max input, Jan 28 selecting cutoff ==
outcome: SELECTED
authoritativeEligible True
authoritativeTuningEvidence True
diagnosticOnly False
evidenceKind real
== probe 2: boolean caller assertion source_verified=True ==
sourceIdentityVerified True
authoritativeEligible False
evidenceKind unverified_real_claim
== probe 3: partial label mapping with authoritative disposition ==
outcome: GRADED
authoritativeEligible True
diagnosticOnly False
labelEvidenceMode cutoff_bound_supplied_label_evidence
labelCutoffEnforced True
```

After (track):

```text
== probe 1: Jan 4 prediction from Feb 1 fit, Jan 30 max input, Jan 28 selecting cutoff ==
outcome: ValueError: forest tuning selection fold 1 config (1, 1): invalid forest tuning prediction evidence: producing fit cutoff is after the selecting block cutoff; producing fit maxInputAvailability is after the selecting block cutoff; producing fit cutoff is not strictly before evaluated pregame origin for case c1: fit=2026-02-01T12:00:00+00:00 origin=2026-01-04T12:00:00+00:00; producing fit cutoff is not before evaluated target date for case c1; producing fit maxInputAvailability is not strictly before evaluated pregame origin for case c1: maxInput=2026-01-30T12:00:00+00:00 origin=2026-01-04T12:00:00+00:00
== probe 2: boolean caller assertion source_verified=True ==
sourceIdentityVerified False
authoritativeEligible False
evidenceKind unverified_real_claim
== probe 3: partial label mapping with authoritative disposition ==
outcome: ValueError: partial label mapping cannot qualify for authoritative forest tuning; blockers=['partial_or_unverified_label_mapping']
```

**Expected/after.** Cached earlier-fold predictions freeze the producing fit's exact manifest, training outcome IDs/case IDs and latest input time with the prediction case/fold/config/feature/scoring identity; selection/consumer validation hard-rejects producing-fit chronology violations and held-out outcome overlap; authoritative selection requires independently resolved/verified producing fits, cached distributions and label revisions; boolean caller assertions and partial label mappings never grant authority; diagnostic grading with specific invalid-prediction/label reasons is preserved where labeled; exported OOF blocks/rows carry and validate the additive fit evidence; older C21b artifacts stay readable but diagnostic-only.

## 2. Changed files

| Path | Change |
| --- | --- |
| `fantasy_projections/ml_forest_oof.py` | **M (+1903/−134).** Added D18 evidence contract constants, `run_independent_evidence_verifier`/`evidence_binding_sha256`/verification helpers; prediction metadata now freeze the exact `fitManifest`, `fitManifestSha256`, `fitInformationCutoff`, `fitTrainingOutcomeIds`/`Sha256`, `fitTrainingCaseIds`, `fitMaxInputAvailability`, `fitExecutionTimestamp` and include them in `predictionDigest`; `_validate_fit_manifest_embedded` and `_validate_prediction_rows_evidence` validate exact identity, chronology, disjointness and per-row reasons; `select_frozen_config_for_block` validates/records fit evidence, requires verified producing fits/distributions/labels for authority and emits diagnostic blockers/reasons; `resolve_forest_tuning_labels_for_cases` requires an independent label verifier for injected resolvers (frozen revision store remains an independent source); export blocks/rows carry and `verify_oof_export_extensions` validates `fitMaxInputAvailability`, `fitTrainingOutcomeIds`/`Sha256`, `fitManifestAuthoritative`; runner/selection/export consumers accept `fit_verifier`/`prediction_verifier`/`label_verifier`/`source_verifier`; boolean `source_identity_verified` is ignored and reported. |
| `fantasy_projections/ml_forest.py` | **M (+110/−12).** `grade_tuning_predictions` reports `prediction_missing_raw_score_draws` for usable rows whose raw `scoreDraws` are missing (unusable rows keep their baseline capture-status reason); `_evaluate_candidate_draws_for_tuning` accepts supplied `label_evidence` for authority only as a complete `FOREST_TUNING_LABEL_VERSION` ledger with matching scoring/cutoff and `labelEvidenceSha256`, otherwise grades it diagnostic-only or raises `partial label mapping ...` under authority. |
| `fantasy_projections/test_ml_forest_oof.py` | **M (+4/−2).** `test_tuning_freeze_ignores_same_and_later_folds` fake rows now use `describe_target_block` origin/validation dates so the held-out synthetic rows satisfy the new D18 fit-chronology validation. |
| `fantasy_projections/test_d18_forest_evidence.py` | **A (778 lines, 15 tests).** Focused synthetic regressions for the D18 checklist plus an integration test through `run_corrected_forest_oof`, `verify_development_export`, `verify_oof_export_extensions` and `grade_forest_oof_export` (released fixture comparator parity). |

## 3. Implementation contract

- **New constants:** `FOREST_PREDICTION_FIT_EVIDENCE_VERSION = "d18-forest-prediction-fit-evidence-1"`, `FOREST_TUNING_VERIFICATION_VERSION = "d18-forest-tuning-verification-1"`, `FOREST_EVIDENCE_BINDING_VERSION = "d18-forest-evidence-binding-1"`, `FOREST_AUTHORITY_REASON_CODES`.
- **Prediction metadata (capture):** `predictionEvidenceVersion`, exact `fitManifest` (JSON-safe copy), `fitManifestSha256` (canonical hash of the exact `fitManifest`), `fitManifestAuthoritative`, `fitInformationCutoff`, `fitMaxInputAvailability`, `fitExecutionTimestamp`, `fitTrainingOutcomeIds`, `fitTrainingOutcomeIdsSha256`, `fitTrainingCaseIds`; `predictionDigest` includes these under the new evidence version (older metadata without the version keeps its legacy digest payload). Optional verification records: `fitSourceVerification`, `predictionSourceVerification`.
- **Verifier contract:** a callable `verifier(binding[, context]) -> {"verified": bool, "sourceId"?, "sourceManifestSha256"?, "errors"?, "reason"?}` (or bool) is run against an exact canonical binding (`producing_fit`, `cached_prediction_distribution`, `tuning_label_revision`) and returns a record with `verificationVersion`, `bindingVersion`, `bindingSha256`, `verified`, `verifier`, `sourceId`, `errors`, `reason`, `independentVerifierCallable`, `details`. Non-callable/boolean values are never proof: they are ignored, recorded in `ignoredCallerBooleanAssertions`, and add blocker `argument_boolean_authority_assertion_ignored`. Recorded verification is accepted only when `verified is True`, `bindingSha256` matches the recomputed current binding, `verificationVersion` matches, and it came from a callable or a declared independent source (`frozen_revision_store`, `persisted_prediction_cache_root`, `retained_fit_source`). `run_independent_evidence_verifier` and `evidence_binding_sha256` are the shared contract for D19.
- **Independent sources:** frozen outcome revision store (label revisions), persisted prediction-cache directory verified by exact file hash/size against the supplied artifact root (cached distributions), or a recorded verification produced by an earlier callable.
- **Hard rejections (raise `ValueError`, selection and consumer):** duplicate `caseId`; fit manifest hash or identity-field mismatch (`fitManifestSha256`, `fitManifestAuthoritative`, `trainingCutoff`, `fitMaxInputAvailability`, `fitExecutionTimestamp`, `fitTrainingOutcomeIds`/`Sha256`); fit cutoff `>=` any evaluated pregame origin or `>=` target date; fit `maxInputAvailability` `>=` any evaluated pregame origin; fit cutoff `>` selecting block cutoff; fit max input `>` selecting cutoff's latest allowed input; held-out outcome in fit `trainingOutcomeIds`; earlier target date `>=` target validation start; earlier outcome overlapping target evaluated outcomes.
- **Authority gates:** authoritative selection requires an authoritative disposition, all producing fit manifests authoritative and schema-valid, all producing fit sources verified, all cached distributions verified, all selected label records `labelAuthoritative` with verified `labelVerification`, and no local blocker. `require_authoritative=True` raises `authoritative forest tuning selection rejected: ... blockers=[...]`. Diagnostic selections remain available with `diagnosticOnly: True`, `authoritativeEligible: False`, `realEvidenceBound: False`, downgraded `evidenceKind` (`real` → `unverified_real_claim`), and specific `authorityBlockers`, `invalidPredictionReasons`, `invalidLabelReasons`, `fitEvidence`, `predictionValidation`, `allProducingFitsValidated`/`allCachedDistributionsVerified`/`allLabelsAuthoritative`.
- **Label resolution:** injected label resolvers need a callable `label_verifier`/`source_verifier` for `labelAuthoritative`; unresolved injected revisions (even with apparent timestamp/digest) yield blockers `label_revision_unverified` / `label_revision_verification_failed` and never authoritative selection. Supplied label ledgers to `_evaluate_candidate_draws_for_tuning` are validated for version, scoring version/weights, cutoff-before-origin and `labelEvidenceSha256`; partial mappings are diagnostic-only (`supplied_partial_label_mapping_diagnostic`, `partialLabelMapping: True`, `labelCutoffEnforced: False`) and raise under authority.
- **Export evidence (additive):** block entries add `fitMaxInputAvailability`, `fitTrainingOutcomeIds`, `fitTrainingOutcomeIdsSha256`; case rows add `fitManifestAuthoritative`, `fitMaxInputAvailability`, `fitTrainingOutcomeIdsSha256`; `verify_oof_export_extensions` rejects row/block mismatches when these D18 fields are present and leaves older exports valid.
- **Compatibility:** no schema or migration added; no DB writes. Older C21b metadata (no `predictionEvidenceVersion`/`fitManifest`) remains readable and grades diagnostically with blocker `prediction_fit_manifest_missing`; it cannot qualify authoritative without re-capture.

## 4. Verification commands and results

All commands run from the track root with the pinned Python and `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.` (pinned Python `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python`).

- **Static compile** (`py_compile` on `ml_forest.py`, `ml_forest_oof.py`, `test_d18_forest_evidence.py`, `test_ml_forest_oof.py`): `PY_COMPILE_OK`.
- **New focused tests** — `-m unittest fantasy_projections.test_d18_forest_evidence -v`: `Ran 15 tests in 34.393s` — `OK` (final rerun on the final track state; reruns after the usability-before-missing-draws refinement were also `OK`).
- **Closest existing modules** — `-m unittest fantasy_projections.test_ml_forest_oof fantasy_projections.test_ml_forest_tuning_cutoffs -v`: `Ran 20 tests in 548.024s` — `OK` (10 + 10; run on the final track state. They cover the OOF exporter CLI/entry point, export tamper/cutoff validation, grading released fixture comparator parity, tuning cutoff derivation/identity/digest/path tamper, late label mutation, grade-cache regrade and A10 consumer validation). Full suite was not run (coordinator runs it).
- **Defect probe** — command and before/after output in §1 (`/tmp/opencode/d18-probe.py`, synthetic contract-only; temporary probe removed after verification).
- **Patch generation** — `python3 fantasy_projections/subagent_work/d-goal-tools/make_patch.py <baseline> <track> implementation/goal-corrective-d18-patch-20261226-112241.diff`: `wrote ... (186295 bytes); 4 changed files`; `sha256sum`: `0ac539700cd772a5fa1b55d9ef8d4b685a9c254db905783013f56573ecd3cd9d`.
- **Patch apply verification** — fresh copy `cp -a <baseline> /tmp/opencode/d18-applycheck2 && cd /tmp/opencode/d18-applycheck2 && git apply --check <patch>` → `APPLY_CHECK_OK` (empty stderr, exit 0); `git apply <patch>` → `APPLY_OK`; `diff -r /tmp/opencode/d18-applycheck2/fantasy_projections <track>/fantasy_projections` → `DIFF_R_CLEAN` (exit 0, no output).
- **Main tree preservation check** — sha256 of main `fantasy_projections/ml_forest.py` (`b5188a67...`), `ml_forest_oof.py` (`993c5d78...`) and `test_ml_forest_oof.py` (`230c7496...`) match the baseline manifest `sourceFiles` hashes exactly.

## 5. Regression coverage

Maps to the D18 roadmap checklist (all tests synthetic/contract-only fixtures in `test_d18_forest_evidence.py` unless noted):

1. **Ordinary / known valid earlier fit and label pair** — authoritative in-memory selection with callable fit/prediction/label verifiers; consumer `validate_forest_tuning_evidence(selection, require_authoritative=True)` accepts the recorded evidence, `fitEvidence` carries exact `fitManifest`, training outcome IDs and `fitMaxInputAvailability`, selected label record is authoritative (`test_known_valid_earlier_fit_and_label_pair_authoritative_in_memory`).
2. **Jan 4 prediction from Feb 1 fit, Jan 30 latest input, Jan 28 selecting cutoff** — hard rejection with specific reasons; also rejected at consumer/selection under an authoritative disposition (`test_jan4_prediction_from_feb1_fit_with_jan30_input_rejected`).
3. **Valid time ordering with fit flagged non-authoritative** — never authoritative (`producing_fit_not_authoritative`), diagnostic grading still selects on earlier folds, `require_authoritative` raises (`test_non_authoritative_fit_valid_ordering_never_authoritative`).
4. **Unresolved injected label revision with apparent timestamp and digest** — never authoritative (`label_revision_unverified`); failing label verifier yields `label_revision_verification_failed` (`test_unresolved_injected_label_revision_never_authoritative`).
5. **Persisted and in-memory cache** — persisted cache root gives `pathValidation: verified_against_root` and `basis: persisted_cache_files_verified_against_root`; tampered `scoreDraws.npy` fails hash/size verification; wrong cache root raises `FileNotFoundError`; in-memory path without a verifier cannot qualify authoritative (`test_persisted_and_in_memory_cache_paths_and_path_mismatch`).
6. **Exact fit hash/path mismatch** — metadata `fitManifestSha256` disagreement (`fit manifest hash mismatch`) and flat-fit-field mismatch (`fit identity mismatch`) rejected; path mismatch covered in 5 (`test_exact_fit_manifest_hash_mismatch_rejected`).
7. **Missing/malformed fit availability** — `None` and malformed strings block authority with `...availability_missing_or_malformed` while diagnostic selection is preserved (`test_missing_or_malformed_availability_blocks_authority`).
8. **Same-instant cutoff** — fit cutoff equal to evaluated origin rejected as not strictly before origin (`test_same_instant_fit_cutoff_equals_origin_rejected`).
9. **Held-out outcome in fit training outcomes** — rejected (`test_held_out_outcome_in_fit_training_outcomes_rejected`).
10. **Missing raw scores** — usable row with absent draws excluded with explicit `prediction_missing_raw_score_draws` in selection `invalidPredictionReasons` and grader `excludedByReason` (`test_missing_raw_scores_reported_and_excluded_diagnostically`).
11. **Repeated outcomes** — same outcome across origins/weights normalized (`weightSum`, `normalizedWeights`, `outcomeCount`) and still selects correctly (`test_repeated_outcomes_normalized_weights`).
12. **Boolean caller assertion** — `source_verified=True` ignored, never verifies source identity, recorded as `ignoredCallerBooleanAssertions` with blocker (`test_boolean_caller_assertion_never_verifies_source`).
13. **Partial label mapping** — diagnostic-only grading with partial-mapping fields; raises under authoritative disposition; raw partial mapping not authoritative (`test_partial_label_mapping_is_diagnostic_only_not_authoritative`).
14. **Legacy C21b metadata** — readable, diagnostic-only, blocker `prediction_fit_manifest_missing`, rejected under `require_authoritative` (`test_legacy_c21b_metadata_readable_diagnostic_only`).
15. **Public entry point / exporter / validator / comparator parity** — `run_corrected_forest_oof` on the synthetic fixture exports D18 block/row fit evidence, `verify_development_export` verified, `verify_oof_export_extensions` `applicable`, `tuningEvidenceValidated`, `allRowCutoffsBeforeOrigins`, `allRowFitManifestsDisjointFromEvaluatedOutcomes`; target-block selection records exact `fitManifest` and persisted-cache distribution verification with explicit `producing_fit_source_unverified`/`producing_fit_not_authoritative` reasons for synthetic evidence; `grade_forest_oof_export` with the released fixture provider and with a built released export yields identical forest and released CRPS (`places=9`) and `commonScoredCases == export caseCount` (`test_oof_exporter_validator_and_released_comparator_parity`).
16. **Existing exporter/validator/comparator/tuning regressions** — `test_ml_forest_oof` and `test_ml_forest_tuning_cutoffs` rerun unchanged (except the 4/2-line fake-row date alignment in `test_ml_forest_oof.py`), 20 tests OK (see §4).

## 6. Limitations, handoff and merge instructions

- **Dependencies and ordering.** D18 is implemented from the frozen D baseline against the documented contracts; D17 (chronology/strict loading) and D19 (direct tuning/calibration evidence) are not in this track and were not implemented here. D18 exposes the shared verifier/binding contract for D19: constants `FOREST_PREDICTION_FIT_EVIDENCE_VERSION` / `FOREST_TUNING_VERIFICATION_VERSION` / `FOREST_EVIDENCE_BINDING_VERSION`, `run_independent_evidence_verifier(verifier, binding, *, context)`, `evidence_binding_sha256(binding)`, and the verification record shape (`verified`, `bindingSha256`, `verificationVersion`, `independentVerifierCallable`, `sourceType`/`independentSourceResolved`, `errors`). D21 later consumes bound predictions/outcomes and can rely on the selection's `fitEvidence`/`predictionValidation` plus label `labelVerification`. Recommended integration order per roadmap: D17 → D18 → D19 → D21 (and align D02/D06 source-authority verifier conventions with D18's callable-verifier contract).
- **Shared-file collisions.** `fantasy_projections/ml_forest_oof.py` and `fantasy_projections/ml_forest.py` are shared with D19 (direct tuning/calibration inputs) and D21 (residual ledgers); `test_ml_forest_oof.py` is touched only to align two fake fixture rows (4/2 lines) and may collide with another forest-OOF assignment editing the same test. Collision points are function-level: `_prediction_artifact_metadata`, `_prediction_digest_payload`, `_validate_prediction_artifact_metadata` / new `_validate_fit_manifest_embedded` + `_validate_prediction_rows_evidence`, `resolve_forest_tuning_labels_for_cases`, `select_frozen_config_for_block`, `validate_forest_tuning_evidence`, `tune_forest_on_earlier_folds`, `run_corrected_forest_oof`, `export_corrected_forest_oof`/`verify_oof_export_extensions` in `ml_forest_oof.py`; `grade_tuning_predictions` and `_evaluate_candidate_draws_for_tuning` in `ml_forest.py`. The coordinator should apply D18's diff against its recorded baseline, reconcile D19's evidence shape additively, and never copy the whole track over an integration copy.
- **Coordinator checks to rerun.** Full test suite; `test_d18_forest_evidence` (15), `test_ml_forest_oof` (10), `test_ml_forest_tuning_cutoffs` (10); forest OOF/export/A10 consumers (`test_ml_forest.py`, `test_ml_forest_case_eligibility_c19a.py`, `test_c25_training_label_source_binding.py`, `test_released_score_export_a03a.py`) and any D17/D19/D21 producer/consumer tests; verify main `ml_forest_oof.py`/`ml_forest.py` merge collisions at function level and inspect exported manifest rows for the new additive fields.
- **Portable reproduction commands** (from integrated source root, pinned Python/PYTHONPATH; synthetic fixtures only):
  ```bash
  OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
  PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. <pinned-python> -m unittest \
  fantasy_projections.test_d18_forest_evidence -v
  ```
  For the focused defect reproduction use `fantasy_projections.test_d18_forest_evidence.D18ForestEvidenceTests.test_jan4_prediction_from_feb1_fit_with_jan30_input_rejected` (expects `ValueError` with the producing-fit chronology reasons), `test_boolean_caller_assertion_never_verifies_source` (expects `sourceIdentityVerified False`) and `test_partial_label_mapping_is_diagnostic_only_not_authoritative` (expects `ValueError` `partial label mapping` under authority); all three pass with `OK`.
- **Limitations.** Synthetic/contract-only fixtures; no real-evidence, historical-replay or network verification was performed or required. Real-authority paths were exercised only with synthetic authoritative dispositions plus callable verifier records, not genuine frozen real captures (that remains a reviewer/evidence blocker outside D18). No candidate is activated (`activationAllowed` stays false). The D18 evidence version is additive: legacy C21b prediction artifacts remain readable but diagnostic-only until re-captured, and `source_verified=True`/`source_identity_verified=True` callers now receive diagnostic-only dispositions (intended contract change). Export validation checks the new fields when present; it does not retroactively enrich older exports.

Only this report (`implementation/goal-corrective-d18-forest-evidence-20261226-112241.md`) and the focused patch (`implementation/goal-corrective-d18-patch-20261226-112241.diff`) were written in main `implementation/`; no main source, plan, DB, backup, frozen baseline, other-track or d-goal-tools edits were made. Temporary scratch paths `/tmp/opencode/d18-*` were removed after verification.
