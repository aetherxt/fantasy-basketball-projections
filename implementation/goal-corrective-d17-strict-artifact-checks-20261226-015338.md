# D17 — Execute strict artifact checks even without an explicit prediction origin

**Assignment:** D17 ([roadmap](../plan/next-model-improvements.md#d17--execute-strict-artifact-checks-even-without-an-explicit-prediction-origin), [dispatch brief](goal-corrective-d-dispatch-brief-20261225-181422.md), [audit](audit-pre-fix-candidate-boundaries-20261225-050241.md)).
**Status:** implementation complete in isolated track; no main source/plan edits; no candidate activation.
**Baseline:** `fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-d-20261225-181422`, run stamp `20261225-181422`, source tree SHA-256 `06697e766a6374be93e3655c5ffb99e4ddad8584ca7fd5cb6f9cc7c8a43f36dd`, plan SHA-256 `6cc08c85175fe881e3dec80a80f9b50f1386d06a0ad0868242137db95885d178`; main DB SHA-256 `f548e75e8bcf843764383670bcb01f878059915d5e4576bc40f0d13901cf01b3` and backup SHA-256 `0b3f8b7a8205bc03312904da81fcfafc675606450a8d447ca5ff39330f621987` (unchanged after run).
**Track:** `fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-d17-20261225-181422`.
**Focused patch:** `implementation/goal-corrective-d17-patch-20261226-015338.diff` (SHA-256 `25dd742c7424ab7978995a40cccb7aeb0d04ba2a7ba16469a425b3b12b8dd531`; 10 changed files, own slice only).

## 1. Scope and defect fixed

Before D17, `ml_replay.load_artifact` only called `validate_artifact_origin` when `origin` was supplied. An omitted-origin strict load (`require_authoritative=True`, supplied `fold`/`evaluation_start`/`target_date`/`evaluated_outcome_ids`) silently skipped fit authority, supplied case/fold/membership constraints, placeholder rejection, and legacy/unbound-fit rejection. The same omission applied to all prediction-loader wrappers. Diagnostic read-only inspection of historical placeholder and legacy fixtures is intentional and had to remain readable.

Reproduction probe (synthetic, temporary directory; run from a track root):
```bash
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
NUMEXPR_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. \
/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python \
/tmp/opencode/d17-scratch/probe_final.py
```
The probe saved a placeholder (`training_cutoff="unspecified"`), an authoritative modern artifact, a non-authoritative modern artifact, and a legacy v1 unbound non-authoritative diagnostic artifact, then checked strict and diagnostic loads.

Before (baseline):
```text
placeholder_strict_no_origin        LOADED
weak_authority_no_origin            LOADED
fold5_violation_no_origin           LOADED
eval_start_violation_no_origin      LOADED
overlap_no_origin                   LOADED
target_only_no_origin               LOADED
legacy_strict_no_origin             LOADED
placeholder_diagnostic              LOADED
legacy_diagnostic                   LOADED
modern_authority_no_origin          LOADED
exact_origin_equality               REJECTED [ValueError] fit cutoff leakage
invalid_origin                      REJECTED [ValueError] origin must be an ISO timestamp
```
After (track):
```text
placeholder_strict_no_origin        REJECTED [ConsumerEvidenceError:placeholder_artifact] placeholder fit manifest ... is not valid point-in-time fit evidence
weak_authority_no_origin            REJECTED [ConsumerEvidenceError:non_authoritative_fit] non-authoritative fit evidence cannot qualify for an authoritative point-in-time gate
fold5_violation_no_origin           REJECTED [ConsumerEvidenceError:fold_violation] fitInformationCutoff 2026-10-28 exceeds fold 5 trainEnd 2026-09-30
eval_start_violation_no_origin      REJECTED [ConsumerEvidenceError:evaluation_start_violation] must be strictly before evaluation block start 2026-10-28
overlap_no_origin                   REJECTED [ConsumerEvidenceError:fit_outcome_overlap] evaluated outcome(s) appear in fit trainingOutcomeIds
target_only_no_origin               REJECTED [ConsumerEvidenceError:missing_origin] explicit origin or evaluation_start (earliest evaluation time) is required for cutoff validation when no fold window is supplied
legacy_strict_no_origin             REJECTED [ValueError] legacy artifact contract version 'part2-task1-artifact-1' rejected; refit and re-export
placeholder_diagnostic              LOADED
legacy_diagnostic                   LOADED
modern_authority_no_origin          LOADED
fold6_valid_no_origin               LOADED
eval_start_valid_no_origin          LOADED
exact_origin_equality               REJECTED [ConsumerEvidenceError:fit_cutoff_not_before_origin] fit cutoff leakage
invalid_origin                      REJECTED [ConsumerEvidenceError:invalid_origin]
```
Candidate-class reproduction (synthetic `test_ml_counts.fit_small` non-authoritative fit; no origin): baseline `CountHeadModel.load_artifact(path, require_authoritative=True)` returned a loaded model; track rejects with `ConsumerEvidenceError(reason="non_authoritative_fit")` while ordinary diagnostic `CountHeadModel.load_artifact(path)` still loads. This demonstrates a normal candidate class cannot use an invalid artifact through an omitted-origin strict load.

Implemented:
- Added explicit strict-vs-diagnostic resolution to `ml_replay.load_artifact` (`strict` optional, inferred from authority/origin/case/fold/membership requirements; `strict=False` conflicts with any strict requirement). Strict access now rejects legacy/unbound fits and placeholders, validates fit schema, authority, outcome membership, and all supplied target-date/fold/evaluation-start constraints even when origin is omitted. Strict validation errors are surfaced as `ConsumerEvidenceError` (subclass of `ValueError`) with classified reasons.
- Extended `ml_replay.validate_artifact_origin` to accept `origin=None` while still validating fit manifest schema, authority, outcome overlap and supplied constraints; artifact availability is validated against `origin` when given, or `evaluation_start` when given, and canonical syntax is checked in all strict loads.
- Extended `replay_origin.validate_information_cutoff` / `validate_artifact_cutoffs` / `validate_fit_manifest` to validate target-date/fold/evaluation-start constraints without an origin. A case-time constraint without an explicit origin requires `evaluation_start` (earliest evaluation time) or a fold window; otherwise it fails closed with an explicit-origin/evaluation-start error. `require_authoritative` and outcome-overlap checks run independently of origin.
- Added `reject_legacy_artifact_contract` and wired legacy contract rejection into direct, forest, minutes, counts/fold-counts, shooting and ensemble prediction loaders; forwarded `require_authoritative` into their secondary fit-manifest validations. Diagnostic raw `load_artifact(..., read_only=True)` loading of non-authoritative legacy caches and placeholders is preserved for intentional historical inspection.

## 2. Changed files

| Path | Change |
| --- | --- |
| `fantasy_projections/ml_replay.py` | Strict/diagnostic inference (`_strict_artifact_request`), strict `load_artifact` validation with/without origin, optional-origin `validate_artifact_origin`, `reject_legacy_artifact_contract`, error-reason classification for non-authoritative/earliest-evaluation-origin failures. |
| `fantasy_projections/replay_origin.py` | Optional-origin `validate_information_cutoff`/`validate_artifact_cutoffs`, no-origin constraint validation and anchor requirement in `validate_fit_manifest`. |
| `fantasy_projections/ml_direct.py` | Direct loader rejects legacy contract metadata; forwards `require_authoritative` into fit validation. |
| `fantasy_projections/ml_forest.py` | Forest loader rejects legacy contract metadata; passes `require_authoritative` into fit validation. |
| `fantasy_projections/ml_minutes.py` | Minutes loader rejects legacy contract metadata. |
| `fantasy_projections/ml_counts.py` | Counts loader rejects legacy contract metadata; forwards `require_authoritative` into fit validation. |
| `fantasy_projections/ml_counts_oof.py` | Fold counts loader rejects legacy contract metadata. |
| `fantasy_projections/ml_shooting.py` | Shooting loader rejects legacy contract metadata; forwards `require_authoritative` into fit validation. |
| `fantasy_projections/ml_ensemble.py` | Ensemble metadata loader rejects legacy contract metadata. |
| `fantasy_projections/test_d17_strict_artifact_checks.py` | New 8-test focused regression module for D17. |

No fixture changes, no schema migrations/tables/columns, and no main source/plan/DB/other-track edits.

## 3. Implementation contract

- `ml_replay.load_artifact(path, *, read_only=True, origin=None, target_date=None, fold=None, evaluation_start=None, evaluated_outcome_ids=None, require_authoritative=False, strict=None)`:
  - Diagnostic mode: `strict` omitted/`False` with no authority/origin/case/fold/membership requirements. Preserves hash-verified read-only inspection of placeholder and legacy v1 unbound diagnostic artifacts (existing adapter/scoring/diagnostic tests unchanged).
  - Strict mode: `require_authoritative=True`, any supplied `origin`/`target_date`/`fold`/`evaluation_start`/`evaluated_outcome_ids`, or `strict=True`. Always rejects legacy artifact contract versions (including legacy unbound fits) and placeholder fit manifests, validates schema/consistency/hashes, authority (when requested), outcome-overlap membership, and supplied date/fold constraints.
  - `strict=False` combined with any strict requirement raises `ValueError("diagnostic artifact loading (strict=False) cannot be combined ...")`.
  - Omitted-origin case-time checks: `fold` window and `evaluation_start` are valid time anchors and are validated date-level; `target_date`-only (or any case-time constraint with no origin, no `evaluation_start`, no fold) fails with `ConsumerEvidenceError(reason="missing_origin")` and message containing `explicit origin or evaluation_start (earliest evaluation time)`. Explicit origin retains exact UTC strict-before behavior and exact cutoff equality rejection. `require_authoritative=True` with no origin and no case-time constraint validates fit and authority and accepts matching authoritative modern evidence.
- `ml_replay.validate_artifact_origin(manifest, *, origin=None, target_date=None, fold=None, evaluation_start=None, evaluated_outcome_ids=None, require_authoritative=False, context="artifact")`: strict shared seam; `origin` optional; availability checked against origin or evaluation_start when supplied; canonical availability syntax checked otherwise.
- `ml_replay.classify_consumer_evidence_error`: adds `non_authoritative_fit` and `missing_origin` classifications for new strict failures; existing reason labels preserved.
- `ml_replay.reject_legacy_artifact_contract(manifest, *, context="artifact")`: rejects legacy/unsupported contract metadata in prediction loaders while raw diagnostic loading stays available.
- `replay_origin.validate_information_cutoff(..., origin=None, target_date=None, fold=None, evaluation_start=None, ...)`: when origin is omitted, requires `evaluation_start` or a fold window; validates target/fold/evaluation date constraints. `validate_fit_manifest` applies the same rules to fit cutoff, calibration cutoff and artifact-role cutoffs, and still enforces authority and evaluated-outcome overlap without origin.
- Shared authority semantics remain unchanged in this slice: `require_authoritative` currently validates the fit manifest's explicit `authoritative` flag/input evidence quality; independent retained-source verification is owned by D02/D06 and will strengthen the underlying proof without changing these strict call paths.

## 4. Verification commands and results

Pinned Python `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python` with `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.`, from track root:

- Static compile: `python -m py_compile fantasy_projections/replay_origin.py fantasy_projections/ml_replay.py fantasy_projections/ml_direct.py fantasy_projections/ml_forest.py fantasy_projections/ml_minutes.py fantasy_projections/ml_counts.py fantasy_projections/ml_counts_oof.py fantasy_projections/ml_shooting.py fantasy_projections/ml_ensemble.py fantasy_projections/test_d17_strict_artifact_checks.py` → `PY_COMPILE_ALL_OK`.
- New focused regression: `python -m unittest fantasy_projections.test_d17_strict_artifact_checks -v` → 8 tests, 8 pass (`OK`).
- Shared artifact/origin contracts: `python -m unittest fantasy_projections.test_ml_replay fantasy_projections.fixtures.pit_cutoff.test_contract` → 38 tests pass (`OK`).
- Direct/forest/minutes/counts/shooting/ensemble callers:
  - `python -m unittest fantasy_projections.test_ml_counts fantasy_projections.test_ml_shooting fantasy_projections.test_ml_minutes fantasy_projections.test_ml_ensemble` → 91 tests pass (`OK`).
  - `python -m unittest fantasy_projections.test_ml_direct fantasy_projections.test_ml_forest fantasy_projections.test_ml_minutes_oof fantasy_projections.test_ml_counts_oof` → 76 tests pass (`OK`).
- Adjacent loaders/verifiers:
  - `python -m unittest fantasy_projections.test_ml_components_a09d fantasy_projections.test_ml_shooting_oof fantasy_projections.test_origin_feature_audit fantasy_projections.test_ml_evidence_kind_c02` → 55 tests pass (`OK`).
  - `python -m unittest fantasy_projections.test_ml_scoring_adapters fantasy_projections.test_ml_scoring_line fantasy_projections.test_ml_components_real` → 33 tests pass, 2 skipped (`OK`).
  - `python -m unittest fantasy_projections.test_ml_components` → 32 tests pass (`OK`).
- Total focused run: 333 tests executed, 2 existing skips, 0 failures/errors.
- Patch apply check on fresh baseline copy:
  ```bash
  rm -rf /tmp/opencode/d17-applycheck
  cp -a fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-d-20261225-181422 /tmp/opencode/d17-applycheck
  cd /tmp/opencode/d17-applycheck
  git apply --check /home/aether/Documents/fantasy/fantasy-projections/implementation/goal-corrective-d17-patch-20261226-015338.diff
  git apply /home/aether/Documents/fantasy/fantasy-projections/implementation/goal-corrective-d17-patch-20261226-015338.diff
  diff -r --exclude='__pycache__' <track>/fantasy_projections /tmp/opencode/d17-applycheck/fantasy_projections
  ```
  → `APPLY_CHECK_OK`, `TREE_MATCH_OK`.
- Main DB and backup hashes rechecked after run: unchanged (`f548e75e...`, `0b3f8b7a...`).

## 5. Regression coverage

`fantasy_projections/test_d17_strict_artifact_checks.py` covers:
1. Placeholder artifact with strict loading and no origin (`require_authoritative=True`, `strict=True`, origin, origin+authority) rejected; diagnostic `read_only=True`/`strict=False` inspection preserved; `strict=False` conflict rejected.
2. Valid/invalid explicit origin; origin before fit cutoff; exact cutoff timestamp equality including UTC-offset spelling; artifact availability after origin; authority request with matching modern evidence accepted.
3. Fold-only and evaluation-only arguments without origin: valid/invalid fold windows, target date inside/outside fold window, valid/invalid earliest evaluation start, target-date-only requires explicit origin or earliest evaluation time.
4. Outcome-membership overlap without origin rejected; unrelated evaluated outcome accepted with and without authority.
5. Old legacy contract/unbound fits rejected in strict access (authority, strict, origin, membership, fold) while diagnostic read-only inspection remains available.
6. Direct `validate_artifact_origin`/`validate_information_cutoff` behavior without origin, including earliest evaluation time and fold anchors.
7. Normal candidate class (`ml_counts.CountHeadModel.load_artifact`) cannot use a non-authoritative modern artifact through omitted-origin strict loading; diagnostic load remains available; legacy contract metadata rejected by the prediction loader.
8. Synthetic contract fixtures only; no real candidate fit or release authority was claimed.

## 6. Limitations, handoff and merge instructions

- **Dependencies:** D02 owns independent retention/source-authority verification for training outcomes and fit manifests; D06 owns independent source-identity verification for ensemble metadata save/load. This track implements the D17 strict-loading seam against the documented current fit-manifest authority contract (`authoritative`/input evidence quality) and does not duplicate D02/D06 verification. When integrated after D02/D06, the shared `validate_fit_manifest`/`validate_artifact_origin` strict path should consume their verified source disposition; `load_ensemble_metadata` should continue to rely on D06's independent verification for real-mode metadata authority. D18/D19 should use the strict load contract and its producer-fit evidence without bypassing `load_artifact`.
- **Shared-file collision points:** `ml_replay.py` (`load_artifact`, `validate_artifact_origin`, `classify_consumer_evidence_error`, `ConsumerEvidenceError`, new `_strict_artifact_request`/`reject_legacy_artifact_contract`); `replay_origin.py` (`validate_information_cutoff`, `validate_artifact_cutoffs`, `validate_fit_manifest`, around authority/origin blocks); per-caller loader hunks in `ml_direct.py`, `ml_forest.py`, `ml_minutes.py`, `ml_counts.py`, `ml_counts_oof.py`, `ml_shooting.py`, `ml_ensemble.py`. Apply these focused hunks against each track's baseline; preserve other assignments' changes in the same functions (especially D02/D06/D18/D19/D21/D22/D23/D04c consumers).
- **Recommended integration order:** integrate shared `replay_origin.py` + `ml_replay.py` strict-validation seam first (after agreeing source-binding hooks with D02/D06), then caller hunks, then D18/D19 producer/consumer checks. Rerun the focused D17 tests plus `test_ml_replay`, `fixtures.pit_cutoff.test_contract`, and the direct/forest/minutes/counts/shooting/ensemble modules listed above on the integration copy.
- **Portable reproduction:** from a fresh baseline or integrated copy, run a temporary-directory probe that saves a placeholder (`training_cutoff="unspecified"`), a non-authoritative modern artifact, and a legacy v1 copy, then calls `ml_replay.load_artifact(..., require_authoritative=True)` without origin. Baseline loads them; the patch rejects placeholder (`placeholder_artifact`), weak fit (`non_authoritative_fit`), legacy (`legacy artifact`), and supplied `fold`/`evaluation_start`/`evaluated_outcome_ids` constraints are enforced. Diagnostic `load_artifact(..., read_only=True)` remains readable.
- **Limitations:** synthetic fixtures/contract probes only; no real candidate artifact, genuine source revision store, or real-data verification was used. No schema migration or candidate activation was performed. The scratch probe and apply-check directories under `/tmp/opencode/` were removed; no main source, plan, DB or other-track files were modified.

Only this report and the focused patch were written in main `implementation/`; no main source, plan, database, frozen baseline or other-track edits were made.
