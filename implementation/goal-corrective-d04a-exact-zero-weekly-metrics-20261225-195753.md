# D04a — Accept exact zero in canonical weekly metric verification

- **Assignment:** D04a (corrective goal after the C merge; [dispatch brief](goal-corrective-d-dispatch-brief-20261225-181422.md), roadmap lines 35–39 and required-reading sections in [next-model-improvements.md](../plan/next-model-improvements.md#d04a--accept-exact-zero-in-canonical-weekly-metric-verification); [audit finding D04](audit-corrective-c-20261225-044155.md#L11)).
- **Status:** implementation complete in isolated track; no main source/plan edits; no candidate activation.
- **Baseline:** `fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-d-20261225-181422`, run stamp `20261225-181422`, source tree SHA-256 `06697e766a6374be93e3655c5ffb99e4ddad8584ca7fd5cb6f9cc7c8a43f36dd`, plan SHA-256 `6cc08c85175fe881e3dec80a80f9b50f1386d06a0ad0868242137db95885d178` (from the baseline manifest). Main DB SHA-256 `f548e75e8bcf843764383670bcb01f878059915d5e4576bc40f0d13901cf01b3` and backup SHA-256 `0b3f8b7a8205bc03312904da81fcfafc675606450a8d447ca5ff39330f621987` were unchanged after the run.
- **Track:** `fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-d04a-20261225-181422`.
- **Focused patch:** `implementation/goal-corrective-d04a-patch-20261225-195753.diff` (SHA-256 `79556b596a0f1f1b5d221a8484af542f203c0fbf8acab72683b275ae3048147a`; 2 changed files, own slice only).
- **Report:** `implementation/goal-corrective-d04a-exact-zero-weekly-metrics-20261225-195753.md`.

## 1. Scope and defect fixed

In the baseline `weekly_gate.validate_weekly_gate_summary`, the canonical metric comparison parsed a metric with `_finite` and then used the parsed value as a truthy fallback:

```python
if actual_value is None or not math.isfinite(_finite(actual_value) or float("nan")):
```

Because `0.0` is falsy, `_finite(0.0) or float("nan")` evaluated to `nan`. A finite exact zero in any canonical weekly summary metric (for example `meanBrier=0.0` and `meanCalibrationError=0.0` for a perfect fixture, `observedStrictBeatRate=0.0` for an all-miss sample, or `brierDeterioration=0.0` / `calibrationErrorDeterioration=0.0` for equal baseline/candidate errors) was therefore rejected as missing/non-finite with `WEEKLY_GATE_FORGED_OR_UNBOUND_SUMMARY`.

The reported defect was reproduced on the unmodified baseline copy with a synthetic contract fixture built through the existing C04 `make_fixture`/`_evaluate` helpers, then injecting an authoritative resolver result and binding only at the validator boundary (the audit's resolver seam):

```bash
cd /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-d-20261225-181422
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. \
/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python - <<'PY'
import copy, json, sys, tempfile
from unittest import mock
from fantasy_projections import weekly_gate as wg
from fantasy_projections import test_c04_weekly_gate_binding as c04

with tempfile.TemporaryDirectory(dir="/tmp/opencode") as tmp:
    fixture = c04.make_fixture(tmp)
    result = c04._evaluate(fixture)
    print("METRICS", json.dumps(result["metrics"], sort_keys=True))
    resolution = wg.resolve_reference_manifest(
        fixture["manifest"], evidence_kind="synthetic_fixture", base_dir=fixture["tmp"])
    auth = copy.deepcopy(resolution)
    auth.update({"realEvidenceBound": True, "authoritativeEligible": True,
                 "diagnosticOnly": False, "resolutionEvidenceKind": "real",
                 "evidenceKind": "real"})
    summary = copy.deepcopy(result)
    summary.update({"evidenceKind": "real", "passed": True,
                    "fullEvidencePass": True, "verifiedProspectiveEvidence": True,
                    "partial": False, "verificationRequired": True,
                    "realEvidenceBound": True, "authoritativeEligible": True,
                    "diagnosticOnly": False})
    for key in ("binding", "canonicalSummaryBinding"):
        summary[key] = {**(summary.get(key) or {}), "realEvidenceBound": True,
                        "authoritativeEligible": True, "diagnosticOnly": False}
    with mock.patch.object(wg, "resolve_reference_manifest", return_value=auth):
        try:
            print("VALIDATION", json.dumps(
                wg.validate_weekly_gate_summary(summary), sort_keys=True))
        except wg.WeeklyGateResolutionError as error:
            print("ERROR", error.code, str(error))
            sys.exit(1)
PY
```

Observed before (baseline):

```text
METRICS {"baselineMeanBrier": 0.140625, "baselineMeanCalibrationError": 0.375, "brierDeterioration": -0.140625, "calibrationErrorDeterioration": -0.375, "meanBrier": 0.0, "meanCalibrationError": 0.0, "meanSavedProbability": 1.0, "observedStrictBeatRate": 1.0}
CHECKS {"savedWeeklyLockInBrierDeterioration": {"baselineAvailable": true, "maxDeterioration": 0.001, "observedDeterioration": -0.140625, "pass": true}, "savedWeeklyLockInMeanCalibrationErrorDeterioration": {"baselineAvailable": true, "maxDeterioration": 0.01, "observedDeterioration": -0.375, "pass": true}}
ERROR WEEKLY_GATE_FORGED_OR_UNBOUND_SUMMARY WEEKLY_GATE_FORGED_OR_UNBOUND_SUMMARY: weekly gate summary metric 'meanBrier' missing/non-finite
```

Expected/after (track):

```text
METRICS {"baselineMeanBrier": 0.140625, "baselineMeanCalibrationError": 0.375, "brierDeterioration": -0.140625, "calibrationErrorDeterioration": -0.375, "meanBrier": 0.0, "meanCalibrationError": 0.0, "meanSavedProbability": 1.0, "observedStrictBeatRate": 1.0}
CHECKS {"savedWeeklyLockInBrierDeterioration": {"baselineAvailable": true, "maxDeterioration": 0.001, "observedDeterioration": -0.140625, "pass": true}, "savedWeeklyLockInMeanCalibrationErrorDeterioration": {"baselineAvailable": true, "maxDeterioration": 0.01, "observedDeterioration": -0.375, "pass": true}}
VALIDATION {"bindingPresent": true, "canonicalEventSetSha256": "906112b8922bc834c514552bccee68cbb11b1627ae977bb47c5d4c99cfdcd9c2", "eventCount": 1, "realFullPass": true, "valid": true}
```

Implemented in `fantasy_projections/weekly_gate.py`: the canonical metric loop now parses each expected fresh metric and each summary metric once with `_finite`, checks for `None` (missing, boolean, non-numeric or non-finite) rather than truthiness, and compares the already-parsed finite numbers with the existing `1e-9` tolerance. Exact zeros (including `-0.0`/`0` numeric forms) are accepted; missing, `None`, NaN/inf, boolean, non-mapping and tampered values still fail closed with `WEEKLY_GATE_FORGED_OR_UNBOUND_SUMMARY`. Metric tolerances, event-set/identity/source-store/event-count/metrics-hash checks, minimum evidence and full-pass semantics are unchanged. Synthetic/diagnostic resolutions still never bind real evidence or grant activation authority; the authoritative resolution in the probe/tests is a synthetic seam that isolates post-resolution metric validation only.

## 2. Changed files

| Path | Change |
| --- | --- |
| `fantasy_projections/weekly_gate.py` | In `validate_weekly_gate_summary`, parse fresh and summary canonical metrics once with `_finite`, distinguish missing/non-finite from finite zero, keep `1e-9` tolerance and all existing binding/identity/hash/full-pass checks. |
| `fantasy_projections/test_d04a_exact_zero_weekly_metrics.py` | New 6-test focused regression module covering perfect-zero Brier/calibration and JSON/hash round-trip, all-miss zero strict-beat rate, equal errors zero deterioration, invalid/tampered metric failure, preserved tolerance/binding checks and the package-level `ml_ensemble_a10b.evaluate_weekly_lock_in_events` consumer. |

No fixture files, schema migrations, tables or columns were added or changed. No main source, plan, DB, frozen-baseline or other-track files were edited.

## 3. Implementation contract

- **Entry points / identifiers:** `weekly_gate.validate_weekly_gate_summary` (post-resolution summary validator called by package-level weekly-gate consumers such as `ml_ensemble_a10b.evaluate_weekly_lock_in_events`, `ml_ensemble_a10b.evaluate_candidate_a10b`, `ml_ensemble.save_ensemble_metadata`/`load_ensemble_metadata` and `ml_ensemble.run_package_pipeline`); no new public identifier, version constant, field name or schema field was introduced.
- **Metric parsing semantics:** each of the eight canonical metrics (`meanSavedProbability`, `observedStrictBeatRate`, `meanBrier`, `meanCalibrationError`, `baselineMeanBrier`, `baselineMeanCalibrationError`, `brierDeterioration`, `calibrationErrorDeterioration`) is parsed once through `_finite` for both the fresh recomputed value and the summary value. A parsed value of `None` covers missing keys, non-mapping `metrics`, `None`, booleans, non-numeric strings/objects and non-finite numbers; a parsed finite value of `0.0` (or integer `0`) is valid.
- **Tolerance and binding semantics:** numeric agreement keeps the existing `1e-9` absolute tolerance (`abs(actual - expected) > 1e-9` fails with `disagrees with fresh canonical resolution`). Event-set digest, source-store digest, event count, decision IDs, evidence revision IDs, manifest digest, metrics/checks digest, `realEvidenceBound`/`authoritativeEligible`/`diagnosticOnly` binding flags, `WEEKLY_SUMMARY_BINDING_VERSION`, `resolvedBy="weekly_gate.resolve_reference_manifest"` and full-pass semantics are unchanged.
- **Authority:** no synthetic/fixture/diagnostic result can claim a real full pass or activation through this change. The new regression tests exercise metric validation by patching the module-level resolver seam with an authoritative resolution copied from synthetic C04 canonical events; this is contract-only test isolation, not real evidence or activation authority.
- **Edge behaviour:** older summaries with missing/invalid metrics continue to fail closed with code `WEEKLY_GATE_FORGED_OR_UNBOUND_SUMMARY`; exact zero survives JSON summary serialization/deserialization and canonical metric hashing unchanged.

## 4. Verification commands and results

All commands used the pinned Python `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python` with `OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.` from the track root unless noted.

- **Static compile:** `python -m py_compile fantasy_projections/*.py` → `PY_COMPILE_ALL_OK` (track `__pycache__` removed afterwards).
- **Focused new regression:** `python -m unittest fantasy_projections.test_d04a_exact_zero_weekly_metrics -v` → 6 tests, 6 passed (`OK`).
- **Related existing modules + new regression**  
  `python -m unittest fantasy_projections.test_d04a_exact_zero_weekly_metrics fantasy_projections.test_c04_weekly_gate_binding fantasy_projections.test_exact_weekly_probability fantasy_projections.test_ml_release_gates_b05 fantasy_projections.test_ml_evidence_kind_c02 fantasy_projections.test_ml_ensemble_a10b -v`  
  → 74 tests run: 73 passed, 1 error. The single error is `test_exact_weekly_probability.ExactWeeklyProbabilityTest.test_openapi_and_docs_record_path_version_and_convention`, which reads `README.md` from the isolated track root and hits `FileNotFoundError` there; the identical baseline copy fails the same test with the same missing `README.md` path (confirmed by running that single test from the baseline copy: 1 test, 1 error, `FileNotFoundError .../fantasy-projections-baseline-goal-corrective-d-20261225-181422/README.md`). This is an environment/track-copy limitation, not a D04a regression. Module counts: new D04a 6/6; C04 weekly gate binding 14/14; exact weekly probability 13/14 (1 known track-root README error) plus baseline reproduction; release gates B05 17/17; evidence kind C02 12/12; `test_ml_ensemble_a10b` 11/11. The C04 module includes the package-level `run_package_pipeline`, metadata save/load, CLI and main-DB read-only probe checks; the new module additionally runs the actual `a10b.evaluate_weekly_lock_in_events` consumer.
- **Patch verification:** `cp -a <baseline> /tmp/opencode/d04a-applycheck && cd /tmp/opencode/d04a-applycheck && git apply --check <patch>` → `APPLY_CHECK_OK` (silent exit 0); `git apply <patch>` then `diff -r /tmp/opencode/d04a-applycheck <track>` → `DIFF_R_MATCH`.
- **Main DB/backup integrity:** recomputed SHA-256 matched the baseline manifest values (`f548e75e...` and `0b3f8b7a...`) unchanged; no write to the main DB or backup.

## 5. Regression coverage

Mapped to the D04a checklist:

- **Ordinary/perfect zero path:** C04 synthetic fixture with perfect strict-beat forecast produced `meanBrier=0.0` and `meanCalibrationError=0.0`; accepted through `validate_weekly_gate_summary` at the authoritative resolver seam, with `valid=true`, `realFullPass=true` and matching `canonicalEventSetSha256`; exact zeros preserved through `json.dumps`/`json.loads`, canonical metric hash unchanged and binding `metricsSha256` unchanged.
- **All-miss / zero strict-beat rate:** all-miss synthetic fixture (candidate draws at/below threshold, actual below threshold) produced `observedStrictBeatRate=0.0`, `meanSavedProbability=0.0`, `meanBrier=0.0`, `meanCalibrationError=0.0`; accepted at the seam after JSON round-trip; diagnostic producer remains `fullEvidencePass=false`/`activationAllowed=false`.
- **Equal baseline/candidate errors / zero deterioration:** equal-draw fixture produced `brierDeterioration=0.0` and `calibrationErrorDeterioration=0.0` with both check objects `pass=true`, `observedDeterioration=0.0`; accepted at the seam after JSON round-trip; diagnostic authority remains false.
- **Missing/nonfinite/invalid fail closed:** each of the eight metrics removed fails `WEEKLY_GATE_FORGED_OR_UNBOUND_SUMMARY` with `missing/non-finite`; `None`, NaN, ±inf, `"nan"`, `"inf"`, booleans `True`/`False`, and non-mapping `metrics` (`None`, list, string) fail closed with the same code.
- **Tamper and tolerance preservation:** values within `1e-9` (including `5e-10` around zero) pass; values outside tolerance (`1e-6`, `0.5`, etc.) fail with `disagrees with fresh canonical resolution`; tampered `metricsSha256`, `canonicalEventSetSha256`, `sourceStoreSha256`, `eventCount`, `decisionIds`, `evidenceRevisionIds` and a full-pass summary without binding all fail with `WEEKLY_GATE_FORGED_OR_UNBOUND_SUMMARY`.
- **No synthetic activation authority / full-pass semantics:** synthetic results remain `diagnosticOnly=true`, `fullEvidencePass=false`, `verifiedProspectiveEvidence=false`, `realEvidenceBound=false`, `authoritativeEligible=false`, `activationAllowed=false`; flagged synthetic summary fails validator without the authoritative seam; metadata/candidate/package consumers in the existing C04 and B05 tests remain fail-closed.
- **Actual package-level consumer:** `ml_ensemble_a10b.evaluate_weekly_lock_in_events` on the synthetic reference manifest returns evaluated/passed diagnostic arithmetic with exact-zero Brier and calibration error, canonical resolver binding and no real activation authority.

## 6. Limitations, handoff and merge instructions

- **Dependency / shared-file collision:** D04b also owns weekly verification and the shared evaluator calculation in `weekly_gate.py`, including the same `validate_weekly_gate_summary` metric/verdict region (`weekly_gate.py` lines ~4194–4212). Merge **D04a before D04b** (roadmap merge order). D04b should reuse the parsed finite-number normalization from this change (accept `0.0`, fail `None`/nonfinite) when it independently recomputes checks/verdicts; coordinator must reconcile function/hunk-level edits in `validate_weekly_gate_summary` and rerun both D04a and D04b tests. D04b may tighten the authoritative seam fixture shape in `test_d04a_exact_zero_weekly_metrics._authoritative_seam`; preserve the zero-metric assertions and synthetic-authority invariants.
- **Other shared consumers:** no edits were made to `ml_ensemble_a10b.py`, `ml_ensemble.py` or `weekly_gate.py`'s producer evaluation. D04c's weekly-to-activation identity handoff should continue to consume D04b's fresh resolver identity; D04a does not alter candidate identity, binding fields or versions.
- **Real-data blocker:** no genuine saved weekly Lock-In decisions or authoritative prospective weekly evidence are available in the main DB; no real weekly gate was run and no candidate was activated. All database/manifest fixtures are synthetic contract fixtures, and the authoritative resolver result injected at the validator seam is structural isolation only (the audit's stated method). Genuine real-evidence weekly validation remains pending for the reviewer.
- **Track-copy environment limitation:** `test_exact_weekly_probability`'s OpenAPI/docs test expects a `README.md` at the track root that the frozen baseline/track copy does not contain; verified identical error on the baseline copy. Coordinator should run that test from the integrated main tree where root `README.md` exists.
- **Portable reproduction command:** run the self-contained probe under §1 from the integrated source root (or the track root) with the pinned Python and environment; baseline/before prints `ERROR ... metric 'meanBrier' missing/non-finite`; fixed/track prints `VALIDATION {... "realFullPass": true, "valid": true ...}`. Regression check: `PYTHONPATH=. <pinned python> -m unittest fantasy_projections.test_d04a_exact_zero_weekly_metrics fantasy_projections.test_c04_weekly_gate_binding`.
- **Coordinator checks:** rerun the D04a/C04/B05/C02/a10b modules after applying the patch and after merging D04b; verify `git apply --check` against the fresh baseline manifest hash and preserve the intentional synthetic-only authority assertions.

Only this report and the focused patch were written in main `implementation/`; no main source, plan, DB, backup, frozen-baseline or other-track files were modified. Temporary probe/apply-check files and track `__pycache__` were removed.
