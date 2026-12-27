# C02 — Reject explicitly fixture-marked data as authoritative real evidence

**Assignment:** C02 ([brief](../../plan/corrective-second-followup/c02-fixture-evidence-isolation.md)); audit finding [C02](../audit-followup-corrective-goal-20261223-165153.md#c02--explicitly-marked-synthetic-contract-data-can-qualify-as-real-critical); active plan [next-model-improvements](../../plan/next-model-improvements.md).

**Report timestamp (UTC):** 2026-12-24T02:06:39Z
**Baseline (read-only):** `fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-c-20261223-180348` (manifest 306; DB sha256 `0b3f8b7a8205bc03312904da81fcfafc675606450a8d447ca5ff39330f621987`)
**Isolated track:** `fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-c02-20261223-180348`
**Shared contract/fixtures/manifests (unique C02 paths):** `fantasy_projections/subagent_work/fantasy-projections-goal-corrective-c-shared-20261223-180348/contract/c02-*`, `fixtures/c02/*`, `manifest/c02-*`.

All packages, ledgers, artifacts and events described here are deterministic **synthetic contract fixtures**. No real evidence, fitted model, comparison or activation claim is produced. The released default (`quarter-role-closing-6`) is unchanged and every candidate remains inactive.

## 1. Defect reproduction and scope

Read-only baseline probe (from baseline track):

```
from fantasy_projections import ml_ensemble_evidence as ev
from fantasy_projections.test_ml_ensemble_evidence import build_real_contract_package
pkg = build_real_contract_package()
v = ev.validate_ensemble_package(pkg, min_draw_count=4)
# {'evidenceKind': 'real', 'realEvidenceBound': True, 'authoritativeEligible': True, 'diagnosticFixturePath': False}
# baseline markers: []
# pkg['provenance']['contractFixtureOnly'] == True
# bundle sourceVersions: {'contractFixture': 'b03a-1'}
```

Confirmed baseline defects:

* `build_real_contract_package()` explicitly sets `provenance.contractFixtureOnly=True` and bundle `sourceVersions.contractFixture`, yet `validate_ensemble_package()` returns `authoritativeEligible=True`, `realEvidenceBound=True`, `diagnosticFixturePath=False`.
* Marker allowlists were duplicated and incomplete across `ml_ensemble_evidence._real_evidence_synthetic_markers`, `package_synthetic_markers`, `ml_ensemble_a10b._package_synthetic_markers` and the fit-ledger checker; nested/producer markers (`contractFixtureOnly`, `sourceVersions.contractFixture`, per-case/outcome/manifest/fit-ledger/calibration markers, known fixture source labels) were unrecognized.
* There was no canonical normalized evidence-kind disposition, no explicit non-authoritative structural validation mode for real-format contract fixtures, no independent source-identity seam for production real mode (absent markers plus self-labelled `evidenceKind=real` were accepted), and derived weight/calibration/fit-ledger/metadata artifacts did not preserve an emitted fixture disposition/marker or reject old contradictory persisted metadata.

After correction (track probe):

```
ev.validate_ensemble_package(pkg, min_draw_count=4)
# EnsembleEvidenceError code=synthetic_real_evidence_conflict:
# "synthetic/fixture stub evidence cannot be relabeled as real or authoritative evidence ..."
d = mek.inspect_evidence(pkg, requested_evidence_kind="real")
# evidenceKind=contract_fixture, conflict=True, markerCount=299,
# markerNames=[contractFixtureOnly, contractFixture, synthetic_fixture_builder, ...],
# authoritativeEligible=False, realEvidenceBound=False
v = ev.validate_ensemble_package(pkg, min_draw_count=4, validation_mode="contract_fixture")
# evidenceKind=contract_fixture, syntheticOnly=True, diagnosticOnly=True,
# fixtureOnly=True, contractFixtureOnly=True, structuralValidationOnly=True,
# diagnosticFixturePath=True, authoritativeEligible=False,
# realEvidenceBound=False, activationAllowed=False, sourceIdentityVerified=False
```

Scope implemented: one canonical evidence-kind/marker classifier and normalized disposition shared by A10a package intake, A10b fitter/calibration/gate/weekly boundary, B04 consumed-input fit ledger, ensemble metadata save/load and legacy pipeline, and shared candidate artifact readers (`ml_replay_runner`, `ml_components_a09d`, `ml_direct_oof`). Preserved: scoring weights/version, frozen release gates, Doubtful/Out zero, strict Lock-In `>`, Sleeper bonuses, refresh-on-request, pruning off, raw PBP temp-only, no auto-fit, inactive candidates, no activation/winner selection; no DB/schema migrations or writes to main/plan/shared existing files.

## 2. Implemented correction

### 2.1 Canonical evidence-kind module — new `ml_evidence_kind.py`

* `EVIDENCE_KIND_VALIDATOR_VERSION = "ml-evidence-kind-1"`, `EVIDENCE_DISPOSITION_VERSION = "ml-evidence-disposition-1"`, validation modes `production` / `contract_fixture` (`contract_fixture` is an internal/test kwarg only, never CLI-exposed).
* Single marker scanner (`collect_evidence_markers` / `inspect_evidence`) covering top-level flags, nested `provenance`/`inputProvenance`/`revisionProvenance`/`sourceProvenance`, `sourceVersions` keys and values, split/case/dataset manifests and per-case rows, component bundles, per-case records, outcome records, fit manifests/fit ledgers, weights/tuning/calibration artifacts, producer configuration and output artifact flags, and weekly event/decision records. Recognizes `contractFixtureOnly`, `sourceVersions.contractFixture`, `syntheticOnly`, `notRealEvidence`, `realEvidence=False`, `fixtureOnly`, `diagnosticOnly`, known fixture/synthetic source/builder/version labels, and `evidenceKind` fixture labels. Explicit false booleans for positive marker keys and unrelated narrative text do not cause false positives; normative split-manifest governance flags (`predeclaration.correctedSplits.*.diagnosticOnly`, `developmentExtension.retrospectiveDevelopmentDiagnosticOnly`) are not treated as producer fixture markers; descriptive `declaredEvidenceKind`/`requestedEvidenceKind` fields are not real claims.
* Normalized disposition: `evidenceKind` (`real`, `contract_fixture`, `synthetic_fixture`, `diagnostic_fixture`, `unverified_real_claim`, `unspecified`), `syntheticOnly`, `notRealEvidence`, `fixtureOnly`, `contractFixtureOnly`, `diagnosticOnly`, `structuralValidationOnly`, `authoritativeEligible`, `realEvidenceBound`, `sourceIdentityVerified`, `activationAllowed=False`, `defaultModelUnchanged=True`, `realModeRequested`, `markerSet`, `markerNames`/`markers`, `markerCount`, `blockerCodes`/`blockers`, `conflict`/`conflictReason`, `sourceVersions`, `manifestIdentities`, `sourceIdentityValues`/`sourceIdentities`, `sourceVerification`. `disposition_summary()` keeps persisted/hash summaries compact and order-independent.
* Blocker codes: `synthetic_real_evidence_conflict`, `explicit_fixture_or_diagnostic_marker`, `independently_verified_source_identity_required`, `missing_real_provenance_binding`, `structural_fixture_validation_only`, `fixture_markers_override_source_verifier`, `source_identity_verifier_error`, `source_identity_verification_conflict`.
* Production real mode: any explicit fixture/diagnostic marker or conflicting real claim rejects with `synthetic_real_evidence_conflict`; absent markers are not positive proof; real mode requires compatible source/manifest provenance plus an independently resolving `source_verifier` callable result (default verifier fails closed with `independently_verified_source_identity_required`). Fixture markers override a verifier's positive result for authority purposes.
* `contract_fixture` structural mode: runs the normal structural checks but always emits `evidenceKind="contract_fixture"`, `syntheticOnly=True`, `notRealEvidence=True`, `fixtureOnly=True`, `contractFixtureOnly=True`, `diagnosticOnly=True`, `structuralValidationOnly=True`, `authoritativeEligible=False`, `realEvidenceBound=False`, `activationAllowed=False`.

### 2.2 Shared consumer integration

| File | Changes |
| --- | --- |
| `ml_ensemble_evidence.py` | Marker helpers delegate to canonical scanner. `validate_ensemble_package(..., validation_mode, source_verifier)` rejects fixture-marked real mode before intake validation; runs structural binding only in explicit `contract_fixture` mode; production real mode still runs full manifest/provenance/universe/cutoff validation, then requires independently verified source identity. Summary/validated output carries additive disposition fields (`evidenceDisposition`, `fixtureOnly`, `contractFixtureOnly`, `diagnosticOnly`, `structuralValidationOnly`, `validationMode`, `realModeRequested`, `sourceIdentityVerified`, `blockerCodes`, `markers`, `activationAllowed=False`). `validate_ensemble_weight_artifact` validates canonical artifact markers, passes validation mode to ledger validator and stays non-authoritative for structural fixtures. |
| `ml_ensemble_a10b.py` | Marker helpers delegate to canonical scanner; `_require_real_package_provenance` uses canonical conflict check; `fit_weights_on_earlier_folds`, `build_calibration_artifact`, `evaluate_weekly_lock_in_events`, `evaluate_block_a10b`, `evaluate_candidate_a10b`, `run_package_pipeline` accept internal `validation_mode`/`source_verifier`, reject fixture-marked real mode before fit/gate, and emit/preserve disposition, `provenance`, `sourceVersions`, `backingManifest`, emitted fixture markers and non-authoritative structural status on weight/calibration/gate/metadata outputs. Pre-gate frozen parameter validation order preserved (saved-weekly flag, min draws, frozen bootstrap/grid/lambda, then fixture conflict/source checks before package validation/fit). |
| `ml_ensemble_fit_ledger.py` | Canonical disposition inspection in `build_fit_consumed_input_ledger`, `validate_fit_consumed_input_ledger`, `validate_fit_artifact_ledger`; rejects fixture-marked real ledgers/artifacts; production real requires source verifier result; `contract_fixture` structural ledger remains non-authoritative (`authoritative=False`, `syntheticOnly=True`, `structuralValidationOnly=True`, `evidenceKind=contract_fixture`) while still enforcing availability/cutoff/membership/binding checks. Ledger persists `provenance`, `sourceVersions`, `sourceIdentityValues`, `backingManifest`, `evidenceDisposition`, marker names/blockers; `manifest_extra_fields` carries them into fit manifests. |
| `ml_ensemble.py` | Canonical `_is_real_evidence_kind`; `evaluate_block`, `evaluate_activation_candidate`, `fit_ensemble_weights`, legacy `run_package_pipeline` reject fixture-marked real mode and expose non-real gate dispositions; `evaluate_activation_candidate` preserves existing frozen criterion checks before conflict/source validation; `save_ensemble_metadata`/`load_ensemble_metadata` inspect payload+manifest, preserve structural/fixture markers, refuse real/activation claims on fixture metadata and reject old contradictory persisted metadata (`synthetic_real_evidence_conflict`/unverified source identity). |
| `ml_replay_runner.py` | Real candidate artifact payload/manifest, run manifest and candidate-fit payload validation now rejects explicitly fixture/diagnostic-marked artifacts with `synthetic_real_evidence_conflict`. |
| `ml_components_a09d.py` | `_is_synthetic_evidence` delegates canonical fixture kind check; `_artifact_identity` inspects manifest/payload/root bundle with canonical classifier, forces `syntheticOnly`/`notRealEvidence` for explicit markers, and records non-authoritative disposition/marker/blocker fields so `_authority_check`/composition rejects fixture authority. |
| `ml_direct_oof.py` | `_is_synthetic_manifest` scans manifest/extra with canonical marker collector (retains legacy checks), so fixture-marked manifests cannot qualify as real. |
| Tests | New `test_ml_evidence_kind_c02.py` (12 tests); adapted `test_ml_ensemble_evidence.py`, `test_ml_ensemble_fit_ledger.py`, `test_ml_ensemble_a10b.py`, `test_ml_release_gates_b05.py` so synthetic real-format fixtures run only under explicit non-authoritative structural/diagnostic semantics; no real-fit success asserted from `build_real_contract_package()` or descendants. |

### 2.3 Compatibility / schema notes

* Additive fields only on validation summaries, weight/calibration artifacts, fit manifests, ledgers and compact metadata; no database schema changes/migrations. `ml-evidence-kind-1` and `ml-evidence-disposition-1` are new version identifiers; existing ensemble artifact versions remain unchanged for additive-compatible outputs.
* `contract_fixture` validation mode is not exposed via CLI or environment switch and never clears markers or creates authority. No production default, scoring, threshold, gate-criteria or retention behavior changed.

## 3. Shared contract, fixtures and manifest (published)

| Artifact | Relative shared path | SHA-256 |
| --- | --- | --- |
| Contract markdown | `contract/c02-evidence-kind-contract.md` | `04fad6536f31481ce0c299003892e3b31cb4e143ac55eec225cafb4de35196ed` |
| Contract JSON | `contract/c02-evidence-kind-contract.json` | `eff1cd3c17a342e36ccaef6a853d1b5a9bd9b2a8df43fa618d33ea1c5fa1184c` |
| Marker placement examples | `fixtures/c02/c02-fixture-marker-examples.json` | `b4d3bac46f5f23b6331923d054fe6214ceb5365d35827e32b13b7bf075e572d2` |
| C04 fictional weekly fixture (marked) | `fixtures/c02/c02-weekly-fabricated-fixture.json` | `f795260704a6553adb74f30298d62081bea5b38f8cc3cfebe1e72e2c9be8aa10` |
| Audit probe before/after | `fixtures/c02/c02-structural-validation-probe.json` | `3dc47a120421cc1036e75e3f0d0c2c123b37a947ab744db76b6b64c0297dc2eb` |
| Fixtures README | `fixtures/c02/README.md` | `b75fdb7679d8306b1799c428f7f790de8a7ea051d19782e4a6f50c60101d5e7d` |
| Shared manifest | `manifest/c02-evidence-kind-contract-manifest-20261223-210636.json` | `e951dfc7828198a817b67915d2abadf02abddc992b9d0d47245a8f1b4ae603f4` |

Manifest sidecar: `manifest/c02-evidence-kind-contract-manifest-20261223-210636.json.sha256`. All shared files are synthetic/contract-fixture only (`syntheticOnly=true`, `notRealEvidence=true`); no existing shared files were modified. No temporary generator script was retained.

Handoff published in contract:
* **C01:** use canonical `inspect_evidence`/`collect_evidence_markers` on cases/sources; C01's canonical source/feature completeness (published C01 contract expects `pit-ml-input-provenance-2`/`pit-ml-case-manifest-2`/feature-row contract) feeds actual eligibility; supply independently resolved frozen source identity through the `source_verifier` seam; never clear fixture markers with a requested evidence kind.
* **C04:** scan weekly events/decision/forecast/final records with canonical `inspect_evidence`; fixture-marked real weekly events raise `synthetic_real_evidence_conflict` before grading; preserve marker/disposition in resolved weekly records and gate results; unmarked caller-asserted fictional events remain non-evidence and require independent C03/C05/C06/C09 resolution. Shared `c02-weekly-fabricated-fixture.json` preserves the audit fictional three-event fixture as marked contract data.

## 4. Validation, tests and results

Environment: pinned `fantasy_projections/.venv/bin/python` (3.14.10), `OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2`, `PYTHONDONTWRITEBYTECODE=1`, `TMPDIR=/tmp/opencode/c02-tmp`.

`py_compile` (all 13 changed/new Python files) — `PY_COMPILE_OK`.

Targeted changed/affected modules (123 tests) — **OK**:

```
env -u FANTASY_PROJECTIONS_BASELINE_DB PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 \
  OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
  TMPDIR=/tmp/opencode/c02-tmp fantasy_projections/.venv/bin/python -m unittest \
  fantasy_projections.test_ml_evidence_kind_c02 \
  fantasy_projections.test_ml_ensemble_evidence \
  fantasy_projections.test_ml_ensemble_fit_ledger \
  fantasy_projections.test_ml_ensemble_a10b \
  fantasy_projections.test_ml_release_gates_b05 \
  fantasy_projections.test_ml_ensemble \
  fantasy_projections.test_ml_components_a09d \
  fantasy_projections.test_ml_direct_oof
# Ran 123 tests in 307.218s — OK
```

Final C02 acceptance module alone after last test update: **Ran 12 tests in 21.691s — OK**. Post-restart focused rerun (`test_ml_evidence_kind_c02` + `test_ml_ensemble_evidence`): **Ran 44 tests in 25.389s — OK**.

C02 acceptance coverage (`test_ml_evidence_kind_c02.py`):
* Audit probe: `build_real_contract_package()` rejected in production real with explicit `synthetic_real_evidence_conflict`; structural mode runs normal schema checks and returns `authoritativeEligible=False`, `realEvidenceBound=False`, `structuralValidationOnly=True`, `activationAllowed=False`.
* Normalized disposition fields; 16 marker placement mutations (package top-level/provenance/sourceVersions, bundle provenance/sourceVersions/configuration, per-case provenance/outcome/fitManifest, split/case manifest provenance/sourceVersions, known fixture source names, producer configuration, output artifact flag) all recognized identically by evidence/a10b/fit-ledger scanners and blocked in real mode even with a mock verifier returning verified; explicit false booleans/unrelated text yield zero markers; explicit `realEvidence=False` is a marker; marker-free synthetic real-labelled package rejects with unverified source identity.
* Structural mode outputs non-authoritative metadata/weights/calibration/fit-manifest/fit-ledger; emitted provenance/backing manifest/markers persist; real-mode validation of those artifacts/ledgers rejects conflict; rehashed mutated ledger remains conflict in real mode even with valid digests.
* Direct `a10b.fit_weights_on_earlier_folds` and `ml_ensemble.fit_ensemble_weights` reject fixture input in real mode; `me.run_package_pipeline`/`a10b.run_package_pipeline`/`ev.load_ensemble_package`/CLI `ensemble-fit` reject fixture package, including correctly rehashed fixture and renamed/nested JSON path; malformed real package missing split manifest and malformed JSON reject explicitly.
* Structural pipeline metadata loads with `evidenceKind=contract_fixture`, `syntheticOnly/fixtureOnly/diagnosticOnly/structuralValidationOnly=true`, `authoritativeEligible/realEvidenceBound/activationAllowed=false`; old contradictory persisted metadata (fixture markers + `evidenceKind=real`/`activationAllowed=True`) rejected by `load_ensemble_metadata` and `save_ensemble_metadata`.
* C04 fictional weekly fixture: marked fictional events raise `synthetic_real_evidence_conflict` in real mode; diagnostic mode reports non-real, `fullEvidencePass=false`, `activationAllowed=false`; fixture-marked gate cases cannot activate even if simulated metrics pass.
* Mock source verifier test confirms fixture markers override verifier verification and structural outputs remain non-real; no runtime switch clears markers or creates fake authority.

Full merged suite (all `fantasy_projections/test_*.py` modules + `fixtures/pit_revision.test_contract` + `fixtures/pit_cutoff.test_contract`):

```
cd .../subagent_work/fantasy-projections-track-goal-corrective-c02-20261223-180348
env -u FANTASY_PROJECTIONS_BASELINE_DB PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 \
  OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
  TMPDIR=/tmp/opencode/c02-tmp fantasy_projections/.venv/bin/python -m unittest \
  $(ls fantasy_projections/test_*.py | sed 's#/#.#g; s#\.py$##') \
  fantasy_projections.fixtures.pit_revision.test_contract \
  fantasy_projections.fixtures.pit_cutoff.test_contract
# Ran 1192 tests in 419.162s — FAILED (failures=1, errors=5, skipped=7)
```

Known environment limitation: 6 `test_ml_replay_runner` failures (`PermissionError` copying read-only `implementation/fixtures/a06a_portable_replay_bundle` files into temp) reproduce identically on the read-only baseline track (verified baseline `test_missing_inputs_fail_before_any_write` and `test_two_root_entrypoints_identity_and_write_boundary`); main's writable fixture copies are unaffected. These are pre-existing work-area permission issues (as documented by B05), not C02 regressions. All non-replay_runner tests pass.

Baseline DB SHA-256 before/after: `0b3f8b7a8205bc03312904da81fcfafc675606450a8d447ca5ff39330f621987` (unchanged; track data symlink read-only, no DB writes). `/tmp/opencode/c02-*` and track `__pycache__` cleaned after verification; baseline/source trees untouched.

## 5. Focused patch, handoff and limitations

Focused baseline-relative patch: `implementation/goal-corrective-c02-patch-20261223-213052.diff` (SHA-256 `8a02b332298acaac7f9604db2d2520ee465c6a17e84a446bb32d96a47562b5f3`; 13 files, source/tests only, excludes reports/artifacts/data/caches; verified `patch --dry-run -p1` applies to frozen baseline).

Consumer/integration handoff:
* Shared files touched and needing coordinator reconciliation with C01/C04/other tracks: `ml_ensemble_evidence.py` (C01 also modifies real package/source binding), `ml_ensemble_a10b.py`, `ml_ensemble_fit_ledger.py`, `ml_ensemble.py`, `test_ml_ensemble_evidence.py`, `test_ml_ensemble_fit_ledger.py`, `test_ml_ensemble_a10b.py`, `test_ml_release_gates_b05.py`. Merge hunks by function and preserve canonical `ml_evidence_kind` disposition/marker behavior; C01's published contract requires updating `build_real_contract_package()`/fixtures to `pit-ml-input-provenance-2`/`pit-ml-case-manifest-2`/feature-row fields and wiring C01 source verification into `source_verifier`; structural checks/mode remain unchanged.
* C04 must apply `ml_evidence_kind` to resolved weekly decision/forecast/final records and reject fixture markers in real mode before grading; shared C04 marked fixture and contract are under `shared/fixtures/c02/` and `shared/contract/c02-*`.
* No active candidate/winner selected; `activationAllowed=false`; released default `quarter-role-closing-6` unchanged.

Missing real evidence / blockers (unchanged, recorded separately): baseline/main DB still has zero Lock-In decisions/results/evidence, zero scorecard records, zero closing evidence/periodEvidence and zero verified schedule/identity revisions; no genuine frozen authoritative dataset/case manifest or independently supported source identity exists, so production real mode remains fail-closed (`independently_verified_source_identity_required`) with the default source verifier; no genuine earlier-fold OOF/head/comparator exports or future confirmation/holdout outcomes exist. No fixture test asserts real-fit success or activation; reviewer real runs remain required after genuine evidence exists.
