# Goal-corrective C23b — Verified earlier OOF residual/dependence evidence

- **Assignment:** C23b (second post-merge corrective goal), run stamp
  `20261223-180348`; handoff UTC `2026-12-24T09:11:32Z`
  (`20261224-091132`).
- **Track (only writable workspace):**
  `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-c23b-20261223-180348`.
- **Baseline (READ-ONLY):**
  `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-c-20261223-180348`;
  baseline DB SHA-256
  `0b3f8b7a8205bc03312904da81fcfafc675606450a8d447ca5ff39330f621987`
  (unchanged; `MANIFEST.sha256`
  `0d295938a104956e41ee19c0c7dc0aa06992875be6cfeb6d9cd0e7118bc28f05`,
  306/306 files OK); `BASELINE.json`
  `879c156bfafc122edc8ee0c9784ab0034d8c2c4bebced3009f99bb2388193522`;
  plan SHA-256
  `4be4d68565b7d3b95990f45347c1b4dd916f9d2cb600454d2fe325997d0c9ac8`.
- **Pinned Python:** `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python`
  (3.14.10); threads `OMP/OPENBLAS/MKL/NUMEXPR=2`; external cache
  `/tmp/opencode/c23b-pycache`.
- **Status:** implementation, focused tests, composed-head export/verify,
  normal CLI diagnostic mode, shared C23a cutoff/evidence contract, shared
  synthetic fixture/manifest, and focused patch complete. **No genuine real
  earlier OOF prediction package or verified earlier outcome revision coverage
  exists on main**, so real dependence arms remain unavailable/inactive or on
  the existing independent-reference fallback; no candidate was activated,
  no default forecast/scoring/exposure/representation/artifact membership/
  cutoff behavior changed, and no fixture authority was granted.

## 1. Scope and reproduction

C23b owns `build_earlier_oof_residual_rows`, the C23b dependence residual
evidence fit/ledger/manifest consumers in `ml_components_a09d.py`, the shared
dependence estimator strictness in `ml_components.py`, downstream ensemble
ledger validation in `ml_ensemble_evidence.py`, and C23a/C23b shared
cutoff/evidence contract coordination (canonical leaf
`ml_composer_evidence.py`, owned by C23a).

### 1.1 Baseline reproduction (before)

Exact audit probe: `ml_counts_oof.build_synthetic_fold_fixture(players_per_date=1)`,
one earlier fold-1 prediction with finite `[1,2]` channel arrays and
`[20,30]` minutes, outcome known-time keys and `minutesTarget` removed, current
fold 2 earliest origin `2025-12-20T12:00:00+00:00`:

```
rows = 1
row.revisionKnownFrom = None
identity.allRowsStrictlyEarlierThanCurrentOrigin = True
identity.maxKnownTimestampUsed = None
identity.rowCount = 1
```

The baseline trusted self-asserted `outOfFold`/fold and target-date fallback,
so a missing observation timestamp produced a real-shaped residual row and an
authoritative strict-earlier claim.

### 1.2 After fix (same probe, track code)

```
rows = []
identity.allRowsStrictlyEarlierThanCurrentOrigin = False
identity.authoritative = False
identity.strictEarlierClaimAllowed = False
identity.authoritativeStrictEarlierClaim = False
identity.rowCount = 0
identity.diagnosticRows = [{
  "recordType": "a09d_diagnostic_oof_residual_row",
  "authoritative": False, "diagnosticOnly": True, "notRealEvidence": True,
  "strictlyEarlierThanCurrentFoldOrigin": False, "strictEarlierClaim": False,
  "excludedFromFit": True,
  "unavailableReason": "missing_actual_observation_timestamp", ...}]
```

Bound-prediction + missing-timestamp also yields zero real rows, zero
strict/authoritative claims, one explicit non-authoritative diagnostic row,
and `excludedCounts` includes `missing_actual_observation_timestamp`. Missing
or date-only observation timestamps never enter the estimator either
(`missingTimestampRows` counted; no target-date fallback).

## 2. Changed files, functions, schema/API

All own-slice changes are in the focused patch
`implementation/goal-corrective-c23b-patch-20261224-091132.diff`
(264,051 bytes, 5,145 lines, SHA-256
`3743bb54849e256619ed75c82ed67c5e470fce548c9db01ddc53c96b19f6251f`);
verified `patch -p1 --forward` clean on a fresh baseline-file copy with all 7
patched files byte-identical to track.

| File | SHA-256 | Changes |
| --- | --- | --- |
| `fantasy_projections/ml_components_a09d.py` | `a0e70f5257554d29a8d318fc05e3ba1aecbdb9f2a68b73ebc70facf417c63697` | New C23b prediction package/binding validator, verified residual row builder, ledger validator, effective block cutoff helper, composition/export/verify wiring, CLI blocker probe, version bump, C23a shared module optional import. |
| `fantasy_projections/ml_components.py` | `ac9a7c3773d0ec41c9dca6d11b37ad4b95109d5115171c826736092ae8c79af2` | `estimate_oof_residual_correlation` strict exact timestamps, authoritative-mode row filtering, residual-rate finite validation/clamping, metadata (`maxInputAvailability`, `missingTimestampRows`, `unauthorizedRows`, `clampedResidualValues`, fixture/evidence fields), candidate `dependence_require_authoritative` propagation. |
| `fantasy_projections/ml_ensemble_evidence.py` | `2dd68be16fa865164f9595482bf7ed125c057768043ff582972ad51e3d69dd73` | Fail-closed scanning/validation of supplied dependence/residual ledgers in package, component bundles and per-case predictions; ignores unrelated fit/consumed-input ledgers. |
| `fantasy_projections/test_ml_residual_evidence_c23b.py` | `3d5466752ca564391af04cae84d518c85094b723f5526f76ab1a9ba8fdf96d6e` | 15 focused tests (14 selection/estimator/validator + 1 composed export/CLI/downstream integration). |
| `fantasy_projections/fixtures/a09d/contract.json` | `91fcca7ec1a617ec2710c46060b376c970210b3d7a13bbdd74502aa51ec6a88d` | Version alignment (`composer-2`/`export-2`/`arm-manifest-2`/`verify-2`) and residual evidence contract metadata. |
| `fantasy_projections/fixtures/a09d/README.md` | `7c76bc96b0ff129547e3fca1ac365344146b2548efabf89acabb8cf629aec99c` | C23b diagnostic/non-authoritative note. |
| `fantasy_projections/fixtures/a09d/SHA256SUMS` | `6b6f477978ff55e0e10f171dcd897ccd3e641ca3ed73d72dde1208c5ed92d1c6` | Updated fixture checksums (`sha256sum -c` OK). |

### 2.1 Public APIs

- `build_earlier_oof_prediction_package(predictions_by_case, cases_by_id, *,
  common_case_manifest=None, common_case_manifest_sha256=None,
  evidence_kind=None, synthetic_only=None, not_real_evidence=None,
  scoring_weights=None, scoring_version=None, feature_version=None,
  model_version=A09D_CANDIDATE_VERSION, generated_at_utc=None,
  source_package_id=None)` — freezes earlier predictions into a hashed
  manifest with per-case artifact/fit identity, raw prediction digest,
  producer distribution digest, origin/target/fold/case/outcome identity,
  feature/scoring/model identity, OOF membership (`outOfFoldCaseIds` +
  `outOfFoldCaseIdsSha256`), common case manifest hash, evidence kind and
  fixture markers; returns `{"predictions", "manifest"}`.
- `build_earlier_oof_residual_rows(...)` — extended compatibly with
  `current_fit_information_cutoff`, `current_block_manifest`,
  `current_block_membership`, `scoring_weights/version`,
  `feature_version`, `model_version`, `require_authoritative`,
  `evidence_kind`, `synthetic_only`, `prediction_package_manifest`,
  `outcome_revision_store`, `case_manifest_sha256`, `league_id`, `season`.
  Returns `(rows, identity)` with backward-compatible keys plus ledger fields.
- `_effective_block_cutoff_info(block_entry)` — shared C23a/C23b effective
  cutoff = earliest resolved boundary among all selected head fit cutoffs and
  consumed `maxInputAvailability`; uses
  `mce.combine_source_cutoff_boundaries` when C23a's module is merged.
- `validate_dependence_residual_ledger(...)` — validates version/contract,
  cutoff semantics, exact row timestamps, rows hash/count, source folds,
  max input availability, selected/evaluated membership disjointness,
  fixture authority and legacy diagnostic handling; called at composed
  forecast (`run_a09d_composition`), export verification
  (`verify_a09d_export`) and downstream ensemble intake
  (`ml_ensemble_evidence.validate_ensemble_package`).
- `ml_components.estimate_oof_residual_correlation(..., require_authoritative=False)`
  — same covariance/shrinkage/PSD/ink-jitter fallback behavior; now rejects
  missing/date-only timestamps, fixture/unauthorized rows in authoritative
  mode, and clamps extreme finite residual rates.
- `probe_real_evidence_blockers` now reports `residualEvidenceAvailable=false`,
  `residualEvidenceBlockers` and requirements; `a09d-compose`/`a09d-verify`/
  `a09d-common-manifest`/`a09d-real-blockers` CLI commands remain additive and
  unchanged in default activation behavior.

### 2.2 Versions, cutoff semantics and schema

- Module/candidate `goal-corrective-a09d-composer-2`, export
  `goal-corrective-a09d-export-2`, arm manifest
  `goal-corrective-a09d-arm-manifest-2`, verify
  `goal-corrective-a09d-verify-2`; legacy export-1/arm-manifest-1 are readable
  only as diagnostic non-authoritative artifacts and rejected for
  `require_authoritative`.
- Shared contract versions: `c23-composer-earlier-evidence-1`,
  `c23-composer-evidence-cutoff-1`; residual row evidence
  `c23b-verified-oof-residual-evidence-1`; ledger
  `c23b-composed-residual-ledger-1`; prediction package
  `c23b-earlier-oof-prediction-package-1`. Verified compatible both with the
  standalone fallback and with C23a's `ml_composer_evidence.py` temporarily
  copied into the track for a test pass (removed after).
- Cutoff semantics coordinated with C23a/C10a/C21a: effective cutoff is the
  minimum selected-source boundary; availability at the exact cutoff boundary
  is included; every evaluated origin must be strictly later; date-only
  current cutoff is non-authoritative for real fits; outcome revision known
  after cutoff or at/after current origin is excluded; consumed prediction fit
  evidence must be strictly before the prediction's own origin; missing or
  date-only outcome observation timestamps never enter fit rows.
- Row schema binds: `predictionArtifactId`, `predictionPackageSha256`,
  `producerFitId`/`producerFitManifestSha256`,
  `producerArtifactManifestSha256`, `canonicalCaseManifestSha256`,
  `rawPredictionDigest`, `producerDistributionSha256`, origin/target/source
  case/outcome/revision availability/ID/hash/source/provenance,
  `laterCorrectionExcluded`/`preservesEarlierRevision`,
  `outcomeRevisionResolvedFromStore`, scoring weights/version identity,
  feature/model version, source fold/block, prediction kind
  (`saved_forecast` vs `reconstructed_earlier_fold`), fit-evidence timings,
  case input availability, max input availability, fixture/evidence flags,
  `authoritative`, strict-earlier flag, current block fit cutoff/manifest.
- Ledger identity records `rowCount`/`rowsSha256`, outcome/case membership and
  evaluated-block disjointness, source-fold/sample/reason counts, duplicate
  outcome counts, max target/known/input availability, contract/cutoff
  versions, fixture marker/evidence kind/authority, prediction package
  identity, unavailable reasons and explicit non-authoritative/non-strict
  `diagnosticRows`. Fit provenance (`dependence` and artifact identities)
  carries compact ledger sha/version/authority/fixture/max-availability.

## 3. Commands, results and verification

### 3.1 Focused + dependency tests (pinned venv)

```bash
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
PYTHONDONTWRITEBYTECODE=1 PYTHONPYCACHEPREFIX=/tmp/opencode/c23b-pycache PYTHONPATH=. \
FANTASY_PROJECTIONS_BASELINE_DB=<baseline>/data/player-projections.sqlite3 \
"$PY" -m unittest fantasy_projections.test_ml_residual_evidence_c23b \
  fantasy_projections.test_ml_components_a09d fantasy_projections.test_ml_components \
  fantasy_projections.test_ml_components_real fantasy_projections.test_ml_ensemble_evidence \
  fantasy_projections.test_ml_ensemble_a10b fantasy_projections.test_ml_release_gates_b05 \
  fantasy_projections.test_ml_ensemble_fit_ledger -q
```

Result: **Ran 129 tests in 132.659s — OK (skipped=1)**; log
`/tmp/opencode/c23b/targeted-tests.log` SHA-256
`edf17b529bc77b0ec7ff70cffdecea6bc0a41ba2375af2f498cba345b37ca2dd`
(1 skip is the pre-existing optional stale legacy real-head artifact test).
The 15 new C23b tests cover the audit missing-timestamp probe, date-only
timestamps, late correction with preserved earlier revision, missing
source/time, wrong case/target/fold identity, duplicate outcome deterministic
selection, invalid lengths/nonfinite/negative/fractional/rebound-mismatch
arrays, fixture vs real authority, package tamper/digest mismatch/fallback,
incompatible scoring/feature/model identity, cutoff/origin equality, evaluated
block membership/target/window overlap, scope/weight validation, legitimate
earlier bound structure + saved forecast, ledger tamper/fixture/diagnostic/
overlap/version rejection, estimator strictness/authority/clamp, actual
composed-head residual/arm export with exact same-source digest/mean/residual
recompute, CLI diagnostic compose/verify/blockers, and downstream ensemble
validation acceptance/rejection.

`py_compile` of all changed Python files: **OK** (`PYC_OK`); no
`__pycache__`/`.pyc` left in track.

### 3.2 Full suite

Command:

```bash
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
PYTHONDONTWRITEBYTECODE=1 PYTHONPYCACHEPREFIX=/tmp/opencode/c23b-pycache PYTHONPATH=. \
FANTASY_PROJECTIONS_BASELINE_DB=<baseline>/data/player-projections.sqlite3 \
"$PY" -m unittest $(ls fantasy_projections/test_*.py | sed 's#/#.#g; s#\.py$##') -q
```

Result: **Ran 1174 tests in 524.120s — OK (skipped=5)**; log
`/tmp/opencode/c23b/full-suite-2.log` SHA-256
`74e9c1f5033515838f726676e8c58e104a6fde03885a037473f6b0c528dff89f`
(5 pre-existing optional/legacy skips). First full-suite attempt
(`/tmp/opencode/c23b/full-suite.log`, SHA-256
`28e69f853c96d6df6319440d4d0f36db6ede065e0a1e6c0f988eacd9d5d48764`)
had 1 failure + 5 errors, all in pre-existing
`test_ml_replay_runner` tests that write into temporary copies of tracked
`implementation/fixtures/a06a_portable_replay_bundle` files: the isolated
track's read-only baseline snapshot carried `r--r--r--` permissions into the
temp copies. After `chmod -R u+w` on the isolated track `implementation/`
directory only (content hashes unchanged; no main/baseline/shared edit), the
6 affected tests passed and the full suite rerun above passed. Temporary logs
under `/tmp/opencode/c23b*` were removed after recording results/hashes.

### 3.3 Composed export, CLI diagnostic mode and same-source compare

- Synthetic matched bundle/export built in temp by the integration test;
  `a09d-compose --synthetic-fixture` and `a09d-verify` normal CLI path verified
  exit 0, `valid=true`, `syntheticOnly=true`, `authoritative=false`,
  `caseCount=48`, 2 arms, `residualLedgerVersion=c23b-composed-residual-ledger-1`,
  fold_2 residual ledger rowCount 8.
- Same-source compare independently materialized
  `independent_heads__combined` draws with `load_a09d_arm_export`; every
  exported residual row's `rawPredictionDigest` recomputed exactly from the
  source box/minutes draws, channel means matched to 1e-9, and residual rates
  recomputed from the same actual outcomes matched to 1e-9. Package manifest
  SHA, ledger SHA and arm record dependence ledger SHA matched across
  result, export manifest, arm manifest and verify report.
- Normal CLI `a09d-real-blockers` reports `residualEvidenceAvailable=false`,
  two explicit residual evidence blockers, `authoritativeClaim=false`,
  `activationAllowed=false`, `defaultForecastChanged=false`.
- Temp restored baseline DB probe (copy
  `/tmp/opencode/c23b-db-probe/player-projections.sqlite3`, deleted after):
  copy SHA-256 matched baseline before/after
  `0b3f8b7a8205bc03312904da81fcfafc675606450a8d447ca5ff39330f621987`;
  counts `appearances=42546`, `appearance_revisions=70010`, `snapshots=10`,
  `schedule_revisions=0`, `team_game_revisions=0`, `closing_evidence=0`,
  `scorecard_records=0`; store resolver resolved a real retained earlier
  appearance revision at exact `known_from` (`rev-f11f33133bbc44f2f9db2684`,
  hash `f9bda07681abf0f031ec6e8fda4a513038487432bd600307a6aea1d30d4f66ca`)
  via the read-only DB path. Baseline symlink data was never written.

### 3.4 Fixtures, manifest and shared contract

Shared files under
`fantasy_projections/subagent_work/fantasy-projections-goal-corrective-c-shared-20261223-180348/`:

| Path | SHA-256 |
| --- | --- |
| `contract/c23b-residual-evidence-contract.md` | `68cbc8c66a06e1710f4f4294d077357fb62b555995793df03408d20f6605b6eb` |
| `contract/c23b-residual-evidence-contract.json` | `99ffbe26ad0b41b0c79072e958e6fed6d61316e95d29742dabdc4aca182e565b` |
| `fixtures/c23b/README.md` | `57556114be8bda84be2e2cc99471717547f45a16a9563d22b78ec78e8400a8eb` |
| `fixtures/c23b/c23b-verified-residual-evidence-fixture.json` | `a9cf99582bb2d8557f31131f8aec72f6489706a4ecce9e3eeca619424b0280c4` |
| `manifest/c23b-residual-evidence-manifest-20261224-085214.json` | `74779ad6fb6d8969da1f2e061dc08ad4d4c953aeae73af8e282791eb44453b10` |
| `manifest/c23b-residual-evidence-manifest-20261224-085214.json.sha256` | `e8cd33837b0e111739e21a8c368278599e0c1cfb9a6a55cdeb8228c28b1ee7cb` |

`sha256sum -c c23b-residual-evidence-manifest-20261224-085214.json.sha256`
(inside `manifest/`) **OK**; all four file byte counts/hashes match the
manifest. Fixture is explicitly `synthetic_contract_only_not_real_evidence`,
`syntheticOnly=true`, `notRealEvidence=true`, `authoritative=false`.

### 3.5 Patch, baseline and cleanup

- Patch apply check in `/tmp/opencode/c23b/applycheck`: all 7 files byte-match
  track after `patch -p1 --forward`; temp removed.
- Baseline `MANIFEST.sha256` 306/306 **OK**; baseline DB SHA-256 unchanged; plan
  untouched; main/other tracks/shared existing files untouched. Track `data`
  symlink untouched.
- Shared C23a compatibility check: temporarily copied C23a
  `ml_composer_evidence.py` into track, ran 15 focused tests
  (`Ran 15 tests ... OK`), removed copy; final track has no duplicate C23a
  module file and imports it optionally only after integration.

## 4. Limitations, blockers and handoff

- **Genuine real evidence is absent on main.** There is no frozen genuine
  earlier-fold OOF prediction package for direct/forest/composed heads bound to
  a canonical case/split manifest, no genuine verified earlier outcome
  revision coverage with exact observation timestamps before block fit
  cutoffs, and no real released whole-line comparator/production candidate
  evidence. Real dependence arms remain unavailable/inactive or retain the
  defined independent-reference fallback. No real model comparison, gate pass
  or activation is claimed. Real evidence must come from reviewer-owned
  corrected-data fits/exports and verified revision-store coverage before
  dependence arms can be used authoritatively.
- **C23a integration:** shared cutoff/evidence contract and versions align with
  C23a (`ml_composer_evidence.py`, `c23-composer-evidence-cutoff-1`,
  `c23b-composed-residual-ledger-1`). Both tracks additively modify
  `ml_components_a09d.py`, `ml_components.py` and `ml_components_real.py`;
  the coordinator must reconcile by function/hunk (C23a donor selection vs
  C23b residual selection/estimator/ledger, shared import/constants) rather
  than replacing whole files. C23a's `build_a09d_fold_candidates` adds donor
  authority gating; C23b adds optional `dependence_require_authoritative` /
  `require_authoritative` propagation and residual ledger fields. Keep both
  donor and residual ledgers in result/export manifests and downstream
  validation.
- **C02/C09/C10a/C21/C24/C25 consumers:** fixture markers follow C02
  vocabulary (`ml_evidence_kind` when merged, C23a helper / conservative
  fallback otherwise), labels/scoring use C09/C10a classification fields and
  active weights, shared cutoff avoids duplicate-date/future-label leakage,
  and exact scoring/model/scope identity is checked. Keep C23b ledger
  validation when integrating with downstream ensemble/fit-ledger paths; test
  fixtures remain diagnostic only and never satisfy authoritative flags.
- **Artifact membership/exposure/representation contract preserved:** no change
  to default model/scoring, official Doubtful/Out override zeros, strict
  Lock-In, joint simulator default, retention policy, calibration selection,
  release gates or candidate activation; existing independent-reference and
  covariance/shrinkage/PSD fallbacks are preserved. All new artifacts are
  versioned `-2`; old export-1/arm-manifest-1 remain diagnostic-only on
  verification.
