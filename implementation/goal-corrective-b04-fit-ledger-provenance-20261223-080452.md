# Goal corrective B04 — bind ensemble weights, tuning and calibration to actual available inputs

**Assignment:** B04 (post-merge audit finding Critical for validation; original A10b)
**Run stamp:** `20261223-041941`
**Report timestamp:** `20261223-080452` UTC
**Track:** `fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-b04-20261223-041941`
**Baseline:** `fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-b-20261223-041941`
**Active plan:** `plan/next-model-improvements.md`; brief `plan/corrective-followup/b04-ensemble-fit-provenance.md`
**Status:** Engineering implementation complete for this track, contract/fixture verified, full regression suite PASS; real historical evidence remains unavailable and no model/candidate was activated.

## 1. Reproduced defect

Baseline probe (`PYTHONPATH=<baseline_root> .venv/bin/python /tmp/opencode/b04-probe.py`, log copied to shared `manifest/b04-baseline-fitter-probe.log`) called the actual earlier-fold fitter with synthetic fixture cases and `evidence_kind='real'`. It returned a real-labelled weight manifest with:

```json
{
  "evidenceKind": "real",
  "fitInformationCutoff": "2026-04-20",
  "authoritative": false,
  "maxInputAvailability": "2026-04-20T23:59:59.999999+00:00",
  "maxInputAvailabilitySource": "derived_conservative_bound_from_fit_cutoff",
  "maxInputAvailabilityEvidenceQuality": "derived_conservative_bound",
  "inputs": []
}
```

The fitter derived availability from the maximum training target date, ignored caller-supplied `ensembleFitInputs`, produced no consumed-input ledger and allowed real-mode fitting without authoritative input provenance/observed outcome availability. Static review also confirmed `_validate_artifact_manifest_against_eval` did not require authoritative fit metadata and the outer pipeline accepted caller-constructed fit inputs without binding them to consumed rows.

## 2. Implementation

### New module: `fantasy_projections/ml_ensemble_fit_ledger.py`

Contract version `a10b-fit-consumed-input-ledger-1`, contract `a10b-fit-input-ledger-contract-1`, artifact binding `a10b-fit-artifact-binding-1`.

- **Producer API**
  - `build_fit_consumed_input_ledger(...)` builds the full consumed-input ledger from B03-shaped validated earlier-fold cases: canonical case/outcome/origin/fold identity and case weights; B03 input provenance identity/digest + canonical authority recomputation; origin-universe eligibility (`forecastOpportunity`, `authoritativeActivationEligible`, diagnostic/retrospective exclusion); actual observed verified outcome revision identity and timestamp; component versions/roles/source versions/fit manifest hashes/fit cutoffs/input availability/`componentArtifactSha256`; exact case/fold/weight/outcome membership digest; missing identity/availability lists; evaluation boundary/outcome-disjointness; historical recomputation timestamp separated from availability.
  - `attach_fit_ledger_dependencies(...)` attaches expanding lambda tuning dependencies (per validation fold 2–4: training folds, scale source cases/outcomes/digests, positive scale, validation targets, no validation-fold target in scale inputs) and calibration/threshold provenance dependencies.
  - `attach_artifact_binding(...)`, `build_artifact_binding_payload(...)` bind weights, selected lambda/multipliers/scale/selection hash or thresholds/calibration mode/provenance/weight-ledger dependency to the ledger via role payload digest.
  - Deterministic hashes: `consumedInputDigest` (inputs/membership/tuning/calibration dependencies; excludes recomputation time and bindings), `ledgerSha256` (complete ledger including timestamps and bindings), exact membership digest, component artifact digest.
  - `manifest_inputs_from_ledger(...)`, `manifest_extra_fields(...)` produce manifest inputs and `fitLedger*` fields.
  - Typed blocker `FitLedgerError(code, message, details)`.

- **Consumer validation API**
  - `validate_fit_consumed_input_ledger(...)` recomputes digests/membership; validates case canonical identity, provenance digest/authority, universe eligibility, observed verified outcome revision identity/timestamp, component artifact hash/fit manifest/cutoff/availability, availability completeness, exact `maxInputAvailability`, derived-bound rejection, historical recomputation not preceding observations, evaluation outcome disjointness, lambda per-fold scale/membership/disjointness, calibration threshold provenance/cutoff/disjointness.
  - `validate_fit_artifact_ledger(...)` validates embedded ledger, artifact top-level fields, manifest extra fields/training outcome IDs/cutoff/max availability/authority, role binding payload digest, role-specific tuning/calibration dependencies, evaluation cohort disjointness and (when supplied) exact package cohort case/provenance/outcome/component recomputation.
  - Legacy synthetic artifacts without a ledger remain explicitly diagnostic-only; real/authoritative artifacts require an embedded authoritative ledger (`missing_fit_input_ledger`/`non_authoritative_fit_ledger`).

### Changed: `fantasy_projections/ml_ensemble_a10b.py`

- `fit_weights_on_earlier_folds`:
  - rejects synthetic/relabelled fixtures in real mode with explicit `synthetic_real_evidence_conflict`;
  - builds the consumed-input ledger from used earlier-fold cases before optimization; blocks real fitting with explicit missing identity/availability or non-authoritative blocker before producing any weight artifact;
  - real evidence requires a B03 corrected dataset/split or canonical case manifest; split/case manifest hashes are recorded in ledger `roleMetadata.caseManifestBindings`;
  - derives the final fit lambda scale from all folds 1–4 training inputs and each validation fold's expanding scale only from that fold's earlier training folds (folds `< k`), passing `lambda_scale_by_fold` to `_select_lambda_by_earlier_folds`; records per-fold scale case/outcome digests and checks no validation-fold targets enter scale inputs;
  - sets fit information cutoff from actual observed max input availability (bounded below only to include target dates), enforces strict `< earliest evaluation origin` for actual availability and cutoff; never backdates observations;
  - builds a manifest from ledger inputs/actual max availability with `fitLedger*` extra fields; synthetic/legacy diagnostic manifests are non-authoritative and keep an explicit derived-bound label only when availability is incomplete; real manifests require authoritative provenance;
  - binds final weights/lambda/selection/membership to the ledger and embeds `fitLedger`, hashes, authority/diagnostic/synthetic flags, selected counts, and availability/identity fields.
- `build_calibration_artifact`:
  - requires consumed cases, builds a threshold-grid ledger with the same restrictions, binds thresholds/provenance/calibration identity and weight-fit ledger dependency, validates frozen threshold provenance (before block start, never evaluation outcomes, source outcome overlap rejected), blocks real calibration with missing/non-authoritative inputs, and embeds ledger/hashes/authority flags in the calibration manifest/artifact.
- `run_package_pipeline`:
  - catches ledger blockers and converts them to `EnsembleEvidenceError` before artifacts/metadata output;
  - passes real authority requirement through weight self-validation, validates weights ledger exact membership/package recomputation, validates calibration ledger/binding/weight dependency, and keeps all gate/default/activation behavior unchanged (`activationAllowed=false` for synthetic/diagnostic runs).

### Changed: `fantasy_projections/ml_ensemble_evidence.py`

- Propagates `inputProvenance`, `caseUniverse`, `pointInTime`, normalized outcome revision evidence (`revisionId`, `observedAvailableAt`, `observations`, `dateOnly`, `evidenceQuality`, authority flags) and component fit manifest/hash/cutoff/availability/summary fields into validated cohort cases while preserving existing canonical join/identity validation (cross-component provenance/universe disagreement rejected).
- Synthetic fixture builder now includes synthetic contract provenance, origin-universe fields and observed outcome revision timestamps; box-minute cycling supports larger draw counts while preserving default 4-draw values.
- Real evidence rejects synthetic/fixture relabel markers with `synthetic_real_evidence_conflict` (message includes `synthetic/fixture stub` for existing callers).
- Weight and calibration artifact validation enforce embedded ledger binding (for package artifacts and standalone `validate_ensemble_weight_artifact`), with exact package-cohort membership/provenance/outcome/component recomputation when package context is available.
- Existing non-authoritative/placeholder/stale/version/representation validation semantics are preserved; legacy non-real packages without a ledger remain accepted only as diagnostic fixtures.

### Changed: `fantasy_projections/ml_ensemble.py` (focused B05 reconciliation patch)

- `_select_lambda_by_earlier_folds` accepts optional `lambda_scale_by_fold`. When supplied, each validation fold's candidate lambda uses only that fold's earlier-training-fold scale; a missing per-fold scale raises instead of silently falling back to a global/validation-informed scale. Default behavior when omitted is unchanged for legacy callers.
- Focused diff: `implementation/goal-corrective-b04-ml_ensemble-focused-20261223-080452.diff` (also included in full patch). No gate policy/threshold/activation code was changed; B05 owns those decisions.

### Tests

- New `test_ml_ensemble_fit_ledger.py` (10 tests) covers all acceptance fixtures:
  - prior real-labelled synthetic fitter probe now raises explicit `synthetic_real_evidence_conflict`; valid real-shaped ledger succeeds authoritative;
  - date-only/tampered-authoritative provenance and missing provenance block real fitting; diagnostic ledger has `maxInputAvailability=None`/derived bound labelled non-authoritative and cannot be flipped to authoritative (tamper rejected);
  - earlier-dated fold outcomes with `finalObservedAt`/`correctionObservedAt` after earliest evaluation origin rejected; equality at origin rejected;
  - wrong case ID, mutated ledger hash, mutated component artifact hash, mutated weights, mutated calibration thresholds, mutated post-fit package case outcome all fail;
  - synthetic relabel fails both fitter and pipeline; full real-mode pipeline refusal without authoritative provenance/outcomes and direct real calibrator refusal; no output metadata written;
  - correctly dated authoritative ledger with disjoint outcomes succeeds: strict cutoff/availability before origin, separate historical recomputation time, per-fold expanding scale only from earlier folds, no validation-fold targets in scale inputs, weight/calibration consumer validation and package validation pass, deterministic repeated `ledgerSha256`;
  - per-fold lambda scale test with different fold CRPS verifies fold 2/3/4 scales differ appropriately and row lambdas use each fold's own scale;
  - valid synthetic sample still runs exact CRPS optimization, reports objective/weights/metrics, remains synthetic/diagnostic/non-activated; legacy synthetic missing-provenance sample runs labelled diagnostic-only with derived bound non-authoritative.
- Updated `test_ml_ensemble_evidence.py` relabel fixture to expect `synthetic_real_evidence_conflict`, then clear synthetic markers/provenance to retain the `non_authoritative_fit` regression coverage.

## 3. Fixtures, contract and shared handoff

Shared dir: `fantasy_projections/subagent_work/fantasy-projections-goal-corrective-b-shared-20261223-041941`

- `contract/b04-fit-ledger-contract.json` SHA-256 `dacec69bce583d47fc11e1adfdf1568d725ef54a2232e290ff740794b5e788a2`
- `contract/b04-fit-ledger-contract.md` SHA-256 `cc5e6e693e43fe42ed1be0cd00b75a03b6eb7845ea66a9c63eafded9f9326d8f`
- `fixtures/b04/b04-fit-ledger-contract-fixture.json` SHA-256 `80094fa568c25409dbfd3acb1f7a35b99236e5c7c1bc9cfa34eb7bcde1da1500`
  - deterministic contract fixture (synthetic contract data only, no raw draws): full real-shaped weights/calibration artifacts with embedded ledgers + evaluation case summaries + 9 documented negative mutation cases.
  - frozen deterministic hashes:
    - weights `ledgerSha256`: `a549dec5f1217db0e7cb2ee4012446b2a0e7906d5028f7e9886450667858e9cb`
    - weights `consumedInputDigest`: `043a4312fd6982d5482ef79aaba189c5ea7b29963fef5c5366188fb798805c8f`
    - calibration `ledgerSha256`: `9b4a19a51119df208da096d11494a0434763cef9f3792a84ac6caf4f0eeadef5`
    - calibration `consumedInputDigest`: `a0f63e1da9330e8ac73d52b18941d63265a26ea0a154deeb1821d4159fc27a1d`
    - weights case membership: `e696412a5141e7b4874674fb0fde1e73c7cc670c4042c6afa99733f45d064cd8`
    - calibration case membership: `e696412a5141e7b4874674fb0fde1e73c7cc670c4042c6afa99733f45d064cd8`
    - weights artifact JSON hash: `7594e920f7a230cfca6082ceb104dc938e79f46896b8c009e56091b768c374cc`
- `fixtures/b04/b04-real-mode-refusal-probe.json` SHA-256 `709d92d03a5a79cb9b3bc6208bebdfeb67ee9d339f59ffe565c5e81c711e63f3`
  - baseline defect probe observed manifest + post-fix explicit blocker codes + CLI refusal logs + current-main DB probe (no authoritative dataset).
- `manifest/b04-fit-ledger-manifest.json` (published alongside this report) contains schema/API, changed-file/hash inventory, fixture hashes, commands, test results, B03/B05 seams and cleanup/DB integrity record.

## 4. Verification commands and results

All Python commands use pinned `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python` with `OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2` and `PYTHONPATH=<track_root>` where needed.

Targeted suite:

```text
python -m unittest fantasy_projections.test_ml_ensemble_fit_ledger fantasy_projections.test_ml_ensemble_evidence fantasy_projections.test_ml_ensemble_a10b fantasy_projections.test_ml_ensemble
```

Result: `66 tests ... OK` (earlier combined targeted run; full suite includes these modules). Focused B04 suite alone: `10 tests ... OK`.

Full suite in track (required):

```text
python -m unittest $(ls fantasy_projections/test_*.py | sed 's#/#.#g; s#\.py$##')
```

Result: `Ran 1075 tests in 280.028s — OK (skipped=7)`, exit 0 (log: shared `manifest/b04-full-suite-20261223-080452.log`, SHA-256 `a68585e571c784f6772dbdcc554d37ff7e19a58f6619a029b5b38236e03ab184`). Targeted ensemble suite log: shared `manifest/b04-targeted-tests-20261223-080452.log` (`Ran 66 tests in 10.341s — OK`, SHA-256 `0b62fc9757825a1593b99ef5f85d9eb1c56eee889ffeb2e00204ebff730eb762`). `py_compile` of all changed modules exited 0 (`manifest/b04-py-compile-20261223-080452.log`).

An initial full-suite attempt failed 1 failure/5 errors only in `test_ml_replay_runner` because this isolated track inherited read-only mode 555 on the copied `implementation/` fixture/script tree used by temporary `shutil.copytree` roots; `chmod u+w` on the isolated track's own `implementation/` tree resolved the fixture-copy permissions, `test_ml_replay_runner` then passed 11/11, and the full-suite rerun above passed 1075/1075 (7 skips). Failure log retained for transparency as shared `manifest/b04-full-suite-permission-failure-20261223-080452.log`.

CLI real-mode refusal checks (from track root, captured logs):

```text
python -m fantasy_projections ml ensemble-fit --input /tmp/opencode/b04-real-relabel-package.json --evidence-kind real --bootstrap-replicates 5
# exit 1; {"error": "synthetic_real_evidence_conflict: ... synthetic/fixture stub evidence cannot be relabeled as real evidence ...", "code": "synthetic_real_evidence_conflict"}; output directory not created

python -m fantasy_projections ml ensemble-fit --input /tmp/opencode/b04-missing-authoritative-provenance-package.json --evidence-kind real --bootstrap-replicates 5
# exit 1; {"error": "missing_input_availability: real evidence fitting blocked: consumed earlier-fold inputs lack exact observed identity/availability ...", "code": "missing_input_availability"}; output directory not created
```

Prior baseline probe reproduction log saved to shared `manifest/b04-baseline-fitter-probe.log`.

Current-main database probe (temporary copy `/tmp/opencode/b04-main.sqlite3`, baseline DB SHA-256 `f98529d907c76bb13e90ce779d888662f7f18790eb7927477d831fdbcaeefff7` unchanged before/after; copy later deleted): `schedule_revisions=0`, `feature_revisions=0`, `opportunity_features=0`, `player_advanced_features=0`, `team_advanced_features=0`, `closing_evidence=0`, `closing_evidence_revisions=0`, `team_game_revisions=0`, `final_game_coverage=0`, `final_player_coverage=0`, `lock_in_decisions=0`, `scorecard_records=0`. Current main has no authoritative origin-known dataset; full real-mode fitting/calibration therefore refuses before weights/calibrator output.

## 5. Regression/consumer checks and integration seams

- **B03a/B03b seam:** Ledger consumes validated earlier-fold cases carrying B03 canonical `inputProvenance`, `caseUniverse`, observed outcome revision evidence and component fit evidence. Provisional integration probe against the concurrent B03a track's `build_real_contract_package` output (read-only, stale preconfigured synthetic `weights`/`calibration` removed because real artifacts now require a ledger) completed with authoritative weights/calibration ledgers, both `splitManifest` and `caseManifest` hashes recorded, and `activationAllowed=false`. Both B03a and B04 edit `ml_ensemble_evidence.py`; merge B03a canonical provenance/manifest validation first, then B04 propagation/relabel/ledger validation hunks. B03a's real split/case manifest validation + B04 ledger validation are complementary and both required for real evidence.
- **B05 seam:** B05 owns final split/block gate policy and activation rules. Apply the focused `ml_ensemble.py` patch (`implementation/goal-corrective-b04-ml_ensemble-focused-20261223-080452.diff`) to reconcile the optional `lambda_scale_by_fold` parameter; preserve B05 gate changes. B04 leaves `activationAllowed`, gate thresholds/minima/bootstrap/seed/default model/scoring/constraints unchanged.
- **Older artifacts:** legacy synthetic fixture packages/artifacts without ledgers remain diagnostic-only for non-real paths; real/authoritative artifacts without an embedded ledger fail `missing_fit_input_ledger`; placeholder/legacy/stale fit manifests continue to fail existing validation.
- **Real vs synthetic coverage:** All new fixtures are contract-shaped synthetic values, even where marked real-mode to exercise authoritative validation paths. No real historical OOF/component dataset or future outcomes exist; no performance/activation claim is made.

## 6. Handoff/patch application

Changed files in track:
- `fantasy_projections/ml_ensemble_fit_ledger.py` (new)
- `fantasy_projections/ml_ensemble_a10b.py`
- `fantasy_projections/ml_ensemble_evidence.py`
- `fantasy_projections/ml_ensemble.py` (focused B05 patch)
- `fantasy_projections/test_ml_ensemble_fit_ledger.py` (new)
- `fantasy_projections/test_ml_ensemble_evidence.py`

Full patch: `implementation/goal-corrective-b04-patch-20261223-080452.diff` (apply from baseline root with `patch -p1 < ...`; reconcile shared hunks with B03a/B05 as noted). Focused B05 seam patch: `implementation/goal-corrective-b04-ml_ensemble-focused-20261223-080452.diff`.

No migrations/schema/DB changes; no main/plan/shared-existing edits; no activation; defaults/scoring/constraints preserved. Temporary DB copy/probe artifacts cleaned from `/tmp/opencode/b04-*` after verification.

## 7. Remaining blockers

- No genuine authoritative frozen corrected dataset/case manifest/OOF folds 1–4/component packages or future confirmation/holdout outcomes exist on main; real `ml ensemble-fit` remains blocked by missing authoritative inputs/provenance (verified above), not by an implementation shortcut.
- Integration coordinator must merge B04 with actual B03a/b case/manifest interfaces and update B03a contract fixture/package helper so real packages no longer carry stale unledgered synthetic weights/calibration artifacts; B05 must reconcile the focused `ml_ensemble.py` patch with final gate policy.
- No real predictive comparison/activation is claimed.
