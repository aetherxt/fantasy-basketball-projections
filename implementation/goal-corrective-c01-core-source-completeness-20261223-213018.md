# C01 — Require complete core source provenance for consumed features

**Assignment:** C01 (second post-merge corrective goal)  
**Track:** `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-c01-20261223-180348`  
**Frozen baseline:** `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-c-20261223-180348` (manifest 306 files; DB SHA-256 `0b3f8b7a8205bc03312904da81fcfafc675606450a8d447ca5ff39330f621987`, 106,127,360 bytes; verified unchanged after work)  
**Report timestamp (UTC):** 2026-12-23T21:30:18Z  
**Scope:** ML feature source contract, validator, canonical case feature-row digest/manifest binding, A10a/A10b consumer validation and downstream ML seams. No DB migrations/schema changes, no model statistical formula changes, no activation/winner selection, no main/plan edits.

## 1. Baseline reproduction (before)

Baseline reproduction used the audit recipe (scoring-only provenance, case features `history_played_count=20`, `hist_games_l8=8`, `context_sample_games_opponent=20`, valid origin/identity):

```
PYTHONPATH=<track> python /tmp/opencode/c01-repro.py
```

Before correction the validator returned:

```
status=authoritative_eligible
authoritative=true
authoritativeEligible=true
rejectionReasons=[]
requiredInputSources=["scoring"]
missingRequiredSources=[]
```

`build_case_input_provenance` and `make_case_input_provenance` derived required sources solely from supplied inputs, and `_case_feature_provenance_contract` checked only optional advanced/opportunity flags.

## 2. Correction implemented

### 2.1 Versioned feature -> source requirement contract (`ml_features.py`)

- Added alongside `FEATURE_SPECS`/`FEATURE_GROUPS`:
  - `SOURCE_REQUIREMENT_CONTRACT_VERSION = "pit-ml-source-requirements-1"`
  - `SOURCE_DERIVATION_VERSION = "pit-ml-source-derivations-1"`
  - `CASE_FEATURE_ROW_VERSION = "pit-ml-case-feature-row-1"`
  - `INPUT_PROVENANCE_VERSION = "pit-ml-input-provenance-2"`; `LEGACY_INPUT_PROVENANCE_VERSIONS = ("pit-ml-input-provenance-1",)`; `CASE_SOURCE_CONTRACT_VERSION = "pit-ml-case-source-completeness-1"`.
  - `FEATURE_SOURCE_REQUIREMENTS` maps all **283/283** active columns to semantic families and possible derivation paths; `FEATURE_SOURCE_FAMILIES` maps feature families to columns; `CORE_SOURCE_FAMILIES = ("league_scoring",)` is a cross-cutting certified-forecast obligation.
  - Public helpers: `feature_source_requirements()`, `source_requirement_contract()` (includes `requirementsSha256`), expanded `feature_contract_descriptor()`.
- Families/obligations: appearances history (observed slice vs verified empty-history proof; count/member identity), team identity/history, team change detection, role events, HMM prefix fit vs disabled/unavailable fallback, schedule/game state, origin identity, rest/calendar, injury report vs explicit no-report/unknown, team-game context vs explicit no-context fallback, quarter evidence, closing evidence, advanced stats and opportunity features (observed vs declared nullable fallback), and league scoring.
- Semantic derivation (`derive_case_source_requirements` / `_derive_case_source_requirements`) inspects feature values, aligned missingness, `missingnessFlags`, and origin-universe contract; it does not use the simplistic nonzero rule and does not trust submitted `requiredInputSources`. Actual selected paths are emitted per family in `featureSourceDerivations` (`sourceRequirementContractVersion`, `featureVersion`, `selectedPathsByFamily`, family detail/counts, fallback proof map, `derivationsSha256`).

### 2.2 Required/used/unavailable maps and complete provenance (`ml_features.py`)

- `build_case_input_provenance` now:
  - accepts `eligible_history_count`, `features`, `missingness`, `missingness_flags`, `case_universe`, `coverage`, `feature_source_derivations`, `scoring_version`;
  - emits explicit `requiredSourceMap`, `usedSourceMap`, `unavailableSourceMap` with canonical SHA-256 hashes and `sourceCompletenessDigest`;
  - adds explicit empty-history proof fields (`emptyHistoryProof`, `emptyHistoryVerified`, `eligibleRowCount`) for zero-history rookies, and counts/member revision hashes for aggregate `appearances`, `teamGames`, `roleEvents`, `quarterEvidence`, `closingEvidence`;
  - records explicit fallback statuses for absent/disabled optional sources, no-context team rows, no-events role events, no HMM params, unavailable schedule/identity/scoring, no injury report (`status=no_report_for_target`/`unavailable_no_report`, `archiveStatus`, `strictPointInTime`, `edition`), quarter/closing unavailable;
  - creates `quarterEvidence`/`closingEvidence` aggregate entries tied to appearance row revision IDs/availability (never inferred from later enriched rows); closing model artifact cutoff flows through `closingModelArtifactCutoff`/`fitCutoff` validation;
  - exports `scoringVersion` on scoring entry; `identityRoster`/schedule/scoring/HMM source maps carry revision identity/cutoff metadata.
- `make_case_input_provenance` accepts optional feature/missingness/universe args and emits the same versioned maps/hashes/derivations; legacy callers without features remain structural/diagnostic.
- `recompute_case_input_provenance` / `validate_case_input_provenance` independently recompute feature requirements from the case feature row/identity/universe/missingness, evaluate source availability/count/member identity/fallback proof/required-list/map/digest consistency, validate:
  - source member revision identity and aggregate formula (`appearances:aggregate:<sha>` etc.), declared component count/member hash/counts covering consumed history/context/quarter/closing/event counts;
  - empty-history proof or recorded zero-eligible appearance slice;
  - optional observed fields without source (`optional_input_silently_observed`) and missing/observed flag conflicts;
  - scoring revision identity (`scoringVersion`) against case scoring version;
  - case origin identity/provenance identity, malformed/truncated/swapped feature vectors, missingness vector consistency, stale revision/digest tampering;
  - legacy v1 input provenance and legacy case manifest remain readable as diagnostic, never authoritative.
- Missing source/incomplete obligations produce `completenessOnly` issues: with `require_authoritative=False` they remain `diagnostic_incomplete_sources` (retrospective/diagnostic readable); with `require_authoritative=True` / `allow_diagnostic=False` they reject (`rejected_incomplete_sources`/rejected status and `authoritativeEligible=false`). Contradictory/malformed/member-count/digest mismatches are hard invalid.

### 2.3 Canonical feature row digest and manifest/split binding (`ml_features.py`, `ml_replay.py`, `ml_ensemble_evidence.py`)

- `case_feature_row_payload`, `canonical_case_feature_row_digest`, `case_feature_row_record` define a versioned canonical row digest over case identity, feature column ordering/hash, exact feature values (JSON `null` preserved distinct from numeric `0.0`), missingness vector, missingness flags, selected source derivations, provenance/source-completeness evidence identities, caseUniverse hash and contract versions.
- `build_canonical_case_manifest` (`CASE_MANIFEST_VERSION = "pit-ml-case-manifest-2"`) persists per-row `featureRow`, `featureRowDigest`, `featureRowStatus`, `sourceRequirementContractVersion`, `caseFeatureRowContractVersion`; rows without features are explicitly `missing_case_features` (diagnostic; rejected by real A10a/A10b).
- `build_corrected_split_manifest` adds `inputProvenanceVersion`, `sourceRequirementContractVersion`, `sourceRequirementContractSha256`, `caseFeatureRowContractVersion`; every membership entry carries `caseFeatureRowDigest` and `caseFeatureRowContractVersion` (exact split membership binding while keeping `pit-ml-split-manifest-3`; old manifests lacking versioned fields are stale for real packages).
- A10a (`ml_ensemble_evidence.py`):
  - real split manifest requires current input/source/case-feature-row contract versions and membership `caseFeatureRowDigest`;
  - real case manifest requires v2, every row frozen `featureRow`/`featureRowDigest` complete and matching canonical recomputation, and validates provenance with the actual case feature row/universe;
  - real component binding verifies exported features/missingness/flags/columns/vector length against frozen row; when exported features are omitted it retrieves the frozen `featureRow` (never silently disables checks); exported tampering, truncated vectors, swapped column order, stale/legacy manifests, rehashed altered rows without matching split binding, missing sources or removed appearance members are rejected before fit;
  - validated cohort cases expose `features`, `missingness`, `missingnessFlags`, `featureRowDigest`, `sourceCompletenessDigest`, `sourceRequirementContractVersion`, `authoritativeEligible=true`; A10b pipeline rejects contradictory packages before fitting.
- Downstream consumption: `ml_replay._classify_case_input` passes the case/feature row (existing seam now enforces C01); `ml_forest_oof._select_training_cases` passes `case=case`; `ml_counts_oof` training-row selection and prediction-evidence validation pass `case=case`; `ml_components_real.export_real_predictions_artifacts` records case source-contract metadata and authoritative eligibility when provenance is present. Synthetic fixture builders in `ml_counts_oof`, `test_ml_direct_oof`, `test_ml_forest_oof`, `test_ml_shooting_oof`, `test_ml_minutes_oof` were regenerated to emit structural source-complete provenance for their existing synthetic feature rows.

## 3. Changed files / schema / APIs

No database migrations or DB writes. Changed package files (see patch for exact diff and hashes):

- `fantasy_projections/ml_features.py` — requirement contract, semantic derivations, source maps/hashes, complete provenance producer, independent validator, canonical feature row digest/record.
- `fantasy_projections/ml_replay.py` — case manifest v2 feature rows/digests/version fields; split manifest additive version fields and membership `caseFeatureRowDigest`; producer provenance validation passes case/identity.
- `fantasy_projections/ml_ensemble_evidence.py` — strict A10a real split/case/package feature-row/source-contract binding; frozen-row retrieval when exported features omitted; cohort metadata propagation.
- `fantasy_projections/ml_forest_oof.py` — earlier-fold training selector validates provenance with the actual case feature row.
- `fantasy_projections/ml_counts_oof.py` — training-row and prediction-evidence validation with case feature row; synthetic fixture provenance regenerated to C01 structural contract.
- `fantasy_projections/ml_minutes_oof.py` — synthetic fixture provenance regenerated to C01 structural contract.
- `fantasy_projections/ml_components_real.py` — component export rows record input provenance/source contract/feature-row digests and `caseAuthority`/`authoritativeEligible` when provenance is present.
- Tests updated/generated: `test_ml_ensemble_evidence.py`, `test_ml_ensemble_fit_ledger.py`, `test_ml_direct_oof.py`, `test_ml_forest_oof.py`, `test_ml_shooting_oof.py`, `test_ml_counts_oof.py`, `test_origin_feature_audit.py`, new `test_ml_core_source_completeness.py`.
- Contract fixtures regenerated for the versioned schema: `fixtures/a09c/synthetic_fold_contract.json` + `SHA256SUMS`; `fixtures/goal_corrective_b03b/origin_universe_fixture.json` expected hashes; `fixtures/pit_revision/contract.json` input provenance version + `SHA256SUMS`. (C07/final integration should accept/regenerate active fixture checksums per its ownership.)

## 4. Shared contract/fixture handoff

Published unique C01 shared artifacts (synthetic/structural only; never real evidence):

- Contract: `shared/contract/c01-core-source-completeness-contract.json` — SHA-256 `0d68dd6f8caca0e123d3e70556cc0ed958112f4564cc908e56713018067d6c64`
- Fixture: `shared/fixtures/c01/source-complete-contract-fixture.json` — SHA-256 `559f25998d619d2002b7af0738fa0e1c37a4b330a4e0fb9b52933e5601837b74`
- Manifest: `shared/manifest/c01-core-source-completeness-manifest-20261223-212641.json` (+ `.sha256`)

Consumer notes (detail in shared contract):
- **C02:** coordinate `pit-ml-input-provenance-2`, `pit-ml-case-manifest-2`, `pit-ml-source-requirements-1`, `pit-ml-case-feature-row-1`; fixture/real evidence classification remains separate; shared C01 fixture is synthetic structural only and cannot claim real authority.
- **C08:** injury family uses `injuries` source; observed report requires dated revision/availability/quality/reportedStatus; absent/unknown uses explicit fallback statuses (`no_report_for_target`/`unavailable_no_report`) with strict/archive/edition metadata; no latest-only authority.
- **C17:** `roleEvents` aggregate event count/member revision identity plus origin-known event availability; no-events explicit `no_events_known_at_origin`.
- **C18:** `quarterEvidence`/`closingEvidence` aggregates tied to appearance revision IDs/availability; explicit unavailable fallback statuses; closing model artifact cutoff via `closingModelArtifactCutoff` strictly before origin.
- **C24:** `schedule`/`identityRoster`/`scoring` origin revision identities; scoring carries `scoringVersion` matching case; core sources required for certified forecast opportunities; static alternate weights without dated origin snapshot remain diagnostic non-authoritative.

## 5. Verification commands and results

All commands were run from the track root with the pinned venv `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python` and `PYTHONPATH="$PWD" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2`.

- `python -m py_compile` on all changed Python modules/tests: **OK** (`PY_COMPILE_OK`).
- Focused C01 regression suite:
  `python -m unittest fantasy_projections.test_ml_core_source_completeness -v` → **Ran 20 tests in 6.852s, OK**.
- Targeted affected modules after final fixes:
  - `python -m unittest fantasy_projections.test_origin_feature_audit -v` → **Ran 14 tests in 0.251s, OK**.
  - `python -m unittest fantasy_projections.test_ml_replay_runner -v` → **Ran 11 tests in 5.069s, OK** (track `implementation/fixtures/a06a_portable_replay*` copied from read-only baseline needed `chmod u+w` for temporary-bundle write tests; environment-only, patch excludes implementation/).
- Full merged suite:
  `MODULES=$(ls fantasy_projections/test_*.py | sed 's#/#.#g; s#\.py$##' | tr '\n' ' '); python -m unittest $MODULES`
  → **Ran 1179 tests in 546.543s — OK (skipped=7), exit 0** (`log /tmp/opencode/c01-full-suite.log`; first post-restart run identified C01 consistency in test_origin_feature_audit and read-only copied `a06a` fixture permissions in test_ml_replay_runner — both fixed in track; final run above is clean).
- Baseline DB verification:
  `sha256sum <baseline>/data/player-projections.sqlite3` = `0b3f8b7a8205bc03312904da81fcfafc675606450a8d447ca5ff39330f621987` (unchanged); `sha256sum -c MANIFEST.sha256` in baseline = exit 0 (306/306 files OK).

**Final full-suite result:** **OK — 1179 tests, 546.543s, 7 skipped, 0 failures/errors (exit 0)**. Focused C01 suite: 20/20 OK; targeted affected modules origin feature audit 14/14 OK and replay runner 11/11 OK; py_compile final OK.

**Focused patch:** `implementation/goal-corrective-c01-patch-20261224-024825.diff` — SHA-256 `b553046470eb6660d48f44258664809d9657bc0383b39127d87cd4b2400569f1`; 20 changed/new files, restricted to `fantasy_projections/` (excludes implementation reports/artifacts, data, caches).

**Changed file SHA-256 (track absolute files):**

```
f18460a368572cac95edf4ae5db8364cefc04cc34cdfb700e99dbd497157066d  fantasy_projections/ml_features.py
694059f4f03733f4af1b2c6f8eafabb00e4616d466289dd0ea49fd43ccbe70b5  fantasy_projections/ml_replay.py
9337fe681b8164dca7634fb321ed61567741a0ee7f0abe49e738d145e3ca8716  fantasy_projections/ml_ensemble_evidence.py
15563a24ba7e015e34d06788fed927eed650096fa16078fc85902b6cb480201d  fantasy_projections/ml_forest_oof.py
abfee0b3d0743fb967136fa2fe51ce9bd4ae1a25d2059b544b238a77914e0859  fantasy_projections/ml_counts_oof.py
459a7ea1e72fd5752b7b34a8abdcee0bc47cbc8988fd08cc2b1eaeb728d2604a  fantasy_projections/ml_minutes_oof.py
cf51b2381f85bcf27b038e8e1b9cc416046168d0997e1548d16ca6372e003e89  fantasy_projections/ml_components_real.py
96992dbae0ba86a21738a20d093483f791f6450eb8b381aec7a146597cf9ced7  fantasy_projections/test_ml_core_source_completeness.py
414660cd5a4e7a18d558ad78bc87c2eb4698808b7ea83dbf1cd7de2984de2c55  fantasy_projections/test_ml_ensemble_evidence.py
7111a0a4fcb38ce398afd441fdf621dbdab4e46bf07778bbefe004b878794713  fantasy_projections/test_ml_ensemble_fit_ledger.py
69b8b982bac8a51b7df1778d2bd180d2375526b56bbae7ce415ef33b610ea465  fantasy_projections/test_ml_direct_oof.py
9bee9cb903b0b39114ea94cfa5d62d4d639c5a1875ecd2f70a53b27495ec4fc5  fantasy_projections/test_ml_forest_oof.py
df3b9d265e5fbfccae446cf47e296e7e1b558e1aeb81b311aa6458a90574df91  fantasy_projections/test_ml_shooting_oof.py
7e11dc213f8951100e6c233815961aa3306a51949f4b616041beed98898433ea  fantasy_projections/test_ml_counts_oof.py
b39ac97a3d14f131ebb1cc50c5973e8fc6f22ae4f2b2c937e244862b848c580c  fantasy_projections/test_origin_feature_audit.py
2fc00091f78619dd2ab9def0b6fc90a387014982ee690c60e7e491f0fef5feaf  fantasy_projections/fixtures/a09c/synthetic_fold_contract.json
1c61ae1f07162b71314cddb9a3fc7132b6d8ed7beeba847e216f3b06259fdebc  fantasy_projections/fixtures/a09c/SHA256SUMS
f9527fe45759d20f299c040736342c46c26da4d03972d1b8e5f8931dd130e57e  fantasy_projections/fixtures/goal_corrective_b03b/origin_universe_fixture.json
d5094d949340621e165ba4df99cf3178272389a220be4d54a276fc69d310ec68  fantasy_projections/fixtures/pit_revision/contract.json
5d0cc6e8b9cc6d75eb37890a3a2dc2d101d2ef0aca7841a5680d2bd9088a1a2c  fantasy_projections/fixtures/pit_revision/SHA256SUMS
```

The patch file's SHA-256 (`b5530464…`) was verified equal to the current baseline-relative diff of `fantasy_projections/`. Full patch file list: 20 files (5 regenerated fixtures, 7 production modules, 8 test modules including new `test_ml_core_source_completeness.py`). Successful final verification used track-local `chmod u+w` on copied `implementation/fixtures/a06a_portable_replay*` so `test_ml_replay_runner` temporary-copy write tests could run; that is an environment-only fix and not in the patch.

## 6. Limitations / blockers / real evidence

- Implementation is verified only with synthetic structural fixtures and restored-database fixture contracts. No genuine authoritative historical origin roster/schedule/scoring revision evidence exists in the baseline DB for certified real forecast opportunities; real corrected dataset export/real A10a/A10b fit remains blocked by missing real source/identity/calendar/report/closing/OOF evidence as described in the active roadmap.
- No candidate activation, selection, model statistical formula change, default forecast change, pruning default change, or database mutation occurred. Released default `quarter-role-closing-6` remains unchanged; official Doubtful/Out zero, strict Lock-In `FPTS > scoreToBeat`, Sleeper bonuses, refresh-on-request, pruning-off default and temp-only raw PBP preservation are untouched.
- Real predictive comparisons/evidence remain a reviewer responsibility; passing fixture tests do not establish real coverage or permit activation.
- Fixture changes require C07 final checksum/manifest reconciliation at integration.

## 7. Integration apply instructions

1. Apply focused patch `implementation/goal-corrective-c01-patch-<UTC>.diff` against the frozen C baseline in the ML-owned files, reconciling function-level hunks in shared `ml_features.py`/`ml_replay.py` with C02/C08/C17/C18/C24/C25 changes (do not replace whole files over later producer work).
2. Regenerate/accept updated contract fixtures (`pit_revision/contract.json`, `goal_corrective_b03b/origin_universe_fixture.json`, `a09c/synthetic_fold_contract.json`) and let C07 recompute final source/fixture manifests.
3. Run `py_compile`, the new C01 regression module, affected ML suites, and full merged suite; rerun corrected-feature CLI and real-mode `ensemble-fit` rejection checks. No DB migration or data restore step is required.
4. Keep all candidates inactive; real evidence/validation remains blocked until genuine frozen authoritative inputs exist.
