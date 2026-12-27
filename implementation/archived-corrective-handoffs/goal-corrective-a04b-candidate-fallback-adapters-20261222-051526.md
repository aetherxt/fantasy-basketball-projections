# A04b — Candidate fallback adapters — implementation report

- **Assignment:** A04b — Candidate fallback adapters (`plan/corrective-audit/candidate-fallbacks.md`).
- **Track:** `fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-a04b-20261221-022627`.
- **Frozen baseline:** `fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-20261221-022627` (`BASELINE.json`: frozen `2026-12-21T02:26:27Z`; `baselineDbSha256=28b9d07a1a2c5fe6a1c858c5ba2374b116fd650cbea5a48286b108bc3926a1c7`; main DB raw SHA-256 `9db32d971b175486f56f3b6ee711ff2df8b60e0a9b5e7d18ce0d271f95474a03`).
- **Status:** Implementation, tests, probe and handoff patch complete for the A04b slice. No default changes, no candidate activation, no refit, no DB migration.
- **Patch:** `implementation/goal-corrective-a04b-patch-20261222-051526.diff`
  - 3,198 lines, 166,584 bytes, 7 owned files, unified diff.
  - **SHA-256:** `fe778af1686431620ec82b2c4c6cdf53e3818b4e660b3b1aca0ebd0e3d66bdee`.
  - Apply base: **frozen baseline + A01a + A16a + A03b + A04a integrated** (dependency-integrated baseline). This is intentional: the six modified source files are shared with earlier assignments (`ml_forest.py`/`ml_components.py`/`ml_components_real.py`/`ml_shooting.py`/`ml_counts.py` carry A16a; `ml_ensemble.py` carries A01a/A16a/A04a). The patch therefore contains only the A04b slice relative to the recorded dependency-integrated tree, not the dependency edits. Per-file base hashes are in §7 so the coordinator can apply only A04b hunks with a 3-way merge if their integration copy differs.
  - `git apply --check` and `git apply` both passed in a fresh copy of the dependency-integrated tree; result matched the track byte-for-byte.
- **New acceptance tests:** `fantasy_projections/test_ml_candidate_fallbacks.py` (1,360 lines, 14 tests, SHA-256 `373e8718b9b1eaec3deac8e65d5d5aa63c61dd3f5bd8ee6466ee734962619fa5`).

## 1. Scope and what A04a already covers

A04a owns `ml_prediction_contract.py`, the direct-model fallback contract, the shared replay candidate/central-fallback/coverage policy and ensemble validation/accounting. A04b verified those seams and did **not** modify `ml_direct.py`, `ml_prediction_contract.py` or `ml_replay.py`:

- Direct unfitted/feature/cutoff/scoring failures, explicit unavailable outcomes and official zero are already implemented by A04a and verified by the new test matrix.
- Shared replay central fallback to A03b providers, exact-reference matching, raw-box coherent-line vs score-only policy, coverage denominators/strata and ensemble frozen-weight policy are already implemented by A04a; A04b consumes them and adds regression coverage with real forest/composer outputs.

A04b patches the remaining candidate adapters to emit the shared contract themselves:

| File (track-relative) | +/− vs dependency base | New lines | SHA-256 |
| --- | ---: | ---: | --- |
| `fantasy_projections/ml_forest.py` | +198/−5 | 4,757 | `3cfac704a4b93bcfffb96016b2f5983f8c3108ea5b6dd816070abf6567c55e09` |
| `fantasy_projections/ml_components.py` | +539/−60 | 3,349 | `0f29bc9ff8f29f810f00311b139035c12cec9f9ab742f61f352028fcba7889dc` |
| `fantasy_projections/ml_components_real.py` | +106/−9 | 1,277 | `028159d589253bd2ac9a8fcf5e3ce2ac3dd6798ef08d82aba328045b44f56e29` |
| `fantasy_projections/ml_shooting.py` | +82/−11 | 3,596 | `391848ea9c3bc26a29f92da278cdd3859c89222f4a2b93f6dd50edcfed2839ff` |
| `fantasy_projections/ml_counts.py` | +183/−1 | 4,519 | `b59442a4f7f6ae36d6402bd6fcf9cfdb90fb14503f4e3ed4bc2c8683f328069f` |
| `fantasy_projections/ml_ensemble.py` | +6/−1 | 5,674 | `76707ab277fc2b74292a2c1c92631c569c6c095c17c491943e18929fb3437af2` |
| `fantasy_projections/test_ml_candidate_fallbacks.py` (new) | +1360/−0 | 1,360 | `373e8718b9b1eaec3deac8e65d5d5aa63c61dd3f5bd8ee6466ee734962619fa5` |

## 2. Changed functions and contract behavior

### 2.1 `ml_forest.py` — forest/raw/blend raw-box adapters

- Imports `ml_prediction_contract as mpc`; adds `_is_status_override_case`.
- `_BoxLineSimulatorBase._compose_output` now always emits `outputKind="rescoreable_box"`, scoring identity and mandatory contract provenance:
  - **usable**: `predictionOutcome.status="usable"`, no fallback metadata.
  - **fallback** (thin-support mixed forest/raw, thin-support forest-only, no-forest raw simulator fallback, no-player-history raw league fallback): explicit `fallbackMetadata` with source=`candidateId`, version=`candidateVersion`, reason, `usableDrawCount`, `scoringVersion`, `scoringWeightsSha256`/`scoringIdentity`, `delegatedToReleased=false`, `independentEvidence=true`, box-line policy `complete_16_field_observed_donor_box_lines_with_aligned_minutes`, effective/requested forest share, donor/ESS/support bucket, raw simulator version and fit id; mirrored in `coverage.fallback`, `provenance.fallbackMetadata` and `output.fallbackMetadata`.
  - **excluded/unavailable** (absent donor and no raw history, bad/missing features with no raw fallback): `mpc.unavailable_output_fields` with `status="excluded"`, `rawStatus="unavailable"`, `usableDrawCount=0`, no `scoreDraws`/`boxScoreDraws`/`minutesDraws`; primary reason remains `no_forest_or_raw_donors_available` and support/feature reasons are added to `reasons` (e.g. `missing_or_invalid_target_features`). Recorded as `noFabricatedZeroDraws` in provenance.
- `_BoxLineSimulatorBase._official_zero_result`: official Out/Doubtful override checked in `ForestDonorCandidate.simulate_case` and `RecencyRoleCandidate.simulate_case` (also inherited by equal-weight blend), returning `official_status_zero` with coherent all-zero 16-field box lines and all-zero aligned minutes, `overrideApplied=True`, explicit output provenance/scoring identity, and contract outcome from `mpc.official_zero_outcome_fields`; never falls through to played simulation.
- Thin-support fallback remains the candidate's genuine whole-line fallback; absent-donor excluded outputs enter A04a's central replay provider exactly as before. Replay tests verify exact provider score distribution, score-only fallback omits boxes/minutes, coherent box-provider fallback carries whole lines/minutes, and incomplete/incompatible provider lines are rejected (`released_provider_invalid_box_lines`).

### 2.2 `ml_components.py` — composer / head seams

- Imports `mpc`; adds `_is_status_override_case` and `_head_contract_info`, which inspects head results (exposure, shooting/counts fragments, current simulator) for `coverage`/`predictionOutcome`/`status`, fallback metadata, per-draw fallback flags and `delegatedToReleased`. `META_KEYS` extended so wrapper results with contract metadata remain valid for fragment validators.
- `_obtain_exposure`, `_obtain_fragment`, `_predict_current`:
  - wrap head exceptions and validation failures as `ComponentUnavailableError` while preserving existing messages (seed/draw-count/identity/missing-field errors still raise `ValueError` subclasses with the same text); explicit head excluded/unavailable statuses raise structured unavailability;
  - carry head fallback/delegation state into payload coverage/provenance/fallback flags; exposure `fallbackFlags` and generated/unfitted exposure fallbacks are honored;
  - missing current-simulator minutes still use the explicit paired minutes head or raise `CURRENT_SIMULATOR_MINUTES_UNAVAILABLE`.
- `_predict_components` accumulates head fallback reasons (`shooting`, `counts`, `minutes_exposure`, `baseline_exposure`, `current_simulator`, etc.), delegation, and per-draw fallback masks; discipline substitution marks only substituted draws as fallback with reason `discipline_missing_substituted`. Missing required discipline fields with no complete donor still raise `NO_COMPLETE_DISCIPLINE_DONOR`; unverified complete numeric discipline is retained/tagged (`DISCIPLINE_PARTIALLY_VERIFIED`), not zero-filled. All emitted box lines/minutes are coherent complete whole lines.
- `_finalize_output` now emits `outputKind="rescoreable_box"`, `predictionOutcome` (`usable` or `fallback`), and for fallback an explicit `fallbackMetadata` (source=`boosted_components_composer`, version=`COMPOSER_VERSION`, reason, `usableDrawCount`, scoring identity, `boxLinePolicy="complete_coherent_16_field_box_lines_with_aligned_minutes"`, head fallback list, discipline status/reasons, dependence, arm/ablation, `candidateVersion`, `delegatedToReleased`, `independentEvidence`). A delegated head makes the composed component fallback with `delegatedToReleased=true`, `independentEvidence=false`. Empirical donor fallback remains a genuine non-delegated complete-line fallback (`all_empirical_donor_fallback`).
- `predict`: missing/invalid feature context is converted to `ComponentUnavailableError(code="INVALID_FEATURES")`; a parseable fit cutoff on/after the target date raises `STALE_FIT_CUTOFF`; both route to empirical-donor fallback when `fallback_mode="empirical_donor"`, otherwise propagate the structured unavailability for A04a central replay fallback/exclusion.
- Export records add `contractStatus`, `fallbackMetadata`, `predictionOutcomeStatus`, `delegatedToReleased` while preserving existing arrays/manifests.
- Existing behavior is preserved: fixture composition stays usable with zero fallback flags, missing shooting head with `empirical_donor` still produces the same complete-line fallback, ablation/dependence/context isolation and `ComponentUnavailableError` codes are unchanged.

### 2.3 `ml_components_real.py` — real-head and export seams

- `RealShootingHead.predict_fragment` and `RealCountsHead.predict_fragment` inspect up-front head output contract state, raise `ComponentUnavailableError` for excluded heads, and return the existing `{"shooting": ...}` / `{"counts": ...}` wrapper plus `coverage`, `fallbackMetadata`, `predictionOutcome`, `delegatedToReleased`, `forecastBasis`, `provenance` so composer propagation works without changing wrapper callers.
- `_status_override_output` returns `outputKind`, `official_status_zero` outcome via `mpc.official_zero_outcome_fields`, coherent all-zero 16-field lines, zero minutes/scores, override provenance and scoring identity.
- `export_real_predictions_artifacts` keeps legacy `rowStatus` (`0=usable,1=fallback,2=excluded`), `rowOverrideApplied` and existing arrays unchanged, while adding per-case `contractStatus`, `officialStatusZero`, `fallbackMetadata`, compact `predictionOutcome` and manifest rollups `contractStatusCounts` / `fallbackSourcesVersions`; fallback reasons use explicit fallback metadata when present. Existing real-artifact rescore/minutes validation is preserved.

### 2.4 `ml_shooting.py` and `ml_counts.py`

- **Shooting:** `_override_output` now emits explicit `official_status_zero` outcome, coherent zero complete box lines/minutes, zero scores, scoring identity and `outputKind`. Normal predictions emit `usable`/`fallback` outcomes with explicit fallback metadata when any attempt/conversion head falls back or the shared exposure has fallback draws (`head_fallback` / `exposure_fallback`), coherent shooting whole lines aligned to minutes, scoring identity and `outputKind`; existing `forecastBasis`, coverage fields and fallback rates are unchanged.
- **Counts:** `_predict_impl` handles official Out/Doubtful overrides (even unfitted) with explicit `official_status_zero` outcome and coherent all-zero box lines/minutes while preserving existing `countMetadata`/coverage keys used by export/CLI diagnostics. Normal outputs emit `usable`/`fallback` outcomes and fallback metadata for per-stat role-pooled fallback, all-stat fallback, missing case features, and generated pregame exposure fallback; coherent count box lines/minutes and scoring identity are recorded. Existing metadata keys (`denominatorByStat`, `dispersionByStat`, forecasts, exposure resolution) are preserved.

### 2.5 `ml_ensemble.py` — verification/extension only

- Preserves A04a's component validation, frozen renormalization/baseline-fallback policy, effective-weight reporting, non-independence of delegated/fallback components, and rejection of score-only components in rescoreable-box mixtures.
- Adds `outputKind=ensemble_kind` to `sample_ensemble_case` base metadata so ensemble outputs are themselves valid component inputs, and extends official-zero detection to `knownStatus.override` / Out-Doubtful category as used by other adapters (existing `statusOverride`/`officialZeroOverride` paths unchanged).
- Verified with real forest/composer outputs: score-only mixture of composer + direct components rescored without boxes/minutes and reports `componentRescoring`; missing components renormalize with frozen weights; `baseline_fallback` selects baseline or excludes with no draws; score-only direct component cannot enter a rescoreable-box ensemble; forest/composer rescoreable-box mixture with minute weights pairs coherent lines with aligned minutes; forest fallback component is non-independent while its genuine fallback metadata remains `independentEvidence=true`.

## 3. New tests and coverage map

`fantasy_projections/test_ml_candidate_fallbacks.py` — 14 tests:

1. `DirectFallbackRegressionTests` (2): unfitted direct no zero, official override valid, wrong scoring rejected, stale cutoff, zero/invalid/truncated features; replayed real played-zero outcome scored distinctly from official Out override.
2. `ForestAdapterFallbackTests` (2): thin-support mixed/forest-only fallback provenance + coherent box lines/minutes/canonical rescore; missing/invalid feature fallback/exclusion; absent-donor excluded outcome via replay with stub provider exact reference, score-only no boxes/minutes, coherent box-provider whole lines/minutes, incomplete box rejection; forest official override coherent zeros.
3. `ComponentsAdapterFallbackTests` (5): usable fixture contract; missing shooting/minutes/baseline/shape/features/stale cutoff with exclude + empirical-donor fallback and head-failure wrapping; required-discipline substitution fallback/unverified tag/no-donor failure; head fallback and delegated-released propagation into composer and non-independence for ensemble weight fitting (`validate_component_prediction`, `_case_fit_draws`, `fit_case_terms`); replay provider fallback exact source/version/draw count/usable draw count with score-only vs coherent-box policy.
4. `HeadShootingCountsAndRealSeamTests` (2): shooting and counts usable/fallback/official-zero contract outputs, coherent lines/minutes and rescoring; `_status_override_output` official zero and real shooting/counts adapter metadata propagation.
5. `EnsembleComposerIntegrationTests` (3): score-only cannot enter box mixture, real composer rescoreable component enters score-only mixture with frozen/effective weights, renormalization and baseline-fallback policies, missing baseline excluded no draws; all-eligible vs common-usable denominators/strata with selective composer fallback/exclusion and paired diagnostic denominator; composer+forest ensemble/replay coherence and minute-weight box mixture.

## 4. Before/after reproduction

Probe `/tmp/opencode/a04b-probe.py` (synthetic fixture data only; run against dependency-integrated base vs track with `PYTHONDONTWRITEBYTECODE=1`, thread caps 2; deleted after handoff):

| Probe | Dependency base (before A04b) | A04b track (after) |
| --- | --- | --- |
| Forest thin support (10 draws) | coverage `fallback`; no `predictionOutcome`; no explicit `fallbackMetadata`; boxes present | `predictionOutcome.status=fallback`; source `forest_historical_box_score_simulator`, version `part2-task3-forest-weighted-box-lines-2`, reason `thin_support_mixed_raw_simulator`, usableDrawCount 10, scoringVersion primary, delegated false, independent true, coherent-line policy; boxes/minutes present |
| Composer missing required discipline (missing donor + complete substitute, 32 draws) | coverage `usable`, no outcome, no fallback metadata, 0 fallback flags, discipline reasons present | `predictionOutcome.status=fallback`, fallback reason `discipline_missing_substituted`, 15 substituted draws flagged fallback, coherent lines/minutes, discipline reasons preserved |
| Composer head delegated to released baseline | coverage `usable`, no outcome, delegated flag lost | `predictionOutcome.status=fallback`, `delegatedToReleased=true`, independentEvidence false, fallback metadata delegated true |
| Counts official Out/Doubtful override (unfitted) | `ValueError: count head model must be fitted before predict` | `forecastBasis=official_status_zero`, outcome status `official_status_zero`, coherent zero score/box/minutes |

## 5. Exact commands and results

All Python commands use `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python`, `OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2`, `PYTHONDONTWRITEBYTECODE=1`, `PYTHONPATH="$PWD"` from the respective tree.

| Command | Result |
| --- | --- |
| `python -m py_compile fantasy_projections/ml_forest.py fantasy_projections/ml_components.py fantasy_projections/ml_components_real.py fantasy_projections/ml_shooting.py fantasy_projections/ml_counts.py fantasy_projections/ml_ensemble.py fantasy_projections/test_ml_candidate_fallbacks.py` | **PY_COMPILE_OK** |
| `python -m unittest fantasy_projections.test_ml_candidate_fallbacks` (track) | **Ran 14 tests — OK** |
| `python -m unittest fantasy_projections.test_ml_candidate_fallbacks fantasy_projections.test_ml_direct fantasy_projections.test_ml_ensemble fantasy_projections.test_ml_forest fantasy_projections.test_ml_components fantasy_projections.test_ml_shooting fantasy_projections.test_ml_counts fantasy_projections.test_ml_replay` (track) | **Ran 163 tests — OK** |
| `python -m unittest fantasy_projections.test_ml_prediction_contract` (track) | **Ran 21 tests — 20 OK, 1 failure** `test_reference_roles_empirical_baseline_candidate_and_a17a_alignment`: A04a test creates incoherent `fixed_box_line(pts=15, fgm=5, ..., ftm=0)` which A16a canonical validator rejects (`points_identity_failed`), so its earlier outcomes are unavailable and `scoredPlayedCases` is 0. Pre-existing A04a/A16a test-data collision, not an A04b adapter failure; fixed in the reconciled test copy (see §6). |
| Track full suite: `python -m unittest $(ls fantasy_projections/test_*.py \| sed 's#/#.#g; s#\.py$##')` (22 modules) | **Ran 572 tests in 48.07s — 3 failures + 4 errors**, all dependency-merge/pre-existing collisions catalogued in §6 (no failure in the new A04b tests or in the A04b adapter behavior). |
| Reconciled temp copy (track + the §6 cross-track seams; no A04b source change): full suite | **Ran 572 tests in 56.45s — 2 failures + 2 skipped**. Remaining: pre-existing `test_form_replay...sha256Matches` (baseline omits predeclaration file) and A01a `pit_cutoff` fixture test expecting legacy load rejection while the reconciled copy chose A16a legacy read-only loading. |
| Reconciled temp copy with `A16A_REAL_HEADS_ARTIFACT_ROOT=/home/aether/Documents/fantasy/fantasy-projections/implementation/artifacts/part2` (old artifact-v1 real heads resolved read-only): `python -m unittest fantasy_projections.test_ml_components_real fantasy_projections.test_ml_scoring_line.HeadMinuteOutputsTest.test_real_components_export_independent_minute_rescore` | **Ran 7 tests — OK** (real task 4–6 legacy fitted heads load read-only, compose coherally, minute rescore/export validation passes). |
| Fixture checksum checks | `a03b` and `a17a` track packages `sha256sum -c` all OK; shared root all OK; `part2_task1` all OK; `fixtures/a16a/canonical_scoring_line_fixture.json` SHA-256 `4a8d9380...2ad8` matches shared publication (A16a package tracks only the canonical JSON here). |
| Patch apply check | `git apply --check` + `git apply` of `goal-corrective-a04b-patch-20261222-051526.diff` on fresh dependency-integrated copy: **APPLY_CHECK_OK / APPLY_OK**, result byte-identical to track `fantasy_projections`. |
| DB integrity/unchanged | Baseline `data/player-projections.sqlite3` SHA-256 `28b9d07a1a2c5fe6a1c858c5ba2374b116fd650cbea5a48286b108bc3926a1c7` (mtime `2026-12-21 10:26:27 +0800`, 77,225,984 bytes, unchanged); main raw DB SHA-256 `9db32d971b175486f56f3b6ee711ff2df8b60e0a9b5e7d18ce0d271f95474a03` (matches `BASELINE.json`). |

## 6. Dependency integration collisions found (for coordinator)

A01a/A16a/A03b/A04a patches do not merge silently against each other (A04a/A16a date from different snapshots). A04b did not modify these seams in its handoff patch, but the coordinator must reconcile them when applying the earlier patches before A04b:

1. **Legacy artifact contract policy conflict (A01a vs A16a/A03b/real-head artifacts).** A01a's `ml_replay.load_artifact` rejects `part2-task1-artifact-1` on load; A16a's `test_ml_scoring_line` and the actual workspace real-head artifacts (`implementation/artifacts/part2/task4-6`, legacy v1, no `fitManifest`) require read-only legacy loading. Reconciled behavior: `load_artifact` accepts legacy v1 hashed manifests read-only (skipping `fitManifest` validation/consistency only when legacy manifests have no `fitManifest`), while `validate_artifact_origin` continues to reject legacy v1. This fixes 3 raw-track errors and lets the 7 real-artifact tests pass. A01a's tests expecting load rejection (in `test_ml_replay.PointInTimeArtifactContractTest` and `fixtures/pit_cutoff/test_contract.py`) need alignment with that chosen policy.
2. **A03b provider baseline fields lost in rough union.** `_baseline_predict` provider branch must also return `configuration`, `providerFields`, `rescoringAvailable`, `rescoredWithMinutes` (and `_released_reference_predict` expose configuration/providerFields/rescoring fields) so `baselineCoverage.providerCaseCounts`, rescoring counts and gate classification work. Affects `test_replay_origin_a03b` 1 error + 1 failure.
3. **A04a test fixtures vs A16a strict canonical validator.** A04a `test_ml_prediction_contract.py` passes `minutes=` into `fixed_box_line` (inserts `minutes` into `boxScore`, rejected as unsupported scoring field) and uses incoherent lines `pts=15, fgm=5, ftm=0` (points identity fails). Pass `minutes` separately to `make_outcome` and use coherent lines (`fgm=5, ftm=5, fta=5` for 15 points); our A04a-derived base copy already had the first adjustment, and the second fixes the remaining test.
4. **Composer fallback version expectation.** A04a's component test expects `part2-task7-components-1` (or `-2` after a partial bump); A16a bumped `COMPOSER_VERSION` to `part2-task7-components-2`. A04b composer fallback metadata uses `COMPOSER_VERSION` (matching A04a's source/version convention); test should assert `mc.COMPOSER_VERSION` dynamically.
5. **Pre-existing baseline failure.** `test_form_replay.ReplayRunnerTest.test_run_replay_short_circuits_unavailable_holdout_without_fitting` fails because `implementation/part-1-task-1-predeclaration-20261219-180746.md` is absent from the frozen baseline/track (reproduced on baseline and documented by A03b/A16a/A04a).

All other raw-track failures disappear once those temporary reconciliations are applied; the 14 A04b tests passed in both raw and reconciled trees.

Raw-track full-suite failures were exactly: errors `test_ml_components_real` setUpClass, `test_ml_scoring_line.test_real_components_export_independent_minute_rescore`, `test_ml_scoring_line.test_legacy_artifact_read_only_and_current_versions` (collision 1); `test_replay_origin_a03b.test_baseline_rescoring_includes_minutes_and_rejects_score_only_mismatch` (collision 2); failures `test_form_replay...sha256Matches` (5), `test_ml_prediction_contract.test_reference_roles...` (3), `test_replay_origin_a03b.test_fixture_provider_in_replay_is_labelled_and_gate_fails` (2).

## 7. Apply / integration instructions

1. Integrate dependency patches in order against the frozen baseline: **A01a → A16a → A03b → A04a**, resolving §6 collisions as above. Dependency patch hashes:
   - A01a `249400a35d3a03e9767030e73f191b4eb507a8189ab0ef2803a8b578b7be5a94`
   - A16a `c30884e6eee403010c4316a1ebbe862df43ce065c68cae292e82be1dadb6c8b8`
   - A03b `276e2f7d57b70b82da52af5141e28ad7e7673e14e66b0523c4611031b499a573`
   - A04a `0f1b67a4ddf5c0f4c6aaba804d846a93c8867dda0db3f25efec8c75070ae4fe7`
2. Apply `goal-corrective-a04b-patch-20261222-051526.diff` on top of the integrated tree. For 3-way/manual application, the A04b base file hashes (dependency-integrated tree before A04b) are:
   - `ml_forest.py` `058a0f33308b42f34eed09b99836fb8f7564ebe5442cf4e7350668f649353f11`
   - `ml_components.py` `18c3cffed105f565d3977dcf271c2336c0592375b698edd5b41f94595736fc5c`
   - `ml_components_real.py` `0b0763424204c0b46b5829dd5d0f6672a3d8da043bd46980a5c797fed21269c8`
   - `ml_shooting.py` `37ce34a2efe429c961f462e8d5b7e2772ee18bd2d3c385040d342ae7388733c7`
   - `ml_counts.py` `0afaaff2e2600e8762648c331a2be7e672641d55125a32c60335515974dc9d06`
   - `ml_ensemble.py` `966c8bd343215d98a6078b3770622c9c88fc87318a29458df18dfe55bc9599bc`
   - `test_ml_candidate_fallbacks.py` absent (new file).
   All A04b changes are additive to these functions/contracts; do not copy the whole track over earlier integration stages (the track includes the dependency-integrated source for test execution only; the patch contains only the 7 A04b files).
3. Re-run at minimum:
   ```bash
   python -m unittest fantasy_projections.test_ml_candidate_fallbacks
   python -m unittest fantasy_projections.test_ml_direct fantasy_projections.test_ml_ensemble \
     fantasy_projections.test_ml_forest fantasy_projections.test_ml_components \
     fantasy_projections.test_ml_shooting fantasy_projections.test_ml_counts \
     fantasy_projections.test_ml_replay fantasy_projections.test_ml_scoring_line \
     fantasy_projections.test_ml_prediction_contract
   # full suite with all test modules
   ```
   Optional real-head artifact check: set `A16A_REAL_HEADS_ARTIFACT_ROOT=/home/aether/Documents/fantasy/fantasy-projections/implementation/artifacts/part2` (read-only) and run `test_ml_components_real` and `test_ml_scoring_line.HeadMinuteOutputsTest`.

## 8. Limitations, cleanup and constraints

- No model fits, refits, calibration/selection, activation or default forecast changes; no DB/schema migrations; normal lookup paths untouched; all candidate behavior remains experimental/inactive.
- Shared fixtures (A03b/A17a/A16a/Part II task 1) were read-only and unchanged; no fixture files were added by A04b (tests construct synthetic cases from the existing published packages).
- A04b does not own or fix the cross-track seams in §6; they are documented with suggested reconciliation so the coordinator can integrate A01a/A16a/A03b/A04a cleanly before A04b.
- All `/tmp/opencode/a04b-*` scratch copies, logs, probes and patch-check directories were removed after verification; baseline/track DB hashes and mtimes unchanged; no writes occurred to main, baseline, other tracks, shared directory or plan.
