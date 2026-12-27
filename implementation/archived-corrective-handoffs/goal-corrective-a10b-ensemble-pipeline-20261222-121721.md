# A10b — Ensemble optimizer and pipeline (durable handoff report)

- **Assignment:** A10b — Ensemble optimizer and pipeline (`plan/corrective-audit/distribution-ensemble.md`, row A10b).
- **Completed at (UTC):** `2026-12-22T12:17:21Z` (`20261222-121721`).
- **Track (only writable area):** `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-a10b-20261221-022627`.
- **Frozen baseline (read-only):** `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-20261221-022627` (`runStamp=20261221-022627`).
- **Status:** Complete for the A10b engineering/fixture slice. No real package fit/selection was run (real A07/A08/A09d/A03a exports and future confirmation/holdout outcomes remain unavailable/pending); no synthetic package was relabeled real; no candidate was activated; no production default, API, scoring rule, threshold, tolerance or gate was changed.
- **Unified patch (owned slice only, baseline-relative):** `implementation/goal-corrective-a10b-patch-20261222-121721.diff`
  - SHA-256 `0cb56f2438fd0a4d78358149403c7628e53bf42cfc743ad8c50b6316fc84913c`, `4,954` lines.
  - Contains only `fantasy_projections/ml_ensemble.py` (targeted hunks), `fantasy_projections/ml_ensemble_a10b.py` (new), `fantasy_projections/test_ml_ensemble_a10b.py` (new), and `fantasy_projections/fixtures/a10b/{a10b_synthetic_fixture.json,README.md,SHA256SUMS}` (new). It contains no dependency patches, raw draws, `__pycache__`, artifacts or implementation files.

All fixture packages used by this slice are **synthetic contract data only** (`syntheticOnly=True`, `notRealEvidence=True`). They are not real evidence, fitted models or performance claims and must never be imported into a production/real evidence database or counted toward a release gate.

---

## 1. Scope delivered

1. **Strict A10a validation consumption before fit/evaluation** in corrected `run_package_pipeline`:
   - calls `ml_ensemble_evidence.validate_ensemble_package` (same API/loader/cohort produced by A10a) for A10a-format packages, manifests, real evidence and any package carrying A10a fit/weight/calibration metadata; propagates `EnsembleEvidenceError.code` unchanged (duplicate cases/components, canonical identity/join mismatch, case/outcome weight mismatch, missing baseline/head, OOF/fit-cutoff leakage, folds 5/6 or pseudo-fold substitution, missing earlier fold coverage with `package has no cases for earlier fit fold 1`, actual/scored mismatch, DNP/played corruption, recomputed actual scoring mismatch, fallback/representation errors, etc.);
   - rejects mislabeled recent-score/simple-reference baselines (`mislabeled baseline`) and synthetic/fixture-stub baselines under real evidence;
   - excludes separate simple/recent-score reference components from ensemble fitting and reports them separately (never substitutes them for the released baseline);
   - preserves a compatibility path for legacy non-A10a synthetic unit-test packages without A10a markers; real evidence without A10a markers fails closed (except preserving the historical explicit `<320 draws` error for the pre-existing legacy test).
2. **Pre-fit accounting report** (`preFitReport`) from validated evidence: common usable, fallback, all-eligible, eligible played, official-zero, excluded cases; missing component/feature/excluded/fallback reasons; per-component accounting; coverage/denominators; distinct games/weeks/outcomes per fold before fitting (`foldBeforeFitting`); weekly one-game/multi-game coverage; outcome-evidence counts; canonical identity hash.
3. **Genuine earlier-fold 1–4 weight fitting and lambda selection** (`fit_weights_on_earlier_folds`):
   - requires exact folds `[1,2,3,4]` present from validated cohort; rejects evaluation-split cases in fit folds, non-1–4 folds, overlapping/out-of-window folds, earlier-fold/evaluation target overlap and same-block fit;
   - computes exact case-weighted `A_i = mean|X_i-y|`, `B_ij = mean|X_i-X_j|` in bounded chunks over complete distributions including ties (`pair_expectation_matrix(..., batch_size=256)`, `ABAccumulator(pair_batch_size=256)`, bounded case batches);
   - expanding chronological lambda selection on folds 2–4 using training on all earlier folds, objective `mean CRPS(w) + lambda * ||w - w_equal||^2`, multipliers `(0, 0.01, 0.05, 0.10)`, deterministic tie rule (smaller lambda within 1e-6 relative); constrained nonnegative simplex weights via SciPy SLSQP with deterministic projected-simplex fallback;
   - **lambda scale is computed only from earlier-fold baseline CRPS on earlier-fold fit outcomes**; evaluation-block outcomes are never read for weight/lambda/calibration fitting;
   - records fit target dates, fit cutoff, earliest evaluated origin/target, execution timestamp, fit-manifest identity hashes, outcome-ID hash, fit availability/authority and fold summaries;
   - writes a valid A01a `pit-fit-manifest-1` on the weight artifact with `artifactCutoffs.ensemble_weights`, training outcome IDs/date range, cutoff strictly before earliest evaluation origin and target, validated with `validate_ensemble_weight_artifact` against evaluation cases.
4. **Predeclared thresholds and calibration artifact** (`build_calibration_artifact`):
   - frozen development threshold grid `[10.6, 16.5, 19.95, 22.35]` with strict `>` rule and training-block provenance (`sourceThrough=2026-04-12`);
   - block-specific threshold provenance validated strictly before each block start; real evaluated confirmation/holdout blocks without frozen provenance fail closed; threshold provenance never uses evaluation outcomes;
   - calibration artifact is identity-distribution (`predeclared_fixed_thresholds_identity_distribution`) with A01a fit manifest role `threshold_grid`, earlier-fold training outcomes, cutoff strictly before earliest evaluation origin, fit dates/availability/identity and no raw draws.
5. **Exact same-case comparison and corrected gate** (`evaluate_block_a10b`, `evaluate_candidate_a10b`):
   - aligned comparison cases are exactly those where learned, equal-weight mixture, best earlier-fold-selected single component and released baseline are all usable/scorable; all four summaries, paired differences, coverage widths, bootstrap, subgroup reporting and checks use that exact same case set; fallback/all-eligible accounting remains reported separately;
   - `bestSingleFitSelected` uses the component selected on earlier-fold training CRPS only (in-sample best observed is descriptive only); recent/simple reference is reported separately and never used as baseline/weights;
   - gate thresholds unchanged: development >=500 distinct matched played outcomes over >=8 distinct weeks; confirmation/holdout >=200 over >=4 weeks; paired CRPS improvement >=1% vs released baseline; mean strict-threshold Brier deterioration <=+0.001 over the frozen grid; absolute 50%/80% coverage error <=+0.02 worse than baseline at either interval with widths reported; 95% paired week-block bootstrap CRPS-difference upper endpoint <0 (2,000 replicates, seed `20261220`); subgroup claims >=50 outcomes over >=4 weeks (smaller descriptive only) plus new worst claim-eligible subgroup non-deterioration secondary check; all existing secondary checks (median MAE, pinball relative deterioration, per-threshold strict Brier, Lock-In odds Brier/mean calibration error);
   - activation status distinguishes non-real blocked, failed development, pending confirmation/holdout (`experimental_pending_confirmation_and_holdout` / `experimental_pending_untouched_holdout`), failed gates and hypothetical reviewer-only `passed_real_confirmation_and_holdout_gate_candidate_only`; `defaultModelUnchanged=True` always.
6. **Saved weekly Lock-In strict-beat event grading** (`evaluate_weekly_lock_in_events`):
   - counts only saved decision events with saved probability, exact same saved eligible game set as verified graded set, verified period/week, verified final actual weekly best, and strict `actual > scoreToBeat` (ties do not beat);
   - accepts both normalized A10b event records and saved Lock-In finalization payload fields (`selectedGameIds`, `playedGameIds`/result IDs, `weekly.*`, provenance period verification);
   - rejects duplicate `decisionId`/group and rejects historical threshold proxies (`historicalThresholdProxy`/`threshold_proxy` etc.); no proxies are counted as saved decisions;
   - independent played-game paths remain default; dependence paths (`weekly-lockin-shared-role-1`/non-independent) require a separately predeclared dependence gate and are reported as reopening the weekly gate; saved events pass/fail Brier/calibration deterioration against saved baseline odds;
   - reports pending status when no saved events exist (pipeline integration included).
7. **Coherent sampler checks** (`build_sampler_report` plus existing sampler integration):
   - metadata records whole-line sampling, aligned minutes, scoring identity, deterministic seeding/ordering, score-only isolation and independent weekly default;
   - self-check samples a valid evaluation-split case after fit cutoff, verifies deterministic repeat, score-only output has no box/minutes keys, rescoreable box output contains only complete component lines, aligned minutes stay paired per draw, and rescored scores match active scoring identity; persists only a hash/no raw draws.
8. **Score/box variants** (`build_variant_package`, `run_ensemble_variants`):
   - rescoreable-box variant excludes direct/score-only and simple-reference arms while requiring a valid rescoreable released baseline; score-only variant keeps the released comparator and valid rescoreable components (rescored);
   - explicit incompatible representation requests/package mutations reject with A10a error codes; missing/invalid baseline never silently substituted.
9. **Compact reproducible runner/manifest**:
   - `run_package_pipeline` accepts an A10a package mapping, JSON package path, or manifest mapping/path (inline package or relative `packagePath` with optional SHA-256 verification and manifest pipeline options);
   - `run_package_pipeline_from_manifest` and existing CLI `python -m fantasy_projections ml ensemble-fit --input <package-or-manifest.json> --output <metadata-dir>` work through the corrected path;
   - outputs compact metadata (validation/pre-fit/weights/calibration/sampler/gate/weekly Lock-In/identity), saved through `save_ensemble_metadata` (hash-verified `load_ensemble_metadata`, no raw draw keys).
10. **Exact optimizer/pair-expectation hardening** in `ml_ensemble.py`: bounded batch pair expectations for exact ties, bounded `ABAccumulator` pair batch, deterministic projected-simplex fallback on SLSQP failure/non-finite output.

---

## 2. Changed/new files and hashes

| File | Lines | SHA-256 | Change |
| --- | ---: | --- | --- |
| `fantasy_projections/ml_ensemble.py` | 5,050 | `ff28773957076c47df22693a9d8611ab6f417ee67160a94fc65b4ea002fb48d2` | +192/-59 baseline-relative: bounded/chunked exact pair expectations + `ABAccumulator` pair batch; SLSQP fallback hardening; run_package_pipeline A10b dispatch + real fail-closed guard; CLI manifest base-dir handling; compact summary additions |
| `fantasy_projections/ml_ensemble_a10b.py` (new) | 3,145 | `69467efd659f38acee229552fe511b7ba8522a0b69e032f49c5d1da5e0aec1c1` | Corrected validated pipeline, weight/calibration fitting, exact aligned gate, weekly Lock-In event grading, sampler checks, variants, manifest runner |
| `fantasy_projections/test_ml_ensemble_a10b.py` (new) | 1,359 | `4ccbf87074e08540c8c0a0bd474550056ae48ac9c1b9780c02a47f4067e6636a` | 10 tests: exact CRPS/ties/optimizer, deterministic pipeline, artifacts/metadata, variants/sampler coherence, rejection/leakage/DNP/scoring, baseline/reference, weekly Lock-In, gate boundaries/bootstrap/subgroups, weekly one/multi-game/fallback/manifest/CLI |
| `fantasy_projections/fixtures/a10b/a10b_synthetic_fixture.json` (new) | — | `83b52368ff4f79a8f7e0065940c0a1f56df664268563171220687dfe30284e38` | Synthetic-only hand mixture/ties/optimizer/saved weekly Lock-In/gate bootstrap fixture |
| `fantasy_projections/fixtures/a10b/README.md` (new) | — | `2ab02568361ea6aac71a5451b9c775d85298309179ba2fb8b3d51ba57515833a` | Synthetic-only caveat/consumer note |
| `fantasy_projections/fixtures/a10b/SHA256SUMS` (new) | — | `5188f53d663a31e5e8f6a77c797fd3270a9868b1b6043ddd1a2607a2587a457e` | Fixture checksums (verified `sha256sum -c` OK) |
| `implementation/goal-corrective-a10b-patch-20261222-121721.diff` | 4,954 | `0cb56f2438fd0a4d78358149403c7628e53bf42cfc743ad8c50b6316fc84913c` | Owned baseline-relative unified patch |
| `implementation/goal-corrective-a10b-ensemble-pipeline-20261222-121721.md` | — | — | This report (excluded from patch) |

Baseline source hashes used as reference: `ml_ensemble.py` `e22ddbaca790065e6d991fb357a07da9aacfa36ae8f1b13429425f1786d14278`, `test_ml_ensemble.py` `a1f4dff87d29197cbae74de1ac368f0bf34d5eada8de4c3b68ca6afc4400f91f`, `replay_origin.py` `2c6ba2c453e1682eda23000410775035840be4ccd57af0c8c9eff3d1e87798cc`, `ml_features.py` `55189f7457d74649fd1386714dbe478124bdce50db3086129aaa0246ba1ec15c`, `ml_replay.py` `fb7d4c3c85d98e634f91445fe5d3d999988eaa35104ddb7f7062e0bd2483d440`.

### Public API (new module `fantasy_projections.ml_ensemble_a10b`)

- `should_handle_package(package, *, ensemble_kind=None, evidence_kind=None)`, `is_manifest_mapping(value)`
- `extract_package_input(input, *, base_dir=None, ensemble_kind=None, source_path=None)`
- `build_prefit_report(validated, *, package, fit_component_ids, baseline_id, simple_reference_ids)`
- `fit_weights_on_earlier_folds(earlier_folds, *, component_ids, baseline_component_id, development_cases_for_boundary, earliest_evaluated_origin, earliest_evaluated_target, scoring_weights, scoring_version, league_id, ensemble_kind, evidence_kind, package, created_utc, lambda_multipliers=me.LAMBDA_MULTIPLIERS, optimizer_method="slsqp", evaluated_outcome_ids=None)`
- `build_calibration_artifact(...)`
- `evaluate_block_a10b(cases, weights, *, component_ids, baseline_component_id, thresholds, fallback_policy, cohort_kind, bootstrap_replicates, bootstrap_seed, min_distinct_outcomes, min_weeks, subgroup_min_outcomes, subgroup_min_weeks, best_single_fit_component, block_name, gate_tolerances, recent_reference_component_id, weekly_lock_in_result)`
- `evaluate_candidate_a10b(development_cases, confirmation_cases, weights, *, ..., threshold_provenance_by_block, weekly_lock_in_result, ...)`
- `evaluate_weekly_lock_in_events(events, *, evidence_kind="unspecified", ...)`
- `build_sampler_report(validated, weights_artifact, *, component_ids, baseline_component_id, created_utc=None)`
- `build_variant_package(package, ensemble_kind, *, baseline_component_id=None)`
- `run_ensemble_variants(package, *, variants=("score_only","rescoreable_box"), **kwargs)`
- `run_package_pipeline(package, *, ... existing args ..., weekly_lock_in_events=None, base_dir=None)`
- `run_package_pipeline_from_manifest(manifest_or_path, **kwargs)`
- Constants `A10B_PIPELINE_VERSION="part2-task8-ensemble-a10b-pipeline-1"`, `A10B_MANIFEST_VERSION="a10b-ensemble-run-manifest-1"`.

Existing `ml_ensemble.py` entry points updated/extended: `pair_expectation_sorted(..., batch_size=None)`, `pair_expectation_batched(x,y,batch_size=256)`, `pair_expectation_matrix(draw_arrays, *, batch_size=256)`, `case_ab_terms(..., *, batch_size=256)`, `ABAccumulator(component_count, *, pair_batch_size=256)`, `optimize_from_ab` fallback, `run_package_pipeline` dispatch, `compact_pipeline_summary` additions, `cli_command("ensemble-fit")` manifest handling.

---

## 3. Synthetic/narrow integration fixture coverage (tests)

Fixture file `fantasy_projections/fixtures/a10b/a10b_synthetic_fixture.json` plus tests cover:

- Exact hand discrete mixture CRPS `1.125`, strict threshold probabilities/Brier, discrete ties and strict `>` tie semantics (`[5,5,10]` at threshold 5), bounded chunks/ties vs brute force, unequal-weight explicit mixture CRPS.
- Small optimizer weights (analytic `w=0.5`, CRPS `2.5`), all weight on one dominated component, zero weight component, lambda multipliers, deterministic repeated solutions, dense simplex grid audit, projected-simplex method, invalid inputs.
- A10a validated synthetic pipeline: folds 1–4 fit only, before-fitting distinct games/weeks/outcomes, fit target max `2026-04-20` < earliest dev origin/target, weight/calibration manifests precede evaluation origins, `validate_ensemble_weight_artifact` pass, threshold provenance/grid, aligned exact same-case learned/equal/best-single/baseline summaries (3 aligned dev cases), 2,000/seed `20261220` defaults, compact metadata roundtrip/load/hash/no raw draws, deterministic repeated run.
- Score/box variants: rescoreable box excludes `task2_direct_score`, keeps released baseline, coherent box lines + aligned minutes rescored under primary/alternate scoring identities, score-only isolation/no boxes/minutes, explicit score-only-in-box rejection, incoherent box rejection.
- Rejections through the corrected pipeline: missing earlier fold 1 exact message, folds 5/6 leakage, pseudo-fold substitution, duplicate case/component, canonical identity/case weight/outcome weight mismatch, missing baseline/head/declared head, missing fit manifest, exact cutoff equality and date-only same-day boundary, same-block weight fit, weight/calibration artifacts after origin, recalculated actual scoring mismatch, box score mismatch, incoherent box lines, score-only box leak, missing fallback metadata, DNP scored/DNP flagged played/provisional unverified, fixture stub under real evidence, mislabeled recent-score baseline, separate simple reference excluded/reported separately.
- Saved weekly Lock-In events: strict beat/ties, multi-game/one-game periods, Brier/calibration pass/fail deterioration, historical threshold proxy rejection, dependence variant reopen/reject, game-set mismatch rejected, unverified period pending, duplicate decision rejection, pending no-events status, pipeline integration.
- Gate boundaries: exact aligned comparison pass (8 outcomes/8 weeks, 2,000 bootstrap replicates, widths reported, worst subgroup descriptive), CRPS <1% fail, coverage/Brier fail, worst claim-eligible subgroup fail, deterministic bootstrap, real pending confirmation/holdout statuses, hypothetical all-real pass candidate-only, missing/corrupt threshold provenance fail, default unchanged.
- Weekly path: validated one-game/multi-game player-weeks, different game-set rejection, independent played-game default, persisted variant reopens gate, preserved box lines/minutes/scoring, one-game path equals marginal sum; score-only explicit fallback counted/scored; manifest relative `packagePath` + SHA-256 check + CLI `ensemble-fit` output/load.

---

## 4. Exact commands and results

Pinned interpreter `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python`; thread caps `OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2`; `PYTHONDONTWRITEBYTECODE=1`.

Verification trees (all temporary under `/tmp/opencode/a10b-*`, cleaned after):
- **Track** (`.../track-goal-corrective-a10b-20261221-022627`): frozen baseline source + A10b patch; integration tests skip because A10a/A04a/A16a dependency modules are not copied into this track.
- **Integrated T4**: copy of dependency-integrated A04b tree (A01a+A16a+A03b+A04a+A04b) plus A10a validator module/tests, A17a `result_evidence.py`/fixtures, and this A10b patch applied with `patch -p1`; dependency patches A01b/A01c/A17a are not applied to T4 (their files/tests are absent; residual failures below reproduce identically on T4 without A10b patch).
- **A10a stack T1fresh** (earlier checks): A10a track (A01a+A01b+A01c+A17a+A10a) with this patch applied cleanly with offsets; pipeline/fixture checks confirmed. Sampler minute assertions require A16a/A04a, which T4 provides.

| Check | Command | Result |
| --- | --- | --- |
| Syntax compile | `"$PY" -m py_compile fantasy_projections/ml_ensemble.py fantasy_projections/ml_ensemble_a10b.py fantasy_projections/test_ml_ensemble_a10b.py` | `PY_COMPILE_OK` |
| Track new A10b tests | `"$PY" -m unittest fantasy_projections.test_ml_ensemble_a10b -v` | **Ran 10 tests in 0.134s — OK (skipped=7)** (3 numeric tests pass; 7 integration tests skip without dependencies) |
| Integrated T4 targeted A10b + legacy ensemble regression | `"$PY" -m unittest fantasy_projections.test_ml_ensemble_a10b fantasy_projections.test_ml_ensemble fantasy_projections.test_ml_candidate_fallbacks -q` | **Ran 40 tests in 5.615s — OK** |
| Integrated T4 targeted A10b verbose | `"$PY" -m unittest fantasy_projections.test_ml_ensemble_a10b -v` | **Ran 10 tests in 1.798s — OK** |
| Track full suite | `"$PY" -m unittest $(ls fantasy_projections/test_*.py \| sed 's#/#.#g; s#\.py$##') -q` | **Ran 477 tests in 48.836s — 1 failure, 1 error, 7 skipped**; both pre-existing baseline residuals: `test_form_replay...test_run_replay_short_circuits_unavailable_holdout_without_fitting` (`predeclaration.sha256Matches` false) and `test_ml_components_real.RealComponentsIntegrationTests.setUpClass` (missing copied Part II head artifacts). No A10b or legacy ensemble test fails. |
| Integrated T4 full suite | same module-list command in `/tmp/opencode/a10b-T4` | **Ran 610 tests in 61.828s — 3 failures, 3 errors, 2 skipped**; none in A10b or legacy `test_ml_ensemble`/`test_ml_candidate_fallbacks`. Residuals: `test_ml_ensemble_evidence` splitManifestVersion missing A01b `mr.CORRECTED_SPLIT_MANIFEST_VERSION`; `test_ml_scoring_line` legacy artifact load collision (A01a vs A16a, documented in A04b §6.1); `test_replay_origin_a03b` provider field collisions (A04b §6.2, 2 tests); `test_ml_prediction_contract` reference-role alignment (dependency integration gap); `test_form_replay` pre-existing predeclaration hash. All 6 reproduce identically on T4 **without** the A10b patch. |
| A10a validator tests on A10a stack | `"$PY" -m unittest fantasy_projections.test_ml_ensemble_evidence -q` | **Ran 28 tests in 2.107s — OK** on the A01a+A01b+A01c+A17a+A10a stack; on T4 without A01b, 1 test errors on the missing `mr.CORRECTED_SPLIT_MANIFEST_VERSION` dependency attribute noted above |
| Fixture checksum | `cd fantasy_projections/fixtures/a10b && sha256sum -c SHA256SUMS` | `README.md: OK`, `a10b_synthetic_fixture.json: OK` |
| Patch apply to clean baseline copy | `patch -p1 < implementation/goal-corrective-a10b-patch-20261222-121721.diff` in `/tmp/opencode/a10b-applycheck` | `CLEAN_BASELINE_APPLY_OK`; applied files byte-identical to track (`APPLY_MATCHES_TRACK`) |
| Patch apply to dependency-integrated copy (A04b+A10a) | `patch -p1 --forward < patch` in `/tmp/opencode/a10b-applyT4` | `INTEGRATED_APPLY_OK` (ml_ensemble hunks offset, new files added) |
| Baseline DB integrity | `sha256sum "$BASE/data/player-projections.sqlite3" "$TRACK/data/player-projections.sqlite3"` | both `28b9d07a1a2c5fe6a1c858c5ba2374b116fd650cbea5a48286b108bc3926a1c7`; baseline size `77,225,984`, mode `0444`, mtime unchanged `2026-12-21 10:26:27.700438271 +0800` |
| Baseline metadata integrity | `sha256sum "$BASE/BASELINE.json" "$BASE/MANIFEST.sha256"` | `e07b5ce853b1218a3401e028777a3eeeb2229dedcb03ffd9f2ab563bef60ae1a` / `05a1100e64d639bfb805c05d0f00ef6da3c65a05b1153af01002c823c3d9092f` unchanged |

No writes were made to main, baseline, shared, plan or other tracks. `/tmp/opencode/a10b-*` temporary trees/logs/probe directories were removed after verification.

---

## 5. Real package status, blockers and handoff to reviewer

- **Genuine real package fit/selection was not run** because the required genuine exports are unavailable/pending: A07/A08/A09d real earlier-fold 1–4 and corrected development OOF component packages, real A03a/A03b released comparator whole-line/score export at the corrected integrated revision, and future confirmation (`2026-12-16..2027-01-31`) / untouched holdout (`2027-02-01..2027-03-31`) outcomes beyond the frozen `2026-12-15` database cutoff. No real packages were fabricated from synthetic fixtures; real evidence paths fail closed on non-authoritative fit evidence or fixture-stub baselines.
- **Expected real failure modes are implemented and tested:** missing genuine earlier fold 1 produces `missing_earlier_fold_coverage` including `package has no cases for earlier fit fold 1`; substituting folds 5/6 produces `folds_5_6_fit_leakage`; same-block weight/calibration artifacts and cutoff equality/date-only boundary produce `same_block_fit` / `weight_artifact_after_origin` / `calibration_artifact_after_origin` / `fit_cutoff_leakage`; duplicate cases/components, DNP/played corruption, recalculated scoring mismatch and score-only-in-box are rejected by A10a before fitting.
- **Real run command for the reviewer (after A01a/A01b/A01c/A04a/A16a/A17a/A03a/A03b/A07/A08/A09d/A19a–b integration and real package export):**
  1. Freeze the A10a package manifest (relative `packagePath`, `packageSha256`, optional `blockThresholds`/`thresholdProvenanceByBlock`, `weeklyLockInEvents` if saved decisions exist).
  2. Run from the integrated tree:
     ```bash
     OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
       /home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python \
       -m fantasy_projections ml ensemble-fit \
       --input <manifest-or-package.json> --output <metadata-dir> \
       --bootstrap-replicates 2000
     ```
     or Python `ml_ensemble.run_package_pipeline_from_manifest(manifest, ...)` / `ml_ensemble_a10b.run_package_pipeline(...)` and `run_ensemble_variants(package, ...)` for score-only and rescoreable-box variants.
  3. Validate compact metadata with `python -m fantasy_projections ml ensemble-validate-metadata --artifact <metadata-dir>`.
- **Activation/gate status:** `activationAllowed=false` for synthetic/fixture evidence and whenever genuine evidence is missing; real development-only output reports explicit `provisional/pending` status for confirmation/untouched holdout; no default/model selection changed. The reviewer owns actual real fit/selection, final comparisons, calibration/ensemble selection, saved-decision weekly Lock-In grading with genuine saved decisions, and release-gate judgement.
- **Seams/dependencies:** consumes A10a `validate_ensemble_package`/`load_ensemble_package` validated cohort/evidence (no duplication of validator/scoring/evidence modules); consumes A01a fit-manifest/cutoff primitives, A04a prediction/fallback contract indirectly through A10a, A16a `scoring_line` through the integrated sampler tests, A17a `result_evidence` through A10a, A03b provider metadata fail-closed checks; weight/calibration output fit manifests use retrospective reconstruction and are non-authoritative unless genuine explicit input provenance is supplied via package `ensembleFitInputs`/`calibrationFitInputs` (never fabricated). A19a/A19b exact weekly path/game-set modules are consumed lazily/optionally; saved weekly Lock-In grading accepts both normalized and saved-finalization fields and never counts threshold proxies.
- **Integration caveats:** A01b/A01c/A17a/A03b/A04a/A16a patch overlap is a coordinator merge concern noted in A10a/A04b reports; this A10b patch only modifies untouched `ml_ensemble.py` regions plus new files and applies cleanly to baseline and to the A04b/A10a integrated tree. On a real integrated tree with A01c consumer validation, sampler self-check selects an evaluation-split case after the fit cutoff so fit-cutoff consumer checks pass.

---

## 6. Apply and integration instructions

1. Start from frozen baseline (never apply directly to read-only baseline).
2. Apply dependency patches in coordinator order (minimum for A10b: **A01a → A01b → A01c → A16a → A03b → A04a → A04b → A17a → A10a**, with coordinator conflict resolution for overlapping `ml_replay.py`/`ml_ensemble.py` hunks; A19a–b/A03a as available). The A10b module imports `ml_ensemble_evidence` lazily and requires A01a `replay.make_fit_manifest`/cutoff primitives for output artifacts.
3. Apply the A10b patch:
   ```bash
   TRACK=/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-a10b-20261221-022627
   patch -p1 < "$TRACK/implementation/goal-corrective-a10b-patch-20261222-121721.diff"
   # or git apply
   ```
4. Verify with the pinned venv/thread caps:
   ```bash
   PY=/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python
   export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
   "$PY" -m py_compile fantasy_projections/ml_ensemble.py fantasy_projections/ml_ensemble_a10b.py fantasy_projections/test_ml_ensemble_a10b.py
   "$PY" -m unittest fantasy_projections.test_ml_ensemble_a10b fantasy_projections.test_ml_ensemble fantasy_projections.test_ml_candidate_fallbacks -q
   ```
5. Keep all synthetic fixtures out of production/real evidence DBs. Preserve inactive default selection until the reviewer runs genuine real earlier-fold fit, corrected development comparisons, prospective confirmation/untouched-holdout and saved weekly Lock-In gates; no implementation-track activation.
