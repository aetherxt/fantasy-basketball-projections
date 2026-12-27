# A10a — Ensemble package evidence checks (durable handoff report)

- **Assignment:** A10a — Ensemble package evidence checks (`plan/corrective-audit/distribution-ensemble.md`, row A10a).
- **Completed at (UTC):** `2026-12-22T05:50:02Z` (`20261222-055002`).
- **Track (only writable area):** `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-a10a-20261221-022627`.
- **Frozen baseline (read-only):** `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-20261221-022627` (`runStamp=20261221-022627`, frozen `2026-12-21T02:26:27.950870+00:00`).
- **Status:** Complete for the A10a evidence-validation slice. No optimizer/pipeline/weight fitting/selection (A10b) was implemented; no candidate was activated; no production default, scoring rule, gate tolerance or constraint was changed; no real fit/selection or fabricated real evidence was produced.
- **Unified patch (owned slice only, new files against frozen baseline):** `implementation/goal-corrective-a10a-patch-20261222-055002.diff`
  - SHA-256 `0d075a6c97389fe9563eb4736c16ec1f9bd959e84bf393586e278f88b471e136`, `296,386` bytes, `5,649` lines.
  - Contains only `fantasy_projections/ml_ensemble_evidence.py` (new) and `fantasy_projections/test_ml_ensemble_evidence.py` (new).
- **Report:** this file.

All test packages and fixtures used by this slice are **synthetic contract data only** (`syntheticOnly=True`, `notRealEvidence=True`, provenance `synthetic_fixture_builder`). No synthetic package may be imported into a production/real evidence database, counted toward coverage/release gates, or used to activate a model.

---

## 1. Baseline verification

| Item | Value |
| --- | --- |
| Baseline root | `.../fantasy-projections-baseline-goal-corrective-20261221-022627` |
| `BASELINE.json` SHA-256 | `e07b5ce853b1218a3401e028777a3eeeb2229dedcb03ffd9f2ab563bef60ae1a` |
| `MANIFEST.sha256` SHA-256 | `05a1100e64d639bfb805c05d0f00ef6da3c65a05b1153af01002c823c3d9092f` |
| Baseline DB | `.../baseline.../data/player-projections.sqlite3` |
| Baseline DB SHA-256 / bytes / mode | `28b9d07a1a2c5fe6a1c858c5ba2374b116fd650cbea5a48286b108bc3926a1c7` / `77,225,984` / `0444` (unchanged before/after; mtime `2026-12-21 10:26:27.700438271 +0800`) |
| Track `data` symlink | `data -> .../fantasy-projections-baseline-goal-corrective-20261221-022627/data` (read-only; hash matches baseline DB) |
| Baseline source hashes | `ml_ensemble.py` `e22ddbaca790065e6d991fb357a07da9aacfa36ae8f1b13429425f1786d14278`; `ml_replay.py` `fb7d4c3c85d98e634f91445fe5d3d999988eaa35104ddb7f7062e0bd2483d440`; `replay_origin.py` `2c6ba2c453e1682eda23000410775035840be4ccd57af0c8c9eff3d1e87798cc`; `ml_features.py` `55189f7457d74649fd1386714dbe478124bdce50db3086129aaa0246ba1ec15c` |

No writes were made to main, baseline, shared, plan or other tracks. Track `implementation/` contains only this report and the owned patch.

---

## 2. Scope delivered

Delivered an additive strict ensemble package evidence module and acceptance/rejection test module. It owns:

1. **Canonical joins** on canonical `caseId`, `outcomeId`, `gameId`, `playerId`, `origin`, `targetDate`, `scoringVersion`, `featureVersion`, `originVersion`, `leagueId`, `caseWeight` using A01a `replay_origin.case_id` / `canonical_identity` / `canonical_origin`, plus configured `fold`/`split`/`weekBlock` consistency across components.
2. **Per-case origin/cutoff/OOF validation** via A01a `validate_information_cutoff`, `validate_fit_manifest`, `validate_artifact_cutoffs`, `cutoff_precedes_origin`, `resolve_cutoff`:
   - top-level and per-record/per-prediction/per-bundle fit manifests, `fitManifests`/`fitArtifacts` maps, embedded artifact manifests;
   - estimator/fit, calibration and all fitted-artifact role cutoffs must strictly precede each case origin (date-only end-of-UTC-day boundaries, exact timestamp equality and UTC offsets handled by A01a);
   - evaluated-outcome overlap rejection (per fold/split evaluation scope), placeholder/legacy/stale artifact rejection, role requirements (`component`, `calibration_transform` when calibrated, `ensemble_weights` for weight artifact, `threshold_grid` for calibration artifact).
3. **Genuine out-of-fold / fit-fold checks:**
   - earlier fit folds must be genuine folds 1–4; folds 5/6 or substituted fold labels are rejected (`folds_5_6_fit_leakage`);
   - every earlier fold 1–4 must be present with at least one common usable eligible case (`missing_earlier_fold_coverage`);
   - canonical rolling-fold window membership enforced (`pseudo_fold_substitution`, `missing_fold_metadata`);
   - same-block fit rejected for component manifests (evaluated outcome overlap) and weight/calibration artifacts (cutoff/origin/training outcome overlap) (`same_block_fit`, `*_artifact_after_origin`).
4. **Actual scoring / evidence verification** integrating A17a `result_evidence.classify_result` and A16a `scoring_line`:
   - played outcome requires `verified_played` + `verified_complete` + authoritative grade eligibility; provisional unverified-discipline, unknown/incomplete, missing or corrupt/contradictory evidence rejected;
   - complete 16-count outcome box line validated by `scoring_line.validate_scoring_line`; actual score recomputed with `scoring_line.score_scoring_line` (minute-aware) and compared exactly (`1e-9`) to supplied/authoritative actual; A17a posted-total mismatch rejected;
   - verified DNP must never carry a played flag or actual/zero score; official Out/Doubtful override requires explicit official category and zero actual/semantics;
   - repeated lead origins sharing an `outcomeId` must agree on outcome evidence/scoring; per-outcome origin case weights must sum to 1.0; case weights must agree across components.
5. **Representation/integration checks:**
   - score-only components never carry boxes/minutes and cannot be rescored under another scoring version;
   - rescoreable-box ensembles reject score-only components and require complete coherent `boxScoreDraws`; `rescoreable_box` components may be rescored from a recognized canonical local scoring version using A16a `score_box_arrays` (per-draw minutes paired), while same-version `scoreDraws` must match rescored box lines exactly;
   - incoherent box lines (physical/points/rebound/miss/derived identities, impossible two-point lines, `min` inside integer counts) rejected with A16a codes; invalid/negative/misaligned minutes rejected; minute-weighted configs require aligned minutes;
   - mixed `usable` / `fallback` / `official_status_zero` / `excluded` semantics rejected using A04a `ml_prediction_contract.classify_output`/`validate_prediction_outcome` and explicit declared-status consistency; excluded outputs cannot carry draws; official zero must be explicit zero draws/all-zero coherent box lines;
   - fallback must carry genuine explicit metadata (source/version/reason/usableDrawCount/scoring identity/delegated/independent), count/draw count agreement, non-fabricated non-zero distribution; fallback authority claims (delegated fallback claiming independence/authority, fixture-stub comparator claiming production authority) rejected;
   - missing baseline component, missing declared component head, missing declared head artifact and missing baseline distributions rejected.
6. **Coverage / fallback / effective-weight accounting:**
   - builds A04a `summarize_coverage_records` records with `eligible`/`scored`/canonical status, common-usable paired baseline denominator, strata (`roleBucket`, `historyBucket`, `leadBucket`), fallback metadata, ensemble configured/effective weights and independence;
   - records usable/fallback/all-eligible/common cases, distinct eligible outcomes/games/weeks, per-fold `distinctGames`/`distinctWeeks`/`distinctOutcomes`/`commonUsableCases` in `folds[*].beforeFitting`, per-component usable/fallback/official/excluded/missing counts, missing-component reasons, missing-feature reasons, fallback sources/versions/reasons/delegated counts, and A04a ensemble accounting;
   - validates weight artifact simplex/nonnegative/component keys and effective weights per case using A04a `expected_effective_weights` under the predeclared fallback policy; verifies any reported `effectiveWeights`/`modelWeights`/`configuredWeights` against expected policy (including zero weights/all weight on one component); effective weights must sum to one for every scored case;
   - computes weekly coverage fields for one-game and multi-game player-weeks (`weeks`, `playerWeeks`, `oneGamePlayerWeeks`, `multiGamePlayerWeeks`, `maxGamesPerPlayerWeek`, per-week game/player counts) and rejects case `weekBlock` mismatch;
   - deterministic canonical join identity hash and manifest hash independent of component/case mapping order; compact JSON-safe summary contains no raw draws/boxes/minutes.
7. **Weight/calibration artifact validation helper** for A10b outputs: requires A01a fit manifest, strictly precedes earliest evaluation origin, training outcomes disjoint from evaluated outcomes, required artifact roles and current metadata versions.
8. **Synthetic package builder** (`build_synthetic_evidence_package`) for contract tests: 15 synthetic cases across folds 1–6, repeated lead origin weights 0.5/0.5, fold 1 DNP outcome, fold 5 multi-game player-week and one-game week, fold 6 official Out override, delegated released fallback, excluded missing-feature component, weight/calibration fit artifacts with A01a fit manifests; all explicitly synthetic.

---

## 3. Validator API, schema and files

### 3.1 Changed/new files (owned patch only)

| File | Lines | SHA-256 | Change |
| --- | ---: | --- | --- |
| `fantasy_projections/ml_ensemble_evidence.py` (new) | 4,502 | `81c4824f9fc3077ce1d5d376da44814341ee86d84c215d784727fb72e9c1ea82` | Strict evidence/package validator, loader, weight validator, weekly coverage helper, synthetic package builder |
| `fantasy_projections/test_ml_ensemble_evidence.py` (new) | 1,135 | `dbd1aec4b8a77675c9a70c5a0ce3d158fd8adbadc010d6c283d20e06abe0a7a2` | 28 acceptance/rejection tests |
| `implementation/goal-corrective-a10a-patch-20261222-055002.diff` | 5,649 | `0d075a6c97389fe9563eb4736c16ec1f9bd959e84bf393586e278f88b471e136` | Unified patch (new files only) |
| `implementation/goal-corrective-a10a-ensemble-package-evidence-20261222-055002.md` | — | — | This report (excluded from patch) |

The track itself additionally carries the read-only dependency patches for local verification (A01a + A01b + A01c + A17a applied, plus copied `scoring_line.py` from A16a, `ml_prediction_contract.py` from A04a and shared fixtures `a16a`/`a17a`/`a03b`). Those dependency files are **not** part of the A10a patch; the patch adds only the two new A10a files and applies cleanly to baseline and to a dependency-integrated copy.

### 3.2 Public API

Module: `fantasy_projections.ml_ensemble_evidence` (import as `from fantasy_projections import ml_ensemble_evidence as mee`).

Constants:
- `EVIDENCE_VALIDATOR_VERSION = "part2-task8-ensemble-evidence-1"`
- `EVIDENCE_CONTRACT_VERSION = "part2-task8-ensemble-evidence-1"`
- `SUPPORTED_PACKAGE_VERSIONS` (own version plus `part2-task8-ensemble-input-1/2`)
- `CANONICAL_JOIN_FIELDS`
- `REJECTION_REASONS` (all typed rejection codes)

Functions:
- `validate_ensemble_package(package, *, ensemble_kind=None, scoring_weights=None, scoring_version=None, league_id=None, baseline_component_id=None, fallback_policy=None, earlier_fold_numbers=None, evidence_kind=None, min_draw_count=None, require_fit_manifests=True, require_outcome_weight_sum_one=True, require_common_fit_cases=True, require_authoritative=None, require_weight_fit_evidence=True, require_calibration_fit_evidence=True, strict_weekly=True, context="ensemble package")`
  - Returns a mapping containing both compact evidence and an in-memory `cohort`, `caseEvidence`, `canonicalCases`, `normalizedEntries` for A10b. Raises `EnsembleEvidenceError(ValueError)` with `.code`, `.reason`, `.details`, `.to_dict()` (message begins with the code).
- `load_ensemble_package(path, **kwargs)` — loads JSON or gzip JSON and runs the strict validator; adds `source.path`/`source.sha256`.
- `compact_evidence_summary(validated)` — JSON-safe compact summary, no raw draws/boxes/minutes.
- `package_identity(validated)` — canonical join fields + `identitySha256` + `manifestSha256`.
- `validate_ensemble_weight_artifact(artifact, cases_or_cohort, *, component_ids, scoring_version, scoring_weights, baseline_component_id=None, evaluation_origin=None, evaluation_target_date=None, evaluated_outcome_ids=None, require_fit_evidence=True, require_authoritative=False, context="ensemble weight artifact")` — standalone validation of weight artifacts against evaluation cases; defaults to earliest origin/outcomes of evaluation-split cases.
- `compute_weekly_coverage(case_records)` — one-game/multi-game player-week coverage fields.
- `build_synthetic_evidence_package(*, ensemble_kind="score_only", scoring_weights=None, scoring_version=None, league_id=None, include_weights=True, include_calibration=True, min_draw_count=4)` — synthetic fixture builder only (`syntheticOnly=True`, `notRealEvidence=True`); never real evidence.

### 3.3 Package input schema accepted

Top-level package: `packageVersion` (optional), `evidenceKind`, `ensembleKind` (`score_only`/`rescoreable_box`), `leagueId`, `scoringVersion`, `scoringWeights` (or `scoring: "primary"|"alternate"`), `featureVersion`, `originVersion`, `baselineComponentId`, `componentIds`, `components`/`bundles` (mapping or list), `fallbackPolicy` (`renormalize`/`baseline_fallback`), `earlierFoldNumbers` (must be genuine folds 1–4), `splits`/`split`, `weights`/`ensembleWeights` (fit-manifest weight artifact or simple configured map), `calibration` (fit-manifest calibration artifact with `thresholds`), optional `splitManifest` (A01b version contract and optional fold coverage cross-checks), optional `heads` declarations, optional `ensembleOutputs` (reported effective/configured weights per case), optional `comparator`/`baselineReference`/`baselineProvider`/`releasedProvider`/`provider` authority metadata. `activationStatus` must be absent or `experimental_not_activated`; `activationAllowed=True` rejected.

Component bundle: current `ml_ensemble.BUNDLE_VERSION`, `componentId`, `componentVersion`, optional `componentRole`, `outputKind`, `trainingCutoff`, fit evidence (`fitManifest`, `fitManifests`/`fitArtifacts` keyed by fold, or record/prediction-level `fitManifest`), `calibrationCutoff`/`artifactCutoffs`, scoring/feature/origin/league versions, `sourceVersions`, `provenance`, `outOfFold=True`, nonempty `cases`/`predictions`. Current `replayVersion`/`outputContractVersion` and `artifactContractVersion` are enforced; legacy `part2-task1-artifact-1`, legacy `pit-fit-manifest-0`, placeholder sentinels and mismatched/stale versions reject.

Case record: canonical identity fields (`caseId`, `outcomeId`, `origin`, `targetDate`, `gameId`, `playerId`, `featureVersion`, `originVersion`, `leagueId`, `scoringVersion`, `caseWeight`), `outOfFold`, canonical `fold`/`foldInfo`, `split`/`evaluationSplit` (never `training`), optional `weekBlock` (must match ISO week), `trainingCutoff`, `fitManifest`/`fitArtifacts`, `artifactCutoffs`, `outcome` mapping, and `prediction` (or flat prediction fields). Prediction may carry `predictionOutcome`, `fallbackMetadata`, `coverage`, `status`, `forecastBasis`, `overrideApplied`, box/minutes/score draws, seed, candidate/version and training evidence. Missing component case (`status="missing"` or absent record) is allowed and recorded as a missing component reason.

### 3.4 Output fields for A10b

Top-level validated keys include:
- `identity`: `joinFields`, `caseCount`, `identitySha256`, `manifestSha256`, canonical JSON rule.
- `caseAccounting`: `evaluationCases`, `eligiblePlayedCases`, `nonPlayedOutcomes`, `allEligibleScoredCases`, `usableStrictScoredCases`, `fallbackScoredCases`, `officialStatusZeroScoredCases`, `excludedEligibleCases`, `commonUsableScoredCases`, `commonUsableAllConfiguredComponentCases`, usable/fallback/official/excluded case IDs, distinct eligible outcomes/games/weeks and eligible weeks.
- `coverage`: full A04a `summarize_coverage_records` result (contract version, denominators, counts, allEligible/commonUsable/usableStrict/fallback/excluded/officialStatusZero, strata, ensembleAccounting).
- `componentAccounting`: per-component present/missing/usable/fallback/official/excluded/unscored counts, status counts, missing component/feature/excluded/fallback reasons, independence counts, fit manifest hashes and max fit cutoff.
- `fallbackAccounting`: policy, configured weights, fallback scored/component cases, fallback reasons/sources/versions/decision reasons, renormalized/baseline-fallback cases, delegated cases/components, fallback/non-independent/independent component IDs, by-stratum counts.
- `missing`: `missingComponentReasons`, `missingFeatureReasons`, `excludedReasons`, counts, by-component breakdown.
- `effectiveWeights`: configured weights/source/policy, effective weight signatures, sum validity, independent/non-independent/fallback/delegated component IDs, counts, renormalized cases, reported mismatches, per-case effective weights/status.
- `folds`: per-fold trainEnd/validationStart/validationEnd, `isEarlierFitFold`, `caseCount`, `distinctOutcomes`, `distinctGames`, `distinctWeeks`, `games`, `weeks`, target range, earliest/latest origin, eligible/non-played/common-usable/usable/fallback/official/excluded counts, repeated lead origins, fit cutoff max, `fitCutoffBeforeEarliestOrigin`, and `beforeFitting` nested `{distinctGames, distinctWeeks, distinctOutcomes, eligibleCases, commonUsableCases, weeks, games}`.
- `weeklyCoverage`: one-game/multi-game player-week fields and per-week/per-player-week game sets.
- `outcomeEvidence`: counts and per-case A17a result/scoring/grade state + evidence fingerprint.
- `weightsArtifact` and `calibration`: fit-manifest SHA-256/cutoff/earliest evaluation origin/precedence summary.
- `representation`: score-only/rescoreable separation, component output kinds, rescored component case counts.
- `splitManifest` (when supplied), `cases` (compact per-case evidence), `canonicalJoins`.
- `cohort`: compatible in-memory case/component structure for existing `ml_ensemble` fit/evaluate helpers (`cases`, `eligibleCases`, `components`, `caseDecisions`, `counts`, `coverage`), with component entries carrying `available`, `status`, `reason`, `explicitFallback`, `outputKind`, `scoreDraws`, `boxFields`, `minutesDraws`, `drawCount`, `outputScoringVersion`, `rescored`, `trainingCutoff`, `fallbackMetadata`, `delegatedToReleased`, `independentEvidence`, `officialStatusZero`, `fitManifestHashes`.
- `summary`: compact JSON-safe summary (same content as `compact_evidence_summary`).

### 3.5 Rejection codes (typed `EnsembleEvidenceError.code`)

`missing_baseline`, `missing_component_head`, `missing_head`, `duplicate_component`, `duplicate_case`, `canonical_identity_mismatch`, `case_join_mismatch`, `duplicate_outcome_mismatch`, `outcome_mismatch`, `case_weight_mismatch`, `outcome_weight_mismatch`, `out_of_fold_required`, `fit_cutoff_leakage`, `folds_5_6_fit_leakage`, `missing_earlier_fold_coverage`, `same_block_fit`, `pseudo_fold_substitution`, `fit_fold_mismatch`, `missing_fold_metadata`, `outcome_evidence_invalid`, `outcome_dnp_scored`, `outcome_provisional_unverified`, `outcome_corrupt`, `actual_score_mismatch`, `score_mismatch`, `incompatible_scoring`, `mixed_scoring_versions`, `incompatible_representation`, `score_only_in_rescoreable_ensemble`, `box_lines_invalid`, `minutes_invalid`, `score_only_box_leak`, `mixed_status_semantics`, `official_zero_invalid`, `official_override_invalid`, `excluded_with_draws`, `fallback_metadata_missing`, `fallback_metadata_mismatch`, `fallback_fabricated_zero`, `fallback_authority`, `missing_fit_manifest`, `missing_artifact_cutoff`, `placeholder_artifact`, `legacy_artifact`, `stale_artifact`, `artifact_manifest_mismatch`, `artifact_cutoff_leakage`, `calibration_cutoff_leakage`, `incompatible_fit_manifest`, `non_authoritative_fit`, `missing_weight_fit_evidence`, `weight_artifact_after_origin`, `missing_calibration_fit_evidence`, `calibration_artifact_after_origin`, `weights_not_simplex`, `weight_component_mismatch`, `effective_weight_mismatch`, `weekly_coverage_mismatch`, `split_manifest_mismatch`, `stale_split_manifest`, `package_version_unsupported`, `invalid_package`, `activation_not_allowed`, `synthetic_real_evidence_conflict`, plus `artifact_cutoffs_invalid` for malformed role mappings.

---

## 4. Before/after reproduction

Probe script `/tmp/opencode/a10a-probe.py` ran against the read-only baseline (`PYTHONPATH=<baseline>`) and the track (`PYTHONPATH=<track>`) with the pinned venv/thread caps, `PYTHONDONTWRITEBYTECODE=1`, from `/tmp`. Outputs were captured in `/tmp/opencode/a10a-probe-baseline.json` and `/tmp/opencode/a10a-probe-track.json` and removed after verification.

| Scenario | Baseline (frozen) | Track (A10a strict validator) |
| --- | --- | --- |
| Frozen `run_package_pipeline` on package with only folds 5/6 (default earlier folds) | `ValueError: package has no cases for earlier fit fold 1` (reproduced exact finding) | `missing_earlier_fold_coverage` with explicit message that folds 5/6/pseudo-folds cannot substitute |
| Substitute folds 5/6 as earlier fit folds | `ValueError: fit cutoff leakage: earlier fold cases must end strictly before development scale cases (2026-11-05 >= 2026-10-20)` | `folds_5_6_fit_leakage` for declared earlier folds containing 5/6 |
| Cutoff `2026-11-30` vs target/origin `2026-10-20` | `ValueError: fit cutoff leakage: trainingCutoff 2026-11-30 is not strictly before targetDate 2026-10-20` | `fit_cutoff_leakage` from A01a validator at each origin (including exact equality and date-only same-day boundary) |
| Bundle without fit manifest | Accepted by baseline `normalize_component_bundle` (`fitManifest` absent ignored) | `missing_fit_manifest` |
| Package missing baseline component | Accepted by baseline `build_cohort` (`baselinePresent: false`) | `missing_baseline` |
| Legacy `artifactContractVersion="part2-task1-artifact-1"` | Accepted by baseline `normalize_component_bundle` | `legacy_artifact` |
| Outcome `actual=999` with box line scoring ~13.1 | Accepted by baseline `build_cohort` (`actual=999.0`) | `actual_score_mismatch` |
| Usable output carrying `fallbackMetadata` | Accepted by baseline `normalize_component_bundle` as `status=usable`, `available=true` | `mixed_status_semantics` |
| Valid synthetic score-only package | n/a (validator absent; frozen pipeline requires folds and dev scale separately) | Accepted: evaluation 15, eligible 14, all-eligible scored 14, usable strict 11, fallback 2, official zero 1, excluded eligible 0, common usable 11; distinct eligible outcomes/games/weeks 13/13/12; folds 1–4 `beforeFitting.distinctGames` 3/2/2/2 and `distinctWeeks` 3/2/2/2 |
| Valid synthetic rescoreable-box package | n/a | Accepted: all components rescoreable, no score-only component, fallback 1, usable strict 12, official zero 1, common usable 12 |

---

## 5. Fixtures and deterministic hashes

Dependency shared fixtures were verified read-only with `sha256sum -c SHA256SUMS` (all OK):

| Shared fixture package | Verified SHA-256 / files |
| --- | --- |
| `fixtures/a01a` | `contract.json` `12f3f272...`, `fixtures.json` `7e73d6d4...`, `test_contract.py` `4bbabe65...`, `README.md` `0c5023af...` |
| `fixtures/a01b/pit-ml-revision-contract-20261222` | `contract.json` `fa009a21...`, `fixtures.json` `08955982...`, `test_contract.py` `0b754473...`, `README.md` `fbb50a71...` |
| `fixtures/a03b` | `provider_signature.json` `2cdc37a0...`, `provider_fixture.json` `ada4f0aa...` |
| `fixtures/a16a` | `canonical_scoring_line_fixture.json` `4a8d9380...`, README/SHA256SUMS OK |
| `fixtures/a17a` | `result_evidence_fixture.json` `801bbc3a...`, README/SHA256SUMS OK |
| Root shared `SHA256SUMS` | All entries OK (`a18a`, `a19a`, manifest, README included) |

Dependency module hashes in the track used for local verification (excluded from A10a patch): `scoring_line.py` `ed24225026336f0261ef02332da33aa001216559cd6b93b03ed19a7b75350c31`; `ml_prediction_contract.py` `4cc62aa601a11ff935bfaf4cbac23d163380f45ddc4f374da61bc4b276d7edad`; `result_evidence.py` `a3af61b40bf337945f8bc8010f1d651bc8e9db7e1a924cc7da5752787305243f`.

Deterministic synthetic package hashes (`build_synthetic_evidence_package`):
- Score-only package: canonical join identity `992774c7de1659352569c7c4ff9a67aaf92b9a9bf286a66928ef4f09f6c66b0c`; manifest `2ce6911f3723cbd8c6440b706c53c77f1648188e445a459822bb4cec22aee7bd`; compact summary SHA-256 `5a41203ec2308807c7261ac7b9b072a40acd51f7c023d336fe4efa287a248f37`.
- Rescoreable-box package: identity hash same `992774c7...`; manifest `9e21ef13868823faf396fb532a6649836922da37b27b6ac930d3a5cf7c3bd7da`; compact summary SHA-256 `afd4f2f2c8598ee825e41f82459b1720f0021c3ffac832b0a491cc55ebbb048f`.
- Reversing component/case/fold-manifest input order preserves both identity and manifest hashes; mutating case weights/identity/scoring/outcome/component manifest changes them (tested).

---

## 6. Exact commands and results

Pinned interpreter `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python`; thread caps `OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2`; commands run from the A10a track root unless noted.

| Check | Command | Result |
| --- | --- | --- |
| Syntax compile | `"$PY" -m py_compile fantasy_projections/ml_ensemble_evidence.py fantasy_projections/test_ml_ensemble_evidence.py` | `PY_COMPILE_OK` |
| New A10a tests | `"$PY" -m unittest fantasy_projections.test_ml_ensemble_evidence -v` | **Ran 28 tests in 1.893s — OK** |
| Targeted integration (A10a + dependency contracts) | `"$PY" -m unittest fantasy_projections.test_ml_ensemble_evidence fantasy_projections.test_ml_ensemble fantasy_projections.test_ml_replay fantasy_projections.test_ml_features fantasy_projections.test_replay_origin fantasy_projections.test_result_evidence fantasy_projections.test_pit_cutoff_fixture fantasy_projections.test_pit_revision_fixture fantasy_projections.test_ml_corrected_dataset -q` | **Ran 181 tests in 6.223s — OK** |
| Full suite (all 21 `test_*.py` modules in track, explicit module list) | `"$PY" -m unittest $(ls fantasy_projections/test_*.py \| sed 's#/#.#g; s#\.py$##') -q` | **Ran 578 tests in 43.789s — 576 passed, 1 failure + 1 error** |
| Full-suite residual 1 | `test_form_replay.ReplayRunnerTest.test_run_replay_short_circuits_unavailable_holdout_without_fitting` | pre-existing: `predeclaration.sha256Matches` false (same baseline/A01a/A01b/A17a residual; file untouched) |
| Full-suite residual 2 | `test_ml_components_real.RealComponentsIntegrationTests.setUpClass` | pre-existing: missing copied `implementation/artifacts/part2/...` head artifacts (same baseline residual; no artifacts created) |
| Shared fixture checksums | `sha256sum -c SHA256SUMS` in shared root and `fixtures/a01a,a01b/...,a03b,a16a,a17a` | all **OK** |
| Patch apply to clean baseline copy | `patch -p1` on `.../a10a-apply-check` | new files applied; byte-identical to track (`PATCH_APPLY_MATCHES_TRACK`) |
| Patch apply to dependency-integrated copy | baseline + A01a + A01b + A01c + A17a patches + copied A16a `scoring_line.py` + A04a `ml_prediction_contract.py` + A10a patch; then `"$PY" -m unittest fantasy_projections.test_ml_ensemble_evidence -q` | applied cleanly (`PATCH_APPLY_DEPENDENCY_TREE_OK`); **Ran 28 tests in 2.024s — OK** |
| Simulated A16a version bumps | set `ml_ensemble.BUNDLE_VERSION/ENSEMBLE_VERSION/WEIGHT_METADATA_VERSION/CALIBRATION_METADATA_VERSION/ENSEMBLE_INPUT_CONTRACT_VERSION/SYNTHETIC_FIXTURE_VERSION` and `ml_replay.REPLAY_VERSION/OUTPUT_CONTRACT_VERSION` to `-2` values, build/validate both packages | both valid; legacy `bundleVersion=-1` rejected as `legacy_artifact` |
| Baseline DB check | `sha256sum "$BASE/data/player-projections.sqlite3" "$TRACK/data/player-projections.sqlite3"` | both `28b9d07a1a2c5fe6a1c858c5ba2374b116fd650cbea5a48286b108bc3926a1c7` (unchanged) |
| Baseline metadata check | `sha256sum "$BASE/BASELINE.json" "$BASE/MANIFEST.sha256"` | `e07b5ce8...` / `05a1100e...` (unchanged) |

Temporary `/tmp/opencode/a10a-*` probe/apply/dev/log files were removed after verification; no temporary state remains.

---

## 7. Blockers, limitations and seams

- **A10b ownership:** no optimizer, lambda selection, global weight fitting, activation gate execution, calibration fitting, sampling or final selection was implemented here. A10b should call `validate_ensemble_package` before fitting/evaluating and use the returned `cohort`/evidence summaries; no candidate is activated.
- **Running/unpublished peer adapters:** A04b (candidate fallback adapters), A16b (scoring adapters), and A03a (released score-line export) were not available as completed reports/patches in the shared directory at implementation time. This slice consumes the published A04a `ml_prediction_contract` (status/fallback/coverage/independence/effective weight contract), A16a `scoring_line` (canonical line/minutes/scoring validation), A17a `result_evidence` (classification/evidence), and A01a/A01b/A01c contracts. Adapter seams:
  - A04b raw-box/forest/composer outputs must emit coherent complete `boxScoreDraws` + aligned `minutesDraws` (A16a) and A04a status/fallback metadata/coverage; score-only components must omit boxes/minutes.
  - A16b adapters must emit explicit fit manifests/artifact cutoffs per case/fold (or bundle `fitManifests`) with A01a roles; otherwise strict validation rejects.
  - A03a released score-line exports can be represented as rescoreable-box component projections keyed by canonical case ID; if they carry a recognized canonical alternate `scoringVersion`, the validator validates local scores and rescores under the package target using A16a `score_box_arrays`. Score-only views of those lines remain score-only and are rejected in rescoreable-box ensembles.
  - A03b provider/export metadata can be attached as component fields or package `comparator`/`baselineReference`; fixture-stub or delegated providers claiming production/authoritative authority are rejected (`fallback_authority`). A03b provider classes were not integrated into this track's test tree (dependency patch conflict with A01b/A01c in `ml_replay.py` is an integration-coordinator merge concern).
- **Combined dependency patch conflicts:** Dependency patches A01a/A01b/A01c/A17a stack cleanly; A03b and A04a/A16a hunks overlap `ml_replay.py`/`ml_ensemble.py` and require coordinator conflict resolution/merge before final integration (this was observed in temporary copies; no dependency patches were amended or merged by A10a). The A10a patch only adds new files and therefore applies cleanly on any resolved dependency tree.
- **Real evidence / prospective blocks:** no real fit or selection was run; no real evidence package was fabricated. Confirmation/untouched holdout prospective blocks remain unavailable in the frozen baseline DB; corrected A01b/A16a/A17a evidence must be frozen by the reviewer/coordinator before real packages can pass strict authoritative validation (`evidenceKind` in real kinds requires authoritative fit manifests/inputs by default).
- **Strictness choices documented for A10b:** component fit manifests require `artifactCutoffs.component` (and `calibration_transform` when calibrated/versioned); calibrated/weight artifacts require A01a fit manifests with required roles; weight artifact cutoffs must precede the earliest evaluation-split origin and be disjoint from evaluated outcomes; earlier folds must be exactly 1–4 and each have common usable eligible cases; per-outcome origin weights must sum to 1.0 by default (`require_outcome_weight_sum_one=True` can be disabled explicitly for legacy diagnostics); package calibration metadata with thresholds requires a fit manifest by default (`require_calibration_fit_evidence=True`). These defaults can be relaxed only by explicit validator options for synthetic diagnostics, never by changing defaults/scoring/gates.
- **Pre-existing test residuals:** the two full-suite failures are baseline environment omissions (`test_form_replay` predeclaration hash and missing copied Part II fitted head artifacts for `test_ml_components_real`), identical to A01a/A01b/A17a reports; no A10a test fails.

---

## 8. Apply and integration instructions

### 8.1 Patch apply order

1. Start from the frozen baseline (never apply to read-only baseline directly).
2. Apply dependency patches in the coordinator's dependency order. Minimum order needed by this module: **A01a** first; then **A01b** and **A01c** (both depend on A01a); **A03b** (depends on A01a); **A04a**; **A16a**; **A17a** (A17a applies cleanly on A01a+A01b+A01c; A03b/A04a/A16a overlapping hunks require coordinator merge). A04b/A16b/A03a published handoffs should be integrated as they complete.
3. Apply the A10a patch (new files only, no conflict with dependency edits):

```bash
TRACK=/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-a10a-20261221-022627
patch -p1 < "$TRACK/implementation/goal-corrective-a10a-patch-20261222-055002.diff"
# or: git apply "$TRACK/implementation/goal-corrective-a10a-patch-20261222-055002.diff"
```

4. Verify with the pinned venv and thread caps:

```bash
PY=/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
"$PY" -m unittest fantasy_projections.test_ml_ensemble_evidence -v
"$PY" -m unittest fantasy_projections.test_ml_ensemble_evidence \
  fantasy_projections.test_ml_ensemble fantasy_projections.test_ml_replay \
  fantasy_projections.test_ml_features fantasy_projections.test_replay_origin \
  fantasy_projections.test_result_evidence fantasy_projections.test_pit_cutoff_fixture \
  fantasy_projections.test_pit_revision_fixture fantasy_projections.test_ml_corrected_dataset -q
```

### 8.2 A10b consumption contract

- Call `validated = mee.validate_ensemble_package(package, ...)` (or `mee.load_ensemble_package(path)`) before any fit/evaluation. On rejection catch `mee.EnsembleEvidenceError` and record `.code`/`.to_dict()`; do not silently drop/replace invalid cases/folds.
- Use `validated["cohort"]` (in-memory arrays) as the validated matched cohort for A10b fit/evaluate helpers, or `validated["cases"]`/`validated["caseEvidence"]` for per-case evidence. Read `validated["folds"][fold]["beforeFitting"]` to report distinct games/weeks/outcomes before fitting; `validated["caseAccounting"]`, `validated["coverage"]`, `validated["fallbackAccounting"]`, `validated["missing"]`, `validated["effectiveWeights"]` supply required coverage/fallback/missing/weight accounting.
- For output weight/calibration artifacts, include an A01a `fitManifest` with `artifactCutoffs.ensemble_weights` (or `threshold_grid` for calibration) and validate with `mee.validate_ensemble_weight_artifact(...)` or embed in the package `weights`/`calibration` fields for `validate_ensemble_package`; reject any artifact whose cutoff/outcome availability is not strictly before the earliest evaluated origin.
- Keep durable metadata compact: use `mee.compact_evidence_summary(validated)` and `mee.package_identity(validated)`; never persist raw draws/boxes/minutes; include the canonical join identity/manifest hash and the validation version in A10b metadata.
- The synthetic builder and synthetic packages remain evidence-kind `synthetic_fixture` (`syntheticOnly=True`, `notRealEvidence=True`); A10b real runs must use genuine A01a-authoritative manifests and leave activation/defaults unchanged until the reviewer runs the real gates.
