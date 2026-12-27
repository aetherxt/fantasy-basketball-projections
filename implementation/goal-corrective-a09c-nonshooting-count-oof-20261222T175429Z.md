# Corrective goal A09c — Non-shooting count head OOF (durable handoff)

- **Assignment:** A09c — Non-shooting count head OOF (OREB/DREB/AST/STL/BLK/TOV), row A09c in `plan/corrective-audit/component-heads-and-composer.md`.
- **Track (only writable workspace):** `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-a09c-20261221-022627`
- **Frozen integration source (read-only):** `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-track-merge-goal-corrective-20261221-022627` (`sourceTreeHash=1162d4f84a34a7f002d748fbe95eab47df82f779afda7e621c203090c12f8be8`; `integration-source-manifest-20261222T132741Z.json` SHA-256 `c38fded880a34820906b9a3c1630a084a5ade4e8cb433bd927fd28e8f41902f4`, manifest verified OK).
- **Baseline DB (read-only):** SHA-256 `28b9d07a1a2c5fe6a1c858c5ba2374b116fd650cbea5a48286b108bc3926a1c7` (unchanged before/after; baseline `MANIFEST.sha256` 124/124 OK). Main raw DB SHA-256 unchanged `9db32d971b175486f56f3b6ee711ff2df8b60e0a9b5e7d18ce0d271f95474a03`; track `data` symlink still points to baseline `data`.
- **Pinned Python:** `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python`, thread caps `OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2`.
- **Handoff stamp:** `20261222T175429Z` (report/patch-consistent).
- **Status:** Implementation, tests, synthetic contract/fixture artifacts and blocker probe complete. **No real OOF model was fitted/exported**, no candidate activated, no default/scoring/constraint/refresh/retention behavior changed. Checkpoint-3 blockers remain explicit; all published fixture artifacts are clearly labelled synthetic-only.

## 1. Scope and integration contracts respected

Owned/implemented in the isolated track against the frozen integrated source/contracts:

- `pit-ml-features-2` / `origin-only-feature-contract-1` (283 columns, `featureColumnsSha256=f4c64fb0c4049f254058c0ae9035266ad4698026638968f4c6d232be87c7246d`), `part2-task1-shared-contract-2`, `part2-task1-feature-dataset-2`, `part2-task1-outcome-record-2`, `part2-task1-artifact-2`, `pit-cutoff-1`, `pit-fit-manifest-1`, `shared-exposure-1`, `shared-component-1`, `shared-prediction-outcome-1`, `origin-evidence-1`.
- **A01b/A01a fold membership/cutoffs:** fold plan is built with A01b `ml_replay.build_corrected_split_manifest`, preserving six rolling fold validation windows and deriving each fold's static fit cutoff strictly before earliest validation origin (bounded by fold `trainEnd`). Training labels are resolved with A01b/A01a `mf.build_training_label_snapshot` as of the static cutoff using `appearance_revisions` as-of selection (or recorded `revisionKnownFrom` fallback when no revision store is supplied); training cases require origin and input provenance strictly before the cutoff.
- **A12b origin-only feature contract:** cases validated with `mf.validate_feature_case`; no leaked/retired columns; stale feature versions rejected at case/artifact/dataset boundaries.
- **A01c consumer-time validation:** corrected fit manifest with fit cutoff/max input availability/training outcome IDs/date range/artifact role cutoffs; prediction validates origin/cutoff/input provenance/feature schema/outcome overlap and returns structured excluded/no-draw outputs when stale/invalid.
- **A16a/A16b canonical scoring/minutes:** training labels require complete canonical 16-count lines via `mf.outcome_line_for_scoring` / `scoring_line.validate_scoring_line` (shooting/points/rebound/miss identities, integer nonnegative counts, no `min` inside counts); positive fractional minutes validated separately; inference box/minutes/scoring validated by `mr.validate_candidate_output`, `sl.validate_exposure_arrays`, `mr.validate_exposure_fixture` and `sl.score_box_arrays`.
- **A05 exposure contract:** A09c inference consumes A09a shared sampled minutes as a `shared-exposure-1` fixture dict with identity fields `caseId/outcomeId/playerId/gameId/origin`, validated by `mc.validate_exposure_for_case` (A16a) plus `ml_minutes.validate_minutes_exposure` (A05 physical bounds: `0 < regulation <= 48`, `overtime >= 0`, `game = regulation + overtime`, `overtime >= game - 48` above 48, optional five-period profiles in `[0,12]` aligned/summed). Mismatched identity is rejected, never substituted. Missing shared exposure is a structured excluded outcome (`missing_shared_exposure`) with no independent minutes sampler; generated exposure is only available with an explicit opt-in for fixture diagnostics and labelled `generated_pregame_exposure_fallback_not_a09a`.
- **A17a/A17b evidence classifier:** outcomes classified with `grading_evidence.ml_outcome_classification` under active scoring weights. Default authoritative training requires verified played + verified complete scoring evidence (including authoritative discipline under active weights); provisional unverified-discipline rows are excluded from authoritative training, separately counted/reported in `provisionalScoringCohort`, and never silently relabelled. Optional `include_provisional_diagnostic=True` requires `require_authoritative=False` and forces a non-authoritative fit manifest with an explicit diagnostic input marker.
- **A04a/A04b fallback contract:** prediction outputs use the shared `predictionOutcome`/fallback metadata contract; role-pooled/missing-feature/exposure fallback emits explicit fallback metadata; excluded outputs carry no draws; official Out/Doubtful status-zero override returns coherent zero lines/minutes with `official_status_zero`.
- **A06a/A06b portable artifacts:** each fold is an `mr.save_artifact` bundle (`artifact_manifest.json` + `payload.json` + `arrays.npz`, self-hashed manifest, raw file hashes); top-level bundle has `bundle_manifest.json` (versioned, canonical `manifestSha256` excluding itself) and raw-file `SHA256SUMS`.
- **A10a validator/consumer compatibility:** manifests/payloads are compact (no raw draws/training rows), carry corrected fit manifests, scoring/feature/source versions, fold identity, modes, dispersion/tuning/rare-event/opportunity provenance and `component_descriptor()` fields (`bundleVersion`, `componentId`, `componentVersion`, `componentRole`, `outOfFold`, fit-manifest hash, scoring/feature versions); `require_authoritative=True` rejects synthetic/diagnostic artifacts.

## 2. Changed files, functions and CLI

### Source/test/fixture patch (included in focused diff)

| File | Change | Track SHA-256 |
| --- | --- | --- |
| `fantasy_projections/ml_counts_oof.py` (new, 4,780 lines) | A09c fold-specific count OOF implementation | `45df8fe9c35bf60de9895e5dabf9d6e18194d2efc6252ebfca7f613652554886` |
| `fantasy_projections/__main__.py` (+77 lines) | additive `ml fit-counts-oof`, `verify-counts-oof`, `predict-counts-oof` parsers/dispatch; `cli_details` error details for structured blockers; existing commands/defaults untouched | `81d3599507798c0690d00ab9e63d0e65517417c519a28c9a56c8035a64cb9dbd` |
| `fantasy_projections/test_ml_counts_oof.py` (new, 2,012 lines) | 26 acceptance tests | `8db1b636a42b0a8066cb0300e7069ac6d374bcc2a2d166a33c304fd817671009` |
| `fantasy_projections/fixtures/a09c/synthetic_fold_contract.json` | deterministic synthetic contract summary (frozen rolling folds, synthetic schedule/counts, content hashes, example A09a-compatible exposure fixture, blockers) | `03e31473ccacac484eaa2fae6e3a8c5d49c4ab98120d79ec2da5a12c7bf145c6` |
| `fantasy_projections/fixtures/a09c/README.md` | synthetic-only labels, exposure/artifact contract, reproduction command | `af2f8cbd418cf295fbceafdb6862092a5560fd6e0c5ed50a3608315d6a5025ca` |
| `fantasy_projections/fixtures/a09c/SHA256SUMS` | checksums for fixture package | `ce7acea21712978c298f8bd8c4bc418153502c61df2465d697c83e216fcf7e6f` |

No edits were made to `model.py`, scoring weights, service/API/default paths, activation flags, shared/integration/plan directories, or other tracks. `model.py` track hash equals integration hash `7eef5dec5c6ea9880e96bff48bdad1b8912bd086070bfa034771fb0787a74a34`.

### Key module APIs (`ml_counts_oof`)

- **Versions:** `MODULE_VERSION/CANDIDATE_VERSION="goal-corrective-a09c-counts-oof-1"` / `"goal-corrective-a09c-count-oof-1"`, `FOLD_ARTIFACT_VERSION="goal-corrective-a09c-fold-count-artifact-1"`, `ARTIFACT_KIND="goal-corrective-a09c-fold-count-oof-artifact-1"`, `BUNDLE_VERSION="goal-corrective-a09c-count-oof-bundle-1"`, `BUNDLE_KIND="goal-corrective-a09c-fold-count-oof-bundle"`, `DISPERSION_PROTOCOL_VERSION="goal-corrective-a09c-earlier-oof-dispersion-1"`, `TUNING_VERSION="goal-corrective-a09c-earlier-oof-tuning-1"`, `SYNTHETIC_EVIDENCE_KIND="synthetic_fixture_only_not_real_oof"`.
- **Exposure:** `normalize_exposure_fixtures`, `validate_shared_exposure_for_case`, `build_a09c_synthetic_exposure`.
- **Evidence/rows:** `classify_count_outcome`, `extract_verified_opportunity_exposure`, `outcome_has_opportunity_evidence`, `resolve_training_label_snapshot`, `_select_training_rows`.
- **Fold plan/cutoffs:** `fold_static_fit_cutoff`, `build_fold_plan`.
- **Earlier OOF tuning/dispersion/calibration:** `run_earlier_oof_tuning`, `_inner_oof_splits`, `_prepare_inner_split`, `_fit_predict_inner_stat`, `_rare_event_metrics`, `_rare_event_calibration`.
- **Fit/model:** `fit_fold_count_head`, `FoldCountHeadModel` (subclass of `ml_counts.CountHeadModel`; `predict_counts`, `predict`, `save_artifact`, `load_artifact`, `artifact_payload`, `fold_summary`, `component_descriptor`), `load_fold_artifact`, `save_fold_artifact`, `verify_fold_artifact`.
- **Runner/bundle/eval:** `fit_fold_count_oof_bundle`, `write_fold_bundle`, `verify_fold_bundle`, `load_fold_bundle`, `select_fold_for_case`, `evaluate_fold_model`.
- **Fixture/input/CLI:** `build_synthetic_fold_fixture`, `build_synthetic_fold_contract`, `write_count_oof_input`, `load_count_oof_input`, `cli_command`.
- **CLI (additive experimental/inactive):** `python -m fantasy_projections ml fit-counts-oof|verify-counts-oof|predict-counts-oof ...` (see `--help`; `fit-counts-oof` supports `--input` dataset dir/JSON, optional read-only `--db` revision store, `--exposure`, `--output-dir`, `--folds`, `--scoring`, `--earlier-oof-folds`, `--exposure-samples`, `--exposure-fallback`, `--hgb-grid`, `--shape-grid`, `--max-iter/--max-leaf-nodes/--min-samples-leaf`, `--no-tune-hgb`, `--opportunity-min-rows`, `--synthetic-fixture`, `--allow-non-authoritative`, `--include-provisional-diagnostic`, `--fixed-execution-timestamp`, `--generated-at-utc`, `--allow-blocked`, `--output`).

### Model/training design delivered

- **Original rate/count model:** exposure-weighted Poisson HistGradientBoosting per-minute rate heads (`target = count / positive_minutes`, `sample_weight = positive_minutes * caseWeight`), role-pooled Gamma-Poisson fallback and Gamma-Poisson/NB2 dispersion; six separate heads only (`oreb`, `dreb`, `ast`, `stl`, `blk`, `tov`), no `reb`/`trb` head; rebounds computed `oreb + dreb` in box output.
- **Strictly earlier evidence only:** fold plan from A01b corrected split manifest; training labels from as-of-cutoff revision snapshot; cases must have origin and every input provenance timestamp strictly before fold cutoff; positive verified-played minutes and complete canonical A16a box line required; per-outcome case weights recomputed `1/eligible_origins` summing to 1; DNP/zero-minute/missing/corrupt/non-regular/provisional and late revisions/cases excluded with counted reasons. Fit manifest records cutoff/boundary, training outcome IDs/date range, max input availability, calibration and all artifact role cutoffs bounded by fold cutoff.
- **Earlier-OOF dispersion/tuning/fallback:** within each fold's already-available training labels, deterministic chronological expanding-window inner OOF folds are constructed only from earlier target dates; each inner fold's cutoff is strictly before its earliest validation origin, inner training rows require origins/inputs/revisions known before that inner cutoff, and validation labels are known by the fold cutoff. HGB grid selection uses weighted Poisson count log score; per-stat dispersion shapes and boosted-vs-role-pooled fallback are selected on earlier-OOF mixture count log score with shrinkage (`mc.select_dispersion_grid`), recording exact split dates/cutoffs/outcome hashes/exposure source/counts. If fewer than 2 distinct training dates exist, explicit fallback `no_earlier_oof_observations_default_poisson` (`pooledShape="inf"`, role-pooled fallback) is recorded.
- **Rare-event calibration:** earlier-OOF analytic mixture `P(1+)`/`P(2+)` calibration diagnostics per stat (predicted vs observed, weighted Brier/log-loss, reliability bins, `P2+ <= P1+` assertion); prediction per-stat metadata includes analytic `predictedP1Plus`/`predictedP2Plus` alongside empirical draw summaries; validation evaluation reports out-of-sample rare-event metrics. Validation outcomes are never used for fitting/calibration.
- **Opportunity models:** strict verified opportunity extraction requires `opportunityVerified=True`, positive exposure, and (unless intentionally non-strict) explicit non-date-only availability timestamp at/before fold cutoff; opportunity evidence preferred from as-of snapshot, then supplied/outcome opportunity records whose availability timestamp is still strictly checked against cutoff. Per-stat heads fit count-per-opportunity exposure plus optional denominator-per-minute forecast; case inference uses opportunity only when case pregame opportunity evidence/denominator forecast is available, otherwise retains the per-minute head with explicit `opportunity_available=false`/`opportunity_used=false`/`per_minute_fallback=true`/reason and dataset-level `opportunityTableAvailable`/`reason`/`perMinuteFallbackRetained`. Empty opportunity table produces `opportunity_table_empty_per_minute_fallback`; `tov` has no verified opportunity denominator and always retains per-minute fallback.
- **Inference/output contract:** consumes A09a shared sampled minutes; count draws deterministic int64 nonnegative with stat-specific RNG streams (`STAT_STREAM_TAGS`); `assemble_box_fields` rejects caller injection of owned count/rebound fields; complete coherent box lines, aligned `minutesDraws`/`scenarioIds`, A16a/Decimal scoring via `sl.score_box_arrays`; `mr.validate_candidate_output` compatible under primary/alternate/minute weights; official Out/Doubtful override returns coherent all-zero `official_status_zero`; stale/invalid/missing-exposure cases return structured excluded outputs with no draws.

## 3. Verification commands and results

All commands ran from the A09c track with pinned venv/thread caps and external cache prefix.

| Check | Command / scope | Result |
| --- | --- | --- |
| Syntax | `python -m py_compile fantasy_projections/ml_counts_oof.py fantasy_projections/test_ml_counts_oof.py fantasy_projections/__main__.py` | **PY_COMPILE_OK** |
| A09c targeted suite | `python -m unittest fantasy_projections.test_ml_counts_oof -q` | **Ran 26 tests in 47.273s — OK** |
| Full merged suite | `FANTASY_PROJECTIONS_BASELINE_DB=<baseline DB> python -m unittest $(ls fantasy_projections/test_*.py \| sed 's#/#.#g; s#\.py$##')` | **Ran 1004 tests in 699.320s — OK (skipped=2)** (baseline 978 + 26 A09c; 2 skips are the pre-existing optional stale-legacy real-head artifact tests). Temp log SHA-256 `30685c88d3140bbbc7309234a60de17d8eebcfd46bb86373d94e7a46cad0f404` (removed with `/tmp/opencode/a09c-*` cleanup). |
| Fixture checksums | `(cd fantasy_projections/fixtures/a09c && sha256sum -c SHA256SUMS)` | **README.md OK; synthetic_fold_contract.json OK** |
| Fixture artifact checksums | `(cd implementation/fixtures/a09c_fixture_artifacts && sha256sum -c SHA256SUMS)` | **19/19 entries OK** (`ARTIFACT_SHA_OK`) |
| Patch apply check | `git apply --check` + `git apply` on a fresh integration-source copy in `/tmp/opencode/a09c-apply-check`; `diff -rq` vs track | **APPLY_OK; matched track byte-for-byte** (only two harmless whitespace warnings in test file trailing space/EOF blank line) |
| Integration source manifest | `(cd <integration>/implementation && sha256sum -c integration-source-manifest-20261222T132741Z.sha256)` | **OK**; integration untouched |
| Baseline DB/manifest | `sha256sum data/player-projections.sqlite3`; `(cd <baseline> && sha256sum -c MANIFEST.sha256)` | DB `28b9d07a...` unchanged before/after; manifest 124/124 OK |
| Main DB | `sha256sum /home/aether/Documents/fantasy/fantasy-projections/data/player-projections.sqlite3` | `9db32d97...` unchanged |
| Caches/temp | `find . -name __pycache__ -o -name '*.pyc' -o -name '*.rej' -o -name '*.orig'` | empty; `/tmp/opencode/a09c-*` removed after verification |

Targeted acceptance tests (26) cover every required area: earlier-only fold fit/cutoff/leakage rejection; positive-minute exposure/DNP/corrupt box/zero counts; weighted count/rate training metadata and per-outcome weight sums; earlier-OOF dispersion protocol strict-before-cutoff, later-outcome mutation invariance, no-OOF fallback and rare-event P(1+)/P(2+) calibration math; integer bounds/separate rebounds/box identities; deterministic draws/seeds/stream independence/order independence/artifact byte reproducibility; scoring rules/ties/negative/bonuses/Decimal rounding/points-assists arithmetic; opportunity empty-table per-minute fallback, verified opportunity heads/usage/case fallback, cutoff/date-only/unverified rejection; artifact verify/tamper/version/legacy/placeholder/stale-feature rejection and origin/outcome-overlap validation; bundle write/verify/tamper/legacy/authoritative rejection; synthetic six-fold A09a exposure integration and selection/coverage; CLI help/fit/verify/predict/blocked-run behavior; missing exposure and non-authoritative blockers.

## 4. Synthetic fixture artifacts (clearly synthetic-only, NOT real OOF)

- **Contract fixture package:** `fantasy_projections/fixtures/a09c/` (`synthetic_fold_contract.json` `03e31473...`, `README.md` `af2f8cbd...`, `SHA256SUMS` `ce7acea2...`). `syntheticOnly=true`, `notRealEvidence=true`, `notRealOof=true`, `evidenceKind=synthetic_fixture_only_not_real_oof`; builder content hash `aa0a1813f12d911852f88ececab675802a89460803be1d0ac6034082e0b03d6a`; exposure fixture content hash `6f0e4e2be02dbac9e6efb306e44dc7aca4f8c21adadc27086e69b694e70a1c62`.
- **Working fixture fold-artifact bundle (excluded from patch; durable in track):** `implementation/fixtures/a09c_fixture_artifacts/`
  - `bundle_manifest.json` 407,780 bytes raw SHA-256 `718969c8380af6a6c00b760a184ee578a8920650084af04593df7be8fd2dd3e1`; self-hashed canonical `manifestSha256` `9f25653ec27489bcf5410b70835a9a3dfb3f75dd98c024b7192ea48df2f0fcb2`; `status=fitted`, `artifactCount=6`, `foldCount=6`, `syntheticOnly=true`, `notRealOof=true`, `evidenceKind=synthetic_fixture_only_not_real_oof`.
  - `SHA256SUMS` 1,683 bytes raw SHA-256 `2f4a39e907f3783b4f9a3c2fdd2a3e9816caf0e8093fbec9efffa5e1c0a347cc` (19 listed files OK); README beside bundle: `implementation/fixtures/a09c_fixture_artifacts_README.md` SHA-256 `d900b7730d6ebd4d96ece508432537b22d38db2b1c702e9e140d8f54810483a8`.
  - Per-fold artifact raw manifest-file / canonical manifest / fit-manifest SHA-256:
    - fold 1: `37bde8e3c987a07361ba7a00462af334b47d4e68a7a309796e2f6fb7500491f2` / `b96a0d47d11ce9f675e4f0b28384d92ca425bdea8be59a530a66037862b94de9` / `7bb028780ac8282737800aa8c7c80818bf39e54efced023e40ee5978efbae1c5`
    - fold 2: `e3c5e869848254bc523520376f717efa435952d0d6a13e8498a308f37fa3de39` / `3b3d9cf3a18a40b445591399450055c30a3d53bb21dc9a421d3cb8cf7d331dd1` / `59883ea1fa572ef5316cce914ac252b1094c569dd34484d2bb25de9d5b118c38`
    - fold 3: `847bf4174b1db15ca2564c12cdcf40435914911a94bacc14b89e8f116d134dd1` / `f8d9cf43b9d79c2454f466af8e0d4816db44ee3504320e026de5bbb4621143ca` / `b85611ce9a67daab479b743c0ca67e75cac1426101720f29452b27bdbf05ff7b`
    - fold 4: `2cddcef32df56ebd59a708230a12659960cbe43d8beb76c9dcb066bc4bb4f440` / `610be3f2c1b67af8c99d26bcd97b9a361c6af5e78517dcf5e846df526a9a7d4a` / `0bf7b6ab72c6ca1756a6060e081a1884203cc48cae6cd4d8d7521a522472be89`
    - fold 5: `9b1d3c3780f5991571e6b5b474ae02833238a5124b5738958b4f57d71a02eefe` / `f1ccee23073739073e877eafb4db158ab0bb852ac5c4ea351e2c821b16b47d32` / `23df68678f8de093c4b7b59d92f5992f03d88efc4e120d5da6c2790f10991343`
    - fold 6: `4e1ad963378a71a23d116d9e61975951efcd47bdb84a2798914abe1e41e9b807` / `2aa05df136b30c0474b7698e2910c59f9aa076f0455c748dce9293ae194eb55f` / `a227d09a1e7dab8171d424516ddc0ae0bf86301a472259d4ed7ed0229a9263e5`
- **Synthetic per-fold coverage/counts** (tiny contract-fit settings `max_iter=2`, `min_samples_leaf=2`, single grid `max_leaf_nodes=3/min_samples_leaf=2`, shape grid `(2,10,inf)`, `earlier_oof_folds=2`, `draw_count=8`, fixed timestamps, `synthetic_only=True`; not tuned/performance evidence):
  - folds 1–6 training outcomes/cases: 14/42, 18/54, 24/72, 30/90, 50/150, 54/162; all strictly earlier statically cut off at `2025-12-25T11:59:59.999999+00:00`, `2026-01-22T11:59:59.999999+00:00`, `2026-02-19T11:59:59.999999+00:00`, `2026-03-19T11:59:59.999999+00:00`, `2026-09-24T11:59:59.999999+00:00`, `2026-10-22T11:59:59.999999+00:00`.
  - Each fold evaluated 18/18 synthetic validation cases (18 cases = 3 target dates × 2 players × 3 lead origins; all component validations passed, integer bounds and strict scoring/ties validated, rare-event metrics finite); empty opportunity table => all six stats explicit per-minute fallback; modes varied by fold (e.g., fold 1 `oreb/stl/tov` boosted + `dreb/ast/blk` role-pooled earlier-OOF fallback; fold 5/6 `blk` boosted after earlier OOF evidence). Synthetic contract coverage only.

## 5. Real-data coverage and explicit blockers (checkpoint 3)

No real OOF export was produced: checkpoint 3 explicitly prohibits fitting final candidates on unfrozen/non-authoritative data, and the genuine authorized inputs are absent. Read-only probe on a temp copy `/tmp/opencode/a09c-db/player-projections.sqlite3` (copy hash `28b9d07a...`; removed after probe; baseline unchanged) using our own module and read-only SQL found:

- DB tables: `appearances=42,546` (35,084 nonblank `known_from`, all DNP/other 7,462 blank), `appearance_revisions=70,010` (34,926 nonblank/35,084 blank), `opportunity_features=0`, `schedule_revisions=0`, `team_game_revisions=0`, `snapshots=10`.
- Revision store digest `44ef979c36818c966ded3b745bf56327099964eb5aa5d637fcccb667332c2066`; `resolve_training_label_snapshot(..., require_authoritative=True)` at fold static cutoffs returned **0 included authoritative outcomes** and `authoritative=false`, `maxInputAvailability=null` for fold-1 (`2025-12-25T11:59:59.999999+00:00`: candidates 11,668, diagnostic resolved 11,532, diagnostic cohort 9,666, unavailable revisions 136), fold-4 (`2026-03-19...`: candidates 27,237, diagnostic resolved 27,028, diagnostic cohort 22,479, unavailable 209), fold-6 (`2026-10-22...`: candidates 32,720, diagnostic resolved 32,652, diagnostic cohort 26,971, unavailable 68). All recorded `known_from` timestamps are the bulk 2026-12-16+ imports, after every historical fold cutoff; blank rows are non-authoritative date-level approximations.
- Consistent with checkpoint-3 freeze: `a17b_restored_db_coverage.json` records under active primary weights 21,628 authoritative scorable played rows vs 13,456 provisional-summary-only due unverified discipline (819 nonzero/12,637 zero-filled), history revisions 43,121 authoritative/26,889 provisional; no authoritative origin roster/schedule revisions; no historical closing/advanced/opportunity/injury/final-status/posted-total archive; full A12b 127,638-case/42,546-outcome files absent and diagnostic retrospective fallback only (not PIT).
- **Exact expected inputs for a frozen authoritative run** (also embedded in bundle/contract `expectedInputsForAuthoritativeRun`):
  1. A01b corrected dataset (`pit-ml-features-2` / `origin-only-feature-contract-1`) with origin-valid `inputProvenance` strictly before each fold static cutoff.
  2. A13a `appearance_revisions` with recorded authoritative `known_from` timestamps for played outcome labels available at each fold cutoff (provisional unverified-discipline rows excluded from authoritative fit or explicitly diagnostic non-authoritative only).
  3. A05/A09a shared sampled minutes exposure fixtures (`shared-exposure-1` + A05 physical bounds) for earlier-OOF and fold cases.
  4. Optional origin-valid verified opportunity rows/features available at/before each fold cutoff; when absent, per-minute heads are retained explicitly (as in all synthetic fixture bundle artifacts and real DB with `opportunity_features=0`).
- **Expected command shape after genuine data is frozen** (must not be run on non-authoritative/current restored DB as a final fit):

```bash
# From a read-only copy of the authoritative DB / frozen corrected dataset:
PY=/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
"$PY" -m fantasy_projections ml fit-counts-oof \
  --input <frozen_corrected_dataset_dir_or_bundle.json> \
  --db <read_only_authoritative_db_copy.sqlite3> \
  --exposure <a09a_shared_sampled_minutes_exposures.json> \
  --output-dir <fold_count_oof_bundle_dir> \
  --scoring primary --folds all --opportunity-min-rows 8 \
  --output <fit_summary.json>
"$PY" -m fantasy_projections ml verify-counts-oof --bundle <fold_count_oof_bundle_dir> --require-authoritative
```

On the checkpoint-3 restored DB this command fails closed (`a09c_fold_fit_blocked` / `no_eligible_training_rows`, zero authoritative rows) rather than fabricating labels or reusing legacy v1 artifacts/later folds.

## 6. Limitations and handoff notes

- **No real OOF evidence:** all six fold artifacts in `implementation/fixtures/a09c_fixture_artifacts/` are synthetic contract fixtures with tiny HGB settings, not tuned real models or predictive evidence; they must never be cited as real OOF or release-gate evidence.
- **A09a handoff dependence:** A09a track implementation was not present/integrated at implementation time; A09c implements against the frozen `shared-exposure-1` + A05 physical-bounds contract and ships synthetic A09a-compatible exposure fixtures/tests. A09d must pass real A09a shared sampled minutes fixtures per case; malformed/mismatched exposure raises before model calls and missing exposure fails closed with `missing_shared_exposure` unless explicit generated fallback is opted in (never default).
- **Opportunity evidence:** real DB `opportunity_features` is empty; opportunity heads are implemented/tested only on synthetic verified origin-valid evidence. Any future authoritative opportunity rows must carry explicit origin-valid availability and verification; absent/forecast-unavailable cases retain per-minute heads with explicit provenance. No opportunity data was fabricated.
- **Dispersion/tuning cost:** default earlier-OOF grid uses `mc.HGB_TUNING_GRID` and `SHAPE_GRID`; real runs can configure grid/max_iter; folds with <2 distinct training dates or insufficient rows explicitly fall back to Poisson/role-pooled dispersion without peeking at later data.
- **Pre-existing full-suite skips:** 2 skips are the optional stale legacy `pit-ml-features-1` real-head artifact tests; no A09c test is skipped.

## 7. Patch, apply and integration instructions

- **Focused patch (integration-source-relative, own source/tests/fixtures only):**
  `implementation/goal-corrective-a09c-patch-20261222T175429Z.diff`
  (360,123 bytes, 6 files / 7,229 insertions, SHA-256 `63556eb53a7d0390c20212e104d95f081cce8b594df0b6791de6d6bd58996bec`; excludes implementation reports/artifacts, data, caches).
  Includes `fantasy_projections/__main__.py`, `ml_counts_oof.py`, `test_ml_counts_oof.py`, `fixtures/a09c/{README.md,synthetic_fold_contract.json,SHA256SUMS}`.
- **Coordinator apply:**
  ```bash
  cd <integrated source tree>
  git apply --check /path/to/goal-corrective-a09c-patch-20261222T175429Z.diff
  git apply /path/to/goal-corrective-a09c-patch-20261222T175429Z.diff
  ```
  Verified on a fresh copy of the frozen integration source: applies cleanly and matches the track byte-for-byte. No prior assignment files are duplicated/reverted.
- **A09d (real-head composition/export):**
  - Load bundle via `verified = ml_counts_oof.load_fold_bundle(bundle_path)` (or per-fold `load_fold_artifact(path, origin=..., target_date=..., evaluated_outcome_ids=...)`); never use synthetic bundles for real gates (`require_authoritative=True` rejects them).
  - For each case select fold artifact with `fold, model = select_fold_for_case(verified["models"], case)` (or enforce fold/membership manually); all fitting is strictly earlier than the fold static cutoff and validation-period outcomes are not in fit manifests.
  - Supply A09a shared sampled minutes fixture to `model.predict_counts(case, exposure, seed=seed, scoring_weights=...)` or `model.predict(..., metadata={"exposure": exposure})`; use `model.component_descriptor()` and output `fitManifest`/`sourceVersions` to build component bundles; validate component outputs with `mr.validate_candidate_output(..., allow_rescore=True)` under primary/alternate/minute configurations; counts are `oreb/dreb/ast/stl/blk/tov` only — compose with A09b shooting/base fields through `mc.assemble_box_fields` (never pass owned counts/rebounds in base fields); reb computed `oreb+dreb`; use aligned `minutesDraws` for scoring/exposure.
  - Preserve per-stat `opportunity_available`/`opportunity_used`/`per_minute_fallback`/reasons, `artifactFlags` (`syntheticOnly`, `notRealOof`, `authoritative`, `evidenceKind`) and fit/artifact cutoffs in A09d exports/arm reports.
- **A10a/A10b (validator/ensemble):**
  - Consume fold artifact/bundle fit manifests, canonical manifest hashes, feature/scoring versions and `component_descriptor()` fields; ensure A09d component bundles use current `part2-task8-component-bundle-2`, corrected `pit-fit-manifest-1` with artifact role cutoffs and `outOfFold=true`.
  - Do not persist raw draws in manifests; use bundle/SHA256SUMS for artifact identity and validation summaries for coverage; reject synthetic/diagnostic bundles for authoritative packages until genuine frozen data is available.
- **No activation/default changes:** all A09c paths remain experimental/inactive; no default forecast/scoring/constraint/refresh/retention behavior changed.

## 8. Cleanup

All temporary `/tmp/opencode/a09c-*` directories/files (DB copy, patch work/apply-check, bytecode caches, test log) were removed after verification. Baseline DB/manifest, main DB, integration source/tree, shared/plan directories and other tracks were not written. Track contains only owned source/tests/fixtures, synthetic fixture artifact bundle/README, this report and the focused patch.
