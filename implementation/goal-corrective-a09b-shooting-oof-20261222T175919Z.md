# A09b — Shooting head OOF (fold-specific boosted attempts/conversion + earlier-OOF dispersion)

- **Assignment:** corrective goal **A09b — Shooting head OOF** in [`plan/corrective-audit/component-heads-and-composer.md`](../../../../plan/corrective-audit/component-heads-and-composer.md) (row A09b; active schedule entry in [`plan/next-model-improvements.md`](../../../../plan/next-model-improvements.md)).
- **Track (only writable area):** `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-a09b-20261221-022627`
- **Frozen integration source (read-only):** `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-track-merge-goal-corrective-20261221-022627` — `sourceTreeHash=1162d4f84a34a7f002d748fbe95eab47df82f779afda7e621c203090c12f8be8`, integration-source-manifest SHA-256 verified OK (`c38fded880a34820906b9a3c1630a084a5ade4e8cb433bd927fd28e8f41902f4`); checkpoint 3 freeze bundle verified unchanged (read-only).
- **Baseline DB (read-only):** SHA-256 `28b9d07a1a2c5fe6a1c858c5ba2374b116fd650cbea5a48286b108bc3926a1c7`; main raw DB unchanged `9db32d971b175486f56f3b6ee711ff2df8b60e0a9b5e7d18ce0d271f95474a03`.
- **Pinned Python:** `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python` with `OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2`.
- **Report UTC stamp:** `2026-12-22T17:59:19Z` (`20261222T175919Z`).
- **Status:** A09b implementation, synthetic fixtures/artifacts, tests, CLI and handoff patch complete. **No real fold artifact was fitted/exported:** the restored baseline has zero authoritative training-label revisions before every historical fold cutoff (probe below), so real OOF export remains explicitly blocked under checkpoint-3 authorization. Nothing was activated; default forecast/scoring/constraints/schema/DB were not changed; baseline/main/shared/plan/integration were not written.

## 1. Scope and deliverables

Delivered the corrected fold-specific shooting head pipeline on top of the frozen integration contracts:

1. **Fold-specific fitting/calibration runner** in `ml_shooting.py`: for every rolling fold 1–6, fit boosted weighted Poisson attempt heads (`fg2`, `fg3`, `ft`) and weighted logistic conversion heads using only the corrected A01b as-of-fit training label snapshot known at that fold's static fit cutoff and training cases whose origins/input provenance strictly precede the cutoff. Disabled/DNP/provisional/unknown/non-regular/invalid rows are never authoritative training data; zero-attempt positive-minute observations are retained.
2. **Earlier out-of-fold Gamma/Beta dispersion calibration:** for fold `f`, dispersion selection uses only earlier rolling folds' OOF predictions whose models were fitted strictly before those earlier validation origins and whose outcome labels were known at `f`'s fit cutoff and case origins precede it. Fold 1 has no earlier OOF and records explicit Poisson/Binomial defaults with reason `no_earlier_out_of_fold_observations_known_at_fit_cutoff`; folds 2–6 select finite Gamma/Beta dispersion from earlier OOF only. No current/later fold outcome is inspected.
3. **A09a inference seam:** consumes A09a-compatible `shared-exposure-1` fixtures or compact exposure draw payloads (`minutesDraws`/`gameMinutes`, physical regulation/overtime split) through `ml_minutes.validate_minutes_exposure` (A05 bounds/profiles), preserving scenario IDs and exact fractional/OT sampled minutes. **No independent minutes sampler**; missing/impossible/mismatched exposure or repeated-lead-origin confusion is rejected.
4. **Fold-specific artifacts/export:** per-fold `a09b-shooting-fold-artifact-1` artifacts through the shared A01a/A06 v2 hashed artifact contract (`artifact_manifest.json`, `payload.json`, hashed`models.pkl`), plus `oof_manifest.json`, raw-file `SHA256SUMS`, compact per-case distribution records and deterministic gzip draw lines for A09d/A10. Deterministic draw streams remain the pinned stream contract `sha256(version|seed|shotType|stage)`; attempts/makes are conditional on shared exposure minutes; zero attempts and exact `pts = 2*fg2m + 3*fg3m + ftm = 2*fgm + fg3m + ftm` identities are retained.
5. **Synthetic fixtures + tests/CLI:** deterministic synthetic fixture package (`syntheticOnly=true`, `notRealEvidence=true`), synthetic fold artifacts/predictions clearly labeled non-real, new acceptance module `test_ml_shooting_oof.py` (17 tests), and CLI commands `shooting-fold-oof` / `shooting-fold-predict`.

### 1.1 Changed/added source, tests and fixtures (in focused patch)

| File | SHA-256 | Change |
| --- | --- | --- |
| `fantasy_projections/ml_shooting.py` | `8f0675d8a6f34a6d8ed49009d0b499fa6a112e49405e2fc9db4e70d26190b6e8` | A09b constants; A09a exposure seam (`load_a09a_exposure_package`, `normalize_a09a_exposure`, `resolve_a09a_exposure`, `_exposure_candidate_for_case`, `_exposure_identity_matches`); fold artifact constructor/load/save support (`FOLD_ARTIFACT_VERSION`, `_rolling_fold_spec`, `_canonical_fold_window`, `load_fold_shooting_artifact`, `load_fold_shooting_artifacts`); fold runner + earlier-OOF calibration (`fit_shooting_folds`, `fit_shooting_folds_dataset`, `_collect_earlier_oof_calibration`, `_default_oof_calibration`); compact distributions/prediction export (`compact_shooting_distribution`, `export_shooting_oof_artifacts`, `export_fold_predictions_package`); CLI branches for fold OOF/predict. Legacy Part II task 5 `ShootingHeads`/artifact behavior and version constants unchanged. |
| `fantasy_projections/__main__.py` | `67322dd9b400e65180d42082569f06249c1705799cfd8acf1fed642ee37f7616` | Additive lazy `ml shooting-fold-oof` and `ml shooting-fold-predict` parsers; no top-level experimental imports; dispatch unchanged (routes shooting-* lazily through `ml_replay.cli_command`). |
| `fantasy_projections/test_ml_shooting_oof.py` | `a5b7e3f6005dd3a218c13dbcaf0e68d0e9beedb6d9d985c2415ed4ef002e18dc` | 17 A09b acceptance tests (fold membership/cutoff/leakage, future-revision invariance, evidence/provisional/zero-discipline statuses, fallback/official-zero outputs, weighted Poisson/logistic training, positive-minute/zero-attempt/exact points, scoring minute configs/ties/negative/bonuses, earlier-OOF Gamma/Beta calibration, A09a exposure seam/determinism, artifact roundtrip/version/tamper rejection, CLI+fixture integration and non-authoritative blocker). |
| `fantasy_projections/fixtures/a09b/synthetic_fold_oof_fixture.json` | `6d5897451b16a7b95ef4c08eeea1cff42579c21a394cd437823469838a4a0533` | Synthetic 6-fold contract fixture (48 pre-fold-1 training outcomes, 105 fold-1 validation outcomes for earlier-OOF dispersion, 6 validation outcomes for each of folds 2–6 with repeated lead origins, excluded DNP/provisional/non-regular rows, feature sets/case specs). |
| `fantasy_projections/fixtures/a09b/a09a_synthetic_exposure_package.json` | `e92dd1192272c605ca2eb5727ef86830e31b7e1ccbcd58cdae58d13fb7233be6` | Synthetic A09a-compatible `shared-exposure-1` package (2 selected validation cases/fold, fractional minutes, overtime, period profiles, explicit fallback draw, deterministic scenario IDs/seed). |
| `fantasy_projections/fixtures/a09b/README.md` | `50534700c8d11f58bd91b3a486fbc917cbeacd739556fc62c16729008834bacf` | Synthetic-only warning/contract summary. |
| `fantasy_projections/fixtures/a09b/SHA256SUMS` | `6fe8d6e15cde015d38b1df922e85c2aa6c03ee39fd0ead16de98c861f92e4f9c` | Raw-file checksums for fixture package (verified OK). |

**Focused patch (against frozen integration source, excludes implementation reports/artifacts/data/caches):**
`implementation/goal-corrective-a09b-patch-20261222T175919Z.diff`
- 24,246 lines; SHA-256 `02bf28cc8f1dc58f9ca49ce45fb61a89fadb9c80c2c1e8fa80698d1e88169671`.
- Contains exactly the 7 files above; verified applying cleanly with `patch -p1` to a temp copy of the integration source (all 7 files byte-identical to track; only those files differ vs integration).

**Track-only generator (not in patch):**
`implementation/goal-corrective-a09b-fixture-generator-20261222T165915Z.py` (503 lines, SHA-256 `0d8020ec931eac6bf02542dcbcc05c4f2cb9380dfbc48044c043abb56b09ff95`) deterministically regenerates fixture files and synthetic artifacts.

### 1.2 Contracts and metadata exported

- Fold artifact payload `payloadVersion=artifactKind=a09b-shooting-fold-artifact-1`, `fold`, `foldWindow` (frozen rolling fold window), `fitCutoff`, `oofVersion=a09b-shooting-oof-1`, `artifacts`/`sourceVersions` with fold/window/cutoff/split-manifest/training-label-snapshot/feature/scoring/evidence identities, `fitManifest` + `fitManifestSha256`, `oofCalibration` (basis, sourceFolds, foldContributions, validation observations/outcomes, maxLabelAvailability, Gamma/Beta selections, full diagnostics, role shrinkage, defaults reason, `earlierFoldOnly=true`, `currentOrLaterFoldUsed=false`), `tuningMetadata` (frozen default/caller-supplied params, `selectionUsesOutcomes=false`, `selectionUsesLaterFolds=false`), `trainingMetadata`, `evidenceKind`, `syntheticOnly`, `notRealEvidence`, `deterministicOutputContract`, and explicit `dispersionBasis=earlier_out_of_fold_predictions_known_at_fit_cutoff`.
- Fold fit manifests use `pit-fit-manifest-1` with `modelVersion=a09b-shooting-fold-model-1`, `calibrationVersion=a09b-shooting-earlier-oof-dispersion-1`, `preprocessingVersion=a09b-shooting-fold-preprocessing-1`, all `FIT_ARTIFACT_ROLES` cutoffs (`calibration_transform`/`dispersion_reference` = max earlier-OOF label availability when OOF data exists, else fit cutoff), `authoritative=true` only when inputs are authoritative, and origin/fold/evaluated-outcome validation strictly before earliest validation origin.
- Artifact manifests remain `part2-task1-artifact-2` with hash-listed `payload.json`/`models.pkl`, canonical `manifestSha256`, and verified read-only load; legacy v1, placeholder, tampered, unsupported version/kind/fold/window artifacts reject.
- Prediction package `a09b-shooting-fold-predictions-1` records canonical identity, fold/foldInfo (outOfFold), case weight, cutoff/fit manifest/artifact hashes, A09a exposure seam report + minutes/regulation/overtime summaries, deterministic seed/seed rule, coverage/fallback/prediction outcome, compact field/shot distributions, strict-threshold probabilities, exact identity checks, and deterministic package hash; optional deterministic gzip draw lines store aligned shooting fields/minutes/scores for A09d.
- A09a exposure seam accepts direct `shared-exposure-1`, wrapper/envelope, package (`exposures`/`byCaseId`/`cases`/`scenarios`), and draw payloads; validates physical A05 bounds (`regulation <= 48`, `OT >= game-48`, `game=reg+OT`, period profiles), case identity (case-scoped even with repeated lead origins), draw count, scenario IDs and deterministic RNG metadata; deterministic regulation-only split is derived only for explicit `<=48` draw payloads missing split fields (above-48 without explicit OT rejects; never samples minutes).

## 2. Verification commands and results

All commands run from the track root with the pinned venv and thread caps unless noted.

| Check | Command | Result |
| --- | --- | --- |
| Compile | `PYTHONPYCACHEPREFIX=/tmp/opencode/a09b-pycache python -m py_compile fantasy_projections/ml_shooting.py fantasy_projections/__main__.py fantasy_projections/test_ml_shooting_oof.py` | **PY_COMPILE_OK** (no track `__pycache__`/`.pyc`) |
| New A09b tests | `python -m unittest fantasy_projections.test_ml_shooting_oof -q` | **Ran 17 tests — OK** (~24s) |
| Targeted existing + new | `python -m unittest fantasy_projections.test_ml_shooting fantasy_projections.test_ml_shooting_oof fantasy_projections.test_ml_scoring_line fantasy_projections.test_ml_candidate_fallbacks fantasy_projections.test_ml_scoring_adapters fantasy_projections.test_ml_components_real fantasy_projections.test_ml_replay fantasy_projections.test_ml_corrected_dataset fantasy_projections.test_ml_prediction_contract` | **Ran 150 tests in 50.953s — OK (skipped=2)** (same 2 optional stale-legacy-real-head skips as checkpoint 3) |
| Full merged suite | `python -m unittest $(ls fantasy_projections/test_*.py \| sed 's#/#.#g; s#\.py$##')` with `FANTASY_PROJECTIONS_BASELINE_DB=<baseline DB>`, `PYTHONDONTWRITEBYTECODE=1`, `PYTHONPYCACHEPREFIX=/tmp/opencode/a09b-pycache` | **Ran 995 tests in 692.297s — OK (skipped=2)** (0 failures/errors; 978 checkpoint-3 tests + 17 new; no regressions) |
| Fixture checksums | `cd fantasy_projections/fixtures/a09b && sha256sum -c SHA256SUMS` | README + exposure package + dataset fixture all **OK** |
| Synthetic artifact checksums | `cd implementation/artifacts/a09b/synthetic_fold_oof && sha256sum -c SHA256SUMS` | all files **OK** (4.2 MB artifacts; 6 fold artifacts + manifest + package + draws + README + SHA256SUMS) |
| Patch application | copy integration source to temp; `patch -p1 --dry-run` and `patch -p1 < patch` | exit 0; 7 patched files byte-identical to track; only those files differ vs integration |
| Fixture/artifact regeneration | `python implementation/goal-corrective-a09b-fixture-generator-20261222T165915Z.py --with-artifacts` | exit 0; folds [1..6] fitted; manifest/package hashes below |
| Baseline/main preservation | `sha256sum` before/after; baseline `sha256sum -c MANIFEST.sha256`; integration manifest `sha256sum -c` | baseline DB `28b9d07a…` unchanged (124/124 manifest OK); main DB `9db32d97…` unchanged; integration source manifest OK |
| Real-data blocker probe (read-only temp DB copy) | metadata probe script on `/tmp/opencode/a09b-probe/real/player-projections.sqlite3` (copy hash verified equal before/after; deleted) | all six folds authoritative=false / trainingOutcomeCount=0 (details §4); no real artifacts exported |

### 2.1 Fixture/artifact paths and hashes (synthetic-only, not real OOF)

Fixture package `fantasy_projections/fixtures/a09b/`: manifest/dataset `6d589745…0533`, exposure package `e92dd119…3be6`, README `50534700…bacf`, SHA256SUMS `6fe8d6e1…4f9c` (hashes in §1.1).

Synthetic artifact root `implementation/artifacts/a09b/synthetic_fold_oof/` (all `syntheticOnly=true`, `notRealEvidence=true`, `evidenceKind=synthetic_fixture_only_not_real_evidence`):
- `oof_manifest.json` raw SHA-256 `fcdb4ae35e87b9d8a0b96016bc0760d7f0f7c7b8056266f24b6d5d284d12bbf4`; deterministic manifest SHA-256 `a87751475f5107a4d52042784616fa7b19aad121a0b984cf2bd98978e95355f2`.
- `predictions_compact.json` raw SHA-256 `57f4d43cb843f0b27f791cc898bbc40ed36d82273f2f3b9afde57370f9ce4b90`; deterministic package SHA-256 `023ebc116e74d60a233c5b9d5dd3a8f46ed360bf426c679d03f33894c60b4550`; `predictions_draws.jsonl.gz` `53a5d781…069a`; `exposure_package.json` `e92dd119…3be6` (byte copy of fixture exposure package); `README.md` `b708dda8…0e24`; `SHA256SUMS` `c193300c…05a2`.
- Per-fold artifact hashes (`artifact_manifest.json` / `payload.json` / `models.pkl`):
  - fold_1: `6a9d4570…473e` / `cf1149d3…c75f` / `a72fc067…5caf`
  - fold_2: `c5803e64…288a` / `f507f594…6e8a` / `5f9dd986…ed92a`
  - fold_3: `71d65116…3bf1` / `7151da0f…9c32` / `513e62ca…4a4c`
  - fold_4: `58ed0888…4219` / `063a5da0…416a` / `4c7eb4dd…edc`
  - fold_5: `4f0fc6b0…afedcc` / `712389a8…9053` / `51671757…1274`
  - fold_6: `f5f243da…1a7` / `518cafee…ce43` / `88e12b91…9281`
  (full hashes/checksums in the artifact `SHA256SUMS`).

Track-only real metadata probe: `implementation/artifacts/a09b/real_blocker_probe.json` SHA-256 `a513329c5d574997113425e58b6705ab7dd3c22ebefdee2057ec356b700475fb`.

## 3. Synthetic per-fold coverage/counts (fixture-only; not real OOF)

All synthetic folds 1–6 fitted with all six heads actual boosted estimators (no fixture/placeholder heads, no head fallbacks). Each training outcome's included lead origins sum to weight 1; zero-attempt rows retained (8 zero-attempt outcomes/shot per fold training observations); 48 authoritative training outcomes before fold 1; 3 excluded rows (1 provisional unverified discipline, 1 DNP, 1 non-regular-season) excluded from authoritative training and recorded in evidence counts.

| Fold | Static fit cutoff (bounded by trainEnd) | Training outcomes | Training cases / eligible obs | Validation cases / outcomes | Earlier-OOF calibration source folds / obs | Selected Gamma / Beta | Fit manifest max input availability |
| ---: | --- | ---: | ---: | ---: | --- | --- | --- |
| 1 | `2025-12-31T23:59:59.999999+00:00` | 48 | 48 / 48 | 105 / 105 | defaults (no earlier OOF; reason recorded) | Pois ∞ / Bin ∞ | `2025-12-19T06:00:00+00:00` |
| 2 | `2026-01-28T23:59:59.999999+00:00` | 153 | 153 / 153 | 18 / 6 | `[1]` / 105 | Gamma 2.0 / Beta 20.0 (all shots) | `2026-01-17T06:00:00+00:00` |
| 3 | `2026-02-25T23:59:59.999999+00:00` | 159 | 171 / 171 | 18 / 6 | `[1,2]` / 123 | Gamma 2.0 / Beta 20.0 | `2026-02-11T06:00:00+00:00` |
| 4 | `2026-03-25T23:59:59.999999+00:00` | 165 | 189 / 189 | 18 / 6 | `[1,2,3]` / 141 | Gamma 2.0 / Beta 20.0 | `2026-03-11T06:00:00+00:00` |
| 5 | `2026-09-30T23:59:59.999999+00:00` | 171 | 207 / 207 | 18 / 6 | `[1,2,3,4]` / 159 | Gamma 2.0 / Beta 20.0 | `2026-04-11T06:00:00+00:00` |
| 6 | `2026-10-28T23:59:59.999999+00:00` | 177 | 225 / 225 | 18 / 6 | `[1,2,3,4,5]` / 177 | Gamma 2.0 / Beta 20.0 | `2026-10-16T06:00:00+00:00` |

- Fold 2–6 calibration selection uses earlier-OOF only (source-fold contributions verified by outcome-ID hash in tests; fold 1 contribution = fold-1 validation labels known at cutoff); fold cutoff and calibration cutoffs are strictly before each fold's earliest validation origin. Future-revision correction tests confirm earlier folds' fit manifests and draw streams do not change when a later-known correction is added.
- Synthetic prediction package: 12 predicted validation cases (2 selected exposure cases per fold); **6 usable + 6 explicit `exposure_fallback`** (one fallback draw in the second selected exposure per fold); 183 other validation cases had no A09a exposure fixture in the synthetic package and are recorded as `missingExposureCaseCount=183` rather than fabricated; 16 aligned draws/case; all identities/exact-points/minutes-alignment checks pass; repeated CLI runs produce byte-identical package and deterministic gzip draw lines.

## 4. Real-data coverage / explicit blockers (restored baseline copy, read-only probe)

Probe: byte copy of frozen baseline DB (SHA-256 verified equal before probe, temporary copy deleted), `mf.OutcomeRevisionStore` + `mf.build_training_label_snapshot(require_authoritative=True, scoring_weights=primary)` at each A01b rolling-fold static cutoff. Inventory: appearances 42,546; appearance_revisions 70,010; team_games 3,224; schedule_revisions 0; team_game_revisions 0; closing_evidence/opportunity/advanced/role_events 0; snapshots 10; nonblank appearance known_from only `2026-12-16T11:25:07..12:30:02+00:00` (all after every historical fold cutoff); 35,084 appearance_revisions rows blank known_from.

| Fold | Static fit cutoff | Candidate outcomes in window at cutoff | Diagnostic resolved (excluded) | Unavailable revisions | Authoritative training outcomes | Blocker |
| ---: | --- | ---: | ---: | ---: | ---: | --- |
| 1 | `2025-12-25T11:59:59.999999+00:00` | 11,668 | 9,666 | 136 | **0** | `non_authoritative_training_labels` |
| 2 | `2026-01-22T11:59:59.999999+00:00` | 17,278 | 14,250 | 213 | **0** | same |
| 3 | `2026-02-19T11:59:59.999999+00:00` | 21,590 | 17,770 | 264 | **0** | same |
| 4 | `2026-03-19T11:59:59.999999+00:00` | 27,237 | 22,479 | 209 | **0** | same |
| 5 | `2026-09-30T23:59:59.999999+00:00` | 32,167 | 26,649 | 0 | **0** | same |
| 6 | `2026-10-22T11:59:59.999999+00:00` | 32,720 | 26,971 | 68 | **0** | same |

**Exact missing inputs for real frozen export:** authoritative historical `appearance_revisions`/`appearances` recorded `known_from` timestamps before each fold cutoff (currently blank/date-level or bulk-imported after every historical origin); origin-valid authoritative pregame case `inputProvenance` (schedule/team/scoring/history evidence; schedule/team-game revisions currently 0); complete verified-played regular-season box lines with verified required discipline under active scoring weights (13,456/35,084 rows provisional-only under primary weights); A09a shared `shared-exposure-1` per-fold exposure fixture/draw artifacts for inference.

**Expected commands once authoritative data is available (no real export was run):**
```bash
# 1) read-only corrected dataset build (A01b/A12b)
PY -m fantasy_projections ml build-corrected-features \
  --db <restored_read_only_db_copy> --start 2025-10-21 --end 2026-11-30 \
  --fit-cutoff 2026-10-22T11:59:59.999999+00:00 --output <immutable_dataset_dir>
# 2) fold-specific shooting OOF fit/export (fails closed to recorded blockers if labels are non-authoritative)
PY -m fantasy_projections ml shooting-fold-oof \
  --input <immutable_dataset_dir> --db <restored_read_only_db_copy> \
  --scoring primary --artifact-root <artifact_root> \
  --output <oof_manifest.json> --evidence-kind <real_authoritative_evidence_kind>
# 3) predictions consuming A09a exposure artifacts (no independent minutes sampler)
PY -m fantasy_projections ml shooting-fold-predict \
  --input <immutable_dataset_dir> --artifact-root <artifact_root> \
  --exposure-package <a09a_exposure_package.json> --scoring primary \
  --output <predictions_compact.json> [--draws-output <draws.jsonl.gz>]
```
When run on non-authoritative data (verified via CLI test), `shooting-fold-oof` exits 0 with `fitFolds=[]`, `blockedFolds=[1,2]`, `blockerSummary.non_authoritative_training_labels`, writes `oof_manifest.json` with blockers and **no** `fold_*` artifacts; it never substitutes later/diagnostic rows or claims real OOF.

## 5. Limitations and explicit non-claims

- **No real OOF evidence exists in this slice:** all artifacts under `implementation/artifacts/a09b/synthetic_fold_oof/` are synthetic fixtures only (`syntheticOnly=true`, `notRealEvidence=true`) and must not be used for real comparisons, ensemble fitting, release gates or activation.
- **No predictive performance / winner / activation claim:** implementation/tests only; no model selection, promotion, default change, scoring change, DB write or refresh.
- **A09a/A09c/A09d dependencies:** A09a real exposure artifacts were not available; the seam is implemented and tested against an A09a-compatible synthetic exposure package under `shared-exposure-1`. A09d can pass actual A09a exposure fixtures/packages/draw payloads via `metadata`/`exposure_resolver` or `resolve_a09a_exposure`; no independent minutes sampling exists in A09b. A09d/A10 can consume fold artifacts via `load_fold_shooting_artifacts(root)` / `ShootingHeads.load(...)` and compact records from `export_fold_predictions_package`.
- **Tuning:** HGB hyperparameters are frozen defaults (or caller-supplied) with `selectionUsesOutcomes=false`; only Gamma/Beta dispersion is selected, and only on earlier OOF predictions known at the fold cutoff. Fold-1 dispersion defaults are explicit. The legacy Part II task 5 development-folds-5/6 tuning path remains unchanged for its existing tests but is not used by the A09b fold runner.
- **Evaluation scope:** fold artifacts are validated to accept only cases whose origins/target dates lie in their fold window; stale/out-of-fold cases return structured excluded/no-draw outputs. Synthetic fixture counts/coverage are not real coverage.

## 6. Apply / integration instructions (coordinator, A09d, A10)

1. Apply `implementation/goal-corrective-a09b-patch-20261222T175919Z.diff` to the frozen integration source from the integration root (`patch -p1` or git apply; verified clean; only 7 files: `ml_shooting.py`, `__main__.py`, new `test_ml_shooting_oof.py`, new `fixtures/a09b/*`). No shared `ml_replay.py`/`ml_minutes.py`/`scoring_line.py`/`ml_prediction_contract.py`/contract files were modified.
2. Run targeted and full suites with pinned venv/thread caps (commands in §2). `ml shooting-fold-oof --help` / `shooting-fold-predict --help` list the additive CLI commands; lazy-import tests pass unchanged.
3. For A09d composition: load fold artifacts with `ms.load_fold_shooting_artifacts(artifact_root)` (returns `heads` map fold→`ShootingHeads` plus verified `manifest`/artifact hashes) or `ms.ShootingHeads.load(fold_dir, origin=..., target_date=..., fold=...)`; wrap in existing `RealShootingHead` (expected candidate API unchanged). Call `head.predict(case, draw_count=n, seed=..., scoring_weights=..., metadata={"exposure": a09a_exposure})` (or `a09aExposurePackage`/`exposureDraws`); `minutesDraws`/`scenarioIds` exactly equal the supplied A09a exposure. Outputs carry fitManifest/fold/evidence/fallback/provenance metadata and canonical `scoreDraws` for primary/alternate/minute configs.
4. For A10a/A10b: fold artifact fit manifests carry `pit-fit-manifest-1` with all required `artifactCutoffs` roles, authoritative input provenance and training outcome IDs/date ranges; compact prediction records carry canonical identity, `outOfFold=true`, foldInfo/cutoffs, artifact/fit-manifest hashes, distribution summaries and deterministic package hash. Use the synthetic prediction package only for contract tests; real records require the §4 data prerequisites and A09a real exposures.
5. Coordinator/reviewer: retain the explicit real-data blocker in checkpoint reporting; do not label synthetic fixtures as real OOF or fit final candidates on unfrozen/non-authoritative evidence.

## 7. Cleanup

Temporary `/tmp/opencode/a09b-proto`, `/tmp/opencode/a09b-patch`, `/tmp/opencode/a09b-apply`, `/tmp/opencode/a09b-probe`, `/tmp/opencode/a09b-pycache`, `/tmp/opencode/a09b-manifest-check.log`, `/tmp/opencode/a09b-patch-*.log` removed before handoff. Track has no `__pycache__`/`.pyc`; baseline/main data, integration source, shared fixtures and plan were not written.
