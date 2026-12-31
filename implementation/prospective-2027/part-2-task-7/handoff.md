# Part II.7 adaptive ensemble — handoff

**Assignment:** task-12 / Part II.7 adaptive ensemble · **Baseline commit:** `30e2a02d2ea26479b86b50e9a1836b2143285b49`
**Report:** [`implementation/part-2-task-7-adaptive-ensemble-20261230-213350.md`](../../part-2-task-7-adaptive-ensemble-20261230-213350.md) (SHA-256 `8b9e2f4c5c59aca58754ac83e09634443a012c58e36ed41e83e358710064b028`)
**Status:** bounded retrospective **diagnostic only** — `activationAllowed=false`; retrospective `diagnostic` labels; no release, no serving/default change, no shared-file edits, no commit/push. All Task 2 blocks were already inspected in Task 2.

**Reviewer corrections applied (2026-12-31).** Independent review [`review-ii5-ii8.md`](../coordinator/review-ii5-ii8.md) §4 / §7 item 4 — **pass-with-findings (minor); do-not-advance unchanged**. Corrections: fit/dev target-date ranges and cutoff rationale; accurate store-vs-in-memory FPTS coverage differences + extended agreement checks in `run.json`; `artifact-hashes.json` report path fixed to `../../part-2-task-7-…md`; "other five components" wording; L1 stability means (0.199 / 0.0255); persisted full-block probe (`full-block-probe.json` + `full_block_probe.py`); fixture `SHA256SUMS`; direct tests for score-only-without-version rejection and inclusive `knownFrom ≤ cutoff` boundary (32 tests). **Metrics, forecast-store manifest/records bytes, fit evidence, weights, coverage and the gate recommendation are unchanged**; `evaluation/scorecard.json`, `evaluation/store-scorecard/`, `run.json` and `artifact-hashes.json` were regenerated with the extended agreement checks and have new file hashes.

## Files delivered (all inside task write scope)

| File | Role |
| --- | --- |
| `model/challenger_ensemble.py` | New self-contained module: component-panel validation; exact CRPS/pairwise terms and simplex frozen fit; best fixed component selection; `AdaptiveEnsemble` label-revision state + KL-regularised recency-weighted component-CRPS update + cap + resume; deterministic stratified draw-level component selection; missing/incompatible fallback; score-only vs rescoreable-box forecasting; tuning; coverage accounting; ensemble manifest and fit-cutoff binding; evaluation mappings and contract-record builder. No shared module edits. |
| `tests/test_challenger_ensemble.py` (+ symlink `model/test_challenger_ensemble.py`) | 31 audit tests over static fixtures and the real store round trip. |
| `model/fixtures/prospective-2027/ensemble/` | Static synthetic exports: `cases.jsonl` (21 cases = 7 outcomes × 3 leads), `labels.jsonl` (delayed final, corrected revision 2, replay dedupe), `component-forecasts.npz` (4 components × 16 draws, one missing component), `ensemble-manifest.json`, `expected.json`; `rescoreable/` (2 cases × 2 box-line components × 8 draws, `expected.json`); `make_fixture.py` regenerates all bytes deterministically; `SHA256SUMS` hashes every fixture byte (9/9 verified by `finalize_hashes.py` and recorded in `artifact-hashes.json` under `../../../model/fixtures/prospective-2027/ensemble/…`). |
| `implementation/prospective-2027/part-2-task-7/run_diagnostic.py` | Runs fit → dev tuning → bounded slice evaluation → forecast store → coverage → manifest (155 s full run). |
| `implementation/prospective-2027/part-2-task-7/ensemble-manifest.json` | Ensemble manifest binding fit cutoff `2026-04-17T00:00:00Z`, fit cohort key hash, frozen weights, component source hashes, tuning evidence, label policy, evaluation slice. Canonical SHA-256 `4f621b85eb9f3a62a0ad211361d9b90b51f0604929aba3438c2f5715f193d9a4`; file SHA-256 `da8e69e7…`. |
| `.../fit-evidence.json` | Full frozen fit (weights, alpha/beta, optimizer starts, component CRPS, fit cohort), dev-fit prior, 72-candidate tuning grid and selected setting; `fitEvidenceSha256 = 494ed765213ef091fb2809274adc8e786ba9f6bc56a9ee9e797fea9949a9c750`; tuning hash `7238c2d8…`. |
| `.../evaluation/scorecard.json` + `scorecard-tables.md` | Primary in-memory scorecard: 10 arms (4 primary + 6 components), contrasts vs `best_fixed_component`, secondary contrasts vs `frozen_mixture`; 9-week-block + player-cluster bootstrap, 2,000 reps, seed 20261220. `scorecard.json` SHA-256 `7df3d4e2…` (regenerated 2026-12-31; metrics unchanged). |
| `.../evaluation/store-scorecard/` | Contract-store evaluation of the four primary arms (3 contrasts vs `best_fixed_component`); agrees with the in-memory scorecard on the same 2,499-case common cohort. `scorecard.json` SHA-256 `8370b2f5…`. Store-vs-in-memory diffs: FPTS cov50 2–5 cases of 2,499 (adaptive +5, Δ 0.0020), FPTS cov80 0–1 case (+0.0004), frozen minutesCoverage50 1 case (+0.0004); accuracy ≤ 2.7e-5, widths ≤ 2e-8 (`run.json`). |
| `.../forecast-store/` | Contract-shaped immutable forecast store: 4 arms × 2,499 cases = **9,996 records**, 78.7 MB (`forecast-records.jsonl`), status `issued` × 9,996; manifest SHA `1b103e88f256b6fba2aba95bdd2bc46588b57ce59cc32913dbb119889cd987ae`; records SHA `df630331a3a9d9bdb54203a6ebbf4709f8291f08eec2fd085162dd50245a89e6`; append-log replays idempotently. Total record store + evidence dir ≈ 86 MB (≤ ~0.5 GB). |
| `.../coverage.json` | Full eligible cohort coverage (30,831 `final_validation` cases) and slice coverage (2,499 cases). |
| `.../weights.json` | Frozen/equal/best/adaptive weights; adaptive week-by-week schedule with cutoffs, feed counts/weights, recency component CRPS. |
| `.../full_block_probe.py` + `full-block-probe.json` | Persisted full-block expected-CRPS probe (14,497 cases / 4,856 outcomes / 9 weeks = full `final_validation` common-matched cohort; analytic `w·A − 0.5 w·B w`): frozen 3.069728 vs `recent_workload` 3.092423, Δ −0.022694. Binds `fit-evidence.json` via `fitEvidenceSha256`. `full-block-probe.json` SHA-256 `66d24b94…`; script `4702b129…`. |
| `.../finalize_hashes.py` | Verifies every recorded evidence file, then adds `handoff.md`, the report at `../../part-2-task-7-…md`, and the fixture files + `SHA256SUMS` (cross-checked) to `artifact-hashes.json`; SHA-256 `ccb723af…`. |
| `.../run.json`, `artifact-hashes.json` | Run counters, binding, store agreement for all 12 metrics (max abs diffs + coverage case differences), contrast summary; per-file byte sizes and SHA-256. `run.json` SHA-256 `866a0b14…` (regenerated 2026-12-31). |

## API / schema summary

* **Component payload (score-only):** `{fpts: 320 finite floats, minutes: 320 finite floats in [0,72], scoringVersion: "37f110a6426b573b", drawIds?: 0..319}`. **Rescoreable payload:** additionally complete coherent 16-count `boxLines` (`pts,fgm,fga,fg3m,fg3a,ftm,fta,oreb,dreb,ast,stl,blk,tov,pf,tf,ff`), `minutes`; `scoringVersion` may be any revision (component fpts ignored, box lines rescored under active weights). `drawIds` must be exactly `0..drawCount-1` and arrays finite/aligned.
* **Panel:** `{component: {caseKey: payload | None}}`; unknown case keys, duplicate cases, missing component ids, malformed payloads rejected (`EnsembleContractError`); absent payload/`None` = missing component (fallback).
* **Weights:** simplex over the six canonical components `hmm_current, hmm_dispersion, hmm_role_off, online_update, pooled_fixed, recent_workload`.
* **Ensemble forecast result:** `{caseKey, arm, status: issued|fallback|abstained, reason, configuredWeights, effectiveWeights, missingComponents, incompatibleComponents, fallback, fpts, minutes, boxLines (rescoreable only), componentAssignments (drawID→sampled component index), sampledComponentCounts, allocation, drawIds, ensembleKind, components, scoringRevision, fitCutoffUtc, updateCutoffUtc}`.
* **Selection:** per draw ID `d`, deterministic largest-remainder allocation of `weights×320` placed by case-seeded permutation; draw `d` of the ensemble is draw `d` of the selected component (fpts+minutes, or whole box line+minutes), retaining within-draw dependence and component line semantics. Identity weight on one component reproduces its draws exactly.
* **Fallback:** renormalise positive configured weights over available components; if none, use declared `bestComponent` alone; else abstain `no_component_available`. Rescoreable mode treats score-only components as incompatible and renormalises the same way.
* **Adaptive state:** immutable label events `{playerGameKey, revision:int≥1, revisionId, targetDate, knownFrom, outcomeState, actualFpts, actualMinutes}`; highest eligible revision per outcome at cutoff; replay idempotent, conflicting same-revision content rejected. Update at cutoff: feed = pool cases component-complete & `verified_played` label known (`knownFrom ≤ cutoff`), weight = caseWeight × `0.5^(ageDays/halfLife)`; `rbar_i` = weighted mean component CRPS (`A_ii − 0.5·B_ii`); `w ∝ w_fixed·exp(−η·(rbar−min rbar))` over frozen positive support; water-filling cap; pure deterministic function of cutoff → idempotent; `state_payload()` + `AdaptiveEnsemble.resume()` replay recorded cutoffs bit-identically.
* **Tuning:** grid half-life `{7,14,28}` × η `{2,4,8,16}` × cap `{0.50,0.55,0.60,0.65,0.70,0.80}`, `minFeedWeight=20`, tolerance `0.001`; rule = min dev-adapt expected CRPS, ties within tolerance → largest η, then largest cap, then longest half-life.
* **Manifest:** `manifestVersion=part2-task7-ensemble-manifest-1`, `ensembleVersion=part2-task7-adaptive-ensemble-1`, `fitCutoffUtc`, `cutoffPolicy.fitCutoff/fitCutoffEvidenceSha256`, `fit.*` + `evidenceSha256`, `adaptive.*`, `labelPolicy`, `evaluation`, `componentArtifacts`, `sourceHashes`, `fitHashes`. `validate_ensemble_manifest` recomputes evidence/tuning hashes and rejects a fit cutoff at/after any evaluation origin; `check_fit_cutoff_binding(manifest, cases)`.
* **Records:** `build_forecast_record(manifest, case, result, arm=..., fit_cutoff_utc=...)` → `retrospective_diagnostic`, `diagnostic=true`, `fitCutoffUtc` bound, `fallback` metadata on fallback records; `retrospective_manifest_for_arms(arms, fit=...)` builds the store manifest with the fit cutoff bound.

## Exact commands

```sh
cd /home/aether/Documents/fantasy/fantasy-projections
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python -m unittest model.test_challenger_ensemble
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python model/fixtures/prospective-2027/ensemble/make_fixture.py
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python implementation/prospective-2027/part-2-task-7/run_diagnostic.py
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python implementation/prospective-2027/part-2-task-7/full_block_probe.py
PYTHONDONTWRITEBYTECODE=1 model/.venv/bin/python implementation/prospective-2027/part-2-task-7/finalize_hashes.py
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python -m model.fixture_integrity verify
```

## Test results

* `model.test_challenger_ensemble`: **32 tests OK** (0.38 s; 31 originally + direct score-only-without-version and inclusive-`knownFrom`-boundary tests added 2026-12-31).
* `model.fixture_integrity verify`: `ok: true` (exit 0, `problemCodes: []`) on re-run after the batch fix for the unrelated I.4 sidecar; at review time the tool was stale for that reason only. Fixture `SHA256SUMS`: 9/9 files OK.
* Diagnostic run: 2026-12-31 re-run 148.6 s (fit+tuning 87.9 s, evaluation+store 52.2 s); store append/replay idempotent (first run appended 9,996; every re-run replayed 9,996, appended 0); `pc.validate_store` passes. Store vs in-memory agreement over all 12 metrics (`run.json`): accuracy ≤ 2.7e-5 (mean Brier; CRPS/median MAE ≤ 1e-8), widths ≤ 2e-8; interval-coverage indicators: FPTS cov50 2–5 cases of 2,499 (best +3, equal +2, frozen +3, adaptive +5 → Δ 0.0020), FPTS cov80 1 case (+0.0004) for best/equal/adaptive, frozen minutesCoverage50 1 case (+0.0004), all other coverage indicators 0 — caused by contract 6-decimal rounding flipping a quantile-boundary draw. In-memory full-precision scorecard is the reported table; `run.json` records `storeAgreementMaxAbsDiff` and `storeAgreementCoverageCaseDifferences`.
* Full-block probe: 14,497 cases / 4,856 outcomes / 9 weeks; frozen expected CRPS 3.069728, `recent_workload` 3.092423, Δ −0.022694 (`full-block-probe.json`).
* Fixture audit cases: delayed final excluded (W07 feed 3 outcomes/9 cases; W08 4 outcomes/11 component-complete cases), corrected revision 2 used only after `knownFrom` 2026-02-10, tie handling, missing-component fallback (renormalise / best-component fallback / abstain), mismatch rejection, rescoreable exact primary+alternate rescoring, resume bit-identical weights, same-cohort common counts, full-cohort coverage, manifest tamper rejection, 320-draw record/store round trip with abstained and fallback records.

## Cohorts, fit cutoff, counts

* **Fit block:** Task 2 `confirmation` OOF, component-complete authoritative played: **18,473 cases / 6,179 outcomes / 13 weeks**, target dates **2026-01-16..2026-04-12** (played cohort 18,654/6,218); case-key hash `b76181aaa409a125731d4e300168469038df8880b2dc32f9150306b808aa88dd`; fit cutoff **`2026-04-17T00:00:00Z`**, i.e. **5 days after the last fit target (2026-04-12) and 3 days after the last fit label (known from `2026-04-14T00:00:00Z`)** — conservative; no fit/dev target or label overlaps evaluation (confirmation max target 2026-04-12; evaluation min target 2026-10-21; first/last eval origins 2026-10-14T12:00Z / 2026-12-14T12:00Z, 62 distinct origins). Label membership is inclusive `knownFrom ≤ cutoff`.
* **Dev-fit prior:** `confirmation` W03–W08: 7,353 cases / 2,457 outcomes (played 7,404/2,468), target dates **2026-01-16..2026-02-22**; weights `{disp 0.138637, role 0.367883, recent 0.493480}`, others 0.
* **Dev-adapt tuning:** `confirmation` W09–W15: **11,120 cases / 3,722 outcomes** (played 11,250/3,750), target dates **2026-02-23..2026-04-12**; dev CRPS frozen 3.115330, grid min 3.115372 (η=2/cap 0.50/hl 28), selected `{halfLife 28, η 16, cap 0.55, minFeedWeight 20}` dev CRPS 3.116320 (0.00099 worse than frozen; 59/72 within 0.001 tolerance). The frozen fit uses W03–W15, so the dev-adapt tuning weeks overlap the fit block (disclosed; evaluation disjoint); the dev prior uses W03–W08 only.
* **Evaluation slice:** `final_validation` 2026-10-21..2026-12-15, weekly-stratified hash sample (`part2-task7-adaptive-ensemble-slice-v1`), **2,499 cases / 833 outcomes / 9 weeks** (93 outcomes W43–W47, 92 W48–W51); first origin `2026-10-14T12:00:00Z`, last `2026-12-14T12:00:00Z`; fit cutoff strictly before all origins (verified on slice and full block).
* **Full eligible cohort coverage:** 30,831 cases (authoritative played 14,667; verified DNP 5,730; provisional/unverified 10,434). HMM arms present 29,942 (97.12%); candidate arms 30,831 (100%); fallback 889 (2.88%) for equal/frozen/adaptive, 0 abstentions; best-component issued 30,831 (100%); on authoritative played HMM present 14,497 (98.84%) and all four primary arms available 14,667 (100%).
* **Frozen fit:** `{hmm_dispersion 0.133154, hmm_role_off 0.372186, recent_workload 0.494660}`; expected CRPS 3.095058 (equal 3.119977; best single `recent_workload` 3.123826); zero weights for `hmm_current`, `online_update`, `pooled_fixed`.

## Results on the bounded slice (common 2,499 cases / 833 outcomes / 9 weeks)

| Arm | FPTS CRPS | FPTS med MAE | Mean Brier | FPTS cov50 / cov80 | FPTS w80 | Min med MAE | Min cov50 / cov80 |
| --- | ---: | ---: | ---: | --- | ---: | ---: | --- |
| `adaptive_mixture` | **3.18901** | **4.4938** | 0.11775 | 0.4794 / 0.7755 | 13.952 | **5.0427** | 0.4702 / 0.7939 |
| `frozen_mixture` | 3.19307 | 4.5019 | 0.11813 | 0.4798 / 0.7731 | 13.897 | 5.0434 | 0.4638 / 0.7871 |
| `best_fixed_component` (`recent_workload`) | 3.20190 | 4.5052 | **0.11718** | **0.5046 / 0.7971** | 15.308 | 5.0853 | **0.5586 / 0.8331** |
| `simple_average_mixture` | 3.21258 | 4.5355 | 0.11854 | 0.4730 / 0.7635 | 14.229 | 5.0789 | 0.4594 / 0.7791 |

Paired week-block bootstrap (2,000 reps, 9 ISO weeks; player-cluster in brackets):

| Contrast | Δ FPTS CRPS (95% CI) | Δ Mean Brier | Δ Min med MAE |
| --- | --- | --- | --- |
| `adaptive − best` | −0.01289 [−0.03830, +0.01619] [−0.04250, +0.01825] | +0.00057 [−0.00033, +0.00146] | −0.0425 |
| `frozen − best` | −0.00882 [−0.04060, +0.02462] | +0.00095 [−0.00020, +0.00221] | −0.0419 |
| `adaptive − frozen` | −0.00407 [−0.01212, +0.00349] [−0.01041, +0.00210] | **−0.00038 [−0.00079, −0.00003]** [−0.00067, −0.00011] | −0.0007 |
| `equal − best` | +0.01069 [−0.01426, +0.03483] | +0.00136 [+0.00009, +0.00285] | −0.0064 |
| `equal − frozen` | +0.01951 [+0.00280, +0.03343] | +0.00041 [−0.00023, +0.00111] | +0.0355 |

The other five components are worse than `recent_workload`, which is the best component (Δ 0, identical draws): `online_update` +0.05619, `hmm_role_off` +0.08153, `hmm_current` +0.13380, `hmm_dispersion` +0.13994, `pooled_fixed` +0.36963.

**Persisted full-block expected-CRPS probe** (`full-block-probe.json`; full `final_validation` HMM-present authoritative-played cohort 14,497 cases / 4,856 outcomes / 9 weeks = Task 2 common-matched cohort; analytic `w·A − 0.5 w·B w`, weighted by case weight): frozen **3.069728** vs `recent_workload` **3.092423**, Δ **−0.022694** (frozen beats best component on the full block). This is separate from the bounded-slice scorecard; the full-block difference is not resolvable on the 2,499-case slice.

## Weight stability (adaptive vs frozen vs single components)

* Frozen, equal-weight and best-component vectors are constant (zero week-to-week change).
* Adaptive: W43 = frozen; from W44 `recent_workload` sits at the 0.55 cap (`hmm_dispersion` 0.133→0.007, `hmm_role_off` 0.372→0.443); then `hmm_role_off` eases to 0.447 (W45) → 0.361 (W51), `hmm_dispersion` recovers to 0.089 (W51). `hmm_current`, `online_update`, `pooled_fixed` stay 0.
* L1 distance to frozen: mean **0.199** (0.19897) over W44–W51 (max 0.260 at W45, min 0.111 at W51). Week-to-week L1 steps after W43→W44 (0.253): **0.0073–0.0658** (mean **0.0255**). Feed counts grow 216 (W44) → 2,211 (W51).
* Dev-adapt trajectory (selected setting, vs dev-fit prior): max L1 0.187, `recent_workload` to cap from W10, `hmm_dispersion` 0.139→0.045–0.063, `hmm_role_off` 0.368→0.387–0.407.

## Gate recommendation (descriptive; no release)

**Do not advance any arm from this task.** `activationAllowed=false`; bounded retrospective diagnostic (833 outcomes) on already-inspected blocks. Independent review §4 agrees: **pass-with-findings (minor); do-not-advance unchanged**. Reading: frozen and adaptive mixtures give small CRPS point improvements over the best single component and equal weights, but all CRPS intervals include zero; adaptive vs frozen shows an exploratory −0.0041 CRPS (CI spans zero) and a small Brier improvement (both intervals below zero; −0.00038) that is not supported by the neutral confirmation dev tuning; both mixtures are narrower and under-covered relative to `recent_workload` (FPTS cov50/cov80 0.479/0.774–0.776 vs 0.505/0.797; minutes cov50 0.464–0.470 vs 0.559). If the reviewer opens a fresh prospective ensemble comparison, pre-register `adaptive − frozen` as primary and `frozen − best` as secondary with fresh H24 origins and genuinely earlier OOF component exports, and add a predeclared interval-calibration tolerance. No dashboard/serving change is proposed.

## Open dependencies / missing real evidence

1. **Genuinely earlier compatible real exports:** unavailable beyond the already-inspected Task 2 paired arms; no fresh-prospective claim. Part II component producers (II.2 robust workload, II.4 dispersion, etc.) would need to export paired score/box draws on fresh or earlier OOF folds.
2. **Rescoreable box-line arm:** not constructible from retained Task 2 arms (score-only); implemented and fixture-tested only. Needs component exports with coherent 16-count box lines + aligned minutes.
3. **Prospective label availability:** diagnostic uses `targetDate+2d` 00:00Z and Monday-12:00Z cadence; prospective runs should feed verified final-label revisions and `knownFrom` from Part I.4.
4. **Power:** 2,499 cases / 833 outcomes; slice absolute CRPS level differs from full `final_validation`; effects of interest (~0.004–0.009) are smaller than the bounded slice's CRPS CI (±0.03–0.04), so a prospective test needs the full eligible cohort and a predeclared margin.
5. **Adaptive support / update objective:** KL pull keeps frozen-zero components at zero and updates on standalone component CRPS rather than the mixture diversity term; alternatives are untested. Initial W44 weight shift is driven by only 72 outcomes.
6. **Lead-owned shared contract:** the envelope merge fix (cohort/presence fields) landed while this task ran; `load_retrospective_envelope` was reloaded after the fix. No shared module edits were made by this task.
7. **Audit-case gaps closed / disclosed (review §4 F8):** direct tests added for score-only-without-`scoringVersion` rejection and the inclusive `knownFrom ≤ cutoff` boundary; fixture "outcome 4" in the report/handoff is the 4th eval outcome / 7th of 8 labels; the tuning grid/rule are predeclared in code and the manifest but have no separate timestamped prereg artifact; the 0.001 tolerance + strongest-update tie-break is deliberate and disclosed; the manifest prose "known before fitCutoffUtc" means inclusive `≤` (code) and the fit labels are three days inside the cutoff; fit uses W03–W15 while dev-adapt tuning uses W09–W15 (overlap disclosed; evaluation disjoint).

## Artifact hashes (SHA-256)

```
fitEvidenceSha256       494ed765213ef091fb2809274adc8e786ba9f6bc56a9ee9e797fea9949a9c750   (unchanged)
tuningEvidenceSha256    7238c2d80c1ab6ded0b8524a409f27c6d8ae29310ccc3b926e338e710003bf9a   (unchanged)
manifest (canonical)    4f621b85eb9f3a62a0ad211361d9b90b51f0604929aba3438c2f5715f193d9a4   (unchanged)
ensemble-manifest.json  da8e69e709dbc112955369855bb8ada3dca82ecac5942b47b67ee4cc73781bc0   (unchanged)
store manifest          1b103e88f256b6fba2aba95bdd2bc46588b57ce59cc32913dbb119889cd987ae   (unchanged)
store records           df630331a3a9d9bdb54203a6ebbf4709f8291f08eec2fd085162dd50245a89e6   (unchanged)
fit-evidence.json       c7f9932fb1eb889a65768db3b8458bc791cf7dbb98a62a9fb3ddc6f8cd09638c   (unchanged)
coverage.json           9289b257a67dfc0f75372b1a369078393a5195461fa923b32024e212a0773504   (unchanged)
weights.json            aadd6260d872e8a627556c0aa638b2ef5f7d500d77cb2359c0a96232e07537ff   (unchanged)
--- regenerated 2026-12-31 with extended agreement checks ---
scorecard.json          7df3d4e2e39f90f7ee53c6360c8246df2d87512b8679d78f30ef00ea21a931fc
store scorecard.json    8370b2f534a17f610e7193b80979f46c84d5edf9cdf1bc65b177b5c24d2cb084
run.json                866a0b1422be80910b80ec3a49cba76d98b6d17215ee2eae505bbfe45c1bb545
run_diagnostic.py       7435194949eb44ae172c0e9ff2f61344b861fac213de00ee05f759fce7d7f0a1
full-block-probe.json   66d24b944df0fb95575fa52d13ae2416e024c0724bb9f19c3636af1c63908a94
full_block_probe.py     4702b1297a7037352176b926452fff036caec60af5b5ebf11f9973d01f3c1474
finalize_hashes.py      ccb723af30589940ffc99369134eff1d25f621d7d3210752783a853e82b12b68
fixture SHA256SUMS + 9 fixture files — model/fixtures/prospective-2027/ensemble/SHA256SUMS; entries under
  ../../../model/fixtures/prospective-2027/ensemble/... in artifact-hashes.json (verified by finalize_hashes.py)
artifact-hashes.json    verified/updated by finalize_hashes.py: every recorded file re-hashed; report entry
  ../../part-2-task-7-adaptive-ensemble-20261230-213350.md resolves to implementation/part-2-task-7-...md
```

Report SHA-256 `8b9e2f4c5c59aca58754ac83e09634443a012c58e36ed41e83e358710064b028`; report path `implementation/part-2-task-7-adaptive-ensemble-20261230-213350.md`. Handoff SHA-256 and the report hash are recorded in `artifact-hashes.json` (`handoff.md`, `../../part-2-task-7-adaptive-ensemble-20261230-213350.md`).
