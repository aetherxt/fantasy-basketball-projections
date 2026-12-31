# Part II.7 adaptive ensemble — handoff

**Assignment:** task-12 / Part II.7 adaptive ensemble · **Baseline commit:** `30e2a02d2ea26479b86b50e9a1836b2143285b49`
**Report:** [`implementation/part-2-task-7-adaptive-ensemble-20261230-213350.md`](../part-2-task-7-adaptive-ensemble-20261230-213350.md)
**Status:** bounded retrospective **diagnostic only** — `activationAllowed=false`; retrospective `diagnostic` labels; no release, no serving/default change, no shared-file edits, no commit/push. All Task 2 blocks were already inspected in Task 2.

## Files delivered (all inside task write scope)

| File | Role |
| --- | --- |
| `model/challenger_ensemble.py` | New self-contained module: component-panel validation; exact CRPS/pairwise terms and simplex frozen fit; best fixed component selection; `AdaptiveEnsemble` label-revision state + KL-regularised recency-weighted component-CRPS update + cap + resume; deterministic stratified draw-level component selection; missing/incompatible fallback; score-only vs rescoreable-box forecasting; tuning; coverage accounting; ensemble manifest and fit-cutoff binding; evaluation mappings and contract-record builder. No shared module edits. |
| `tests/test_challenger_ensemble.py` (+ symlink `model/test_challenger_ensemble.py`) | 31 audit tests over static fixtures and the real store round trip. |
| `model/fixtures/prospective-2027/ensemble/` | Static synthetic exports: `cases.jsonl` (21 cases = 7 outcomes × 3 leads), `labels.jsonl` (delayed final, corrected revision 2, replay dedupe), `component-forecasts.npz` (4 components × 16 draws, one missing component), `ensemble-manifest.json`, `expected.json`; `rescoreable/` (2 cases × 2 box-line components × 8 draws, `expected.json`); `make_fixture.py` regenerates all bytes deterministically. |
| `implementation/prospective-2027/part-2-task-7/run_diagnostic.py` | Runs fit → dev tuning → bounded slice evaluation → forecast store → coverage → manifest (155 s full run). |
| `implementation/prospective-2027/part-2-task-7/ensemble-manifest.json` | Ensemble manifest binding fit cutoff `2026-04-17T00:00:00Z`, fit cohort key hash, frozen weights, component source hashes, tuning evidence, label policy, evaluation slice. Canonical SHA-256 `4f621b85eb9f3a62a0ad211361d9b90b51f0604929aba3438c2f5715f193d9a4`; file SHA-256 `da8e69e7…`. |
| `.../fit-evidence.json` | Full frozen fit (weights, alpha/beta, optimizer starts, component CRPS, fit cohort), dev-fit prior, 72-candidate tuning grid and selected setting; `fitEvidenceSha256 = 494ed765213ef091fb2809274adc8e786ba9f6bc56a9ee9e797fea9949a9c750`; tuning hash `7238c2d8…`. |
| `.../evaluation/scorecard.json` + `scorecard-tables.md` | Primary in-memory scorecard: 10 arms (4 primary + 6 components), contrasts vs `best_fixed_component`, secondary contrasts vs `frozen_mixture`; 9-week-block + player-cluster bootstrap, 2,000 reps, seed 20261220. `scorecard.json` SHA-256 `f8e44880…`. |
| `.../evaluation/store-scorecard/` | Contract-store evaluation of the four primary arms (3 contrasts vs `best_fixed_component`); agrees with the in-memory scorecard on the same 2,499-case common cohort. |
| `.../forecast-store/` | Contract-shaped immutable forecast store: 4 arms × 2,499 cases = **9,996 records**, 78.7 MB (`forecast-records.jsonl`), status `issued` × 9,996; manifest SHA `1b103e88f256b6fba2aba95bdd2bc46588b57ce59cc32913dbb119889cd987ae`; records SHA `df630331a3a9d9bdb54203a6ebbf4709f8291f08eec2fd085162dd50245a89e6`; append-log replays idempotently. Total record store + evidence dir ≈ 86 MB (≤ ~0.5 GB). |
| `.../coverage.json` | Full eligible cohort coverage (30,831 `final_validation` cases) and slice coverage (2,499 cases). |
| `.../weights.json` | Frozen/equal/best/adaptive weights; adaptive week-by-week schedule with cutoffs, feed counts/weights, recency component CRPS. |
| `.../run.json`, `artifact-hashes.json` | Run counters, binding, store agreement, contrast summary; per-file byte sizes and SHA-256. |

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
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python -m model.fixture_integrity verify
```

## Test results

* `model.test_challenger_ensemble`: **31 tests OK** (0.4 s).
* `model.fixture_integrity verify`: `ok: true` (exit 0).
* Diagnostic run: full 155.2 s (fit+tuning 96.8 s, evaluation+store 52 s); store append/replay idempotent (10,000 appended on first run; 9,996 replayed on rerun, 0 appended); `pc.validate_store` passes; store vs in-memory max abs diff: `frozen_mixture` 4.0e-4 (one 50% minutes-coverage boundary case of 2,499 due to contract 6-decimal rounding), `adaptive_mixture` 2.2e-5, `simple_average_mixture` 2.7e-5, `best_fixed_component` 9.3e-6; CRPS/MAE/Brier ≤ 2.3e-5.
* Fixture audit cases: delayed final excluded (W07 feed 3 outcomes/9 cases; W08 4 outcomes/11 component-complete cases), corrected revision 2 used only after `knownFrom` 2026-02-10, tie handling, missing-component fallback (renormalise / best-component fallback / abstain), mismatch rejection, rescoreable exact primary+alternate rescoring, resume bit-identical weights, same-cohort common counts, full-cohort coverage, manifest tamper rejection, 320-draw record/store round trip with abstained and fallback records.

## Cohorts, fit cutoff, counts

* **Fit block:** Task 2 `confirmation` OOF, component-complete authoritative played: **18,473 cases / 6,179 outcomes / 13 weeks**; case-key hash `b76181aaa409a125731d4e300168469038df8880b2dc32f9150306b808aa88dd`; fit cutoff **`2026-04-17T00:00:00Z`**.
* **Dev-fit prior:** `confirmation` W03–W08: 7,353 cases / 2,457 outcomes; weights `{disp 0.138637, role 0.367883, recent 0.493480}`, others 0.
* **Dev-adapt tuning:** `confirmation` W09–W15: **11,120 cases / 3,722 outcomes**; dev CRPS frozen 3.115330, grid min 3.115372 (η=2/cap 0.50/hl 28), selected `{halfLife 28, η 16, cap 0.55, minFeedWeight 20}` dev CRPS 3.116320 (0.00099 worse than frozen; 59/72 within 0.001 tolerance).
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

Component controls (vs best): `online_update` +0.05619, `hmm_role_off` +0.08153, `hmm_current` +0.13380, `hmm_dispersion` +0.13994, `pooled_fixed` +0.36963.

## Weight stability (adaptive vs frozen vs single components)

* Frozen, equal-weight and best-component vectors are constant (zero week-to-week change).
* Adaptive: W43 = frozen; from W44 `recent_workload` sits at the 0.55 cap (`hmm_dispersion` 0.133→0.007, `hmm_role_off` 0.372→0.443); then `hmm_role_off` eases to 0.447 (W45) → 0.361 (W51), `hmm_dispersion` recovers to 0.089 (W51). `hmm_current`, `online_update`, `pooled_fixed` stay 0.
* L1 distance to frozen: mean **0.198** over W44–W51 (max 0.260 at W45, min 0.111 at W51). Week-to-week L1 steps after W43→W44 (0.253): 0.007–0.066 (mean ≈ 0.024). Feed counts grow 216 (W44) → 2,211 (W51).
* Dev-adapt trajectory (selected setting, vs dev-fit prior): max L1 0.187, `recent_workload` to cap from W10, `hmm_dispersion` 0.139→0.045–0.063, `hmm_role_off` 0.368→0.387–0.407.

## Gate recommendation (descriptive; no release)

**Do not advance any arm from this task.** `activationAllowed=false`; bounded retrospective diagnostic (833 outcomes) on already-inspected blocks. Reading: frozen and adaptive mixtures give small CRPS point improvements over the best single component and equal weights, but all CRPS intervals include zero; adaptive vs frozen shows an exploratory −0.0041 CRPS (CI spans zero) and a small Brier improvement (both intervals below zero; −0.00038) that is not supported by the neutral confirmation dev tuning; both mixtures are narrower and under-covered relative to `recent_workload` (FPTS cov50/cov80 0.479/0.774–0.776 vs 0.505/0.797; minutes cov50 0.464–0.470 vs 0.559). If the reviewer opens a fresh prospective ensemble comparison, pre-register `adaptive − frozen` as primary and `frozen − best` as secondary with fresh H24 origins and genuinely earlier OOF component exports, and add a predeclared interval-calibration tolerance. No dashboard/serving change is proposed.

## Open dependencies / missing real evidence

1. **Genuinely earlier compatible real exports:** unavailable beyond the already-inspected Task 2 paired arms; no fresh-prospective claim. Part II component producers (II.2 robust workload, II.4 dispersion, etc.) would need to export paired score/box draws on fresh or earlier OOF folds.
2. **Rescoreable box-line arm:** not constructible from retained Task 2 arms (score-only); implemented and fixture-tested only. Needs component exports with coherent 16-count box lines + aligned minutes.
3. **Prospective label availability:** diagnostic uses `targetDate+2d` 00:00Z and Monday-12:00Z cadence; prospective runs should feed verified final-label revisions and `knownFrom` from Part I.4.
4. **Power:** 2,499 cases / 833 outcomes; slice absolute CRPS level differs from full `final_validation`; effects of interest (~0.004–0.009) are smaller than the bounded slice's CRPS CI (±0.03–0.04), so a prospective test needs the full eligible cohort and a predeclared margin.
5. **Adaptive support / update objective:** KL pull keeps frozen-zero components at zero and updates on standalone component CRPS rather than the mixture diversity term; alternatives are untested. Initial W44 weight shift is driven by only 72 outcomes.
6. **Lead-owned shared contract:** the envelope merge fix (cohort/presence fields) landed while this task ran; `load_retrospective_envelope` was reloaded after the fix. No shared module edits were made by this task.

## Artifact hashes (SHA-256)

```
fitEvidenceSha256       494ed765213ef091fb2809274adc8e786ba9f6bc56a9ee9e797fea9949a9c750
tuningEvidenceSha256    7238c2d80c1ab6ded0b8524a409f27c6d8ae29310ccc3b926e338e710003bf9a
manifest (canonical)    4f621b85eb9f3a62a0ad211361d9b90b51f0604929aba3438c2f5715f193d9a4
ensemble-manifest.json  da8e69e709dbc112955369855bb8ada3dca82ecac5942b47b67ee4cc73781bc0
store manifest          1b103e88f256b6fba2aba95bdd2bc46588b57ce59cc32913dbb119889cd987ae
store records           df630331a3a9d9bdb54203a6ebbf4709f8291f08eec2fd085162dd50245a89e6
scorecard.json          f8e44880527c6ffc824221a6028b202c7dcec41fe7f19c8051689c5281e647a3
store scorecard.json    6b47fd4a424eac59dd10f4d357eefe9a811fba7c93b31e4460d95e3893fdb034
fit-evidence.json       c7f9932fb1eb889a65768db3b8458bc791cf7dbb98a62a9fb3ddc6f8cd09638c
coverage.json           9289b257a67dfc0f75372b1a369078393a5195461fa923b32024e212a0773504
weights.json            aadd6260d872e8a627556c0aa638b2ef5f7d500d77cb2359c0a96232e07537ff
run.json                549184037d1d4b5e0d28b244fd069e9464e4388e51af4463911dbb3a558518c5
run_diagnostic.py       ea5a13c2702b25519aa95051650ed781d5ad8397c6cb1c4659a56d523963947e
fixture cases.jsonl / labels.jsonl / component-forecasts.npz / ensemble-manifest.json / expected.json / rescoreable/* — see artifact-hashes.json and regenerate via make_fixture.py
```

Report SHA-256 `c3e81f4ad6c39108fcff2dfbc7b4a827639fdad3d8422747f97ff48f52fcbc2a`; report path `implementation/part-2-task-7-adaptive-ensemble-20261230-213350.md`.
