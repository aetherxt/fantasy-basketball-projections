# Part II.7 — Adaptive ensemble: bounded retrospective diagnostic

**Task:** [plan/tasks.md Part II.7](../plan/tasks.md) · **Evidence dir:** [`implementation/prospective-2027/part-2-task-7/`](prospective-2027/part-2-task-7/) · **Handoff:** [handoff.md](prospective-2027/part-2-task-7/handoff.md)
**Generated (UTC):** 2026-12-30T21:33:50Z · **Corrections (UTC):** 2026-12-31 · **Baseline commit:** `30e2a02d2ea26479b86b50e9a1836b2143285b49`
**Status:** bounded retrospective **diagnostic only** — `activationAllowed=false`, no candidate enters the dashboard, serving defaults or release evidence. All Task 2 blocks were already inspected in Task 2; the fit block is `confirmation`, the tuning split is later `confirmation` weeks, and the evaluation evidence is `final_validation`, labelled `diagnostic` throughout.

**Reviewer corrections applied (2026-12-31).** Independent review: [`review-ii5-ii8.md`](prospective-2027/coordinator/review-ii5-ii8.md) §4 findings, §7 item 4 — verdict **pass-with-findings** (minor); **do-not-advance unchanged**. Applied: fit/dev target-date ranges and cutoff rationale (§2); accurate store-vs-in-memory FPTS coverage differences and extended agreement checks in `run.json` (§5.3, §6); `artifact-hashes.json` report path (`../../part-2-task-7-…md`, resolves to `implementation/part-2-task-7-…md`); "other five components" wording; L1 stability means (§5.4); persisted full-block probe (`full-block-probe.json` + `full_block_probe.py`); fixture `SHA256SUMS`; direct tests for score-only-without-version rejection and the inclusive `knownFrom ≤ cutoff` boundary (32 tests). **Metrics, forecast-store records/manifest, fit evidence, weights, coverage and the gate recommendation are unchanged**; `evaluation/scorecard.json`, `evaluation/store-scorecard/`, `run.json` and `artifact-hashes.json` were regenerated with the extended agreement checks, so those file hashes changed.
**Source:** `model/challenger_ensemble.py` (new, no shared module edits) · **Fixtures:** `model/fixtures/prospective-2027/ensemble/` · **Tests:** `tests/test_challenger_ensemble.py` (symlink `model/test_challenger_ensemble.py`), 31 tests, all passing.

## 1. What was compared

All six retained paired Task 2 arms are the declared component panel (alphabetical canonical order; 320 aligned draws; same case seeds; scoring revision `37f110a6426b573b`):
`hmm_current`, `hmm_dispersion`, `hmm_role_off`, `online_update`, `pooled_fixed`, `recent_workload`.

| Arm | Definition |
| --- | --- |
| `best_fixed_component` | Single component selected on the fit cohort by lowest weighted component CRPS: **`recent_workload`** (3.123826). Control for the paired contrasts. |
| `simple_average_mixture` | Fixed equal weights 1/6 over all six components (simple-average control). |
| `frozen_mixture` | Simplex weights fit on the prior chronological OOF block by minimising expected mean CRPS `w·A − 0.5 w·B w` (exact pairwise-draw identity; SLSQP multi-start; ties exact). |
| `adaptive_mixture` | Same mixture re-weighted at weekly update cutoffs from a pooled, exponentially recency-weighted mean of recent **component CRPS** over already-issued component-complete forecasts whose verified label revision was `knownFrom ≤ cutoff`; KL prior pull toward the frozen weights, zero-weight frozen components stay zero, and a water-filling **weight cap**. |

**For each joint draw ID `d`, exactly one component is selected** (deterministic largest-remainder allocation of `weights × 320`, placed on draw IDs through a case-seeded permutation) and the ensemble keeps that component's own draw at the same draw ID — both `fpts` and aligned `minutes`, i.e. its full line and within-draw dependence semantics. With all weight on one component the ensemble reproduces that component's draws exactly (identity test).

**Score-only vs rescoreable mixtures are defined separately.** `score_only` selects component `fpts` + aligned `minutes`; it requires every component's explicit `scoringVersion` to equal the active revision (a mismatch is rejected, never silently mixed). `rescoreable_box` selects a component's complete coherent canonical 16-count box line + aligned minutes per draw and rescores the selected whole lines under the active scoring weights; components carrying only direct score draws are `incompatible`, are renormalised away by the same declared fallback, and if no rescoreable component remains the case is abstained (`no_component_available`). **The retained Task 2 arms are score-only (`scoreDraws` + `minutesDraws`, no box lines), so the real diagnostic reports the `score_only` arm; the `rescoreable_box` path is implemented and fixture-tested** (including exact alternate-weight rescoring) but is not constructible from Task 2 exports.

**Missing-component fallback (predeclared, deterministic):** configured positive weights are renormalised over available components (`missing_component_renormalized`, also `incompatible_component_renormalized` in rescoreable mode); if no configured positive component is available, the declared fallback component (the fit's `bestComponent`) is used alone (`all_configured_components_unavailable`); if that is also unavailable the case abstains (`no_component_available`). On the full `final_validation` block the three HMM arms are absent for **889/30,831** cases (2.88%; 170/14,667 authoritative-played, 1.16%); frozen/equal/adaptive renormalise to `recent_workload` alone on those cases and issue 100% of the block, while the best-component arm is issued directly. No case abstains.

## 2. Chronology, cohorts and fit-cutoff binding

| Stage | Data | Target dates | Cases | Outcomes | Weeks |
| --- | --- | --- | ---: | ---: | ---: |
| Frozen fit block | Task 2 `confirmation` (OOF; component-complete authoritative played) | 2026-01-16..**2026-04-12** | 18,473 | 6,179 | 13 |
| Dev-fit prior | `confirmation` W03–W08 | 2026-01-16..**2026-02-22** | 7,353 | 2,457 | 6 |
| Dev-adapt tuning | `confirmation` W09–W15 | **2026-02-23**..**2026-04-12** | 11,120 | 3,722 | 7 |
| Evaluation slice | Task 2 `final_validation`, weekly-stratified hash sample of component-complete authoritative-played outcomes × 3 leads | 2026-10-21..2026-12-15 | **2,499** | **833** | **9** |
| Full eligible cohort (coverage only) | all `final_validation` cases | 2026-10-21..2026-12-15 | 30,831 | 10,277 | 9 |

* **Played-cohort date ranges (before the component-complete restriction):** fit block 18,654 cases / 6,218 outcomes over 2026-01-16..2026-04-12; dev-fit 7,404 / 2,468 over 2026-01-16..2026-02-22; dev-adapt 11,250 / 3,750 over 2026-02-23..2026-04-12. The frozen fit uses the whole confirmation block W03–W15; the dev-fit prior uses W03–W08 and the tuning split uses W09–W15, so the dev-adapt weeks overlap the frozen fit block (disclosed; the evaluation block is disjoint).
* **Fit cutoff is bound to the ensemble manifest:** `fitCutoffUtc = 2026-04-17T00:00:00Z`. The last fit target is **2026-04-12** and the last fit label is known from **2026-04-14T00:00:00Z** (target + 2 diagnostic days), so the cutoff is **5 days after the last target and 3 days after the last label** — conservative, with no fit/dev target or label overlapping the evaluation block (confirmation max target 2026-04-12; evaluation min target 2026-10-21). It is strictly before the first evaluation origin `2026-10-14T12:00:00Z` and last `2026-12-14T12:00:00Z` (62 distinct origins). `check_fit_cutoff_binding` passes for both the 2,499-case slice and the full 30,831-case block; tampering with the cutoff or weights fails manifest validation (`fit.evidenceSha256`, `cutoffPolicy.fitCutoffEvidenceSha256`). Label membership is inclusive (`knownFrom ≤ cutoff`); the manifest prose "known before fitCutoffUtc" means at or before, and the fit labels are three days inside the cutoff.
* **Fit-evidence hash:** `494ed765213ef091fb2809274adc8e786ba9f6bc56a9ee9e797fea9949a9c750`; **ensemble manifest canonical SHA-256:** `4f621b85eb9f3a62a0ad211361d9b90b51f0604929aba3438c2f5715f193d9a4`; **tuning evidence hash:** `7238c2d80c1ab6ded0b8524a409f27c6d8ae29310ccc3b926e338e710003bf9a`.
* **Label availability (diagnostic):** a Task 2 verified final is treated as known from `targetDate + 2 days` at `00:00Z`; updates run weekly at **Monday 12:00Z**. Only labels with `knownFrom ≤ cutoff` can enter the weights; a delayed final (known after a cutoff) does not enter that update and does enter later ones. A corrected final is a **new revision** with a later `knownFrom`; the highest revision known at the cutoff is used (rev 1 before, rev 2 after). Revision replay is idempotent; conflicting content under the same revision is rejected.
* Outcome grouping: all three lead origins of an outcome are always kept together (case weights 1/3); the slice contains 93 outcomes for W43–W47 and 92 for W48–W51.
* **All matched runs use the same cohort:** the 2,499-case slice is component-complete by construction; every primary arm is result-bearing on all 2,499 cases (`common.counts.cases = 2,499` for every arm, 833 distinct outcomes, 9 ISO weeks). The six direct component controls are evaluated on the same 2,499 cases. Coverage over the **full eligible cohort** (30,831 cases, including 14,667 authoritative played, 5,730 verified DNP and 10,434 provisional/unverified) is reported separately in §5.

## 3. Frozen mixture fit (on `confirmation`, OOF)

| Component | Weighted component CRPS (fit cohort) | Frozen weight |
| --- | ---: | ---: |
| `recent_workload` | **3.123826** (best single) | 0.494660 |
| `hmm_role_off` | 3.128841 | 0.372186 |
| `hmm_dispersion` | 3.180375 | 0.133154 |
| `online_update` | 3.183473 | 0.0 |
| `hmm_current` | 3.174669 | 0.0 |
| `pooled_fixed` | 3.410289 | 0.0 |

* Expected mean CRPS of the frozen mixture on the fit cohort: **3.095058** (equal weights: 3.119977; best single: 3.123826).
* Support is the three HMM/recent-workload components; `hmm_current`, `online_update` and `pooled_fixed` receive exactly zero weight. Under the KL prior pull those zero-weight components cannot re-enter during adaptation; the adaptive update reweights only the frozen positive support.

## 4. Development tuning (confirmation weeks W09–W15 only; no evaluation data used)

* Predeclared grid (72 candidates): recency half-life `{7, 14, 28}` days × learning rate η `{2, 4, 8, 16}` × weight cap `{0.50, 0.55, 0.60, 0.65, 0.70, 0.80}`; `minFeedWeight = 20.0`; selection tolerance 0.001 CRPS.
* **Selection rule (predeclared):** minimise weighted mean expected CRPS over the dev-adapt weeks; among candidates within 0.001 CRPS of the grid minimum, prefer the largest learning rate (strongest update), then the largest cap, then the longest half-life. The tolerance tie-break is deliberate: the dev objective is flat (see below), and the rule gives the adaptive mechanism its strongest update within 0.001 CRPS of the best grid candidate.
* Dev results: frozen prior (fit on W03–W08) dev-adapt CRPS **3.115330**; grid minimum **3.115372** (η=2, cap 0.50, half-life 28); 59/72 candidates within tolerance; **selected: half-life 28 days, η=16, cap 0.55**, dev-adapt CRPS **3.116320** (0.00099 worse than frozen, within the 0.001 tolerance of the grid minimum).
* Interpretation: on confirmation weeks W09–W15, adaptive reweighting gives no CRPS gain (all adaptive configurations are within ~0.002 of frozen); this is a flat/neutral development result, not evidence for adaptation. The selected setting is the strongest update that stays within tolerance.
* Dev-adapt weight path for the selected setting (vs dev-fit prior `{disp 0.1386, role 0.3679, recent 0.4935}`): W09 prior → W10 `{0.0521, 0.3979, 0.55}` → W11 `{0.0477, 0.4023, 0.55}` → W12 `{0.0454, 0.4046, 0.55}` → W13 `{0.0481, 0.4019, 0.55}` → W14 `{0.0544, 0.4066, 0.539}` → W15 `{0.0633, 0.3867, 0.55}`; max L1 distance from prior 0.187.

## 5. Evaluation on the bounded `final_validation` slice (2,499 cases / 833 outcomes / 9 weeks)

### 5.1 Accuracy (weighted means, case weight 1/3; common cohort = all 2,499 cases)

| Arm | FPTS CRPS | FPTS med MAE | Mean Brier | Min med MAE | Min cov50 | Min cov80 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `recent_workload` = `best_fixed_component` | 3.20190 | 4.5052 | **0.11718** | 5.0853 | 0.5586 | 0.8331 |
| `simple_average_mixture` | 3.21258 | 4.5355 | 0.11854 | 5.0789 | 0.4594 | 0.7791 |
| `frozen_mixture` | 3.19307 | 4.5019 | 0.11813 | 5.0434 | 0.4638 | 0.7871 |
| **`adaptive_mixture`** | **3.18901** | **4.4938** | 0.11775 | **5.0427** | 0.4702 | 0.7939 |
| `hmm_current` | 3.33570 | 4.6510 | 0.12241 | 5.2040 | 0.2849 | 0.5126 |
| `hmm_dispersion` | 3.34184 | 4.6593 | 0.12318 | 5.2040 | 0.4202 | 0.6747 |
| `hmm_role_off` | 3.28343 | 4.5646 | 0.12107 | 5.1898 | 0.3445 | 0.6190 |
| `online_update` | 3.25809 | 4.5860 | 0.11905 | 5.3005 | 0.5374 | 0.8215 |
| `pooled_fixed` | 3.57153 | 5.0865 | 0.12918 | 6.0072 | 0.4870 | 0.7875 |

### 5.2 Paired contrasts (left − right; negative is better; 2,000-replicate 9-week-block bootstrap, seed 20261220; player-cluster CI in brackets)

| Contrast | Δ FPTS CRPS (95% week-block CI) [player-cluster CI] | Δ FPTS med MAE | Δ Mean Brier | Δ Min med MAE |
| --- | --- | --- | --- | --- |
| `adaptive_mixture − best_fixed_component` | **−0.01289** [−0.03830, +0.01619] [−0.04250, +0.01825] | −0.0114 | +0.00057 [−0.00033, +0.00146] | −0.0425 |
| `frozen_mixture − best_fixed_component` | −0.00882 [−0.04060, +0.02462] [−0.04079, +0.02478] | −0.0033 | +0.00095 [−0.00020, +0.00221] | −0.0419 |
| `simple_average_mixture − best_fixed_component` | +0.01069 [−0.01426, +0.03483] | +0.0303 | +0.00136 [+0.00009, +0.00285] | −0.0064 |
| **`adaptive_mixture − frozen_mixture`** | **−0.00407** [−0.01212, +0.00349] [−0.01041, +0.00210] | −0.0081 | **−0.00038** [−0.00079, −0.00003] [−0.00067, −0.00011] | −0.0007 |
| `simple_average_mixture − frozen_mixture` | +0.01951 [+0.00280, +0.03343] | +0.0336 | +0.00041 [−0.00023, +0.00111] | +0.0355 |
| `hmm_role_off − best_fixed_component` | +0.08153 [+0.02120, +0.14330] | +0.0594 | +0.00389 | +0.1045 |
| `online_update − best_fixed_component` | +0.05619 [+0.01571, +0.11538] | +0.0808 | +0.00187 | +0.2152 |
| `hmm_current − best_fixed_component` | +0.13380 [+0.04454, +0.22001] | +0.1458 | +0.00523 | +0.1187 |
| `hmm_dispersion − best_fixed_component` | +0.13994 [+0.03407, +0.24058] | +0.1541 | +0.00600 | +0.1187 |
| `pooled_fixed − best_fixed_component` | +0.36963 [+0.24985, +0.45706] | +0.5813 | +0.01200 | +0.9219 |

**Reading.** Point estimates favour the adaptive mixture over frozen and over the best single component, and the frozen mixture over the best single component, but every CRPS interval includes zero: the bounded slice (833 outcomes) does not establish a CRPS difference for the mixtures. The adaptive−frozen Brier difference is small and negative (−0.00038; both week-block and player-cluster intervals exclude zero — a weak signal of better threshold probabilities), while the adaptive−best Brier difference is slightly positive and its interval includes zero. The equal-weight control is worse than the frozen mixture (Δ CRPS +0.0195, week-block CI excludes zero) and worse than the best single component on Brier. **The other five single components are worse than `recent_workload`**, which is the best component (Δ 0 and identical draws); the five deltas are in the table above. **The full-block expected-CRPS probe** — persisted in `full-block-probe.json` on the full `final_validation` HMM-present authoritative-played cohort (14,497 cases / 4,856 outcomes / 9 weeks, the Task 2 common-matched cohort; analytic `w·A − 0.5 w·B w`, not the bounded slice) — gives frozen **3.069728** vs `recent_workload` **3.092423** (Δ **−0.022694**), i.e. the frozen mixture beats the best component on the full block. That full-block difference is not resolvable on this bounded slice, where the best single component's CRPS is 3.2019; the slice's absolute level is higher than the full block, and the diagnostic is descriptive.

### 5.3 Calibration and width (50% / 80% central intervals, weighted)

| Arm | FPTS cov50 | FPTS cov80 | FPTS w50 | FPTS w80 | Min cov50 | Min cov80 | Min w50 | Min w80 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `best_fixed_component` | **0.5046** | **0.7971** | 7.992 | 15.308 | **0.5586** | **0.8331** | 9.598 | 18.075 |
| `simple_average_mixture` | 0.4730 | 0.7635 | 7.351 | 14.229 | 0.4594 | 0.7791 | 7.604 | 15.658 |
| `frozen_mixture` | 0.4798 | 0.7731 | 7.220 | 13.897 | 0.4638 | 0.7871 | 7.602 | 15.376 |
| `adaptive_mixture` | 0.4794 | 0.7755 | 7.248 | 13.952 | 0.4702 | 0.7939 | 7.681 | 15.443 |

**Calibration trade-off:** the mixtures improve CRPS and (for adaptive) Brier, but they are **under-covered** relative to the best single component: FPTS 50%/80% coverage 0.479/0.774–0.776 vs 0.505/0.797 for `recent_workload`, and minute intervals are much narrower (FPTS w80 ≈ 13.9–14.0 vs 15.3; minutes w80 ≈ 15.4–15.7 vs 18.1) with correspondingly lower minutes coverage. All arms' minutes coverage is below nominal (best 0.559/0.833; mixtures 0.46–0.47/0.79). This is a declared calibration regression of the mixture arms and the main reason the mixtures do not merit advancement on this evidence even before the CRPS uncertainty is considered.

**Store-vs-in-memory coverage (6-decimal rounding only).** Contract records round `fpts`/`minutes` to 6 decimals, so a quantile-boundary draw within that rounding of the actual can flip an interval indicator. Store-derived vs full-precision in-memory coverage differences (2,499 cases; recorded in `run.json` as `storeAgreementMaxAbsDiff` and `storeAgreementCoverageCaseDifferences`): FPTS cov50 differs by **2–5 cases** — best +3 (store 0.5058 vs memory 0.5046), equal +2 (0.4738 vs 0.4730), frozen +3 (0.4810 vs 0.4798), adaptive **+5** (0.4814 vs 0.4794, Δ **0.0020**); FPTS cov80 by **1 case** (+0.0004) for best, equal and adaptive (0 for frozen); frozen minutesCoverage50 by **1 case** (+0.0004); all other coverage indicators differ by 0. Accuracy metrics agree to ≤ 2.7e-5 (mean Brier; CRPS and median MAE to ≤ 1e-8) and widths to ≤ 2e-8. The §5.3 tables are the full-precision in-memory scorecard (`evaluation/scorecard.json`); the contract-store replay is `evaluation/store-scorecard/`; the diffs are in `run.json`. No conclusion changes.

### 5.4 Adaptive weight trajectory and week-to-week stability

Adaptive weights per ISO week (update at Monday 12:00Z; feed = component-complete slice forecasts with label known before the cutoff):

| Week | Cutoff | Feed cases (outcomes) | `hmm_dispersion` | `hmm_role_off` | `recent_workload` | L1 vs frozen | L1 step |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| W43 | 2026-10-19 | 0 (0) | 0.1332 | 0.3722 | 0.4947 | 0.0000 | — |
| W44 | 2026-10-26 | 216 (72) | 0.0068 | 0.4432 | 0.5500 | 0.2528 | 0.2528 |
| W45 | 2026-11-02 | 534 (178) | 0.0031 | 0.4469 | 0.5500 | 0.2601 | 0.0073 |
| W46 | 2026-11-09 | 798 (266) | 0.0091 | 0.4409 | 0.5500 | 0.2480 | 0.0121 |
| W47 | 2026-11-16 | 1,056 (352) | 0.0146 | 0.4354 | 0.5500 | 0.2371 | 0.0109 |
| W48 | 2026-11-23 | 1,356 (452) | 0.0364 | 0.4136 | 0.5500 | 0.1936 | 0.0435 |
| W49 | 2026-11-30 | 1,602 (534) | 0.0443 | 0.4057 | 0.5500 | 0.1777 | 0.0159 |
| W50 | 2026-12-07 | 1,893 (631) | 0.0772 | 0.3728 | 0.5500 | 0.1118 | 0.0658 |
| W51 | 2026-12-14 | 2,211 (737) | 0.0886 | 0.3614 | 0.5500 | 0.1107 | 0.0227 |

* `hmm_current`, `online_update` and `pooled_fixed` remain exactly 0 (zero frozen weight; KL prior pull). `recent_workload` moves to the 0.55 cap from W44 on and stays pinned there; `hmm_role_off` rises temporarily to 0.447 then falls back to 0.361; `hmm_dispersion` collapses to ≈0.003–0.015 early and recovers to 0.089 by W51.
* **Stability:** the adaptive vector moves away from frozen only modestly: mean L1 distance from frozen **0.199** (0.19897; max 0.260 at W45, min 0.111 at W51); after the initial W43→W44 step (L1 0.253), the seven subsequent week-to-week L1 steps are **0.0073–0.0658** (mean **0.0255**). Frozen weights have zero step change by construction; the equal-weight control is constant; the best-component control is constant. The W43→W44 move is driven by the first 72 known outcomes: `recent_workload` has the lowest recency-weighted component CRPS, so the KL update raises it to the cap and strips weight from the HMM arms; later weeks partly restore `hmm_dispersion`.
* No look-ahead: at every cutoff the feed contains only outcomes whose verified label `knownFrom ≤ cutoff`; the W51 cutoff (2026-12-14T12:00Z) admits outcomes through 2026-12-12 (Saturday), and the W43 cutoff admits none (first label known 2026-10-23).

### 5.5 Coverage over the full eligible cohort (`final_validation`, 30,831 cases)

| Cohort | Cases | Outcome states | Component presence |
| --- | ---: | --- | --- |
| Full `final_validation` block | 30,831 | authoritative played 14,667; verified DNP 5,730; provisional/unverified 10,434 | HMM arms (all three) 29,942 (97.12%); `online_update`/`pooled_fixed`/`recent_workload` 30,831 (100%) |
| `final_validation` authoritative played | 14,667 | — | HMM arms 14,497 (98.84%); candidate arms 14,667 (100%); common 14,497 |

| Arm | Issued | Fallback | Abstained | Available | On authoritative played |
| --- | ---: | ---: | ---: | ---: | ---: |
| `best_fixed_component` (`recent_workload`) | 30,831 | 0 | 0 | 30,831 (100%) | 14,667 (100%) |
| `simple_average_mixture` | 29,942 | 889 (2.88%) | 0 | 30,831 (100%) | 14,667 (100%) |
| `frozen_mixture` | 29,942 | 889 (2.88%) | 0 | 30,831 (100%) | 14,667 (100%) |
| `adaptive_mixture` | 29,942 | 889 (2.88%) | 0 | 30,831 (100%) | 14,667 (100%) |

The 889 fallback cases are exactly the cases where the HMM arms are unavailable; the mixtures renormalise to `recent_workload` alone (the only remaining positive-weight component), and the best-component arm is `recent_workload` itself. On the bounded 2,499-case slice every arm is issued on every case (common cohort by construction). Diagnostic provenance means these are `diagnostic` categories in the shared evaluator's coverage table even though the raw record status is `issued`/`fallback`; the scorecard `rawStatusCounts` confirms `issued: 2,499` for all four arms.

## 6. Audit evidence (tests + fixtures)

31 tests in `tests/test_challenger_ensemble.py` pass (`model.test_challenger_ensemble`), against static fixture exports in `model/fixtures/prospective-2027/ensemble/` (21 cases × 3 leads, 4 components, 16 draws; `rescoreable/` with 2 cases × 2 box-line components, 8 draws) plus the real retained Task 2 predictions for the §5 diagnostic.

| Audit item | Evidence |
| --- | --- |
| Delayed finals excluded until `knownFrom` | Fixture 4th eval outcome (target 2026-02-09; 7th of the 8 labels) known 2026-02-11: absent from W07 (cutoff 2026-02-09T12:00Z) feed (3 outcomes / 9 cases), present at W08 (4 outcomes / 11 component-complete cases); manual recency-weighted CRPS matches `componentRecentCrps`. |
| Corrected final (`revision 2`) | Fixture 1st eval outcome (target 2026-02-02) rev 2 (actual 29.5, known 2026-02-10) used only after its `knownFrom`; W07 matches rev 1 (actual 28.0); W08 matches rev 2; conflicting same-revision content raises `EnsembleStateConflictError`; exact replay is ignored. |
| Inclusive `knownFrom <= cutoff` boundary | Direct test: a label whose `knownFrom` equals the W07 cutoff enters that update (4 outcomes / 11 cases); shifting it one second later excludes it (3 outcomes / 9 cases) and changes `componentRecentCrps`. |
| Ties | `empirical_crps` on all-equal draws, duplicate values and zero-CRPS mass; `case_pair_expectation` on integer ties vs brute force; allocation largest-remainder tie order stable; mixture expected CRPS equals brute-force selection expectation. |
| Missing component / fallback | Fixture missing best component (`comp_mean`) on one case: frozen renormalises to `comp_trend` 1.0 (draws equal that component's exactly), equal weights renormalise to three components at 1/3, best-component arm abstains (`no_component_available`); all-positive-missing → declared best component fallback; all-missing → abstain. Real full-block coverage: 889 fallback, 0 abstain. |
| Scoring / case mismatch rejected | Score-only component with mismatched `scoringVersion` raises; unknown case key, duplicate cases, misaligned `drawIds` (`1..N`), wrong draw length, non-finite draws, out-of-range minutes all raise `EnsembleContractError`; score-only component **without explicit `scoringVersion`** rejected — covered by a direct test (gap closed in the 2026-12-31 correction; 32 tests). |
| Score-only vs rescoreable | Rescoreable fixture: selected whole box lines match the selected component's rows and aligned minutes exactly; primary-weight fpts and alternate-weight fpts both match independent `model.scoring_line.score_box_arrays` rescoring; identity weight on one component reproduces its rescored lines; score-only components in rescoreable mode are `incompatible` and renormalised; score-only mode rejects an alternate scoring revision. |
| Resume with exactly the same weights | State payload JSON round trip → `AdaptiveEnsemble.resume` replays every recorded cutoff with bit-identical weight vectors (`np.array_equal`), identical feed counts and component CRPS; extending original and resumed states to a new cutoff gives identical weights; replayed history is not duplicated; tampered history or an altered label feed raises `EnsembleStateConflictError`. |
| Idempotent state/update | `weights_at(cutoff)` is a pure deterministic function of frozen weights, hyperparameters and labels known at the cutoff; repeated calls return the cached identical record; `add_label` replay is idempotent. |
| Same cohort across matched runs | Fixture: evaluator common cohort = 11 for all arms where the best-component arm abstains on the missing case; standalone coverage 11 vs 12 reported separately. Real slice: common = 2,499 for every arm; all matched contrasts use the same pair mask. |
| Coverage over full cohort | Fixture coverage counts match `expected.json`; real `coverage.json` full-block and slice tables above; presence derived from merged Task 2 `{arm}Present` metadata only (no draws needed). |
| Fit-cutoff binding | Manifest binds `fitCutoffUtc` (2026-04-17, 5 days after the last fit target 2026-04-12 and 3 days after the last fit label 2026-04-14), fit cohort case-key hash, frozen weights, component source hashes, tuning hash and `cutoffPolicy.fitCutoff`; validation rejects tampered cutoff/weights and evaluation origins at/before the fit cutoff; `check_fit_cutoff_binding` passes on slice and full block (62 distinct origins, first 2026-10-14T12:00Z, last 2026-12-14T12:00Z). |
| Contract records / store | Fixture 320-draw round trip: records are `retrospective_diagnostic`, `diagnostic=true`, `fitCutoffUtc` bound, fallback metadata on fallback records, abstained record without result; append is atomic and replay idempotent; `validate_store` passes; `evaluate_store` matches in-memory metrics to rounding tolerance. Real store: 9,996 records (4 arms × 2,499), 78.7 MB records (≤ 0.5 GB), status `issued` × 9,996; accuracy metrics agree with full-precision in-memory evaluation to ≤ 2.7e-5 and widths to ≤ 2e-8; interval-coverage indicators differ for FPTS cov50 by 2–5 cases of 2,499 (adaptive +5, Δ 0.0020), FPTS cov80 by 0–1 case (+0.0004) and frozen minutesCoverage50 by 1 case (+0.0004), because contract records round fpts/minutes to 6 decimals and a quantile-boundary draw can flip (see §5.3; `run.json` fields `storeAgreementMaxAbsDiff`, `storeAgreementCoverageCaseDifferences`). |
| Fixture integrity | `python -m model.fixture_integrity verify` → `ok: true` on re-run after the batch fix for the unrelated I.4 sidecar (at review time the tool was stale for that reason only; exit 0, `problemCodes: []`). Fixture bytes are hashed in `model/fixtures/prospective-2027/ensemble/SHA256SUMS` (verified by `finalize_hashes.py`, recorded in `artifact-hashes.json`); fixtures are static exports regenerable with `make_fixture.py`. |

## 7. Gate / decision recommendation (descriptive; no release)

**No candidate from this task should advance to release or serving.** `activationAllowed=false`; the evidence is a bounded, retrospective, already-inspected diagnostic (833 outcomes, 2,499 cases), so it cannot qualify any arm. The independent review (§4) reaches the same conclusion: **pass-with-findings (minor); do-not-advance unchanged**. Specific reading for the reviewer:

1. **Frozen mixture vs best fixed component:** point estimate favours frozen (−0.0088 CRPS) but the 9-week-block CI spans zero ([−0.0406, +0.0246]); Brier is slightly worse and the mixture is narrower/under-covered. Not established on this slice.
2. **Adaptive vs frozen mixture:** point estimate favours adaptive (−0.0041 CRPS, −0.13%), with CI spanning zero ([−0.0121, +0.0035]); a small, consistent Brier improvement (−0.00038, both bootstrap intervals below zero); calibration (coverage/width) essentially unchanged from frozen and still below the best single component. The dev tuning on confirmation weeks W09–W15 was neutral (adaptive ≥ frozen by ~0.001 CRPS), so the positive eval point estimate is not backed by development evidence and must be treated as exploratory.
3. **Simple average** is dominated by the frozen mixture (Δ CRPS +0.0195, week-block CI excludes zero) and by the best single component on Brier.
4. **What would justify a fresh prospective comparison:** a pre-registered protocol with fresh eligible H24 origins (Part I.4 schema) and frozen component exports from genuinely earlier OOF folds (not the inspected Task 2 blocks); primary contrast `adaptive_mixture − frozen_mixture` with a paired one-sided 95% week-block upper bound below zero and predeclared calibration tolerance; secondary `frozen_mixture − best_fixed_component`. The bounded slice here is underpowered for the observed effect sizes (~0.004–0.009 CRPS) and the mixtures' narrower intervals need a calibration criterion before advancement.
5. **Rescoreable ensemble** requires box-line component exports; the Task 2 retained arms are score-only. To test the rescoreable arm prospectively, component producers must export complete coherent box lines per draw (16 canonical counts + aligned minutes).

## 8. Open dependencies and limitations

* **Compatible earlier OOF exports:** genuinely earlier component OOF exports were not available beyond the Task 2 retained paired arms; those are already-inspected retrospective exports. The fit/tuning/evaluation chronology is clean within that data (confirmation → later confirmation → final_validation), and everything is labelled diagnostic. No claim of fresh-prospective evidence is made.
* **Rescoreable arm not run on real data:** Task 2 arms are score-only; rescoreable is implemented/fixture-tested only.
* **Bounded slice power:** 2,499 cases / 833 outcomes / 9 weeks; the hash-stratified slice's best-component level (3.2019) is higher than the full `final_validation` common cohort (~3.09), so absolute levels are slice-specific; contrasts are paired on the same cases.
* **Adaptive update support:** zero-weight frozen components (`hmm_current`, `online_update`, `pooled_fixed`) are frozen at zero by the KL prior pull; re-entry requires a refit. A variant allowing re-entry (e.g. smoothed prior or mixture-objective gradient update including the diversity term) is not tested here.
* **Label availability:** the 2-day lag and Monday-12:00Z cadence are diagnostic conventions; prospective labels should use the verified final-label `knownFrom`/revision evidence from Part I.4.
* **Store/memory rounding:** contract records round fpts/minutes to 6 decimals; reported accuracy tables use the full-precision in-memory scorecard (`evaluation/scorecard.json`), with the contract store scorecard (`evaluation/store-scorecard/`) agreeing to ≤ 2.3e-5 for CRPS/MAE/Brier and ≤ 4.0e-4 for one coverage indicator.
* **Fit/dev overlap disclosure:** the frozen fit uses confirmation W03–W15; the dev-fit prior uses W03–W08 and the tuning split uses W09–W15, so the dev-adapt weeks overlap the frozen fit block (the fit is in-sample for those weeks, the dev prior is not); the evaluation block is disjoint. The 0.001 tolerance and strongest-update tie-break in the tuning rule are deliberate and disclosed; the grid/rule are predeclared in code and the ensemble manifest (no separate timestamped prereg artifact).
* **Manifest wording:** the label policy and code use inclusive `knownFrom <= cutoff`; the manifest prose "fit labels known before fitCutoffUtc" is descriptive only (fit labels are three days inside the cutoff, so the boundary is not load-bearing).
* **No shared edits:** `model/prospective_contract.py`, `model/prospective_eval.py`, `model/ml_ensemble*.py`, shared docs and other agents' files were not modified. Lead-owned envelope merge fix was used for cohort/presence fields.

## 9. Reproduction

```sh
cd /home/aether/Documents/fantasy/fantasy-projections
# tests (31)
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python -m unittest model.test_challenger_ensemble
# regenerate static fixtures (deterministic)
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python model/fixtures/prospective-2027/ensemble/make_fixture.py
# bounded diagnostic (fit+tuning ~88 s, evaluation+store ~60 s; peak RSS ~3.4 GB with 6-arm slice extraction; re-run 2026-12-31 ~149 s)
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python implementation/prospective-2027/part-2-task-7/run_diagnostic.py
# full-block expected-CRPS probe (persisted citation; 14,497 cases / 4,856 outcomes)
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python implementation/prospective-2027/part-2-task-7/full_block_probe.py
# finalize external hashes (handoff, report path ../../..., fixture SHA256SUMS) and verify every recorded file
PYTHONDONTWRITEBYTECODE=1 model/.venv/bin/python implementation/prospective-2027/part-2-task-7/finalize_hashes.py
# fixture integrity (ok:true after the batch fix of the unrelated I.4 sidecar)
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python -m model.fixture_integrity verify
```

Artifact identities are listed in `implementation/prospective-2027/part-2-task-7/artifact-hashes.json` (verified by `finalize_hashes.py`; the report entry is `../../part-2-task-7-adaptive-ensemble-20261230-213350.md`, which resolves to `implementation/part-2-task-7-adaptive-ensemble-20261230-213350.md`) and in the handoff; fixture bytes are in `model/fixtures/prospective-2027/ensemble/SHA256SUMS`. Key hashes: fit evidence `494ed765…` (unchanged), manifest canonical `4f621b85…` (unchanged), forecast-store manifest `1b103e88…` and records `df630331…` (unchanged), fit-evidence file `c7f9932f…`, coverage `9289b257…`, weights `aadd6260…` (all unchanged); after the 2026-12-31 re-run with extended agreement checks: scorecard `7df3d4e2…`, store scorecard `8370b2f5…`, run `866a0b14…`; full-block probe `66d24b94…` (script `4702b129…`), run script `74351949…`, finalize script `ccb723af…`.
