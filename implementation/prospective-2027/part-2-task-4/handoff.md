# Part II.4 handoff — Role- and lead-aware minutes dispersion

- **Assignment:** task-9 / Part II.4 (owner `ii4-dispersion`), shared task board
  `task-9` (claimed, completed with this handoff).
- **Status:** bounded retrospective/diagnostic only; `activationAllowed=false`;
  no serving default, dashboard artifact or release qualification changed.
  Every contract record is `provenance.kind="retrospective_diagnostic"`,
  `diagnostic=true`, `releaseEligibleRate=0.0`. No Git commit/push (files are
  untracked new files below).
- **Report:** [implementation/part-2-task-4-minutes-dispersion-20261230-210531.md](../../part-2-task-4-minutes-dispersion-20261230-210531.md) (SHA-256 `7777423d…`).
- **Full hash manifest:** [hashes.json](hashes.json).
- **Baseline:** Git HEAD `30e2a02d2ea26479b86b50e9a1836b2143285b49`; shared
  modules used: `model/prospective_eval.py` `dd835ed3f4ad7dd59bd1e4d9ff56f13d7cbf8e6a2fe6b6e04bc53146bf84cf97`
  (lead's envelope label-merge fix landed mid-task; Checkpoint-0 contract hash
  was `a363eb8d…`), `model/prospective_contract.py`
  `9e6c1046d33c12516c87c7a209125c91245df939abee0083b9b2fe5e4dbd2ab0`,
  `model/online_role_eval.py` `4d46c0a8d5e74ebb67c5a62cfe751d0a6ddda01c36a96125710d9930a285e46b`
  (not edited). `coordinator/contract.md` read at `8e269cfd…`.

## Changed / added files (all inside this assignment's write scope)

| Path | Role | SHA-256 |
|---|---|---|
| `model/challenger_dispersion.py` | Transform variants, strata, OOF fit/shrinkage, coherent rescoring adapter, audit helpers | `e9436382dbd0ddf98da88af542e7a89de6e33b9e6ab5c250d646f7af55f48d16` |
| `tests/test_challenger_dispersion.py` | 26 focused tests | `6c5fd981a65c4d46d1b905e908ddab63789949189eea72f5ef4c77c9b3a4b37c` |
| `model/test_challenger_dispersion.py` | symlink → `../tests/test_challenger_dispersion.py` | same |
| `model/fixtures/prospective-2027/dispersion/build_fixtures.py` | deterministic fixture generator | `d9207c4534b557d0bcabda776e92b4673fad7e0088f8f0053a7958c5bf730e37` |
| `model/fixtures/prospective-2027/dispersion/cases.json` | 8 synthetic case/feature bundles + expected strata | `59fba58664eafe4dc415f5abcae3b2a8f1acb8a3d7d7789e50f2a5aa823a4104` |
| `model/fixtures/prospective-2027/dispersion/transform-example.json` | synthetic 320-draw base case + golden transform (Task 2 default, narrow, custom bounds) | `8671597f64f18b8de3249ad3dd554040d3b959c26721098a4530028e74d7ec29` |
| `model/fixtures/prospective-2027/dispersion/fit-example.json` | synthetic fold A/B grid metrics + golden pooled/cell/shrinkage fit | `6bf11d412d8223a1eddefd09df35deb19ebc836aeae9f574f3d222938065ece5` |
| `implementation/prospective-2027/part-2-task-4/run_diagnostic.py` | fit / diag / analyze CLI | `1478859859fd9bdfd8a785bff2596c8a0f7415602628e97c7c19ce8059954370` |
| `implementation/prospective-2027/part-2-task-4/fit/` | `base.npz`, `cases.jsonl`, `profiles.jsonl`, `run.json`, `params.json`, `reproduction-check.json` | see `hashes.json` |
| `implementation/prospective-2027/part-2-task-4/diagnostic_repeat/` | primary base artifacts (`base.npz`, `cases.jsonl`, `profiles.jsonl`, `run.json`) | see `hashes.json` |
| `implementation/prospective-2027/part-2-task-4/confirmation_late/` | secondary base artifacts | see `hashes.json` |
| `implementation/prospective-2027/part-2-task-4/store/` | primary contract store (4,800 records) + manifest + append log | manifest `cf3dd849…` |
| `implementation/prospective-2027/part-2-task-4/store-confirmation_late/` | secondary contract store (4,800 records) | manifest `fd9b7689…` |
| `implementation/prospective-2027/part-2-task-4/scorecard/` | primary scorecard JSON + tables | scorecard `68a1cc8c…` |
| `implementation/prospective-2027/part-2-task-4/scorecard-confirmation_late/` | secondary scorecard | scorecard `ee986aa0…` |
| `implementation/prospective-2027/part-2-task-4/analysis-diagnostic_repeat.json` | full audit/strata/tail/cap/OT tables | `6fa47e10…` |
| `implementation/prospective-2027/part-2-task-4/analysis-confirmation_late.json` | secondary audit tables | `9ac120d0…` |
| `implementation/prospective-2027/part-2-task-4/handoff.md` | this note | in `hashes.json` |
| `implementation/part-2-task-4-minutes-dispersion-20261230-210531.md` | report | `7777423d…` |

No changes to shared modules, shared docs, `model/online_role_eval.py`, data
stores or other agents' files. No schema/migration changes (evidence-only JSON/
NPZ artifacts). Scratch: none retained (all outputs are durable under the
evidence directory; no `/tmp` scratch used).

## API / schema

`model/challenger_dispersion.py` (module version `challenger-dispersion-1`,
artifact schema `prospective-2027-dispersion-*`):

- `strata_for(case, features, bins=DEFAULT_BINS) -> dict` with `leadHours`,
  `leadSource`, `leadBin` (`near|mid|far`), `roleUncertainty` (relative HMM
  predictive width), `roleEntropy`, `roleBin` (`low|mid|high`), `roleSource`,
  `historyDepth`, `historySource`, `historyBin` (`thin|medium|deep`),
  `restDaysGap`, `restGapBin` (`short|medium|long`), `cell` (`lead|role|history`
  or `None` when a required feature is missing), `restCell`.
- `transform_draws(base_lines, base_minutes, profile, factor, *, seed,
  bounds=(0.5,58.0), center=None, base_scores=None) -> dict` with coherent
  `lines` (16 integer counts + rounded `min`), `minutes`, `scores`, plus
  centre/median-shift/bound/clip/zero-dispersion diagnostics.  Matches
  `online_role_eval.dispersion_lines` bit-for-bit for non-zero-dispersion
  default-centre/bounds cases; zero-dispersion cases are identity.
- `fit_dispersion(records, *, d_grid=DEFAULT_D_GRID (0.85..2.05 step 0.05),
  shrinkage_grid=(0,10,25,50,100,200,400,800,1600), fold_split_date,
  cell_field="cell", ...) -> params dict`:
  `{pooledFactor, pooledFactorFoldA/B, selectedShrinkageK, cellFactors:
  {cell: {rawFactor, factor, nCases, nOutcomes, shrinkWeight,
  fallbackPooled, rawAtGridBoundary, rawObjective, nFoldAOutcomes,
  nFoldBOutcomes, rawFactorFoldA}}, oof: {shrinkageSelection[], selected,
  rawCellFoldA, pooledFoldA}, fit: {foldA, foldB, all,
  zeroDispersionExcluded}, ...}`.
- `factor_for_strata(params, strata, *, variant="partially_pooled"|
  "pooled"|"raw"|"partially_pooled_rest_gap"|"task2_fixed",
  fixed_factor=1.5) -> {factor, source ("raw"|"pooled"|"cell"|
  "pooled_fallback"|"task2_fixed"), cell, shrinkWeight}`.
- `rescore_lines(lines, weights=PRIMARY_WEIGHTS)`,
  `verify_rescoring(lines, claimed_scores, ...) -> {checkedDraws,
  invalidLines, outOfBoundsMinutes, maxAbsDiff, withinTolerance, failures}`.
- `full_metrics_for_draws`, `fit_metrics_for_draws`, `aggregate_metrics`,
  `aggregate_variant_diagnostics`, `base_draw_diagnostics`,
  `overtime_flags`, `compact_profile` / `profile_from_json`.
- Constants: `DEFAULT_BOUNDS=(0.5,58.0)`, `DEFAULT_D_GRID`,
  `DEFAULT_SHRINKAGE_GRID`, `DEFAULT_BINS`, `DEFAULT_ARMS = (raw, pooled,
  partially_pooled, partially_pooled_rest_gap, task2_dispersion_1p5)`,
  `TASK2_FIXED_FACTOR=1.5`, `LINE_FIELDS`.

Evidence artifacts:

- `fit/base.npz`: `counts` int16 `(N,320,16)` (`LINE_FIELDS` minus `min`),
  `lineMinutes` float32, `baseMinutes` float64, `baseScores` float64,
  `usable` bool, `dGrid` float64, `fit_fptsCrps` / `fit_minutesCrps` /
  `fit_meanBrier` float64 `(N,D)`; `fit/cases.jsonl` metadata (strata,
  actuals, weight, status, cohorts, audit features); `fit/profiles.jsonl`
  compact profile per usable case (`rates`, `conversion`, `countParameters`).
- diagnostic dirs: same base arrays without fit grids plus `run.json`
  (`cases`, `usableCases`, `statusCounts`, `originGroups`, hashes, timings).
- `fit/params.json`: `primary` and `restGapSensitivity` fit dicts,
  `fitFoldMetrics.{inSample,oofFoldB}`, `fitBase`, `inputs`, `fitCutoffUtc`
  (`2026-03-29T00:00:00Z`), `foldSplitDate` (`2026-03-24`).
- Contract store records: `pe.build_retrospective_record` +
  `pe.retrospective_manifest`; arms `raw`, `pooled`, `partially_pooled`,
  `partially_pooled_rest_gap`, `task2_dispersion_1p5`; `actualIssueUtc` =
  case origin slot, `fitCutoffUtc = 2026-03-29T00:00:00Z`,
  `provenance.calibration = {applied, method:"role_lead_aware_dispersion",
  variant, factorInfo:{factor,source[,cell,shrinkWeight]}, bounds,
  center:"issued base median minutes"}`; primary all `issued`, secondary
  4,760 `issued` + 40 `abstained` (`HMM_CURRENT_UNAVAILABLE`, 8 cases × 5 arms);
  320 aligned draws, `drawIds 0..319`, minutes/fpts rounded to 6 decimals.
- `analysis-*.json`: `overall`, `contrasts`, `byStratum` (`leadBin`,
  `roleBin`, `historyBin`, `restGapBin`), `nearTipVsMultiDay`,
  `sparseBuckets` (cells + summaries + fallback counts), `zeroDispersion`,
  `minuteCaps`, `baseCaps`, `overtime`, `leadVsRestGap`, `fitSummary`,
  `rescoringAudit`, `coverage` (from shared scorecard), `store`.

## Exact commands, tests and runtime

```bash
cd /home/aether/Documents/fantasy/fantasy-projections
# tests (26 tests, OK, 0.33 s)
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python -m unittest model.test_challenger_dispersion -v

# fit fold + params (564.4 s; 2 workers; 16 origin groups; read-only DB)
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python \
  implementation/prospective-2027/part-2-task-4/run_diagnostic.py fit --workers 2

# primary diagnostic (diagnostic_repeat): generate 200.8 s, analyze 114.2 s
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python \
  implementation/prospective-2027/part-2-task-4/run_diagnostic.py diag --slice diagnostic_repeat --workers 2
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python \
  implementation/prospective-2027/part-2-task-4/run_diagnostic.py analyze --slice diagnostic_repeat --reset-store

# secondary diagnostic (confirmation_late): generate 128.9 s, analyze 107.9 s
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python \
  implementation/prospective-2027/part-2-task-4/run_diagnostic.py diag --slice confirmation_late --workers 2
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python \
  implementation/prospective-2027/part-2-task-4/run_diagnostic.py analyze --slice confirmation_late --reset-store

# fixtures (deterministic; only if regenerating)
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python \
  model/fixtures/prospective-2027/dispersion/build_fixtures.py
```

Runtime: fit + primary diagnostic = **879.4 s (14.7 min)**; both slices total =
**1,116 s (18.6 min)**; fit reproduction check 315.9 s.  Evidence ≈ 108 MB
(two stores 36 MB + 35 MB; 4,800 records each).  Memory was not separately
instrumented; 2 worker processes, read-only immutable DB, bounded slices.

Store/runner verification performed: `pc.load_forecast_package` on both
stores; `pe.evaluate_store` produced both scorecards; primary coverage
`960/960` authoritative played available (`100%`), secondary `952/960`
(`99.17%`, `8` abstained); `releaseEligibleOnAuthoritative=0`; provenance
`retrospective_diagnostic`; `forecastCategoriesOnAuthoritative` primary
`diagnostic 960`; secondary `diagnostic 952, abstained 8`.

## Cohort counts and key results

| | Fit fold (dev) | Primary `diagnostic_repeat` | Secondary `confirmation_late` |
|---|---:|---:|---:|
| Targets | 2026-03-20..03-29 | 2026-12-16..12-28 | 2026-04-05..04-15 |
| Authoritative played cases | 2,328 | 3,174 in block; 960 sampled | 1,302 in block; 960 sampled |
| Learning / usable base | 2,308 (20 unavailable; 13 zero-disp usable, excluded) | 960/960 sampled (block label-usable 3,169/3,174) | 952/960 (8 abstained; block 1,294/1,302) |
| Distinct outcomes | 776 | 320 (of 1,058) | 320 (of 434) |
| Origin groups | 16 | 18 | 13 |
| ISO weeks | 3 (W12–W13 target weeks) | 3 (W51–W53) | 2 (W14–W15) |
| Lead split (cases) | near 776 / mid 776 / far 776 | 320 / 320 / 320 | 320 / 317 / 315 |
| Role bins low/mid/high (cases) | 803 / 809 / 696 (+20 missing) | 282 / 383 / 295 | 318 / 330 / 304 |
| History thin/medium/deep | 271 / 1,312 / 745 (+20) | 77 / 229 / 654 | 114 / 424 / 414 |
| Zero-dispersion usable cases | 13 (excluded) | 0 | 9 |
| Base draws below 0.5 | — | 33 draws / 14 cases | 73 draws / 33 cases |
| Base draws above 48 | — | 0 | 10 cases / 5 outcomes |
| `overtimeTrigger` cohort | 106 | 33 cases / 20 outcomes | 22 / 21 |
| Origin-known OT tendency | — | 99 / 46 | 150 / 64 |
| `forecast_lead_hours` missing | 2,328/2,328 | 3,174/3,174 | 1,302/1,302 |

Fit: `d_pooled = 1.55` (fold A 1.40, fold B 1.55); OOF `k` grid best **k = 50**
(objective 7.2390 vs pooled-A 7.2413, raw-cell 7.2499; tie-break Brier
0.11307); raw cell `d_hat` 1.00–2.00, final shrunk factors 1.309–1.726,
shrink weights 0.194–0.792; 27 cells; all fit params reproduce exactly from
saved grid arrays (`fitReproductionAllTrue`).

Primary `diagnostic_repeat` (960 cases / 320 outcomes / 3 weeks):

| Arm | FPTS CRPS | Min CRPS | FPTS c50/c80 | Min c50/c80 | Min w80 | Mean Brier |
|---|---:|---:|---|---|---:|---:|
| raw | 2.9795 | 3.6712 | 0.428/0.733 | 0.312/0.579 | 9.004 | 0.10666 |
| pooled | **2.9691** | **3.5654** | **0.475/0.787** | **0.457/0.743** | 13.914 | 0.10664 |
| partially_pooled | 2.9706 | 3.5735 | 0.468/0.779 | 0.450/0.725 | 13.473 | 0.10664 |
| partially_pooled_rest_gap | 2.9647 | 3.5687 | 0.466/0.775 | 0.451/0.722 | 13.456 | 0.10646 |
| task2_dispersion_1p5 | 2.9707 | **3.5654** | 0.474/0.778 | 0.446/0.731 | 13.475 | 0.10663 |

Contrasts: pooled−raw −0.0104 FPTS / −0.1058 min; partial−raw −0.0089/−0.0977;
partial−pooled +0.0015/+0.0081; restgap−partial −0.0059/−0.0048; task2−raw
−0.0088/−0.1058.  Week-block bootstrap (2,000 reps): pooled−raw FPTS CRPS
−0.01036 [−0.02431, −0.00956], partial−raw −0.00886 [−0.01399, −0.00517].

Secondary `confirmation_late` (952 usable / 320 outcomes / 2 weeks): raw
3.5220/4.9126; pooled 3.5130/**4.6645**; partial 3.5120/4.6823; restgap
**3.5112**/4.6803; task2 3.5174/4.6758.  FPTS c80: raw 0.6345 → pooled/partial
0.7006; min c80 raw 0.4590 → pooled 0.6471 / partial 0.6429.  partial−pooled
−0.0009 FPTS / +0.0178 min.

Median drift: 0 in every case in both slices (max |shift| 7.1e-15; 0 cases
> 0.5 min) despite lower/upper bound clipping; centre fixed on issued base
median.  Exact rescoring: 307,200 / 304,640 draws per arm, **0 invalid lines,
0 out-of-bounds minutes, max abs diff 0.0, within 1e-9 = True** (raw included).
Sparse buckets: primary 11/26 cells <20 outcomes (124 cases/53 outcomes); raw
3.072/4.213 → pooled 3.050/4.057 → partial 3.060/4.080; secondary 7 cells (68
cases/41 outcomes): raw 3.478/6.968 → pooled 3.751/6.546 → partial 3.748/6.608.
Zero dispersion: primary 0; secondary 9 cases/7 outcomes — guard makes arms
identity (all 5.793 FPTS CRPS vs 7.517 before guard).  Overtime: primary
`overtimeTrigger` raw 5.061/8.602 → pooled 5.014/8.136; secondary base>48
cases 10/5 outcomes raw 4.524/1.124 → pooled 4.750/1.546 (widening hurts
already-OT-range base forecasts); realised >48 labels absent in both slices
(max actual 43.77 / 43.82 min).  Rest gap vs lead: far lead ⇒ 100% long rest;
near spans short/medium/long; rest-gap sensitivity arm ≈ lead-based partial;
lead interaction unstable (secondary near-tip FPTS CRPS raw 3.494 vs pooled
3.507 vs partial 3.519, while multi-day improves: raw 3.536 → partial 3.509).

## Gate recommendation (descriptive; no release)

- **No candidate advances; `activationAllowed=false`; serving model unchanged;
  no release statement.**  Bounded diagnostic on inspected blocks, 320
  outcomes / 2–3 weeks per slice.
- **Recommended strongest simpler arm for any future prospective comparison:**
  `pooled` dispersion-only (refit `d = 1.55`; Task 2's fixed 1.5 is equivalent
  within noise).  Consistent minutes CRPS/coverage gains and small FPTS CRPS
  gains on both slices, with no role/lead complexity.
- **Partially pooled role/lead-aware variant:** not supported over pooled by
  this diagnostic (mixed FPTS CRPS, worse minutes CRPS, no coverage gain;
  sparse-cell and lead interactions unstable).  Descriptive only; do not
  advance as a release candidate.
- **Follow-ups:** upper-tail/OT guard for base draws > 48 min; keep
  zero-dispersion identity; larger fit fold and more diagnostic weeks to
  estimate lead/role interactions; explicit uncapped OT label evidence; frozen
  separately versioned protocol with fresh eligible origins before any
  prospective test; reviewer owns candidate selection / final release.

## Open dependencies

1. `forecast_lead_hours` unavailable in the Task 2 envelope
   (`target_scheduled_tipoff_known=0`); `leadHours` uses replay tipoff.
   Origin-known scheduled tipoff is needed for a true pre-tip implementation
   (fallback path implemented + tested).
2. History-depth distribution shift (fit 32% deep vs primary 68% deep; fit
   max depth ~70 vs primary 100+); thin/medium cells have 12–39 fit outcomes.
3. Realised target-game overtime exposure > 48 min is almost absent from
   Task 2 labels (max 48.49 in confirmation; none in our slices; actual max
   43.77/43.82).  OT conclusions rely on trigger cohort, origin-known OT
   tendency and base draws > 48; needs uncapped OT label evidence.
4. Bounded sample: 320 outcomes/slice, 3/2 ISO weeks, inspected blocks only;
   week-block CIs descriptive.
5. Lead interaction not stable across fit/diagnostic windows; needs more
   chronological folds before a lead-aware partial scale can be justified.
6. Fit artifact predates final zero-dispersion guard: params reproduce exactly
   from saved artifacts (`fit/reproduction-check.json`; `fitReproductionAllTrue`),
   and `fit/params.json` `inputs.script.sha256` is the fit-stage script snapshot;
   frozen store manifests reference that params hash.
7. Not registered in any protocol/dashboard; `online_role_eval.py` untouched
   (`hmm_dispersion` remains Task 2's 1.5 arm).  No migration/consumer changes;
   `prospective_eval.py` was updated by the lead during the task for the
   envelope label merge (working-tree hash `dd835ed3…`).
