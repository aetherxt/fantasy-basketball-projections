# Part II.8 handoff — shared sequence minutes benchmark

**Status:** retrospective/diagnostic only; `activationAllowed=false`; no
release claim and no candidate enters serving/dashboard. Fit blocks are
already-inspected Task 2 development; forecast blocks are already-inspected
diagnostic blocks. No shared contract modules, `model/ml_*.py`,
`model/online_role_eval.py`, main data, plan docs or other agents' files were
edited; no git commits/pushes.

## Deliverables

| Item | Path | SHA-256 |
| --- | --- | --- |
| Inventory/probe + model + adapter + diagnostic CLI | `model/challenger_sequence.py` (178,886 B) | `30df4643f8d042a87de28c0c7091410281d68b0d5503b1a618a73e1a4090e384` |
| Focused tests (23 tests) | `tests/test_challenger_sequence.py` (+ symlink `model/test_challenger_sequence.py`) | `aa30a24b31a60d1da95f3a594623c2d9edf92e3b08d52e803a869ba54aed278b` |
| Fixture mini coverage DB | `model/fixtures/prospective-2027/sequence/mini_coverage.sqlite3` | `98556be0f6588af9cd52e0e6e32d0887f876f3f42bfa3b622d08706a6aff3812` |
| Fixture expectations | `model/fixtures/prospective-2027/sequence/fixture.json` | `f299f665b9164106b86001db806e4c3b729b479b05f6e153d5ef3bfa3f417369` |
| Inventory JSON / markdown | `implementation/prospective-2027/part-2-task-8/inventory.json` / `inventory.md` | `5a0cd36c…` / `976caf56…` |
| Inventory hash manifest | `implementation/prospective-2027/part-2-task-8/inventory-hashes.json` | `c2998439…` |
| Predeclared settings | `implementation/prospective-2027/part-2-task-8/diagnostic-settings.json` | `7727c18a…` |
| Minutes diagnostic results / tables | `.../minutes-diagnostic.json` / `minutes-tables.md` | `721c95f2…` / `80d36333…` |
| Run metadata (fit digests, timings, RSS, hashes) | `.../diagnostic-run.json` | `344a6d14…` |
| Bounded coherent FPTS subset description | `.../fpts-subset.json` | `03d78aca…` |
| Contract-shaped retrospective store | `.../diagnostic-store/` (forecast-records 21,975,275 B, manifest `e85adc86…`) | records `3671addd…` |
| Shared-runner scorecard (minutes + FPTS) | `.../fpts-scorecard/scorecard.json` / `scorecard-tables.md` | `7e62ffeb…` / `7976c475…` |
| Frozen fold fits (HistGB quantile heads) | `.../fit-artifacts/fold1_dev_to_confirmation.pkl` (8,308,657 B) / `fold2_devconf_to_final.pkl` (8,389,584 B) | `27cca866…` / `c0103296…` |
| Artifact hash manifest (generated at run end) | `.../hashes.json` | `de8c63ca…` |
| Report | `implementation/part-2-task-8-sequence-minutes-20261230-215727.md` | see final message |
| Handoff (this file) | `implementation/prospective-2027/part-2-task-8/handoff.md` | see final message |

Evidence directory total 39 MB. `hashes.json` covers all output artifacts
except itself and the fits/store/scorecard nested files are also listed there;
report/handoff hashes are reported in the final handoff message.

## API / schema (for the coordinator)

`model.challenger_sequence` (importable, no side effects):

- `SequenceData(db_path=TASK2_DB)` — read-only appearance/team-game histories;
  `features_for(player_id, team, target_date, origin_date)` returns the 34
  date-cutoff sequence/context columns; `history_rows(player_id, origin_date)`
  returns played rows with `date <= origin_date - 1 day`.
- `build_inventory(...)` / `write_inventory(output_dir)` / `render_inventory_markdown`;
  `main(["inventory", ...])`.
- `fit_sequence_model(X, y, weights, *, quantiles=QUANTILES, params=None)` →
  dict of 13 HistGB quantile regressors; `predict_quantiles(model, X)` →
  bounded monotone `(n, 13)` knots in `[0.5, 58]`.
- `sample_minutes_draws(quantile_matrix, *, block_priors, n_prior, seeds, n=320)`
  → `(n, 320)` float32 bounded draws with fixed fallback rule
  `λ = 1/(1+n_prior)` for `n_prior ≤ 5` (pure pooled prior at 0).
- `load_light_cases(blocks=..., include_features=True)` → `CaseSet` streaming
  the same labels/dataset cases/features/keys as the shared envelope;
  `verify_light_loader(seq, blocks, limit)` checks keys, cohorts, actuals,
  canonical identity and the full 114-column design matrix against
  `pe.load_retrospective_envelope` (120 cases / 13,680 cells, 0 mismatches in
  the final run). `build_design(env, seq, cases)` → `(X, rows)`;
  `build_case_meta(env, cases, X)` → per-case metadata.
- `evaluate_minutes(meta, arms_draws, *, arms, control, replicates, seed)` →
  scorecard-shaped dict: `coverage` (all eligible + authoritative + debut
  coverage + `excludedFromAccuracy`), `arms[arm].all`/`strata`, `contrasts[pair].all`/`strata`
  (point + week-block + player-cluster bootstrap; same formulas/seed as
  `prospective_eval`). `minutesCrps` uses the identical sorted-draw CRPS
  formula as `fptsCrps`; validated against `pe.evaluate_forecasts` to 1e-10.
- `build_ii1_prior_minutes(meta, *, fallback_minutes, artifact_path, artifact_dir, n=320)`
  → II.1 multi-cutoff prior control draws; chooses the latest artifact with
  `fitCutoff` date strictly before the origin date (`dev_early`, `dev_late`,
  `final_validation`, `diagnostic_repeat`/`prior-artifact`), per-case
  `pooled_fixed` fallback if none; records artifact paths + SHA-256s.
- `select_coherent_subset(meta, total=1200, seed=SUBSET_SEED)`; all
  authoritative debuts + largest-remainder block allocation of hash-ranked
  non-debut cases.
- `sequence_minute_grid(draws, rows_used, prior_pool, target_day, team)` /
  `simulate_sequence_case(seq, prior_pool, draws, *, case)` — same Task 2
  profile/simulator (`online_role_eval.build_recent_profile` +
  `simulate_profile`) with only the normal minute grid replaced by the
  sequence head's distribution (0.5-minute grid + OT points, same templates).
- `run_diagnostic(output_dir=EVIDENCE_DIR, *, smoke=False, fpts_cases=1200,
  bootstrap_replicates=2000, ...)` — full pipeline; `main(["diagnose", ...])`.
  `--smoke` runs bounded subsets only (never evidence).

Contract store schema: `prospective-2027` forecast records, arms
`sequence`, `recent_workload`, `pooled_prior`; one row per arm/case/revision;
provenance `kind="retrospective_diagnostic"`, `diagnostic=true`,
`fitCutoffUtc` = fold cutoff for `sequence` (2026-01-09T12:00:00Z for
confirmation cases; 2026-10-14T12:00:00Z for final_validation +
diagnostic_repeat cases) and block prior-fit origin for retained controls;
`status="issued"`; `result` = `drawIds 0..319`, `minutes` (320), `fpts` (320)
(same precision 6 dp); `consumedSourceCutoffUtc` = origin slot. The store is
bounded: 1,200 cases × 3 arms = 3,600 records (22 MB), manifest sha256
`e85adc86d93bfd4bc7895407b23d9e3dffef15d6a53934f72dec85a45bf7bbd1`.

## Commands and tests

```sh
# 23 focused tests (<2 s), all pass
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python \
  -m unittest model.test_challenger_sequence

# inventory (~25 s, read-only DBs + bounded envelope slice; rewrites inventory artifacts)
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python \
  -m model.challenger_sequence inventory

# full bounded diagnostic (~3 min; rewrites all diagnostic artifacts deterministically)
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python \
  -m model.challenger_sequence diagnose \
  --output-dir implementation/prospective-2027/part-2-task-8

# optional smoke (subsets only; not evidence): add --smoke --output-dir <tmp>
```

Test coverage: fixture DB provenance/observation counts; legacy-blank vs
nonblank revision counts; history/sequence features (DNP excluded from lags:
pA DNP → lag1 = 35 not 0; return run; teammate availability; rest/back-to-back;
zero-history player); held-out rule determinism/share; bounded monotone head
and deterministic refit; rejection of non-played/zero targets; fallback and
mixture bounds/determinism; parity with `pe.evaluate_forecasts` on CRPS, MAE,
50/80 coverage/width, bootstrap CIs; DNP/provisional excluded from accuracy
(mutating DNP draws leaves accuracy unchanged); coherent simulator
rescore/stat identities/determinism/minutes grid; prior-control fallback and
real II.1 artifact multi-cutoff use when present; coherent subset determinism
and debut inclusion; retrospective store round trip, idempotent replay,
`evaluate_store`, `write_scorecard`; nested/flat cohort metadata.

## Coverage, memory, compute, repeatability

- Coverage: 87,153 forecast cases (confirmation 48,738; final_validation
  30,831; diagnostic_repeat 7,584); authoritative played 36,495 cases /
  12,165 outcomes / 24 ISO weeks; verified DNP 15,513 cases; provisional
  played 35,145 cases (no actuals; excluded from accuracy, never zero-filled).
  Debut: 1,028 eligible / 459 outcomes; 204 authoritative / 100 outcomes
  (label cohort); DB zero-history 356 / 175; forecast available 100% for all
  arms; zero abstentions/fallbacks.
- Fits: F1 7,428 rows / 2,476 outcomes, 10.6 s; F2 23,835 rows / 7,945
  outcomes, 14.6 s; 13 quantile models each; fit artifacts 8.31 MB / 8.39 MB.
- Run: 181.9 s end-to-end; peak RSS **2,205 MB** (budget 2,500 MB; current
  RSS by phase ≤ 1,723 MB; `rssMbByPhase` in `diagnostic-run.json`); fit rows
  ≤ 60k; all budget checks true.
- Repeatability: two independent full runs produced identical candidate
  forecast SHA-256
  `f890744af138d7d434859c7e793ef7bd52ff79fa4ca17d9764639ba16bab41af` and
  identical fit row-key digests (`12fbb2d3…` F1, `6928d099…` F2); fits are
  deterministic (`random_state=20261231`, `early_stopping=False`); unit test
  refits twice and compares predictions exactly.
- Coherence: 1,200/1,200 subset cases; FPTS rescore from simulated box lines
  all coherent; line minutes match minute draws; 0 stat-identity violations;
  minutes ∈ [6.5, 58.0], FPTS ∈ [1.8, 46.65].
- Loader check: 120 cases, 13,680 feature cells, 0 mismatches vs shared
  envelope (keys, cohorts, actuals, canonical identity, full design matrix).

## Results (full detail in report + `minutes-diagnostic.json`)

Minutes diagnostic (36,495 authoritative cases / 12,165 outcomes / 24 weeks;
case-weighted, paired vs retained `recent_workload`; week-block 95% CI, 2,000
reps, seed 20261220):

- `sequence`: CRPS 3.7188, med MAE 5.2454, cov50 0.4372, cov80 0.7273,
  W50 7.681, W80 14.795, mean PIT 0.485, PIT cal err 0.0868.
- `recent_workload`: CRPS 3.7316, med MAE 5.2157, cov50 0.5190, cov80 0.7987,
  W50 9.019, W80 16.986, mean PIT 0.496, PIT cal err 0.0351.
- `ii1_prior` (multi-cutoff II.1 opening-role prior; dev_late 49,120 /
  final_validation 29,600 / prior-artifact 8,433 cases; 0 fallbacks): CRPS
  5.5476, med MAE 8.0045, cov50 0.4513, cov80 0.7660.
- `sequence − recent_workload`: CRPS **−0.0128 [−0.0510, +0.0284]**
  (player-cluster [−0.0351, +0.0092]); MAE **+0.0297 [−0.0263, +0.0860]**
  (player-cluster [−0.0068, +0.0651]); cov50 −0.0818, cov80 −0.0714,
  W50 −1.339, W80 −2.191.
- `ii1_prior − recent_workload`: CRPS +1.8160 [+1.7137, +1.9107]; MAE
  +2.7888 [+2.6442, +2.9350].
- By history depth (`sequence` vs `recent` vs `ii1`, CRPS): zero-history 6.780
  vs 7.850 vs 7.058 (Δ −1.071 [−2.163, −0.109]); 1–5 games 4.527 vs 4.853 vs
  6.938 (Δ −0.326 [−0.622, −0.135]); 6–20 games 4.009 vs 4.123 vs 6.190
  (Δ −0.114 [−0.195, −0.036]); 21+ games 3.630 vs 3.611 vs 5.423
  (Δ +0.019 [−0.021, +0.064]; MAE +0.092 [+0.024, +0.163]).
- By block (Δ CRPS `sequence − recent`): confirmation −0.0422 [−0.0753,
  −0.0113]; final_validation +0.0489 [−0.0124, +0.1121]; diagnostic_repeat
  −0.1250 [−0.1748, −0.1107].
- Held-out players (7,476 cases / 2,492 outcomes): Δ CRPS +0.0029 [−0.0513,
  +0.0608], Δ MAE +0.1264 [+0.0387, +0.2229]; in-fit Δ CRPS −0.0168
  [−0.0545, +0.0224].
- Debut label cohort (204 / 100): 7.183 vs 8.421 vs 7.452 CRPS; Δ −1.237
  [−3.113, +0.414] (descriptive). trueRookie 4.106 vs 4.230 (−0.123
  [−0.233, −0.028]); earlyRookie 5.104 vs 5.609 (−0.505 [−1.068, −0.112]).
- Missing covariates: 356 zero-history cases carry missing role/quarter/
  schedule/history; Δ CRPS −1.071 on them; complete-covariate contrast
  −0.002 [−0.042, +0.041].

Bounded coherent FPTS subset (1,200 authoritative cases / 1,067 outcomes;
all 204 authoritative debuts + 996 stratified non-debut; 24 weeks; shared
runner scorecard `fpts-scorecard/scorecard.json`): `sequence` FPTS CRPS
3.125, med MAE 4.457, cov50 0.469, cov80 0.784, mean Brier 0.1017; `recent_workload`
3.322 / 4.678 / 0.477 / 0.771 / 0.1070; `pooled_prior` 4.008 / 5.662 / 0.455
/ 0.730 / 0.1330. `sequence − recent_workload`: FPTS CRPS **−0.198 [−0.277,
−0.121]**, mean Brier −0.0053 [−0.0081, −0.0027], minutes MAE −0.247
[−0.604, +0.097]; per block −0.203 / −0.199 / −0.157. **Caveat:** subset is
debut-enriched by design (17% debuts vs 0.6% full sample); this is
secondary/coherent-path evidence, not a full-cohort FPTS estimate.

## Gate / decision recommendation

Descriptive only; **no release, no advance recommendation** for the sequence
arm as-is. Reasons: pooled minutes CRPS neutral vs `recent_workload`
(CI includes 0), median MAE not better, and intervals are under-dispersed
(cov50 0.437 vs 0.519, cov80 0.727 vs 0.799, PIT cal err 0.087 vs 0.035).
The consistent, interpretable signal is a **cold-start / thin-history gain**
(zero-history, 1–5, 6–20; true-rookie/early-rookie; bounded FPTS subset) that
comes from pooled-prior shrinkage rather than player-identity learning
(held-out slice neutral/worse). Established players, role-change and
teammate-absence cohorts are neutral-to-worse, and the cross-season
final-validation block is slightly negative. Recommended next evidence before
a stronger claim: dispersion recalibration on earlier folds; refit on the
current season's earlier block; a cold-start-scoped comparison against the
strong simplest control on fresh prospective origins under a separately
versioned protocol; full-cohort FPTS only after minutes dispersion is
competitive.

## Open dependencies / notes for the coordinator

- II.1 artifact dependency: `model/challenger_prior.py` + `prior-artifact.json`
  + `priors/*.json`; the final run used the 2026-12-30T21:53Z bundle
  (prior-artifact `29d405c5…`, dev_late `425e3af8…`, final_validation
  `99ca1526…`, dev_early `3b2e3360…`); 87,153/87,153 cases resolved, 0
  fallbacks. If II.1 replaces artifacts, re-run `diagnose` (3 min) and update
  `ii1PriorControl` numbers; sequence/recent numbers are unaffected.
- No shared-module change is requested. If the reviewer wants the sequence arm
  in a registered protocol, it would need a fresh prospective fit/forecast
  cutoff and the dispersion calibration described above; this retrospective
  diagnostic cannot qualify it.
- No unresolved engineering failures; tests and both CLI commands succeed from
  the main checkout using the pinned interpreter. Scratch under `/tmp` only
  (`/tmp/seq-*` logs; no durable dependency). `ii1_prior` artifact is a
  read-only dependency of the control arm only.
