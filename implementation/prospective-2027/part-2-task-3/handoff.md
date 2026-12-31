# Part II.3 handoff — duration-aware role transitions

Owner: `ii3-duration` (task-8). Status: **retrospective/diagnostic only**
(`activationAllowed=false`; all 5,600 store records are
`retrospective_diagnostic` with `diagnostic=true`; inspected blocks
`development` for fit and `diagnostic_repeat` for evaluation). No candidate is
recommended for release/advancement.

Report: `implementation/part-2-task-3-duration-transitions-20261230-205237.md`
Evidence: `implementation/prospective-2027/part-2-task-3/`

## Reviewer corrections applied (2026-12-31)

Independent review: `implementation/prospective-2027/coordinator/review-ii1-ii4.md`
(§3.3; verdict **pass-with-findings**, do-not-advance unchanged, no
gate-changing findings). Corrections applied without changing the store,
hazard parameters, scorecards or gate:

1. **Teammate-return hazard increment:** at age 1 duration hazard is returned
   **0.5377** vs still-absent **0.4775** = **+0.060**; the earlier `+0.034`
   is returned vs pooled/default (0.5038). Constant: returned 0.446 vs absent
   0.404 = +0.042 (+0.026 vs default). Report §2/§8.3 fixed.
2. **`run.log` explained:** preserved unchanged as the historical 04:07–04:16Z
   forecast-run log (it ends with a `KeyError: 'caseKey'` from the old inline
   evaluation block *after* the store + audit were complete).
   `run-log-note.md` records the timeline and validation; report §10
   explains. Evaluation ran afterwards via `evaluate_slices.py`; the current
   `run_diagnostic.py` delegates to `evaluate_slices.py` and
   `finalize_artifacts.py`.
3. **II.2 composed arm non-reproducible/pending:** run used the prior II.2
   module (run-time sha not recorded; current `aa7ba816…`); frozen params
   `ad6a8848…`; `build_robust_profile` missing-count prior behaviour differs
   from current; composed metrics are diagnostic-optional and not used in the
   gate. `case-manifest.json`/`run-summary.json` now record
   `status=non-reproducible-pending`, `runTimeModuleSha=null`,
   `reproducibleFromCurrentSources=false`.
4. **Hash convention:** `748847c3…` is the **canonical manifest hash**
   (in records and `run-summary.manifestSha256`); `store/manifest.json` file
   SHA-256 is `c2452002…` (`run-summary.manifestFileSha256`). Other file
   hashes are SHA-256 of file bytes.

Metrics artifacts (`evaluation-summary.json`, `duration-effect-isolation.json`,
`scorecards/`), store records and the gate are unchanged.

## Deliverables

| Path | Role |
| --- | --- |
| `model/challenger_duration.py` | episode construction/censoring, discrete-time hazard fit (constant + duration), origin role-state resolution, fixed recent-workload emission adapter + moment-matched mixture, aligned-draw forecast adapter, audit helpers, lazy II.2 composition hook |
| `tests/test_challenger_duration.py` (+ `model/test_challenger_duration.py` symlink) | 15 tests: censoring/person-period likelihood, teammate-return covariate, frozen hazard shapes, logistic recovery, four audit cases, no-leakage invariance, stable-arm parity, blend moment matching, II.2 hook |
| `model/fixtures/prospective-2027/duration/` | `audit-cases.json` (4 audit cases incl. realized future rows/return dates), `fit-episodes.json` (censoring + teammate-return episodes), `prior-pool.json`, `hazard-params.json` (frozen dev fit), `expected.json` |
| `implementation/prospective-2027/part-2-task-3/` | `hazard-params.json`, `case-manifest.json`, `transition-audit.jsonl`, `duration-effect-isolation.json`, `evaluation-summary.json`, `run-summary.json`, `run.log` + `run-log-note.md`, `store/`, `scorecards/` (14 slices), scripts `build_fixtures.py`, `run_diagnostic.py`, `evaluate_slices.py`, `finalize_artifacts.py` |
| `implementation/part-2-task-3-duration-transitions-20261230-205237.md` | report |

No edits outside the task write scope; no git commit/push. Shared contract
modules, `online_cohorts.py`, `online_role_eval.py`, shared docs and other
agents' files were read only (DB opened `mode=ro&immutable=1`).

## API / schema

Module constants: `VERSION="challenger-duration-1"`,
`HAZARD_PARAM_SCHEMA="duration-hazard-params-1"`,
`ARM_FIXED="fixed_workload"`, `ARM_CONSTANT="constant_hazard"`,
`ARM_DURATION="duration_hazard"`, `ARM_II2_COMPOSED="ii2_robust_duration"`,
`EPISODE_WINDOW=5`, `REVERSION_FRACTION=0.5`,
`DEFAULT_FIT_FOLD_END="2025-12-15"`.

Episode fit:
- `appearance_still_shifted(trigger, appearance, fraction=0.5) -> bool`
  (half-jump persistence rule; minutes OR opportunity rate; starter for
  `starter_change`).
- `build_role_episode_table(records, window=5, fraction=0.5)` — Task 2
  `roleEpisode` records → `{duration, event, censored, censorReason,
  direction, contraction, teammateAbsent, appearances, trigger, ...}`;
  `censorReason ∈ {none, window_end, season_end_or_data_end, no_follow_up}`.
  `episode_table_summary(table)`.
- `load_outcome_index(path)` / `build_outcome_index_from_records(rows)`;
  `teammate_evidence(index, trigger_game_id, trigger_date, player_id, team)`
  (verified high-minute teammate DNP at trigger); `teammate_returned_by(index,
  evidence, last_known_day)`; `attach_teammate_evidence(table, index)`.
- `build_person_period(episodes)` — discrete-time survival rows
  `{t, event, contraction, teammate_absent, teammate_returned}`; censored
  episodes contribute shifted survival rows.
- `fit_logistic_ridge(X, y, penalty, features)`;
  `fit_episode_hazard(rows, form, penalty)`; `predict_hazard(model, t, ...)`;
  `hazard_curve(model, ...)`; `select_and_fit_hazard(episodes,
  fit_fold_end, penalty_grid)` → frozen `hazard-params.json`:
  `{schemaVersion, window, reversionFraction, fitFoldEnd, folds,
  episodeSummary, constant: {form, penalty, features, coefficients,
  standardErrors, fitNll, hazardCurve{default,contraction,teammateAbsent,
  teammateReturned}}, duration: {...}, candidates, selectionRule}`.
  Forms: `constant`, `duration_log`, `duration_dummies`, `duration_log_t1`.

Forecast adapter (origin-known rows only; filters `date < origin_day`):
- `resolve_role_state(rows, origin_day, case=None)` → `{roleChange, age,
  direction, triggerDate, triggerGameId, triggerTypes, trigger,
  postTriggerAppearances, episodeActiveAtOrigin, playedCount, lastRowDate}`.
- `load_prior_pool(block)` (maps `diagnostic_repeat→diagnostic.pkl`);
  `load_recent_params()`; `build_fixed_workload_profile(rows, target_day,
  team, prior_pool, recent_params, arm_label)` (Task 2 `recent_workload`).
- `blend_profiles(pre_profile, all_profile, weight, target_day, team,
  templates)` — moment-matched Gaussian-mixture minutes + linear rates/
  conversion/count means, same `_minute_grid` template mechanism.
- `build_duration_profile(case, rows, prior_pool=..., recent_params=...,
  hazard_params=..., arm=..., origin_day=..., teammate_evidence=...,
  profile_builder=...) -> (profile, meta)`; `meta` contains
  `{role, transition:{mode, hazard, weight, teammateAbsent,
  teammateReturned, hazardModel}, emission:{mHat, preMHat, allMHat, weight,
  originDay, lastKnownDate}, teammateEvidence}`.
  `teammate_evidence` keys: `absentAtTrigger`, `returnedBeforeOrigin`
  (or `teammateReturnedBeforeOrigin`), plus `triggerGameId/triggerDate`.
- `forecast_case(case, rows, prior_pool=..., recent_params=...,
  hazard_params=..., arms=(...), origin_day=..., teammate_evidence=...,
  profile_builder=...) -> {arm: {fpts(320), minutes(320), status, reason,
  present, meta}}`. Same case seed/320 draws for every arm.
- `origin_known_rows(rows, origin_day)`; `audit_no_return_leakage(case, rows,
  ..., future_variants=[...])` → invariant summary.
- `ii2_adapter_status()` → `{available, module, paramsPath, paramsSha256,
  moduleSha256, reason}`; `build_ii2_profile_builder(status)` returns a
  `(rows, target_day, team, prior_pool, recent_params, *, arm_label)` callable
  wrapping `model.challenger_robust_workload.build_robust_profile`; raises
  `RuntimeError` with `ii2_*` reason when unavailable (stub path).

Store: `implementation/prospective-2027/part-2-task-3/store/` —
`manifest.json` (arms `fixed_workload`, `constant_hazard`, `duration_hazard`,
`ii2_robust_duration`; drawCount 320; provenance kind
`retrospective_diagnostic`), `forecast-records.jsonl` (5,600 records,
1,400 per arm, all `issued`), `append-log.jsonl`. Validated by
`prospective_contract.validate_store` (5,600 distinct row keys, 0 conflicts).
Per-case transition/emission audit: `transition-audit.jsonl` (1,400 rows/arms).

## Commands

Run from `/home/aether/Documents/fantasy/fantasy-projections` with
`PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 TMPDIR=/tmp` and
`model/.venv/bin/python`:

```bash
# tests (15 tests, OK)
model/.venv/bin/python -m unittest model.test_challenger_duration

# freeze fit + fixtures (deterministic params; generatedAtUtc changes hash)
model/.venv/bin/python implementation/prospective-2027/part-2-task-3/build_fixtures.py

# full diagnostic (evidence ~80 s + forecasts 392 s + eval 19 s)
model/.venv/bin/python implementation/prospective-2027/part-2-task-3/run_diagnostic.py

# re-score / re-finalize from frozen store, no DB / no forecasts
model/.venv/bin/python implementation/prospective-2027/part-2-task-3/evaluate_slices.py
model/.venv/bin/python implementation/prospective-2027/part-2-task-3/finalize_artifacts.py
```

Note: `run_diagnostic.py` was refactored after the 04:07–04:16Z run to
delegate evaluation to `evaluate_slices.py` and manifests to
`finalize_artifacts.py`; the current store/audit/summary artifacts were
produced by the 04:07–04:16Z forecast run followed by those two scripts.
That forecast run's historical log (`run.log`) ends with a `KeyError` from the
old inline evaluation block *after* the complete store/audit were written; it
is preserved unchanged and annotated in `run-log-note.md` / report §10. The
store validates (5,600 records, 0 conflicts) and every reported number
re-derives from store + audit + envelope (`evaluate_slices.py` ~19 s; the
independent reviewer recomputed the same metrics).
Rerunning the chain reproduces the same store idempotently (5,600 records;
same content hashes) with the same frozen hazard parameters. Observed peak
RSS 2,597 MB; store 33 MB; evidence dir ~40 MB.

## Tests

`model/.venv/bin/python -m unittest model.test_challenger_duration` →
**Ran 15 tests in 1.2 s — OK** (also `python model/test_challenger_duration.py`).
Coverage: episode durations/censoring/person-period likelihood incl.
right-censored survival and events/exposure MLE; teammate-return covariate;
frozen hazard curve shapes/crossing/teammate ordering; logistic recovery;
short rotation (duration weight < constant; returned hazard > pooled); durable
midseason increase (age 5; duration weight > constant; duration `mHat` between
pre and all); no teammate evidence (pooled curve at age 2); season-end
censoring + future filtering + realized-return invariance; stable-arm
identical draws and fixed arm = recent-workload profile; blend moment matching;
II.2 composition hook (executes composed arm when adapter available, clean
stub `RuntimeError` otherwise).

## Counts and coverage

- Fit: 1,061 development role episodes (963 events, 98 right-censored at
  window end, 2,169 exposure appearances; 94 teammate-absent-trigger); fit
  fold 572 / validation 489.
- Selection: `diagnostic_repeat`, R1 lead; 1,400 cases = all 923 role-change +
  477 deterministic stable sample; 12 origins; 3 ISO weeks; 320 draws/case.
  Outcome states (all selected): verified_played 615, verified_dnp 189,
  unverified 596.
- Primary next-appearance slice: 1,165 cases (764 role, 401 stable), 513
  authoritative (355 role, 158 stable). 235 cases excluded because the player
  appeared on the origin day (target is a second appearance ahead) — sensitivity
  only.
- Coverage: every arm issued on 1,400/1,400 cases and 1,165/1,165 primary
  cases (0 abstained, 0 fallback, 0 error; 100% result-bearing
  `retrospective_diagnostic`). Retained `hmm_current` abstained on 3 of 1,400.
- Primary cohort sizes (authoritative): all 513; role 355; stable 158; early
  horizon 173; late horizon 182; expansion 203; contraction 152; teammate
  returned 29; teammate absent 30; no teammate evidence 325; active at origin
  178; reverted before origin 177; intervening excluded 102.
- Fixed-arm reproduction of retained `recent_workload`: 1,400/1,400 issued,
  minutes draws identical, max FPTS abs diff 3.05e-6 (float32 rounding).

## Duration-effect isolation

- Same emissions/update rule: `all_profile` (all origin-known rows) and
  `pre_profile` (pre-trigger rows) built by the same frozen `recent_workload`
  adapter/prior/tuning for `fixed_workload`, `constant_hazard`,
  `duration_hazard`; identical `allMHat`/`preMHat` in 1,400/1,400 cases. The
  same mixture rule and simulator/seed/draws are used; weight = 1 − hazard in
  916/916 active role-arm rows.
- Stable cases: 477/477 issue identical draws across fixed/constant/duration;
  contrast exactly 0 on 158 authoritative stable cases.
- Role cases: 458/923 differ between constant and duration; the 465 identical
  ones are exactly those reverted before origin (both weight 0). Active-at-
  origin by age: constant hazard 0.445/0.448/0.460/0.453/0.463 vs duration
  0.526/0.418/0.367/0.319/0.297 (ages 1–5); weights constant
  0.555/0.552/0.540/0.551/0.537 vs duration 0.474/0.582/0.633/0.681/0.703.
  Early horizon reverts more under duration; late horizon retains more.
- No look-ahead: trigger strictly before origin 923/923; resolved age/direction
  = Task 2 origin-known labels 923/923; rows filtered to `date < origin_day`;
  future-row/realized-return variants identical in all four audit fixtures and
  `realizedReturnDateUsed=false`.
- Empirical isolation: duration − constant on primary all FPTS CRPS −0.0041
  [−0.0097, +0.0299]; late horizon FPTS med MAE −0.022 [−0.065, −0.007];
  teammate-returned subset FPTS CRPS −0.0361 [−0.0446, −0.0293]. Both vs
  fixed: duration FPTS CRPS +0.0477 [+0.0053, +0.0498], min med MAE +0.096
  [+0.087, +0.107]; constant +0.0518 [−0.0246, +0.0596], +0.107
  [+0.044, +0.111]; stable 0. See report §5–§6 and
  `evaluation-summary.json`/`duration-effect-isolation.json` for all slices.

## Gate recommendation (descriptive; no release)

**No release; do not advance `constant_hazard`/`duration_hazard` as standalone
challengers on this evidence.** Keep the fixed recent-workload adapter (or a
frozen II.2 robust-workload arm) as the simpler eligible control. Duration
dependence shows the intended early/late separation and a local gain over a
constant hazard at the late horizon and on verified teammate-return cases, but
the pre/all mixture emission is the dominant error source and both transition
arms underperform the fixed baseline on the primary slice. Any follow-up needs
a reshaped/shrunk reversion emission and fresh eligible origins.

## Hashes

- `model/challenger_duration.py`
  `e044d538557897d99aab2dda08af4c76f618c09030f04638438acc4cd2191a6e`
- `tests/test_challenger_duration.py`
  `3945fbe4500edc1ae62f2bd228d7be1b82368de4601678a1206e24557571f054`
- `hazard-params.json` (evidence + fixtures)
  `c5bb587223a6f9edc5ea30848cbb2d2171fdedaaf71c44e4f9f2388e74d36ad3`
- `model/fixtures/prospective-2027/duration/`: `audit-cases.json`
  `d977e6136edbd429994766aa6c5b6e2a74f6a960c39ca8d0dd4c3063a7f51fdf`;
  `expected.json` `8bcd4a356b99b127b52a017b5c07c3cb3e9346fc10229bde9b0b7f67d4bf36b9`;
  `fit-episodes.json` `56e47c38061e78ed3e9c7441fa795479ccced4388c7da4764a45bab725814790`;
  `prior-pool.json` `9a78697fd72f4cb045186e1fec63b53e87f2ddc64011868ab5238c3481ff829e`
- store: canonical manifest hash `748847c3955d42e040870851b79979b640eff3520ca8812cbf28e50ecdaf4909`
  (carried in records and `run-summary.manifestSha256`; `store/manifest.json`
  file SHA-256 is `c2452002710a061a5831af6cb7d7cc5c488c30aee8363a81488093be389c7de1`,
  recorded as `run-summary.manifestFileSha256`);
  records sha256 `f2fe05d0c129e8ea79570d305f5e664b5e77e2758ed7cc8ebce26bd750ee552f`;
  5,600 records / 33 MB; `hazard-params` sha `c5bb5872…`; tuning
  `acd01da5…`; source cases `8cd323c9…`, outcomes `1c732d13…`; episodes
  `2b0e8688…`.
- scripts: `build_fixtures.py` `a96efc35…`, `run_diagnostic.py` `24692d2b…`,
  `evaluate_slices.py` `a191e754…`, `finalize_artifacts.py` `09351be6…`.
- II.2: params `ad6a88483e68b25becf7b0a9d6b836b9cd411347b3b033ff263d50e574e40ce4`;
  current module `aa7ba8167108e1da0290631aee58f5531383709cd8801faa81fea5053005c182`
  (**run-time module sha not recorded** — the run used the prior II.2 module
  before ii2's 04:22Z missing-count prior edit; `build_robust_profile`
  missing-count prior behaviour differs from current; signature/draws and
  frozen params unchanged).

## Open dependencies / notes for coordinator & reviewer

1. **II.2 composition status:** executed (`ii2_robust_duration`, frozen params
   `ad6a8848…`) but **non-reproducible/pending**: the run used the prior II.2
   module (pre-04:22Z; run-time sha not recorded), whose missing-count prior
   handling differs from current `aa7ba816…`; the composed arm's metrics are
   diagnostic-optional and **not used in the gate**. Rebuilding it under the
   pinned current module sha is pending (requires re-extracting origin-known
   histories and re-scoring the composed arm). No robust-only arm is in this
   store, so composition vs fixed mixes robust emission and duration
   transition; duration isolation is `duration_hazard − constant_hazard`.
   II.2's own store/scorecard is the reference for robust workload alone.
2. **Fresh eligible origins / confirmation:** none; this is an inspected
   diagnostic. Any prospective protocol must freeze the mixture emission and
   duration parameters and collect fresh origins.
3. `run_diagnostic.py` currently uses a single process (peak RSS 2,597 MB,
   slightly over the ~2.5 GB guidance); it is bounded and feasible on the
   30 GB host. Store is 33 MB (≤ ~1 GB bound); evidence dir ~40 MB.
