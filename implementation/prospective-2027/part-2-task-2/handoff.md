# Part II.2 handoff — robust online workload update (task-7, `ii2-robust`)

**Status:** implementation complete, tests pass, bounded retrospective diagnostic complete; **descriptive only, `activationAllowed=false`, no release**.
**Report:** [implementation/part-2-task-2-robust-workload-20261230-203027.md](../../part-2-task-2-robust-workload-20261230-203027.md)
**Runbook addendum:** [runbook-addendum.md](runbook-addendum.md)
**Plan:** `plan/tasks.md` Part II.2; `plan/model-experiments.md` §2/§3; `implementation/prospective-2027/coordinator/contract.md`.
**Baseline:** local workspace at session start (no commits made; lead commits). No shared files, contract modules, `model/online_role_eval.py`, docs or other agents' files were edited.
**Independent review:** [review-ii1-ii4.md](../coordinator/review-ii1-ii4.md) §3.2 — verdict **pass-with-findings**, do-not-advance/keep-control. **Reviewer corrections applied (2026-12-31)** to the report and this handoff (no metrics artifact, frozen parameter, store record or gate changed): (1) §5 FPTS median MAE Δ for `robust − recent` corrected to **+0.02965**, week-block **[−0.05559, +0.07670]**, player-cluster **[−0.02035, +0.08124]** — both intervals include zero; the previously printed `+0.07220 [+0.0348,+0.1347]/[+0.0184,+0.1231]` were the minutes-medMAE intervals and are the values for the minutes row only (+0.07029); (2) fit prose corrected — minutes MAE improves on both folds, opportunity MAE worsens on both folds, fit objective gain is minutes-only and the validation combined objective is worse; (3) episode usable-forecast wording corrected to 243/253 in every arm. Corrected values were re-derived from `scorecard/scorecard.json` and by recomputing weighted medAEs from `store/forecast-records.jsonl` + Task 2 authoritative case labels (478 matched, weight sum 159.3333), from `robust-params.json` and `episode-summary.json`. Details and the full corrections note are in the report.

## 1. Changed / added files

| File | Role | SHA-256 |
|---|---|---|
| `model/challenger_robust_workload.py` (new, 66 KB) | robust workload state/trigger, chronological fit, profile builders, simulator adapter, streaming tracker, origin-known history loader, episode export + Part I.2 grade wrapper | `aa7ba8167108e1da0290631aee58f5531383709cd8801faa81fea5053005c182` |
| `tests/test_challenger_robust_workload.py` (new) | 18 focused tests (injections, simulator, streaming audit, fit chronology, history loader, episode grade) | `a1dbfacdaa4b32de5cad64e9f3f9c616657436c92fe46af55ed12b559042225a` |
| `model/test_challenger_robust_workload.py` | symlink → `../tests/test_challenger_robust_workload.py` | — |
| `model/fixtures/prospective-2027/robust_workload/injections.json` (new, 162 KB) | synthetic audit rows + episode-grade fixture params/pool | `e72460ec92476cf13794fe4998ed8dc614221a4b9b81690019491a4f0650cd72` |
| `implementation/prospective-2027/part-2-task-2/run_diagnostic.py` (new) | reproducible bounded diagnostic runner | `0af1c4d7a88d1c12…` (full in §6) |
| `implementation/prospective-2027/part-2-task-2/robust-params.json` | **frozen fit** (base + robust params, scales, 108-row grid log, fold metrics) | `ad6a88483e68b25becf7b0a9d6b836b9cd411347b3b033ff263d50e574e40ce4` |
| `implementation/prospective-2027/part-2-task-2/store/` | contract forecast store: manifest + 3,774 records (3 arms × 1,258 cases, 320 aligned draws) + append log | manifest `986f223d1272adec…`; records `05b3d2eb420ca5ed…`; 23 MB |
| `implementation/prospective-2027/part-2-task-2/scorecard/` | `scorecard.json` + `scorecard-tables.md` from `evaluate_store` | `69109b3f5b6bd223…` / `9b4a1ab9f7acf49d…` |
| `implementation/prospective-2027/part-2-task-2/episode-forecasts.jsonl` | one-step forecast rows for Part I.2 episode grade (3 arms × 1,258) | `7090b06317d6a5b6…` |
| `implementation/prospective-2027/part-2-task-2/episode-alerts.jsonl` | alert roster from real `episode_grade.build_alerts_from_forecasts` | `1e6ef2b943532aa2…` |
| `implementation/prospective-2027/part-2-task-2/episode-grade.json` | raw `grade_episode_alerts` metrics (byBlock + allBlocks) | `f67ccd32e46ae0d3…` |
| `implementation/prospective-2027/part-2-task-2/episode-summary.json` | compact per-arm episode summary + roster/window metadata | `9524b84a2045294e…` |
| `implementation/prospective-2027/part-2-task-2/per-game-accuracy.json` | per-case + per-arm minutes/opportunity accuracy (1,062 verified played outcomes) | `b60abc3d8ccf4f10…` |
| `implementation/prospective-2027/part-2-task-2/trigger-summary.json` | trigger/OT/state summary on the eval slice | `2d7bbb8d8103fd38…` |
| `implementation/prospective-2027/part-2-task-2/history-loader-verification.json` | direct loader vs `EvidenceIndex` histories (474 checks, 0 mismatches) | `906dc1bad71c192b…` |
| `implementation/prospective-2027/part-2-task-2/run-summary.json` | full run manifest: inputs/slices/fit/simulation/contrasts/episode/accuracy/timings | `aaa451216e715f71…` |
| `implementation/prospective-2027/part-2-task-2/run.log` | retained run transcript (appended-key list trimmed) | — |
| `implementation/part-2-task-2-robust-workload-20261230-203027.md` | final report | — |

No database, shared module or doc edits. Commands run from the project root with `PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python`. Scratch kept in `/tmp` only; nothing else retained.

## 2. API and schema (frozen for II.3 and other consumers)

```python
from model import challenger_robust_workload as rw

params = rw.load_params()                 # frozen robust-params.json (default path); or rw.load_params(path)
params = rw.normalize_params(params)      # fill defaults; do not pass fit payloads to profile builders
# rows = origin-known played appearances for one player (raw replay/appearance row dicts:
#        date, game, team, min, fga/fgm/fg3a/fg3m/fta/ftm/ast/oreb/dreb/stl/blk/tov, quarter[...])
# prior_pool = pickle.load(open("data/eval/20261230/online-role-updates/priors/{block}.pkl","rb"))
profile = rw.build_robust_profile(rows, target_day, team, prior_pool, params)
fc = rw.forecast_profile(profile, player_id=pid, team=team,
                         game={"gameId": gid, "targetDate": target_day}, seed=case_seed)
# fc["fpts"], fc["minutes"]: 320 aligned finite draws; fc["usable"], fc["forecastBasis"]=="assumes_playing";
# fc["minutesMedian"], fc["meanOpportunity"] (= fgaMean + 0.44*ftaMean + astMean), fc["lines"]
```

- `build_base_profile(rows, target_day, team, prior_pool, params, arm_label=...)` → the rebuilt `recent_workload` profile (same simulator control); `forecast_case(case, rows, prior_pool, params, arm=ARM_ROBUST|ARM_BASE_REBUILT)` is the one-case convenience wrapper.
- `build_workload_state`-level inspection: `scan_state(rows_used, baseline, target_day, team, params)` returns the state (`mHat`, `mRegHat`, `otHat`, `sigma`, `rates`, `rateStates`, `rateExposures`, `conversion`, `triggers`, `ot`); `_baseline` is private. `minutes_parts(row, total_min)` → `(reg, ot, verified)`; `stat_observation(row, stat)` → verified count or `None`.
- `WorkloadTracker(prior_pool, params)`: `add_final(row)` → `"inserted"|"unchanged"|"corrected"`; `rows_as_of(player, origin, target_day)`; `forecast(player, team, target_day, origin, prior_pool=None, params=None, arm=ARM_ROBUST, seed=0)`; rows may carry `known_from` (ISO UTC; blank = known from beginning). Revision list per `(game, player)` implements duplicate-idempotency, late-final immutability and prefix-rebuild equivalence.
- `load_origin_histories(db_path, {origin: {player_ids}}, verify=True)` → `({origin: {player: [rows]}}, stats)`; read-only SQLite, strict noon-UTC bound via `replay_origin.known_date_bound(..., policy="strict")`, revision selection via `revision_store.version_eligible/select_version`; no outcome table. Cross-checked against `EvidenceIndex.evidence(policy="strict", calibration_mode="none", include_*=False)` on fit/eval origins: 474 checks, 0 mismatches.
- `fit_workload_parameters(fit_cases, validation_cases, histories, outcomes, prior_pool, base_params, grid=None, ...)` → payload `{schemaVersion, version, base, robust, fit{...}}`; selection uses only `fit_cases`; `validation_cases` is report-only. `outcomes` = Task 2 grading-only outcome rows keyed `targetDate|gameId|playerId`.
- `episode_forecast_row(case, arm, forecast)` → `model.episode_grade` forecast-row format; `run_episode_grade(episodes, forecast_rows, outcomes, arms=..., allow_stub=False)` → `{schemaVersion, engine:"model.episode_grade", alerts, metrics}` using real `build_alerts_from_forecasts` + `grade_episode_alerts`; `summarize_episode_metrics(result)` → compact per-arm/per-event summary.
- **Store/record schema:** standard contract (`retrospective_manifest` + `build_retrospective_record` + `append_forecast_records`): arms `recent_workload` (retained Task 2 control), `recent_workload_rebuilt` (same-simulator control), `robust_workload` (candidate); provenance kind `retrospective_diagnostic`; `fitCutoffUtc = blockPriorFitOrigin`, `consumedSourceCutoffUtc = origin`; `actualIssueUtc = origin`; R1 lead origins; draw count 320, draw IDs `0..319`. Store manifest: `implementation/prospective-2027/part-2-task-2/store/manifest.json`. Append is atomic and idempotent on replay; delete `store/` before a fresh fit run.
- **Frozen params schema:** `{schemaVersion:"robust-workload-fit-1", version:"robust-workload-update-1", base:{Task 2 recent tuning}, robust:{clip:1.5, persistence:2, fastHalfLifeDays:7.0, slowHalfLifeDays:14.0, evidenceThreshold:1.0, minRateEvidenceMinutes:4.0, otPriorMean:0.17145777607948035, scales:{minutes:5.5687…, rates:{fga2:0.1029…, fga3:0.0909…, fta:0.0936…, ast:0.0853…, oreb:0.0543…, dreb:0.0843…, stl:0.0462…, blk:0.0351…, tov:0.0606…}}}, fit:{selectionRule, grid, fitFold, validationFold, scales{residualCounts}, otPriorMean, gridResults[108]}}`.

## 3. Exact commands

```sh
cd /home/aether/Documents/fantasy/fantasy-projections

# Focused tests (18 tests, 0.54 s)
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python -m unittest \
  model.test_challenger_robust_workload

# Full bounded diagnostic (fresh fit + store + scorecard + episode grade + accuracy; ~150 s, single process)
rm -rf implementation/prospective-2027/part-2-task-2/store \
       implementation/prospective-2027/part-2-task-2/scorecard
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python \
  implementation/prospective-2027/part-2-task-2/run_diagnostic.py

# Reuse frozen params (same slices/eval; skips fit; ~140 s)
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python \
  implementation/prospective-2027/part-2-task-2/run_diagnostic.py --skip-fit

# Faster subsets
… run_diagnostic.py --skip-loader-verification          # omit ≈25 s EvidenceIndex cross-check
… run_diagnostic.py --skip-episode-grade                # omit episode export/grade
```

Deterministic: fit/validation/eval slice selection uses fixed `sample_seed`s (`part-2-task-2-fit`, `part-2-task-2-val`), case seeds come from the shared envelope, parameters are frozen to `robust-params.json`. Input hashes and hashes of every artifact are recorded in `run-summary.json`; the loader cross-check artifact records the checked origin/player pairs.

## 4. Cohort / episode counts

- **Fit fold:** development targets 2025-11-22..2025-12-05, 200 sampled lead-1 cases, 167 verified played used (33 non-played skipped); 0 missing history/opportunity.
- **Validation fold:** development targets 2026-01-02..2026-01-15, 150 sampled, 119 used (31 skipped).
- **Eval slice:** 1,258 cases / 1,258 distinct outcomes / 520 players / 2 ISO weeks (2026-W03, 2026-W51); confirmation 543 cases (targets 2026-01-16..18), diagnostic_repeat 715 cases (targets 2026-12-16..18). Outcome states: 478 verified played (authoritative matched set), 196 verified DNP, 584 unverified (provisional labels, no authoritative actuals). Usable forecasts: 1,258/1,258 for every arm; 0 fallback/abstain/error/official-zero.
- **Per-game accuracy:** 1,062 verified played outcomes from the grading-only Task 2 outcome table (authoritative + provisional), 3 arms.
- **Episode grade:** 253 role episodes (165 confirmation + 88 diagnostic_repeat; 149 expansion, 104 contraction), 3 arms, 3,774 forecast rows; 243/253 usable forecasts in every arm (145 expansion + 98 contraction); 3 censored follow-up episodes, 250 evaluable; 759 alert rows; 99 alerts (48 expansion / 51 contraction) for `recent_workload` vs 101 (49 / 52) for `robust_workload`; false alerts 62 vs 66; missed sustained 16 vs 17.
- **Fit selection:** clip=1.5, persistence=2, fastHalfLifeDays=7.0, slowHalfLifeDays=14.0, evidenceThreshold=1.0. Fit objective 9.0287 vs base 9.0532; validation objective 8.0915 vs base 8.0721. Minutes MAE improves on both folds (5.0666 vs 5.0939 fit; 4.5361 vs 4.5493 validation); opportunity MAE is slightly worse on both folds (3.9622 vs 3.9593 fit; 3.5554 vs 3.5228 validation), so the fit objective gain is minutes-only and the validation combined objective is worse.
- **Matched scorecard (478 authoritative played):** FPTS CRPS 2.97384 (retained = rebuilt) vs 2.98342 robust (Δ +0.00957, week-block [−0.0245,+0.0284], player-cluster [−0.0146,+0.0343]; +0.32% relative); FPTS median MAE 4.19806 vs 4.22772 (Δ +0.02965, week-block [−0.05559,+0.07670], player-cluster [−0.02035,+0.08124] — both intervals include zero); minutes median MAE 4.68725 vs 4.75754 (Δ +0.07029, week-block [+0.03475,+0.13469], cluster [+0.01835,+0.12310] — positive under both intervals); mean Brier 0.10520 vs 0.10508; FPTS cov80 0.7824 vs 0.7971; FPTS cov50 0.4916 vs 0.5021.
- **Trigger/OT:** 64,549 eval-history rows; 64,274 (99.57%) OT-verified, 275 (0.43%) flagged unverified; 1,256/1,258 cases have ≥1 verified OT game. Fast trigger fired in 1,237/1,258 cases (98.3%): minutes 1,024, ≥1 rate channel 1,207. Robust − rebuilt `m_hat`: mean +0.121 min, median +0.096, MAE 0.385.
- **Rebuilt vs retained control:** 1,258 compared, 0 mismatches, max |ΔFPTS| 3e-6 (float32), max |Δminutes| 0.0.

## 5. Gate / decision recommendation (descriptive; no release)

**Do not advance the fitted robust update over `recent_workload`.** It is marginally worse in point estimates on matched FPTS CRPS (+0.32% relative), FPTS median MAE (+0.030; both intervals include zero) and minutes median MAE (+0.070; positive under both intervals), per-game mean minutes/opportunity error, and episode false alerts/missed sustained changes; coverage and mean Brier are marginally better but within paired uncertainty. Fit-fold gains are small and do not hold on the validation combined objective. The state-level trigger is too permissive at the fitted threshold (fires at some point for 98.3% of players), so the intended rare-shift regime is not achieved; per-game accuracy on all 1,062 verified played outcomes is also slightly worse. Keep the implementation as an auditable adapter/control for II.3/II.5; any future variant should fit persistence/threshold on a shift-labelled objective (or larger fold) and be compared against this frozen version. No candidate enters the dashboard from this batch; reviewer owns gate conclusions.

## 6. Full hashes (SHA-256)

```
aa7ba8167108e1da0290631aee58f5531383709cd8801faa81fea5053005c182  model/challenger_robust_workload.py
a1dbfacdaa4b32de5cad64e9f3f9c616657436c92fe46af55ed12b559042225a  tests/test_challenger_robust_workload.py
e72460ec92476cf13794fe4998ed8dc614221a4b9b81690019491a4f0650cd72  model/fixtures/prospective-2027/robust_workload/injections.json
ad6a88483e68b25becf7b0a9d6b836b9cd411347b3b033ff263d50e574e40ce4  implementation/prospective-2027/part-2-task-2/robust-params.json
```
Other artifacts (`run_diagnostic.py`, `run-summary.json`, `store/manifest.json`, `store/forecast-records.jsonl`, `scorecard/scorecard.json`, `scorecard/scorecard-tables.md`, episode files, accuracy, trigger and verification artifacts): full digests are in `run-summary.json` and the report's §1 table; store manifest sha256 `986f223d1272adec…`, records sha256 `05b3d2eb420ca5ed…` (see `run-summary.json` `store.append` for full values), scorecard.json `69109b3f5b6bd223…`, scorecard-tables.md `9b4a1ab9f7acf49d…`.
Input hashes: coverage DB, Task 2 outcomes, episodes, predictions-merged.npz and prior pools are recorded in `run-summary.json` → `inputs`; shared envelope source hashes are in the store manifest.

## 7. Open dependencies and notes

- **Part I.2 grader:** real `model/episode_grade.py` is wired (`engine="model.episode_grade"`, schema `role-episode-grade-1`); no stub used in the diagnostic. `run_episode_grade(..., allow_stub=True)` exists for explicit stub-only callers; default raises if the module is absent. i2-episode was still finishing its own report at handoff time; if its public function names change, update the thin wrapper and rerun the episode fixture test.
- **Part II.3 (`ii3-duration`) composition:** `ii3-duration` used `build_robust_profile` as the emission builder for its `ii2_robust_duration` arm under params sha `ad6a88483e68…`. After its 04:07–04:16Z run, the module changed only in (a) slow long-run prior skipping rows with missing counts and (b) `WorkloadTracker` revision handling; fitted params, trigger logic, simulator adapter and `build_robust_profile` signature/draws are unchanged (module sha now `aa7ba816…`). I recommended it pin the current module sha and mark the composed arm diagnostic-optional (or rerun); the composed arm owns its own metrics and is not included in this report.
- **Outcome semantics:** 584/1,258 eval cases are provisional in the shared envelope (Task 2 labels lack authoritative actuals); matched CRPS uses the 478 authoritative played cases, while per-game accuracy and episode follow-up labels use the grading-only Task 2 outcomes table (1,062 verified played). Do not compare 478-case matched CRPS with full-cohort Task 2 numbers without this note.
- **Two ISO weeks:** week-block bootstrap is coarse; player-cluster intervals are reported alongside. Bounded diagnostic, not a powered comparison; no release claim.
- **Fit fold size / objective:** 167/119 prepared cases; weak separation among top grid points. Follow-up: larger development span and a shift-labelled objective.
- **Shared private helpers:** robust profile reuses `online_role_eval._played_rows/_templates/_base_profile/simulate_profile/PRIMARY_WEIGHTS` (not edited). If those change, rerun `model.test_challenger_robust_workload` and the diagnostic.
- **Current-module reproducibility (post-run cleanup):** the diagnostic ran before the 04:22Z `_baseline` missing-count cleanup; that cleanup does not change any reported number — all fit/validation (6,453) and eval (64,549) played history rows have complete opportunity raw fields (0 missing-count rows), and rebuilding robust profiles from the current module (`aa7ba816…`) with frozen params reproduces the store draws exactly on a 13-case evaluation sample (max |ΔFPTS| = max |Δminutes| = 0.0). The II.3 composed arm's run-time II.2 module sha was not recorded by II.2 (ii3-duration owns that arm and marks the composition diagnostic-optional there).
- **Reviewer corrections (2026-12-31):** [review-ii1-ii4.md](../coordinator/review-ii1-ii4.md) §3.2 findings 1–3 corrected in the report and this handoff; findings 4–5 informational (permissive trigger, weak fit-grid separation, tracker tests for duplicate/late/correction) already disclosed. Metrics artifacts, frozen params, store, episode grade and the do-not-advance gate are unchanged.
- **Scratch/cleanup:** `/tmp` logs only; no worktree/copy created; evidence directory 31 MB (store 23 MB + episode/grade/accuracy artifacts); no raw feeds duplicated. No commits/pushes performed (lead owns them).
