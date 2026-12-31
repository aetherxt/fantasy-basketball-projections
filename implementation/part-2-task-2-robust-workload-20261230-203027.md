# Part II.2 — Robust online workload update (bounded retrospective diagnostic)

**Status:** implemented, tested and diagnostically evaluated; **descriptive only — no release, no activation**.
`activationAllowed=false`; records are `retrospective_diagnostic` and can never qualify an arm.
**Report timestamp (UTC):** 2026-12-30T20:30:27Z · **Board task:** `task-7` · **Owner:** `ii2-robust`
**Plan entry:** [plan/tasks.md](../../plan/tasks.md) Part II.2 · [plan/model-experiments.md](../../plan/model-experiments.md) §2/§3 · [contract](../prospective-2027/coordinator/contract.md)
**Evidence directory:** [implementation/prospective-2027/part-2-task-2/](../prospective-2027/part-2-task-2/) · **Handoff:** [handoff.md](../prospective-2027/part-2-task-2/handoff.md) · **Runbook addendum:** [runbook-addendum.md](../prospective-2027/part-2-task-2/runbook-addendum.md)

## 1. Scope and deliverables

| Deliverable | Path | SHA-256 (prefix) |
|---|---|---|
| Challenger module (state/update fit + simulator adapter + episode export + tracker + history loader) | `model/challenger_robust_workload.py` | `aa7ba8167108e1da…` |
| Focused tests (+ symlink `model/test_challenger_robust_workload.py`) | `tests/test_challenger_robust_workload.py` | `a1dbfacdaa4b32de…` |
| Synthetic audit fixtures | `model/fixtures/prospective-2027/robust_workload/injections.json` | `e72460ec92476cf1…` |
| Frozen fitted parameters + fit log | `implementation/prospective-2027/part-2-task-2/robust-params.json` | `ad6a88483e68b25b…` |
| Reproducible diagnostic runner | `implementation/prospective-2027/part-2-task-2/run_diagnostic.py` | `0af1c4d7a88d1c12…` |
| Contract-shaped forecast store (3 arms × 1,258 cases = 3,774 records, 320 aligned draws) | `implementation/prospective-2027/part-2-task-2/store/` | manifest hash in `handoff.md` |
| Paired scorecard | `implementation/prospective-2027/part-2-task-2/scorecard/` | tables `9b4a1ab9f7acf49d…` |
| One-step forecast export + real Part I.2 episode grade | `…/episode-forecasts.jsonl`, `episode-alerts.jsonl`, `episode-grade.json`, `episode-summary.json` | see `handoff.md` |
| Per-game accuracy | `…/per-game-accuracy.json` | `b60abc3d8ccf4f10…` |
| Trigger/OT/state summary, history-loader verification, run summary | `…/trigger-summary.json`, `history-loader-verification.json`, `run-summary.json` | see `handoff.md` |

Nothing in `model/online_role_eval.py`, shared contract modules, docs or other agents' files was modified; no commits were made. All source reads are read-only SQLite. Total evidence directory ≈ 31 MB.

## Reviewer corrections applied (2026-12-31)

Independent review: [review-ii1-ii4.md](prospective-2027/coordinator/review-ii1-ii4.md) §3.2 (verdict: **pass-with-findings**; findings 1–3 corrected here, 4–5 are informational and already disclosed; gate/decision unchanged: do not advance, keep frozen adapter/control). Corrections applied to this report and the handoff; **no metric artifact, fitted parameter, store record or gate/decision was changed**:

1. **§5 contrast table — FPTS median MAE Δ cell for `robust − recent` was wrong** (it printed the minutes-medMAE point and intervals). Corrected to **+0.02965**, week-block **[−0.05559, +0.07670]**, player-cluster **[−0.02035, +0.08124]**. Both intervals include zero; prose now says so, and only the minutes median MAE increase (+0.07029; week-block [+0.03475,+0.13469], cluster [+0.01835,+0.12310]) is positive under both intervals on this slice.
2. **§4 fit prose** said opportunity MAE improved on the fit fold; it worsens on **both** folds (3.95928→3.96215 fit; 3.52282→3.55536 validation). Corrected: minutes MAE improves on both folds, the fit objective gain (9.05317→9.02875) is minutes-only, and the validation combined objective is worse (8.07213→8.09146).
3. **§6 usable-forecast wording** "243–253 per arm" corrected to **243/253 in every arm** (145 roleExpansion + 98 roleContraction; 3 censored; 250 evaluable).

All three corrected values were re-derived independently from the retained artifacts before editing: from `scorecard/scorecard.json` contrasts and by recomputing weighted FPTS/minutes median absolute error from `store/forecast-records.jsonl` joined to the Task 2 authoritative case labels (478 matched cases, weight sum 159.3333: recent = rebuilt FPTS medAE 4.19806, robust 4.22772, paired Δ +0.02965; minutes medAE 4.68725 vs 4.75754, paired Δ +0.07029); fit/validation numbers from `robust-params.json`; episode usable counts from `episode-summary.json` (243/253 each arm). Reviewer findings 4–5 are informational: the permissive trigger (98.3% of players) and weak fit-grid separation are already stated in §4/§6/§9, and duplicate/late/corrected-final scenarios are exercised through `WorkloadTracker` unit tests rather than as fixture rows (noted in §8).

## 2. What the challenger does

`model/challenger_robust_workload.py` compares the frozen Task 2 `recent_workload` arm with a fast workload state that adds a robust change trigger. The base control is available as the retained Task 2 predictions (`recent_workload`, 320 aligned draws) and as a same-pipeline/same-simulator rebuild (`recent_workload_rebuilt`).

**State and update (per player, origin-known played rows, chronological):**

- **Separate channels.** Regulation minutes (one channel) and nine per-minute opportunity rates (`fga2 = fga - fg3a`, `fga3`, `fta`, `ast`, `oreb`, `dreb`, `stl`, `blk`, `tov`). The slower exposure-weighted shooting conversion (`fg2`, `fg3`, `ft`) and the long-run priors are shared with the frozen `recent_workload` formulas and are identical in both arms.
- **Overtime isolation.** Quarter cells (`quarter[:4]` regulation, `quarter[4:]` OT) isolate OT minutes: the minutes state and trigger use regulation minutes; expected OT is a separate slow allowance (EWMA of verified OT minutes + fit-fold prior mean 0.1715 min/game). Rows without verified quarter evidence (`periodEvidence.quarter.status` not verified / missing quarters) are flagged `otUnverified`: they update minutes at the slow rate only, cannot trigger a fast shift, and are excluded from the OT allowance. Real-data coverage: **64,274 / 64,549 (99.57%)** eval-history rows verified; **275 rows (0.43%)** flagged; 1,256/1,258 eval cases have at least one OT game in history.
- **Actual exposure; verified zeros; missingness.** Per-minute rates use actual total minutes as exposure. A present raw count of `0` is a verified zero attempt: it contributes an event with zero count and actual exposure. A missing/`None` raw field leaves that opportunity channel completely untouched (no update, no evidence, no exposure, run state preserved); the slow long-run prior for that stat also skips the row, so the forecast for a missing channel is bit-identical to the prefix without that row (tested). Minutes and the other channels still update.
- **Standardise, clip, persist, then forget fast.** Each one-step residual is standardised by a pooled scale fitted on the earlier development fold (`scales.minutes`, `scales.rates.*`). The update influence is the residual winsorised at `clip`; the trigger evidence is the **raw** standardised residual: a channel only switches from `slowHalfLifeDays` to `fastHalfLifeDays` after `persistence ≥ 2` consecutive same-direction residuals with `|z| ≥ evidenceThreshold`. Clipping therefore bounds influence, not evidence. A neutral or opposite residual resets the run and reverts to the slow rate; the state itself keeps the level reached.
- **Prior shrinkage and time decay.** Each channel is an exposure-weighted EWMA shrunk to the slow long-run prior (`n_min = 1`, `e0 = 120` minutes), with half-life decay per gap day and from the last observed game to the target day; the daily weights telescope to the frozen `recent_workload` weights when the clearing is disabled (tested).
- **Same simulator.** Both arms build a profile consumed by `online_role_eval.simulate_profile` (`model.forecast`), with the same `PRIMARY_WEIGHTS`, 320 aligned draws and the same case seed. The robust profile changes only `m_hat`, `sigma`, per-minute rates and Gamma-Poisson count parameters; quarter templates and conversion come from the same pipeline. With clearing disabled and matched half-lives, the robust profile is numerically identical to `build_recent_profile` and produces identical draws (tested).

**Streaming audit surface.** `WorkloadTracker` keeps a revision list per `(game, player)` with `known_from` times and resolves origin-known rows like `revision_store` (latest eligible revision; late revisions do not erase earlier-eligible ones). Duplicate identical finals are idempotent; a late final cannot change a forecast issued at an earlier origin; a correction produces the same forecast as a prefix rebuild from corrected history.

## 3. Data, chronology and slices

- **Source of histories:** read-only SQLite `data/eval/20261229/dec16-29/working/coverage.sqlite3`, resolving `appearance_revisions` + current `appearances` with the same strict noon-UTC known-date bound and as-of revision rules as `replay_origin.EvidenceIndex.evidence(policy="strict")` (no outcome table read). Verified on eval/fit origins: **474 origin-player checks against `EvidenceIndex` histories, 0 mismatches** (`history-loader-verification.json`); all selected rows are dated strictly before the known-date bound and have `known_from ≤ origin`.
- **Envelope:** shared retrospective envelope (`prospective_eval.load_retrospective_envelope`), lead offset **R1 only (one-step)**, Task 2 scorecard block labels. All evaluated blocks are `evidenceRole=diagnostic` (already inspected); no block is labelled development for selection except the fit/validation folds below.
- **Fit / validation folds (development, earlier chronological):** fit = development targets `2025-11-22..2025-12-05`, 200 sampled cases (167 verified played used); validation = development targets `2026-01-02..2026-01-15`, 150 sampled cases (119 used); seeds fixed in the runner. Selection uses **fit fold only**; validation is reported only (a test mutates validation outcomes and confirms the selected parameters do not change). Outcome states that are not verified played are skipped for fit (33 / 31 cases).
- **Diagnostic eval slice:** confirmation targets `2026-01-16..2026-01-18` (543 cases, ISO week 2026-W03) + diagnostic_repeat targets `2026-12-16..2026-12-18` (715 cases, ISO week 2026-W51) = **1,258 cases**, 1,258 distinct outcomes, 520 players, 2 ISO weeks; outcome states: 478 verified played, 196 verified DNP, 584 unverified (Task 2 provisional labels carry no authoritative actuals). Total cases processed (fit + validation + eval) = 1,608; stored/simulated evaluation cases = 1,258, within the bounded ~1,500-case budget.
- **Prior pools:** Task 2 block priors `development.pkl`, `confirmation.pkl`, `diagnostic.pkl` (diagnostic_repeat maps to the Task 2 `diagnostic` block/priors); same pools the retained predictions used.
- **Controls:** (i) retained `recent_workload` predictions from `env.retained_predictions` (the exact Task 2 arm); (ii) `recent_workload_rebuilt`, the same `recent_workload` profile rebuilt from the same origin-known histories and simulated in the same process/simulator. Rebuilt vs retained on all 1,258 cases: **0 mismatched cases**, max |ΔFPTS| 3e-6 (float32 rounding), max |Δminutes| 0.0 — the same-pipeline control reproduces the frozen arm.

## 4. Fit result

Grid (108 configurations): `clip ∈ {0.75, 1.0, 1.5}`, `persistence ∈ {2, 3, 4}` (repeated evidence is enforced, never one game), `fastHalfLifeDays ∈ {4, 7, 10}`, `slowHalfLifeDays ∈ {14, 28}`, `evidenceThreshold ∈ {1.0, 1.5}`; `minRateEvidenceMinutes = 4.0` and `sigmaS0/S1`, conversion and prior settings frozen at the Task 2 `recent_workload` values. Pooled scales were estimated in a first pass on the fit fold only. Objective = unweighted mean |next-game minutes error| + mean |next-game opportunity error|, opportunity = `fga + 0.44·fta + ast`.

**Selected:** `clip=1.5`, `persistence=2`, `fastHalfLifeDays=7`, `slowHalfLifeDays=14`, `evidenceThreshold=1.0`, `otPriorMean=0.1715`; pooled scales in `robust-params.json` (`fit.scales`; minutes 5.569, fga2 0.1029, fga3 0.0909, fta 0.0936, ast 0.0853, estimated from 2,337 one-step residuals per channel on the fit fold).

| Fold | Model | Minutes MAE | Opportunity MAE | Objective |
|---|---|---:|---:|---:|
| Fit (167 played) | `recent_workload` state | 5.0939 | 3.9593 | 9.0532 |
| Fit | robust (selected) | **5.0666** | 3.9622 | **9.0287** |
| Validation (119 played) | `recent_workload` state | 4.5493 | 3.5228 | 8.0721 |
| Validation | robust (selected) | **4.5361** | 3.5554 | 8.0915 |

The robust state improves minutes MAE on both folds (5.0939→5.0666 fit; 4.5493→4.5361 validation), but opportunity MAE is slightly worse on **both** folds (3.9593→3.9622 fit; 3.5228→3.5554 validation). The fit objective gain (9.0532→9.0287, +0.27%) is therefore minutes-only, and on the validation fold the combined objective is worse (8.0721→8.0915, −0.24%). The gain is small and is not evidence of a reliable improvement.

## 5. Paired scorecard (matched authoritative played, 478 cases / 478 outcomes / 2 ISO weeks)

All three arms issued a usable forecast on every one of the 1,258 eval cases (0 abstained / fallback / error / official-zero). Matched set is the 478 authoritative played outcomes (170 confirmation, 308 diagnostic_repeat; weighted n = 159.33 by 1/3 case weights); unverified provisional and DNP cases are excluded from matched accuracy per the shared envelope, and coverage is reported separately.

| Arm | FPTS CRPS | FPTS med MAE | FPTS cov50 | FPTS cov80 | Mean Brier | Min med MAE | Min cov50 | Min cov80 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `recent_workload` (retained control) | 2.97384 | 4.19806 | 0.4916 | 0.7824 | 0.10520 | 4.68725 | 0.5586 | 0.8180 |
| `recent_workload_rebuilt` (same simulator) | 2.97384 | 4.19806 | 0.4916 | 0.7824 | 0.10517 | 4.68725 | 0.5586 | 0.8180 |
| `robust_workload` | 2.98342 | 4.22772 | 0.5021 | 0.7971 | 0.10508 | 4.75754 | 0.5670 | 0.8159 |

Paired contrasts (candidate − control; negative is better; point ± 95% week-block / player-cluster bootstrap):

| Contrast | FPTS CRPS Δ | FPTS med MAE Δ | Mean Brier Δ | Minutes med MAE Δ |
|---|---|---|---|---|
| `recent_workload_rebuilt − recent_workload` | −0.00000 [0, 0] | −0.00000 [0, 0] | −0.00003 [−4e-5, −2e-5] | 0.000 [0, 0] |
| `robust_workload − recent_workload` | **+0.00957** [−0.0245, +0.0284] / cluster [−0.0146, +0.0343] | +0.02965 [−0.0556, +0.0767] / cluster [−0.0204, +0.0812] | −0.00012 [−0.00085, +0.00029] | **+0.07029** [+0.0348, +0.1347] / cluster [+0.0184, +0.1231] |

- The rebuilt control is numerically the retained arm, as designed.
- The robust candidate is **slightly worse in point estimates** on FPTS CRPS (+0.32% relative), FPTS median MAE (+0.02965) and minutes median MAE (+0.07029). Only the **minutes** median MAE increase is positive under both week-block and player-cluster intervals on this slice; the **FPTS median MAE** difference has intervals that include zero in both bootstrap variants (week-block [−0.05559,+0.07670], player-cluster [−0.02035,+0.08124]) and is not distinguishable from zero here. Mean Brier and 50%/80% coverage are marginally better/favourable (FPTS cov80 0.797 vs 0.782; FPTS cov50 0.502 vs 0.492), but widths are slightly narrower and the differences are within uncertainty for FPTS CRPS, FPTS median MAE and Brier.
- Only two ISO weeks are represented (W03 and W51), so the week-block bootstrap has two blocks and is coarse; the player-cluster interval is the more informative paired uncertainty here. This is a bounded diagnostic, not a powered comparison.

## 6. Response delay, missed sustained shifts and false alerts — Part I.2 episode grade

The real `model/episode_grade.py` endpoint (`build_alerts_from_forecasts` + `grade_episode_alerts`, engine `model.episode_grade`) was applied to the one-step forecast export (`episode-forecasts.jsonl`, 3 arms × 1,258 cases = 3,774 rows). Episodes: all role episodes in the two eval blocks whose trigger date lies in the 8-day window before the bounded target window (five eligible targets reach back ≈ 8 days): **253 episodes** (165 confirmation + 88 diagnostic_repeat; 149 roleExpansion, 104 roleContraction), of which **243/253 had a usable forecast in every arm** (145 roleExpansion + 98 roleContraction); 3 episodes censored (<3 follow-up appearances); 250 evaluable. Follow-up labels come from the Task 2 grading-only outcomes table (45,075 rows; no outcome entered any forecast or fit).

| Metric | `recent_workload` | `robust_workload` |
|---|---:|---:|
| Expansion: alerts / evaluable alerts | 48 / 47 | 49 / 48 |
| Expansion: false alerts (rate) | 27 (0.574) | 29 (0.604) |
| Expansion: missed sustained changes (rate) | 13 / 33 usable (0.394) | 14 / 33 usable (0.424) |
| Contraction: alerts / evaluable alerts | 51 / 50 | 52 / 52 |
| Contraction: false alerts (rate) | 35 (0.700) | 37 (0.712) |
| Contraction: missed sustained changes (rate) | 3 / 18 usable (0.167) | 3 / 18 usable (0.167) |
| Expansion: response delay median ordinal / median elapsed days for true alerts | 1 / 3.5 d | 1 / 4.0 d |
| Contraction: response delay median ordinal / median elapsed days for true alerts | 1 / 5.0 d | 1 / 5.0 d |

The robust update does not improve the episode behaviour on this slice: false alerts and missed sustained shifts are slightly higher (expansion: +2 false, +1 missed; contraction: +2 false, same misses), and alerts remain overwhelmingly first-target (ordinal median 1). Response delay for true alerts is essentially identical; one contraction alert with a long elapsed-day value shifts the robust median elapsed stat but not the ordinal distribution. Per-event denominators, sensitivity variants (either-channel and alert-channel persistence), follow-up completeness and alert channels are in `episode-summary.json` / `episode-grade.json`.

**State-level trigger false-alarm rate (why the episode result is not surprising).** The trigger fires at least once in a player's history in **1,237 / 1,258 (98.3%)** eval cases (minutes trigger 1,024 = 81.4%; at least one rate channel 1,207 = 95.9%). With `evidenceThreshold=1.0` on the raw standardised residual and `persistence=2`, a `|z| ≥ 1` residual is common enough that the fast regime becomes a recurrent state rather than a rare alert; the fitted `clip=1.5` still caps each update's influence. The robust arm differs from the control mostly by its different slow half-life (14 days for both minutes and rates vs 14/45 in the control) and its OT/prior treatment: on eval cases robust `m_hat` is on average 0.12 min above the rebuilt control (median +0.10, MAE 0.38). Higher persistence (3–4) or a larger evidence threshold would reduce state-level false triggers but were not selected by the fit-fold objective.

## 7. Per-game accuracy (all 1,062 verified played eval outcomes, including provisional)

Grading-only Task 2 outcomes table (`outcomes.jsonl.gz`) provides actual minutes/box for 1,062 of the 1,258 eval cases (all verified-played, authoritative + provisional).

| Arm | Minutes MAE | Minutes median AE | Minutes bias | Opp. mean AE | Opp. median AE | Opp. bias | Opp. within ±2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `recent_workload` = `recent_workload_rebuilt` | 5.0188 | 4.0500 | +0.051 | 3.5992 | 3.000 | +0.099 | 0.638 |
| `robust_workload` | 5.0785 | 3.9317 | +0.170 | 3.6179 | 3.017 | +0.116 | 0.633 |

Opportunity = `fga + 0.44·fta + ast`; forecast mean from the 320 draws' coherent lines. The robust arm has a slightly better minutes median absolute error and slightly worse mean error/bias; opportunity accuracy is marginally worse. Full per-case rows are in `per-game-accuracy.json`.

## 8. Audit injections (unit/synthetic fixtures)

`tests/test_challenger_robust_workload.py` exercises `model/fixtures/prospective-2027/robust_workload/injections.json`: **18 tests, all passing** (`Ran 18 tests … OK`, 0.54 s).

- **Persistent minutes increase / decrease:** 8 games at 20 → 6 at 32 (and 8 at 32 → 6 at 18): fast trigger fires after 2 consecutive same-direction residuals, fast rows ≥ 3, level moves >0.5 min toward the new level vs slow-only; clipping bounds each update (m_hat 24.57 clipped vs 27.27 unclipped on the increase; 26.32 vs 23.35 on the decrease).
- **Isolated overtime:** eight 24-minute games + one 24-reg/7-OT game: no fast trigger, no fast rows, `m_reg ≈ 23.99`, `ot_hat ≈ 0.70`, `m_hat = 24.68` (< 26) — the 7 OT minutes are isolated, not a 31-minute workload shift. A row with unverified quarter data is flagged (`otUnverified=1`), cannot trigger, and enters minutes only at the slow rate with clipping.
- **Early exit:** eight 30-minute games + one 6-minute game: run=1, no fast trigger; clipped state keeps `m_hat=28.93` vs `26.76` unclipped.
- **Hot-shooting game:** `fga2` rate unchanged vs calm baseline, `fga3` rate moves only +0.020 (clipped; unclipped differs), no rate fast trigger; slow conversion moves `fg3` +0.045 while `fg2` and `ft` move ≤0.008; conversion is not chased as a fast state.
- **Missing opportunities:** `ast`/`oreb` rates, exposure and state are identical before/after a 28-minute game with missing counts, while minutes update (`m_hat` +0.28); missing `fga` leaves the `fga2` channel bit-identical to the 6-game prefix.
- **Verified zero attempts:** four zero-attempt games are zero events with actual exposure: `fga2` rate falls to 0.407 vs 0.414 when the same rows are missing; with clearing disabled the zero games add >30 exposure-minutes over the missing case.
- **Duplicate final idempotent:** replaying the same final returns `unchanged`, rows unchanged, draws identical. (Duplicate/late/corrected-final scenarios are exercised through `WorkloadTracker` tests rather than as rows in `injections.json`; the fixture covers the other injections.)
- **Late final leaves earlier issued forecasts unchanged:** a game-10 final known after the early origin leaves the early-origin forecast identical; at the later origin it is included and changes the state.
- **Correction matches a prefix rebuild:** correcting game 9 from 20 to 34 minutes produces exactly the same draws/rows as a fresh tracker built from the corrected history; an earlier-origin forecast is unchanged by the later correction.
- **Simulator adapter:** both arms through `oe.simulate_profile`, 320 aligned finite draws, same case seed reproducible; rebuilt `recent_workload` reduces exactly to `oe.build_recent_profile` when clearing is disabled and half-lives match (identical profile fields and draws).
- **History loader:** synthetic SQLite fixture with legacy-blank, time-bounded corrected revision and current row: origin-known selection, strict bound and no look-ahead verified.
- **Episode grade handoff:** synthetic 2-episode expansion/contraction fixture through the real `model.episode_grade` endpoint; engine and `role-episode-grade-1` schema confirmed, per-arm alerts and response delay present.
- **Fit:** selection uses only the fit fold (mutating validation outcomes leaves selection unchanged), persistence ≥ 2 enforced, fitted JSON round-trips through `load_params`.

Real-data look-ahead verification: 474 `EvidenceIndex` history checks, 0 mismatches; 0 rebuilt-vs-retained mismatches; loader asserts every selected row is dated strictly before the known-date bound and `known_from ≤ origin`.

## 9. Gate recommendation (descriptive; no release)

**Do not advance this fitted robust update as an improvement over `recent_workload`.** On the bounded diagnostic it is marginally worse in point estimates on matched FPTS CRPS (+0.32% relative), FPTS median MAE (+0.030; both intervals include zero) and minutes median MAE (+0.070; positive under both intervals), and slightly worse on per-game mean error; it is neutral-to-slightly-worse on episode false alerts and missed sustained shifts; coverage and mean Brier are marginally better but within paired uncertainty. The fit-fold gain is small and does not hold on the validation fold's combined objective. The state-level trigger fires for 98.3% of players at some point, so the intended "rare, deliberate shift" regime is not achieved with `evidenceThreshold=1.0`/`persistence=2` under the current fit objective. The implementation is correct, auditable and available as a control/adapter; any future variant should fit persistence/threshold on a shift-labelled objective (or a larger fit fold) rather than one-step MAE, and should be evaluated against this frozen version. No candidate may enter the dashboard from this batch; the reviewer owns gate conclusions. This diagnostic cannot qualify an arm for release.

## 10. Open dependencies and limitations

- **Shared envelope outcome semantics:** 584/1,258 eval cases are provisional (`unverified` in the envelope) because Task 2 scorecard labels carry no authoritative actuals for provisional rows; matched metrics use the 478 authoritative played outcomes, while per-game accuracy and episode follow-up labels use the Task 2 grading-only outcomes table (1,062 verified played). A prospective Part I.4 capture with authoritative finals would resolve this.
- **Two ISO weeks:** the bounded target windows span W03 and W51 only; week-block bootstrap is coarse and should not be over-read. Player-cluster intervals are reported alongside.
- **Fit fold size:** 167/119 prepared cases; the selected configuration is weakly separated from neighbours. Parameters are frozen in `robust-params.json`; re-fitting on a larger development span is a follow-up, not done here.
- **II.3 composition:** `ii3-duration` consumed `build_robust_profile` as the emission builder for its `ii2_robust_duration` arm under params sha `ad6a8848…`; it reported that composition ran on 1,400 diagnostic_repeat R1 cases. The module changed only in the slow-prior missing-count handling and `WorkloadTracker` revision handling after that run (fitted params unchanged); their composed arm is diagnostic-optional and owns its own artifacts. It is not part of this report's metrics.
- **Shared helper dependency:** the robust profile reuses `online_role_eval._played_rows`, `_templates`, `_base_profile`, `simulate_profile` and `PRIMARY_WEIGHTS` (not modified). If those private helpers change, re-run the unit tests and the diagnostic.
- **Episode-grade fallback:** no stub was used in the diagnostic; `run_episode_grade` wires the real `model.episode_grade` functions and raises if they are missing (`allow_stub=False` default). A synthetic unit fixture covers the interface.
- **Current-module reproducibility (post-run cleanup):** the diagnostic ran before the 04:22Z `_baseline` missing-count cleanup; that cleanup has no effect on any reported number: all fit/validation (6,453) and eval (64,549) played history rows have complete opportunity raw fields (0 missing-count rows), and rebuilding robust profiles from the current module (`aa7ba816…`) with the frozen params reproduces the store draws exactly on a 13-case evaluation sample (max |ΔFPTS| = max |Δminutes| = 0.0). The II.3 composed arm's run-time II.2 module sha was not recorded by II.2 (ii3-duration owns that arm); its diagnostics are marked diagnostic-optional there.
- **Reviewer corrections (2026-12-31):** see the note at the top of this report and `review-ii1-ii4.md` §3.2. Metrics artifacts, frozen params, store, episode grade and the do-not-advance gate are unchanged; only this report and the handoff were corrected.
- **No git commits/pushes** were made (lead owns commits). Run scratch was cleaned; only durable evidence under `implementation/prospective-2027/part-2-task-2/` is retained.

## 11. Exact reproduction

```sh
cd /home/aether/Documents/fantasy/fantasy-projections
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python -m unittest \
  model.test_challenger_robust_workload
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python \
  implementation/prospective-2027/part-2-task-2/run_diagnostic.py
```

The runner is deterministic given the frozen inputs and seeds; a fresh run recreates `robust-params.json`, the store (delete `store/` first or use `--skip-fit` to reuse the frozen parameters), the scorecard, episode export/grade, per-game accuracy and `run-summary.json` (≈150 s wall, single process, <1 GB peak). `--skip-loader-verification` omits the ≈25 s `EvidenceIndex` cross-check; `--skip-episode-grade` omits the episode export/grade. Full commands, hashes and schema are in the handoff.
