# Part I task 1 predeclaration — production-equivalent form-signal validation

**Predeclaration UTC timestamp:** 2026-12-19T18:07:46Z (`20261219-180746`)
**Track:** `/home/aether/Documents/fantasy/fantasy-projections-track-p1-t1-20261219-173500`
**Plan item:** Part I task 1, *Validate form signals against production-equivalent Lock-In forecasts* (`plan/next-model-improvements.md`)
**Status at writing:** frozen before opening or computing any holdout metric in this track.

This predeclaration fixes the matched replay design, blocks, cohorts, metrics, tolerances, exclusions and release rules below. It was written after reading the plan, the linked form/merge/integration reports and the source code, and before querying the track database for outcomes or inspecting the untouched holdout. The track database SHA-256 at writing is `c4e07da2315916bfa9169c382cbb3a67411bc08c8cdb41103fc13c65f0c4571e` (hash only; contents not queried). The frozen baseline/merge reports state that the saved history ends after `2026-12-15`; if that is not true, any later dates are still untouched by this predeclaration.

## 1. Evidence status and holdout

- **Burn-in / training history:** all verified played appearances strictly before `2026-10-01` (the 2025-26 season and earlier). Only data known by each forecast origin may be used for a forecast; this date identifies the frozen threshold-fitting period and the broad training/development boundary.
- **Development / confirmation block (retrospective, diagnostic only):** player-game dates `2026-10-01` through `2026-11-30`. Metrics are reported for explanation and regression comparison, never used to promote a form signal.
- **Retrospective audit block (already observed by earlier reports, not a release gate):** `2026-12-01` through `2026-12-15`. This block is retained only to exercise the replay implementation and compare with prior form/merge reports. It is explicitly labelled `retrospective_not_untouched`.
- **Primary untouched holdout:** verified `2026-27` regular-season player-game outcomes with target dates `2026-12-16` through `2026-12-31` inclusive, from finals that become available after this predeclaration. No parameter, case-selection rule, threshold or gate in this document may be changed after seeing it. If the frozen track database has no outcomes in that window, or fewer than the minimum sample below, the result is **insufficient sample / holdout unavailable** and the existing defaults remain unchanged.
- **Prospective saved-decision holdout:** real Task 4 Lock-In decisions whose original saved forecast revision, exact eligible game set, issuer time, scoring version, and verified final(s) exist. Only verified real records count as prospective evidence. Mocked or synthetic finals exercise implementation behavior only and are never reported as real prospective evidence. The primary future decision window is the same untouched block after `2026-12-15`; any older saved decision with a verified final is reported separately with its own date and counts, not silently mixed into the historical rolling replay.

## 2. Forecast origins and case identity

### 2.1 Per-game rolling replay origins

For a target played appearance on NBA/Sleeper date `D` (the saved appearance row's `date` field), the internal rolling replay origin is:

- `issueTime = D + "T00:00:00+00:00"` (ISO UTC), strictly before a game on date `D` under the saved daily cutoff convention.
- Evidence includes only player appearance rows with `date < D` and, when revision metadata exists, `known_from`/availability strictly at or before `issueTime`; team-game rows strictly before `D`; role events with `knownFrom <= issueTime` plus derived trades whose `knownFrom <= issueTime`; closing features strictly before `D`; calibration artifacts whose fit cutoff is strictly before `D`; HMM/role-prior fits with cutoff `D` (exclusive of `D` rows). No target-date row, future date, later revision, future role event, or future correction may enter the forecast. Origin builder is injectable so Part I task 5 can replace this local rolling reconstruction with its canonical versioned origin/evidence builder.
- Case ID is `pg:<playerId>:<gameId>:<date>:<issueTime>:<scoringVersion>`. Player-game identity is `(playerId, gameId)`. Multiple revisions of the same player-game are never counted as independent samples: replay uses the point-in-time inputs once per case; prospective/Lock-In grading selects one latest eligible verified final/revision per player-game and reports superseded revisions separately.
- Saved real snapshots/decisions are a separate prediction source: if a saved forecast revision exists at or before the decision issue time and exact saved eligible set is used, the case is labelled `saved_forecast_revision`; otherwise the rolling reconstruction is labelled `internal_rolling_replay`. The two sources are never pooled without a source label.

### 2.2 Weekly event origins

- A weekly Lock-In event is the event that **at least one eligible, played, selected game has realized league-scored FPTS strictly greater than `scoreToBeat`**. Ties are losses. The selected game set and score are the exact saved set and score captured at issue for real decisions.
- For real recorded decisions, the origin is the saved forecast revision's `issuedAt`/`forecastIssuedAt`, the saved eligible game IDs are `odds.selectedGameIds` (or the decision's captured game inputs when no selected subset exists), the saved score is `decision.scoreToBeat`, and eligibility/playing assumptions are those captured at issue. A missing final, ambiguous eligibility, or any selected DNP keeps the weekly event pending or explicitly excluded with a reason; it never silently becomes a loss and never discards independently gradeable single-game records. Single-game forecasts are graded separately under their own eligibility, issue-time, tipoff, scoring and final conditions.
- For internal historical evaluation, the weekly origin is the frozen week-boundary start at `00:00:00+00:00` of the week containing the selected games, strictly before every target game: the Task 5 verified boundary resolver when available, otherwise the provisional saved-schedule week mapping (`scheduleWeeksByDate`/week number) or Monday UTC grouping, explicitly labelled provisional. The selected game set is the player's team's scheduled game IDs in that week as known at the origin (from the available saved schedule/team-game history), not selected from realized performance. The weekly cohort uses the same player identities and scoring version as per-game cases; it does not redefine week boundaries independently of the origin builder hook.
- Weekly case ID is `wk:<playerId>:<week>:<issueTime>:<scoringVersion>`; a single player-week is never counted multiple times across revisions. Per-game Lock-In aggregates (single-game eligible games) are reported separately from the multi-game weekly event.

## 3. Arms (identical cases, origins, scoring and draws)

All arms use the same predeclared player-game IDs, issue times, point-in-time evidence, league scoring weights/scoring version (including all supported Sleeper bonuses), Doubtful/Out zero rule, and strict `FPTS > scoreToBeat` rule.

1. **`deployedProduction` (production-equivalent replay arm):** reproduces the regular requested-refresh forecast path: point-in-time profile via `model.make_profile` with role-HMM `role_forecast_context`, production `TeamHistory.context` matchup, closing probability/closing scenarios when sufficient reconciled closing history exists (otherwise explicitly reported unavailable), calibration and count-model flags (`countStats`/`boxScoreCountStats`) from a calibration artifact fitted strictly before the origin (or explicit uncalibrated fallback), `model.forecast` with normal seed/draw logic, league scoring with bonuses, and official Doubtful/Out zero handling. Where a production input is unavailable the reason is reported separately, not silently substituted or counted as a paired result.
2. **`formPriorRole`:** lookup form scenario `priorRoleBaselineConversion` built from the same point-in-time histories/HMM/role priors/pace/scoring and same case seed/draw count.
3. **`formCurrentRole`:** lookup form scenario `currentRoleBaselineConversion` under the same rules.
4. **`formUpdatedEfficiency`:** lookup form scenario `currentRoleUpdatedEfficiency`, available only when the per-shot efficiency gate includes at least one shot type; otherwise reported as unavailable/unmatched, never fabricated as zero.

Form scenarios remain explanation-only in this track. No default forecast, Lock-In odds, API default or model version is activated by this task unless the untouched-holdout release gate below genuinely passes.

## 4. Cohorts and exclusions

- **Per-game eligible cohort:** target appearance with `min > 0`, finite league-scored actual FPTS, target date in the block, and at least 8 prior played appearances (`min > 0`) with date strictly before target `D` known at the origin. Cases where the player lacks a usable production profile or form form state (e.g., fewer than 2 played appearances, missing regulation minutes/HMM state) are reported as unavailable with reason. A deterministic cap of at most 80 selected eligible player-games per target date is applied before seeing any forecast result, by smallest `SHA256("part1-task1-case:" + playerId + ":" + gameId + ":" + issueTime)`; all eligible count before cap is reported.
- **Paired per-game set:** cases where the two compared arms both produced a valid conditional forecast for the same case ID, origin, scoring version and draw count. Unmatched/unavailable cases are counted and reported separately by arm/reason and are never silently dropped or paired against a different origin.
- **Weekly eligible cohort (internal):** player-weeks with at least 8 prior played appearances before week start and 1–4 selected scheduled team games in the week, team identity stable at origin, and complete verified final status for every selected game needed by the event. If any selected game has a verified DNP, the weekly event is explicitly excluded with `selected_dnp_unverifiable` (not scored as a loss); a missing final or ambiguous eligibility is `pending_final`/`ambiguous_eligibility`; a game moved outside the original selected week without authoritative evidence remains excluded/pending per the Task 2/3 resolver hook. Single-game selected sets are graded separately with their own eligibility rule. Internal weekly outcomes use the realized maximum FPTS of played selected games; missing/DNP/moved handling follows the same rule.
- **Prospective decisions:** only real `lock_in_decisions`/results and verified finals count; decisions with missing final are pending, selected DNP excludes the weekly event, ambiguous eligibility excludes, and duplicate/revised decisions for the same player-week are not independent replicates. Record exact excluded counts and reasons.
- **Forecast exclusions:** Doubtful/Out zero rows are kept as status-zero forecasts (zero FPTS, zero beat probability) where the target game has official pre-tip status; historical replay has no archived status-zero conditioning and labels that gap. Forecasts issued at or after verified tipoff are excluded. Same-day finals completed after issue are excluded from evidence. Appearances with missing required scoring fields or non-finite values are excluded with a reason. No case is counted more than once per player-game or player-week.

## 5. Thresholds, metrics, seeds and intervals

- **Frozen thresholds:** played-game actual FPTS quantiles `.50/.75/.85/.90` computed only from played appearances strictly before `2026-10-01`, plus the reference `scoreToBeat = 22.0`, deduplicated and sorted. The same frozen grid is used for every arm, block and weekly event; reference-threshold Brier is reported separately. Ties never count as beats (`FPTS > threshold`).
- **Per-game metrics:** CRPS `E|X-y| - 0.5 E|X-X'|` (sample formula), median absolute error of median FPTS, 50% (P25–P75) and 80% (P10–P90) empirical interval coverage **and mean width**, strict beat Brier at each threshold/mean across the frozen grid plus reference, reference-threshold Brier, and predicted vs realized beat rate. Report paired differences on the identical matched set, plus separate arm-only and unmatched/unavailable counts.
- **Weekly event metrics:** independent weekly path probability `P(max selected game conditional draw > scoreToBeat)` using `weekly.simulate_weekly_paths` (independent model, 5000 path draws, common week seed), strict beat Brier against the realized event (ties loss), weekly-best CRPS/median MAE/50% and 80% coverage and width against realized maximum FPTS, reference Brier, and paired arm differences. Single-game selected events inherit the single game's conditional draws and are reported separately.
- **Draws/seeds:** per-game forecast draws = **200** for every arm; common case seed = first 16 hex digits of `SHA256("part1-task1-seed:" + league + ":" + playerId + ":" + gameId + ":" + issueTime + ":" + scoringVersion)` passed through additive optional seed hooks (default production behavior unchanged). Form scenario draws = 200 and form interval draws = 250 (validation harness defaults); weekly path draws = **5000**; common week seed derived from `SHA256("part1-task1-week:" + league + ":" + playerId + ":" + week + ":" + scoringVersion)`. Role-HMM and role-prior fits use fixed deterministic code; no random tuning on the holdout.
- **Uncertainty:** paired week-block bootstrap over independent schedule/ISO week blocks (2,000 resamples, seed `20261219`, 95% percentile interval). Blocks are defined before results; at least 2 nonempty blocks are required for an interval. Report per-block counts and intervals alongside point estimates.

## 6. Minimum sample and release gate

### 6.1 Minimum sample (checked before any gate can pass)

- Per-game role arms: at least **200** matched holdout player-games, at least **30** distinct players, at least **2** independent week blocks, with at least **40** matched cases in each of at least two blocks.
- Updated-efficiency scenario: at least **50** matched gated holdout player-games, at least **10** distinct players, at least **2** independent week blocks. Otherwise status is `INSUFFICIENT_SAMPLE_UPDATED_EFFICIENCY`.
- Weekly event: at least **100** matched holdout player-week events, at least **30** players, at least **2** independent week blocks, and at least **25** single-game selected cases for the separate single-game report. Otherwise status is `INSUFFICIENT_SAMPLE_WEEKLY`.
- Prospective real decisions: the same weekly minimum on verified real decisions across at least 2 independent weeks; a smaller real set is reported as insufficient prospective evidence, never padded with synthetic/mocked decisions.

### 6.2 Per-game gate (for a form scenario to replace deployed forecasts/odds)

On the untouched holdout matched set, a candidate must satisfy **all** of:

1. **CRPS:** mean candidate minus deployed ≤ `-0.005` (at least 0.005 absolute improvement), and the 95% paired week-block bootstrap lower bound for `deployed - candidate` is strictly `> 0`.
2. **Strict beat Brier:** mean candidate minus deployed ≤ `-0.001` over the frozen grid plus reference, and the paired week-block bootstrap lower bound for `deployed - candidate` mean Brier is strictly `> 0`; reference-threshold Brier must not worsen by more than `+0.001`.
3. **Median error:** candidate median-FPTS MAE not worse than deployed by more than `+0.05`.
4. **Interval calibration/width together:** 50% coverage candidate ≥ `0.45` and not lower than deployed by more than `0.02`; 80% coverage candidate ≥ `0.75` and not lower than deployed by more than `0.02`; mean 50% width ≤ deployed + `0.20`; mean 80% width ≤ deployed + `0.25` (width and coverage are reported together, never one alone).
5. **Updated-efficiency incremental condition:** if the candidate is `formUpdatedEfficiency`, it must also not be worse than `formCurrentRole` on mean CRPS by more than `+0.005` or on mean Brier by more than `+0.001`, with the same coverage/width tolerances.

### 6.3 Weekly event gate (for a form scenario to change Lock-In odds)

On the untouched holdout weekly matched set, a candidate must satisfy all of:

1. **Weekly strict-beat Brier:** mean candidate minus deployed ≤ `-0.002` and 95% paired week-block bootstrap lower bound for `deployed - candidate` is strictly `> 0`; reference Brier must not worsen by more than `+0.001`.
2. **Weekly-best CRPS:** candidate minus deployed ≤ `+0.005` (worsening tolerance; no requirement to improve CRPS), with coverage/width tolerances as in §6.2 item 4 applied to weekly-best intervals.
3. **Single-game separate report:** single-game selected events must meet the same Brier improvement margin (`-0.002`), bootstrap lower bound `> 0`, and not worsen reference Brier by `+0.001`; if fewer than 25 single-game cases the single-game gate is insufficient and the weekly candidate cannot be promoted for all Lock-In odds.
4. The corresponding per-game role-scenario gate (§6.2) must also pass for the same candidate; otherwise Lock-In odds remain unchanged.

### 6.4 Gate outcome rules

- If the untouched holdout is unavailable or below minimum sample: outcome `INSUFFICIENT_SAMPLE_OR_UNTOUCHED_HOLDOUT_UNAVAILABLE`; preserve existing default forecasts/odds and form as explanation-only; record the exact blocker and pending rerun for Part I task 5 integration.
- If any required check fails: outcome `FAILED_GATE`; keep existing defaults and form explanation-only.
- Only if every applicable sample, per-game, weekly and single-game check passes: outcome `PASSED_GATE`; promotion still requires explicit integration review; this track does not change defaults on retrospective data.
- Mocked implementation tests never count as prospective evidence and cannot pass a sample gate.

## 7. Implementation and handoff precommitments

- New replay logic will be isolated in a new module with injectable hooks for Part I task 5's origin/evidence builder and for tasks 2–3's canonical schedule resolver and Lock-In decision finalization. It will not create an incompatible independent week/schedule partition; fallback grouping is explicitly marked provisional.
- Audit cases to implement/test (using temporary databases only): `22` vs `22` (tie loss) and `22` vs `22.01` (strict win); two-game decision with one DNP; two-game decision with a cross-week verified move; missing/expired snapshot; newer/post-tip unrelated forecast revision; changed scoring configuration; correction after issue. Where the frozen pre-task-2 `lock_in.py` behavior is known to be pending (date mismatch treated as pending; same-date changed verified week currently not rejected), tests will exercise the new replay/decision hooks and record the precise handoff for tasks 2–3; no existing default behavior or public API is silently changed.
- Existing default forecasts, Lock-In odds, Doubtful/Out zero rule, strict `>` rule, Sleeper bonuses, refresh-only-on-request, raw play-by-play temp-only rule, and off-by-default pruning remain unchanged. No plan files are modified and no tasks are marked complete.
- Durable report path: `implementation/part-1-task-1-<short-description>-<UTC YYYYMMDD-HHMMSS>.md` in this track, with exact predeclaration hash, baseline/cutoff, commands/results, case counts, gate/blocker, handoff notes and remaining validation.
