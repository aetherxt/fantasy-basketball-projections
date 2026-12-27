# Part I task 1 — production-equivalent form replay and audit report

**Report timestamp:** 2026-12-20T02:32:49Z (`20261220-023249`)
**Track copy:** `/home/aether/Documents/fantasy/fantasy-projections-track-p1-t1-20261219-173500`
**Plan item:** Part I task 1, *Validate form signals against production-equivalent Lock-In forecasts* (`plan/next-model-improvements.md`)
**Outcome:** `INSUFFICIENT_SAMPLE_OR_UNTOUCHED_HOLDOUT_UNAVAILABLE` — untouched holdout outcomes are not in the frozen database and there are zero real saved Lock-In decisions. No candidate passed, no defaults changed, and form remains explanation-only.

## 1. Predeclaration and frozen baseline

- **Predeclaration:** `implementation/part-1-task-1-predeclaration-20261219-180746.md`
  - UTC timestamp: `2026-12-19T18:07:46Z` (`20261219-180746`)
  - SHA-256: `4d7474c54149644c774c82daab94b85c2b4b54edc0a7379677e3cbc163f5c966`
  - Verified after replay: **matches**.
- **Track database:** `data/player-projections.sqlite3`
  - SHA-256 at predeclaration and after replay: `c4e07da2315916bfa9169c382cbb3a67411bc08c8cdb41103fc13c65f0c4571e` (unchanged; replay connects with SQLite `mode=ro`).
  - Maximum stored appearance date: `2026-12-15` (database counts: appearances 42,546; appearance_revisions 70,010; team_games 3,224; snapshots 10; role_events 0; schedule_revisions 0; matchup_week_boundaries 0; lock_in_decisions 0; lock_in_decision_results 0; form_states 579).
- **Baseline configuration from the latest saved snapshot:**
  - League `1411448359499075584`, roster `7`, snapshot issued `2026-12-17T10:27:02+00:00`, `dataThrough = 2026-12-15`.
  - Snapshot model version `quarter-role-closing-5`; replay code `model.VERSION = quarter-role-closing-6`.
  - Scoring version `37f110a6426b573b` (matches snapshot computed version).
  - Scoring weights: `{"ast":0.75,"blk":1.5,"bonus_ast_15p":3.0,"bonus_pt_40p":2.5,"bonus_pt_50p":5.0,"bonus_reb_20p":3.0,"dd":1.25,"dreb":0.5,"ff":-1.0,"fga":0.15,"fgmi":-0.2,"oreb":0.7,"pts":0.5,"reb":0.0,"stl":1.5,"td":2.5,"tf":-0.5,"to":-0.5,"tpm":0.4}`.
- **Frozen evidence blocks:**
  - Burn-in/training: strictly before `2026-10-01`.
  - Development diagnostic: `2026-10-01` through `2026-11-30`.
  - Retrospective already-observed audit: `2026-12-01` through `2026-12-15`, labelled `retrospective_not_untouched` (not release evidence).
  - Primary untouched holdout: `2026-12-16` through `2026-12-31` (unavailable in the frozen database).
- **Frozen thresholds:** actual played-game FPTS quantiles `.50/.75/.85/.90` computed strictly before `2026-10-01` (26,649 training games), plus reference `22.0`, sorted `[10.6, 16.5, 19.95, 22.0, 22.35]`; strict rule `FPTS > threshold` (ties are losses).
- **Frozen arms, draws and seeds:**
  - `deployedProduction`, `formPriorRole`, `formCurrentRole`, `formUpdatedEfficiency`.
  - Per-game forecast draws 200 for every arm; form scenario draws 200; form interval draws 250; weekly path draws 5,000 (`independent` path model).
  - Case seed: first 16 hex digits of `SHA256("part1-task1-seed:" + league + ":" + playerId + ":" + gameId + ":" + issueTime + ":" + scoringVersion)`.
  - Week seed: first 16 hex digits of `SHA256("part1-task1-week:" + league + ":" + playerId + ":" + week + ":" + scoringVersion)`.
  - Paired week-block bootstrap: 2,000 resamples, seed `20261219`, 95% percentile interval.
  - Deterministic per-date case cap: 80, by `SHA256("part1-task1-case:" + playerId + ":" + gameId + ":" + issueTime)`.
- **Frozen minimum sample and release gate (exact predeclaration §6):**
  - Role per-game: ≥200 matched holdout games, ≥30 distinct players, ≥2 week blocks, each of ≥2 blocks with ≥40 cases.
  - Updated efficiency: ≥50 matched holdout games, ≥10 distinct players, ≥2 week blocks.
  - Weekly: ≥100 matched player-week events, ≥30 players, ≥2 week blocks, and ≥25 single-game selected cases.
  - Prospective real decisions: same weekly minimum on verified real decisions across ≥2 independent weeks; zero verified real decisions is insufficient and is never padded with tests.
  - Per-game gate: CRPS candidate−deployed ≤ `-0.005` with 95% paired-block bootstrap lower bound of `deployed−candidate > 0`; strict-beat Brier ≤ `-0.001` with bootstrap lower bound `> 0` and reference Brier worsening ≤ `+0.001`; median MAE worsening ≤ `+0.05`; 50% coverage ≥ `0.45` and drop ≤ `0.02`; 80% coverage ≥ `0.75` and drop ≤ `0.02`; 50% width increase ≤ `+0.20`; 80% width increase ≤ `+0.25`; updated-efficiency must also be no worse than `formCurrentRole` by >`+0.005` CRPS or >`+0.001` Brier.
  - Weekly gate: strict-beat Brier ≤ `-0.002` with bootstrap lower bound `> 0` and reference worsening ≤ `+0.001`; weekly-best CRPS worsening ≤ `+0.005` with the same coverage/width rules; single-game report must meet `-0.002` Brier with lower bound `> 0` and ≥25 cases; the corresponding per-game role gate must also pass.
  - Gate outcome rules: unavailable/below-minimum holdout → `INSUFFICIENT_SAMPLE_OR_UNTOUCHED_HOLDOUT_UNAVAILABLE`; any failed required check → `FAILED_GATE`; all applicable checks passing → `PASSED_GATE` (still requires explicit integration review).

## 2. Code and test changes

### 2.1 New isolated replay/audit module

`fantasy_projections/form_replay.py` (new, self-contained; default refresh and Lock-In paths do not import it):

- **Point-in-time origin builder:** `LocalRollingOriginBuilder` reconstructs revision-aware appearances known strictly at/before the origin issue time, team-game matchup histories strictly before `D`, role events/derived trades with `knownFrom <= issueTime`, HMM/role priors fitted with cutoff `D` (exclusive of `D`), closing features strictly before `D`, and calibration fitted through `D-1` (or an explicit unavailable/uncalibrated fallback). Origin construction is injectable for Part I task 5.
- **Production-equivalent arm:** `_run_production_arm` runs the normal requested-refresh path: `form.role_forecast_context` when HMM is available → `model.make_profile` → `TeamHistory.context` matchup → `closing_model.pregame_close_probability`/closing scenarios when closing history/profile supports it → `model.forecast(..., n=200, profile, matchup, calibration, role_context, closing_probability, seed)` → league scoring with all Sleeper bonuses. It records unavailable reasons for missing closing/status/teammate inputs rather than substituting.
- **Form arms:** `_run_form_arms` calls `form.build_form` once per case with the case seed and draw settings, exposes `priorRoleBaselineConversion`, `currentRoleBaselineConversion`, and gated `currentRoleUpdatedEfficiency`, and reports `UPDATED_EFFICIENCY_GATE_WITHHELD` when the efficiency gate excludes all shot types.
- **Scoring and rules preserved:** `model.score` supplies actual/realized FPTS including bonuses; official Doubtful/Out rows remain `official_status_zero` forecasts (zero draws); strict `>` ties are losses; missing/invalid draws, schedule mismatches, post-tip issue times, and absent role artifacts are reported as exclusions/unavailable, never fabricated.
- **Metric/bootstrap/gate layer:** CRPS (`E|X−y| − 0.5 E|X−X′|` sample formula), median error, 50%/80% coverage and width together, strict beat Brier over the frozen grid plus reference, predicted vs realized beat rates, paired week-block bootstrap, arm-only vs matched/unmatched accounting, sample checks, per-game/weekly/single-game gate evaluation, deduplication by case ID, and JSON-safe report serialization (raw draws and raw case details excluded).
- **Weekly evaluator:** uses `weekly.simulate_weekly_paths` (`independent`, 5,000 paths, deterministic week seed) over each player's full scheduled team game set for the schedule week; single-game sets return the game's conditional draws with `singleGame=True`; missing final/ambiguous/selected-DNP/moved-game handling is explicit and separate from graded cases.
- **Decision audit/finalization hooks for tasks 2–5:** `replay_resolve_game_final`, `decision_finalize_payload`, `grade_decision`, `prospective_report`, with injectable `schedule_resolver`, `final_resolver`, `finalization_hook`, and `origin_builder`. These implement corrected same-week verified move, cross-week excluded/authoritative-eligibility, independent forecast/decision tipoff checks, exact issued snapshot selection, scoring-configuration mismatch checks, revision/correction provenance, tie/strict win, DNP/missing/ambiguous pending/exclusion, and duplicate player-week separation without changing `lock_in.py` defaults.
- **CLI/runner:** `run_replay(...)` and `python3 -m fantasy_projections.form_replay --db ... --blocks ... --output ...`. The runner short-circuits an unavailable primary holdout without fitting artifacts and records the exact blocker. During real-DB exercise the canonical retrospective block alias was found missing from `BLOCK_RANGES`; aliases were added and covered by a new test.

### 2.2 Additive deterministic seed hooks (defaults unchanged)

- `fantasy_projections/model.py`: `forecast(..., seed=None)` accepts an explicit integer seed; rejects booleans; when omitted reproduces the previous `sha256(f"{player['id']}:quarter-conditional-3")` default.
- `fantasy_projections/form.py`: `build_form(..., scenario_seed=None)` accepts an explicit integer seed; rejects booleans; when omitted reproduces the previous `_seed("scenario", pid, game_id, as_of_date)` default.
- No behavior, model version, refresh trigger, scoring, odds, pruning, retention, or Lock-In default was changed.

### 2.3 Tests

New `fantasy_projections/test_form_replay.py` (27 tests, temporary databases only) covers:

- seed hooks preserving defaults/rejecting booleans; predeclared seeds, case identity, block helpers;
- point-in-time origin filtering (pre-target rows only, revision-aware `known_from`, pre-origin role event/trade/target-date/team-row cutoffs, strict artifact fit cutoffs, unavailable artifact reasons);
- production arm parity with the normal profile/role/matchup path, bonus scoring, closing scenarios, unavailable closing reason, and gated updated-efficiency unavailability;
- Doubtful/Out zero rule across production and form arms; missing schedule/post-tip exclusion; missing role artifacts;
- weekly strict event path construction, DNP/pending/ambiguous exclusions, single-vs-multi path validation and determinism;
- metrics (CRPS, strict ties, intervals), paired bootstrap, matched/unmatched accounting, deduplication, gate pass/fail/insufficient/sample/updated-incremental cases;
- audit cases: `22` vs `22` tie loss, `22` vs `22.01` win, two-game decision with one DNP, missing final and ambiguous eligibility, verified cross-week move vs pending unverified move, missing/expired snapshot (`FORECAST_REVISION_EXPIRED`), newer post-tip unrelated revision, changed scoring configuration, post-tip forecast/decision exclusion, correction after issue with revision provenance, duplicate player-week prospective report;
- replay runner unavailable-holdout short-circuit and retrospective block alias/injected origin run.

## 3. Commands and test results

All run from the track copy:

```text
python3 -m py_compile fantasy_projections/form_replay.py fantasy_projections/test_form_replay.py fantasy_projections/model.py fantasy_projections/form.py
python3 -m unittest fantasy_projections.test_form_replay -q
  -> Ran 27 tests in 3.898s, OK

python3 -m unittest fantasy_projections.test_form fantasy_projections.test_projections fantasy_projections.test_form_replay
  -> Ran 145 tests in 5.861s, OK
```

The pre-existing suite and new suite both pass (145 total; includes loopback HTTP test noise as before). No plan file was modified and no plan task was marked complete.

Real-database replay commands (read-only SQLite URI; output JSON written only under `/tmp/opencode/p1-t1-work` and removed after reporting):

```text
time python3 -m fantasy_projections.form_replay \
  --db data/player-projections.sqlite3 --blocks retrospective_audit \
  --output /tmp/opencode/p1-t1-work/retrospective.json
  -> exit 0, real 2m58.103s

time python3 -m fantasy_projections.form_replay \
  --db data/player-projections.sqlite3 --blocks development \
  --output /tmp/opencode/p1-t1-work/development.json
  -> exit 0, real 8m19.865s
```

Both reports verified `predeclaration.sha256Matches = true`, `scoringVersionMatchesSnapshot = true`, `rawDrawsIncluded = false`, `rawCaseDetailsIncluded = false`.

## 4. Real-database evidence and provenance

- **Primary untouched holdout:** `playedOutcomeRows = 0`, `distinctPlayers = 0`, `distinctDates = []`, `maxStoredAppearanceDate = 2026-12-15`, `available = false`, reason `NO_VERIFIED_OUTCOMES_IN_PRIMARY_HOLDOUT_WINDOW`. The holdout gate was not fitted or evaluated on any substitute data.
- **Prospective real decisions:** `decisionCount = 0`, `independentDecisionCount = 0`, `gradedWeeklyCount = 0`, `singleGameGradedCount = 0`, `sample.sufficient = false`, blocker `INSUFFICIENT_PROSPECTIVE_EVIDENCE`.
- **Origin provenance (retrospective audit):** 14 date origins (`2026-11-30` weekly origin plus 13 game dates in `2026-12-01..2026-12-15`); all `local_rolling_reconstruction`; HMM and role priors available at all origins; calibration available at all 14 origins (`shrunk_empirical_rank_pool`, model version `quarter-role-closing-6`, fit through `D−1`); closing fit unavailable at all 14 (`CLOSING_HISTORY_INSUFFICIENT_OR_UNAVAILABLE`).
- **Origin provenance (development):** 40 date origins (`2026-10-20..2026-11-30`); all `local_rolling_reconstruction`; calibration available at 19/40 origins and unavailable/uncalibrated fallback at 21/40 (`CALIBRATION_ARTIFACT_UNAVAILABLE_UNCALIBRATED_FALLBACK`); closing unavailable at all 40 (`CLOSING_HISTORY_INSUFFICIENT_OR_UNAVAILABLE`); HMM/priors fitted.
- **Schedule provenance:** saved schedule has 1,230 resolved games, no `schedule_revisions` or `matchup_week_boundaries`; grouping `provisional_saved_schedule_week`, `scheduleGroupingProvisional = true`, saved schedule `knownFrom = 2026-12-16T12:31:32+00:00` (after the replay origins). Case provenance records `scheduleKnownAfterOrigin = true` where applicable. Fallback grouping is explicitly provisional and must be replaced by Part I task 5's canonical resolver/revisions.
- **Status conditioning:** no archived pre-tip status-zero conditioning in historical evidence; provenance labels `statusConditioning = unavailable_historical`; production Doubtful/Out zero handling remains implemented and tested (injected status only in tests, labelled `injected`).
- **Production refresh nuances omitted in historical replay and labelled:** no archived `teammateContext` (service sets `appliedToProjection: false` even when present) and no archived injury/status snapshots; replay reports these as unavailable rather than inventing rows.

## 5. Retrospective audit replay (`2026-12-01..2026-12-15`, diagnostic only)

This block is already observed and is **not** release evidence; its numbers only exercise the implementation and compare with prior reports. Gate result for this block is not a promotional evaluation.

### 5.1 Per-game selection and exclusions

- 13 target dates with played rows: `2026-12-01..08`, `10`, `12..15`.
- Target rows: 2,030 (1,707 played/scored; 323 target DNP rows excluded from played cohort).
- Played rows excluded before cap: 34 (`FEWER_THAN_8_PRIOR_PLAYED_APPEARANCES`).
- Eligible before cap: 1,673; selected after deterministic cap: **872** game cases (10 dates capped at 80; 5 dates below cap; 801 eligible candidates not selected by cap).
- All 872 selected cases produced valid 200-draw production and prior/current form forecasts; all are labelled `predictionSource = internal_rolling_replay`, `evidenceBlock = retrospective_not_untouched`.
- Updated-efficiency arm: 2 available paired cases (1 player, week 8), **870 unavailable** with `UPDATED_EFFICIENCY_GATE_WITHHELD`.

| Arm | n | Unavailable | CRPS | Median abs err | Cov50 | Width50 | Cov80 | Width80 | Mean Brier | Ref Brier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| deployedProduction | 872 | 0 | 3.0342 | 4.2208 | 0.4897 | 7.1470 | 0.7787 | 13.3993 | 0.1024 | 0.0720 |
| formPriorRole | 872 | 0 | 3.3059 | 4.6341 | 0.4335 | 6.9683 | 0.7259 | 13.4367 | 0.1077 | 0.0735 |
| formCurrentRole | 872 | 0 | 3.1238 | 4.3704 | 0.4450 | 6.7978 | 0.7408 | 13.0048 | 0.1023 | 0.0708 |
| formUpdatedEfficiency | 2 | 870 | 1.9855 | 1.4375 | 1.0000 | 9.9250 | 1.0000 | 21.3600 | 0.1257 | 0.1507 |

Paired comparisons on identical matched cases (deltas are candidate − baseline; bootstrap lower bound is 95% lower bound of baseline − candidate; blocks are weeks 7, 8, 9 with 3 blocks having ≥40 cases for the role arms):

| Comparison | Matched n | Players | Blocks | ΔCRPS | ΔBrier | ΔRef Brier | ΔMAE | ΔCov50 | ΔWidth50 | ΔCov80 | ΔWidth80 | Boot lower CRPS | Boot lower Brier | Unmatched |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| deployedProduction → formPriorRole | 872 | 359 | 3 | 0.2717 | 0.0052 | 0.0015 | 0.4132 | −0.0562 | −0.1787 | −0.0528 | 0.0373 | −0.2926 | −0.0076 | baseline 0, candidate 0, draws 0 |
| deployedProduction → formCurrentRole | 872 | 359 | 3 | 0.0896 | −0.0002 | −0.0012 | 0.1496 | −0.0447 | −0.3492 | −0.0378 | −0.3945 | −0.1218 | −0.0006 | baseline 0, candidate 0, draws 0 |
| deployedProduction → formUpdatedEfficiency | 2 | 1 | 1 | −2.4046 | −0.0980 | −0.2730 | −5.3375 | 0.5000 | −5.1437 | 0.0000 | −7.1475 | unavailable (`FEWER_THAN_TWO_NONEMPTY_BLOCKS`) | unavailable | baseline 0, candidate 870, draws 0 |
| formCurrentRole → formUpdatedEfficiency | 2 | 1 | 1 | 0.0891 | 0.0048 | 0.0190 | 0.0875 | 0.0000 | −0.3875 | 0.0000 | 1.4450 | unavailable (`FEWER_THAN_TWO_NONEMPTY_BLOCKS`) | unavailable | baseline 0, candidate 870, draws 0 |

### 5.2 Weekly events (`2026-12-01..2026-12-15`, diagnostic only)

- Week candidates selected: week 7 (start `2026-11-30`): 573 evaluated → 250 cases; week 8 (start `2026-12-07`): 575 → 277 cases; week 9 (start `2026-12-14`): 577 → 0 cases (all 577 pending/incomplete finals). Total cases 527 (pending records 1,041; excluded reasons: fewer than 8 prior played appearances 295, pending final 1,041, selected DNP unverifiable 157).
- Because week 7 crosses the development/audit boundary (Nov 30 vs Dec 1–6), cases are split by evidence block: **408** audit-only (`retrospective_not_untouched`, 32 single-game + 376 multi-game, 299 players, 2 blocks) and **119** `mixed_blocks` (week 7, 1 block; combined 527-case metrics are recorded in the JSON report).
- Updated-efficiency weekly arm: 0 matched, **527 unavailable** (`UPDATED_EFFICIENCY_GATE_WITHHELD` across 32 scheduled games); no fabrication.

Audit-only `retrospective_not_untouched` weekly arm metrics (n = 408):

| Arm | n | Unavailable | CRPS | Median abs err | Cov50 | Width50 | Cov80 | Width80 | Mean Brier | Ref Brier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| deployedProduction | 408 | 0 | 2.9709 | 4.1504 | 0.4534 | 6.4334 | 0.7525 | 12.3772 | 0.1262 | 0.1127 |
| formPriorRole | 408 | 0 | 3.1381 | 4.4010 | 0.4265 | 6.4049 | 0.7426 | 12.4514 | 0.1303 | 0.1110 |
| formCurrentRole | 408 | 0 | 2.9882 | 4.1912 | 0.4363 | 6.3957 | 0.7328 | 12.2485 | 0.1239 | 0.1070 |
| formUpdatedEfficiency | 0 | 408 | — | — | — | — | — | — | — | — |

Paired audit-only weekly comparisons (408 cases, 299 players, 2 blocks; all states evaluated):

| Comparison | n | ΔCRPS | ΔBrier | ΔRef Brier | ΔMAE | ΔCov50 | ΔWidth50 | ΔCov80 | ΔWidth80 | Boot lower CRPS | Boot lower Brier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| deployedProduction → formPriorRole | 408 | 0.1672 | 0.0040 | −0.0017 | 0.2506 | −0.0270 | −0.0285 | −0.0098 | 0.0742 | −0.1734 | −0.0095 |
| deployedProduction → formCurrentRole | 408 | 0.0173 | −0.0023 | −0.0057 | 0.0408 | −0.0172 | −0.0377 | −0.0196 | −0.1287 | −0.0440 | −0.0047 |
| deployedProduction → formUpdatedEfficiency | 0 | — | — | — | — | — | — | — | — | unavailable | unavailable |

Single-game selected report (separate from multi-game weekly event; 32 cases, 32 players, 2 blocks):

- `deployedProduction`: CRPS 2.4366, MAE 3.2898, Cov50 0.6250, Width50 6.8418, Cov80 0.9062, Width80 13.3305, Mean Brier 0.0808, Ref Brier 0.0522.
- `formPriorRole`: CRPS 2.8715, Cov50 0.5625, Cov80 0.9062, Mean Brier 0.0943, Ref Brier 0.0618; paired vs deployed: ΔCRPS 0.4349, ΔBrier 0.0135, ΔRef 0.0095, bootstrap lower CRPS −0.5772 / Brier −0.0146.
- `formCurrentRole`: CRPS 2.6204, Cov50 0.5938, Cov80 0.8750, Mean Brier 0.0853, Ref Brier 0.0574; paired vs deployed: ΔCRPS 0.1838, ΔBrier 0.0045, ΔRef 0.0052, bootstrap lower CRPS −0.2315 / Brier −0.0122.
- `formUpdatedEfficiency`: 0 available (32 unavailable).
- Multi-game summary: 495 cases, 313 players, 2 blocks; deployed CRPS 3.0569 / Brier 0.1312, prior CRPS 3.2017 / Brier 0.1353, current CRPS 3.0565 / Brier 0.1282.

Mixed-block week 7 cases (119, 1 block, diagnostic only): deployed CRPS 3.1849 / Brier 0.1345, prior CRPS 3.3309 / Brier 0.1413, current CRPS 3.1734 / Brier 0.1312; single-game block bootstrap unavailable (one block), so no interval claim.

## 6. Development diagnostic replay (`2026-10-01..2026-11-30`, diagnostic only)

- Per-game: 40 target dates (`2026-10-20..2026-11-30`), 8,349 target rows (6,728 played/scored; 1,621 DNP target rows), 481 played rows excluded for fewer than 8 prior played appearances, 6,247 eligible before cap, **3,075** selected cases (all 40 dates; 3,075 cap-selected, 3,172 capped away), all `evidenceBlock = development`, all production/prior/current available. Updated-efficiency: 9 available, 3,066 unavailable (`UPDATED_EFFICIENCY_GATE_WITHHELD`).
- Development-only weekly evidence block: **1,376** cases (weeks 1–6, 366 players, 6 blocks; all multi-game, 0 single-game); week 7 intersects the block boundary and is reported separately as 119 `mixed_blocks` plus 131 `retrospective_not_untouched` (11 single-game). Combined development-run weekly output (1,626 cases) is in the JSON report; unsafe promotion claims are not made from it.
- Development weekly exclusions across weeks 1–7: fewer than 8 prior played appearances 816, pending final 1,592, selected DNP unverifiable 585. Updated-efficiency weekly: 4 available multi-game cases, 1,622 unavailable.

Development per-game arm metrics (n = 3,075):

| Arm | n | Unavailable | CRPS | Median abs err | Cov50 | Width50 | Cov80 | Width80 | Mean Brier | Ref Brier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| deployedProduction | 3075 | 0 | 3.2000 | 4.4482 | 0.4280 | 6.3391 | 0.6985 | 12.0916 | 0.1042 | 0.0710 |
| formPriorRole | 3075 | 0 | 3.4886 | 4.9214 | 0.4293 | 7.4607 | 0.7242 | 14.3981 | 0.1112 | 0.0735 |
| formCurrentRole | 3075 | 0 | 3.2452 | 4.5759 | 0.4403 | 7.1075 | 0.7376 | 13.5860 | 0.1049 | 0.0717 |
| formUpdatedEfficiency | 9 | 3066 | 4.0500 | 5.9111 | 0.3333 | 8.6111 | 0.7778 | 16.5472 | 0.2302 | 0.3007 |

Paired development game comparisons (all 3,075 matched, 439 players, 7 blocks, all 7 blocks ≥40 cases; deltas candidate − baseline):

| Comparison | ΔCRPS | ΔBrier | ΔRef | ΔMAE | ΔCov50 | ΔWidth50 | ΔCov80 | ΔWidth80 | Boot lower CRPS (7 blocks) | Boot lower Brier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| deployedProduction → formPriorRole | 0.2886 | 0.0070 | 0.0025 | 0.4732 | 0.0013 | 1.1216 | 0.0257 | 2.3066 | −0.3776 | −0.0097 |
| deployedProduction → formCurrentRole | 0.0452 | 0.0007 | 0.0007 | 0.1277 | 0.0124 | 0.7684 | 0.0390 | 1.4944 | −0.1092 | −0.0030 |
| deployedProduction → formUpdatedEfficiency | 0.0546 | −0.0050 | −0.0216 | 0.1028 | 0.0000 | 0.3597 | 0.1111 | 1.3444 | −0.8582 (5 blocks, 9 cases) | −0.0656 |
| formCurrentRole → formUpdatedEfficiency | 0.0781 | 0.0080 | 0.0117 | 0.0806 | −0.1111 | −0.1514 | 0.0000 | −0.1078 | −0.3681 (5 blocks, 9 cases) | −0.0338 |

Development-only weekly block metrics (n = 1,376, 366 players, 6 blocks):

| Arm | n | Unavailable | CRPS | Median abs err | Cov50 | Width50 | Cov80 | Width80 | Mean Brier | Ref Brier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| deployedProduction | 1376 | 0 | 3.1828 | 4.3718 | 0.4055 | 5.8864 | 0.6875 | 10.9860 | 0.1324 | 0.1181 |
| formPriorRole | 1376 | 0 | 3.3987 | 4.6598 | 0.4302 | 6.6351 | 0.7064 | 12.8980 | 0.1433 | 0.1236 |
| formCurrentRole | 1376 | 0 | 3.2039 | 4.4048 | 0.4462 | 6.5042 | 0.7180 | 12.6251 | 0.1345 | 0.1184 |
| formUpdatedEfficiency | 4 | 1372 | 3.7891 | 5.8250 | 0.2500 | 8.1250 | 0.7500 | 15.3750 | 0.0915 | 0.1612 |

Development-only weekly paired comparisons (1,376 cases, 366 players, 6 blocks): deployed→prior ΔCRPS 0.2159, ΔBrier 0.0109, ΔRef 0.0055, ΔCov50 0.0247, ΔWidth50 0.7487, ΔCov80 0.0189, ΔWidth80 1.9119, bootstrap lower CRPS −0.2853 / Brier −0.0140; deployed→current ΔCRPS 0.0212, ΔBrier 0.0021, ΔRef 0.0003, ΔCov50 0.0407, ΔWidth50 0.6178, ΔCov80 0.0305, ΔWidth80 1.6391, bootstrap lower CRPS −0.0696 / Brier −0.0040; updated efficiency had only 4 available cases across 3 blocks, so its incremental comparison is not sample-sufficient.

These retrospective diagnostics show no basis to promote a form arm; because they are observed diagnostic blocks, they do not alter the frozen release decision or defaults.

## 7. Audit cases implemented and verified

All audit cases run against temporary SQLite databases in `test_form_replay.py` (mock/synthetic finals are never counted as real prospective evidence):

- **Strict tie/win:** `22` vs `scoreToBeat = 22` is a loss; `22.01` vs `22` is a win (`test_audit_strict_tie_loss_22_versus_22_01_win`).
- **Two-game decision with one DNP / missing / ambiguous:** selected DNP excludes weekly event while other played single-game records remain independently gradeable; missing final remains pending; ambiguous appearance excluded (`test_audit_two_game_one_dnp_missing_and_ambiguous_pending_semantics`, `test_weekly_build_strict_event_paths_dnp_pending_and_ambiguity`).
- **Game moved to another week:** verified cross-week move excluded unless authoritative eligibility is supplied; verified same-week move can grade; unverified move remains pending `reschedule_pending_verification` (`test_audit_cross_week_verified_move_and_pending_unverified_move`).
- **Missing/expired snapshot:** exact issued snapshot missing raises/produces `FORECAST_REVISION_EXPIRED` and excluded result (`test_audit_missing_newer_post_tip_and_changed_scoring_snapshots`).
- **Newer/post-tip unrelated revision:** saved issue snapshot preserved; later unrelated snapshot ignored; post-tip forecast and decision are excluded (`test_audit_post_tip_forecast_and_decision_are_excluded`).
- **Changed scoring configuration:** changed scoring version/weights yields `scoring_configuration_mismatch`; changed model/snapshot mismatch is separated (`test_audit_missing_newer_post_tip_and_changed_scoring_snapshots`).
- **Correction after issue:** latest verified final is used, superseded revisions/correction-after-issue provenance is surfaced, and the revised score updates the grade (`test_audit_correction_after_issue_uses_latest_final_and_surfaces_revisions`).
- **Duplicate player-week:** prospective report keeps duplicate decisions/player-weeks separate and counts independent decisions only once (`test_prospective_report_keeps_duplicate_player_weeks_separate`).
- **No verified real decisions:** real track DB returns zero decisions and insufficient prospective sample; mocked tests do not satisfy it.

## 8. Gate decision and blocker

For both real-DB runs, the untouched holdout evidence check found zero verified outcomes in `2026-12-16..2026-12-31` (`maxStoredAppearanceDate = 2026-12-15`). `run_replay` therefore did not fit or project the holdout and returned:

```text
outcome: INSUFFICIENT_SAMPLE_OR_UNTOUCHED_HOLDOUT_UNAVAILABLE
blockers: ["PRIMARY_UNTOUCHED_HOLDOUT_UNAVAILABLE:NO_VERIFIED_OUTCOMES_IN_PRIMARY_HOLDOUT_WINDOW"]
passedCandidates: []
prospectiveSampleSufficient: false
```

Every candidate (`formPriorRole`, `formCurrentRole`, `formUpdatedEfficiency`) has status `INSUFFICIENT_SAMPLE_OR_UNTOUCHED_HOLDOUT_UNAVAILABLE` with no historical holdout checks evaluated. Default forecasts, Lock-In odds, API defaults, and form explanation-only status are unchanged. No promotion is claimed from retrospective development/audit runs.

## 9. Handoff notes for Part I tasks 2–5

- **Origin/evidence seam (task 5):** pass a canonical `origin_builder` (callable `(target_date, issue_time)` or object with `build`/`build_evidence`) to `run_replay`/builders. It should supply revision-aware histories/events known at issue, canonical team-game/matchup rows, HMM/role priors fit with predeclared cutoff, closing features strictly before `D`, calibration artifact fit strictly before `D`, and canonical provenance. The current `LocalRollingOriginBuilder` is the isolated fallback and is labelled `local_rolling_reconstruction`.
- **Schedule/boundary seam (task 5):** supply canonical schedule/revision/boundary data and/or `schedule_resolver(db, decision, game_input, now_iso)`; the existing track DB contains zero schedule revisions and zero matchup boundaries, and saved schedule `knownFrom` is after replay origins, so current grouping is provisional. `load_replay_schedule` already overlays task-5 schedule/boundary revisions when present; `build_weekly_cases` and decision hooks accept injected resolver/finalizer hooks and authoritative eligibility flags.
- **Lock-In finalization seam (tasks 2–3):** use `replay_resolve_game_final`, `decision_finalize_payload`, `grade_decision`, and `prospective_report` semantics when upgrading production `lock_in.py`. Pre-task-2 `lock_in.py` defaults still treat any saved/actual date mismatch as pending and do not reject same-date verified cross-week moves; the replay hooks implement the corrected per-game status, independent issue/decision tipoff validation (equality ineligible), verified same-week moves, cross-week exclusion/authoritative override, revision provenance, and separate single-game vs weekly statuses. `lock_in.py` defaults were intentionally left untouched in this track.
- **Closing/status/count-model evidence gaps:** historical closing fits are unavailable (`CLOSING_HISTORY_INSUFFICIENT_OR_UNAVAILABLE` 14/14 audit, 40/40 development); archived pre-tip injury/status-zero conditioning and teammate context are unavailable and labelled. Production arm uses closing scenarios and calibration/count-model flags when available and reports exact unavailable reasons otherwise. Task 3/5 should supply reconciled historical closing/count inputs and canonical status provenance when available; no substitutions were made.
- **Data/rules preservation:** Doubtful/Out zero rule, strict `>` rule, Sleeper scoring including bonuses, refresh-only-on-request, raw play-by-play temp-only handling, and pruning-off default were not changed.
- **Exact differences from live refresh to review during integration:** predeclared strict-before-`D` HMM/role-prior cutoff (`D`, exclusive of target-date rows) and calibration through `D-1`; no live `teammateContext`/status-conditioning path in historical replay; provisional saved-schedule grouping until task 5; source labels distinguish `internal_rolling_replay` from `saved_forecast_revision` for future decisions.

## 10. Remaining validation and rerun instructions

1. After verified finals for `2026-12-16..2026-12-31` are ingested into the track/evaluation database (and/or after task 5 canonical schedule/origin data lands), rerun the frozen evaluation with unchanged predeclaration and code rules. Example inspection command (read-only):
   ```text
   python3 -m fantasy_projections.form_replay \
     --db data/player-projections.sqlite3 \
     --blocks primary_untouched_holdout \
     --output /tmp/opencode/p1-t1-holdout.json
   ```
   Also rerun development/audit blocks only if you need updated diagnostics; never use them as release evidence.
2. Collect verified real Task 4 decisions (original issue-time snapshot, exact selected eligible game set, scoring version, verified finals/schedule resolution) across at least two independent weeks; the predeclared weekly minimum is 100 matched events/30 players/≥25 single-game cases, and zero saved decisions is currently insufficient. Keep mocked audit tests out of real evidence.
3. Integrate tasks 2–3 finalization semantics and task 5 origin/schedule resolver into production paths, then evaluate the frozen gate. Promotion of any form scenario remains blocked until `PASSED_GATE` on the untouched holdout plus explicit integration review; otherwise retain existing defaults and explanation-only form.
4. Continue to preserve raw-appearance provenance, strict `>` ties-as-loss, Doubtful/Out zero rule, scoring bonuses, refresh-only-on-request, temp-only raw play-by-play, and pruning off by default.

## 11. Cleanup

Temporary replay JSON and probe files under `/tmp/opencode/p1-t1-*` were removed after extracting the tables above. The track database hash remained unchanged, plan files were not modified, and no plan tasks were marked complete.
