# Task 8 predeclaration (written before viewing holdout metrics)

**UTC timestamp:** 2026-12-19 11:39:03 UTC (`20261219-113903`)
**Scope:** Task 8 of `plan/next-model-improvements.md` in isolated track `fantasy-projections-track-8-20261217-142814`.

This note freezes the candidate definitions, evaluation blocks, cohorts, metrics, and gate rules before any forecast performance metric is computed. Data-audit counts (row/cohort/sample counts and archive join counts) were inspected beforehand; no CRPS, MAE, coverage, Brier, or pinball result has been observed at the time of writing.

## Common replay rules

- All replays use temporary copies of the saved database under `/tmp/opencode/task-8-*`; the production database and shared directories are never modified.
- Saved league scoring weights from the latest snapshot (`scoringVersion 37f110a6426b573b`) are used for every arm. Optional empirical rank CDF calibration and matchup multipliers are held off in these isolated replays (`calibration=None`) so each candidate differs from its baseline only in the predeclared mechanism. Optional role-state/closing inputs are not supplied.
- Forecasts are issued at `target_date T00:00:00+00:00` and use only player rows with `(date, game)` strictly before the target game and dates strictly before T. Role priors, pooled short rates, and pooled absence adjustments are fitted only from data strictly before the declared period/start cutoff.
- Beat odds use strict `FPTS > scoreToBeat` (ties are not beats). Frozen threshold grids are the played-game actual FPTS quantiles `.50/.75/.85/.90` over all played appearances strictly before the evaluation block start, plus reference `22.0`, deduplicated.
- Distribution metrics: CRPS, median MAE, 50%/80% empirical coverage and mean widths, mean strict beat Brier over the frozen grid plus reference, and reference-threshold beat Brier. Minutes accuracy uses the forecast median minutes conditional on playing (`minutesIfPlays.p50`) vs actual minutes. Lower-tail metrics use pinball loss at `tau=0.10` and `P(actual <= forecast p10)`.
- Default behavior and shared public interfaces are not changed. A candidate is promoted only if its predeclared gate passes; otherwise it remains experimental and the default model is unchanged.

## Experiment 1 — thin-history replay (run first)

**Evaluation periods (player-game dates):**
- Confirmation/secondary block: `2026-10-20` through `2026-11-30` (2026-27 season).
- Primary gate block: `2026-12-01` through `2026-12-15` (saved holdout block).
- Role priors (`form.fit_role_priors`) and training donor pool are fitted separately before each period: cutoff `2026-10-20` for confirmation, cutoff `2026-12-01` for holdout (strictly earlier dates only). Personal histories for each target game remain strictly earlier than that game.

**Predeclared cohorts (history proxies, not confirmed official labels):**
- `zeroHistory`: zero prior played appearances in local history.
- `oneToSeven`: 1–7 prior played appearances in local history.
- `newTeam`: at least 14 prior played NBA appearances and fewer than 8 prior played appearances for the target team.
- `newTeamObservedTransition`: subset of `newTeam` where the target team differs from the team of the player's immediately prior played appearance.
- Cohorts are reported separately; `allThin` is their disjoint union (`zeroHistory` + `oneToSeven` + `newTeam`). Official rookie/call-up/trade labels are not verified from the available data and are not used as names.

**Arms:**
- `currentFallback`: current model `make_profile()` fallback using the player's own prior rows (no role priors). For `zeroHistory`, the current model returns `NO_PLAYED_HISTORY` / unavailable and is reported with n=0 forecasts rather than fabricated.
- `roleAverageBaseline`: simple parametric role-average forecast using the player's assigned role cohort (or league prior when no personal profile is available), pooled per-minute rates and shooting conversion from `fit_role_priors`, and cohort mean/SD minutes with independent Poisson/binomial draws. No personal evidence replaces the pooled estimate.
- `rolePriorCandidate`: role priors used as the starting point for a quarter-structured forecast profile:
  - Role cohort assignment uses the nearest fitted role centroid on any prior personal played observations (or league prior for zero history); new-team classification uses the player's pre-window NBA role profile.
  - Minutes/usage (shot attempts and donor rotation shapes): empirical-Bayes shrinkage toward the role/league prior with prior strength `PRIOR_GAMES=8`, `USAGE_PRIOR_MINUTES=120`. Personal exposure weight replaces the pooled estimate as prior games accumulate.
  - After a team change (any prior other-team appearances and fewer than 8 prior target-team appearances), minutes and usage are relearned using target-team rows only; with zero target-team rows the role prior is used. Prior-team shooting conversion evidence is retained: all prior personal shot attempts/makes (prior and current team) are combined with the role/league conversion prior using `SHOOTING_PRIOR_ATTEMPTS=50` pseudo-attempts per shot type.
  - Rotation donor shapes mix personal target-team rows with the fitted cohort/league donor pool using the same personal prior strength 8; pooled donors are capped deterministically at 1200 rows per cohort.
  - Implemented as an experimental profile passed to the existing forecast/scoring pipeline with `calibration=None`; no default model files are changed.

**Metrics and gate:**
- Report per cohort and block: n, players, dates, FPTS CRPS, FPTS median MAE, median-minutes MAE, 50%/80% FPTS coverage and 80% width, mean strict beat Brier, reference (22.0) beat Brier, plus paired changes vs `currentFallback` on matched current-available cases and vs `roleAverageBaseline`.
- **Gate rule:** promote only if, on the primary holdout block: (a) on matched cases where `currentFallback` is available (`oneToSeven` + `newTeam`), `rolePriorCandidate` strictly lowers FPTS CRPS, does not worsen mean strict beat Brier, and does not worsen median-minutes MAE; (b) `rolePriorCandidate` strictly lowers FPTS CRPS versus `roleAverageBaseline` separately in each of `zeroHistory`, `oneToSeven`, and `newTeam`; and (c) each of the three cohorts has at least one holdout case. Any tie, missing cohort, or mixed result keeps the default unchanged.

## Experiment 2 — pooled teammate-absence pilot (run second)

**Archive join and case definitions (completed games through 2026-12-15):**
- Use the 2026-27 archive `injury_report` editions via temporary archive streaming, joined to the 382 completed games in the saved schedule/local appearances. For each game use the last archived report row per player with `report_time <= scheduled tipoff - 3 hours`. Keep `Out` designations at that cutoff.
- Verified status uses `player_game_status` joined on game, player, same team, `played=False`, `in_box_score=True`, and an existing local appearance row (outcome known). Team-game requires five verified starters (`starter=True`, `in_box_score=True`) for that team. Unmatched reports, status-missing rows, contradictory players, and teams without submitted status/starters remain unknown and are reported as excluded counts.
- High-usage regular screen (applied to the absent player before the target game): at least 4 prior played same-team appearances, median minutes >=24 over up to the last 10 prior same-team appearances, and >=15 `(FGA + 0.44*FTA)` per 36 minutes over those appearances. Candidate absence cases require verified DNP + high-usage screen + five verified starters for the absent player's team.

**Blocks and arms:**
- Development/confirmation: confirmed high-usage absence cases before `2026-12-01`.
- Primary gate block: `2026-12-01` through `2026-12-15`.
- A pooled ridge regression (`RIDGE_ALPHA=5.0`) is fitted chronologically on pre-holdout confirmed high-usage absence teammate rows (unique played teammate player-games) to predict deltas between actual and baseline current-model forecast (`calibration=None`) for: minutes, shot usage rate `(FGA+0.44*FTA)/MIN`, and assist rate `AST/MIN`. Covariates compare player roles and account for absences/lineup changes: baseline expected minutes, baseline usage rate, last verified starter indicator, count of other confirmed same-team absences in the game, and number of high-usage absent teammates in that team-game.
- `currentAbsenceBaseline`: current model quarter draws without absence adjustment.
- `pooledAbsenceCandidate`: apply predicted pooled deltas to each teammate draw (shift minutes clipped to >=0.5, rescale FGA/FTA to adjusted usage rate, rescale AST to adjusted assist rate, scale other counts with minutes, recompute points and FPTS with canonical scoring). High-usage confirmed absences only; other games/cases candidate equals baseline. Historical documented minutes restrictions, if any, are kept as a separate input (none documented in the real data).
- Also report a leave-one-team-game-out pooled pilot across all 33 confirmed high-usage absence games as a feasibility diagnostic only (never used for promotion).

**Metrics and gate:**
- Report join/exclusion counts and sample sizes exactly. On the confirmed high-usage absence teammate subset and on overall holdout played teammate player-games (all played appearances with prior history in `2026-12-01..2026-12-15`), report: median-minutes MAE, usage-rate MAE, assist-rate MAE, FPTS CRPS, FPTS median MAE, mean strict beat Brier, reference beat Brier. For overall, candidate adjustments apply only to confirmed-absence contexts; all other cases are unchanged.
- **Gate rule:** promote only if the primary holdout confirmed high-usage absence subset contains at least 30 distinct team-games AND the candidate strictly improves all primary metrics (minutes MAE, usage MAE, assist MAE, FPTS CRPS, mean strict beat Brier) on that subset while not worsening overall holdout CRPS/beat Brier. With the observed archive coverage (33 cases across 21 games all season), the holdout subset is expected to be far below 30; the gate therefore also declares `INSUFFICIENT_HOLDOUT_SAMPLE` when that minimum is not met. Sample is explicitly too small for player-specific adjustments; no player-level coefficients are fitted.

## Experiment 3 — general short-game branch (run third)

**Audit (full saved store through 2026-12-15 plus archive checks):**
- Short screen: at least 8 prior played same-team appearances, median of at least 24 minutes over up to the last 10 prior same-team appearances, and actual minutes <=60% of that median. Report total short appearances, players, quarter completeness, personal fouls >=5, current-season short appearances, event file coverage, ejection/injury-exit/foul-out text checks, injury-report minutes-cap text checks, and closing-feature count.
- Known caps: `role_events` with restriction/cap type are a separate input (zero stored in the real database; no cap applied in real replay). Support is retained and unit-tested synthetically.

**Blocks and arms:**
- Confirmation/secondary block: `2026-10-20` through `2026-11-30`, all played appearances meeting the screen at the target (conditional on playing).
- Primary gate block: `2026-12-01` through `2026-12-15`, all played appearances meeting the screen at the target.
- Pooled short rate (`pooledShortRate`) is fitted from eligible screen appearances strictly before each period start (cutoff `2026-10-20` / `2026-12-01`). For each target, the player's prior short count and prior eligible screen count are taken strictly before that game; pregame short probability uses a Beta-binomial posterior with prior strength `SHORT_BETA_STRENGTH=6.0` toward the pooled rate.
- Component definitions: prior same-team appearances are classified as short only if they themselves met the screen at the time and finished <=60% of their trailing median. Ordinary component excludes these classified short appearances from the workload estimate (and donor pool); short component donor pool combines the player's prior short rows with the pooled short pool using `SHORT_POOL_SHRINK=4.0` pseudo-appearances, retaining the base profile shot rates/conversion.
- Arms:
  - `current`: current quarter model draws (`make_profile` + raw structured sampling, `calibration=None`, no short branch), identical seed/scoring.
  - `twoComponent`: mixture draws conditional on playing: short branch with probability `p_short` (Beta posterior), ordinary branch with `1-p_short`; ordinary profile excludes classified short appearances (isolating isolated early exits from normal workload).
  - `twoComponentIncludeShort`: ablation identical to `twoComponent` except the ordinary component retains short appearances in its profile, directly testing whether an isolated early exit should move the normal-workload estimate.
  - `twoComponentWithKnownCap`: `twoComponent` plus any documented effective cap (real data: zero cap cases, so identical; synthetic unit test verifies cap behavior). Not used as a separate real performance arm.

**Metrics and gate:**
- Report per block and for short/ordinary subsets: n (all, short, ordinary), players, dates, median-minutes MAE, median-minutes bias, minutes lower-tail p10 pinball loss, minutes `P(actual <= p10)`, FPTS CRPS, FPTS median MAE, FPTS lower-tail p10 pinball loss, FPTS 50%/80% coverage and width, mean strict beat Brier, reference beat Brier, and beat-odds calibration (mean predicted vs actual beat rate at the reference threshold). Report normal-workload shift between all-prior and ordinary-only workbook medians.
- **Gate rule:** promote only if on the primary holdout block (all eligible screened cases, requires >=200 eligible cases and >=30 short cases): (a) `twoComponent` strictly lowers FPTS CRPS, mean strict beat Brier, FPTS lower-tail p10 pinball loss, and minutes lower-tail p10 pinball loss vs `current`; and (b) median-minutes MAE is not worse than `current` (<= current + 0.05 min). Ties, insufficient sample, or mixed results keep the default unchanged. Ablation `twoComponentIncludeShort` is reported for interpretation only.

## Handoff/documentation

For every shared file (`service.py`, `model.py`, `form.py`, CLI, OpenAPI, README) the final track report records exact diffs/patches required for integration. Because all candidates remain experimental unless a gate passes and defaults stay unchanged, no README/usage/openapi edits are planned unless required by an actual user-facing change. Unit tests are added to `fantasy_projections/test_form.py` or `test_projections.py`; the required full command is `python3 -m unittest fantasy_projections.test_form fantasy_projections.test_projections -q`. Temporary DB copies and archive temp files are deleted before completion.
