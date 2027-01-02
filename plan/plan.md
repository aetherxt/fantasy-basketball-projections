# Fantasy Basketball Projections

Forecast how the players on my fantasy basketball roster will perform in upcoming NBA games. Show a range of outcomes, update the model as new games are played, and provide historical stats I can use to evaluate players. Make those results usable from the web dashboard and LLM tools. Let managers search and load their Sleeper NBA leagues. Use league `1411448359499075584` and its custom scoring as the current model tuning and evaluation reference. Use NBA-wide history for training and support free-agent lookups under the selected league’s scoring.

## In scope

- Start with Ball Knower’s Almanac (BKA) and the workspace’s custom Sleeper scoring. Research published NBA and fantasy forecasting methods and use the existing game history, prediction log, and weekly reviews to ground the design.

- Forecast per-game availability, minutes, box-score stats and fantasy points. Show the median and P25–P75 interval, with its interquartile range width. Assess the value of recent form, quarter and rotation patterns, coach usage, teammate availability, and opponent defense.

- Update eligible history and forecast inputs as games become final, and use chronological backtests to choose the model and retraining cadence. Include historical weekly high medians and last-N-game stats that show the effects of playing time and injury, without relying on Sleeper lock decisions.

- Recommend additional player stats for evaluating upside, consistency, and the risk that a player sits or plays limited minutes.

- Design a versioned JSON interface for the web dashboard and LLM tools, with stable player and game IDs, an as-of cutoff, scoring and model versions, and source freshness.

## Proposed design

**First-release injury rule.** On a requested refresh, read the latest official report for each game. Doubtful or Out gets a published 0 FPTS forecast. For other statuses, assume the player plays and show their played-game forecast. Defer a standalone appearance-probability model until there is enough timestamped injury history.

**Performance ensemble.** Test a mixture of complete stat-line draws from a role-matched historical model and a structured count model. Compare the blend with its components on chronological validation before selecting weights. Apply league scoring to every draw and compute the ranges and odds from the pooled distribution.

**Quarter tendencies are the first modeling priority.** Use play-by-play to learn how minutes and stat production change through a game. For Jamal Murray, test fourth-quarter scoring volume and efficiency after accounting for minutes and close-game opportunities. Combine period contributions into one full-game forecast.

**Python model and API first.** The first implementation delivers the Python forecast job, local JSON API and CLI. The proposed dashboard consumes the same JSON in a later phase. The default response includes the median, P25–P75 range, latest official injury status, and role assumptions.

**Python data and modeling.** Use Python for data ingestion, backfills, model fitting and forecast publication. Prefer documented JSON and Parquet sources that Python can read directly. The dashboard and Codex share the published JSON.

**Validation.** Compare the model with recent-score and minutes-based baselines using rolling, timestamped replays. Check whether the published ranges and threshold probabilities are calibrated. Test incremental gains from opponent, teammate, coaching and quarter features before relying on them.

**Historical player stats.** Take the median of the best qualifying score in each completed week. Use a proposed minutes floor of 60% of the player’s usual workload, bounded between 10 and 20 minutes. Include weeks with one qualifying game tentatively and show the median for weeks with two or more as a comparison. Show coverage counts with weekly highs. Keep injury and workload detail in the last-N views.

**Forecast evidence.** Use any relevant quantitative or qualitative evidence, including dated team, coach and beat reporting. Track source, freshness and reliability, and use evidence that was available at the cutoff when replaying forecasts.

**Resolve the roster by Sleeper username.** Find the manager’s NBA leagues and open the roster for the league they select. Apply that league’s recorded scoring rules to compatible simulated box scores and historical summaries, including free-agent lookups.

**Refresh only on request.** Dashboard Reload and an explicit Codex refresh run the same catch-up job. Browsing the dashboard or asking Codex to read saved projections uses the latest local snapshot.

**Forecast window and revisions.** Show upcoming games for the rest of this Sleeper matchup week and all of the next one. On every requested refresh, revise existing forecasts for upcoming games using newly available finals, injuries, rotations and roster changes. Show completed games as results and retain the original forecasts for review.

**Lock-In comparison.** Show the chance of beating the available score if the player appears in the eligible game, and the chance of a beat across a specified set of remaining eligible appearances. Report availability separately. Accept a user-entered score when the current score or its eligibility cannot be verified, and label the comparison assumptions. Explicit lock or pass recommendations are deferred until after replay testing.

**Two forecast APIs.** The roster API returns the selected Sleeper roster's projections and Lock-In comparisons. The player-lookup API resolves an NBA player by name or ID and returns that player's projections and historical stats under the selected league's scoring, including players outside the roster. Both read the same model and scoring revision. Lookup can show a player's league ownership when the snapshot contains it.

## Planned model improvements and tests

Start by verifying historical input timing and missing-data handling. Then compare the existing model with a minutes-calibration variant, pooled rookie and return priors, and updates that learn from each verified appearance. Evaluate role persistence, joint team minutes and adaptive ensembles in separate follow-up experiments. The prospective-2027 batch executed these as bounded retrospective/diagnostic challengers: no arm advanced; pooled dispersion and cold-start/thin-history signals are the strongest next candidates, the H24 pair is collecting, and the serving model remains `quarter-role-closing-6`. [Model experiment plan](model-experiments.md) · [Cross-domain literature review](../research-notes/cross-domain-data-modeling.md) · [Prospective-2027 outcomes](next-model-improvements-legacy.md#prospective-2027-workload-study-and-challengers-parts-i-and-ii)

### Prospective model candidates

The prospective-2027 batch completed the H24 producer and grader, froze the H24 protocol (`prospective-workload-2027` v1, SHA-256 `41e92e5d…`), captured and graded the first real H24 pair (`released_baseline` vs pinned Task 2 `recent_workload`; outcomes pending until verified finals), and ran bounded retrospective diagnostics for eight challengers: comparable-player opening-role prior, robust workload update, duration-aware role transitions, role/lead-aware minutes dispersion, shared team rotation, joint weekly/matchup draws, adaptive ensemble, and a sequence minutes benchmark. No challenger advanced and no serving or dashboard default changed; the strongest simpler signals were pooled dispersion and cold-start/thin-history gains. The Part I.5 audit fixes then enforced the live publication clock and freeze boundary (Fix 1), added release provenance and interrupted-slot recovery (Fixes 2–3), froze successor protocol v2 (`5fd85b11…`, `firstEligibleSlotUtc 2027-01-01T18:00:00Z`, v1 archived byte-identically) with missed-slot accountancy, rolling fit-cutoff policy, baseline component fallback accounting and a leakage hard gate (Fix 4), and corrected rotation OT inference and the zero-history prior with versioned legacy reproducibility (Fix 5). The gitignored local data was then rebuilt from reachable public sources: the first v2 live H24 slot (`H24@2027-01-01T22:00:00Z`, 45 cases/90 records) was captured and replay-verified with a pending grade, and the original v1 pair was regraded from tracked evidence (27 verified played/21 missing, 27 release-eligible pairs, `pending_headline_minimum`); the live v2 baseline is uncalibrated fallback (no release claim); rotation v2 was regenerated from the rebuilt archive DB and the active fixture re-pinned, with a partial II.6 v2 recheck (fixture evaluation unchanged; real-games scenario shifts small; scenario A still blocked on Task 2 predictions/sources) and Task 2/Part II.1 reruns remaining blocked on historical artifacts. Follow-up Tasks 2 and 3 were completed as retained-evidence diagnostics on 2027-01-01 UTC: the signed median bias scorecard found FPTS underprojection in the retained core but the predeclared recurrence gate failed, so no center adjustment was fitted; the teammate-absence redistribution evaluation found the minutes arm overcorrected and the attempts-only arm failed its primary ISO-week uncertainty gate despite passing five of six gates, so no arm advanced and the feasible-rotation ablation remains deferred. [Completed work](next-model-improvements-legacy.md#prospective-2027-audit-fixes-part-i5-fixes-1-4-and-5) · [Live-run report](../implementation/part-1-fix-4-successor-protocol-live-run-20270102.md) · [Data rebuild notes](implementation-agent.md) · [Follow-up outcomes](next-model-improvements-legacy.md#part-ii-follow-up-signed-median-bias-and-teammate-absence-redistribution) · [Merge report](../implementation/merge-20261231-043000.md) · [Follow-up merge report](../implementation/merge-20270101-180500.md) · [Open continuation items](tasks.md#open-items-and-continuation) · [Model experiment plan](model-experiments.md)

## Dashboard roadmap

Begin the standalone data dashboard next using the existing serving API and saved API forecasts while the prospective H24 study collects outcomes. Show issue time, source freshness and missing projections, including uncovered debuts. Validate the forecast ranges and matchup win probabilities before presenting them as calibrated. Lock-In decision review follows the dashboard. The pre-existing `web/` dashboard app and serving API changes were preserved at migration baseline `f8a780c`; no experimental challenger or diagnostic reconstruction enters the dashboard or serving defaults. [Open tasks](tasks.md) · [Task 2 results](../implementation/evaluation-run-20261230/online-role-updates/final-summary.md) · [Task 2 erratum](../implementation/evaluation-run-20261230/online-role-updates/erratum-20261230-181325.md)

### Hosted Sleeper dashboard

Build a standalone app for Sleeper fantasy basketball managers. The app uses the Python projection API and supports league selection. [Projection API usage](../usage.md) · [OpenAPI contract](../model/openapi.json)

- **League and roster setup.** Ask for the manager’s Sleeper username, list the NBA leagues returned for that user, and let them select one. Verify their roster in that league. Store the username and selected league ID in cookies, restore the selection on return, and provide controls to switch leagues or clear it. Use separate access controls for privileged dashboard actions.
- **Scoring notice.** Show this notice alongside the fantasy-point projections when league scoring differs from the tuning reference: “These models were tuned and evaluated for a league with custom Sleeper scoring. Accuracy and probability calibration may differ under your league’s rules.” Recompute scores and odds from compatible box-score draws using the selected league’s scoring rules. Show a score-only model’s fantasy-point outputs only when its scoring version matches. Flag unsupported scoring rules and show which scoring version the forecast used.
- **Current matchup.** Open on the user’s current Sleeper matchup and load projections for the rest of that matchup week. Show both managers’ rosters, saved scores, forecast ranges, and injury and lock status with source and freshness. Forecast both sides under the same scoring version and cutoff. Scroll below the current matchup for a league-wide view with each matchup’s projected totals and win odds. Label missing forecasts and any unverified matchup boundaries.
- **Player lookup and free agents.** Search NBA players by name or ID, including players outside the user’s roster. Show upcoming predictions, recent stats and weekly-high summaries under the selected league’s scoring. Use verified ownership and waiver data to label available players. Show the latest ownership update.
- **Loading and refresh.** A page load retrieves the latest available forecast for the selected league and displays its issue time. If that roster has no snapshot yet, show that it is being prepared or give the user a clear refresh action. Use persistent backend storage for snapshots. Decide the hosted refresh cadence independently of page loads.

### Model training and operations

Treat three jobs separately. Source ingestion fetches results, schedule, roster and injury changes. Projection refresh runs the selected model with those inputs before the relevant games. Retraining rebuilds model artifacts from verified observations on a controlled cadence.

- **Recommended in-season cadence.** Ingest verified finals daily and update history and form before the next forecast. Allow on-demand Reload and plan hosted projection refreshes daily and before games when reports change. Review model accuracy, coverage and data quality weekly. Compare weekly and four-week retrains against a frozen model on the same chronological cases. Use four weeks as the initial full retraining interval and run weekly candidate refits when compute and coverage allow. Select a shorter interval if it improves held-out forecasts consistently. Run an earlier refit after a material change in scoring or data coverage when verified evidence supports it.
- **Publish versioned forecasts.** Run scheduled work in a background job with logs and retries. Store the model version, fit cutoff, source and scoring versions, and actual forecast publication time. Verify refreshed forecasts before publication and use the most recent valid snapshot when a job fails. Retain a previous approved artifact for rollback. Evaluate a new model or training schedule on matched future cases before selecting it for serving.

### Matchup score distributions and Lock-In

The headline percentage is the forecast chance of winning the current Sleeper matchup. Estimate the remaining-week score distribution for each manager, then update the odds as new forecasts and verified locked scores arrive.

- **Best legal lineup for each manager.** Fetch the league’s starting slot counts and position eligibility. Keep settled scoring slots fixed and include the bench in the pool for open slots. Select the legal assignment of players to slots with the highest total projected score, using each player at most once and one counted NBA game per player. Use a roster-wide assignment so flexible slots do not take a player required in a more restrictive slot. Set the lineup using forecasts available at that origin, then simulate both managers’ totals from the selected lineups. Combine fixed scores with draws for the open slots.
- **Win percentage.** From paired draws of both teams’ totals, report the percentage in which each team finishes ahead and show tie probability separately. Show the range of possible totals for both teams, the locked contribution, and how much coverage depends on provisional inputs. Recompute the displayed probability on new snapshots. The dashboard forecast uses the best projected lineup and verified locks without requiring a log of wait choices.
- **Locked and settled scores.** Treat a score as locked when Sleeper explicitly reports the lock. Reload re-reads Sleeper after a manager locks a score. Where Sleeper provides points alone, leave the player unlocked and continue to forecast remaining eligible games. When the player has no games left in the matchup week, settle the slot at the latest verified game score. If the final score is missing, show settlement as pending. Retain the score, status and source by player, roster and matchup week for later grading or corrections.
- **Sleeper API check.** The public matchup responses sampled in this league returned lineup and point fields. They contained no explicit lock flag, locked game ID or click timestamp. Verify any future lock field against the app before using it. Reload reflects any newly reported status. [Sleeper API](https://docs.sleeper.com/) · [Sleeper Lock-In rules](https://support.sleeper.com/en/articles/6522833-lock-in-mode-details)
- **Lock-In review later.** When reliable locked scores are retained, compare them with the week’s eligible outcomes. Report the size and completeness of the verified sample. Keep this as a review feature after the matchup projections are working.

### Decisions to confirm before implementation

1. Set the hosted background refresh cadence and decide how to handle stale saved forecasts at page load.
2. Record the lineup selection statistic, initially the median fantasy-point projection, and the shared-game dependence assumptions used to simulate the two totals.

## Supporting documents

- [Algorithm research and evaluation plan](../research-notes/algorithm-research.md) maps the AI lectures to the proposed model, documents the weekly simulator and incremental updates, and compares statistical and deep-learning challengers.
- [Tasks](tasks.md) prioritizes follow-up work using the research and the implemented model's validation results.
- [Legacy improvements and corrective items](next-model-improvements-legacy.md) preserves completed tasks, audit findings, and verification records.
- [Data acquisition and advanced statistics](../research-notes/data-acquisition.md) identifies fetch routes, historical backfills and which external metrics to test.
- [Research and model design](../research-notes/research-and-model.md)
- [Local JSON interface](../research-notes/local-json-interface.md)
- [Implementation and local API runbook](runbook.md)
- Workspace references include [league scoring](../../scoring.md), [historical profiles](../../historical-profiles.md) and the [prediction log](../../prediction-log.csv).
