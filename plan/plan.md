# Fantasy Basketball Projections

Forecast how the players on my fantasy basketball roster will perform in upcoming NBA games. Show a range of outcomes, update the model as new games are played, and provide historical stats I can use to evaluate players. Make those results usable from the web dashboard and LLM tools.

## In scope

- Start with Ball Knower’s Almanac (BKA) and the workspace’s custom Sleeper scoring. Research published NBA and fantasy forecasting methods and use the existing game history, prediction log, and weekly reviews to ground the design.

- Forecast per-game availability, minutes, box-score stats and fantasy points. Show the median and P25–P75 interval, with its interquartile range width. Assess the value of recent form, quarter and rotation patterns, coach usage, teammate availability, and opponent defense.

- Plan an online update after each new finalized game and a chronological backtest. Include historical weekly high medians and last-N-game stats that show the effects of playing time and injury, without relying on Sleeper lock decisions.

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

**Start with a Sleeper username.** Resolve the account, find its NBA leagues, and use the selected league to fetch the user's roster and scoring settings. If several leagues match, show those leagues for selection and remember the choice locally. Score every simulated box score and historical summary under the selected league's rules, with its scoring version recorded.

**Refresh only on request.** Dashboard Reload and an explicit Codex refresh run the same catch-up job. Browsing the dashboard or asking Codex to read saved projections uses the latest local snapshot.

**Forecast window and revisions.** Show upcoming games for the rest of this Sleeper matchup week and all of the next one. On every requested refresh, revise existing forecasts for upcoming games using newly available finals, injuries, rotations and roster changes. Show completed games as results and retain the original forecasts for review.

**Lock-In comparison.** Show the chance of beating the available score if the player appears in the eligible game, and the chance of a beat across a specified set of remaining eligible appearances. Report availability separately. Accept a user-entered score when the current score or its eligibility cannot be verified, and label the comparison assumptions. Explicit lock or pass recommendations are deferred until after replay testing.

**Two forecast APIs.** The roster API returns the selected Sleeper roster's projections and Lock-In comparisons. The player-lookup API resolves an NBA player by name or ID and returns that player's projections and historical stats under the selected league's scoring, including players outside the roster. Both read the same model and scoring revision. Lookup can show a player's league ownership when the snapshot contains it.

## Supporting documents

- [Algorithm research and evaluation plan](algorithm-research.md) maps the AI lectures to the proposed model, documents the weekly simulator and incremental updates, and compares statistical and deep-learning challengers.
- [Tasks](tasks.md) prioritizes follow-up work using the research and the implemented model's validation results.
- [Legacy improvements and corrective items](next-model-improvements-legacy.md) preserves completed tasks, audit findings, and verification records.
- [Data acquisition and advanced statistics](data-acquisition.md) identifies fetch routes, historical backfills and which external metrics to test.
- [Research and model design](research-and-model.md)
- [Local JSON interface](local-json-interface.md)
- [Implementation and local API runbook](runbook.md)
- Workspace references include [league scoring](../../scoring.md), [historical profiles](../../historical-profiles.md), [prediction log](../../prediction-log.csv), and the [existing pipeline](../../fantasy-web/pipeline/README.md).
