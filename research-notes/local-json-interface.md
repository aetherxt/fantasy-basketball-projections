# Local JSON Interface

Proposed name **Player Projections**. Add separate roster and player-lookup JSON APIs to the shared pipeline behind the existing Next.js dashboard and optional loopback Node server. Run input refresh, fitting and forecast publication in a local job. The existing TypeScript pipeline already shares its CLI and HTTP adapter and uses SQLite for history. A Python forecasting job can publish versioned local snapshot files or SQLite rows. Both APIs serve the same published result for a player, league, game and forecast revision.

The implemented service is the Python API on port 8791. Run the commands below from `fantasy-projections/`. [Local runbook](../README.md)

| Caller | Call |
| --- | --- |
| Account setup | Enter a Sleeper username in the dashboard or run `python3 -m fantasy_projections leagues --username USER --season YEAR` in Codex. Return available NBA leagues and their stable IDs. Save the selected league locally and resolve its roster for the Sleeper user. |
| Explicit refresh | Dashboard Reload or `python3 -m fantasy_projections refresh --username USER --league ID` runs the local catch-up job. Fetch roster and scoring settings from the selected league before publishing. Ordinary forecast reads return the saved revision. |
| Roster API | `GET /api/v1/leagues/{leagueId}/rosters/{rosterId}/projections?from=YYYY-MM-DD&to=YYYY-MM-DD&asOf=...` returns the roster forecast window, eligibility details and any available score comparisons. |
| Player-lookup API | `GET /api/v1/leagues/{leagueId}/players/search?q=NAME` returns matching NBA players. `GET /api/v1/leagues/{leagueId}/players/{nbaPlayerId}/projections?from=YYYY-MM-DD&to=YYYY-MM-DD&asOf=...` returns the chosen player's projections with the selected league's scoring. Treat ambiguous names as a choice of player IDs. |
| Existing dashboard | `GET /api/v1/leagues/{leagueId}/players/{nbaPlayerId}/history?lastN=10&window=appearances`. Use `window=teamGames` for participation and a `weeklyHighs` section for completed weeks. |
| Local Codex | Use `python3 -m fantasy_projections projections --league ID --roster ID` and `python3 -m fantasy_projections player-lookup --league ID --name NAME`. The CLI also supports `player-history`. Commands emit published JSON on stdout even when the dashboard is closed. |
| LLM tool adapter | A local function tool or MCP adapter may expose `get_roster_projections`, `lookup_player_projections`, and `get_player_history` with the same typed inputs and JSON outputs. Codex can use the Python CLI directly. |

With no date overrides, return upcoming games for the remainder of the current Sleeper matchup week and the full next week. Group them by league week ID. A current read returns the latest forecast per player and game from the published revision. Historical reads use the original issue time and preserve the matching forecast. Each changed forecast can include a `supersedesForecastId` so clients can show what moved since the prior refresh. Final games carry a result status and can link to the last pre-tip forecast.

The optional Lock-In comparison takes a player, Sleeper week, and either a verified score reference or an entered comparison score. Return the score and its source, any known deadline, the selected eligible games, `pBeatsScoreIfPlays` per game and `pBeatsScoreIfPlaysSelectedGames` for at least one beat assuming those games are played. Return the assumed game IDs and flag unverifiable eligibility. Use null with a reason when comparison inputs or coverage are insufficient.

The roster response carries roster and slot context. Player lookup carries the matched NBA identity and any league ownership known at that revision. Availability for pickups requires an explicit league claim or waiver status. If a player has no schedule or forecast in the saved snapshot, return their identity with an explicit coverage status. Both APIs treat fetch and model publication as part of a requested refresh.

Use OpenAPI and JSON Schema for HTTP responses, and reuse the schemas for LLM tool input and output. Put schema version, model version, scoring version, forecast ID, forecast issue time, data cutoff and source freshness in the response. Use numeric 0–1 probabilities, nullable values with reason codes, and stable string IDs. Give `asOf` a strict meaning. Select only a snapshot published by the requested instant and return an explicit absence if none exists. Mark stale or partial results and provide a bounded summary by default. Return the consolidated full-game projection with optional stat distributions and scenarios. The `weeklyHighs` response includes the eligibility rule, median with tentative weeks included, comparison median for weeks with two or more qualifying games, and sample counts. Use null if a sample is empty. [OpenAPI 3.1](https://spec.openapis.org/oas/v3.1.1.html) · [JSON Schema 2020-12](https://json-schema.org/draft/2020-12) · [MCP structured tool results](https://modelcontextprotocol.io/specification/2025-11-25/server/tools)

The sample uses illustrative values. The availability object carries the latest official status and its source timestamp. The first release uses that status directly. A standalone `pPlays` estimate requires a later model.

For verified Doubtful or Out, return `forecastBasis: "official_status_zero"`, projected FPTS quantiles all equal to 0, and the matching status reason. Return 0 beat probability and omit this projected non-appearance from the eligible weekly game set, including when the available score is negative. That zero is a forecast, and actual results still come from the final box score. For other statuses, use `forecastBasis: "assumes_playing"`. Unknown status remains visible without forcing a zero. Store game-scoped source and publication time.

```json
{
  "schemaVersion": 1,
  "modelVersion": "1.0.0",
  "scoringVersion": "sleeper-custom-v1",
  "forecastId": "example-player-game-v1",
  "issuedAt": "2026-12-16T18:00:00Z",
  "dataThrough": "2026-12-16T17:45:00Z",
  "state": "complete",
  "playerId": "1630581",
  "gameId": "example-game",
  "availability": {
    "statusSource": "NBA_INJURY_REPORT",
    "status": "questionable",
    "statusPublishedAt": "2026-12-16T17:45:00Z"
  },
  "forecastBasis": "assumes_playing",
  "projectedFpts": { "p25": 17.8, "p50": 23.2, "p75": 29.4 },
  "minutesIfPlays": { "p25": 26, "p50": 31, "p75": 34 },
  "pFptsAtLeast22IfPlays": 0.56,
  "reasonCodes": ["STARTER_IF_ACTIVE"]
}
```

[Planning brief](../plan/plan.md) · [Research and model design](research-and-model.md) · [Existing pipeline](../../fantasy-web/pipeline/README.md)
