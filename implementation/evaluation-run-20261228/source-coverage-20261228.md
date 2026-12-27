# Source coverage audit (2026-12-28)

Read-only audit. Score fields were not extracted from live scoreboard payloads
and no protected outcome values were used for grading or selection. Box-score
endpoints were requested for HTTP metadata only; response bodies were not read
and HTTP 200 does not establish finality.

- Generated: `2026-12-27T19:15:54+00:00`
- Main DB: `/home/aether/Documents/fantasy/fantasy-projections/data/player-projections.sqlite3`; 42,546 appearances; 70,010 appearance revisions; 10 saved snapshots.
- Current-feature interface: NBA CDN schedule/scoreboard/box-score endpoints are
  reachable with browser-like headers. Plain default requests returned 403;
  `stats.nba.com` timed out.
- Schedule: 1298 games, 2026-10-03..2027-04-11,
  retrieved 2026-12-27T19:15:32+00:00, Last-Modified
  `Sun, 27 Dec 2026 19:06:12 GMT`, SHA-256 `010a6dc122a1b88f06ce8e72a07b1c0072f015e030371c30428a51902990d0d6`.
- Original confirmation window 2026-12-16..2027-01-31:
  359 scheduled games /
  46 dates /
  7 NBA weeks.
- Remaining confirmation 2026-12-28..2027-01-31:
  264 games /
  5 weeks.
- Original holdout 2027-02-01..2027-03-31:
  401 games /
  9 weeks.
- Elapsed protected-window box-score endpoint availability 2026-12-16..2026-12-26:
  83/83 endpoints returned
  HTTP 200 metadata; no response bodies read and finality not inferred.
- Local public-source snapshots: 41 historical-cache files (2026-10-29..2026-12-15),
  22 Sleeper files (2026-10-29..2026-11-19), 48 source notes (2026-10-26..2026-11-13).
- Existing public archive adapter: `basketball-data.billmill.org` returned HTTP 200
  for player-game-log and game-event Parquet files for seasons 2025, 2026 and
  2027; its files are current downloads, not dated origin-time vintages.
- Verdict: no source checked in this audit supplies authoritative origin-known
  history for folds 1-4 or the full development period. Broader public web
  archives were not exhaustively searched. Proceed to prospective setup.

Full metadata: `source-coverage-20261228.json`. Game-level metadata:
`nba-schedule-games-20261228.json.gz` and
`nba-elapsed-boxscore-availability-20261228.json` (metadata only; no
score/outcome values).
