# Source coverage audit (2026-12-28)

Read-only audit. Protected-window outcome values were not inspected; box-score
endpoints were checked for HTTP availability metadata only.

- Generated: `2026-12-27T16:50:43+00:00`
- Main DB: `/home/aether/Documents/fantasy/fantasy-projections/data/player-projections.sqlite3`; 42,546 appearances; 70,010 appearance revisions; 10 saved snapshots.
- Current-feature interface: NBA CDN schedule/scoreboard/box-score endpoints are
  reachable with browser-like headers. Plain default requests returned 403;
  `stats.nba.com` timed out.
- Schedule: 1298 games, 2026-10-03..2027-04-11,
  retrieved 2026-12-27T16:50:21+00:00, Last-Modified
  `Sun, 27 Dec 2026 16:40:51 GMT`, SHA-256 `f7e6f220425b3ac810f906b6cd03767f3d39a6cbff29e8121612ce167933d752`.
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
- Elapsed protected-window box scores 2026-12-16..2026-12-26:
  83/83 endpoints returned
  HTTP 200 metadata; no outcome values read, parsed or stored.
- Local public-source snapshots: 41 historical-cache files (2026-10-29..2026-12-15),
  22 Sleeper files (2026-10-29..2026-11-19), 48 source notes (2026-10-26..2026-11-13).
- Existing public archive adapter: `basketball-data.billmill.org` returned HTTP 200
  for player-game-log and game-event Parquet files for seasons 2025, 2026 and
  2027; its files are current downloads, not dated origin-time vintages.
- Verdict: no local or public source supplies authoritative origin-known history
  for folds 1-4 or the full development period. Proceed to prospective setup.

Full metadata: `source-coverage-20261228.json`.
