# Stage 2 live-refresh rehearsal report (2026-12-28)

**Status: REHEARSAL / FIXTURE-ONLY. Isolated temporary DB only. No official capture-store publication. No outcome values were printed, persisted by this script, selected from, or used for grading.** The main database was opened only through a read-only SQLite backup and was not modified. The rehearsal used the production-equivalent `service.refresh` path with live metadata, received aggregate counts/hashes only, and discarded its temporary DB. No scheduled task was created.

## What was implemented

Script:

- `implementation/scripts/stage2_live_refresh_rehearsal_20261228.py` (SHA-256 `80b70c32b74898cac17dd3b9ef862f54316828c8bdd8c4600b84b88080d61d64`)

It:

1. Copies the main DB read-only to a temporary isolated DB.
2. Installs a **process-local** HTTP wrapper for the rehearsal only. It leaves production `sources` defaults untouched, logs every URL/retrieval time/byte count/SHA-256, and for NBA hosts tries the original/default request first and falls back to browser-like headers only after an HTTP 403. (In this environment the schedule/box-score/injury endpoints worked with default headers; forcing Chrome-like headers on the schedule produced 403. The fallback remains available for endpoints that need it.) Only metadata payloads (NBA schedule and Sleeper endpoints) are retained; outcome-bearing box-score/final/archive/injury bodies are not retained.
3. Runs `service.refresh(db, league, username, offline=False, ...)` on the isolated DB.
4. Verifies the refreshed DB at a post-refresh reference instant: schedule revision, origin snapshot, scoring weights/version, injury evidence and history counts. It reports only aggregate counts, date coverage and hashes.
5. Selects an upcoming bounded target window using the daily H24 cadence (earliest scheduled tipoff minus 24 hours per target date), enumerates origin-known cases with `FeatureDatasetBuilder`, builds 283-feature cases with zero outcome rows, and serves a tiny subset through the released comparator, direct fold-6 and forest fold-6 adapters with 320 draws.
6. Does not publish to any capture store.

## Production refresh path: failure and rehearsal workaround

Two full production-refresh attempts with normal archive import on isolated copies failed at the final-coverage stage:

- Attempt with the unmodified isolated copy: `FinalCoverageError: Conflicting verified coverage state for game 0022600001 at 2026-12-28T04:28:59.876330+00:00`.
- Attempt with derived final-coverage state cleared in the isolated copy first: same error at `2026-12-28T04:53:31.408281+00:00`.
- A `--clear-final-coverage-state` option exists in the script for that experiment, but it did not resolve the conflict because the refresh itself imports archive/final coverage state and then re-synchronizes schedule coverage at the same timestamp.

Successful rehearsal command used the explicit **rehearsal-only** archive-import workaround (`--skip-archive-import`, passing an empty archive directory to `service.refresh`). Live schedule/Sleeper/injury/catch-up-final sources still ran through the production refresh path; the existing main-DB history through 2026-12-15 was retained, and automatic catch-up finals from the live refresh were ingested. This is not a fix for production and does not change production defaults.

```bash
cd /home/aether/Documents/fantasy/fantasy-projections && \
PYTHONDONTWRITEBYTECODE=1 fantasy_projections/.venv/bin/python \
  implementation/scripts/stage2_live_refresh_rehearsal_20261228.py \
  --output-root data/eval/20261228/stage2-live-refresh-rehearsal \
  --skip-archive-import
```

**Remaining production blocker:** the normal production refresh with archive import still hits the `FinalCoverageError` conflict on an isolated copy. This needs reviewer/owner resolution before a full live refresh; the rehearsal workaround should not be treated as the production behavior.

## Live sources fetched during the successful refresh

All fetches in the successful run completed `ok` (19 log entries; 0 failures).

| Category | URL | Retrieved at (UTC) | Bytes | Raw SHA-256 |
| --- | --- | --- | ---: | --- |
| Sleeper user | `https://api.sleeper.app/v1/user/aetherxt` | `2026-12-28T05:55:39.146882+00:00` | 414 | `b6c5efe0ba6aba0e5800523e1ef29dffc61601f71f73c4f2ce067a3a9b172703` |
| Sleeper league | `https://api.sleeper.app/v1/league/1411448359499075584` | `2026-12-28T05:55:40.516845+00:00` | 1,967 | `fb43b08426f4efc3b24a0d1a2fc7ff2a2598eb2ba20a2fdc1ff1f877065be27e` |
| Sleeper rosters | `https://api.sleeper.app/v1/league/1411448359499075584/rosters` | `2026-12-28T05:55:42.255757+00:00` | 5,097 | `8d7f90e5ad3b1653bcacaf832d565a379bba44d2c081c26e3757683dd8c5b942` |
| Sleeper players | `https://api.sleeper.app/v1/players/nba` | `2026-12-28T05:55:57.758827+00:00` | 2,547,463 | `611fc08d46ad486f829bd9f9a0bf0106b969359d87b78b40f97b3e550bff6422` |
| NBA schedule | `https://cdn.nba.com/static/json/staticData/scheduleLeagueV2_1.json` | `2026-12-28T05:56:42.383496+00:00` | 7,790,803 | `a94f07055d7c36703a41dad85f33311e58655ced4990828f99f5c52231e2701a` |

Automatic production-refresh fetches also occurred:

- 12 NBA box-score-result payloads under `https://cdn.nba.com/static/json/liveData/boxscore/boxscore_<gameId>.json`, all `ok`, used automatically as model history; **no scores were read/printed/reported**. Exact URLs, times and hashes are in `source-fetch-log.json`.
- 1 NBA injury-report index page (`https://www.nba.com/players/injury-report`, `2026-12-28T05:58:31.384015+00:00`, 206,369 bytes, SHA-256 `34b34153d9912b7acc08aa2e683b8058de8683aa07b11c2b00d184dcf598ad63`) and 1 PDF (`https://ak-static.cms.nba.com/referee/injury/Injury-Report_2026-12-28_12_45AM.pdf`, `2026-12-28T05:58:31.937646+00:00`, 85,721 bytes, SHA-256 `724c74306c332f79922500f5babcf0373357d4eef5cfd6f6a5fe3379822b3b36`), all `ok`, ingested as an injury edition.
- No history archive parquet fetch occurred in the successful workaround run (`--skip-archive-import`).

## Refresh result and refreshed evidence

- **Refresh issued at:** `2026-12-28T05:55:37.183488+00:00`; elapsed **1,546.3 seconds** (~25.8 minutes).
- **Source status:** Sleeper `ok`, scoring `ok`, schedule `ok`, injuries `ok` (11 rows), archive `saved`, recent finals `partial`.
- **Schedule revision:** `sched-2026-0e33a8afb90ed274`, source `task5_schedule_revisions`, known from `2026-12-28T05:56:42.455206+00:00`. Matchup-week boundaries remain unverified (`boundaryRevisionId=null`).
- **Origin snapshot:** stored at `2026-12-28T05:55:37.183488+00:00`, roster `7`, **579 people**, scoring version `37f110a6426b573b`, scoring weights canonical SHA-256 `37f110a6426b573bd1e42b5d6234e085c25ab31bffbf1e705c93c9050830ec10`.
- **Injury evidence:** 1 NBA injury-report edition, 11 player-status rows, date coverage `2026-12-28`; Sleeper injury snapshot count 0. The Sleeper primary injury observation was `unavailable_observed_after_cutoff`; the NBA secondary report supplied the 11 rows.
- **History counts after refresh:** appearances 42,968 (dates `2025-10-21..2026-12-27`), appearance revisions 70,010, team games 3,224, stale role events 0, form states 1,158, snapshots 11, schedule revisions 1.
- **History ingestion:** the main DB copy had 42,546 appearance rows through 2026-12-15. The rehearsal workaround retained that history and the automatic live catch-up finals added **422 appearance rows through 2026-12-27**. History after 2026-12-27 was not in this refreshed DB. No outcome values were inspected or reported.
- **Source failure/coverage limitations:** recent-finals status was `partial` (pending backlog remains); fixture/archive import was skipped as described; injury primary Sleeper observation was after the refresh cutoff; matchup boundaries are provisional.

## Enumerated cases and serving subset

- **Target window:** `2026-12-29..2026-12-30`, using daily H24 origins:
  - target `2026-12-29` → origin `2026-12-29T00:00:00+00:00`, 407 certified cases;
  - target `2026-12-30` → origin `2026-12-30T00:00:00+00:00`, 273 certified cases.
- **Case bundle:** 680 certified origin-known cases, 607 distinct players, 15 games, 2 origins, 0 excluded non-forecast-opportunity cases; all origins authoritative. Feature matrix is `(680, 283)`; every case has `targetIdentificationSource=origin_known_player_game_universe`, `forecastOpportunity=true`, and **0 outcome rows** are present. Coverage: 639 usable, 41 fallback.
- **Bounded serving subset:** 4 cases (2 per target) selected from certified usable-coverage cases by lexicographic caseId; no outcomes used. Game IDs: `0022600464`, `0022600465`, `0022600475`, `0022600474`.
- **Serving result:** all three arms invoked with 320 draws; no serving errors. Direct and forest returned `usable` for all 4; released comparator returned `fallback` with reason `DISCIPLINE_PARTIALLY_VERIFIED` for all 4 and still produced draws. Direct production-path verification matched in all 4 (`scoreDrawsMaxAbsDiff=0.0`, `boxLinesMaxAbsDiff=0.0`, all comparison checks true).
- **Capture-store publication:** none (`publishedToCaptureStore=false`). Predictions are retained only under `serving/` for the rehearsal. No performance claim is made.

## Outputs and hashes

- Output root: `data/eval/20261228/stage2-live-refresh-rehearsal`
- Run summary: `run-summary.json` SHA-256 `1eb46c43723979bf79e617d6616c905553626eaec252e46c12a0feefea71c47f`
- Output SHA256SUMS: SHA-256 `dfb4df630342e4b57c69c377273f5cc87f615358903b3da6fccb1cb4c6ab7e7b`
- Source fetch log: `source-fetch-log.json` SHA-256 `6de7b1b848b297a8b3da6fa2aaa181917d63211943620297564713f9ccc00d35`; canonical entries hash in run summary `ae4ba9d0708950c840f78b319818b7de0af868bfb60bba5b5856ce60e544e16d`
- Bundle manifest: `bundle/manifest.json` SHA-256 `66c6200f8b04cd93ec3a0d30a79e4b84ba95f2b7f069272c2ea672a303ee291d`
- Bundle record: `bundle/source-adapter-bundle.json` SHA-256 `4bd9578d3a5fc7ca4564b82555e6f87231c6de61b14c4d384116a7a7db5be008`
- Bundle tree SHA-256: `043b734f11e7ad086340771cd2952d68c535ae1669b4c3754ff7a87331ac132d`
- Serving summary: `serving/serving-summary.json` SHA-256 `63316adf84c8243f87c001750e11bc8a63c128ff708e3e23f5f10717ec17fd25`
- Serving draws: `serving/score-draws.npz` SHA-256 `dce09afaeca584b6bdf787f7cf43615c35ad592b585dddc82a68ffeb6eebed54`
- Temporary refreshed DB SHA-256: `2ccd2a99842343d1a7c713ec43d516dd72074fa7d902ad40facf7f177512c494` (not retained)
- Main DB source SHA-256: `3b8ae1819d50515bc90b14da9da36d4eda9c64871c50eab850010fc5bb916693` (unchanged)
- Metadata payloads saved under `sources/` of the output root; their saved-file SHA-256 values are in `run-summary.json` and `SHA256SUMS`.

## Remaining blockers

1. **Production refresh conflict:** normal archive-importing refresh on an isolated main-DB copy still fails with `FinalCoverageError: Conflicting verified coverage state ...` at the same availability timestamp. The successful rehearsal had to skip archive import in the isolated copy. This must be resolved (or explicitly approved as a production workaround) before a full live refresh.
2. **Recent-finals partial:** final coverage remains partial after the bounded catch-up; history through Dec27 is present, but the production backlog is not fully settled.
3. **Injury primary:** Sleeper primary injury snapshot was observed after the model cutoff and was unavailable; the NBA PDF supplied the injury edition. A real H24 capture needs the primary/secondary observation timing and cutoff alignment verified.
4. **Schedule/metadata timing:** schedule fetch happened after the model cutoff and was stored with a later `knownFrom`. The rehearsal verified evidence at a post-refresh reference instant and used H24 origins later that day; live capture must enforce the exact H24 ±30 minute publication window.
5. **Month boundaries / weekly reporting:** matchup-week boundaries remain unverified; NBA schedule week assignments are provisional.
6. **No official publication or scheduler:** not started. Capacity/retention/restore, final freeze/commit and reviewer approval remain required before official capture.
7. **No outcome grading:** no outcome values were printed, persisted by this script, selected from or used for grading; the automatic production refresh fetched 12 regular-season box-score result payloads solely as model history and this script reported only aggregate counts/hashes. Future target outcomes remain pending.

The script supports `--reuse-db`, `--clear-final-coverage-state` and `--skip-archive-import` for isolated rehearsals. None of these options changes production defaults or the main database.
