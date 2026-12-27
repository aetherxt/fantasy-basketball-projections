# A11b — Advanced and report-edition source coverage

- **Generated (UTC):** `2026-12-21T10:09:49Z` (`20261221-100949`)
- **Assignment:** corrective goal **A11b** in [`plan/corrective-audit/data-readiness-and-part-i-replay.md`](../../../../plan/corrective-audit/data-readiness-and-part-i-replay.md); coordinates provenance with A13b ([`durable-source-revisions.md`](../../../../plan/corrective-audit/durable-source-revisions.md)) and A14b ([`refresh-and-final-completeness.md`](../../../../plan/corrective-audit/refresh-and-final-completeness.md))
- **Track (only writable area):** `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-a11b-20261221-022627`
- **Baseline (read-only):** `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-20261221-022627`
- **Pinned Python:** `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python`
- **Coverage manifest / handoff:** `implementation/goal-corrective-a11b-advanced-report-coverage-20261221-100949.json` (SHA-256 `5ee00f065ab54fe1785bc65038cb0a32fec4800158d8754b6c06de19d419e820`, 254,387 bytes; embeds per-file hashes/counts for all scanned evidence)
- **Unified patch against baseline:** `implementation/goal-corrective-a11b-patch-20261221-100949.diff`
- **Status:** implementation, real-evidence import, report-edition coverage payload, secondary daily-totals inventory, synthetic offline tests, restored-temp-DB entry-point regression, coverage manifest, report and patch complete in the isolated track. No merge, activation, default forecast/odds change, refresh, or pruning behavior change was performed.

## 1. Outcome summary

- **Real PBP Stats player game-log cache evidence was found, verified and imported** under a **separate explanatory-only feature version**:
  - Six locally present cache roots (one canonical + five research copies) contain **186 files / 4,337,495 bytes / 12,572 rows**, covering **139 distinct players / 1,537 games / 2025-10-21..2026-12-13** and observed on disk **2026-10-29T04:29:30Z..2026-12-15T05:42:21Z**.
  - All **186/186** filenames match `sha256(sourceUrl).hexdigest() + ".json.gz"` against the 579-name player map; **0** URL mismatches, **0** provider name mismatches, **0** empty files, **0** rejected rows. There are **173 unique content SHA-256 values** (13 duplicate files) and 38 filename stems shared across roots (same player refetched later).
  - Import produces **9,530 unique matched `(game, player)` pairs = 27.16%** of the **35,084** local played appearances, plus **11 conflicting-pair second revisions = 9,541 stored revisions**. Canonical-only coverage is **41 files / 2,999 pairs / 8.55%**; research roots add 6,531 pairs. Duplicate identical observations collapse: 7,021 single-observation pairs, 2,498 identical-duplicate multi-observation pairs (3,031 duplicate observations collapsed), 11 conflicting pairs (all player `203952`, 2025-12-05..2026-04-01, differing possession/usage/rating fields).
  - Stored in existing `player_advanced_features` under `feature_version="advanced-pbpstats-cache-1"`, provider `pbp_stats_cache`, source `api.pbpstats.com/get-game-logs/nba+cache`, `explanatoryOnly=true`, `affectsDefaultForecast=false`; **default version `advanced-box-pbp-1` rows = 0 and readers/flows unchanged**.
- **One official pregame report edition was found and stored as compact coverage metadata** (`nba-injury-report-772ec8c430f773a1`): issued **2026-11-16 02:15 ET / 07:15Z**, locally observed **2026-11-16T08:37:13Z** (later file mtime); layout matches saved text (209 lines / 12,855 chars); **57 status rows = 47 matched + 10 unmatched + 0 ambiguous**, **13 games** across report dates 2026-11-16 and 2026-11-17, **11 submitted + 15 NOT YET SUBMITTED team slots**, 0 missing/conflicting/unreported, all 13 games pregame at both issue and observation, **0 anomalies**. Cross-check against unchanged `sources.parse_report(..., include_coverage=True)` matches (`existingSubmittedPairCount=11`, `existingMatchedReportCount=47`).
- **Daily totals cache is real but inventoried only, not imported:** 63 files (2 empty) / 9,766 rows, all 9,766 map to local played appearances (0 unmapped, 9,766 team matches / 0 mismatches). It overlaps 3,052 imported game-log pairs and would add 6,714 new pairs (union 16,244 = **46.30%**), but lacks per-file URL-hash binding and MM:SS minutes, so it is kept as secondary evidence under a future distinct adapter/version.
- **Explicit gaps preserved:** no team-level PBP Stats cache/team advanced rows, no true team-game opportunity inputs, no raw PBP parquet feeds, no NBA Stats tracking fields (`touches`, passes, potential assists, rebound chances, contested rebounds, closest defender, tracking shot quality), and no historical report-edition series (**1 of 162 schedule dates has an edition; 161 missing**).

## 2. Real source investigation and reproducible read-only evidence

All shared evidence below was read from the read-only parent `/home/aether/Documents/fantasy/`; no shared data/research/fantasy-web/baseline files were written.

### 2.1 Verified PBP Stats cache roots (all 6 searched and imported)

| Root label | Role | Path | Files | Rows | Dates (min..max) | File mtime/observedAt range (UTC) | URL-hash verified |
| --- | --- | --- | ---: | ---: | --- | --- | ---: |
| `canonical_data` | canonical | `/home/aether/Documents/fantasy/data/historical-cache` | 41 | 2,999 | 2025-10-21..2026-12-13 | 2026-10-29T04:29:30..2026-12-15T05:42:21 | 41/41 |
| `free_agents` | research | `/home/aether/Documents/fantasy/research/free-agents-2026-11-12/data/historical-cache` | 30 | 2,180 | 2025-10-21..2026-11-10 | 2026-11-12T05:47:13..2026-11-12T05:49:47 | 30/30 |
| `weekly_peaks` | research | `/home/aether/Documents/fantasy/research/all-roster-weekly-peaks-2026-11-12/source-attempts/historical-cache` | 95 | 6,260 | 2025-10-21..2026-11-10 | 2026-10-31T03:26:30..2026-11-12T08:46:50 | 95/95 |
| `week04_1111` | research | `/home/aether/Documents/fantasy/research/doobydubbydu-week04-2026-11-11/data/historical-cache` | 10 | 607 | 2025-10-21..2025-11-09 | 2026-11-11T09:42:29..2026-11-11T09:42:51 | 10/10 |
| `week04_1113` | research | `/home/aether/Documents/fantasy/research/doobydubbydu-week04-2026-11-13/data/historical-cache` | 8 | 458 | 2025-10-21..2025-11-09 | 2026-11-05T06:03:56..2026-11-12T05:48:45 | 8/8 |
| `braun` | research | `/home/aether/Documents/fantasy/research/braun-mara-2026-11-16/data/historical-cache` | 2 | 68 | 2025-10-23..2026-11-14 | 2026-11-16T07:59:26..2026-11-16T07:59:28 | 2/2 |
| **Total** | | | **186** | **12,572** | **2025-10-21..2026-12-13** | **2026-10-29T04:29:30..2026-12-15T05:42:21** | **186/186** |

- Cache filename rule: `sha256(https://api.pbpstats.com/get-game-logs/nba?Season=2025-26%2C2026-27&SeasonType=Regular+Season&EntityType=Player&EntityId=<pid>) + ".json.gz"`; player ID resolved via the 579-name directory (`sources.player_directory()`, shared `fantasy-web/pipeline/src/nba-player-names.ts`). 33 files include provider `fallback_source_urls` lineage in the payload; row identity is still bound to the verified filename/URL hash.
- Local played appearance matching uses `appearances` (42,546 rows) with positive minutes and status `played` (35,084 pairs); every imported row's `002` 10-digit GameId, Date, Team, Opponent, Minutes (`MM:SS` > 0) and provider `Name` are validated against the filename-bound player and local appearance. Other local statuses present: `played`, `dnd`, `dnp`, `nwt`, `inactive`.
- Full per-file listing (filename, SHA-256, bytes, row count, player, observedAt/microsecond `sourceFileMtime`, date range, URL/name verification) is in the coverage manifest under `pbpStatsCache.inventory.roots[*].files`.

### 2.2 Official report edition and other local evidence

| Evidence | Path | SHA-256 / size | Observed mtime (UTC) | Findings |
| --- | --- | --- | --- | --- |
| Official injury report PDF | `/home/aether/Documents/fantasy/research/week5-lineup-2026-11-16/injury-report-2026-11-16-0215ET.pdf` | `f32a598536e830d19dbc79ea40ab45ac147f3e335c93005e826e6497ed94b5e2` / 93,221 bytes | 2026-11-16T08:37:06.557765Z | Title Injury Report 11/16/2026 2:15 AM ET; extracted layout equals saved text. |
| Saved report text | `/home/aether/Documents/fantasy/research/week5-lineup-2026-11-16/injury-report.txt` | `2246e67b7091d8b775d8619db5bdaf9d1e4960a151b876fe2686e44f0624889a` / 12,855 bytes | 2026-11-16T08:37:13.246668Z | 209 layout lines / 12,855 chars; hash equals PDF layout SHA-256. |
| Daily totals audit evidence | `/home/aether/Documents/fantasy/research/all-roster-weekly-peaks-2026-11-12/source-attempts/daily-totals` (+ `fetch_daily.py`, `daily-manifest.json`) | manifest/script hashes in coverage manifest | 2026-11-12T08:48:26..08:53:23 | 63 files, 63 unique hashes, 2 empty, 9,766 rows, 2025-10-21..2026-11-08; 9,733 numeric rounded `Minutes`, 0 string MM:SS; `daily-manifest.json` records 196 requested / 63 successful / 133 errors but not per-file successful URLs/hashes. |
| Local scan for parquet/raw PBP/tracking | `/home/aether/Documents/fantasy/data`, `/home/aether/Documents/fantasy/research` | — | — | 0 `.parquet` files; 6 `historical-cache` dirs; 1 daily-totals dir; only the 2 report files above; no team advanced cache; `game_events` table absent in baseline DB. |

Read-only probes used to establish the evidence (same commands recorded in the manifest):

```sh
ls -d /home/aether/Documents/fantasy/data/historical-cache \
  /home/aether/Documents/fantasy/research/*/data/historical-cache \
  /home/aether/Documents/fantasy/research/all-roster-weekly-peaks-2026-11-12/source-attempts/historical-cache
find /home/aether/Documents/fantasy/data /home/aether/Documents/fantasy/research -name '*.parquet' -o -iname '*injury*report*' -o -name 'daily-manifest.json'
sha256sum /home/aether/Documents/fantasy/research/week5-lineup-2026-11-16/injury-report-2026-11-16-0215ET.pdf \
  /home/aether/Documents/fantasy/research/week5-lineup-2026-11-16/injury-report.txt
pdftotext -layout /home/aether/Documents/fantasy/research/week5-lineup-2026-11-16/injury-report-2026-11-16-0215ET.pdf - | cmp - /home/aether/Documents/fantasy/research/week5-lineup-2026-11-16/injury-report.txt
```

## 3. Implementation changes (track copy only)

| File | Changes |
| --- | --- |
| `fantasy_projections/source_coverage.py` (new, 2,690 lines) | Additive module owning: cache inventory/URL-hash binding/identity validation/mapping/conflict-revision planning and import; report-edition coverage-aware parser, `sources.parse_report` cross-check, payload build/pack/store; daily-totals secondary inventory; local evidence scan; DB coverage stats; manifest builder/store; CLI `probe`, `import-cache`, `import-report`, `manifest`, `all`; JSON output helper. |
| `fantasy_projections/advanced_stats.py` (minimal edits) | Added `--version` option to existing `lookup` and `team-rolling` CLI actions (defaults unchanged); rolling outputs derive `provider`/`source` from stored records when present (falling back to existing `PROVIDER`/`SOURCE` constants), so PBP-version lookups report `pbp_stats_cache`/PBP source while default/team fallback remains truthful to its box-score source. No schema, default version, forecast, odds, refresh or pruning changes. |
| `fantasy_projections/test_source_coverage.py` (new, 1,304 lines) | 14 synthetic offline unit/integration tests (URL binding/unverified handling; mapping/sparse zeros/percent recompute/provider raw values; zero-FGA/missing fields; identity rejects; duplicate dedupe/canonical tie-break; conflicting revisions as-of/`observed_before`; same-second conflict fail-closed; lookup CLI/version consumption/prune opt-in; report parse/submission/pregame/cross-check; report anomalies/observation-before-issue/after-tipoff; manifest gaps/stored edition; daily totals inventory-only/mapping; local scan/CLI round trip; manifest `--no-store`). |
| `fantasy_projections/sources.py` | **Intentionally unchanged** (A14b owns `parse_report` and latest-injury flow). |

**No schema migration, no new tables, no default feature-version writes, no refresh or pruning behavior change.** Optional evidence is isolated by feature version and metadata keys.

### 3.1 PBP Stats cache adapter, mapping, revisions and provenance

- Feature version `advanced-pbpstats-cache-1`; provider `pbp_stats_cache`; source `api.pbpstats.com/get-game-logs/nba+cache`; table `player_advanced_features`.
- **Observation/availability semantics:** `observedAt = availableFrom = verified cache file mtime UTC` truncated to seconds; raw microsecond value kept in `sourceFileMtime` (and `sourceFileMtimeEpoch`). Never backdated to game date or a next-day proxy; `availabilityBasis="observed_cache_file_mtime"`.
- **Revisions:** identical row content across files is deduplicated to the earliest verified mtime (canonical-root then root-index then filename tie-break; `observationCountForRevision`, `cacheRoot`, `cacheRootRole`, `cacheObservationCounts`). Distinct content for the same `(game, player)` is stored as a separate revision at its distinct verified mtime with `revisionIndex`, `revisionsForGamePlayer`, `supersedesAvailableFrom`, `providerRowFingerprint`, and `sourceRevision` = `pbpstats-game-log-cache-sha256:<file sha256>`. Different fingerprints sharing one truncated availability second fail closed with `SourceCoverageError`. `--observed-before` restricts imports to files modified at/before an ISO cutoff for as-of snapshot testing. URL-hash mismatch fails closed unless explicit `--allow-unverified-url` (skips and reports).
- **Mapping:** canonical counts from sparse provider counts (absent/None for listed counting fields means observed zero and the absent keys are recorded per row in `sparseZeroProviderFields`); `FG2A+FG3A -> fga/pbpFga`, `FG2M+FG3M -> fgm/pbpFgm`, `FG3A -> fg3a/threePa`, `FTA -> fta/pbpFta`, `FtPoints -> ftm`, `OffRebounds/DefRebounds -> oreb/dreb/reb=oreb+dreb`, `Assists/Steals/Blocks/Turnovers/Fouls -> ast/stl/blk/tov/pf`, `AtRimFGA/ShortMidRangeFGA/LongMidRangeFGA -> rimFga/shortMidFga/longMidFga`, `OffPoss/DefPoss/TotalPoss -> onCourtOffPoss/onCourtDefPoss/onCourtTotalPoss` (never treated as team/box possessions), `OnOffRtg/OnDefRtg -> offRtg/defRtg`, `netRtg=offRtg-defRtg` only when both exist, `Usage -> usgPct` (already percent), `PlusMinus -> plusMinus`, canonical `efgPct`/`tsPct` recomputed from canonical counts while raw provider fractions stay under `providerValues`. All raw provider row fields except identity fields are retained verbatim under `providerValues` (including `ShotQualityAvg`, `PtsAssisted2s/3s`, `Avg2pt/3ptShotDistance`, `SecondChance*`, `Penalty*` — never promoted to canonical tracking/assisted-FGM fields). `providerAvailability` flags cache vs unavailable tracking/shot-detail/team-box/assisted-FGM/conceded-shot sources; canonical unavailable fields are listed in `unavailableFields`/`missingFields` (`imputedFields` empty).
- **Identity validation per row:** 10-digit `002` GameId, URL-hash filename binding, provider `Name` match to filename-bound player, local played appearance `(game, player)` exists and `status=="played"`, Date/Team/Opponent match local appearance, Minutes `MM:SS` > 0, `fga=pbpFga`, `fgm=pbpFgm`, `fg3a/fg3m` consistency, `reb=oreb+dreb`, `fta/pbpFta`, `ftm=FtPoints`, internal zone sums/ratios verifiable. Rejected rows/reasons are recorded in evidence (`rejectedRows=0`, `rejectedIssueCount=0`, `rejectedReasons={}` on real data).
- **Metadata/storage:** definitions at `inputs` key `advanced_features:advanced-pbpstats-cache-1:definitions`; source/import evidence at `advanced_features:advanced-pbpstats-cache-1:sources` (stored compactly via existing `adv.store_feature_metadata`). Feature rows use existing compact `ADV1` body packing.

### 3.2 Report-edition coverage adapter (A14b handoff contract)

- `sources.parse_report` is unchanged. `source_coverage.py` extracts PDF layout with `pdftotext -layout`, verifies SHA-256 equals saved text, parses edition header/date/time, team submission rows (`NOT YET SUBMITTED`), game/team slots, player status rows against the local player directory, and cross-checks its result against `sources.parse_report(..., include_coverage=True)` (baseline 3-tuple shape preserved).
- Stored under existing `inputs` table with key **`source_coverage:a11b:report_edition:nba-injury-report-772ec8c430f773a1`** (own gzip `_pack`, 5,650 compressed bytes; full payload keys: schemaVersion, parserVersion, editionId, issued, issuedUtc, reportDate, reportDates, observedAt, observedAtSource, observedAtEpoch, observedAfterPublishedIssue, sourceFiles (incl. PDF layout SHA-256/match/line/char counts), games, byDate, submittedPairs, notYetSubmittedPairs, missingPairs, conflictPairs, unreportedScheduleGames, playerReportCounts, matchedReports (47), playerReports (57), matchedPlayerIds (47), unmatchedStatusRows (10), unmatchedNotYetSubmittedLines, parserCrossCheck, pregameAllGames, pregameGames (13), anomalies, gaps).
- Schema `report-edition-a11b-1`, parser `source-coverage-report-edition-1`. Statuses distinguish `submitted`, `not_yet_submitted`, `missing`, `conflict`; unreported schedule games listed; pregame flags evaluated at both published issue and local observation; no clearing is inferred from absence and no later edition is applied to an earlier origin.
- Real edition facts: issued `2026-11-16T02:15:00-05:00` / `2026-11-16T07:15:00+00:00`, observed `2026-11-16T08:37:13+00:00` (`observedAfterPublishedIssue=true`), 13 games (8 on 2026-11-16: 11 submitted / 5 not-yet; 5 on 2026-11-17: 10 not-yet), 47 matched reports, 10 unmatched status rows (reserve/two-way/non-roster names, listed in payload), 0 missing/conflict/unreported, 0 anomalies, `pregameAllGames=true`.

### 3.3 Daily totals (secondary, inventory only) and manifest/CLI

- Daily totals endpoint `https://api.pbpstats.com/get-totals/nba` inventory is included in the manifest with full per-file hashes and mapping diagnostics but **not imported**. Reasons recorded: weak filename-to-URL binding, rounded numeric minutes, sparse fetch dates, mixing provider schema/vintage requires a distinct future source/version.
- Manifest (`schemaVersion="source-coverage-a11b-1"`) sections: `assignment`, `status`, `generatedAt`, `workspaceRoot`, `searchedPaths`, `pbpStatsCache` (inventory summary/roots/files, endpoint/URL template/filename rule, databaseMatching diagnostics, conflicts with differing fields/files), `adapters` (definitions/field mapping/sparse zero rule/report edition notes), `dailyTotalsSecondary`, `reportEditions` (searchedReports, pdf/text hashes, localEdition, storedEditions compact summary, historicalSeries/missingHistoricalEditions), `otherLocalEvidence`, `evidenceGaps`, `provenanceContract`, `database` (per-table counts, inputsKeys, advanced rows by version), `imported`, `commands`, `tests`.
- Manifest stored at `source_coverage:a11b:manifest:latest`; CLI supports `--no-store` and `--no-file-lists` (default includes file lists as in the delivered manifest).

## 4. Tests, restored-DB verification and entry-point regression

Environment: `OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2`, pinned venv Python, run from track root.

### 4.1 Test results

- `python -m py_compile fantasy_projections/source_coverage.py fantasy_projections/advanced_stats.py fantasy_projections/test_source_coverage.py fantasy_projections/sources.py` — **passed**.
- Targeted: `python -m unittest fantasy_projections.test_source_coverage fantasy_projections.test_advanced_stats` — **28 tests, OK** (14 new + 14 existing).
- Full suite (all 18 `test_*.py` modules in track, including `test_ml_*`, `test_form*`, `test_projections`, `test_replay_origin`, `test_thresholds`, `test_lead_calibration`): **481 tests ran; 1 failure + 1 error**, both pre-existing and unrelated to A11b (same two failures recorded in the A11a baseline reproduction): `test_ml_components_real.RealComponentsIntegrationTests.setUpClass` (missing copied Part II fitted artifacts under `implementation/artifacts/part2/...`) and `test_form_replay.ReplayRunnerTest.test_run_replay_short_circuits_unavailable_holdout_without_fitting` (`predeclaration.sha256Matches` false). Remaining 479 passed; no A11b test or advanced/import/lookup test failed.

### 4.2 Restored temp DB import (baseline copy only)

- Copied baseline DB to `/tmp/opencode/a11b-work/working.sqlite3` (copy of `data/player-projections.sqlite3`, SHA-256 `28b9d07a1a2c5fe6a1c858c5ba2374b116fd650cbea5a48286b108bc3926a1c7`, 77,225,984 bytes) and `chmod u+w` on the copy only.
- `python -m fantasy_projections.source_coverage all --db /tmp/opencode/a11b-work/working.sqlite3 --output /tmp/opencode/a11b-work/manifest.json` succeeded: filesConsidered/Selected **186**, rowsRead/matchedRows **12,572**, rejectedRows **0**, matchedUniquePairs **9,530**, recordsPrepared/rowsStoredThisImport **9,541**, conflictingPairs **11**, duplicatePairsCollapsed **2,498**, duplicateObservationsCollapsed **3,031**, rowsInDatabaseForFeatureVersion **9,541**, defaultFeatureVersionRowsInDatabase **0**, source file observed min **2026-10-29T04:29:30+00:00** / max **2026-12-15T05:42:21+00:00**.
- Re-running `import-cache` on the same temp DB is idempotent for stored rows: `rowsStoredThisImport=9541`, `rowsInDatabaseForFeatureVersion=9541`, `defaultFeatureVersionRowsInDatabase=0`; DB `COUNT(*)=9541`, distinct `(game, player)=9530`, team advanced rows=0, opportunity rows=0.
- Post-import `inputs` keys: `advanced_features:advanced-pbpstats-cache-1:definitions`, `advanced_features:advanced-pbpstats-cache-1:sources`, `source_coverage:a11b:report_edition:nba-injury-report-772ec8c430f773a1`, `source_coverage:a11b:manifest:latest` (plus pre-existing 11 keys = 15 total). Stored feature bodies retain `availableFrom/observedAt/sourceFileMtime/sourceRevision/providerRowFingerprint/revisionIndex/revisionsForGamePlayer/supersedesAvailableFrom/cacheRoot/cacheRootRole/sparseZeroProviderFields/providerValues/providerAvailability/unavailableFields`; real sample row game `0022500001` player `1627936` has `availableFrom=2026-11-12T08:39:36+00:00`, `sourceFileMtime=2026-11-12T08:39:36.854657+00:00`.

### 4.3 Normal entry-point regression on restored temp DB

| Check | Command / DB | Result |
| --- | --- | --- |
| Default forecast/player route unchanged | `python -m fantasy_projections --db <baseline-copy> player-lookup --league 1411448359499075584 --roster 7 --player 1630700 --as-of 2026-12-17T10:27:02+00:00` vs same command on imported `working.sqlite3` | Byte-identical JSON (SHA-256 `45f9e61dde077c8f2a6082aa94c90b05035dbd21608646f39ec55f3a8ca03155` both); imported DB keeps `advancedContext` absent because default version `advanced-box-pbp-1` has 0 rows (default semantics untouched). |
| PBP-version lookup consumes real imported values | `python -m fantasy_projections.advanced_stats lookup --db working.sqlite3 --player 1630700 --as-of 2026-12-17T10:27:02+00:00 --date 2026-12-17 --version advanced-pbpstats-cache-1` | `available=true`, `explanatoryOnly=true`, `affectsDefaultForecast=false`, `featureVersion=advanced-pbpstats-cache-1`, `metadataKeys=[definitions, sources]`, `provenance.provider=pbp_stats_cache`, `provenance.source=api.pbpstats.com/get-game-logs/nba+cache`, 5 recent games (latest `0022600348` 2026-12-12, `availableFrom=2026-12-15T05:40:20+00:00`), rolling 15/15 window games, `advancedAvailable=true`, `fallbackUsed=false`, `stateReason=observed_window`; recent row values include `plusMinus=-14.0`, `fga=7`, `fgm=1`, `fg3a=1`, `fta=2`, `reb=4`, `ast=3`, `stl=5`, `tov=1`, `minutes=27.317`, `offRtg=94.643`, `defRtg=113.559`, `netRtg=-18.916`, `usgPct=14.286`, `onCourtOffPoss=56`, `onCourtDefPoss=59`, `onCourtTotalPoss=115`, `efgPct=14.286`, `tsPct=12.69`; `missingFields=[]`; tracking fields remain listed unavailable. |
| Default-version lookup remains unavailable | `python -m fantasy_projections.advanced_stats lookup --db working.sqlite3 --player 1630700 --as-of 2026-12-17T10:27:02+00:00 --date 2026-12-17` (no `--version`) | `available=false`, `featureVersion=advanced-box-pbp-1`, `recentGames=[]`, rolling `advancedAvailable=false`, `fallbackUsed=true`, `stateReason=no_advanced_records_for_player`, provider/source defaults; no default-version rows. |
| Conflict-revision as-of selection | `python -m fantasy_projections.advanced_stats lookup --db working.sqlite3 --player 203952 --as-of 2026-11-12T05:00:00+00:00` vs `--as-of 2026-11-12T06:00:00+00:00` (`--date 2026-11-12 --recent 100 --version advanced-pbpstats-cache-1`) | Before later mtime: game `0022500339` row available `2026-10-29T04:29:30+00:00` with `offRtg=114.286`, `defRtg=102.817`, `netRtg=11.469`, `usgPct=16.438`, off/def poss 70/71, 72 recent rows. After: same game returns revision available `2026-11-12T05:47:31+00:00` with `offRtg=112.676`, `defRtg=104.286`, `netRtg=8.39`, `usgPct=16.216`, off/def poss 71/70, 79 recent rows. Both report provider `pbp_stats_cache` / PBP source. |
| Team rolling fallback provenance truthful | `python -m fantasy_projections.advanced_stats team-rolling --db working.sqlite3 --team 1610612760 --as-of 2026-12-17T10:27:02+00:00 --date 2026-12-17 --version advanced-pbpstats-cache-1` | `featureVersion=advanced-pbpstats-cache-1`, `advancedAvailable=false`, `fallbackUsed=true`, `stateReason=no_advanced_team_records`, provider/source remain box/team fallback (`llimllib_nba_stats+ramiro_pbp` / `llimllib-nba-stats-parquet+ramirobentes-nba-data`), fallback source `local_team_games` — not mislabeled as PBP cache. |

**Baseline/main DB safety:** original baseline DB SHA-256 remains `28b9d07a1a2c5fe6a1c858c5ba2374b116fd650cbea5a48286b108bc3926a1c7` / 77,225,984 bytes after all tests/imports (only temp copies were written). Track data symlink remains the read-only baseline. Temp directory `/tmp/opencode/a11b-*` was removed after verification.

## 5. Coverage status, evidence gaps and blockers

| Item | Engineering/evidence status | Remaining gap / required next evidence |
| --- | --- | --- |
| PBP Stats player game-log cache | **Verified and imported** (186 files, 9,530 pairs / 9,541 revisions, 27.16% of local played appearances; canonical-only 8.55%; 0 rejects). | 72.84% of local played pairs have no matching PBP game-log row; only 139 players present in local cache. New verified cache files can be imported under the same adapter; never backfill availability to game date. |
| Report-edition coverage | **Partial: 1 official pregame edition parsed/stored** (`2026-11-16 02:15 ET`), parser cross-check matches existing flow; 13 games / 26 team slots / 57 player status rows fully accounted. | **Historical report-edition series absent:** 161 of 162 schedule dates with games lack an edition; past pregame statuses and Out→Questionable→cleared transitions cannot be reconstructed. A14b needs additional dated official editions (with published and observed timestamps) and explicit clearing/submission history. |
| Player tracking fields | **Unavailable** (`TRACKING_UNAVAILABLE` 9 fields: touches, frontcourtTouches, timeOfPossessionSeconds, passesMade, potentialAssists, reboundChances, contestedRebounds, closestDefenderDistanceFeet, shotQuality). | NBA Stats tracking endpoint/export or equivalent verified tracking feed; provider game-log raw `ShotQualityAvg`/`PtsAssisted2s/3s`/distances remain in `providerValues` only, not canonical tracking. |
| Team advanced features | **Unavailable: 0 local team records**; `team_rolling` uses box fallback with truthful provenance. | Team-level PBP Stats/advanced cache or team parquet feed; no team-level game-log files found. |
| Opportunity features | **Unavailable: 0 rows**; blockers recorded in manifest (sparse player rows only, no team/opponent game-level live-ball turnover/near-rim rates, no raw PBP/team-game events, no tracking). | Raw PBP/team-game archive (`game_events`/parquet) plus team-level inputs; do not synthesize opportunity features from sparse player rows. |
| Raw play-by-play / parquet feeds | **Unavailable: 0 `.parquet` files** in shared data/research; baseline has no usable `game_events` table. | Local llimllib/ramiro Parquet feeds or verified event archive; raw PBP remains temp-only when acquired. |
| Daily totals (`/get-totals/nba`) | **Secondary inventory only** (63 files, 9,766 rows, 9,766 matched played pairs, 46.30% union potential including 6,714 new pairs). | For future import: use a distinct source/feature version; per-file URL binding and true MM:SS minutes/richer identity fields are not available in this cache. |
| Guaranteed availability of retrospective evidence | Availability timestamps are **observed cache file mtimes 2026-10-29..2026-12-15**, not game dates/next-day proxies. | Do not present these as untouched holdout or point-in-time game-date availability; A13b should retain observation vs availability and as-of corrections. |

## 6. Exact reproducing commands

### 6.1 Restored-DB import, report store and manifest

```sh
TRACK=/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-a11b-20261221-022627
BASE=/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-20261221-022627
PY=/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
cd "$TRACK"
mkdir -p /tmp/opencode/a11b-verify
cp "$BASE/data/player-projections.sqlite3" /tmp/opencode/a11b-verify/working.sqlite3
chmod u+w /tmp/opencode/a11b-verify/working.sqlite3
# Full verified import + report edition + manifest (also stored in DB)
"$PY" -m fantasy_projections.source_coverage all --db /tmp/opencode/a11b-verify/working.sqlite3 \
  --output /tmp/opencode/a11b-verify/manifest.json
# Individual actions (repeatable/idempotent; --no-store/--no-file-lists optional on manifest)
"$PY" -m fantasy_projections.source_coverage import-cache --db /tmp/opencode/a11b-verify/working.sqlite3
"$PY" -m fantasy_projections.source_coverage import-report --db /tmp/opencode/a11b-verify/working.sqlite3
"$PY" -m fantasy_projections.source_coverage manifest --db /tmp/opencode/a11b-verify/working.sqlite3 \
  --output /tmp/opencode/a11b-verify/manifest.json
# Read-only inventory/probe without importing
"$PY" -m fantasy_projections.source_coverage probe --db /tmp/opencode/a11b-verify/working.sqlite3
```

### 6.2 Entry-point regression commands

```sh
# Default player-lookup (baseline copy vs imported copy; expected byte-identical)
cp "$BASE/data/player-projections.sqlite3" /tmp/opencode/a11b-verify/player_baseline.sqlite3
chmod u+w /tmp/opencode/a11b-verify/player_baseline.sqlite3
"$PY" -m fantasy_projections --db /tmp/opencode/a11b-verify/player_baseline.sqlite3 \
  player-lookup --league 1411448359499075584 --roster 7 --player 1630700 --as-of 2026-12-17T10:27:02+00:00
"$PY" -m fantasy_projections --db /tmp/opencode/a11b-verify/working.sqlite3 \
  player-lookup --league 1411448359499075584 --roster 7 --player 1630700 --as-of 2026-12-17T10:27:02+00:00

# Real imported PBP-version lookup and default-version untouched lookup
"$PY" -m fantasy_projections.advanced_stats lookup --db /tmp/opencode/a11b-verify/working.sqlite3 \
  --player 1630700 --as-of 2026-12-17T10:27:02+00:00 --date 2026-12-17 \
  --version advanced-pbpstats-cache-1
"$PY" -m fantasy_projections.advanced_stats lookup --db /tmp/opencode/a11b-verify/working.sqlite3 \
  --player 1630700 --as-of 2026-12-17T10:27:02+00:00 --date 2026-12-17

# Point-in-time conflict revisions for player 203952 (game 0022500339)
"$PY" -m fantasy_projections.advanced_stats lookup --db /tmp/opencode/a11b-verify/working.sqlite3 \
  --player 203952 --as-of 2026-11-12T05:00:00+00:00 --date 2026-11-12 --recent 100 \
  --version advanced-pbpstats-cache-1
"$PY" -m fantasy_projections.advanced_stats lookup --db /tmp/opencode/a11b-verify/working.sqlite3 \
  --player 203952 --as-of 2026-11-12T06:00:00+00:00 --date 2026-11-12 --recent 100 \
  --version advanced-pbpstats-cache-1

# Team rolling with PBP version but no team records: truthful fallback provenance
"$PY" -m fantasy_projections.advanced_stats team-rolling --db /tmp/opencode/a11b-verify/working.sqlite3 \
  --team 1610612760 --as-of 2026-12-17T10:27:02+00:00 --date 2026-12-17 \
  --version advanced-pbpstats-cache-1

# Tests and compile
"$PY" -m unittest fantasy_projections.test_source_coverage fantasy_projections.test_advanced_stats
"$PY" -m unittest fantasy_projections.test_advanced_stats fantasy_projections.test_form \
  fantasy_projections.test_form_replay fantasy_projections.test_lead_calibration \
  fantasy_projections.test_ml_components fantasy_projections.test_ml_components_real \
  fantasy_projections.test_ml_counts fantasy_projections.test_ml_direct \
  fantasy_projections.test_ml_ensemble fantasy_projections.test_ml_features \
  fantasy_projections.test_ml_forest fantasy_projections.test_ml_minutes \
  fantasy_projections.test_ml_replay fantasy_projections.test_ml_shooting \
  fantasy_projections.test_projections fantasy_projections.test_replay_origin \
  fantasy_projections.test_source_coverage fantasy_projections.test_thresholds
"$PY" -m py_compile fantasy_projections/source_coverage.py fantasy_projections/advanced_stats.py \
  fantasy_projections/test_source_coverage.py fantasy_projections/sources.py
sha256sum "$BASE/data/player-projections.sqlite3"
rm -rf /tmp/opencode/a11b-*
```

## 7. Handoff and integration notes

- **Version/provenance boundary:** A11b writes only `feature_version="advanced-pbpstats-cache-1"` and `source_coverage:a11b:*` inputs keys. Default `advanced-box-pbp-1` remains empty and unchanged; no default forecast, odds, refresh-policy, pruning-default, or latest-injury flow was changed. The only edits to existing code are additive CLI/version plumbing and record-derived provider/source provenance in `advanced_stats.py`.
- **A13b (feature revisions) provenance contract:** imported rows are actual **observed** cache responses with `availableFrom=observedAt=verified file mtime UTC` (seconds; raw microseconds in `sourceFileMtime`), never game-date/next-day backdated; `sourceRevision` is the cache file SHA-256-derived ID, `providerRowFingerprint` identifies content, and differing observations for the same `(game, player)` are separate revisions with `revisionIndex`/`revisionsForGamePlayer`/`supersedesAvailableFrom` at distinct verified availability times. Same-second differing fingerprints fail closed. A13b should treat these as observation-sourced revisions, preserve append-only history/cutoff readers over `(game, player, feature_version, available_from)`, keep source/denominator distinctions (`providerValues` vs canonical derived values), and not add next-day proxies to this feature version. Report-edition payloads carry explicit `issued` vs `observedAt` and status rows; A13b/A14b should retain both timestamps and never backdate corrections.
- **A14b (injury-report edition history) handoff:** payload contract is stored under `source_coverage:a11b:report_edition:<editionId>` (schema `report-edition-a11b-1`, parser `source-coverage-report-edition-1`) with edition/issued/issuedUtc/observedAt/observedAtSource/observedAfterPublishedIssue, sourceFiles (original PDF/text hashes/mtimes, PDF layout equivalence/hash/line/char counts), games/byDate with explicit `submitted` / `not_yet_submitted` / `missing` / `conflict` team slots, submitted/notYet/missing/conflict pair lists, unreported schedule games, matched/unmatched/ambiguous player reports, matchedReports (with statusPublishedAt from issued time), pregame flags at issue and observation, parserCrossCheck, anomalies, gaps. `sources.parse_report` return shape is untouched so existing callers and latest_injuries flow continue; A14b can adopt/extend this contract for durable edition history, team submission/clearing semantics and as-of readers. Only one edition exists locally; missing 161 dates must remain explicit gaps rather than inferred clears.
- **A01/A11c/reviewer:** use imported rows only as explanatory context with observed availability; do not claim untouched holdout or exchange these retrospective cache vintages for genuine pregame evidence. The manifest records exact coverage (27.16% player pairs; 1 report date) and unavailable fields so replay comparisons can report missing-evidence status separately.
- **Patch application:** from a clean copy of the same baseline, apply `patch -p1 < implementation/goal-corrective-a11b-patch-20261221-100949.diff`. The unified patch contains the three code/test files plus the durable manifest JSON and this report as added docs; it excludes the patch file itself, temp DBs, `__pycache__`, `.pyc`, and `implementation/data/__pycache__/artifacts`. Run the commands in section 6.2 after applying.

## 8. Remaining external blockers

1. **Historical report editions (A14b):** only one saved pregame edition (2026-11-16 02:15 ET) exists locally; 161 schedule dates have no edition. Need dated official report editions/archives with published and observed timestamps to reconstruct historical pregame statuses, team submissions and clearing/correction history.
2. **Tracking and advanced team/opportunity evidence:** no NBA Stats tracking feed, no team PBP Stats cache/team advanced rows, no raw PBP/team-game parquet or usable `game_events` archive; hence true opportunity features and canonical tracking fields remain unavailable and must not be fabricated.
3. **Daily totals binding (optional future source):** if union coverage (46.30%) is desired, import under a distinct version/source only after establishing deterministic per-file URL binding and true minutes identity (or explicitly label the weaker proxy schema).
4. **Player game-log coverage:** local cache covers 139 players / 27.16% of local played pairs; expanding player/season coverage requires additional verified cache files for the remaining players/games.
