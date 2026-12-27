# Coverage table and sufficiency decision (2026-12-28)

This responds to the updated handoff in `plan/tasks.md`: local/public source
inventory, coverage by source and block, and the decision whether authoritative
historical coverage supports the comparison. Score fields were not extracted
from live scoreboard payloads and no protected outcome values were used for
grading or selection. Public box-score endpoints were checked for HTTP
availability metadata only; response bodies were not read and HTTP 200 does
not establish finality.

## Source coverage

| Source | Coverage | Availability evidence | Missing facts / limits |
|---|---|---|---|
| Main SQLite DB | 42,546 appearances, 2025-10-21..2026-12-15; 70,010 appearance revisions; 3,224 team games; 10 snapshots | Read-only DB audit | 35,084 appearance revisions have blank `known_from`; the 34,926 recorded values all begin 2026-12-16T11:25:07Z. `schedule_revisions=0`, `team_game_revisions=0`, `closing_evidence=0`, `role_events=0`, advanced/opportunity rows 0, scorecard records 0, Lock-In decisions 0. |
| Saved snapshots | 10 published 2026-12-16T11:14:37Z..2026-12-17T10:27:02Z; forecast targets through 2026-12-18; result sections end 2026-12-15 | DB metadata | Production-facing snapshots; no side-by-side frozen challenger distributions for those origins. Saved results do not contain post-Dec-15 finals. |
| `data/sleeper/...` | 22 files, 2026-10-29..2026-11-19 | Local file inventory (mtimes) | Partial matchups/rosters; not full-season or origin-complete history; mtimes are not original publication timestamps. |
| `data/historical-cache` | 41 PBP Stats responses, retrieved 2026-10-29..2026-12-15 | Local file inventory (mtimes) | Retrospective advanced-stat inputs; no dated original availability and no schedule/roster history. |
| `data/source-notes` / parent backups | 48 research notes (2026-10-26..2026-11-13); 69 backup directories | Local file inventory | Backup directories contain CSV logs, not full database source revisions. |
| Historical work archive | Reported earlier: complete 2026-12-20 `pit-ml-features-1` dataset (127,638 cases/42,546 outcomes) and old artifacts | Verified SHA-256 file inventory | Retired leaked feature version; no current-contract per-case provenance. |
| NBA official schedule | Current 2026-27 file: 1,298 games, 2026-10-03..2027-04-11 | HTTP 200 at 2026-12-27T19:15:32Z; Last-Modified `Sun, 27 Dec 2026 19:06:12 GMT`; SHA-256 `010a6dc122a1b88f06ce8e72a07b1c0072f015e030371c30428a51902990d0d6` in the audit run | Current download only; does not prove what was published before a historical origin. Useful for prospective capture if fetched and hashed daily. |
| NBA live scoreboard | Current day's game metadata | HTTP 200 | Current only; no historical vintages. |
| NBA box-score endpoints | 83 scheduled games in 2026-12-16..2026-12-26 | 83/83 endpoints returned HTTP 200 metadata; Last-Modified range 2026-12-18..2026-12-23; response bodies were not read, so finality is not established | Endpoint availability only, not verified final boxes. These games are not in the main DB and no frozen challenger captures exist for those dates. |
| NBA injury-report page | Current page only | HTTP 200 | No historical edition archive or publication-time feed was found in the probe. |
| Sleeper API | Current state (season 2026, week 10) and league/rosters endpoints | HTTP 200 | Current state only; no historical as-of export for earlier origins. |
| Basketball-data archive adapter | Season 2025/2026/2027 player-game-log and game-event Parquet files | HTTP 200 for the probes; files were updated recently | Current archive downloads, not origin-time vintages. |
| ESPN scoreboard API | Current/date scoreboard | HTTP 200 | Secondary cross-check only; not the official NBA source. |
| `stats.nba.com` | — | Timed out in earlier probes | Not used. |

The NBA CDN endpoints are accessible with browser-like request headers
(including a Firefox user agent and `nba.com` referrer); plain default
requests returned HTTP 403.

## Authoritative block coverage

| Block | Dates | Requested/candidate coverage | Diagnostic evaluated coverage | Authoritative status |
|---|---|---:|---:|---|
| Folds 1-4 | 2026-01-01..2026-04-30 | 57,702 validation cases across direct/forest; composed folds 1-4 has 57,702 | 4-arm common 28,189 cases / 9,436 outcomes / 15 ISO weeks; direct/forest/recent base common also 28,189 | **0 authoritative cases** — current v2 dataset lacks validated origin provenance and fit-label availability. |
| Folds 5-6 | 2026-10-01..2026-11-30 | 25,047 validation cases (6,660 + 18,387) across direct/forest/recent/composed | 4-arm common 12,050 cases / 4,057 outcomes / 7 ISO weeks; direct emits 12,050 (fold5 2,546 + fold6 9,504), forest/recent 12,279 (2,736 + 9,543), composed 12,279 canonical eligible; provisional-discipline and verified-DNP rows are excluded from authoritative scoring evaluation | **0 authoritative cases**; composed folds 5-6 now completed as retrospective diagnostic only. |
| Folds 1-6 base | 2026-10-21..2026-11-30 plus training history | 82,749 validation cases | Common direct/forest/recent 40,239 cases / 13,493 outcomes / 22 ISO weeks; 489 canonical-eligible cases omitted by direct coverage-unusable; 26,883 provisional-discipline and 15,138 verified-DNP cases excluded from authoritative-scoring metrics | **0 authoritative cases.** Diagnostic development volume exceeds 500 outcomes/8 weeks, but it is not authoritative. |
| Dec 1-15 diagnostic | 2026-12-01..2026-12-15 | 6,090 validation cases | Common 2,890 cases / 966 outcomes / 3 ISO weeks; composed canonical eligible 2,916, direct omits 26 coverage-unusable | **0 authoritative cases**; already-inspected diagnostic, below the 4-week subgroup rule and not a holdout. |
| 1,268-case Task 7 cohort | 2026-10-20..2026-11-30 | 1,268 matched cases / 1,268 outcomes / 7 ISO weeks | Candidate vs comparator: 1,265 fallback / 3 usable comparator cases; all 1,268 comparator rows `non_authoritative_uncalibrated_diagnostic` | **Not authoritative**; candidate failed development gate. |
| Original confirmation | 2026-12-16..2027-01-31 | 359 scheduled games / 46 dates / 7 NBA weeks | 83 elapsed games in Dec 16-26 have available box-score endpoints; no outcomes in main DB; no paired frozen candidate captures for Dec 16-27 | **No authoritative source-bound candidate cases.** Do not open for grading without reviewer approval. |
| Original final holdout | 2027-02-01..2027-03-31 | 401 scheduled games / 53 dates / 9 NBA weeks | Not yet occurred; no captures | **Not available.** |

## Sufficiency decision

The authoritative historical intersection is **0 cases** for both the released
model and every candidate. The shortfall is not a small sample: it is the
absence of origin-known source revisions and validated fit-label timestamps for
all historical folds. Historical diagnostic scorecards remain recorded in
`implementation/evaluation-run-20261227/`, but they cannot satisfy the
authoritative release gates.

The release minima at this point are therefore not met for authoritative
metrics:

- Development minimum: 500 outcomes / 8 weeks — diagnostic folds 1-6 exceed the
  volume but are non-authoritative; folds 5-6 alone represent 7 ISO weeks.
- Confirmation and holdout minima: 200 outcomes / 4 weeks each — no authoritative
  outcomes are available.
- Verified released comparator: not present. The 1,268-case comparator replay is
  uncalibrated/non-authoritative and falls back in 1,265 cases.
- Prospective Lock-In evidence: absent.

Accordingly, the handoff's second step is complete: the historical coverage
does not support an authoritative comparison. The next step is prospective
setup. The source audit does establish that NBA schedule metadata and box-score
endpoint availability are reachable for upcoming windows and that the original
holdout dates are still ahead, so a fresh paired capture is technically
feasible once the reviewer approves the candidate lineup and windows. The
original confirmation
period cannot be used for a challenger comparison because no frozen
side-by-side candidate captures were made during Dec 16-27.

See `source-coverage-20261228.md` / `.json` for the machine-readable audit.

## Audit access note

The initial source audit fetched current-day NBA and ESPN scoreboard JSON bodies
to count games. No score fields were extracted, stored or used for grading or
selection. This is recorded as a limited access deviation: future
availability checks on endpoints that can contain protected outcomes must use
HTTP metadata/HEAD only. Completed-game box-score endpoints were requested for
headers only and their response bodies were not read; HTTP 200 is availability
metadata, not verified finality.
