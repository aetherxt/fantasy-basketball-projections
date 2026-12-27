# Part I Task 11 — Advanced basketball statistics (compact features, audit, and chronological ablation)

- **Track:** `/home/aether/Documents/fantasy/fantasy-projections-track-p1-t11-20261219-173500`
- **Date:** 2026-12-20 (UTC)
- **Scope:** Part I task 11 in `plan/next-model-improvements.md` with source rules from `plan/data-acquisition.md`.
- **Files added:** `fantasy_projections/advanced_stats.py`, `fantasy_projections/advanced_validation.py`, `fantasy_projections/test_advanced_stats.py`.
- **Files modified:** `fantasy_projections/service.py` (additive schema hook + explanatory lookup attach), `fantasy_projections/__main__.py` (attach on lookup CLI/API paths only).
- **Unchanged:** default forecasting model, calibration, odds/snapshot output, plan files, main workspace, frozen baseline, other tracks, and shared parent data. All probes, ingestion, and replay ran on temporary database copies under `/tmp/opencode/p1-t11-work/`; large temporary feeds and DB copies were removed after measurements.
- **Decision:** `EXPLANATORY_ONLY_DEFAULT_KEPT` (`promotedCandidate: null`, `reason: JOINT_ARM_FAILED_PREDECLARED_GATE`). Features are stored/audited and surfaced only as `advancedContext` on player lookups with provenance; they do not affect default forecasts or odds.

## 1. Source probes and access results

Exact recorded probe payload is in `advanced_stats.STATIC_SOURCE_PROBES` and emitted by `python3 -m fantasy_projections.advanced_stats probe`. Probes ran 2026-12-19/2026-12-20 UTC.

| Source | Request / access result | Coverage / fields / units observed | Blocker / decision |
|---|---|---|---|
| NBA Stats Advanced/Tracking (`stats.nba.com`) | `https://stats.nba.com/stats/leaguedashteamstats` timed out at 20s. `https://stats.nba.com/stats/leaguedashptstats` timed out at 12–25s with browser headers plus `x-nba-stats-origin: stats` / `x-nba-stats-token: true`. `https://stats.nba.com/` returns 301 → `https://www.nba.com/stats/`; `https://www.nba.com/stats/help/glossary` returns HTTP 200. | No data rows returned from this environment. Historical/free tracking coverage is unverified. | **Unavailable.** NBA touches/passes/potential assists/rebound chances/closest-defender/shot-quality tracking cannot be ingested or validated here. |
| NBA CDN live box score | `https://cdn.nba.com/static/json/liveData/boxscore/boxscore_0022600367.json` → HTTP 403 access denied. | — | **Unavailable.** Used public historical archives for completed boxes instead. |
| PBP Stats API (`api.pbpstats.com`) | `openapi.json` HTTP 200 (38 paths, ~6.9s); `/docs` HTTP 200; `/get-game-logs/nba` HTTP 200 for player and team logs across seasons (e.g., 2016, 2027); `/get-game-stats?GameId=...&Type=Player` HTTP 200 ~165KB in ~14s; `/get-all-players-for-league/nba` and `/get-teams/nba` HTTP 200; `/get-totals/nba?...Type=Team` timed out at 45s. Latency typically 5–20s/request. | Sample Jamal Murray 2026-12-15 (`0022600367`): verifying OffPoss 70 / DefPoss 70 / TotalPoss 140 matches local on-court total. Actual GameLog rows omit rebound-opportunity fields even though listed in schema/Totals; `TeamId`/`SecondsPlayed` absent in multi-row logs; team rows include shot-location/assist splits. | **Bounded sample cross-check only.** Latency and missing rebound-opportunity fields make bulk backfill impractical. |
| llimllib basketball-data Parquet archive (`basketball-data.billmill.org`) | `player_game_logs/season=2027/data.parquet` HTTP 200, 675,359 bytes, 11,060 rows, 478 games, dates 2026-10-03..2026-12-18. 2026: 1,673,418 bytes, 30,800 rows, 1,397 games, 2025-10-02..2026-06-13. `team_game_logs` 2027: 73,840 bytes, 956 rows; 2026: 161,353 bytes, 2,794 rows. | 63 player columns including `min`, box counts, `poss`, and advanced rates. Provider rate fractions (`*_pct`) are converted ×100 to percent; `ast_ratio` is already percent (e.g., 25.0); `ast_to` is a ratio. `team_id`/`opp_team_id` numeric values match local team IDs. All local played `(game, player)` pairs are present after filtering regular-season `002` prefix and cutoff; DNPs are absent. Three tiny-minute/poss=0 degenerate rows skipped on 2026+2027 import. Non-regular rows (preseason/All-Star/playoffs) require `002` + date cutoff filtering. | **Primary box/advanced source.** |
| ramirobentes/nba_data GitHub releases | Free releases cover 1996-97..2025-26 plus current daily releases; tables `pbp`, `possessions`, `lineup_stats`. Raw 2026/2027 regular files: `possessions` 2026 5.08MB/1,230 games, 2027 1.51MB/395 games; `lineup_stats` 2026 1.63MB/1,230 games, 2027 0.47MB/398 games; `pbp` 2026 20.4MB/622,187 rows/1,230 games, 2027 7.3MB/204,452 rows/398 games, dates 2026-10-20..2026-12-17. All local regular 2027 games through 2026-12-15 (382) exist in `pbp` with 0 date mismatches. | Raw file IDs/lists and lineup strings map to player and team identities; `pbp` shot counts reconcile with box FGA/FTA. Three games dated 2026-12-17 lack `possessions` rows: `0022600381` IND POR, `0022600382` PHI DAL, `0022600383` DEN ATL. All are after the 2026-12-15 local cutoff; no cutoff-block game lacks possession tracking. | **Primary play-by-play/on-court possession source.** |

### Tracking fields explicitly unresolved

These are represented in the contract as `unavailable_from_provider` (never observed zero and never silently imputed):

`closestDefenderDistanceFeet`, `contestedRebounds`, `frontcourtTouches`, `passesMade`, `potentialAssists`, `reboundChances`, `shotQuality`, `timeOfPossessionSeconds`, `touches`.

Available substitutes are clearly labelled proxies:

- On-court own/opponent missed-FGA event counts (`ownMissedFgaOnCourt`, `oppMissedFgaOnCourt` and per-100/per-game/share forms) are **PBP rebound-opportunity proxies**, not NBA rebound chances.
- PBP shot distance/location and assisted/unassisted makes are **shot-selection/playmaking proxies**, not tracking closest-defender or shot-quality metrics.
- No tracking-derived metric is claimed as validated.

## 2. Local shared-data audit

Track copy DB `data/player-projections.sqlite3` (~77MB): 17 tables; `appearances` 42,546 rows with 35,084 played player-games; `team_games` 3,224; `appearance_revisions` 70,010; `opportunity_features` 0 rows; `inputs` 11 rows; `snapshots` 10 rows, latest issued `2026-12-17T10:27:02+00:00`. The track DB was not modified during this task; all imports wrote to temporary copies.

Local calibration configuration observed under `inputs` key `validation:37f110a6426b573b:quarter-role-closing-5`: `matchupEnabled: true`, `historicalWeight: 0`, published `countStats: []`, `boxScoreCountStats: ["oreb","dreb","ast","stl","blk"]`, 21-point `cdf`. `joint_validation._load` falls back to this key while the model version is `quarter-role-closing-6`; replay held these baseline settings fixed (`defaultMatchupEnabled: true`, `defaultHistoricalWeight: 0`, shared frozen rank CDF, role/closing held at replay baseline).

## 3. Feature contract and storage

### Versioning and row identity

- `FEATURE_VERSION = "advanced-box-pbp-1"`
- `MODEL_VERSION = "advanced-groups-1"`
- `SOURCE = "llimllib-nba-stats-parquet+ramirobentes-nba-data"`
- `PROVIDER = "llimllib_nba_stats+ramiro_pbp"`

Existing `opportunity_features` has primary key `(game, team, feature_version)` and cannot retain revisions; it was left unchanged. New additive tables preserve source revisions and point-in-time selection:

```sql
player_advanced_features(
  game TEXT, player TEXT, team TEXT, opponent TEXT, date TEXT,
  feature_version TEXT, available_from TEXT, source TEXT, computed_at TEXT,
  body BLOB,
  PRIMARY KEY (game, player, feature_version, available_from)
)
-- indexes: (player, available_from), (date), (team, date)
team_advanced_features(
  game TEXT, team TEXT, opponent TEXT, date TEXT,
  feature_version TEXT, available_from TEXT, source TEXT, computed_at TEXT,
  body BLOB,
  PRIMARY KEY (game, team, feature_version, available_from)
)
-- indexes: (team, available_from), (date)
```

Metadata is stored in `inputs` under `advanced_features:<version>:seasons`, `advanced_features:<version>:<season>`, and `advanced_features:<version>:rolePriors`. `definitions()` returns field units/denominators, feature groups, state labels, provider conversions, possession definitions, availability rule, and tracking-unavailable fields.

### Compact body encoding

Feature bodies use deterministic raw-deflate (`zlib` windowBits −15) with a shared 32KB dictionary derived from field/schema names and prefixed `b"ADV1"` (`_pack_feature`/`_unpack_feature`; legacy gzip decode still accepted). Full measured import:

- player body bytes: 19,776,659 for 35,084 rows (measured 2,000-row sample average 564.7 B/row vs 955.2 B gzip and 2,252.1 B raw JSON; ~59% of gzip, ~25% of raw JSON);
- team body bytes: 1,470,977 for 3,224 rows;
- total compressed feature bytes: 21,247,636 (~21.25MB);
- temp DB size with both feature tables: 28,098 pages × 4096 ≈ 115.1MB.

### Rolling semantics and denominator rules

- `availableFrom = observation date + 1 day 12:00 UTC`; an origin selects only records with `observationDate < targetDate` and `availableFrom <= origin`. Latest revision per `(game, player|team)` visible at origin is used; later corrections remain separate revisions.
- Rolling window: last 15 games within 60 days; opponent/team rolling resolves independently of the player's current-team aggregate. Trades are ordered team spells; current-team aggregates use current-team records only, and opponent context is resolved from the target opponent.
- Denominators are paired per record and never mixed: `teamPossessions`, `boxPossessions` (llimllib on-court offensive), `onCourtOffPoss`, `onCourtDefPoss`, `onCourtTotalPoss = off + def`; per-100 rates divide by the named on-court side, not team possessions or minutes. Provider percentages are minutes-weighted; per-36/per-100 rates are recomputed from paired totals. Zero-denominator ratios are `missing` + `zeroDenominatorFields`, never fabricated.
- Field states distinguish `observed`, `observed_zero`, `missing`, `imputed` (role-prior fallback), `unavailable_at_origin`, and `unavailable_from_provider`. Role pooling uses tier prior shrinkage with `role_prior_shrink`/`role_prior_fallback` diagnostics. Stored role priors derive from the earliest imported season; validation explicitly passes training-only cohort priors (`compute_cohort_rates` on rows with `observationDate <= trainingEnd`) to avoid evaluation leakage.
- Absent features return an explicit state plus point-in-time local box fallback from `appearances.known_from <= origin` (per-minute/box-score rates) and `fallbackUsed`; no default model inputs change.
- Feature groups: `exposure_usage` 22 fields, `playmaking` 8, `rebounding` 14, `shot_selection` 14, `defensive_matchup` 12 (70 total; all have unit/denominator definitions).

### Lookup and retention behavior

- `service.connect()` calls additive `advanced_stats.ensure_schema(db)` before commit; repeated connects are idempotent.
- `service.attach_advanced_context(db, value, pid, response)` looks up `advanced_stats.lookup_player(...)` at snapshot `issuedAt` for the player's next forecast game and attaches `advancedContext` only when available; wrap/error leaves response unchanged. Attached payload marks `explanatoryOnly: true`, `affectsDefaultForecast: false`, and includes provenance, rolling window, recent games, fallback, and unresolved tracking fields.
- CLI `player-lookup` and API `players/<id>/projections` lookup paths attach the context; ordinary snapshot/forecast output is unchanged. On the latest measured snapshot (`2026-12-17T10:27:02+00:00`) LeBron James returned `advancedContext.rolling.window = {gamesRequested: 15, lookbackDays: 60, gamesInWindow: 15, gamesAvailableBeforeOrigin: 81}` with observed values through 2026-12-14 and opponent resolved (`1610612742`).
- Refresh-on-request is untouched: `service.py` does not call advanced import or pruning. `prune_advanced_features(..., apply=False)` defaults to dry-run/off; opt-in `apply=True` prunes only old revisions by date. Raw PBP/possession feeds are processed in temporary storage only; feature bodies are compact and no raw feeds are retained in the DB or track copy.

## 4. Measured ingestion and audit

### Measured import (2026 + 2027, cutoff 2026-12-15, ~12.5s)

Command:
`python3 -m fantasy_projections.advanced_stats import --db /tmp/opencode/p1-t11-work/db.sqlite3 --source-dir /tmp/opencode/p1-t11-work/src --season 2026 --season 2027 --cutoff 2026-12-15 --source-revision llimllib+ramiro_2026-12-19`

| Metric | Measured |
|---|---|
| Player rows stored | 35,084 (2026: 26,649; 2027: 8,435) |
| Team rows stored | 3,224 (2026: 2,460; 2027: 764) |
| Input player/team box rows | 41,860 / 3,750 |
| Skipped non-regular | 6,161 player / 470 team |
| Skipped after cutoff | 612 player / 56 team |
| Skipped zero minutes | 3 player / 0 team |
| Local played player-game coverage | 35,084 / 35,084 matched; 0 missing, 0 extra |
| Local team-game coverage | 3,224 / 3,224 matched; 0 missing |
| PBP / possession games used | 1,612 / 1,612 (`sourceAllPbpGames` 1,628; `sourceAllPossessionGames` 1,625) |
| Missing possession games at cutoff | `[]` (source-only: `0022600381`, `0022600382`, `0022600383`, all 2026-12-17) |
| Malformed lineup rows / empty lineups / missing missed-FGA exposure | 0 / 0 / 0 |
| Zero-FGA player rows preserved as observed zero | 1,793 |
| Date range | 2025-10-21..2026-12-15 |

Source reconciliation:

- Player PBP vs box FGA exact on 35,052/35,084 rows (±1 on 32 rows); FTA exact on 35,076/35,084 (±1–2 on 8 rows).
- Team PBP vs box FGA exact on 3,206/3,224 rows (±1 on 18 rows); team turnovers PBP 758 vs box 764 (approximate count reconciliation).
- Paired possession provider comparison on 35,084 rows: llimllib box offensive possessions vs ramiro on-court offensive possessions exact share 0.51878, within ±2 share 0.96982, mean difference +0.6567, median 0, range −3..+6. Fields are stored separately and never combined. Sample Jamal Murray `0022600367` 2026-12-15: llimllib box 71, ramiro on-court off/def/total 71/69/140, PBP Stats 70/70/140; stored `assistsPer100OnCourtOffPoss = 2.817` recomputes exactly from on-court offensive denominator (while teamPossessions = 104 would differ).

### Audit cases (`python3 -m fantasy_projections.advanced_stats audit --db ... --cutoff 2026-12-15`)

All 13 required audit cases returned `status: "pass"` (run ~2.8s on the measured DB):

| Case | Evidence |
|---|---|
| `zeroAttemptsAndChances` | 1,793 zero-FGA rows preserved as `observed_zero`; zero-denominator rates marked missing, not fabricated. |
| `providerDisagreement` | 35,084 paired rows; sample cross-check and separate denominator provenance recorded. |
| `missingTrackingGameAndPartialOutage` | No cutoff-block player/team rows lack PBP or possessions; source-only 3 missing possession games dated after cutoff; missing fields would be marked missing with fallback, never zero. |
| `oldSeasonWithoutFeature` | Feature min date 2025-10-21; target 2025-10-20 returns `advancedAvailable: false`, `fallbackUsed: true`, `stateReason: all_prior_records_unavailable_at_origin`, all feature fields missing/unavailable. |
| `duplicateUpdate` | 35,084 rows / 35,084 distinct game-player keys / 0 duplicate PK groups; synthetic duplicate replace keeps one row. |
| `laterCorrectedArchive` | Measured archives have 0 multi-revision groups; synthetic in-memory correction check keeps both revisions and as-of selects original before/after correction (`sourceRevisionBefore: original`, `sourceRevisionAfter: corrected`). |
| `trade` | 12 multi-team feature players across 2026+2027; sample `1627749` NOP→PHX change 2026-12-10 at target 2026-12-12: team spells NOP 9 games, PHX 1 game; current team PHX; `teamChangedInWindow: true`; opponent resolved independently. |
| `mismatchedPlayerGame` | Local 35,084 played pairs all matched; 3,224 team games matched; 0 team mismatches (synthetic tamper test flags mismatch/warn). |
| `per100VsOnCourtMinuteDenominator` | 0 possession identity violations; sample `0022600367` recomputation matches on-court denominator and would differ with team possessions. |
| `cutoffInvariance` | Deterministic without `computedAt`; strictly earlier dates; all available by origin; excluded revisions recorded; observation max 2026-12-12, available max 2026-12-13T12:00Z at 2026-12-15 origin. |
| `absentFeaturesReproduceDefaultFallback` | Unknown player `advancedAvailable: false`, `fallbackUsed: true`, `stateReason: no_advanced_records_for_player`; default forecast unchanged. |
| `storageSourceCoverage` | Counts/totals above; 4 metadata keys; local coverage complete. |
| `localRefreshLookup` | Lookup explanatory-only, `affectsDefaultForecast: false`, recent games 3, rolling games in window 15, provenance keys present; refresh does not prune features. |

Late-import cutoff comparison: a second temp copy imported cutoff 2026-12-18 produced 35,696 player / 3,280 team rows (12.6s). At origin `2026-12-15T00:00:00+00:00`, 40-player rolling comparison found 0 value/total/state/window mismatches; the late-only 2026-12-18 record was excluded at that origin (`excludedRecordRevisions: 2`), and 2026-12-17 game `0022600381` recorded `providerAvailability: {llimllibBox: true, ramiroPbp: true, ramiroPossessions: false}` with `onCourtOffPoss` in `missingFields` while PBP fields remained present. Audit `missingPossessionGamesInSource` lists the three 2026-12-17 game IDs.

## 5. Chronological ablation and gate decision

Implementation: `fantasy_projections/advanced_validation.py` (CLI `python3 -m fantasy_projections.advanced_validation --db ...`). Frozen track has no Part I task 5 replay module, so it mirrors the existing `opportunity_validation.py` / `joint_validation.py` origin/cutoff conventions: evaluation 2026-12-01..2026-12-15, training 2025-11-01..2026-11-30, origin target date `T00:00:00+00:00`, conservative availability date + 1 day 12:00 UTC, 200 draws, max 300 evaluation cases, max 600 training cases, min 8 prior games/5 opponent games. Each feature group is fit separately plus a 70-field joint arm; ridge alpha selected on a chronological inner 20% validation block (alpha grid 1, 10, 100, 500, 2000; clip 6; train-only standardization/imputation; component metrics on same evaluation rows; rare-event Poisson P(1+)/P(2+) for stl/blk). Predeclaration constants are in `ADVANCED_VALIDATION`.

Predeclared gate: promote joint arm only with ≥100 paired evaluation cases, strictly lower mean joint FPTS CRPS and strictly lower mean strict beat Brier over frozen thresholds plus reference 22.0, and coverage50/coverage80 no more than 0.03 below default; ties/mixed keep default.

Sample:
- Training: 566 used / 600 selected (exclusions: playerAdvancedUnavailable 11, opponentAdvancedUnavailable 23; 179 dates, 327 players). Evaluation: 300 used / 300 selected (0 excluded; 13 dates, 212 players; matchupAppliedCases 300; evaluation team-changed cases 1).
- Evaluation feature cells missing 4/21,000 (0.019%); training 0/39,620. Evaluation states: observed 300, observed_zero 300, unavailable_from_provider 300, missing 4, imputed 0, unavailable_at_origin 0. Role tiers: heavy 99, rotation 107, limited 94.
- Training-only role priors: 33,377 feature rows through 2026-11-30. Thresholds `[10.45, 16.4, 19.8, 22.25, 22.0]` from 33,377 prior training games.

Baseline (default model, n=300): CRPS 3.07714, median MAE 4.31817, coverage50 0.50333/width50 7.65058, coverage80 0.82/width80 14.50885, meanStrictBeatBrier 0.10956, referenceStrictBeatBrier 0.07672.

| Arm | Alpha | Flds | CRPS (Δ) | Mean strict beat Brier (Δ) | Cov50 Δ / Cov80 Δ | Component MAE/RMSE Δ highlights | Rare events (P1/P2 Brier Δ) | Gate |
|---|---:|---:|---|---|---|---|---|---|---|
| `exposure_usage` | 500 | 22/22 | 3.10734 (+0.03020) | 0.10951 (−0.00005) | −0.00666 / −0.02667 | pts MAE +0.13243, RMSE −0.00943; tov MAE +0.03128, RMSE −0.03796 | — | fail |
| `playmaking` | 1 | 8/8 | 3.15509 (+0.07795) | 0.11223 (+0.00267) | −0.02000 / −0.04667 | ast MAE +0.08599, RMSE −0.00205 | — | fail |
| `rebounding` | 1 | 14/14 | 3.12620 (+0.04906) | 0.11022 (+0.00066) | −0.00666 / −0.04000 | reb MAE +0.09532/RMSE −0.00701; oreb +0.11019/−0.02116; dreb +0.05399/−0.01522 | — | fail |
| `shot_selection` | 2000 | 14/14 | 3.09212 (+0.01498) | 0.11004 (+0.00048) | −0.01000 / −0.02333 | fg3m MAE +0.09052/RMSE −0.00034; pts +0.17357/+0.07510 | — | fail |
| `defensive_matchup` | 1 | 12/12 | 3.06483 (−0.01231) | 0.10903 (−0.00053) | +0.01333 / −0.02000 | stl MAE +0.06362/RMSE −0.04012; blk +0.08973/−0.03802; tov +0.02858/−0.00684 | blk Brier1 +0.02122, Brier2 +0.00697; stl Brier1 +0.03148, Brier2 +0.00796 | **pass (group only)** |
| `joint` | 500 | 70/70 | 3.14236 (+0.06521) | 0.11150 (+0.00194) | −0.02333 / −0.04667 | pts MAE +0.21114/RMSE +0.14827; ast +0.07484/−0.01743; stl +0.07495/−0.03816; blk +0.09575/−0.02942 | blk Brier1 +0.02242, Brier2 +0.00827; stl Brier1 +0.03231, Brier2 +0.00929 | **fail** |

Decision and interpretation:
- `passingGroups: ["defensive_matchup"]` is a nominal exploratory group-level gate pass only. The candidate worsened stl/blk rare-event calibration (both P(1+) and P(2+) Brier/log scores), and the predeclared joint arm failed CRPS, strict beat Brier, and both coverage tolerances. Per the predeclared rule, **no candidate is promoted**; `promotedCandidate: null`, `decision: EXPLANATORY_ONLY_DEFAULT_KEPT`, `reason: JOINT_ARM_FAILED_PREDECLARED_GATE`, `defaultModelChangedByReplay: false`.
- Default model, matchup configuration, odds, snapshots, refresh behavior, Doubtful/Out zero, strict Lock-In `>`, Sleeper scoring bonuses, and pruning-off default remain unchanged.

## 6. Tests run

New offline tests in `fantasy_projections/test_advanced_stats.py` (14 tests, synthetic Parquet fixtures + temporary DBs, no network):

- advanced derivation/units/states/outage: source filtering (`002` + cutoff), zero-minute skip, zero-FGA observed zero, paired on-court denominators, provider availability flags, missing-PBP vs missing-possession behavior, provider disagreement, shot/rebound proxies, tracking unavailable states, definitions/unit completeness;
- schema migration/idempotency, compression (`ADV1`), metadata keys, audit all 13 cases, duplicate/correction revisions + as-of selection, prune dry-run default-off/opt-in, cutoff invariance (strict earlier, late rows ignored), trade spells/current-team-only aggregates/opponent resolution, zero vs missing vs imputed vs unavailable-at-origin states;
- explanatory lookup attach + JSON comparison default forecast unchanged, CLI actions (`definitions`, `probe`, `audit`, `lookup`, `team-rolling`, `prune`, `import`), main CLI `player-lookup` attach, refresh source not calling advanced prune/import, mismatched player/team tamper warning, absent-feature fallback and point-in-time local fallback, offline static probe payload;
- validation predeclaration/gate/ridge helpers and end-to-end small replay fit/eval separation.

Commands and results:

```text
python3 -m unittest fantasy_projections.test_advanced_stats -v
Ran 14 tests in 0.591s — OK

python3 -m unittest fantasy_projections.test_form fantasy_projections.test_projections fantasy_projections.test_advanced_stats -q
Ran 132 tests in 2.384s — OK
```

The 118 pre-existing tests (form, projections, refresh/lock-in/Sleeper/scoring behavior) and 14 new tests all pass. No plan file was edited or marked complete.

## 7. Shared schema, files, and integration handoff

- **Additive migration:** `service.connect()` now calls `advanced_stats.ensure_schema(db)` before commit, creating the two new tables/indexes if absent. Existing tables are untouched; schema version/version columns are present on every row.
- **Existing opportunity pipeline:** `opportunity_features`/`opportunity_validation.py`/`joint_validation.py` conventions are reused for origin/cutoff logic rather than duplicating replay logic where available. If Part I task 5's replay module is merged into the main line later, wire `advanced_validation.replay` or its case selection/calibration contract to that module while preserving the predeclared gate constants. For any historical replay, pass explicit training-only cohort role priors (`compute_cohort_rates` on `observationDate <= trainingEnd`); do not use full-season stored role priors during evaluation.
- **API/CLI handoff:** `service.attach_advanced_context` is opt-in on lookup responses only; `advancedContext` is explanatory-only and includes `featureVersion`, `source`, `provider`, `sourceRevision`, observation/availability timestamps, units/denominators, state labels, recent games, fallback, and unresolved tracking fields. Forecast/snapshot serialization is unchanged unless a caller requests lookup with form context. Future promotion requires adding an explicit, versioned candidate path with a frozen pre-evaluation fit; it must never alter default forecasts/odds unless the predeclared gate passes.
- **Storage handoff:** tables are additive and safe for repeated refresh/connect cycles; pruning remains an explicit operator command (`prune --before-date ... --apply`), never invoked by refresh. Raw PBP/possession feeds are not retained in the database; only compact compressed feature rows + metadata remain.

## 8. Limitations and next acquisition steps

1. **Tracking data blocker:** retry NBA Stats with a credentialed/reachable endpoint or alternate host/proxy, verify rate limits and licensed historical coverage by season, and only then add touches/passes/potential assists/rebound chances/closest-defender/shot-quality features with the same versioned contract and state labels.
2. **Rebound chances:** current rebound features are PBP missed-FGA proxies. Acquire actual rebound-chance tracking (and verify provider glossary/definitions) before renaming or claiming chance validation.
3. **PBP Stats:** retain bounded sample cross-checks; if used for bulk backfill, measure per-request latency/rate limits, confirm possession/rebound-opportunity fields in actual rows (currently absent from GameLog), and cache only compact derived features.
4. **Validation follow-up:** with larger tracking coverage, rerun the same chronological predeclared ablation on more evaluation cases/seasons; keep role pooling training-only and report component, joint FPTS CRPS, interval coverage/width, strict beat Brier, and rare-event P(P1+)/P(P2+) metrics. Any future candidate must pass the joint gate before touching defaults.
5. **Operational caveat:** stored role priors are import-season metadata; for historical replay always pass frozen training-only priors. Consider computing a point-in-time cohort prior per origin if stored priors are later exposed in predictive paths.

## 9. Temporary artifact cleanup

Measured JSON outputs (`import-summary.json`, `import-late.json`, `audit.json`, `validation.json`) and the temp SQLite DB copies plus downloaded raw PBP/possession/Parquet probe files lived under `/tmp/opencode/p1-t11-*` and were deleted after this report. No raw feeds or temp DB copies were placed in the track copy, main workspace, or frozen baseline.
