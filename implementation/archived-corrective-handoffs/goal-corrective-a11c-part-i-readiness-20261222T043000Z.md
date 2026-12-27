# A11c — Part I replay and prospective-readiness adapters

- **Assignment:** corrective goal **A11c** in [`plan/corrective-audit/data-readiness-and-part-i-replay.md`](../../../../plan/corrective-audit/data-readiness-and-part-i-replay.md)
- **Generated (UTC):** `2026-12-22T04:30:00Z` (`20261222T043000Z`)
- **Track (only writable area):** `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-a11c-20261221-022627`
- **Baseline (read-only):** `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-20261221-022627`
- **Pinned Python:** `/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python`
- **Track data symlink:** `data -> .../fantasy-projections-baseline-goal-corrective-20261221-022627/data` (read-only)
- **Unified patch against baseline:** `implementation/goal-corrective-a11c-patch-20261222T042815Z.diff`
  - SHA-256 `aaac9c3c6138f37b653ef756aad5e164561adbd535d34e902246526bad6e8762`, 273,802 bytes, 7 files changed / 6,110 insertions.
  - Contains `fantasy_projections/__main__.py`, `readiness.py`, `test_readiness.py` and `fixtures/a11c/{README.md,readiness_contract.json,readiness_summary.json,SHA256SUMS}` only; excludes `implementation/`, `data/`, caches, artifacts and temp files.
- **Status:** implementation, fixture tests, real restored-DB probes, replay-validation runs, scorecard expiry/reconstruction verification, integration-seam probes, shared fixture publication, report and patch complete in the isolated track. No merge, model/odds/default change, candidate activation, implicit refresh, pruning-default change or main/baseline/shared-data write was performed. Reviewer owns substantive comparative replays and release decisions.

## 1. Outcome summary

- Added a read-only readiness layer `fantasy_projections/readiness.py` (plus CLI `python -m fantasy_projections part-i-readiness` and standalone `python -m fantasy_projections.readiness`) that reports, separately, **engineering/fixture verification**, **genuine real restored-DB evidence**, **integration contract availability** and **missing-evidence blockers** for all Part I pending items.
- Added adapters that detect and consume the shared corrective contracts when integrated, with explicit labelled fallbacks when absent:
  - **A01a** PIT cutoff/availability/artifact validator (`validate_information_cutoff`, `resolve_cutoff`, `normalize_input_provenance`, `validate_artifact_cutoffs`).
  - **A02a** period/closing provenance seam (`periods`, `quarter-period-1`) and closing/quarter consumption checks.
  - **A03b** released-comparator provider classes/interface detection.
  - **A11a** calendar assignment labels (`boundary_assignment_source`; BKA provisional-only) and verified-calendar/actual-timing readiness.
  - **A11b** explanatory PBP-Stats/report-edition coverage provider detection and feature/report counts.
  - **A13a** origin-known revision resolution (`revision_store.RevisionResolver` / `appearance_rows_at`, `a13a-revision-store-1`).
  - **A14** report-edition history reader (`injury_report_history.coverage_report`) plus stored A11b payload and schedule-date gap accounting.
  - **A17a** result/scoring-evidence classifier (`result_evidence.classify_result` / `authoritative_grade`; authoritative-only counting).
  - **A18a** decision evidence shape (`lock_in` evidence fields, selection report, authoritative prospective eligibility, fixture/self-reported exclusion).
  - **A19a** game-set coverage (`game_sets`; partial/omitted/status-zero separation).
- Published versioned synthetic readiness contract fixture and the genuine baseline readiness summary under `fantasy_projections/fixtures/a11c/` and shared `fixtures/a11c/` with `SHA256SUMS` (checksum-verified).
- **Real restored baseline DB has zero real-evidence-ready items** for the pending Part I gates, with exact counts and blockers recorded. **No candidate is active and no default changed.**

## 2. Baseline, read-only verification and invariants

| Item | Value |
| --- | --- |
| Baseline DB | `.../baseline.../data/player-projections.sqlite3` |
| Size / SHA-256 | `77,225,984` bytes / `28b9d07a1a2c5fe6a1c858c5ba2374b116fd650cbea5a48286b108bc3926a1c7` (unchanged before/after; track DB symlink target also unchanged) |
| Baseline `BASELINE.json` / `MANIFEST.sha256` | `e07b5ce853b1218a3401e028777a3eeeb2229dedcb03ffd9f2ab563bef60ae1a` / `05a1100e64d639bfb805c05d0f00ef6da3c65a05b1153af01002c823c3d9092f` |
| Baseline tables (selected) | `appearances 42,546`, `appearance_revisions 70,010`, `appearance_coverage 42,546`, `team_games 3,224`, `snapshots 10`, `form_states 579`, `inputs 11`, `closing_evidence 0`, `player_advanced_features 0`, `team_advanced_features 0`, `opportunity_features 0`, `scorecard_inputs 0`, `scorecard_records 0`, `lock_in_decisions 0`, `lock_in_decision_results 0`, `schedule_revisions 0`, `matchup_week_boundaries 0` |
| Source scope | 7 files in patch (4 new, `__main__.py` additive CLI, `readiness.py`, `test_readiness.py`, fixture package); `README.md`, `usage.md`, `requirements.txt`, `plan/` unchanged |
| Invariants checked by report | `model.VERSION = quarter-role-closing-6`; `joint.DEFAULT_ENABLED = false`; `retention.resolve_retention_days(env={}) is None`; refresh policy user-requested only / refresh performed by readiness = false; Lock-In rule `FPTS > scoreToBeat` / ties lose; attainment operator `>=`; latest snapshot scoring `37f110a6426b573b`; no raw PBP rows in DB; no activation/default change |
| Baseline DB safety | Every DB probe/import/test used temporary copies under `/tmp/opencode/a11c-*`; all temp copies/logs removed after verification; baseline DB hash unchanged |

## 3. Implementation map

| File | Change |
| --- | --- |
| `fantasy_projections/readiness.py` (new) | Constants/requirements for Part I tasks 1/4/6/7/11/12/13/14 and prospective decisions; read-only SQLite helpers; contract matrix + shared-fixture checksum verifier; active contract consumers (`consume_pit_cutoff`, `consume_result_evidence`, `summarize_result_evidence`, `consume_decision_evidence`, `consume_game_set_coverage`, `consume_calendar_assignment`, `consume_revisions`); appearance/revision interval resolver; snapshot/saved-revision probes; per-item readiness builders; `_absence_scan` (pregame/verification-only scan with archive or injected report provider); `_lead_assessment`; `build_readiness_report`; JSON fixture loaders; CLI `main`. |
| `fantasy_projections/__main__.py` | Additive subcommand `part-i-readiness` with `--league`, `--roster`, `--now`, `--archive-dir`, `--shared-dir`, `--classify-sample`, `--output`. Read-only; never calls `service.refresh`. Existing commands/defaults unchanged. |
| `fantasy_projections/test_readiness.py` (new) | 16 tests: fixture hashes/shape; contract matrix + shared fixture mismatch/missing detection; consumer cases for A01a/A11a/A17a/A18a/A19a/A13a/A14; report invariants/read-only/no-refresh; prospective decision exclusions/dedup/game-set projection; lead requirements/timing/block boundaries; absence blocker + synthetic 30-team-game boundary; scorecard expiry/correction/threshold reconstruction on a restored copy; CLI/standalone entry points + DB unchanged; baseline restored-copy smoke test. |
| `fantasy_projections/fixtures/a11c/readiness_contract.json` | Synthetic-only (`a11c-readiness-fixture-1` / `a11c-readiness-contract-1`) status vocabulary, item requirements, contract dependency matrix, consumer cases (PIT cutoffs, result states, decision evidence classes, game-set coverage statuses, revision intervals, calendar labels, report-edition payload). |
| `fantasy_projections/fixtures/a11c/readiness_summary.json` | Real readiness summary (`part-i-readiness-summary-1`) generated on a restored baseline copy; exact counts/statuses/blockers/invariants/commands; explicitly not fixture evidence/performance/promotion. |
| `fantasy_projections/fixtures/a11c/README.md`, `SHA256SUMS` | Consumer rules, contract table, verification commands, hashes. |
| Shared publication | `.../fantasy-projections-goal-corrective-shared-20261221-022627/fixtures/a11c/{README.md,readiness_contract.json,readiness_summary.json,SHA256SUMS}` (same hashes); shared root and `fixtures/a11c` checksum verification passed. |

### 3.1 Readiness report shape

Top level: `schemaVersion=part-i-readiness-1`, `reportVersion=a11c-part-i-readiness-report-1`, `contractVersion`, `fixtureVersion`, `generatedAt`, `evidenceKind` (`real_restored_db_readiness_summary` for genuine probes; tests use `synthetic_test_fixture_db` to avoid mislabeling), `notFixtureEvidence`, `database` (path/size/sha256/tables/inputs/snapshots), `contracts` + `sharedFixtures`, `contractProbes`, `invariants`, `items` (9 items), `itemStatuses`, `replayReadiness`, `revisionResolver`, `resultEvidenceProbe`, `summary` (ready/pending items, unique evidence/integration blockers), `reproductionCommands`.

Each item reports: `task`, `title`, `status` (`READY_REAL_EVIDENCE` / `PARTIAL_REAL_EVIDENCE` / `ENGINEERING_VERIFIED_EVIDENCE_PENDING` / `BLOCKED_MISSING_SOURCE_EVIDENCE` / `BLOCKED_MISSING_CONTRACT`), `engineeringVerified`, `realEvidenceReady`, `evidenceKind`, `counts`, `requirements`, **separate** `evidenceBlockers` (external data) and `integrationBlockers` (dependency contract not integrated in that tree), `warnings`, `nextEligibleValidation`, `replayCommands`.

## 4. Real restored-DB readiness probe (baseline copy)

Command (pinned venv, thread caps, track cwd):

```bash
PY=/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
cp <baseline>/data/player-projections.sqlite3 /tmp/opencode/a11c-work/base.sqlite3
chmod u+w /tmp/opencode/a11c-work/base.sqlite3
$PY -m fantasy_projections --db /tmp/opencode/a11c-work/base.sqlite3 part-i-readiness \
  --league 1411448359499075584 --roster 7 --now 2026-12-22T02:45:00+00:00 \
  --archive-dir /tmp/opencode/a11c-archive \
  --shared-dir <shared-contract-dir> \
  --output /tmp/opencode/a11c-work/readiness.json
```

Result: completed read-only in **21.7 s**, report JSON 56 KB (compact summary fixture 60 KB); shared fixtures checked 19/19 (0 missing, 0 mismatched); DB hash unchanged; no refresh/activation/pruning.

### 4.1 Exact baseline coverage and blockers by Part I item

| Item | Real counts (restored baseline copy) | Engineering status | Real evidence status / blockers | Next eligible validation |
| --- | --- | --- | --- | --- |
| **Task 1 form replay** | Holdout `2026-12-16..2026-12-31`: played outcome rows `0`, distinct players `0`, dates `[]`, max appearance date `2026-12-15`, reason `NO_VERIFIED_OUTCOMES_IN_PRIMARY_HOLDOUT_WINDOW`; Lock-In decisions `0` (independent `0`, graded weekly `0`, single-game graded `0`), prospective sample insufficient | Fixture tests + holdout short-circuit verified; 6 pre-existing form replay tests pass | **Blocked**: `NO_VERIFIED_OUTCOMES_IN_PRIMARY_HOLDOUT_WINDOW`, `PRIMARY_UNTOUCHED_HOLDOUT_UNAVAILABLE`, `NO_REAL_RECORDED_DECISIONS`, `INSUFFICIENT_PROSPECTIVE_WEEKLY_EVENTS`, `INSUFFICIENT_PROSPECTIVE_DISTINCT_PLAYERS`, `INSUFFICIENT_PROSPECTIVE_INDEPENDENT_WEEKS`, `INSUFFICIENT_PROSPECTIVE_SINGLE_GAME`, `INSUFFICIENT_PROSPECTIVE_EVIDENCE`; gate outcome `INSUFFICIENT_SAMPLE_OR_UNTOUCHED_HOLDOUT_UNAVAILABLE` | Import genuine untouched holdout finals, then accumulate >=100 graded weekly verified real decisions, >=30 players, >=2 independent weeks, >=25 single-game graded, and rerun `form_replay` without relabeling retrospective blocks |
| **Task 4 scorecard** | Records `0`; inputs `0`; audit `0`; distribution evidence `0`; grid evidence `0`; thresholds `0`; expired draws `0`; pending finals excluded `598` (evaluation also `unmatchedFinals 598`, `statusZeroExcluded 15`); saved snapshot revisions `1029` across `2026-12-16..2026-12-27`; `matchupWeek` fallback; pruning default off (`resolve_retention_days(env={}) = None`; no-flag maintenance errors "pruning is off by default"; dry-run with `--retention-days 14` would expire `0`) | Expiry/correction/threshold reconstruction verified on a restored synthetic copy test (histogram regrade matches retained metrics; compact `threshold_stats` survives expiry; correction audit append-only); engineering fixture only | **Blocked**: `NO_SCORECARD_RECORDS`, `NO_SAVED_REVISION_FINAL_OUTCOMES`; `pruningDefaultOff true`, `expiredDraws 0` | After genuine finals for saved revisions arrive, run `update_scorecard`/`evaluate` without pruning; verify opt-in `--retention-days 14` only on a restored copy and confirm grade/histogram/threshold consistency |
| **Task 6 absence pilot** | Archive pregame scan (fresh 2026-12-22 archive): 382 completed games, 764 team-games, 339 games/604 team-games with report before origin, 43/160 unknown; 24,953 report rows, 13,243 eligible before origin, 11,710 after; reportedOut 2,124 (2,081 known members, 28 no prior history, 15 mismatch), withdrawn 7, notReported 10,644, high-usage eligible **383 cases / 255 team-games / 206 games**; verification 383 high-usage cases (verified DNP 33); holdout 79 games/158 team-games, 122 covered/36 unknown, 100 designated cases, 65 team-games; holdout verified-DNP confirmed any high-usage **3 team-games** (strict all **0**); gate reason **`INSUFFICIENT_HOLDOUT_SAMPLE`**; report-edition payloads stored `0`, schedule dates `162`, missing `162` | Separation/hooks/tests implemented; bounded and full predeclared-draws replays run; candidate inactive | **Blocked**: `INSUFFICIENT_HOLDOUT_SAMPLE`, `MISSING_HISTORICAL_REPORT_EDITION_SERIES`, `REQUIRES_REPORT_EDITION_SNAPSHOTS_AND_FORECAST_ARTIFACT_INJECTION`; needs A14 report-edition snapshots, forecast-artifact injection (`baseline_forecast` hook), and >=30 verified holdout team-games | Inject origin-known historical report editions (`A14 absence_report_provider` once series exists), production-equivalent forecasts via `baseline_forecast`, schedule/history hooks; rerun full predeclared gate on untouched block |
| **Task 7 joint simulator** | Current appearances: rows `42,546`, played `35,084`, quarter `34,926`, periodCounts `34,926`, periodEvidence `0`, closing `0`; revisions `70,010` (quarter `69,852`, periodCounts `0`, periodEvidence `0`, closing `0`); origin-known periodCounts at replay origins: `2026-11-30` `0`, `2026-12-01` `0`, `2026-12-02` `0`, `2026-12-15` `0` (only `2026-12-17 10:27Z` and later show `34,926`); closing evidence rows `0`; verified Sleeper boundaries `0`/actual tipoffs `0` | Joint channel tests pass; default disabled; real joint replay ran (see §6.4): cases `622`, players `323`, dates `12`, `jointAppliedCases 0`, gate not passed | **Blocked**: `NO_ORIGIN_KNOWN_PERIOD_COUNTS_AT_REPLAY_ORIGINS`, `NO_CLOSING_EVIDENCE`, `NO_VERIFIED_SLEEPER_MATCHUP_CALENDAR`, `CORRECTED_REPLAY_REQUIRES_ORIGIN_KNOWN_PERIOD_BACKFILL`; integration blockers A01a/A02a/A13a/A11a absent in baseline | Obtain verified origin-known period/revision evidence (known_from <= replay origins) or version a later replay cohort using origins on/after observation time; rerun joint replay with periodCounts; candidate stays inactive |
| **Task 11 advanced** | `player_advanced_features 0` (default `advanced-box-pbp-1` `0`); `team_advanced_features 0`; `opportunity_features 0`; raw PBP tables absent (`0` rows retained); no advanced metadata keys; report-edition payloads `0` | Existing advanced/audit tests pass; readiness adapter detects A11b when present; real A11b seam import tested in temp tree (§5.2): 9,541 explanatory rows, default version 0 | **Blocked**: `PLAYER_ADVANCED_FEATURES_EMPTY`, `DEFAULT_ADVANCED_FEATURE_VERSION_EMPTY`, `TEAM_ADVANCED_FEATURES_EMPTY`, `OPPORTUNITY_FEATURES_EMPTY`, `TRACKING_FIELDS_UNAVAILABLE_FROM_PROVIDER`; raw PBP policy temporary only | Import verified team-level advanced/opportunity sources under distinct feature versions with observed availability; explanatory rows remain explanatory-only; tracking needs NBA Stats/verified feed |
| **Task 12 closing** | `closing_evidence 0`; closing appearance rows `0`; periodEvidence rows `0`; periodCounts on revisions `0`; closing model input key `closing_model:closing-scenario-1` only; no candidate activation | Closing/replay tests pass; A02a seam real archive import tested in temp tree (§5.1): 1,654 evidence rows (1,648 reconciled/6 rejected), closing rows 35,820, periodEvidence 35,980, quarter verified 35,931, count verified 35,045/partial 900/rejected 35; profile consumes quarter/periodCounts/closingModel; joint candidate applied true | **Blocked**: `NO_CLOSING_EVIDENCE`, `NO_CLOSING_ROWS_ON_APPEARANCES`, `NO_PERIOD_EVIDENCE_ROWS`, `NO_PERIOD_COUNTS_ON_REVISIONS`; integration blockers A02a/A13a absent in baseline | Run normal user-requested archive import/refresh with local archive on restored copy; verify closing/profile consumption and rerun role validation; keep raw PBP temporary |
| **Task 13 thresholds** | Saved snapshots `10`; scorecard revisions `1029`; forecastBasis `assumes_playing 1002`, `official_status_zero 27`; rows with `_draws 1002`; rows with `_minutesDraws 0`; rows with `thresholdStats 0`; graded scorecard records `0`; scorecard inputs `0`; persisted threshold evidence `0`; reliability `insufficient_observations` (min 30 per threshold) | Threshold tests pass; real explicit refresh on restored copy (§6.3) produced 3,395 forecast rows with `_draws`+`_minutesDraws`+`thresholdStats`, 1,146 scorecard inputs with non-null `threshold_stats`, lookup minutes attainment available (`25: 0.984375`, `30: 0.721875` for player 1630700) | **Blocked**: `NO_GRADED_SCORECARD_RECORDS`, `NO_SCORECARD_INPUTS`, `SAVED_FORECAST_MINUTES_DRAWS_MISSING`, `NO_PERSISTED_THRESHOLD_EVIDENCE`, `RELIABILITY_BELOW_MINIMUM_30`; baseline lookup reports `minutes.coverageReason=MINUTES_DRAWS_NOT_SAVED` | Future user-requested refresh persists minutes draws; after finals arrive grade >=30 observations/threshold; verify expiry reconstruction only on restored copies with opt-in pruning; strict Lock-In rule remains separate |
| **Task 14 lead-time** | Saved revisions considered `1029`; `officialStatusZeroExcluded 27`; `unmatchedFinals 1002`; selected cases `0`; buckets `nearTip 0 / twoToFourDays 0 / fivePlusDays 0`; revision issue/grading timing all `scheduled_fallback`; verified timing coverage `0%`; schedule revisions `0`; lead artifact stored `false`; candidate inactive/pooled baseline | Lead calibration tests pass; real diagnostic replay ran (§6.5): fit 593 / tune 270 / holdout 312 cases (104 per bucket, 13 dates, weeks 7–9), 0% verified timing, strict pools `pooled_fallback`/`UNVERIFIED_LEAD_TIMING`, gate failed closed | **Blocked**: `NO_SAVED_PROSPECTIVE_OUTCOMES`, `INSUFFICIENT_HOLDOUT_CASES`, `INSUFFICIENT_HOLDOUT_BUCKET_nearTip`, `...twoToFourDays`, `...fivePlusDays`, `INSUFFICIENT_HOLDOUT_BLOCKS`, `VERIFIED_TIMING_COVERAGE_BELOW_80_PERCENT`, `POOLED_BASELINE_ACTIVE_CANDIDATE_INACTIVE` | Wait for saved-revision outcomes with verified actual timing; require >=150 cases, >=40/supported bucket, >=4 weeks (or 6 dates), >=80% verified timing overall/per bucket before predeclared gate; diagnostic replay never activates candidate |
| **Prospective decision evidence** | `lock_in_decisions 0`, `lock_in_decision_results 0`, evidence tables absent/not migrated; authoritative prospective eligible `0`, self-reported/fixture/excluded `0`; sample insufficient | A18a/A19a/A17a adapters verified against fixtures and seam probes; fixtures never counted | **Blocked**: `NO_REAL_RECORDED_DECISIONS`, `INSUFFICIENT_PROSPECTIVE_EVIDENCE`; integration blockers A18a/A19a/A17a absent in baseline | Record genuine decisions with honest claimed/actual times; attach only independently dated authoritative evidence observed before cutoff; never import shared fixtures/self-asserted labels |

### 4.2 Normal routes run on a restored copy (read-only/isolated temp)

Commands used (temp copy `/tmp/opencode/a11c-work/routes.sqlite3`; equivalent paths in main after integration):

```bash
$PY -m fantasy_projections --db <restored.db> scorecard --league 1411448359499075584 --roster 7
$PY -m fantasy_projections --db <restored.db> evaluate --league 1411448359499075584 --roster 7 --threshold 22
$PY -m fantasy_projections --db <restored.db> player-lookup --league 1411448359499075584 --roster 7 --player 1630700 --as-of 2026-12-17T10:27:02+00:00
$PY -m fantasy_projections --db <restored.db> player-history --league 1411448359499075584 --roster 7 --player 1630700 --last-n 10 --window teamGames
$PY -m fantasy_projections --db <restored.db> lock-in list --league 1411448359499075584 --roster 7
$PY -m fantasy_projections --db <restored.db> closing-audit
$PY -m fantasy_projections --db <restored.db> schedule show --league 1411448359499075584
$PY -m fantasy_projections.advanced_stats lookup --db <restored.db> --player 1630700 --as-of 2026-12-17T10:27:02+00:00 --date 2026-12-17
$PY -m fantasy_projections --db <restored.db> maintenance --league 1411448359499075584 --roster 7 --retention-days 14 --dry-run
```

Observed:
- `scorecard`: `recordCount 0`, `drawsStatus available`, `drawsComplete true`, `expiredDraws 0`, `expiredDrawInputs 0`, `pendingFinalsExcluded 598`, `statusZeroExcluded 15`, `models []`.
- `evaluate`: `metricsStatus available`, `models []`, `expiredDraws 0`, `pendingFinalsExcluded 598`, `statusZeroExcluded 15`, `customThreshold.status available`, `evaluable false`, `brier null` (no graded records; expiry `0`).
- `player-lookup`: succeeded against latest baseline snapshot (`issued 2026-12-17T10:27:02+00:00`, model `quarter-role-closing-5`, scoring `37f110a6426b573b`); 6 games returned; every game had `thresholdStats.version threshold-stats-1`, `operator >=`, `coverage partial`, fpts available, minutes unavailable with `MINUTES_DRAWS_NOT_SAVED`.
- `player-history`: `thresholdStats` `threshold-history-1`, basis `actual_played_appearances_and_verified_team_games`, operator `>=`, scoring `37f110a6426b573b`, appearance sample 10, team-game sample 10, outcomes `played 10`, `verifiedDnp 0`, `missingFinal 0`, coverage available; FPTS thresholds `20: 5/10`, `22: 4/10`, `25: 1/10`, `30: 0/10`.
- `lock-in list`: 0 decisions, rule `FPTS > scoreToBeat`, tie rule strictly greater/ties lose, sample sizes all 0.
- `closing-audit`: `featureVersion closing-features-3`, `closingVersion closing-scenario-2`, 0 evidence rows, 0 closing appearance rows; latest snapshot 2,655 forecast rows all `noClosingOutputRows` with `CLOSING_HISTORY_UNAVAILABLE`.
- `schedule show`: saved schedule 1,230 regular games/25 weeks (readiness), `schedule_revisions 0`, `matchup_week_boundaries 0`, boundaries unverified fallback.
- `advanced_stats lookup` default: `available false`, `featureVersion advanced-box-pbp-1`, `explanatoryOnly true`, `affectsDefaultForecast false`, `recentGames []`.
- Opt-in maintenance dry-run: `dryRun true`, `applied false`, `wouldExpireInputs 0`, `wouldExpireDrawBytes 0`; without flag: exit 1, error `"maintenance requires --retention-days N or FANTASY_PROJECTIONS_SCORECARD_RETENTION_DAYS; pruning is off by default"`.
- `player-lookup` after A11b import byte-identical to baseline copy (`SHA-256 45f9e61dde077c8f2a6082aa94c90b05035dbd21608646f39ec55f3a8ca03155` both; no `advancedContext`).

## 5. Integration-seam verification (isolated temp trees; not merged main)

Individual completed dependency patches were applied alone to fresh baseline copies under `/tmp/opencode/a11c-integ/<assignment>` with our readiness module/fixtures copied in (all 9 applied cleanly individually; no dependency patch was merged into the track/main). Empty-DB contract probes confirmed each module integrated individually (`A01a`, `A02a`, `A11a`, `A11b`, `A13a`, `A14`, `A17a`, `A18a`, `A19a`) with no module errors, and active probes consumed them:

### 5.1 A02a period/closing seam with real archive import

Fresh public Parquet archive downloaded 2026-12-22 to `/tmp/opencode/a11c-archive` (12 files; hashes in §8); `service._import_archive(db, (2026,2027), now=2026-12-21T12:00:00+00:00, archive_dir, offline=True, same_day_finals=set())` on restored baseline copy in temp A02a tree completed in **16.95 s**:
- Current `appearances 43,615`, played `35,980`, quarter rows `35,931` (verified 35,931 / rejected 49), periodCount `35,945` (verified 35,045 / partial 900 / rejected 35), periodEvidence `35,980`, closing rows `35,820`, date range `2025-10-21..2026-12-20`, knownFrom max `2026-12-21T12:00:00+00:00`.
- Revisions `105,094` (quarter rows 104,778; periodCount rows `34,926`), `closing_evidence 1,654` (`reconciled 1,648`, `rejected 6`).
- Readiness on imported DB: task12 blockers cleared (`closingRows 35,820`, `periodEvidenceRows 35,980`, `closingEvidence 1,654`); task7 **still** blocked with `NO_ORIGIN_KNOWN_PERIOD_COUNTS_AT_REPLAY_ORIGINS` (origin counts at 2026-11-30/12-01/12-02/12-15 are all `0`; newly imported rows are known at 2026-12-21T12:00Z and cannot be backdated to earlier replay origins).
- Profile consumption evidence (`EvidenceIndex.evidence` + `model.make_profile` for player `1629021`, team `1610612751`, target `2026-12-21`): old origin `2026-12-21T11:59:59Z` 60 history rows/52 quarter/52 counts/0 evidence/0 closing, no closingModel; new origin `2026-12-21T12:00:00Z` 62 rows/55 quarter/55 periodCounts/55 periodEvidence/54 usable closing rows, `countParameters` all six (`ast, blk, dreb, oreb, stl, tov`), `closingModel` present. `model.forecast` with explicit `joint_config` (`countStats` six) reported `jointSimulator.appliedToProjection true`, `defaultEnabled false`, `reason JOINT_RANK_REORDER_APPLIED`; `closingScenarios` reported `version closing-scenario-2`, `available true`, `closeDonorGames 20`, `lopsidedDonorGames 34`, `structuredDrawShare 1.0`, `probabilityClose null` in the isolated call (no closing probability context passed; production refresh computes it via `fit_close_model`/`pregame_close_probability`).
- `period_audit` CLI/service works on the imported copy; raw Parquet kept temporary only and will be removed.

### 5.2 A11b advanced/report seam with real sources

Temp A11b tree on restored copy: `python -m fantasy_projections.source_coverage all --db <tmp> --output <manifest>` completed in **6 s**:
- `player_advanced_features 9,541` (`advanced-pbpstats-cache-1`, 9,530 distinct pairs, 139 players, 1,537 games, 2025-10-21..2026-12-13, observed/available 2026-10-29..2026-12-15, 11 conflicting pairs as extra revisions); default `advanced-box-pbp-1 = 0`; `team_advanced_features 0`; `opportunity_features 0`; `inputs 14` incl. two advanced metadata keys and report-edition payload `source_coverage:a11b:report_edition:nba-injury-report-772ec8c430f773a1`.
- Readiness task11 counts show 9,541 explanatory rows, default empty, team/opportunity empty, tracking unavailable; report-edition probe shows 1 payload stored (`editionIssueDates ['2026-11-16']`, payload report dates `['2026-11-16','2026-11-17']`, schedule dates 162, **161 missing**).
- `advanced_stats lookup --version advanced-pbpstats-cache-1` for player `1630700` as-of `2026-12-17T10:27:02Z` returns `available true`, `explanatoryOnly true`, `affectsDefaultForecast false`, provider `pbp_stats_cache`, source `api.pbpstats.com/get-game-logs/nba+cache`, 5 recent games (latest `0022600348` 2026-12-12, availableFrom `2026-12-15T05:40:20+00:00`), observed values (`plusMinus -14.0`, `fga 7`, `fgm 1`, `fg3a 1`, `fta 2`, `reb 4`, `ast 3`, `stl 5`, `tov 1`, `minutes 27.317`, `offRtg 94.643`, `defRtg 113.559`, `netRtg -18.916`, `usgPct 14.286`, `onCourtTotalPoss 115`, `efgPct 14.286`, `tsPct 12.69`), `missingFields []`, tracking fields in `unavailableFields`.
- Default `player-lookup` on imported DB is byte-identical to baseline copy (`45f9e61d...`); no `advancedContext` because default version has 0 rows.

### 5.3 A17a/A01a/A11a/A13a/A14b/A18a/A19a seam consumption

- **A17a** temp tree readiness with `--classify-sample 100` classified 100 real restored-DB appearance rows through `result_evidence.classify_result`: `verified_played 83`, `verified_dnp 17`, authoritative `0` (reasons `DISCIPLINE_UNVERIFIED_REQUIRED 20`, `DOCUMENTED_NONAPPEARANCE_STATUS 17`); classifier version `result-evidence-1`; contractProbe integrated.
- **A01a**: `consume_pit_cutoff('2026-11-15', '2026-12-01T00:00:00+00:00', target_date='2026-12-01')` valid via shared validator; `'2026-11-16'` against noon origin rejected with strict `boundary < origin` leakage error.
- **A11a**: labels via shared `boundary_assignment_source`: BKA unverified -> `bka_league_week_span_provisional` (provisional true), Sleeper verified -> `sleeper_matchup_boundaries` (verified true), other provisional -> `sleeper_matchup_boundaries_provisional`.
- **A13a**: `consume_revisions` on restored baseline through `revision_store.appearance_rows_at`: integrated true, version `a13a-revision-store-1`; origin `2026-12-15T00:00Z` rows 42,546/played 35,084/quarter 34,926/**periodCounts 0**/closing 0; origin `2026-12-17T10:27:02Z` periodCounts 34,926.
- **A14b**: migrated empty restored copy `coverage_report` returned full coverage keys (editions 0, teamSubmissions 0, schedule dates 162, missing 162); readiness probe integrated true, providerError null. (Combined A11b payload -> A14b sync requires both patches integrated; A14b track report verifies that seam.)
- **A18a**: `decision_selection_report([])` returns selection rule version `lock-in-decision-selection-1`, total/distinct/duplicates 0; evidence version `lock-in-decision-evidence-1`.
- **A19a**: `consume_game_set_coverage` with real `game_sets` provider: integrated true, `contractComplete true`, schema `lockin-game-set-coverage-1`, partial status and usable fields preserved (`usableGameIds ['g1']`).
- **A03b** empty-DB probe reports integrated provider classes when its patch is present; fixture stub is non-production.

## 6. Replay validation runs on restored copies (real data; no write)

All replay commands ran on restored temp copies under `/tmp/opencode/a11c-work/` with pinned venv/thread caps; baseline DB untouched.

### 6.1 Form replay (task 1) — holdout short-circuit

```bash
$PY -m fantasy_projections.form_replay --db <restored.db> \
  --league 1411448359499075584 --blocks primary_untouched_holdout \
  --output <form-holdout.json>
```
Completed in **5.9 s** (holdout only; substantive retrospective comparison replay remains reviewer-owned and was not run by A11c): `predeclaration.sha256Matches false` in the isolated track because the baseline root lacks `implementation/part-1-task-1-predeclaration-20261219-180746.md` (same pre-existing failure as baseline tests; main/integration path has the file); holdout evidence `playedOutcomeRows 0`, `available false`, reason `NO_VERIFIED_OUTCOMES_IN_PRIMARY_HOLDOUT_WINDOW`; prospective `decisionCount 0`, `sample.sufficient false`, blocker `INSUFFICIENT_PROSPECTIVE_EVIDENCE`; block `primary_untouched_holdout` unavailable; gate outcome `INSUFFICIENT_SAMPLE_OR_UNTOUCHED_HOLDOUT_UNAVAILABLE`, blockers `["PRIMARY_UNTOUCHED_HOLDOUT_UNAVAILABLE:NO_VERIFIED_OUTCOMES_IN_PRIMARY_HOLDOUT_WINDOW"]`; no candidates passed. Retrospective blocks are not labeled untouched.

### 6.2 Absence pilot (task 6) — full predeclared draws

```bash
$PY -m fantasy_projections.absence_pilot --db <restored.db> \
  --archive-dir /tmp/opencode/a11c-archive > <absence.json>
```
Completed in **31 s** with predeclared `drawsPerForecast 96`, version `pooled-absence-pregame-2`, archive `2026-12-22` snapshot: pregame designated cases `383`, games `206`, team-games `255`, recipient rows `4,426`, gradeable played teammate rows `2,736` (255 team-games); holdout graded rows `689` (65 team-games), overall holdout rows `1,701` (adjusted 689); holdout verified-DNP confirmed any high-usage rows `28` across **3 team-games**, strict all `0`; gate `passed false`, `promotedCandidate null`, `candidateActive false`, `defaultModelChangedByReplay false`, reason **`INSUFFICIENT_HOLDOUT_SAMPLE`** (min 30, observed 3); holdout coverage: 79 games/158 team-games, 122 with report before origin/36 unknown source coverage, 100 designated cases, 65 designated team-games, 36 unknown; provenance `archive_injury_report` / `archive_player_game_status`, schedule source saved inputs with 0 schedule revisions; holdout arm CRPS current `4.65242`, role average `6.29447`, pooled candidate `4.73538` (underpowered gate subset 28 rows/3 team-games; no promotion). A bounded diagnostic run (`--draws 16 --max-overall-cases 20`, 20 s) produced the same gate reason/sample; full run above is the recorded result.

### 6.3 Explicit user-requested refresh on restored copy (task 13 readiness path)

No implicit refresh was triggered by readiness or any probe. One explicit offline refresh was run on a separate restored copy:

```python
service.refresh(db, "1411448359499075584", "aetherxt", offline=True, roster="7",
                now=datetime(2026, 12, 21, 12, 0, tzinfo=timezone.utc))
```
Completed in **440.27 s** (single-threaded): snapshots `10 -> 11`; latest snapshot `issued 2026-12-21T12:00:00+00:00`, `modelVersion quarter-role-closing-6`, `scoringVersion 37f110a6426b573b`, `dataThrough 2026-12-15`, `currentWeek 10`; forecast rows `3,395` (all `assumes_playing`), all `3,395` rows carry `_draws` (320), `_minutesDraws` (320) and `thresholdStats`; stored threshold coverage available (fpts + minutes). `scorecard` after refresh: records `0`, draws available, pending finals excluded `715`, status-zero excluded `15`, expired draws `0`; `scorecard_inputs 1,146`, all with non-null `threshold_stats`, `0` expired; pruning default off (`None`); `player-lookup --as-of 2026-12-21T12:00:00Z` shows 6 games with `thresholdStats.coverage available`, minutes thresholds `25: 0.984375`, `30: 0.721875` for player `1630700` (vs baseline `MINUTES_DRAWS_NOT_SAVED`). No default model/scoring/odds/promotion changed; raw PBP was not involved.

### 6.4 Joint simulator replay (task 7)

```bash
$PY -m fantasy_projections.joint_validation --db <restored.db>
```
Completed in **101 s** with default `evaluationStart 2026-12-02`, `evaluationEnd 2026-12-15`, draws 96, max selection 720: sample `cases 622`, `dates 12`, `players 323`, `selectedBeforeMinimumHistory 651`, `jointAppliedCases 0`, `blendAppliedCases 0`, exclusions `INSUFFICIENT_ORIGIN_HISTORY 27`, `TEAM_CHANGED_OR_ROSTER_UNAVAILABLE 2`; per-date chronological origins used; `calibrationConfigSource uncalibrated_fallback`; arms current/countOnly/joint/blend all `n 622`, CRPS `5.49495`, mean strict beat Brier `0.11535`, paired deltas `0`; all gates `passed false` reason `DOES_NOT_STRICTLY_IMPROVE_BOTH_PRIMARY_METRICS`; `gateDecision.promotedCandidate null`, `defaultModelChangedByReplay false`, reason `DEFAULT_KEPT_NO_CANDIDATE_PASSED_BOTH_PRIMARY_METRICS`. This confirms the task-7 blocker: origin-known period evidence is absent at the replay origins (`jointAppliedCases 0`), so the corrected replay with periodCounts awaits origin-known revisions; candidate stays inactive.

### 6.5 Lead-time calibration replay (task 14)

```bash
$PY -m fantasy_projections.lead_calibration_replay --db <restored.db> \
  --max-per-date 8 --draws 96 --bootstrap-resamples 1000 > <lead.json>
```
Completed in **15 s**: `status diagnostic_non_authoritative`, `productionCandidateActivated false`, `productionModelVersion quarter-role-closing-6`, diagnostic `quarter-core-diagnostic`, scoring `37f110a6426b573b`; design outcome window `2026-10-20..2026-12-15`, fit through `2026-11-15`, tune `2026-11-16..30`, holdout `2026-12-01..15`, 424 selected outcomes; cases fit `593`, tune `270` (66 excluded before artifact availability), holdout `312`; holdout distinct outcomes `104`; buckets fit outcomes `204/197/192` (all fit-supported), holdout buckets `104/104/104`, 13 dates, weeks `{7,8,9}` (3 blocks), verified timing coverage **0%** overall and per bucket; strict predeclared arm all buckets `pooled_fallback`, `fitSupported true`, `verifiedTimingSupported false`, fallback `UNVERIFIED_LEAD_TIMING`; strict tuning `mode pooled`; diagnostic release gate `passed false` blockers `EVIDENCE_NOT_AUTHORITATIVE_SAVED_HOLDOUT`, `HOLDOUT_NOT_UNTOUCHED`, `CORRECTED_TASK5_REPLAY_HARNESS_PENDING`, `HOLDOUT_BLOCKS_BELOW_MINIMUM`, `VERIFIED_TIMING_COVERAGE_BELOW_MINIMUM:overall`, `CANDIDATE_APPLIED_TO_SPARSE_OR_UNVERIFIED_BUCKET`, `NO_SUPPORTED_BUCKET_CRPS_IMPROVEMENT`, `INTERVAL_50_COVERAGE_OUT_OF_RANGE:overall`, `INTERVAL_50_WIDTH_WORSE_THAN_POOLED:overall`. Saved revisions cohort from the restored store has 0 eligible cases (1029 revisions: 27 status-zero, 1002 unmatched finals). No activation.

### 6.6 Role / opportunity / weekly probes

- `role_validation --start 2026-12-01 --end 2026-12-15` completed in **109 s**: 120 cases, 120 draws, `closingFeatureAppearancesInHistory 0`, `closingFitAvailable false`, HMM per-origin refit on 13 dates, release gate `passed false`, `promotedCandidate null`, `defaultModelChangedByReplay false`, reason `CANDIDATE_DOES_NOT_IMPROVE_CURRENT_RELEASE_GATE`, decision `KEEP_DEFAULT_MODEL`.
- `opportunity_validation` exited 0 immediately: `status unavailable`, reason `No opportunity_features rows found. Extract archive features into a temporary database first.`
- `weekly_validation` was attempted but did not complete within a 90 s bounded probe (no result claimed); it is not a substitute for A19a/A19b weekly comparators or reviewer replays.

### 6.7 Scorecard expiry/correction/threshold reconstruction verification

`test_scorecard_expiry_correction_and_threshold_reconstruction` (engineering fixture verification, **not real evidence**) creates a restored temp DB via `service.connect`, inserts a synthetic snapshot with FPTS/minutes draws and threshold stats plus a synthetic final, and verifies:
- `update_scorecard` writes 1 record and compact `threshold_stats` with both fpts and minutes thresholds;
- default pruning is off (`resolve_retention_days(env={}) is None`), dry-run maintenance writes nothing;
- opt-in `run_maintenance(retention_days=14, dry_run=False)` expires 1 input, preserves `threshold_stats` byte-for-byte, sets `drawsStatus partial_draws_expired`, `expiredDrawInputs 1`;
- `scorecard` and `evaluate` agree on CRPS/median MAE after expiry (histogram reconstruction), minutes attainment coverage remains available with unchanged threshold probabilities, and `thresholds.forecast_view_statistics` reconstructs both families from compact evidence;
- appending a corrected final and re-running `update_scorecard` adds audit rows and updates actual FPTS append-only (historical grade retained);
- readiness report on the synthetic copy is labelled `evidenceKind=synthetic_test_fixture_db` (`notFixtureEvidence false`) and shows `pruningDefaultOff true`.

Baseline real copy has 0 scorecard records/0 expired draws; opt-in dry-run reports `wouldExpireInputs 0`; no-flag maintenance errors as documented in §4.2.

## 7. Tests, compile and patch verification

All commands with pinned venv and `OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2`, track cwd, `PYTHONPATH=.`:

- `python -m py_compile fantasy_projections/readiness.py fantasy_projections/test_readiness.py fantasy_projections/__main__.py` — passed.
- Targeted: `python -m unittest fantasy_projections.test_readiness -v` — **16 tests OK** (13.2 s), including fixture checksum, contract consumption, CLI/read-only/no-refresh, expiry/reconstruction, baseline restored-copy smoke.
- Full suite (18 `test_*.py` modules): **483 tests ran in 53.5 s; 1 failure + 1 error**, both pre-existing baseline/environment issues unrelated to A11c:
  - `test_ml_components_real.RealComponentsIntegrationTests.setUpClass` — missing copied Part II fitted artifacts under track `implementation/artifacts/part2/...`.
  - `test_form_replay.ReplayRunnerTest.test_run_replay_short_circuits_unavailable_holdout_without_fitting` — `predeclaration.sha256Matches false` because isolated baseline root lacks the task-1 predeclaration markdown.
  - Remaining 481 tests passed (including all 16 A11c tests and existing form/scorecard/threshold/lead/projection tests).
- Patch apply verification: `patch -p1 < implementation/goal-corrective-a11c-patch-20261222T042815Z.diff` on a clean writable baseline `fantasy_projections/` copy applied cleanly; `diff -rq` against track sources reported no differences; `py_compile` passed; `ReadinessContractConsumerTest` 9 tests OK.
- Fixture checks: `cd fantasy_projections/fixtures/a11c && sha256sum -c SHA256SUMS` all OK; shared root `cd <shared> && sha256sum -c SHA256SUMS` 19/19 OK (existing files preserved); `cd <shared>/fixtures/a11c && sha256sum -c SHA256SUMS` all OK.
- Baseline integrity: baseline DB SHA-256 `28b9d07a...` unchanged; baseline `BASELINE.json`/`MANIFEST.sha256` hashes unchanged; track `data/player-projections.sqlite3` hash matches baseline (read-only symlink). Temp files under `/tmp/opencode/a11c-*` removed after verification.

## 8. Fixtures, archive evidence and hashes

### 8.1 Track/shared fixture package (`fixtures/a11c/`)

| File | SHA-256 | Notes |
| --- | --- | --- |
| `README.md` | `14bdaa76f4507d5ee03060855dd5a1bb4d852116bed3fd822b63c8d635285d00` | Consumer rules and contract table |
| `readiness_contract.json` | `06a292a8f8d8033774f18628c425b104ad6c6028e8e529827920f66d5ecae8c6` | Synthetic contract fixture (`a11c-readiness-contract-1` / `a11c-readiness-fixture-1`) |
| `readiness_summary.json` | `e86c5dce404fc5faafe7df3266c12418bf24d6534031ea054faba352b6ee3e28` | Real baseline restored-copy readiness summary (`part-i-readiness-summary-1`) |
| `SHA256SUMS` | `3f3a64e223f732d55d41b08e3697e80f4adeb7ae08a74ddd095827a2f0e582ee` | Lists the three files above; verified locally and in shared `fixtures/a11c/` |

### 8.2 Temporary public Parquet archive used for real absence/A02a probes (downloaded 2026-12-22; deleted after verification)

| File | SHA-256 |
| --- | --- |
| `fantasy-player_game_logs-2026.parquet` | `df9cd24ad752c306a08ef2dbd7bd9160335db507b96efa9ce1650d951392f801` |
| `fantasy-player_game_status-2026.parquet` | `7d4da8ad7858d39c8f1e0f270f09e7b78558666d432521f6a827dcf154b1867f` |
| `fantasy-game_rotations-2026.parquet` | `8c9038a633280c072d7dfbc004f5005210811c6a0883e32e00d6a16dd4796b44` |
| `fantasy-game_events-2026.parquet` | `a13278165201500e99bfcdc4bbb54ee7dbf9e0cfc8e1b166e7e15d60ef770490` |
| `fantasy-injury_report-2026.parquet` | `51be2de52c60a6a5fcc7754c31679825c8bc0a330e6d70ee02add7fa36329949` |
| `fantasy-team_game_logs-2026.parquet` | `78cb539ad03d9facac58837f0d1938e734fcd62b35d6e5f86206a570c645b2e3` |
| `fantasy-player_game_logs-2027.parquet` | `aea4a6d2bab5ee05ac254db83264af00be9bbaa48f0ffd0a6f86bdf7597ccbe5` |
| `fantasy-player_game_status-2027.parquet` | `eacbd38fcaa881425b78bb2634cea4b2a19ed587f46e83bc939c10cbb29156e2` |
| `fantasy-game_rotations-2027.parquet` | `0e2810afd48c7fa187a0f26906236e205dfa677ca828f57a46b3fe8b5dd2cfaa` |
| `fantasy-game_events-2027.parquet` | `83de88bd3658a2b98855694ef6ccbc2c106b730ecf17ce4a62ba29060060b72a` |
| `fantasy-injury_report-2027.parquet` | `ebae73fabf95211501ab40829022fb9ca5c1d147811fd88e5bc083aab259f86a` |
| `fantasy-team_game_logs-2027.parquet` | `f55ac19e338bef17234b7fb9e52593d3e2ce9e8f0214c6e09f82bacd07eebe94` |

Note: the public archive is live and changed slightly between 2026-12-21 (A02a report hashes) and this download (2026-12-22); our counts/hashes reflect the fresh download, and raw files stayed temporary only.

## 9. Remaining external blockers and handoff

1. **No genuine untouched holdout outcomes or real recorded decisions:** `form_replay` holdout 0/0; Lock-In decisions 0; prospective sample insufficient. Need actual finals for `2026-12-16..2026-12-31` plus genuine decisions with independently observed authoritative evidence. Never substitute fixtures/retrospective blocks.
2. **No real scorecard records:** scorecard inputs/records/evidence 0; 598 pending finals/15 status-zero excluded. Need saved-revision finals to exercise current/historical grades; opt-in expiry reconstruction verified only on restored synthetic fixture copy so far.
3. **Task 6 absence holdout underpowered:** full predeclared replay (draws 96, fresh archive) gives `INSUFFICIENT_HOLDOUT_SAMPLE` with 3 of 30 required verified holdout team-games; historical report-edition series missing (only 1 local edition; 161/162 report dates missing; no stored edition payloads in baseline DB). Need report-edition snapshots/as-of provider, production forecast artifact injection (`baseline_forecast`), and >=30 verified holdout team-games.
4. **Task 7 origin-known periodCounts missing at replay origins:** baseline and newly imported A02a archive rows (known from 2026-12-21) are not visible at 2026-11-30..2026-12-15 origins; origin-known periodCounts there remain 0; closing evidence 0 in baseline; verified Sleeper calendar/actual tipoffs 0. Joint candidate remains inactive; need origin-known revisions or a versioned later cohort.
5. **Task 13 saved snapshot minutes draws absent:** 0 of 1002 saved assumptions have `_minutesDraws`/thresholdStats; a future explicit refresh persists them (verified 3,395 rows + 1,146 threshold_stats inputs on temp copy), but prospective reliability needs >=30 graded observations per threshold after finals arrive.
6. **Task 14 prospective holdout empty:** 0 saved-revision outcome matches; 1002 unmatched finals; 0% verified actual timing; diagnostic replay (312 holdout cases/104 per bucket/3 weeks) is non-authoritative and gate fails closed (`VERIFIED_TIMING_COVERAGE_BELOW_MINIMUM`, `HOLDOUT_BLOCKS_BELOW_MINIMUM`, `CORRECTED_TASK5_REPLAY_HARNESS_PENDING`, etc.); lead candidate inactive/pooled baseline active.
7. **Task 11/12 feature/closing source gaps:** baseline advanced/team/opportunity tables empty and closing evidence 0; A11b real import adds 9,541 explanatory PBP rows (27.16% player pairs) but default version/team/opportunity/tracking remain empty; A02a real archive import populates closing/period coverage on a temp copy, but origin-known replay coverage still needs historical observations.
8. **Integration dependencies:** baseline track lacks A01a/A02a/A03b/A11a/A11b/A13a/A14/A17a/A18a/A19a modules; readiness reports them as separate integration blockers and consumes them when present (individual patch applications verified in temp trees). The merge integration must apply our focused patch plus dependency patches; shared fixture package `fixtures/a11c/` is published with checksums.
9. **Weekly validation probe** did not complete within a 90 s bounded check; no result claimed; reviewer/Part I weekly comparator owns that replay.

## 10. Apply / integration instructions

From a clean writable copy of this baseline (or integration tree after dependency patches; our patch only touches `__main__.py` additively and adds new files/fixtures):

```bash
BASE=/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-baseline-goal-corrective-20261221-022627
TRACK=/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/subagent_work/fantasy-projections-track-goal-corrective-a11c-20261221-022627
PY=/home/aether/Documents/fantasy/fantasy-projections/fantasy_projections/.venv/bin/python
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
# verify and apply (in a writable copy of baseline/integration)
patch -p1 --dry-run < "$TRACK/implementation/goal-corrective-a11c-patch-20261222T042815Z.diff"
patch -p1 < "$TRACK/implementation/goal-corrective-a11c-patch-20261222T042815Z.diff"
# tests / compile
PYTHONPATH=. "$PY" -m py_compile fantasy_projections/readiness.py fantasy_projections/test_readiness.py fantasy_projections/__main__.py
PYTHONPATH=. "$PY" -m unittest fantasy_projections.test_readiness -q
# real probe on restored copy (never baseline/main directly)
cp "$BASE/data/player-projections.sqlite3" /tmp/opencode/a11c-verify.sqlite3 && chmod u+w /tmp/opencode/a11c-verify.sqlite3
PYTHONPATH=. "$PY" -m fantasy_projections --db /tmp/opencode/a11c-verify.sqlite3 part-i-readiness \
  --league 1411448359499075584 --roster 7 \
  --shared-dir <shared-contract-dir> --output /tmp/opencode/a11c-readiness.json
rm -f /tmp/opencode/a11c-verify.sqlite3 /tmp/opencode/a11c-readiness.json
```

Reproduction paths and commands for every item are embedded in `readiness_summary.json` (`reproductionCommands`, `replayReadiness`, per-item `replayCommands`) and §4–§6 above. Never run `service.refresh`, `maintenance` (non-dry) or replay imports against the read-only baseline/main DB; use restored temp copies only. Keep defaults, odds, inactive candidates, strict Lock-In/Doubtful-Out zero, refresh-on-request, pruning-off-by-default and temporary-only raw PBP unchanged.
