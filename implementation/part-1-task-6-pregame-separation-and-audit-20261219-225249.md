# Part I task 6: pregame evidence separation, point-in-time audit and bounded replay

- Source plan: [Next improvements](../plan/next-model-improvements.md), Part I task 6 ("Remove postgame evidence from the absence pilot") and Part I task 5 chronology/artifact-cutoff requirements.
- Track copy: `/home/aether/Documents/fantasy/fantasy-projections-track-p1-t6-20261219-173500`.
- Shared plan, research, baseline copy and other tracks were not edited and task 6 was not marked complete in the plan. The candidate remains inactive; the default model was not changed.
- Source database `data/player-projections.sqlite3` was only read through a temporary copy and was unchanged at completion: SHA-256 `c4e07da2315916bfa9169c382cbb3a67411bc08c8cdb41103fc13c65f0c4571e`.
- Files changed in the track copy: `fantasy_projections/absence_pilot.py` and `fantasy_projections/test_form.py`; this report is new in `implementation/`. A diff against the frozen baseline confirms no other existing files differ.

## Scope and separation contract

`absence_pilot.py` now separates pregame cohort/feature construction from postgame verification/grading and keeps all candidate selection free of target-game outcomes, final starters and status rows.

### Pregame-only API and rules

- `collect_pregame_absence_cases(store, ...)` uses a fixed per-game origin `scheduled tipoff - 3h`. It accepts optional `report_provider(game, origin)`, `schedule_provider(game, origin)` and `history_provider(player_id, origin, target_date, target_game)` hooks for Task 5 integration. Provider rows are defensively filtered to `report_time <= origin` or history strictly before the target date.
- Report classification partitions eligible valid player rows once:
  - latest report `Out` before origin = `reportedOut`;
  - earlier `Out` followed by a later non-`Out` row before origin = `reportWithdrawn` (with `priorOutTime` retained);
  - other report statuses = `reportedNotOut`;
  - a covered team report with no row for a known member = `notReported`;
  - a game/team with no eligible report rows before origin = `unknownSourceCoverage` (not treated as “not injured” or “available”);
  - conflicting same-time statuses = `unknownStatus`;
  - report rows missing identity, missing report time, with a team not in the game, or after origin are excluded and counted separately.
- Pregame membership requires the reported team to equal the player's last prior local appearance team known strictly before the target game/date. Missing prior history (`noPriorHistory`), current-team mismatches and unverified trades (`teamMismatch`) stay unknown and are never silently assigned to the reported team.
- The predeclared high-usage screen uses only prior same-team played rows known by the origin (last 10 appearances, at least 4, median minutes >= 24, usage/36 >= 15 with `FGA + 0.44*FTA`, no target-game DNP or starter filter). Designations include all pregame-eligible high-usage reported-Out players, including players who later appear (false positives are retained in the all-designated cohort and reported separately).
- Multiple high-usage teammates reported Out in the same team-game are counted in one team-game context without multiplying rows: `reportedOutCount`, `highUsageAbsentCount`, `otherReportedOutCount`, `withdrawnCount`, `notReportedKnownMemberCount` and absent/withdrawn player lists are context metadata used to build each recipient's features once.
- `pregame_fingerprint(pregame)` covers origin/game state, report coverage and classification state, designated cases and context features without reading outcome/status/starters.

### Pregame artifacts and predictions

- `build_pregame_teammate_artifacts(store, pregame, draws, ...)` builds recipient rows and seeded forecast draws from pregame contexts and prior history only. Optional `baseline_forecast(prior_rows, target, team, draws, seed) -> (profile, lines)` allows a production Task 5 forecast to be injected. Missing prior played rows (`noPriorPlayed`), recipients already reported Out (`reportedOutAbsent`), team mismatch and missing history are skipped separately and counted.
- `artifact_fingerprint(artifacts)` and candidate predictions depend only on pregame artifacts and models fitted on development rows; verification status, final starters, target DNP/played status and actual teammate outcomes do not enter the features, paired draws or candidate lines.
- `adjust_absence_line` shrinks effects toward the ordinary role baseline via ridge models (alpha 5.0), bounds minutes to `[0.5, 48]`, bounds usage/assist rates and shooting/count volumes, rejects non-finite/negative inputs, and recomputes canonical `fgm/fg3m/ftm/pts` identities so implausible or negative lines cannot reach scoring. Sleeper scoring weights including bonuses remain in use.

### Postgame-only verification and grading

- `verify_absence_cases(store, pregame, verification_provider=...)` reads postgame `player_game_status`, final starters and local outcome rows only. It never changes pregame classification or artifacts.
- Verification statuses distinguish: `verifiedDnp`, `reportedOutAppeared`, `missingStatus`, `teamMismatch`, `missingLocalAppearanceOutcome`, `localOutcomeTeamMismatch`, `statusOutcomeContradiction`, `dnpNotInBoxScore`, `ambiguousStatus` and `unknownPlayedStatus`.
- Primary verified subset: `verifiedDnpConfirmedAny` / `verifiedDnpConfirmedAnyHighUsage` = team-game with at least one pregame-designated high-usage reported Out verified DNP and exactly five verified final starters. Strict all-designated subset: `verifiedDnpConfirmedAll` / `verifiedDnpConfirmedAllHighUsage` requires every pregame high-usage reported Out case to be verified DNP with five starters. `verifiedDnpConfirmed` aliases the primary Any semantics; both subsets are reported separately.
- `grade_absence_outcomes(store, pregame, artifacts, verification)` joins actual played teammate rows only for grading, tags verified/any/all, false-positive, multi-high-usage and unverified coverage subsets, and reports missing local outcome / teammate-DNP / team-mismatch skips rather than fabricating zeros.
- `collect_absence_join` remains a compatibility wrapper returning separate `pregame` and `verification` sections plus top-level summary keys; outcome-conditioned selection is gone.

## Audit and mutation test coverage

`Task8AbsencePilotExperimentTest` in `fantasy_projections/test_form.py` was rewritten/expanded to six tests covering:

1. `test_absence_high_usage_screen_boundaries`: screen thresholds and lookback boundaries.
2. `test_absence_pregame_join_origin_status_membership_and_coverage`: Out→Available before origin vs after origin, late Out after origin ignored, withdrawn cases, missing report time/identity/team, `notReported` vs `unknownSourceCoverage`, no prior history, zero prior played games, too few same-team appearances, low minutes/usage, current-team mismatch/trade, multiple high-usage teammates, context/classification counts, fingerprint stability, JSON serialization, and equivalence of `report_provider` rows with an archived `injury_report` Parquet table.
3. `test_absence_pregame_artifacts_point_in_time_and_hook_invariance`: recipient artifacts, `lastStarter` known/unknown handling, pregame mutation invariance under target outcome/late report/revised history changes, revision rows known only after origin invisible to pregame features, `history_provider` filtering of target/future rows, `store['historiesAtCutoff']` / `store['historiesForCutoff']` injection, `baseline_forecast` hook, and `schedule_provider` shifting the origin with revised tipoff.
4. `test_absence_verification_grading_and_mutation_invariance`: full verification status matrix, any-vs-all multi-high-usage semantics, false-positive retention, era/missing-status coverage, grading skips, and mutation of verified DNPs/starters changing verification/grading/tags while leaving pregame selection, artifact fingerprints and candidate predictions unchanged.
5. `test_absence_replay_hooks_role_average_gate_and_json`: end-to-end synthetic replay with hooks, thresholds fitted point-in-time before blocks, chronological leave-one-team-game-out diagnostics, holdout subsets (all designated, verified any/all, false positive, high-usage false positive, multi-high-usage, unverified coverage), paired metrics and cluster bootstrap CIs vs current no-adjustment and role-average baselines, unavailable role priors producing null role metrics safely, JSON `allow_nan=False`, and outcome mutation changing grading only while pregame/artifact fingerprints and candidate predictions remain fixed.
6. `test_absence_line_adjustment_ridge_and_gate_decision`: adjustment bounds/canonical points/bonus finiteness, non-finite input handling, ridge finiteness, and `_decide_gate` strict pass/fail, insufficient-sample, overall-regression and role-average-diagnostic cases.

Commands and results:

```text
python3 -m py_compile fantasy_projections/test_form.py
python3 -m unittest fantasy_projections.test_form.Task8AbsencePilotExperimentTest -v   # 6 tests OK
python3 -m unittest fantasy_projections.test_form fantasy_projections.test_projections -q  # Ran 121 tests, OK
```

## Bounded real-data replay

The bounded replay used a temporary SQLite copy under `/tmp/opencode/p1-t6-runs-20261219-224735/` and a cached live archive under `/tmp/opencode/p1-t6-probe/archive/` downloaded via `sources.archive_files(2027, None)` (files: `fantasy-injury_report-2027.parquet`, `fantasy-player_game_logs-2027.parquet`, `fantasy-player_game_status-2027.parquet`, `fantasy-team_game_logs-2027.parquet`). It ran with bounded `draws=16` (predeclaration default 96) and `max_overall_cases=20`, and completed in **20.38 s** with status 0 and valid JSON (`json.dumps(..., allow_nan=False)` verified). The report is diagnostic because of the bounded draws, live archive state, and missing Task 5 harness described below.

```text
python3 -m fantasy_projections.absence_pilot \
  --db /tmp/opencode/p1-t6-runs-20261219-224735/db.sqlite3 \
  --draws 16 --max-overall-cases 20 \
  --archive-dir /tmp/opencode/p1-t6-probe/archive \
  > report.json
```

### Selection counts before outcome verification

- 382 completed scheduled games through `2026-12-15`; 764 team-games in the evaluation frame.
- 339 games with at least one report before origin / 43 without; 604 team-games with report rows before origin / 160 without (`unknownSourceCoverageTeamGames=160`).
- 24,953 report rows for completed games; 13,243 eligible before origin; 11,710 rows after origin (excluded); 0 missing report time, 0 eligible rows without identity, 0 eligible rows with team not in game, 0 ambiguous same-time reports.
- Report classifications: `reportedOut=2,124` (2,081 known members; 28 no prior history; 15 team mismatch), `reportWithdrawn=7`, `reportedNotOut=727`, `notReported=10,644`, `unknownStatus=0`. Latest status counts: Out 2,124, Questionable 437, Probable 116, Available 104, Doubtful 77.
- High-usage screen reasons: `ELIGIBLE=383`, `TOO_FEW_SAME_TEAM_APPEARANCES=624`, `MEDIAN_MINUTES_BELOW=827`, `USAGE_PER36_BELOW=247`.
- **383 pregame-designated absence cases** across **255 team-games** and **206 games**; 87 team-games had multiple high-usage absences. No target DNP/played/status/starter information was used for this selection.
- Predeclared holdout block (`2026-12-01`..`2026-12-15`): 79 games, 158 team-games; 122 team-games with a pre-origin report / 36 unknown source coverage; 68 games with at least one covered report / 11 with none; 100 designated absence cases across 65 team-games.

### Pregame artifacts, postgame verification and grading

- 4,426 pregame recipient teammate rows across all 255 team-games; skips: `currentTeamMismatch=1,889`, `reportedOutAbsent=1,121`, `noPriorPlayed=87`, `noPriorHistory=18`. All 4,426 rows had `lastStarterUnknown` because pre-Dec-16 revision rows in the local archive do not expose starter flags; features use `lastStarter=0` with the known flag recorded as a documented limitation.
- All-membership verification over 2,081 known-member reported-Out designations: `verifiedDnp=228`, `dnpNotInBoxScore=1,540`, `missingStatus=306`, `reportedOutAppeared=6`, `missingLocalAppearanceOutcome=1`.
- High-usage cases: `verifiedDnp=33`, `dnpNotInBoxScore=299`, `missingStatus=50`, `missingLocalAppearanceOutcome=1`, `reportedOutAppeared=0`; 33 verified DNPs with five final starters. 255 designated contexts had five verified starters; 21 contexts met any verified-DNP confirmed high-usage and 14 met strict all-high-usage verified; 0 contexts had high-usage reportedOutAppeared; 6 all-membership false positives occurred in 2 contexts. Status coverage rows: 12,768 for 764 team-games; 0 team-games missing status coverage.
- Grading: 2,736 gradeable played teammate rows (255 team-games); skips `missingLocalAppearanceOutcome=1,275`, `teammateDidNotPlay=414`, `outcomeTeamMismatch=1`. Tagged gradeable rows: `verifiedDnpConfirmedAnyHighUsage=214`, `verifiedDnpConfirmedAllHighUsage=142`, `reportedOutAppeared=21`, `highUsageReportedOutAppeared=0`, `multiHighUsageAbsent=946`, `unverifiedCoverage=2,501`.
- Development before holdout: 2,047 rows / 190 team-games. Holdout: 689 rows / 65 team-games (49 games, 238 players), of which 28 rows across 3 team-games are any verified-DNP confirmed high-usage (0 team-games strict all). Overall holdout sample: 20 rows / 20 team-games / 5 players, 2 candidate-adjusted rows.

### Holdout results and paired uncertainty

Primary reported subset `allPregameDesignated` (689 rows, 65 team-game clusters) with 400 cluster-bootstrap resamples:

| Arm | minutesMedianMae | usageRateMae | assistRateMae | fptsCrps | meanStrictBeatBrier |
| --- | ---: | ---: | ---: | ---: | ---: |
| Current no-adjustment baseline | 4.74730 | 0.11921 | 0.06488 | 3.08920 | 0.11046 |
| Role-average baseline | 8.00752 | 0.13675 | 0.06825 | 4.03729 | 0.13921 |
| Pooled absence candidate | 4.99845 | 0.11748 | 0.06486 | 3.16229 | 0.11353 |

Paired candidate minus current baseline: minutes `+0.25115` (95% CI `[+0.10128, +0.39340]`), usage `-0.00173` (`[-0.00542, +0.00177]`), assist `-0.00002` (`[-0.00039, +0.00034]`), FPTS CRPS `+0.07309` (`[+0.02042, +0.11841]`), strict-beat Brier `+0.00307` (`[+0.00124, +0.00511]`). The candidate slightly improves usage/assist point estimates but worsens minutes and FPTS CRPS/Brier versus the current baseline on this holdout; the intervals for those three regressions exclude zero.

Paired candidate minus role-average baseline: minutes `-3.00906` (`[-3.33455, -2.68711]`), usage `-0.01927` (`[-0.02514, -0.01346]`), assist `-0.00339` (`[-0.00699, +0.00038]`), FPTS CRPS `-0.87500` (`[-1.06827, -0.66433]`), strict-beat Brier `-0.02568` (`[-0.03472, -0.01559]`); the candidate beats the role-average comparator on four of five primary metrics with intervals excluding zero (assist CI crosses zero). Both comparator arms were available for all 689 rows; the role prior pool was fitted with `thin_history.fit_prior_pool` strictly before each block (`development`: 606 players through `2026-10-21`; `holdout`: 673 players through `2026-12-01`).

Primary gate subset `verifiedDnpConfirmedAnyHighUsage` holdout (28 rows, 3 team-game clusters): candidate minus current baseline minutes `+0.22173` (`[-0.23370, +0.51577]`), usage `-0.00146` (`[-0.01386, +0.00600]`), assist `-0.00140` (`[-0.00224, +0.00003]`), FPTS CRPS `+0.27699` (`[+0.25013, +0.33279]`), strict-beat Brier `+0.00831` (`[+0.00417, +0.01049]`). Candidate minus role average on this subset: minutes `-3.66500`, usage `-0.01584`, assist `-0.00576`, FPTS CRPS `-1.30405`, strict-beat Brier `-0.07335`. Strict all verified subset has 0 holdout rows/team-games.

Other reported subsets (holdout rows / team-games): reportedOutAppeared false positive 12/1 (candidate minus baseline CRPS `+0.05547`, Brier `+0.00651`), high-usage reportedOutAppeared 0/0, multiHighUsageAbsent 303/28 (CRPS `+0.06635`, Brier `+0.00238`), unverifiedCoverage 649/61 (CRPS `+0.06462`, Brier `+0.00278`). All-pregame-designated chronological leave-one-team-game-out (2,736 rows / 255 team-games): candidate minus baseline minutes `-0.02052`, usage `-0.00094`, assist `-0.00096`, CRPS `+0.01223`, Brier `+0.00215`; candidate beats role average on all five metrics. Overall holdout all-played-with-prior-history (20 rows): candidate minus baseline minutes `-0.00317`, usage `-0.00141`, assist `-0.00001`, CRPS `+0.04131`, Brier `+0.00176`, so the required “no worsening overall holdout CRPS/Brier” condition is not met either.

Thresholds were fitted strictly before each block: pilot training games 26,717, values `[10.6, 16.5, 19.95, 22.35, 22.0]`; holdout training games 33,377, values `[10.45, 16.4, 19.8, 22.25, 22.0]`. Provenance: version `pooled-absence-pregame-2`, scoring snapshot `2026-12-17T10:27:02+00:00`, `scoringVersion=8ae5ee58639e8368`, report source `archive_injury_report`, verification source `archive_player_game_status`.

### Gate decision

The predeclared gate requires at least 30 distinct holdout verified-DNP confirmed high-usage team-games (any-of semantics), strict improvement on all five primary metrics versus current baseline, no worsening of overall holdout CRPS/Brier, and role-average comparison reporting. This bounded replay observed only **3** such holdout team-games, so the gate returned:

- `passed=false`, `candidateActive=false`, `promotedCandidate=null`, `defaultModelChangedByReplay=false`;
- `reason=INSUFFICIENT_HOLDOUT_SAMPLE`;
- `holdoutVerifiedDnpConfirmedTeamGames=3`, strict-all `0`, all-pregame-designated team-games `65`;
- `holdoutDeltasCandidateMinusBaseline={}` (not computed for an underpowered subset);
- role-average gate diagnostic: `All primary metrics candidate-minus-roleAverage < 0: False`.

Even if more verified cases were available, the observed point estimates do not satisfy strict improvement over the current baseline on this holdout, so the candidate must remain inactive.

## Task 5 integration blocker and handoff expectations

The frozen track contains `schedule.py` resolution helpers, but **no corrected Part I task 5 production-equivalent replay/origin artifact builder** is present, and the saved `schedule_revisions` table is empty so the saved schedule input carries no `knownFrom` revision history. In addition, the local archive provides live row-level `injury_report` and `player_game_status` Parquet tables rather than historical report-edition/submission snapshots (rows have `report_time` but no edition/submission revision identity) or production-equivalent Task 5 forecast artifacts. Therefore this replay is an available-data audit and cannot complete the predeclared gate; no evidence was fabricated for missing editions or corrected harness outputs.

Handoff hooks implemented and reported under `provenance.task5Handoff` (`status=AVAILABLE_DATA_AUDIT_WITH_TASK5_HANDOFF_HOOKS`):

- `collect_pregame_absence_cases(..., report_provider=fn)` — `fn(game, origin)` returns historical report rows from the edition known at origin; rows after origin are still discarded. Missing-submission/edition coverage must be represented by what the provider returns before origin (`unknownSourceCoverage` when no rows).
- `verify_absence_cases(..., verification_provider=fn)` — `fn(game)` returns postgame `player_game_status`-shaped rows for verification/grading.
- `collect_pregame_absence_cases(..., schedule_provider=fn)` — `fn(game, origin)` returns the revised scheduled game known at origin; revised tipoff/origin is propagated to artifacts and case metadata.
- `collect_pregame_absence_cases(..., history_provider=fn)` / `build_pregame_teammate_artifacts(..., history_provider=fn)` — `fn(player_id, origin, target_date, target_game)` returns prior history rows strictly before target; target/future rows are rejected.
- `store['historiesAtCutoff'](cutoff_datetime, before_date)` or `store['historiesForCutoff'](history_provider, cutoff, before_date)` — frozen point-in-time history snapshots for threshold fitting and role-average priors.
- `build_pregame_teammate_artifacts(..., baseline_forecast=fn)` / `replay(..., baseline_forecast=fn)` — `fn(prior_rows, target, team, draws, seed) -> (profile, lines)` injects a production-equivalent forecast for artifacts and the overall holdout scan.
- `replay(..., role_prior_provider=fn)` — `fn(cutoff, before_date) -> prior_pool` or `(prior_pool, metadata)`; unavailable priors produce null role-average metrics and `n=0` paired comparisons without crashing.

Required rerun after Task 5 integration: inject origin-known schedule revisions, historical report editions (including missing-submission evidence) and production-equivalent baseline forecasts through the hooks above; run on the fresh untouched post-integration holdout block with the full predeclared draws (96) and the complete gate (>=30 holdout verified-DNP confirmed high-usage team-games, strict improvement on all primary metrics vs no-adjustment baseline, no overall holdout CRPS/Brier worsening, and role-average comparator reporting). The archive is live and may change; rerun against a fresh temporary DB copy and archive snapshot. Shared-file integration should preserve the staged API names/return sections and keep `collect_absence_join` as the compatibility wrapper; task 5 should own schedule/edition cutoff snapshots and production forecast artifact injection rather than duplicating absence logic.

## Remaining work

- Integrate Task 5 corrected replay/origin artifact builder and historical report-edition/submission hooks, then rerun the full predeclared gate; candidate stays inactive until then.
- Address `lastStarter` unavailability in pre-origin archive revision rows if a starter-history edition source becomes available, and continue to report missing local appearance outcomes (`1,275` gradeable skips) explicitly.
- Temporary files under `/tmp/opencode/p1-t6-*` were removed after this report was written; source database hash was verified unchanged.
