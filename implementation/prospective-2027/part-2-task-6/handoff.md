# Part II.6 handoff — joint weekly and matchup draws (`task-11`)

Owner: `ii6-weekly` · Baseline commit: `30e2a02d2ea26479b86b50e9a1836b2143285b49`
(shared working tree; do not commit/push from this handoff) · Report:
`implementation/part-2-task-6-joint-weekly-20261230-213004.md` (SHA-256
`a3f42faddf1e3d19f5312d83d31d5328a654f39fd46468bf4240ff30a1a558e3`)
Review: `implementation/prospective-2027/coordinator/review-ii5-ii8.md` §3
(verdict **PASS WITH FINDINGS**, minor only) and §7 item 3. **Reviewer
corrections applied 2026-12-31** — see §7; metrics, cohort counts,
unsupported/lineup outcomes and the gate recommendation are unchanged.

Status: **implementation complete; retrospective/diagnostic only;
`activationAllowed=false`; no release; no serving/default/schema change.**
Real locked-choice grading remains deferred. All Task 2 blocks are already
inspected (`development`/`diagnostic` evidence). No shared module, shared doc,
`model/weekly.py`, `model/joint.py` or other agent file was edited. II.5's
real rotation fixture was swapped in during integration; the identity stub is
fixture-only and never reported as real evidence.

## 1. Changed files (all additive; within task write scope)

| Path | SHA-256 | Role |
| --- | --- | --- |
| `model/challenger_joint_weekly.py` | `1ea0f8ae21c6272d30a907b859a5eda442a4367a2e0f7b09268123d3dd969aaa` | joint draw/rank-coupling adapter + weekly/matchup evaluator (rotation parser now preserves `eligible`/`status`/`officialZero`/`absence`) |
| `tests/test_challenger_joint_weekly.py` | `b1dc6bb5275e8ba5d031cbef69fc29cf0c766edc9fe36f671086df5d01ea7b59` | 31 focused tests (incl. reproducible pair-level Spearman assertions) |
| `model/test_challenger_joint_weekly.py` | symlink -> `../tests/test_challenger_joint_weekly.py` | package-qualified unittest entry |
| `model/fixtures/prospective-2027/weekly/weekly-fixture.json` | `540db8dfa90b793e64c1787fde2c86ebbdf5483c6254532f38f29ab8cfa31c5c` | complete-line weekly fixture |
| `model/fixtures/prospective-2027/weekly/schedule.json` | `33b761b84710fbcb93d43d885715cf14446ce1bc3800f4b0689a55f913ae29c3` | schedule object; validates via `weekly.schedule_fixture` |
| `model/fixtures/prospective-2027/weekly/decision-log.json` | `b98418eec7c8b7c355e8bb44e9e86ced7b3470f9af9f8a610639d2156c0f62aa` | 6 Lock-In decisions; validates via `weekly.decisions_fixture` |
| `model/fixtures/prospective-2027/weekly/rotation-stub.json` | `73bdc1a7b70aac778e49408a9e79d5484922830f64a60f257d727b43b8fb79b1` | identity/independent feasible-team stub (fixture only) |
| `model/fixtures/prospective-2027/weekly/expected.json` | `e17aa9e75b166380860a49eacc4f13d122dafb7ad8bfa85013d57fbcd0199552` | hand-audited expectations |
| `model/fixtures/prospective-2027/weekly/{README.md,SHA256SUMS}` | `5fc160a7…`, `4799f9f6…` | fixture docs/checksums |
| `implementation/prospective-2027/part-2-task-6/build_fixture.py` | `9b4508447980edce214b5b741cdf4ad47414a5758427264dddc1cd2163fe9e56` | deterministic fixture builder |
| `implementation/prospective-2027/part-2-task-6/run_diagnostic.py` | `1418c9fc2b2660cb4d3734bd433c33b508654ad41d64d6e9e7dab39f8a6831c6` | bounded diagnostic driver (scenario-B roster eligibility filter now effective) |
| `implementation/prospective-2027/part-2-task-6/*.json` | see `SHA256SUMS` | diagnostics/artifacts |
| `implementation/part-2-task-6-joint-weekly-20261230-213004.md` | `a3f42fad…` | report (revised 2026-12-31: reviewer corrections) |

II.5 dependency (owned by `ii5-rotation`, read-only here):
`model/fixtures/prospective-2027/rotation/` — `fixtureId
prospective-2027-rotation-fixture-1`, `fixtureVersion rotation-fixture-1`,
320 draws, 11 team-games / 114 player-games. **Pin:** `manifest.json` SHA-256
`7373bc82dfa86a20d25bbdc4bc7ea28ef883b87be41a8b36f1d191d3173f1d62`;
`team-games.json` `93ecc38aab3c73e817a085890fe3dfef75cd2ef5e78325b41c873608a899ddde`;
`draws.jsonl` `6faba58e68c095b5a233f48aae37d5d9c5be83f880099e99196a74e29dc5d213`;
`fixtureDataSha256` `bb45a57dac4b4d568c33d47cc1db62f3ce8644adbdabdbd808a2fbddfecb5b7b`.

## 2. API and schema (what the coordinator/reviewer can import)

`model.challenger_joint_weekly` (experimental, inactive; imports `model.weekly`,
`model.joint`, `model.scoring_line`, `model.prospective_contract`; no editing of
them):

```python
ARMS = ("independent", "joint_same_game", "joint_role_persistence",
        "joint_combined", "feasible_team_combined")
DRAW_COUNT = 320; DEFAULT_SEED = "prospective-2027-part2-task6"
FACTOR_CORRELATION = 0.45   # latent variance per active factor

load_weekly_fixture(path=None, decision_log_path=None) -> normalized cases
load_rotation_package(root=None) -> {"source": "real_rotation_fixture"|"stub_identity_independent",
    "fixtureId", "fixtureVersion", "manifestSha256", "root", "drawCount",
    "playerGames": {playerGameKey: {fpts, minutes, lines, completeLines,
    asIssuedMedianFpts, asIssuedMedianMinutes, ...}}, "teamGameIds", "files"}
evaluate_cases(cases, *, arms=ARMS, seed=DEFAULT_SEED,
               factor_correlation=FACTOR_CORRELATION, rotation=None,
               thresholds=None, include_totals=True) -> result
couple_player_games(player_games, *, arm, factor_correlation, seed)
    -> (coupled_by_key, permutations_by_key)
marginal_preservation_report(baseline_by_key, coupled_by_arm)
dependence_report(player_games, coupled_by_arm, arm_baseline=None)
select_lineup(players, slots, projections=None)
as_issued_lineup_projection(played_packages)
resolve_game_set(player_packages, schedule, week)
weekly_player_support(player_packages, schedule, week, finals, weights)
score_counts_exact(counts, minutes, weights); score_lines_exact(lines, weights)
validate_complete_line(line)
```

`cases` input schema (normalized mapping; fixture loader and real driver both
emit it):

```
{caseSetId, caseSetVersion, evidenceRole ("fixture"|"diagnostic"), diagnostic: true,
 scoring: {league, scoringRevision, weights},
 lineupRules: {slots: [{slotName, eligiblePositions, count?}], benchSlots},
 schedule: <weekly schedule fixture shape: scheduleVersion, knownFrom, boundaries, games;
            games carry homeTeamId/awayTeamId and verified week/weekAssignmentVerified>,
 rosters: {rosterId: {rosterId, players: [{playerId, positions, bench?, name?}]}},
 matchups: [{matchupId, leagueId, season, week, homeRosterId, awayRosterId,
             settledSlots: {home: [{slotName, playerId, gameId, settledScore,
                                    settledSource?, finalRevision?}], away: [...]}}],
 playerGames: [<player_game_package>: {playerGameKey "season|gameId|playerId",
              playerId, gameId, teamId, season, week (provisional), forecastBasis,
              drawCount=320, fpts[320], minutes[320], lines[320]|None,
              completeLines, source, ...}],
 finals: [{playerGameKey, outcomeState "verified_played"|"verified_dnp"|"pending"|...,
           boxScore (16 canonical counts), minutes, fpts? (must equal exact rescore)}],
 decisions: [<weekly.decisions_fixture shape>], thresholds: [10.6,16.5,19.95,22.35]}
```

`evaluate_cases` result keys: `moduleVersion`, `caseSetId`, `evidenceRole`,
`diagnostic`, `releaseEligible`, `labels`, `drawCount`, `seed`,
`factorCorrelation`, `scoring`, `arms`, `thresholds`, `rotation`,
`counts` (playerGames, players, teams, matchups, supportedMatchups,
playerWeeks, supportedPlayerWeeks, oneGameWeeks, multiGameWeeks,
selectedPlayers, decisions, supportedDecisions, settledSlots), `lineupRules`,
`matchups` (per matchup: supported/unsupportedReasons, realizedTotals,
realizedOutcome, sides{settledSlots, settledScore, openSlots, lineup{assignment,
totalProjected, benchPlayers, ...}, infeasiblePlayers}, armAvailability,
arms{arm: {available, homeWin/awayWin/tie, counts, mean/std/quantiles, totals
optional}}), `matchupMetrics` (per arm: n, homeWinBrier, awayWinBrier,
tieBrier, meanPredictedHomeWin, realizedHomeWinRate, meanPredictedTie,
realizedTieRate, winReliability/tieReliability bins, rows), `playerWeeks`
(per `playerId|week`: supported/reason, gameIds, playedGameKeys,
excludedGames, scheduleCorrections, actualWeeklyHigh, asIssuedProjection,
oneGameWeek, selectedInLineup, arms{arm: crps, crps320, crpsExact,
pBeatsByThreshold, pBeatsExactByThreshold, brierByThreshold, meanBrier,
meanBrierExact, pBeatsAtActual, tieAtActual, weeklyBestQuantiles}),
`weeklyHighMetrics` (per arm: all / oneGameWeek / multiGameWeek /
selectedLineup), `decisions` (per decision: selectedGameIds, excludedGameIds,
actualWeeklyHigh, tieAtScoreToBeat, realizedBeat, arms{arm: pBeats, pBeatsExact,
brier}), `dependence` (per arm: sameGameAll/sameGameTeammates/
sameGameOpponents/crossGameSamePlayer: pairs, skippedConstant, mean/median/
min/max Spearman, positivePairs, negativePairs), `marginals` (per arm:
playerGamesChecked, fptsMismatches, minutesMismatches, lineMultisetMismatches,
maxAbsFptsDiff, maxAbsMinutesDiff, marginalsPreserved, baselineSource,
details), `unsupported` (playerWeeks/matchups/decisions with reasons).

Aligned IDs: `playerGameKey = "season|gameId|playerId"`; `drawIds = 0..319`;
team draw alignment is the common draw index `d`; `teamGameId =
"season|gameId|team"` on the II.5 side; `gameDrawId = "season|gameId|d{d:03d}"`
(II.5). Fixture IDs: games `g1,g2,g3,g4,gIn,gCorr,gUnv,g5..g10`, players
`pA_*/pB_*/pC_*/pD_*`, week 9. Real diagnostic: Task 2 retained `hmm_current`
R7 draws per `(gameId, playerId)`; roster ids `1..4`; weeks 8/9/10;
matchups `w{week}-roster{h}-vs-roster{a}`; feasible real-game scenario games
`0022500318` (PHI/WAS) and `0022500320` (BOS/NYK), season 2025, week 10.

## 3. Exact commands and tests

```bash
cd /home/aether/Documents/fantasy/fantasy-projections
# tests (31; ~10 s)
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python -m unittest model.test_challenger_joint_weekly
# -> Ran 31 tests in 9.547s — OK
# rebuild fixture (deterministic hashes)
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python implementation/prospective-2027/part-2-task-6/build_fixture.py
# bounded diagnostic + fixture evaluation (~25 s; read-only DB, bounded memory)
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python implementation/prospective-2027/part-2-task-6/run_diagnostic.py
```

Test coverage: exact complete-line validation/rescoring and custom Decimal
half-up/minute-weighted rules; declared FPTS mismatch; fixture hashes and
existing `weekly.schedule_fixture`/`decisions_fixture` validators; schedule
corrections in/out/unverified; one-game weeks; shared-opponent and teammate
same-game dependence; cross-game role persistence; exact marginal preservation
(FPTS/minutes/line multisets and CDFs); restrictive-slot+flex maximum-weight
assignment (including a greedy-failure case), bench-in-pool, infeasible lineups;
fixed settled slot, mismatch/pending; pending/DNP/unverified support rules;
win/loss/tie distributions, deterministic tie, hand-audited mixed W/L/T and
reliability; strict beat/tie rules; real rotation layout parser + manifest pin;
feasible-team marginal source, coverage fallback and complete-line rescoring.

## 4. Diagnostic evidence and counts

Artifacts in `implementation/prospective-2027/part-2-task-6/` (see
`SHA256SUMS`): `diagnostic-summary.json` (aggregate), `fixture-evaluation.json`
/ `fixture-summary.json`, `task2-cases-input.json`,
`task2-real-team-weeks.json` / `-summary.json`, `ii5-feasible-real-games.json`
/ `-summary.json`, `build_fixture.py`, `run_diagnostic.py`.

Counts (320 aligned draws; `retrospective_diagnostic`/`fixture`; 320 usable in
every supported case; no fallbacks inside arms):

| Scenario | Team-weeks / matchups | Player-games | Supported player-weeks | Unsupported player-weeks | Selected players |
| --- | --- | --- | --- | --- | --- |
| weekly fixture (synthetic) | 4 teams / 2 matchups (one deterministic tie) | 78 | 44 (17 one-game, 27 multi) | 0 | 26; 6 decisions all supported; 6 settled slots |
| task2-real-team-weeks (A) | 4 rosters / 6 matchups, 3 real weeks (2026-12-07..27) | 539 (65 players) | 182 (16 one-game, 166 multi) | 13 (9 `no_verified_counted_game`, 4 `all_verified_dnp`) | 50 |
| ii5-feasible-real-games (B) | 4 NBA teams / 2 matchups, real 2025-12-02 games | 68 (68 players, all one-game) | 44 | 24 (17 `pending_final`, 7 `all_verified_dnp`) | 40 |

Feasible-team arm coverage: A = 0/539 rotation coverage → `feasible_team_combined`
unavailable for all 6 matchups (no stub substitution); fixture = 0/78 real
coverage → identity stub fallback 78/78, labelled `stub_identity_independent`
beside the real rotation fixture (`realCoveredPlayerGames=0`); B = 68/68 real
coverage, `baselineSource=real_rotation_fixture`, 0 stub fallback.

Marginal checks: all arms preserved exactly — fixture 78/78 (FPTS/minutes/line
multisets, max abs diff 0.0), A 539/539 (FPTS exact match, 0 mismatches), B
68/68 (complete-line multisets exact + exact rescoring, 0 mismatches).
Dependence (mean Spearman): fixture independent same-game 0.007 / cross-game
0.003; same-game arm 0.280 / 0.002; role arm 0.001 / 0.281; combined 0.284 /
0.302; feasible stub 0.280 / 0.279. A: independent 0.0006 / −0.0016;
same-game 0.429 / −0.0006 (teammates 0.430, opponents 0.428); role 0.003 /
0.431; combined 0.429 / 0.430. B: independent −0.005; same-game 0.401;
role 0.001; combined 0.418; feasible 0.426; no cross-game pairs (one-game
weeks).

Key outcome numbers (full tables in the report and
`diagnostic-summary.json`):

- Fixture: W/L/T sums to 1 for every arm; tie matchup `(0,0,1)` all arms,
  totals 143.65; audit matchup independent `(0.672,0.328,0)` / combined
  `(0.691,0.309,0)`; decisions exact strict beats as in report §3.
- A: weekly-high CRPS (320-draw) independent 3.3540, same-game 3.3507, role
  3.4862, combined 3.4911. Multi-game (n=166): independent exact 3.1979 /
  320-draw empirical 3.1973 → same-game 3.1937 → role 3.3423 → combined
  3.3477. Selected lineup (n=143): independent exact 3.2184 / 320-draw
  empirical 3.2226 → same-game 3.2137 → role 3.2984 → combined 3.2906.
  One-game (n=16) 4.9793 identical all arms (exact = empirical; joint arms
  have exact = empirical throughout). Mean Brier 0.1422 / 0.1426 / 0.1521 /
  0.1526. P(beat at actual) 0.4859 / 0.4854 / 0.4227 / 0.4241. Matchup
  home-win Brier (6 matchups, 3 home/3 away realized, 0 ties) 0.2284 / 0.2328
  / 0.2207 / 0.2364; mean predicted home win 0.5026 / 0.5063 / 0.5229 /
  0.5271; mean predicted tie 0 / 0 / 0 / 0.0005 (the combined arm's single
  tied draw of 320 occurred in `w8-roster1-vs-roster2`; all other arm/matchup
  tie counts were 0).
- A auditability (reviewer F5): dependence and marginal-preservation evidence
  for the 539 Task 2 player-games is **aggregate-only** (no per-draw or
  pair-level records saved); aggregates match reviewer recomputation; fixture
  and B are fully reproducible from committed draws. Retaining A draws/pair
  records is a follow-up.
- B: weekly-high CRPS 3.1047 identical all five arms (one-game weeks; expected
  identity), mean Brier 0.0850; same-game Spearman 0.40–0.43; matchup
  home-win Brier (2 matchups: PHI home win 140.25–117.50, NYK away win
  117.45–116.85) 0.0378 / 0.0358 / 0.0536 / 0.0419 / 0.0368.
- B roster/eligibility accounting (reviewer F3/F7): 24 unsupported = 17
  `pending_final` + 7 `all_verified_dnp`. The 8 official-zero rotation players
  (all `status=out`, none Doubtful) are now excluded from the diagnostic
  roster pool by the eligibility filter; their forecasted player-games remain
  in `playerGames` and are still counted in the 17 `pending_final`, so there
  is **no metric or lineup impact** (the full `ii5-feasible-real-games.json`
  changed only in `infeasiblePlayers` lists; the summary artifact is
  byte-identical). Positions covered 62/68 player-games: the 6 without a
  position entry are 1642282/201569 (PHI, supported `verified_played` but
  ineligible for every slot and unselected), 1642917/1641787/1641998
  (`pending_final`) and 1628449 (`all_verified_dnp`); the other 2 supported
  unselected players (1630264 WAS, 1642873 BOS) are eligible bench players.
  Position membership is not persisted per player in evidence; selection and
  unsupported status are verifiable from `ii5-feasible-real-games.json`.

## 5. Gate recommendation

**Descriptive only — no arm is recommended for release/promotion from this
batch; no release gate is claimed; `activationAllowed=false`.** Fixture tests
establish contract behaviour; historical diagnostics are bounded (3 weeks × 4
real rosters, 6 matchups; 2 real feasible games), all Task 2 blocks were
already inspected, rosters are a post-week diagnostic construction, only R7
origins were run, and no verified locked choices exist. On these diagnostics
`joint_same_game` is the only joint arm whose **weekly-high CRPS and
strict-beat probabilities** do not worsen on either real scenario: in A the
320-draw CRPS improves slightly (3.3540 → 3.3507; exact 3.3545 → 3.3507) and
mean P(beat at actual) is essentially unchanged (0.4859 → 0.4854), while
**mean Brier is +0.0004 worse** (0.1422 → 0.1426, within noise); in B
(one-game weeks) weekly-high/beat metrics are identical. On the fixture its
mean Brier is +0.0006 worse (0.0357 → 0.0363) and CRPS +0.0045 worse. So the
arm barely moves weekly-high accuracy and should be assessed primarily on
matchup/win-probability behaviour. Cross-game role persistence increased
weekly-high CRPS on multi-game weeks (~+0.13) and lowered predicted
beat-at-actual probability (~0.42 vs 0.49). The reviewer should decide whether
same-game dependence matters for matchup win-probability before spending fresh
origins on role persistence; any promotion requires a predeclared fresh-origin
protocol with frozen marginals, factor strength and decision objective.

## 6. Open dependencies / limitations (for integration)

- **II.5 fixture**: real fixture landed and is pinned (above); it covers its
  own real 2025-12-02 games + synthetic 2027 audit games, **not** the Task 2
  2026-12 real team-weeks (0/539). Therefore `feasible_team_combined` is
  evaluated on II.5's real 2025-12-02 games (B) and on the synthetic weekly
  fixture via the identity stub; it is reported unavailable in A. A real
  feasible-rotation package on the Task 2 2026-12 weeks would enable the
  combined arm in A; the adapter joins by `playerGameKey` and falls back to
  the stub only in fixture mode.
- Real locked/settled scores were not retained for the inspected weeks →
  locked-choice grading and real-data settled-slot behaviour deferred; the
  settled slot is audited on the fixture.
- Only R7 origins were run; R1/R3 and week-ahead/multi-origin grouping are
  follow-ups.
- Real roster membership is from the 2026-12-29 replay capture applied to
  earlier completed weeks and NBA positions from the Sleeper directory mapped
  through the snapshot `people` mapping — diagnostic inputs, not origin-known
  for those weeks (no position table in the Task 2 dataset).
- Task 2 retained predictions exclude the development block (0/68 for
  2025-12-02); B therefore compares dependence on II.5 feasible draws.
- Fixture `feasible_team_combined` uses the identity/independent stub; it is
  never real evidence. Real feasible draws with coherent box lines are
  exercised in B and in unit tests.
- Scenario-A dependence/marginal evidence is aggregate-only in committed
  artifacts (no retained draws or pair records); retaining them for
  independent recomputation is an auditability follow-up.
- Rotation eligibility parsing: the II.5 parser now preserves
  `eligible`/`status`/`officialZero`/`absence` and B excludes the 8
  official-zero players from the roster pool; no metric, count or lineup
  changed (they were already unsupported `pending_final`).
- No new migrations; no DB writes; no defaults or shared contracts changed.

## 7. Reviewer corrections applied (2026-12-31)

Independent review: `implementation/prospective-2027/coordinator/review-ii5-ii8.md`
§3 (verdict **PASS WITH FINDINGS**, minor only) and §7 item 3. No metric,
cohort count, unsupported/lineup outcome or gate conclusion changed; the
descriptive/no-release recommendation is unchanged.

- **F1** multi-game/selected-lineup labels: independent exact vs 320-draw
  empirical separated (multi-game 3.1979 exact / 3.1973 empirical;
  selected-lineup 3.2184 exact / 3.2226 empirical; joint arms exact =
  empirical). Report §4 + handoff §4.
- **F2** overclaim: `joint_same_game` does not worsen weekly-high CRPS or
  strict-beat probabilities, but mean Brier is +0.0004 worse in A
  (0.1422 → 0.1426) and +0.0006 worse on the fixture (0.0357 → 0.0363);
  gate wording now asks the reviewer to assess it on matchup/win-probability
  behaviour. Report §7 + handoff §5.
- **F3** eligibility filter: `_parse_rotation_dir`/`_load_stub_package` now
  preserve `eligible`/`status`/`officialZero`/`absence`, so the 8 official
  `out` players are actually excluded from B's roster pool; their
  player-games stay in `playerGames` and remain reported `pending_final`
  (17 unchanged) → no metric/lineup impact. `ii5-feasible-real-games.json`
  regenerated (only `infeasiblePlayers` lists changed); summary byte-identical.
  Report §5 + handoff §4.
- **F4** stale pair-specific Spearman values replaced with reproducible
  default-seed values and asserted in tests: shared opponents pA_SF/pB_SG g1
  same-game 0.3625, combined 0.3250, role 0.0500, independent 0.0625,
  feasible stub 0.2750; teammates same-game 0.2250, combined 0.4250, role
  −0.0750, independent −0.0125; cross-game pA_SF g1/g2 role 0.2750,
  combined 0.3500, same-game 0.0875, independent 0.0; pB_G g3/g4 role 0.2000,
  combined 0.2833, same-game −0.0500, independent −0.0167. Report §3.
- **F5** scenario-A aggregate-only auditability note added (report §4/§7,
  handoff §4/§6).
- **F6** "2 draws of 320" corrected to 1 draw of 320 in
  `w8-roster1-vs-roster2` (combined arm; 0 elsewhere; mean predicted tie
  0.000521 = (1/320)/6).
- **F7** position/selection sentence corrected from persisted facts (2
  supported-unselected no-position players 1642282/201569; 3 `pending_final`
  + 1 `all_verified_dnp` no-position players; 2 eligible bench unselected
  1630264/1642873; position membership not persisted per player).
- **F8** "45 players" corrected to 44 in report §1 and
  `model/fixtures/prospective-2027/weekly/README.md`.
- **F9** `skippedConstant` cosmetic, unchanged.

Evidence integrity after the corrections: fixture data bytes, pinned II.5
rotation fixture (`7373bc82…`), scenario-A artifacts, fixture artifacts and
`ii5-feasible-real-games-summary.json` are unchanged; `diagnostic-summary.json`
was regenerated (UTC timestamp/elapsed time + hashes only) and
`ii5-feasible-real-games.json` changed only in `infeasiblePlayers` lists.
Tests: `Ran 31 tests in 7.634s — OK` (`b1dc6bb5…`). No shared files edited; no
commit/push.
