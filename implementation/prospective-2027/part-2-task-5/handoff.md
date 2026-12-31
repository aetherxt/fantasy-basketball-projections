# Part II.5 handoff — shared team rotation and feasible minutes

- **Assignment:** Part II.5 / shared task `task-10`; owner `ii5-rotation`.
- **Report:** `implementation/part-2-task-5-team-rotation-20261230-211358.md`.
- **Evidence dir:** `implementation/prospective-2027/part-2-task-5/`.
- **Status:** implementation, tests, fixture and bounded retrospective diagnostic complete. **Descriptive/diagnostic only; no release, no activation, no protocol registration.**
- **Baseline:** `30e2a02` working tree (shared filesystem; concurrent teammate edits present). No git commit/push by this agent.

## Changed / added files (write scope only)

| Path | Kind | Notes |
| --- | --- | --- |
| `model/challenger_rotation.py` | new module | sampler, feasible projection, exposure-conditional coherent line regeneration, structured failures/abstention, empirical availability fit, realized-lineup upper-bound helper, fixture writer/loader, `player_game_draws`, `team_game_flow` |
| `tests/test_challenger_rotation.py` | new tests | 43 tests; covers all audit cases + fixture round trip |
| `model/test_challenger_rotation.py` | new symlink | `../tests/test_challenger_rotation.py` |
| `model/fixtures/prospective-2027/rotation/` | new fixture | `manifest.json`, `team-games.json`, `draws.jsonl`, `expected.json` (deterministic; 11 team-games / 114 player-games / 320 draws) |
| `implementation/prospective-2027/part-2-task-5/build_diagnostic.py` | new runner | builds diagnostic artifacts + fixture; `--check` reproducibility verifier |
| `implementation/prospective-2027/part-2-task-5/*` | new evidence | see artifacts below |
| `implementation/part-2-task-5-team-rotation-20261230-211358.md` | report | |
| `implementation/prospective-2027/part-2-task-5/handoff.md` | this file | |
| `implementation/prospective-2027/part-2-task-5/runbook-addendum.md` | runbook additions | |

No edits to shared contract modules (`model/prospective_contract.py`, `model/prospective_eval.py`), `model/model.py`, `model/joint.py`, shared docs, `data/player-projections.sqlite3`, or other agents' files. No `git commit`/`git push`.

## Exact commands

```sh
cd /home/aether/Documents/fantasy/fantasy-projections
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python -m unittest model.test_challenger_rotation
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python \
  implementation/prospective-2027/part-2-task-5/build_diagnostic.py
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python \
  implementation/prospective-2027/part-2-task-5/build_diagnostic.py --check
```

- Tests: **Ran 43 tests in ~5 s — OK** (fixture present; hash/round-trip tests included).
- Build: ~43–60 s (read-only replay DB, bounded memory); deterministic fixture; `--check` → `reproducible: true`, `mismatchedSections: []`, counts match, fixture manifest hash unchanged (`7373bc82…`).

## Source / artifact hashes

- Replay DB: `data/eval/20261229/dec16-29/working/coverage.sqlite3`, SHA-256 `af3dfb9077372fdd2f6a40fff18cbf3cdc76a9b9d8d346f741a1f0af7b35493d` (read-only, immutable URI).
- Source hashes (recorded in `diagnostic-summary.json` → `sources.code`):
  - `model/challenger_rotation.py` `4052c221cc562d5db55cf8b83b07d030b2178ccba1f3faf1a068e5d98522d231`
  - `tests/test_challenger_rotation.py` `7d2462a7694097fae65cd8af6a2b3f0023c90614ea78c956d78070036460bf47`
  - `build_diagnostic.py` `8c69329ed234b613579898174599c6c3a5705b29371d9e1c74520fdcf3e075f1`
- Diagnostic artifacts (in evidence dir): `diagnostic-summary.json` = `run-metadata.json` (same payload), `cases.jsonl` (338 canonical cases), `outcomes.jsonl`, `predictions.npz` (aligned 320-draw fpts/minutes/status per arm, case keys, teamGameIds, seeds, drawIds), `case-meta.json`, `team-draw-ids.json`, `scorecard/scorecard.json` + `scorecard-tables.md`, `scorecard-realized-upper-bound/`, `scorecard-nonappearance-inclusive/`, `scorecard-summary.json`.
- Fixture hashes (pin these for II.6):
  - `manifest.json` SHA-256 **`7373bc82dfa86a20d25bbdc4bc7ea28ef883b87be41a8b36f1d191d3173f1d62`** (also `expected.json.manifestSha256`; `fixtureId=prospective-2027-rotation-fixture-1`, `fixtureVersion=rotation-fixture-1`)
  - `fixtureDataSha256` **`bb45a57dac4b4d568c33d47cc1db62f3ce8644adbdabdbd808a2fbddfecb5b7b`**
  - `team-games.json` `93ecc38aab3c73e817a085890fe3dfef75cd2ef5e78325b41c873608a899ddde` (4,511,447 B)
  - `draws.jsonl` `6faba58e68c095b5a233f48aae37d5d9c5be83f880099e99196a74e29dc5d213` (8,524,635 B)
  - `expected.json` `2a37c6fe95947840e01466e12d511034c9473566ba38575cfaaf23ed4e83740f` (22,884 B)

## Diagnostic cohort and counts

- Window: development block / `evidenceRole="development"`; target dates 2025-12-02, 2025-12-03, 2025-12-09 (ISO weeks 2025-W49, 2025-W50); E1 origin `targetDate-1T23:45:00Z`; 10 verified complete games → 20 team-games; 320 aligned team draws each (6,400 team draws).
- Player-games: **338** modelled (150–400 target): 217 `verified_played` (authoritative), 42 `verified_dnp`, 79 `unverified` (mostly Out roster players absent from the box score); 66 official-zero player-games (65 out, 1 doubtful); 88 report-listed; 272 with `playProbability < 1`; 4 roster entries without a playable profile (→ residual).
- Fallback / abstention rates: main arms `abstained=0`, `missing=0`, `error=0`, `fallback=0`; feasible arm `official_status_zero` 66 cases, `issued` 272 cases; `forecastAvailableOnAuthoritative=1.0` for both arms; `releaseEligibleOnAuthoritative=0` (diagnostic provenance, as required). Realized-lineup arm: 1 `official_status_zero` override (Out-report player who actually played, 11.72 min — oracle exposure), 3 participants used a pooled-teammates fallback profile; 0 abstentions on authoritative cases.
- Constraint hit rates (6,400 draws): team total == budget within 1e-6 **1.0000** (max abs error `1.42e-13`); bounds **1.0000**; residual bounds **1.0000**; nonnegative **1.0000**; official-zero players exactly zero **true**.
- Minutes transfers: mean abs transfer per modelled player-game **3.90 min** (active draws only 2.29); mean signed −1.69; independent modelled team minutes 265.53 vs budget 242.44; feasible modelled team minutes 240.95; residual 1.49 (0.6% of budget).
- Line audit: 21,760 rotated fixture-game lines + 87,040 independent-arm lines: 0 score mismatches, 0 points-identity mismatches, 0 canonical errors; all remaining regenerated lines validated and exact-rescored inside `regenerate_lines`.
- Seed policy: `drawCount=320`; bootstrap seed 20261220 / 2000 reps; game OT seed `stable_seed('part2-task5-game-ot', gameId, targetDate)`; team scenario seed `stable_seed('part2-task5-rotation', teamGameId, targetDate)`; independent case seed `stable_seed('part2-task5-independent', season, gameId, playerId)`.

## Gate recommendation (descriptive; no release)

**Do not advance** feasible rotation as a prospective candidate on this evidence. Shared runner verified-played view (217 authoritative cases): `feasible_rotation − independent_exposure` FPTS CRPS **+0.252** (week-block 95% [+0.225, +0.258]; player-cluster [+0.121, +0.386]), FPTS median MAE +0.46, minutes median MAE **+0.68** ([+0.66, +0.79]); coverage improves (minutes 80% 0.645→0.779, FPTS 50% 0.488→0.562), constraints hold 100%. Separate realized-lineup upper bound: CRPS 2.215 vs 2.978 (contrast −0.763, week-block 95% [−0.919, −0.724]) → most of the gap is lineup/exposure uncertainty. Supplementary nonappearance-inclusive view (259 cases): feasibility improves coverage (min 80% 0.564→0.784; FPTS 50% 0.456→0.587) but CRPS still +0.122 and min MAE +0.35; DNP-only (42): independent min cov80 0.14 / CRPS 1.95 vs feasible 0.81 / 1.40. Keep as diagnostic component for II.6's combined feasible-team weekly arm and for further rotation work.

## Public API / schema (module `model.challenger_rotation`)

- `project_exposures(targets, lower, upper, budget, weights=None)` → `(exposures, info)`; weighted water-filling; raises `RotationInfeasibleError` (`CAPS_BELOW_BUDGET`, `FLOORS_ABOVE_BUDGET`), `RotationError` (`NEGATIVE_BOUNDS`, `BOUNDS_INVERTED`, `INVALID_TARGET`, `ROSTER_EMPTY`).
- `simulate_team_rotation(spec, *, profiles=None, n=None, seed=None, keep_box_lines=True, on_infeasible="raise")` → result dict (`schemaVersion: part2-task5-team-rotation-result-1`): `status` (`issued`/`abstained`), `reason`, `teamGameId`, `season/gameId/team/opponent/targetDate/originSlot`, `drawCount`, `seed`, `teamDrawIds[320]`, `gameDrawIds[320]`, `otPeriods[320]`, `budgetByDraw[320]`, `residual{id,bounds,weight,mean,sd,target[],minutes[],transfers}`, `players[{playerId, playerGameKey, status, eligible, officialZero, absence, playProbability, bounds, projectionWeight, competitionGroup, active[], independentMinutes[], projectedTarget[], projectionDelta[], minutes[], fpts[], boxLines?, transfers{}}]`, `competitionGroups`, `constraints`, `transfers`, `audit`.
  - Spec keys: `teamGameId` (or derived), `season`, `gameId`, `team` (required), `opponent`, `targetDate`, `originSlot`, `drawCount`, `seed`; `otProbabilities` (default `[1,0,0]`) or explicit `otPeriods`; `players[{playerId, status, eligible?, absence?, bounds:[lo,hi], targetMinutes[drawCount], playProbability?, weight?, competitionGroup ref}]`; `residual{id?, bounds:[lo,hi|null], mean?, sd?, targetMinutes?, weight?}`; `competitionGroups[{id?, players:[>=2], weights?, openMinutes}]`.
  - Effective per-draw player cap = `min(player upper, 48 + 5*otPeriods, 72)`; positive `lower` pins a player active; residual cap = `min(residual upper or budget, budget)`; official `out`/`doubtful` → official zero in both arms, excluded from projection.
- `simulate_game_rotation(home_spec, away_spec, *, profiles=None, ot_periods=None, ot_probabilities=None, seed=None, draw_count=None, keep_box_lines=True, on_infeasible="raise")` → `{otPeriods, otSource, home, away}`; shared game-level OT (same `otPeriods`/`gameDrawIds` for both teams; team `enter OT` results carry `otSource="shared_game_draw"`/`"explicit_shared"`).
- `regenerate_lines(profile, exposures, *, player_id="", seed=0, weights=None, validate=True)` → `(box_lines, fpts)`; coherent canonical 16-count lines + `min`; points from made shots; `fpts = model.score(line, PRIMARY_WEIGHTS)` exactly.
- `validate_rotation_line(line)` → `{line, counts, fpts}`; `RotationError("INVALID_BOX_LINE")` on violations.
- `fit_availability_rates(observations)`, `availability_play_probability(rates, appearances, team_games, status=..., absence=...)`, `estimate_play_probability(...)`, `estimate_ot_probabilities(team_histories, league_histories=..., prior_strength=8.0)`; `availabilityModel` in `diagnostic-summary.json` holds the frozen rates.
- `realized_lineup_spec(base_spec, realized_minutes, realized_ot_periods, draw_count)` — separate upper-bound diagnostic only.
- `write_rotation_fixture(...)`, `load_rotation_fixture(root=None, include_draws=True, verify=True)`, `player_game_draws(fixture, playerGameKey)`, `team_game_flow(result)`; `FIXTURE_ROOT`, `FIXTURE_ID`, `FIXTURE_VERSION`.
- Failure reasons: `CAPS_BELOW_BUDGET`, `FLOORS_ABOVE_BUDGET`, `FLOOR_ABOVE_CAP`, `NEGATIVE_BOUNDS`, `BOUNDS_INVERTED`, `NEGATIVE_TARGET`, `INVALID_TARGET`, `INVALID_BOUNDS`, `INVALID_DRAW_COUNT`, `INVALID_OT_PERIODS`, `INVALID_RESIDUAL`, `INVALID_COMPETITION`, `INVALID_BUDGET`, `INVALID_SPEC`, `MISSING_TEAM`, `MISSING_PLAYER`, `DUPLICATE_PLAYER`, `MISSING_PROFILE`, `ROSTER_EMPTY`.

## Team draw ID contract (for II.6 and other consumers)

- `teamGameId = "season|gameId|team"`; `playerGameKey = "season|gameId|playerId"`.
- `teamDrawId = f"{teamGameId}|d{drawIndex:03d}"` — one row per team-game per draw, **shared by all players on that team** (identical list in each player's `teamDrawIds`; per-player arrays are aligned by `drawIndex` 0..319).
- `gameDrawId = f"{season}|{gameId}|d{drawIndex:03d}"` — groups the home and away team draws at the same draw index; both teams of a game carry identical `gameDrawIds`.
- `drawIndex` 0..319 is the aligned array position; draw IDs appear in `team-games.json` (`teamDrawIds`, `gameDrawIds` per team-game and per player), `draws.jsonl` (`teamDrawId`, `gameDrawId`, `drawIndex`), diagnostic `team-draw-ids.json`, and `player_game_draws(...)`.
- Cross-team dependence: `shared_ot` audit game shares the game-level `otPeriods[d]` across both teams; the 4 real fixture team-games draw OT independently per team from each team's origin-known OT distribution (`otSource="explicit"`), so pair opponents at the same `d` via `gameDrawId` as II.6 planned.
- Fixture loader verifies `manifest.json` file hashes and `expected.json` manifest hash; `player_game_draws` raises `KeyError` for unknown keys.

## Fixture content for II.6 (`model/fixtures/prospective-2027/rotation/`)

- `manifest.json`: `fixtureId=prospective-2027-rotation-fixture-1`, `fixtureVersion=rotation-fixture-1`, `drawCount=320`, `rotationVersion=shared-team-rotation-1`, `scoringRevision=37f110a6426b573b`, `primaryWeights=PRIMARY_WEIGHTS`, `budgetPolicy` (240 + 25/OT; player cap min(upper,48+5*OT); residual bucket; Doubtful/Out zero), `idPolicy`, `teamGameIds` (11), `playerGameKeys` (114), `auditCaseTeamGames`, `auditProbes` (names), `files` hashes, `fixtureDataSha256`, `metadata{diagnosticEdition, evidenceRole="development", realTeamGameIds, syntheticAuditTeamGameIds, realGames, auditCaseSemantics, fixtureDeterministic=true}`.
- Real team-games (4): `2025|0022500318|1610612755`, `2025|0022500318|1610612764`, `2025|0022500320|1610612738`, `2025|0022500320|1610612752` (2025-12-02, E1 origin `2025-12-01T23:45:00Z`).
- Synthetic audit team-games (7): `2027|0022700001|9900000001` (competing open minutes), `2027|0022700002|9900000003` (official-Out absence), `2027|0022700003|9900000005` (declared absence), `2027|0022700004|9900000007` (bench missing from feed → residual), `2027|0022700005|9900000009` (no OT), `2027|0022700006|9900000011` + `...|9900000012` (shared OT, both teams of one game).
- `expected.json` additionally carries `auditProbes` specs + expected/observed structured failures: `infeasible_caps` → `CAPS_BELOW_BUDGET` (cap sum 70, budget 240), `floors_above_budget` → `FLOORS_ABOVE_BUDGET` (floor sum 280), `negative_bounds` → `NEGATIVE_BOUNDS`, `missing_team` → `MISSING_TEAM`; tests reproduce each with `on_infeasible="abstain"` and `raise`.
- `ii6-weekly` was messaged with filenames, hashes and the join contract when the fixture froze (it may be regenerated deterministically; hashes stay `7373bc82…` / `bb45a57d…`).

## II.6 integration note (reported by `ii6-weekly`, 2026-12-31T05:40Z)

`ii6-weekly` integrated the real fixture and pinned `manifest.json` SHA-256 `7373bc82dfa86a20d25bbdc4bc7ea28ef883b87be41a8b36f1d191d3173f1d62` in its handoff/report (`implementation/prospective-2027/part-2-task-6/`, `implementation/part-2-task-6-joint-weekly-20261230-213004.md`). It parsed 68/68 real 2025-12-02 player-games with complete coherent box lines and exact rescoring (`max |exact − declared fpts| <= 2e-6`), 0/539 overlap with its Task 2 2026-12 real team-weeks (expected: the real fixture games are development-window 2025-12-02), so the feasible-team combined arm runs separately on the 2 real games (PHI/WAS, BOS/NYK; 4 teams as diagnostic rosters: 44 verified-played supported, 17 pending/unsupported, 7 verified-DNP; 68/68 marginals preserved; same-game Spearman 0.40–0.43; one-game-week weekly-high CRPS identical to independent as expected).
- The 17 unsupported player-games match this diagnostic's accounting for the 4 real fixture team-games exactly: 68 = 44 `verified_played` + 7 `verified_dnp` + 17 `unverified` (8 official-zero roster players absent from the box score + 9 non-zero roster players absent from the box score). They were reported as `unverified` / unsupported and never as zero in either package.
- Hash history: an intermediate regeneration at ~04:26 UTC produced manifest hash `6e668cc9…`; the directory was re-frozen at ~05:05 UTC with a deterministic fixture (no wall-clock field). The current, pinned hash is `7373bc82…` and is stable across rebuilds and `--check` (`--check` run after the final rebuild: reproducible true, hashes `7373bc82…` / `bb45a57d…`).
- No changes requested by II.6; no reopen of task-10 or fixture change was needed.

## Open dependencies / follow-ups

1. **Availability hedging vs played-only grading:** the shared runner scores accuracy on verified_played outcomes only; availability hedging is penalised there while helping DNP outcomes (supplementary nonappearance-inclusive view). Decide the primary view for any future predeclared comparison (or report both).
2. **Origin-known open-minute allocation:** real diagnostic had no origin-known two-player depth-chart evidence; `competitionGroups` were exercised only in the audit fixture; real open minutes were spread by equal-weight water-filling. Role-weighted projection or declared competitions are candidate improvements.
3. **Strict no-status sensitivity:** archived injury statuses used as publication-only diagnostic availability evidence (ingestion later than origin, `publication_only_archive_ingested_later`); a strict no-status sensitivity run (appearance-rate availability only) was not run in this bounded pass.
4. **Realized upper-bound approximation:** 3 unmodelled participants used a pooled-teammates fallback profile; no cap-clipped participants; 1 official-zero participant (Out-report player who played 11.7 min) included in the oracle arm for a true ceiling.
5. **II.6 integration:** fixture frozen and notified; combined feasible-team weekly arm and any weekly mapping of the 4 real games are II.6's work; `weeklyCaseKey` not added (not needed per II.6).
6. **Reviewer-owned:** matched comparisons, candidate selection and any protocol registration/release decision remain with the reviewer; this arm is descriptive evidence only and does not qualify for release.

## Artifact inventory

`build_diagnostic.py`, `diagnostic-summary.json` / `run-metadata.json`, `scorecard-summary.json`, `cases.jsonl`, `outcomes.jsonl`, `predictions.npz`, `case-meta.json`, `team-draw-ids.json`, `scorecard/{scorecard.json,scorecard-tables.md}`, `scorecard-realized-upper-bound/`, `scorecard-nonappearance-inclusive/`, `handoff.md`, `runbook-addendum.md`; fixture under `model/fixtures/prospective-2027/rotation/`; report at `implementation/part-2-task-5-team-rotation-20261230-211358.md`.
