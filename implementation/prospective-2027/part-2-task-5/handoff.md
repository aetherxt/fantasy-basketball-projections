# Part II.5 handoff — shared team rotation and feasible minutes

- **Assignment:** Part II.5 / shared task `task-10`; owner `ii5-rotation`.
- **Report:** `implementation/part-2-task-5-team-rotation-20261230-211358.md`.
- **Evidence dir:** `implementation/prospective-2027/part-2-task-5/`.
- **Status:** implementation, tests, fixture and bounded retrospective diagnostic complete. **Descriptive/diagnostic only; no release, no activation, no protocol registration.**
- **Review:** independent review `implementation/prospective-2027/coordinator/review-ii5-ii8.md` §2 → **pass-with-findings** (minor only; do-not-advance unchanged). **Reviewer corrections F1–F11 + §7 item 2 applied 2026-12-31** — documentation/evidence corrections only; metrics, scorecards, gate recommendation and fixture bytes unchanged (pinned `7373bc82…` / `bb45a57d…`). See "Reviewer corrections applied" below.
- **Baseline:** `30e2a02` working tree (shared filesystem; concurrent teammate edits present). No git commit/push by this agent.

## Changed / added files (write scope only)

| Path | Kind | Notes |
| --- | --- | --- |
| `model/challenger_rotation.py` | new module | sampler, feasible projection, exposure-conditional coherent line regeneration, structured failures/abstention, empirical availability fit, realized-lineup upper-bound helper, fixture writer/loader, `player_game_draws`, `team_game_flow` |
| `tests/test_challenger_rotation.py` | new tests | 49 tests; covers all audit cases + fixture round trip + reviewer-correction guards |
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
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python \
  implementation/prospective-2027/part-2-task-5/build_diagnostic.py --manifests-only
```

- Tests: **Ran 49 tests in ~5 s — OK** (fixture present; hash/round-trip + F1/F2/F3/F4/F5/F7/F9/F10/F11 guards included).
- Build: ~40–60 s (read-only replay DB, bounded memory); deterministic fixture; `--check` → `reproducible: true`, `mismatchedSections: []`, counts match, fixture manifest hash unchanged (`7373bc82…`), `artifactManifests.ok: true` (`SHA256SUMS` + `hashes.json` verified).
- `--manifests-only` rewrites only `hashes.json` / `SHA256SUMS` from files on disk (use after a documentation-only edit); `--check` does not write.

## Source / artifact hashes

- Replay DB: `data/eval/20261229/dec16-29/working/coverage.sqlite3`, SHA-256 `af3dfb9077372fdd2f6a40fff18cbf3cdc76a9b9d8d346f741a1f0af7b35493d` (read-only, immutable URI).
- Source hashes (recorded in `diagnostic-summary.json` → `sources.code`, refreshed by the 2026-12-31 corrections run; see `hashes.json` for the authoritative values):
  - `model/challenger_rotation.py` `6bc1e227b1e73228a8697c5373acdd2a9c45a45b69fe871ed16771a5b8ca1b5c`
  - `tests/test_challenger_rotation.py` `4bd9e76540542186ad8a69de2b84920e4631a43cef55b790817a787c3ddca278`
  - `build_diagnostic.py` `5e6a7cd114a5a1a7c9b41def399b437faa3b8bbc5de0202a25dcedcd875ebdef`
  - These replace the pre-correction hashes `4052c221…` / `7d2462a7…` / `8c69329e…` (which the reviewer verified against the pre-correction tree); the fixture hashes are unchanged.
- Diagnostic artifacts (in evidence dir): `diagnostic-summary.json` = `run-metadata.json` (same payload), `cases.jsonl` (338 canonical cases), `outcomes.jsonl`, `predictions.npz` (**float64** aligned 320-draw fpts/minutes/status per arm, case keys, teamGameIds, seeds, drawIds; reproduces the scorecard's exact strict-threshold Brier — test-guarded; scorecard JSON remains authoritative), `case-meta.json` (includes raw `reportStatus`), `team-draw-ids.json`, `scorecard/scorecard.json` + `scorecard-tables.md`, `scorecard-realized-upper-bound/`, `scorecard-nonappearance-inclusive/`, `scorecard-summary.json`, `hashes.json` + `SHA256SUMS` (25 project-relative entries covering evidence, fixture, code and report).
- Fixture hashes (pin these for II.6):
  - `manifest.json` SHA-256 **`7373bc82dfa86a20d25bbdc4bc7ea28ef883b87be41a8b36f1d191d3173f1d62`** (also `expected.json.manifestSha256`; `fixtureId=prospective-2027-rotation-fixture-1`, `fixtureVersion=rotation-fixture-1`)
  - `fixtureDataSha256` **`bb45a57dac4b4d568c33d47cc1db62f3ce8644adbdabdbd808a2fbddfecb5b7b`**
  - `team-games.json` `93ecc38aab3c73e817a085890fe3dfef75cd2ef5e78325b41c873608a899ddde` (4,511,447 B)
  - `draws.jsonl` `6faba58e68c095b5a233f48aae37d5d9c5be83f880099e99196a74e29dc5d213` (8,524,635 B)
  - `expected.json` `2a37c6fe95947840e01466e12d511034c9473566ba38575cfaaf23ed4e83740f` (22,884 B)
  - `README.md` and `SHA256SUMS` are also present in the fixture dir (added with the 2026-12-31 corrections; not part of the pinned `manifest.files`/`fixtureDataSha256`, so the pinned hashes above are unchanged). Fixture `SHA256SUMS` covers manifest/team-games/draws/expected/README; evidence `hashes.json` + `SHA256SUMS` cover evidence + fixture + code + report.

## Diagnostic cohort and counts

- Window: development block / `evidenceRole="development"`; target dates 2025-12-02, 2025-12-03, 2025-12-09 (ISO weeks 2025-W49, 2025-W50); E1 origin `targetDate-1T23:45:00Z`; 10 verified complete games → 20 team-games; 320 aligned team draws each (6,400 team draws).
- Player-games: **338** modelled (150–400 target): 217 `verified_played` (authoritative), 42 `verified_dnp`, 79 `unverified` (mostly Out roster players absent from the box score); 66 official-zero player-games (65 out, 1 doubtful); 88 report-listed; 272 with `playProbability < 1`; 4 roster entries without a playable profile (→ residual).
- Fallback / abstention rates: main arms `abstained=0`, `missing=0`, `error=0`, `fallback=0`; feasible arm `official_status_zero` 66 cases, `issued` 272 cases; `forecastAvailableOnAuthoritative=1.0` for both arms; `releaseEligibleOnAuthoritative=0` (diagnostic provenance, as required). Realized-lineup arm: 1 `official_status_zero` override (Out-report player who actually played, 11.72 min — oracle exposure), 3 participants used a pooled-teammates fallback profile; 0 abstentions on authoritative cases.
- Constraint hit rates (6,400 draws): team total == budget within 1e-6 **1.0000** (max abs error `1.42e-13`); bounds **1.0000**; residual bounds **1.0000**; nonnegative **1.0000**; official-zero players exactly zero **true**.
- Serialized fixture tolerance (F2): minutes/residual stored at 6 dp; re-summed serialized team totals deviate by **≤ 5.0e-6** (1,332/3,520 draws exceed 5e-7 = half a rounding unit; 782/3,520 exceed 1e-6 with `math.fsum`, 798–902 under sequential summation). **Use tolerance 1e-5 for serialized fixture sums**; embedded/in-memory constraints are pre-rounding at 1e-6 (max 1.42e-13). Recorded in `constraints.serializedFixture` and `fixture.serialized`; test-guarded.
- Realized-oracle coverage artifact (F3): `realized_lineup_oracle` is a point mass at `round(actual, 6)`; its minutes `coverage50/80 = 0.359/0.359` equals the share of actual minutes representable at 6 dp (78/217) and is a **strict-equality/rounding artifact, not interval calibration** (pre-correction float32 npz gave 0.046; float64 npz reproduces 0.359). Recorded in `realizedLineupUpperBound.oracleCoverageArtifact`; footnoted in report §4.3.
- Cohort wording (F5): 88 modelled player-games had a report entry (out 65, doubtful 1, questionable 12, probable 8, available 2); all report-listed entries = 90 (out 65, doubtful 1, questionable 13, probable 8, available 3; 2 report-listed players unmodelled without a playable profile). Raw `reportStatus` is in `case-meta.json` / `counts.modelledInjuryStatusCounts`; policy-collapsed `status` shows the Doubtful as `out`. 272 player-games have `playProbability` in `(0,1)`; 66 official-zero have 0.
- F9/F10: unreported-subgroup FPTS cov80 0.7706→0.8312 (0.77→0.83; cov50 0.4372→0.5671); competing-players exact 320-draw means 34.8125/29.1875 (weight expectations 35.0/29.0; transfers +22.8125/+17.1875).
- Minutes transfers: mean abs transfer per modelled player-game **3.90 min** (active draws only 2.29); mean signed −1.69; independent modelled team minutes 265.53 vs budget 242.44; feasible modelled team minutes 240.95; residual 1.49 (0.6% of budget).
- Line audit (F7): 21,760 real-fixture rotated lines (68 player-games × 320, incl. 2,560 official-zero blank lines) + 87,040 independent-arm lines (272 issued player-games × 320): 0 score mismatches, 0 points-identity mismatches, 0 canonical errors. The 272 non-official-zero modelled player-games × 320 = 87,040 regenerated lines were validated and exact-rescored inside `regenerate_lines`; 66 official-zero player-games = 21,120 blank zero lines; 46 synthetic fixture player-games = 14,720 lines validated at generation; 36,480 coherent fixture lines total (`lineAudit.breakdown`).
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
- Cross-team dependence (corrected F1): **every game in the fixture, including the 4 real fixture team-games, uses one game-level shared OT draw** — both teams carry identical `otPeriods`, `budgetByDraw = 240 + 25*OT`, and `gameDrawIds` at each draw index (`otSource="shared_game_draw"`). Real game `0022500318` (PHI/WAS): `{0:294, 2:26}`; `0022500320` (BOS/NYK): `{0:318, 2:2}`; synthetic `shared_ot` `0022700006`: `{1:146, 0:140, 2:34}`; synthetic `competing_open_minutes`/`confirmed_teammate_absence`(2)/`bench_missing_residual`/`no_ot`: `otSource="drawn"`, `otPeriods=0` (budget 240). The earlier "real team-games draw OT independently per team (`otSource=explicit`)" sentence was false; II.6's pairing at the same draw index via `gameDrawId` and its same-game dependence results are unaffected (shared OT is consistent with same-game dependence).
- Known limitation (disclosed in corrections): OT-period inference in `build_diagnostic.py` double-counts periods (both teams' OT seconds divided by 25 instead of 50 team-minutes/period), so drawn OT periods are `{0,2}` rather than `{0,1,2}`; the real games were actually no-OT and carry 2OT draws (26/320, 2/320; mean budgets 244.06/240.31 vs 240). Realized-oracle arm uses actual team totals and is unaffected. Fixing changes fixture bytes/hash → deferred to a next revision; do not use this fixture's OT distribution as an origin-known OT model for future protocols.
- Fixture loader verifies `manifest.json` file hashes and `expected.json` manifest hash; `player_game_draws` raises `KeyError` for unknown keys.

## Fixture content for II.6 (`model/fixtures/prospective-2027/rotation/`)

- `manifest.json`: `fixtureId=prospective-2027-rotation-fixture-1`, `fixtureVersion=rotation-fixture-1`, `drawCount=320`, `rotationVersion=shared-team-rotation-1`, `scoringRevision=37f110a6426b573b`, `primaryWeights=PRIMARY_WEIGHTS`, `budgetPolicy` (240 + 25/OT; player cap min(upper,48+5*OT); residual bucket; Doubtful/Out zero), `idPolicy`, `teamGameIds` (11), `playerGameKeys` (114), `auditCaseTeamGames`, `auditProbes` (names), `files` hashes, `fixtureDataSha256`, `metadata{diagnosticEdition, evidenceRole="development", realTeamGameIds, syntheticAuditTeamGameIds, realGames, auditCaseSemantics, fixtureDeterministic=true}`.
- Real team-games (4): `2025|0022500318|1610612755`, `2025|0022500318|1610612764`, `2025|0022500320|1610612738`, `2025|0022500320|1610612752` (2025-12-02, E1 origin `2025-12-01T23:45:00Z`).
- Synthetic audit team-games (7): `2027|0022700001|9900000001` (competing open minutes), `2027|0022700002|9900000003` (official-Out absence), `2027|0022700003|9900000005` (declared absence), `2027|0022700004|9900000007` (bench missing from feed → residual), `2027|0022700005|9900000009` (no OT), `2027|0022700006|9900000011` + `...|9900000012` (shared OT, both teams of one game).
- `expected.json` additionally carries `auditProbes` specs + expected/observed structured failures: `infeasible_caps` → `CAPS_BELOW_BUDGET` (cap sum 70, budget 240), `floors_above_budget` → `FLOORS_ABOVE_BUDGET` (floor sum 280), `negative_bounds` → `NEGATIVE_BOUNDS`, `missing_team` → `MISSING_TEAM`; tests reproduce each with `on_infeasible="abstain"` and `raise`.
- `README.md` (added 2026-12-31; schema, ID contract, corrected shared-OT statement, serialized tolerance 1e-5, oracle caveat, line-audit totals, OT-inference limitation, reproduction commands) and `SHA256SUMS` are in the fixture dir. Neither is listed in `manifest.files`, so the pinned `manifest.json` / `fixtureDataSha256` are unchanged.
- `ii6-weekly` was messaged with filenames, hashes and the join contract when the fixture froze (it may be regenerated deterministically; hashes stay `7373bc82…` / `bb45a57d…`).

## II.6 integration note (reported by `ii6-weekly`, 2026-12-31T05:40Z)

`ii6-weekly` integrated the real fixture and pinned `manifest.json` SHA-256 `7373bc82dfa86a20d25bbdc4bc7ea28ef883b87be41a8b36f1d191d3173f1d62` in its handoff/report (`implementation/prospective-2027/part-2-task-6/`, `implementation/part-2-task-6-joint-weekly-20261230-213004.md`). It parsed 68/68 real 2025-12-02 player-games with complete coherent box lines and exact rescoring (`max |exact − declared fpts| <= 2e-6`), 0/539 overlap with its Task 2 2026-12 real team-weeks (expected: the real fixture games are development-window 2025-12-02), so the feasible-team combined arm runs separately on the 2 real games (PHI/WAS, BOS/NYK; 4 teams as diagnostic rosters: 44 verified-played supported, 17 pending/unsupported, 7 verified-DNP; 68/68 marginals preserved; same-game Spearman 0.40–0.43; one-game-week weekly-high CRPS identical to independent as expected).
- The 17 unsupported player-games match this diagnostic's accounting for the 4 real fixture team-games exactly: 68 = 44 `verified_played` + 7 `verified_dnp` + 17 `unverified` (8 official-zero roster players absent from the box score + 9 non-zero roster players absent from the box score). They were reported as `unverified` / unsupported and never as zero in either package.
- Hash history: an intermediate regeneration at ~04:26 UTC produced manifest hash `6e668cc9…`; the directory was re-frozen at ~05:05 UTC with a deterministic fixture (no wall-clock field). The current, pinned hash is `7373bc82…` and is stable across rebuilds and `--check` (`--check` run after the final rebuild: reproducible true, hashes `7373bc82…` / `bb45a57d…`).
- No changes requested by II.6; no reopen of task-10 or fixture change was needed.

## Reviewer corrections applied (2026-12-31)

Review: `implementation/prospective-2027/coordinator/review-ii5-ii8.md` §2 F1–F11 + §7 item 2; verdict pass-with-findings (minor only). Applied: F1 shared-OT statement corrected (report/handoff/README); F2 serialized-fixture tolerance documented (≤5.0e-6; serialized 1e-5 vs in-memory 1e-6/1.42e-13; `constraints.serializedFixture`, `fixture.serialized`, tests); F3 oracle-coverage footnote + `oracleCoverageArtifact`; F4 `predictions.npz` now float64 and Brier exact-reproduction claim qualified/test-guarded; F5 cohort/status wording + raw `reportStatus`; F6 stale `strict_no_status` docstring/param removed; F7 line-audit wording + `lineAudit.breakdown`; F9 unreported FPTS cov80 0.77→0.83 + subgroup `fptsCoverage50/80`; F10 exact competing 320-draw means; F11 `hashes.json` + fixture/evidence `SHA256SUMS` (+ `--manifests-only`, `--check` manifest verification, tests); `python -m model.fixture_integrity verify` now discovers `model/fixtures/prospective-2027/rotation/SHA256SUMS` as `active_fixture` (5/5 entries ok) and the batch check returned `ok:true`, `problems: []` (2026-12-31). F8 (availability basis) remains disclosed as before; strict no-status sensitivity still not run. Metrics, scorecards, gate recommendation and fixture bytes are unchanged. Newly discovered during F1: OT-period inference defect in `build_diagnostic.py` (drawn OT ∈ {0,2}; see above/report §7 item 6) — deferred because the fix changes fixture bytes/hash and II.6's pinned dependency; disclosed as a required fix before any future fixture/protocol revision.

## Open dependencies / follow-ups

0. **OT-period inference defect (new, deferred):** `_game_ot_periods` divides both teams' OT player-seconds by 25 instead of 50 team-minutes per period; drawn OT periods `{0,2}` not `{0,1,2}`; aggregate mean budget 242.44 vs actual 242.50, but 1OT never drawn (actual OT game `0022500321` budget 265 → mean drawn budget 245.6) and 2OT draws carry +50; per-team-game mean |drawn−actual budget| 3.25 min (~0.3 min/player). Realized-oracle arm uses actual totals and is unaffected; headline contrast/gate small effect. Fix in any next fixture/protocol revision (then re-pin hash and notify II.6).
1. **Availability hedging vs played-only grading:** the shared runner scores accuracy on verified_played outcomes only; availability hedging is penalised there while helping DNP outcomes (supplementary nonappearance-inclusive view). Decide the primary view for any future predeclared comparison (or report both).
2. **Origin-known open-minute allocation:** real diagnostic had no origin-known two-player depth-chart evidence; `competitionGroups` were exercised only in the audit fixture; real open minutes were spread by equal-weight water-filling. Role-weighted projection or declared competitions are candidate improvements.
3. **Strict no-status sensitivity:** archived injury statuses used as publication-only diagnostic availability evidence (ingestion later than origin, `publication_only_archive_ingested_later`); a strict no-status sensitivity run (appearance-rate availability only) was not run in this bounded pass.
4. **Realized upper-bound approximation:** 3 unmodelled participants used a pooled-teammates fallback profile; no cap-clipped participants; 1 official-zero participant (Out-report player who played 11.7 min) included in the oracle arm for a true ceiling.
5. **II.6 integration:** fixture frozen and notified; combined feasible-team weekly arm and any weekly mapping of the 4 real games are II.6's work; `weeklyCaseKey` not added (not needed per II.6).
6. **Reviewer-owned:** matched comparisons, candidate selection and any protocol registration/release decision remain with the reviewer; this arm is descriptive evidence only and does not qualify for release.

## Artifact inventory

`build_diagnostic.py`, `diagnostic-summary.json` / `run-metadata.json`, `scorecard-summary.json`, `cases.jsonl`, `outcomes.jsonl`, `predictions.npz` (float64), `case-meta.json`, `team-draw-ids.json`, `scorecard/{scorecard.json,scorecard-tables.md}`, `scorecard-realized-upper-bound/`, `scorecard-nonappearance-inclusive/`, `hashes.json`, `SHA256SUMS`, `handoff.md`, `runbook-addendum.md`; fixture under `model/fixtures/prospective-2027/rotation/` (`manifest.json`, `team-games.json`, `draws.jsonl`, `expected.json`, `README.md`, `SHA256SUMS`); report at `implementation/part-2-task-5-team-rotation-20261230-211358.md`. `hashes.json` is the authoritative artifact manifest (25 entries; project-relative paths; `artifactDigest`); evidence `SHA256SUMS` covers the evidence dir incl. `hashes.json`; fixture `SHA256SUMS` covers the fixture dir incl. `README.md`.
