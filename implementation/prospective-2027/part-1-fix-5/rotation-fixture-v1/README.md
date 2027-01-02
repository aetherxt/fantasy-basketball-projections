# Part II.5 feasible-rotation fixture (for Part II.6 and reviewers)

Evaluation-only, retrospective/diagnostic fixture. It never changes serving defaults,
saved forecasts or the official Doubtful/Out policy, and it is never release evidence
(`activationAllowed=false`, `evidenceRole="development"`).

- **fixtureId:** `prospective-2027-rotation-fixture-1`; **fixtureVersion:** `rotation-fixture-1`
- **drawCount:** 320 aligned team draws per team-game
- **Pinned hashes (unchanged since the 2026-12-31T05:05Z deterministic freeze):**
  - `manifest.json` SHA-256: `7373bc82dfa86a20d25bbdc4bc7ea28ef883b87be41a8b36f1d191d3173f1d62`
  - `fixtureDataSha256`: `bb45a57dac4b4d568c33d47cc1db62f3ce8644adbdabdbd808a2fbddfecb5b7b`
  - `team-games.json` `93ecc38aab3c73e817a085890fe3dfef75cd2ef5e78325b41c873608a899ddde` (4,511,447 B)
  - `draws.jsonl` `6faba58e68c095b5a233f48aae37d5d9c5be83f880099e99196a74e29dc5d213` (8,524,635 B)
  - `expected.json` `2a37c6fe95947840e01466e12d511034c9473566ba38575cfaaf23ed4e83740f` (22,884 B)
- **Checksums:** `SHA256SUMS` in this directory verifies every other file here
  (`manifest.json`, `team-games.json`, `draws.jsonl`, `expected.json` and this README); `../../../../implementation/prospective-2027/part-2-task-5/hashes.json` and
  its `SHA256SUMS` cover the evidence directory, this fixture, module/tests and report.
- **Owner / report:** `ii5-rotation`, `implementation/part-2-task-5-team-rotation-20261230-211358.md`
  (corrections note at the end); handoff: `implementation/prospective-2027/part-2-task-5/handoff.md`.
- **Review:** `implementation/prospective-2027/coordinator/review-ii5-ii8.md` §2 (F1–F11).

## Contents

| File | Role |
| --- | --- |
| `manifest.json` | fixture identity, draw count, budget/ID policy, team-game list, player-game keys, audit cases/probes, file hashes |
| `team-games.json` | 11 team-games: per-team-game `teamDrawIds[320]`, `gameDrawIds[320]`, `otPeriods[320]`, `budgetByDraw[320]`, `residualBucket{target[320], minutes[320], bounds, mean, sd}`, `players[]` with per-player aligned `independentMinutes[320]`, `minutes[320]` (feasible exposures), `fpts[320]`, `asIssuedMedianMinutes`, `asIssuedMedianFpts`, `bounds`, `status`, `eligible`, `officialZero`, `teamDrawIds`, `gameDrawIds`; embedded `constraints`/`transfers` |
| `draws.jsonl` | one row per (team-game, draw): `teamDrawId`, `gameDrawId`, `teamGameId`, `season`, `gameId`, `team`, `drawIndex`, `otPeriods`, `budgetTotal`, `residualMinutes`, `residualTarget`, `players:[{playerId, minutes, fpts, boxLine}]` |
| `expected.json` | pinned manifest/data hashes, per-team-game constraint/transfer summary, audit case semantics, `auditProbes` (structured-failure specs + expected/observed reasons) |
| `SHA256SUMS` | SHA-256 of every file in this directory except itself |

11 team-games / 114 player-games / 320 draws each (~13 MB):

- **Real replay team-games (4):** season 2025, games `0022500318` (PHI @ WAS) and
  `0022500320` (BOS @ NYK), targetDate 2025-12-02, E1 origin `2025-12-01T23:45:00Z`
  (`manifest.metadata.realTeamGameIds`). Use `team`/`gameId`/`targetDate`/`originSlot`
  to map team-weeks. Note: in the II.5 diagnostic these two games are part of the
  development-window retrospective slice; II.6's Task 2 overlap is 0 (different season).
- **Synthetic audit team-games (7):** season 2027, games `0022700001`–`0022700006`,
  teams `9900000001`–`9900000012` (`manifest.auditCaseTeamGames`):
  `competing_open_minutes`, `confirmed_teammate_absence` (official `Out` + declared
  absence), `bench_missing_residual` (unmodelled bench → residual bucket), `no_ot`,
  `shared_ot` (both teams of one game).

## ID contract

- `teamGameId = "season|gameId|team"`; `playerGameKey = "season|gameId|playerId"`.
- `teamDrawId = "{teamGameId}|d{drawIndex:03d}"` — one row per team-game per draw,
  **shared by all players on that team** (per-player arrays are aligned by draw index
  0..319; each player's `teamDrawIds` equals the team-game list).
- `gameDrawId = "{season}|{gameId}|d{drawIndex:03d}"` — shared by the home and away
  team draws at the same draw index.
- `draws.jsonl` rows are ordered by team-game then draw index; `drawIndex` 0..319 is the
  aligned position in every per-player array. Diagnostic `team-draw-ids.json` carries
  the same IDs for the full 20-team-game diagnostic.

## Overtime (corrected F1)

**All games in this fixture use a game-level shared OT draw:** both teams of a game
carry identical `otPeriods`, identical `budgetByDraw = 240 + 25*otPeriods`, and identical
`gameDrawIds` at each draw index, with `otSource = "shared_game_draw"`.

- Real game `0022500318` (PHI/WAS, both team-games): OT counts `{0: 294, 2: 26}`.
- Real game `0022500320` (BOS/NYK, both team-games): OT counts `{0: 318, 2: 2}`.
- Synthetic `shared_ot` game `0022700006` (both teams): `{1: 146, 0: 140, 2: 34}`.
- Synthetic audit cases `competing_open_minutes`, `confirmed_teammate_absence` (2),
  `bench_missing_residual`, `no_ot`: `otSource = "drawn"`, `otPeriods = 0` on every draw
  (i.e. budget 240); the `no_ot` case fixes OT probability `[1,0,0]`.

An earlier II.5 handoff/report sentence said the 4 real fixture team-games drew OT
independently per team; that was **false** and is corrected here and in the report §5 /
handoff. II.6's pairing on `gameDrawId`/draw index and its same-game dependence results
are unaffected (and shared OT in those real games is consistent with same-game
dependence).

**Known limitation (disclosed in the 2026-12-31 corrections, not changed here):** OT
period inference in `build_diagnostic.py` (`_game_ot_periods`) counts both teams' OT
player-seconds but divides by 25 instead of 50 team-minutes per period, so games that
went to OT are recorded as 2 periods. Consequently drawn OT periods are `{0, 2}` rather
than `{0, 1, 2}`: the aggregate mean budget is close to actual (242.44 vs 242.50 across
the 20 diagnostic team-games), but 1OT games are never drawn and 2OT draws carry +50
minutes. The realized-lineup oracle arm uses actual team totals and is unaffected. In
this fixture the effect is that the two real games (actually no-OT) carry 2OT draws
(26/320 and 2/320; mean budget 244.06 and 240.31 vs actual 240). Fixing this changes OT
draws and therefore fixture bytes/hashes, so it is deferred to the next fixture
revision; do not use this fixture's OT distribution as an origin-known OT model for any
future protocol. See the corrections note in the report §7.

## Serialized budget tolerance (F2)

`team-games.json` / `draws.jsonl` store player minutes and residual minutes at **6 decimal
places**. Re-summing the serialized arrays therefore deviates from `240 + 25*otPeriods` by
up to **5.0e-6** (1,332/3,520 draws exceed 5e-7 = half a rounding unit; 782–902/3,520 exceed
1e-6 depending on floating-point summation order; `math.fsum` gives 782 and max
5.0000000158e-6).

- **Use tolerance `1e-5` for serialized fixture sums.**
- The embedded per-team-game `constraints` fields and the diagnostic in-memory constraints
  are computed **pre-rounding** at tolerance `1e-6`: team total == budget rate 1.0, max abs
  error `1.42e-13`.
- Tests assert the serialized tolerance (`<= 1e-5`) and the documented counts; this is a
  serialization-rounding artifact only, not a constraint violation (`bounds`,
  `residual bounds`, `nonnegative`, `official-zero exactly zero` are exact).

## Box lines and exact rescoring

Every `draws.jsonl` player entry carries a complete canonical 16-count `boxLine` plus
`min`. Points are derived from made shots
(`pts = 2*(fgm - fg3m) + 3*fg3m + ftm`), makes/attempts identities hold, and `fpts` is
exactly `model.score(boxLine, PRIMARY_WEIGHTS)` under scoring revision
`37f110a6426b573b`. Audit totals: 36,480 fixture lines (11 team-games × 320 × player-games)
are coherent: 21,760 real-fixture lines checked in the diagnostic audit, 14,720 synthetic
lines validated at generation, 0 score mismatches, 0 points-identity mismatches, 0
canonical errors; plus 87,040 independent-arm lines audited (272 issued player-games × 320).
Official-zero players carry all-zero lines/minutes/FPTS.

## Realized-lineup oracle caveat (F3)

The separate realized-lineup upper-bound arm (not in this fixture) uses actual
participants / actual minutes / actual OT periods as a point mass at `round(actual, 6)`.
Its minutes `coverage` 0.359/0.359 equals the share of actual minutes representable at
6 dp (78/217) and is a strict-equality/rounding artifact, not interval calibration; it is
footnoted in the diagnostic and in `realizedLineupUpperBound.oracleCoverageArtifact`.

## Reproducing / consuming

```sh
cd /home/aether/Documents/fantasy/fantasy-projections
# rebuild diagnostic + fixture (deterministic; ~45-60 s) and rewrite checksum manifests:
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python \
  implementation/prospective-2027/part-2-task-5/build_diagnostic.py
# verify reproducibility without writing (also verifies SHA256SUMS/hashes.json):
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python \
  implementation/prospective-2027/part-2-task-5/build_diagnostic.py --check
# rewrite only hashes.json/SHA256SUMS from files on disk after a doc-only edit:
... build_diagnostic.py --manifests-only
# tests (includes manifest, serialized-tolerance, OT-sharing and float64-npz guards):
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python -m unittest model.test_challenger_rotation
```

```python
from model import challenger_rotation as cr

fixture = cr.load_rotation_fixture()          # verifies file + manifest hashes
player = cr.player_game_draws(fixture, "2025|0022500318|1610612755")
# player["minutes"][d], player["fpts"][d], player["boxLines"][d],
# player["teamDrawIds"][d], player["gameDrawIds"][d], player["asIssuedMedianFpts"], ...
```

`load_rotation_fixture(include_draws=False)` skips loading `draws.jsonl` when only the
per-player minute/FPTS arrays are needed. `expected.json` `auditProbes` can be replayed
with `cr.simulate_team_rotation(probe["spec"], on_infeasible="abstain")` → expected
`CAPS_BELOW_BUDGET` / `FLOORS_ABOVE_BUDGET` / `NEGATIVE_BOUNDS` / `MISSING_TEAM`.
