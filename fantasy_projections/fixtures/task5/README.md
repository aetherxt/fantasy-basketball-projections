# Task 5 schedule fixtures

All files in this directory are synthetic/local fixtures. None contains a
fabricated verified actual start, verified week boundary, or verified Sleeper
calendar transcription. Every synthetic boundary row is marked
`verified: false`; every `verifiedTipoff` is `null`.

| File | Scenario |
| --- | --- |
| `nba_schedule_raw.json` | Leading-zero game IDs, statuses, a true one-game week for BOS (week 8), a postponed MIA–CHI game with no tipoff, and an unresolved postponed game. |
| `nba_schedule_raw_rev2.json` | Same game IDs as revision 1; MIA–CHI (`0022600805`) moves from week 8 to week 9 and MIL–CLE (`0022600806`) changes tipoff. Unknown actual starts remain null. |
| `boundaries_week8_week9.json` | Explicit local Sleeper-calendar-shaped boundary fixture, unverified synthetic source. |
| `boundaries_shortened_extended.json` | Shortened week 8 and extended week 9 contiguous boundaries. |
| `boundaries_2027.json` | Season rollover boundary fixture for 2027. |
| `nba_schedule_raw_2027.json` | Season rollover NBA schedule fixture for 2027-28 preserving `0022700001`. |
| `schedule_contract.json` | Task 6 contract-shaped `schedule.json` with `scheduleVersion`, `knownFrom`, `boundaries`, and `games`; unverified synthetic source. |

## Exact commands

```sh
DB=/tmp/opencode/task-5-fixture.sqlite3
cp data/player-projections.sqlite3 "$DB"   # run from the track copy
python3 -m fantasy_projections.schedule --db "$DB" migrate
python3 -m fantasy_projections.schedule --db "$DB" import-nba \
  --file fantasy_projections/fixtures/task5/nba_schedule_raw.json \
  --known-from 2026-12-01T00:00:00Z
python3 -m fantasy_projections.schedule --db "$DB" import-nba \
  --file fantasy_projections/fixtures/task5/nba_schedule_raw_rev2.json \
  --known-from 2026-12-14T12:00:00Z
python3 -m fantasy_projections.schedule --db "$DB" import-boundaries \
  --file fantasy_projections/fixtures/task5/boundaries_week8_week9.json \
  --league 1411448359499075584 --season 2026 --known-from 2026-12-01T00:00:00Z
python3 -m fantasy_projections.schedule --db "$DB" import-fixture \
  --file fantasy_projections/fixtures/task5/schedule_contract.json \
  --league 1411448359499075584
python3 -m fantasy_projections.schedule --db "$DB" show \
  --league 1411448359499075584 --season 2026 --game-id 0022600805
```

The same boundary-only fixture can be loaded through `schedule.load_fixture`
(programmatically or through `python3 -m fantasy_projections schedule
import-fixture --file ... --league 1411448359499075584 --known-from ...`).
Boundary-only fixtures require a `knownFrom` argument when used with
`load_fixture`.

Replace `--source sleeper_matchup_calendar --verified` only when the boundary
file is an actual local transcription of the league's Sleeper matchup calendar;
never mark a synthetic fixture verified. These fixtures carry explicit
`"verified": false` rows, which take precedence over `--verified`; remove or
update those row flags only in a genuine verified transcription.
