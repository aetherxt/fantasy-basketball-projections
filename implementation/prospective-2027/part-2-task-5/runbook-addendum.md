# Runbook addendum — Part II.5 shared team rotation (diagnostic only)

These commands are experimental/diagnostic; they never change serving defaults, saved forecasts or the official Doubtful/Out policy. Run from the project root with `PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python`.

## Focused tests

```sh
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python -m unittest model.test_challenger_rotation
# Ran 43 tests in ~5 s — OK
```

## Rebuild the bounded retrospective diagnostic + Part II.6 rotation fixture

Read-only replay DB: `data/eval/20261229/dec16-29/working/coverage.sqlite3`. Deterministic; writes under `implementation/prospective-2027/part-2-task-5/` and `model/fixtures/prospective-2027/rotation/` (~45–60 s, bounded memory < ~1 GB).

```sh
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python \
  implementation/prospective-2027/part-2-task-5/build_diagnostic.py
```

Expected tail: `[ii5] done in ~45–60s; player-games 338, team-games 20, fixture 11 team-games`.

## Reproducibility check (no writes)

Recomputes the diagnostic in memory and compares saved sections plus the on-disk fixture manifest hash.

```sh
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python \
  implementation/prospective-2027/part-2-task-5/build_diagnostic.py --check
```

Expected: `"reproducible": true`, `"mismatchedSections": []`, `"countsMatch": true`, saved/current/fresh fixture manifest SHA-256 all `7373bc82dfa86a20d25bbdc4bc7ea28ef883b87be41a8b36f1d191d3173f1d62`.

## Consume the rotation fixture (Part II.6 and reviewers)

```python
from model import challenger_rotation as cr

fixture = cr.load_rotation_fixture()                  # verifies file + manifest hashes
team_games = fixture["teamGames"]                     # 11 team-games (4 real 2025 games + 7 synthetic audit)
player = cr.player_game_draws(fixture, "2025|0022500318|1610612755")
# player["minutes"][d], player["fpts"][d], player["boxLines"][d], player["teamDrawIds"][d]
# player["gameDrawIds"][d], player["asIssuedMedianMinutes"], player["asIssuedMedianFpts"], ...
```

- Pin `model/fixtures/prospective-2027/rotation/manifest.json` SHA-256 `7373bc82dfa86a20d25bbdc4bc7ea28ef883b87be41a8b36f1d191d3173f1d62` and `fixtureDataSha256` `bb45a57dac4b4d568c33d47cc1db62f3ce8644adbdabdbd808a2fbddfecb5b7b`.
- `load_rotation_fixture(include_draws=False)` skips loading `draws.jsonl` when only per-player minute/FPTS arrays are needed.
- Recorded `expected.json` `auditProbes` can be replayed: `cr.simulate_team_rotation(probe["spec"], on_infeasible="abstain")` returns the expected structured reason (`CAPS_BELOW_BUDGET`, `FLOORS_ABOVE_BUDGET`, `NEGATIVE_BOUNDS`, `MISSING_TEAM`).

## Interpreting diagnostic output

- `diagnostic-summary.json` / `run-metadata.json` → `counts`, `constraints`, `transfers`, `availabilityModel`, `subgroups`, `lineAudit`, `realizedLineupUpperBound`, `fixture`.
- `scorecard/` = primary shared-runner comparison (`independent_exposure` control vs `feasible_rotation` candidate; 217 authoritative verified-played cases; 2,000-rep week-block + player-cluster bootstrap, seed 20261220).
- `scorecard-realized-upper-bound/` = **separate** diagnostic comparing `feasible_rotation` vs `realized_lineup_oracle` (oracle exposure; never an eligible arm).
- `scorecard-nonappearance-inclusive/` = supplementary calibration view with verified DNP scored as zero actual minutes/FPTS (unverified excluded); not the primary comparison.
- `predictions.npz` carries the aligned 320-draw arrays (`independent_*`, `feasible_*`, `realized_*` fpts/minutes/status) plus `caseKeys`, `playerGameKeys`, `teamGameIds`, `playerIds`, `seed`, `drawIds`; `team-draw-ids.json` gives `teamDrawIds`/`gameDrawIds` per team-game.
- Labels: `retrospectiveDiagnostic=true`, `diagnosticOnly=true`, `activationAllowed=false`, `evidenceRole="development"`; never release or confirmation evidence.
