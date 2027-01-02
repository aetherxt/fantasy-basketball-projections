# Prospective-2027 rotation fixture (version 2)

Feasible team-rotation fixture consumed by the Part II.6 joint-weekly
diagnostic and reviewers after the Part I Fix 5a OT-inference correction.

- **fixtureId:** `prospective-2027-rotation-fixture-2`; **fixtureVersion:** `rotation-fixture-2`
- **Diagnostic edition:** `part-2-task-5-team-rotation-diagnostic-2`
- **OT inference:** `ot-period-inference-1` (both-team 50 player-minutes/3000 s
  per OT period; one-complete-team 25 player-minutes/1500 s per period;
  explicit verified period evidence; team-minutes fallback). Unlike v1, drawn
  OT is `{0, 1, 2}` rather than `{0, 2}`.
- **Pinned hashes:**
  - `manifest.json` SHA-256: `fb44288140520644e1d38801658825dbfe21f56e9f2840738d78bb7327c3fdab`
  - `fixtureDataSha256`: `0174711d90b480dd1b51a7364ba3d16ef538b85a546888472d559fa665a2bfbe`
  - `team-games.json` SHA-256: `148f1c31690b67feb38b7f33c18d940968effbfc6a05e7481c48856062e7ce60`
  - `draws.jsonl` SHA-256: `8644fe99d644c0b0cb92f250624d336a45eec69dd3e20d30006c5ac3f62d26be`
  - `expected.json` SHA-256: `b39ef89a22d6e75b7878fd32a6aaa98c043b419d8ffebab2136d642dcb29918b`
- **Provenance:** regenerated 2027-01-02 UTC with
  `implementation/prospective-2027/part-2-task-5/build_diagnostic.py --db data/player-projections.sqlite3
  --out implementation/prospective-2027/part-2-task-5/diagnostic-2
  --fixture-root model/fixtures/prospective-2027/rotation --replace-fixture`
  against the locally rebuilt archive-derived database (see
  `plan/implementation-agent.md`; DB snapshot SHA-256
  `dfc8c5be4117d71d6658cff4480b1d42999a17330421d361f9a437b5072415ea`, archive
  through 2026-12-31). The original Dec 16-29 replay coverage DB was absent;
  the rebuild was used instead and this provenance difference is disclosed in
  the diagnostic evidence and reports.
- **Archived version 1 (byte-identical):**
  `implementation/prospective-2027/part-1-fix-5/rotation-fixture-v1/`
  (`manifest.json` SHA-256
  `7373bc82dfa86a20d25bbdc4bc7ea28ef883b87be41a8b36f1d191d3173f1d62`,
  `fixtureDataSha256`
  `bb45a57dac4b4d568c33d47cc1db62f3ce8644adbdabdbd808a2fbddfecb5b7b`,
  fixture version `rotation-fixture-1`). Retained only for reproducing the
  archived Part II.6 outputs; `reuseAllowed=false` for new work because its
  drawn OT distribution double-counted periods.

## Content

- 11 team-games / 114 player-games / 320 aligned draws: 4 real 2025-12-02
  team-games (PHI/WAS `0022500318`, BOS/NYK `0022500320`) plus 7 synthetic
  audit team-games (`competing_open_minutes`, `confirmed_teammate_absence`
  (2), `bench_missing_residual`, `no_ot`, `shared_ot` (2)).
- Same schema and ID contract as v1: `teamGameId = season|gameId|team`,
  `playerGameKey = season|gameId|playerId`, `teamDrawId =
  f"{teamGameId}|d{drawIndex:03d}"`, `gameDrawId =
  f"{season}|{gameId}|d{drawIndex:03d}"`; both teams share the game-level OT
  draw (`otSource="shared_game_draw"`), budgets `240 + 25*OT`, player cap
  `min(upper, 48 + 5*OT)`.
- Serialized minutes/residual are stored at 6 dp; compare re-summed serialized
  budgets with tolerance `1e-5` (observed max deviation `5.0e-6` over 19
  buckets; in-memory constraints are `1e-6`, max `1.42e-13`).
- `expected.json` carries `auditProbes` (structured infeasibility reasons
  `CAPS_BELOW_BUDGET`, `FLOORS_ABOVE_BUDGET`, `NEGATIVE_BOUNDS`,
  `MISSING_TEAM`), fixture hashes and the v2 `otInference` policy; replay
  probes with `challenger_rotation.simulate_team_rotation(probe["spec"],
  on_infeasible="abstain")`.
- `otPeriods` distributions for the four real team-games in this v2 fixture:
  `0022500318` `{0: 294, 1: 17, 2: 9}` per team, `0022500320` `{0: 318, 1: 2}`
  per team (v1 was `{0: 294, 2: 26}` and `{0: 318, 2: 2}`).
- Realized-oracle arm (`realized_lineup_oracle`) is a separate upper-bound
  diagnostic, never an eligible arm; its point-mass coverage values are a
  rounding artifact, not interval calibration.

## Verification

```sh
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python \
  -m unittest model.test_challenger_rotation model.test_challenger_joint_weekly
PYTHONDONTWRITEBYTECODE=1 model/.venv/bin/python -m model.fixture_integrity verify
```

Part II.6 outputs under `implementation/prospective-2027/part-2-task-6/`
remain the archived runs against version 1 and pin its manifest hash; a full
II.6 rerun against this v2 fixture is blocked by missing Task 2 retained
predictions and Dec 29 Sleeper run sources (see
`implementation/prospective-2027/part-2-task-6/rotation-ot-fix-recheck.md`).
The loader (`challenger_joint_weekly.load_rotation_package`) reads and
hash-verifies this v2 fixture unchanged.
