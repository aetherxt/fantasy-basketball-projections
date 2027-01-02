# Part II.6 dependency recheck — Fix 5a rotation OT-period fix

- **Owner:** `fix5-rotation` (Fix 5a, shared task `task-2`); Part II.6 outputs are owned by `ii6-weekly`.
- **Status:** **inspected / first-order recheck complete; v2 real fixture regenerated and active (2027-01-02 UTC, from the rebuilt archive-derived DB); full II.6 rerun still BLOCKED** by missing Task 2 `predictions-merged.npz` and Dec 29 Sleeper run sources. No Part II.6 output, pin, test or checksum was edited; all current II.6 outputs remain internally valid for the **archived version-1 rotation fixture** (`manifest.json` SHA-256 `7373bc82dfa86a20d25bbdc4bc7ea28ef883b87be41a8b36f1d191d3173f1d62`), which is preserved byte-identically at `implementation/prospective-2027/part-1-fix-5/rotation-fixture-v1/`. The active fixture is now `prospective-2027-rotation-fixture-2` (`manifest.json` `fb442881…`; `fixtureDataSha256` `0174711d…`).
- **Update 2027-01-02 UTC:** after the main DB rebuild, `build_diagnostic.py --db data/player-projections.sqlite3 --out implementation/prospective-2027/part-2-task-5/diagnostic-2 --fixture-root model/fixtures/prospective-2027/rotation --replace-fixture` regenerated the real v2 package (68.24 s; `--check` reproducible true, 24 artifact entries ok, saved/current/fresh fixture manifest `fb442881…`); OT draws for real games are `{0:294,1:17,2:9}` (0022500318) and `{0:318,1:2}` (0022500320) per team; constraints 1.0; 0 line-audit mismatches. `tests/test_challenger_joint_weekly.py` hard-coded v1 ids at lines ~572/~1232 were updated to v2; `tests/test_challenger_rotation.py` active-fixture assertions now expect v2 and verify the archived v1 copy. **Provenance:** the original Dec 16-29 replay DB is still absent; the rebuilt archive-derived DB was used (disclosed in evidence/gate), so this is not an exact original-vintage rerun. **Partial v2 recheck performed (2027-01-02T01:10Z):** `rotation_v2_recheck.py` ran the two scenarios that do not need Task 2 merged predictions against the active v2 fixture and wrote `rotation-v2-recheck/` (`recheck-summary.json`, `fixture-evaluation.json`, `fixture-summary.json`, `ii5-feasible-real-games.json`, `ii5-feasible-real-games-summary.json`). Fixture evaluation: counts and armRows unchanged (synthetic fixture uses the identity stub; rotation metadata now reports v2). `ii5-feasible-real-games`: 68 player-games / 44 supported / 68 one-game weeks equal to v1, but all five arms changed slightly (weekly-high CRPS 3.104713→3.113891, meanBrier 0.084984→0.085152; matchup home-win Brier e.g. independent 0.037754→0.036216, feasible_team_combined 0.036758→0.035352; mean predicted home win changes ~0.006–0.02). Scenario A (`task2-real-team-weeks`) not rerun: `predictions-merged.npz` and Dec 29 Sleeper sources absent. Archived II.6 outputs were not modified and remain v1-only. Remaining rerun requirement: restore Task 2 cases/outcomes/`predictions-merged.npz` and Dec 29 Sleeper sources, run `run_diagnostic.py`, re-pin II.6 outputs to `fb442881…`/`0174711d…`.
- **Trigger:** Fix 5a (`plan/tasks.md` Part I Fix 5, rotation OT counts) corrects `build_diagnostic.py::_game_ot_periods`, which divided both teams' overtime player-seconds by 25 instead of 50 team-minutes per period and therefore drew OT periods from `{0, 2}` only. The fixed runner emits **version 2**: `diagnosticEdition=part-2-task-5-team-rotation-diagnostic-2`, `fixtureId=prospective-2027-rotation-fixture-2`, `fixtureVersion=rotation-fixture-2`, `otInferenceVersion=ot-period-inference-1`.
- **Gate marker / handoff:** `implementation/prospective-2027/part-1-fix-5/rotation-version-gate.json`, `rotation-handoff.md`.

## 1. What is pinned today (version 1; untouched)

| Where | Pin | Value |
| --- | --- | --- |
| `ii5-feasible-real-games.json`, `ii5-feasible-real-games-summary.json` | `rotation.manifestSha256` (and top-level `fixtureId`/`manifestSha256` in the full artifact) | `7373bc82dfa86a20d25bbdc4bc7ea28ef883b87be41a8b36f1d191d3173f1d62` |
| `diagnostic-summary.json` | `rotationFixture.manifestSha256`, `fixtureArtifacts.rotationFixtureManifest.sha256`, `fixture`/`rotation` nested blocks | `7373bc82…` |
| `fixture-evaluation.json`, `fixture-summary.json` | `rotation` block (`fixtureId`, `manifestSha256`) | `prospective-2027-rotation-fixture-1`, `7373bc82…` |
| `handoff.md` (§ II.5 dependency, changed-file table, history) | textual pins | `7373bc82…`, `bb45a57d…`, `93ecc38a…`, `6faba58e…`, `2a37c6fe…` |
| `runbook-addendum.md` | textual pin | `7373bc82…` |
| `implementation/part-2-task-6-joint-weekly-20261230-213004.md` | § II.5 fixture (lines 40–43), open II.5 fixture note (lines 354–357), corrections/unchanged-bytes note (lines 409–412) | `7373bc82…` |
| `tests/test_challenger_joint_weekly.py` | hard-coded fixture id in `test_fixture_mode_uses_rotation_stub_for_uncovered_games` (line ~572) and `test_real_rotation_fixture_available_and_parsed` (line ~1232) | `"prospective-2027-rotation-fixture-1"` |

`model/challenger_joint_weekly.py` is version-agnostic: `load_rotation_package(root)` calls `challenger_rotation.load_rotation_fixture(root, verify=True)` and reports the on-disk `fixtureId`/`fixtureVersion`/`manifestSha256`; `_parse_rotation_dir` reads the same `manifest.json`/`team-games.json`/`draws.jsonl` schema. **No `challenger_joint_weekly.py` code change is required for version 2.**

## 2. Recheck performed in this pass (as far as possible without the inputs)

1. **Version-1 bytes and II.6 outputs unchanged.** `model/fixtures/prospective-2027/rotation/` still verifies (`model.fixture_integrity verify` → active fixture `SHA256SUMS` 5/5 ok); `model.test_challenger_joint_weekly` passes unchanged; the archived v1 evidence `SHA256SUMS`/`hashes.json` still verify against preserved v1 code bytes (`part-1-fix-5/rotation-v1-code/`; see `tests/test_challenger_rotation.py` `FixtureTests`).
2. **Version-2 loader compatibility (synthetic rehearsal fixture only).** A version-2 fixture was emitted by the fixed builder on a compact synthetic replay DB (never written to `model/fixtures/prospective-2027/rotation/`): `fixtureId=prospective-2027-rotation-fixture-2`, `fixtureVersion=rotation-fixture-2`, `manifest.json` SHA-256 `a711b68fe5568f845777dd948e46dd254916de7776810abdf31d2a257bf3655a`, `fixtureDataSha256` `c26e94d30ab13d6598b6d539356585dca5dd64e2323041abc5da856a83c7badc`, 11 team-games / 114 player-games / 320 draws, real games `0022500318`/`0022500320` sharing game-level OT draws in `{0,1,2}`.
   - `challenger_joint_weekly.load_rotation_package(rehearsal_fixture_dir)` returned `source="real_rotation_fixture"`, `fixtureId="prospective-2027-rotation-fixture-2"`, `fixtureVersion="rotation-fixture-2"`, `manifestSha256="a711b68f…"`, `playerGames=114`, `teamGameIds` = the 11 manifest team-games. The loader verifies hashes and parses the v2 fixture with **no code change**.
   - Exact evidence: `implementation/prospective-2027/part-1-fix-5/rotation-synthetic/rehearsal-summary.json` → `jointWeeklyLoad`, `fixture`, `otEvidence`; raw bytes archived in `rotation-synthetic/rehearsal-outputs.tar.gz`.
   - This is a loader/format check only; it is **not** a rerun of the II.6 diagnostic and its synthetic numbers must not be used for re-pinning.
3. **Runner inspection.** `run_diagnostic.py::main()` takes no arguments and unconditionally runs scenario A (Task 2 real team-weeks), scenario B (`ii5-feasible-real-games`, 4 real fixture team-games = 68 player-games), and the synthetic weekly fixture, then writes `diagnostic-summary.json`, `*-evaluation.json`, `*-summary.json` and `SHA256SUMS`. Scenario B consumes the II.5 fixture through `cj.load_rotation_package()`; scenario A has 0 real-fixture coverage (2025-12-02 vs 2026-12 teams) so its arms are unchanged, but its `rotation` metadata block would report the v2 fixture id/hash. The fixture evaluation has 0 real coverage too (stub fallback) and its `rotation` metadata would similarly change.
4. **Inputs actually required to rerun II.6 (all absent in this checkout)** —
   - `data/eval/20261230/online-role-updates/cases/cases.jsonl.gz`, `cases/outcomes.jsonl.gz`, `predictions/predictions-merged.npz` (Task 2 retained artifacts);
   - `data/player-projections.sqlite3` (main DB; `people` mapping) — rebuilt and present since 2027-01-01/02 from public archive/Sleeper (see `plan/implementation-agent.md`); still not a substitute for the replay DB below;
   - `data/eval/20261229/dec16-29/refresh-runs/20261229T070133610379Z/sources` (Sleeper run sources);
   - plus the regenerated real v2 rotation fixture (blocked on `data/eval/20261229/dec16-29/working/coverage.sqlite3`).
   Without these, `run_diagnostic.py` cannot build its cases, and no output was regenerated here. (The weekly fixture itself is present at `model/fixtures/prospective-2027/weekly/`.)

## 3. What must be rerun and re-pinned when version 2 is generated for real

Precondition: real replay DB restored → run (from repo root, pinned interpreter, env `PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`):

```sh
model/.venv/bin/python implementation/prospective-2027/part-2-task-5/build_diagnostic.py --replace-fixture
model/.venv/bin/python implementation/prospective-2027/part-2-task-5/build_diagnostic.py --check
```

This emits v2 evidence under `implementation/prospective-2027/part-2-task-5/diagnostic-2/` and replaces `model/fixtures/prospective-2027/rotation/` with the v2 fixture (`--replace-fixture` is required because the existing fixtureId is version 1). **Archive v1 first** if side-by-side retention is wanted: `git show c6a4104:model/fixtures/prospective-2027/rotation/<file>` or copy the directory; the archived v1 evidence pins `7373bc82…` / `bb45a57d…`.

Then, in order:

1. **Part II.5:** update fixture `README.md` (v2 identity, OT policy, 0/1/2 counts, `serializedToleranceMinutes` from the v2 diagnostic, pins); re-pin `manifest.json` / `expected.json` / fixture `SHA256SUMS`; update `part-2-task-5/handoff.md` and report/addendum; copy/refresh the v2 evidence checksum manifests (`--manifests-only` after doc edits). Record the new fixture hashes in the gate marker and mark the blocker cleared.
2. **Part II.6 tests:** change the two hard-coded version-1 ids in `tests/test_challenger_joint_weekly.py` (lines ~572 and ~1232) to `prospective-2027-rotation-fixture-2`; run `model.test_challenger_joint_weekly`. No `challenger_joint_weekly.py` change is expected.
3. **Part II.6 rerun:** `model/.venv/bin/python implementation/prospective-2027/part-2-task-6/run_diagnostic.py`. Expected re-derived outputs: `ii5-feasible-real-games.json` + `-summary.json` (new fixture id/hash and new real-game feasible draws: v2 draws now include 1OT, prior histories include 1OT as 1, so real 0OT games can draw 1OT; all dependence, weekly-high, arm and marginals metrics and the `rotation` block change), `fixture-evaluation.json` + `fixture-summary.json` (`rotation` block id/hash only; stub fallback unchanged), `task2-real-team-weeks*.json` (`rotation` coverage metadata id/hash only; arms should be unchanged — verify), `diagnostic-summary.json` (`rotationFixture`, `fixtureArtifacts.rotationFixtureManifest`, scenario-B metrics), then `SHA256SUMS`.
4. **Re-pin prose:** `part-2-task-6/handoff.md` (lines ~39–45 and ~340), `runbook-addendum.md` (~18–19), `part-2-task-6-joint-weekly-20261230-213004.md` (~40–43, ~354–357, ~409–412); `implementation/README.md` and any plan text are coordinator-owned (not edited here).
5. **Part II.5 tests / archive:** `tests/test_challenger_rotation.py` `FixtureTests` currently asserts the archived v1 identity/hashes at the active fixture path and the archived v1 evidence values; once v2 replaces the active path, those archive assertions must point at an archived v1 copy (or be replaced by v2 pins), and `Fix5VersionGateTests`/gate marker/report must be refreshed with the real v2 hashes. The synthetic rehearsal archive remains labelled synthetic and is not re-pinned.
6. Re-run `model.test_challenger_rotation`, `model.test_challenger_joint_weekly`, `model.fixture_integrity verify`.

## 4. Why a partial rerun was not attempted

A rerun restricted to scenario B would still need `_task2_inputs()` (Task 2 outcomes/predictions) and `_sleeper_sources()` (rosters, league, player/people maps, Sleeper↔NBA mapping); both are absent. Reconstructing them from II.6's saved outputs would not be a real rerun and would risk blessing stale inputs, so it was not attempted. The only recheck that is both valid and possible in this checkout is the loader/format check in §2 plus the unchanged-v1 verification in §2.1.

## 5. Exact commands used for this recheck

```sh
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  model/.venv/bin/python -m unittest model.test_challenger_joint_weekly
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  model/.venv/bin/python -m model.fixture_integrity verify
# loader check on the synthetic v2 rehearsal fixture (also inside run_synthetic_rehearsal.py):
#   from model import challenger_joint_weekly as cj
#   cj.load_rotation_package("<rehearsal>/fixture")
```

No Part II.6 output was written; `implementation/prospective-2027/part-2-task-6/SHA256SUMS` is unchanged.
