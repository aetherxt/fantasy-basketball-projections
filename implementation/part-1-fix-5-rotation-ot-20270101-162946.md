# Part I Fix 5a — rotation OT-period inference (50 team-minutes per OT period, version 2)

**Status: code fix + tests + synthetic rehearsal complete; real version-2
diagnostic/fixture regenerated and re-pinned from the rebuilt archive-derived
database (2027-01-02 UTC), active fixture is now v2 with the archived v1
fixture preserved byte-identically; full Part II.6 rerun remains BLOCKED on
missing Task 2 predictions and Dec 29 Sleeper run sources. No archived
version-1 evidence byte was modified; no Part II.6 output was modified; final
integration commits are recorded in the merge log.**

- Task: shared `task-2` (`/home/aether/Documents/fantasy-basketball-projections`,
  baseline commit `c6a4104`; owner `fix5-rotation`).
- Plan item: [`plan/tasks.md`](../plan/tasks.md) Part I Fix 5, "Rotation OT
  counts": sum overtime across both teams with 50 total player-minutes per OT
  period, or infer periods from one complete team at 25 player-minutes per
  period; verify zero, one and two OT periods; before reusing the rotation
  package, regenerate it under a new version, re-pin its fixture hashes and
  recheck the dependent joint-weekly diagnostic.
- Handoff: [`implementation/prospective-2027/part-1-fix-5/rotation-handoff.md`](prospective-2027/part-1-fix-5/rotation-handoff.md).
- Version/gate/blocker marker:
  [`rotation-version-gate.json`](prospective-2027/part-1-fix-5/rotation-version-gate.json).
- Changed-file SHA-256 manifest:
  [`rotation-changed-files.json`](prospective-2027/part-1-fix-5/rotation-changed-files.json)
  (excludes itself).
- Synthetic rehearsal evidence:
  [`rotation-synthetic/rehearsal-summary.json`](prospective-2027/part-1-fix-5/rotation-synthetic/rehearsal-summary.json)
  + `rehearsal-outputs.tar.gz` (deterministic archive of generated v2
  evidence/fixture bytes), DB generator + orchestrator + 1.16 MB synthetic DB.
- Part II.6 dependency recheck:
  [`part-2-task-6/rotation-ot-fix-recheck.md`](prospective-2027/part-2-task-6/rotation-ot-fix-recheck.md).
- v1 archive proof: `part-1-fix-5/rotation-v1-code/` holds byte-identical
  `git show c6a4104:` copies of the three files whose v1 hashes the archived
  `hashes.json`/`SHA256SUMS` pin.

**Convention:** SHA-256 values are file-byte digests unless labelled canonical.
Synthetic rehearsal hashes are labelled synthetic and are **not** real re-pins.

## 1. Defect and fix

Version 1's `build_diagnostic.py::_game_ot_periods` summed both teams' OT
player-seconds (`quarter[4:]`) and divided by **25** team-minutes/period. Each
OT period is 5 minutes per team with five players on court = 25 team
player-minutes (1500 player-seconds) **per team** and **50 team player-minutes
(3000 player-seconds) across both teams**. Version 1 therefore double-counted:
drawn OT was `{0, 2}` instead of `{0, 1, 2}`; 1OT was never drawn, and 2OT draws
carried +50 minutes (the archived v1 real fixture games, actually 0OT, drew
`{0:294, 2:26}` / `{0:318, 2:2}`). The unused `_team_ot_seconds` helper had the
correct per-team 25-minute rule.

**New reusable DB-free helper** in `model/challenger_rotation.py`:
`infer_ot_periods(appearances, *, played=None, ...)` with
`OT_GAME_MINUTES_PER_PERIOD = 50.0`, `OT_INFERENCE_VERSION =
"ot-period-inference-1"`, `OT_INFERENCE_POLICY`. Rule, in order:

1. **Explicit verified game period evidence** — row `gamePeriods`/`gamePeriod`
   or reconciled `closing.periods`/`overtimePeriods` (max across played rows;
   `OT = periods - 4`), matching the fields `final_coverage` treats as verified
   duration evidence. Never inferred from totals.
2. **Quarter OT exposure** (`quarter[:4]` regulation, `quarter[4:]` overtime;
   non-verified `periodEvidence.quarter.status` disqualifies the row, same
   contract as `challenger_robust_workload.minutes_parts`). A team is
   *quarter-complete* only when it has ≥ 5 active played rows, every active row
   has valid nonnegative quarter cells, team regulation quarter player-minutes
   are within 2.0 of 240, team OT player-seconds are within 0.02 periods
   (~30 s) of a 25-minute multiple, and each active row's quarter minutes are
   within 1.0 of `min`.
   - both teams complete and agreeing: combined OT player-seconds / **3000 s
     (50 team-minutes)** per period;
   - exactly one complete team: that team's OT player-seconds / **1500 s
     (25 team-minutes)** per period;
   - complete teams disagree: the largest complete-team count.
3. **Team total minutes fallback** (partial/absent quarter cells):
   `round-half-up((teamMinutes - 240) / 25)`; most common team candidate wins,
   ties to the larger count.
4. **Unknown/no exposure → 0** (also all-zero/regulation games). Result clipped
   to `[0, MAX_OT_PERIODS]`; `estimate_ot_probabilities(max_periods=2)` folds
   3OT+ into the 2-period bucket.

**Audit of related inference:**

| Function | Verdict |
| --- | --- |
| `_game_ot_periods` | **Was wrong** (both teams ÷25); now a wrapper over `cr.infer_ot_periods(..., played=_is_played)`. |
| `_team_ot_seconds` / `_ot_seconds` | `_team_ot_seconds` was dead code but had the correct 25/team/period rule; removed in favour of the shared helper's one-complete-team branch. |
| `_realized_team_minutes` | Per-team total-based realized OT was **correct** for complete teams (one team at 25/period, never a both-team sum). Now infers that team's OT count via `infer_ot_periods(team_rows)`; participants/minutes remain the team's actual played rows, so the realized budget stays matched to its actual total (240/265/290, `budgetResidual=0`). |
| `_league_ot_prior` | **Was wrong** via `_game_ot_periods`; now game-level 50-minute rule; 3OT folded to 2 by `estimate_ot_probabilities`. |
| `_build_real_team_game` | `team_ot_history` **was wrong** via `_game_ot_periods`; now fixed. Prior team minutes/residual, report statuses and availability unchanged. |
| `_game_ot_probabilities` | Unchanged algorithm (team + league histories, prior strength 8, support `{0,1,2}`); now receives correct 0/1/2 histories. |
| `_fit_availability`, `_realized_lineup` participants/profiles | Unaffected. |

## 2. Code changes (see handoff for the full table)

- `model/challenger_rotation.py`: helper/constants/policy; generation defaults
  bumped to `rotation-fixture-2` / `prospective-2027-rotation-fixture-2`;
  archived v1 ids kept as `ARCHIVED_FIXTURE_ID`/`ARCHIVED_FIXTURE_VERSION`; v2
  manifest gains `otInference` (version, policy, 25/50 minute + 1500/3000 s
  constants, unknown fallback); serialization/loader docstrings updated.
  `ROTATION_VERSION` remains `shared-team-rotation-1` (sampler semantics
  unchanged).
- `implementation/prospective-2027/part-2-task-5/build_diagnostic.py`:
  `_game_ot_periods`/`_realized_team_minutes` use the helper; `_team_ot_seconds`
  removed; `EDITION = part-2-task-5-team-rotation-diagnostic-2`;
  `EVIDENCE_DIR_V2 = part-2-task-5/diagnostic-2`; `--db`; `--replace-fixture`
  (refuses to replace an existing different-fixtureId fixture, i.e. archived v1,
  without it); default `--out` = `diagnostic-2/`; summary records `otInference`,
  per-target-game `homeOtHistory`/`awayOtHistory`/`otInferenceVersion`,
  `fixture.fixtureId/fixtureVersion/otInferenceVersion`, `sources` DB path/hash,
  and derived serialized tolerance; v1-specific hardcoded notes (oracle
  coverage, line-audit counts, serialized rounding) made dynamic/generic;
  `--check` validates v2 edition/fixture/otInference ids; manifest hashing
  tolerates out-of-tree rehearsal paths.
- `tests/test_challenger_rotation.py`: 67 tests. Added
  `OvertimeInferenceTests` (6), `BuilderOtWiringTests` (4),
  `V2FixtureGenerationTests` (1), archived-v1 snapshot test,
  `Fix5VersionGateTests` (6). `FixtureTests` now pins the archived v1
  identity/hashes and verifies archived `hashes.json`/`SHA256SUMS` code/builder
  entries against `rotation-v1-code/` snapshots.

## 3. Zero / one / two OT verification

**Unit tests** (all passing in `model.test_challenger_rotation`, 67 tests OK):

- both-team 50-minute rule: 0OT → 0, 1OT → 1, 2OT → 2; asserts a 1OT game has
  3000 total OT player-seconds (50 team-minutes) and the legacy formula would
  report 2 for 1OT and 4 for 2OT;
- one-complete-team 25-minute rule → 1 and 2 (other team quarter-missing or
  absent; also a six-player complete team);
- partial/unknown data → team-minutes fallback: 262→1, 278→2, 252.5→1
  (half-up), 250→0, missing/empty/no-exposure→0;
- all-zero/regulation games → 0;
- explicit verified period evidence precedence (`gamePeriod`/`gamePeriods`/
  closing, malformed ignored, clipped to `MAX_OT_PERIODS`);
- inconsistent complete teams → max; unverified `periodEvidence.quarter` →
  fallback; four-player "team" is incomplete;
- builder wrappers (`_game_ot_periods`, `_realized_team_minutes`) and
  `--replace-fixture` guard.

**Synthetic end-to-end rehearsal** (compact synthetic replay DB built from
archived target rosters/outcomes + synthetic prior/league games; **never real
replay data**, never written to archived paths; DB SHA-256
`8b60abdc20c9255cf64865885027f79f2af0ba0027ce7c2076fe1f4080391faa`, 1,155,072 B;
98 prior/league + 10 target games):

- fixed builder emitted `part-2-task-5-team-rotation-diagnostic-2` /
  `prospective-2027-rotation-fixture-2` / `rotation-fixture-2` /
  `ot-period-inference-1` with fixture manifest SHA-256
  `a711b68fe5568f845777dd948e46dd254916de7776810abdf31d2a257bf3655a`,
  fixtureData `c26e94d30ab13d6598b6d539356585dca5dd64e2323041abc5da856a83c7badc`;
  `--check` → `reproducible: true`, `mismatchedSections: []`,
  `artifactManifests.ok: true` (22 entries); 47.5 s build.
- legacy-vs-fixed inference over 108 games: **21 differ** (double-counted
  complete games + quarter-missing fallback game `9012060000`: fixed 1,
  legacy 0).
- target actual OT: `0022500321` = 1OT (archived actual; both teams realized
  265 min/budget 265), `0022500324` = **synthetic 2OT override** (top-five
  +10 min; realized 290/budget 290; archived actual was 0OT), all other target
  games 0OT; `budgetResidual=0` on all 20 team-games.
- histories: all 15 teams' last-10 prior games include 1OT and 2OT; league
  prior 0/1/2/3 = 79/9/9/1. Every target game's OT draws include 0, 1 and 2 and
  every target game has nonzero 1OT probability.
- fixture: real `0022500318` `{0:257, 1:36, 2:27}` (budget mean 247.03125);
  `0022500320` `{0:260, 1:29, 2:31}` (247.109375); synthetic shared-OT pair
  `{0:140, 1:146, 2:34}` (256.71875) identical for both teams. Version 1 had
  `{0:294, 2:26}` / `{0:318, 2:2}` and 1OT probability 0.
- constraints: team total == budget, bounds, residual bounds, nonnegative all
  1.0; official-zero exactly zero true; max abs error 1.7e-13. Serialized
  fixture: bucketCountMax 19 → rounding bound 9.5e-6, tolerance 1e-5, max
  observed 8.0e-6. Line audit: 21,760 real-fixture + 89,920 independent lines,
  0 score/identity/canonical mismatches.
- readers: `challenger_rotation.load_rotation_fixture(..., verify=True)` and
  `challenger_joint_weekly.load_rotation_package(...)` both load v2
  (`source=real_rotation_fixture`, fixtureId v2, manifest hash matches, 114
  player-games).
- synthetic-vs-archived cohort difference (disclosed): 347 modelled
  player-games (219 verified_played / 42 verified_dnp / 86 unverified) vs
  archived 338 (217/42/79), because synthetic prior rosters are the static union
  of each team's target-game players (TOR 1630639/1642918 become modelled in
  `0022501202`; only NYK 1641755 falls back, vs archived 3 fallback players).
  The 2OT override and static rosters are labelled in `build-summary.json` and
  the generator docstring.

## 4. Versioning, archive preservation and fixture re-pin status

- **Archived v1 untouched:** `model/fixtures/prospective-2027/rotation/` still
  verifies with manifest `7373bc82…`, fixtureData `bb45a57d…`, team-games
  `93ecc38a…`, draws `6faba58e…`, expected `2a37c6fe…`, README `f83ac8d6…`;
  `part-2-task-5/` evidence unchanged (`diagnostic-summary.json` `b29a504a…`,
  `hashes.json` `b24177d6…`, `handoff.md` `6868b6b3…`). The only file under
  `part-2-task-5/` changed is code (`build_diagnostic.py`), whose v1 bytes are
  preserved in `rotation-v1-code/` and match the archived pins
  (`5e6a7cd1…`, `6bc1e227…`, `4bd9e765…`). `model.fixture_integrity verify`
  → `ok: true`, `problems: []`; active fixture `SHA256SUMS` 5/5 ok.
- **v2 ready, not emitted on real data:** defaults emit
  `rotation-fixture-2` / `prospective-2027-rotation-fixture-2` /
  `part-2-task-5-team-rotation-diagnostic-2` into `part-2-task-5/diagnostic-2/`;
  replacing the archived v1 fixture in place requires `--replace-fixture`
  (unit-tested guard).
- **Fixture re-pin status:** v1 hash pins unchanged; **real v2 hashes not yet
  produced**. The rehearsal's v2 hashes (`a711b68f…` / `c26e94d3…`) are
  synthetic and must not be used for II.6 re-pinning.
- **Serialization tolerance:** v1 observed 5.0e-6 over 18 buckets and documented
  1e-5 (archived note unchanged). v2 derives
  `serializedToleranceMinutes = max(1e-5, bucketCountMax*0.5e-6+1e-9)` from the
  actual fixture bucket count (a 21-player+residual team-game would need
  1.1e-5); the v2 rehearsal fixture has 19 buckets and derives 1e-5.
- **Reuse gate:** `reuseAllowed=false`; v1's `{0,2}` OT distribution is
  superseded and must not be used as an origin-known OT model. Gate marker
  records prior/next versions, blocker and exact commands.

## 5. Regeneration status — BLOCKED (honest)

Absent in this checkout, so **no real v2 regeneration, no real fixture hash
re-pin, no II.6 rerun** was performed:
- `data/eval/20261229/dec16-29/working/coverage.sqlite3` (replay coverage DB);
- `data/eval/20261230/online-role-updates/` Task 2 artifacts and
  `data/eval/20261229/dec16-29/refresh-runs/.../sources`
  (Part II.6 `run_diagnostic.py` inputs).

**Update 2027-01-02 UTC — v2 regenerated from the rebuilt archive-derived DB.**
The main database `data/player-projections.sqlite3` was rebuilt from reachable
public sources (Sleeper + `basketball-data.billmill.org` archive through
2026-12-31; see `plan/implementation-agent.md`; snapshot SHA-256
`dfc8c5be…`). With it, the fixed runner regenerated the real v2 package
(`--db data/player-projections.sqlite3 --out
implementation/prospective-2027/part-2-task-5/diagnostic-2 --fixture-root
model/fixtures/prospective-2027/rotation --replace-fixture`; 68.24 s):
`fixtureId=prospective-2027-rotation-fixture-2`,
`fixtureVersion=rotation-fixture-2`, `manifest.json` SHA-256 `fb442881…`,
`fixtureDataSha256` `0174711d…`, `--check` reproducible (`reproducible=true`,
24 artifact entries ok, saved/current/fresh fixture manifest all `fb442881…`),
OT draws now `{0:294,1:17,2:9}` (0022500318) and `{0:318,1:2}`
(0022500320) per team (v1: `{0:294,2:26}` / `{0:318,2:2}`), constraints 1.0,
line audit 0 mismatches. The archived v1 fixture was copied byte-identically
to `implementation/prospective-2027/part-1-fix-5/rotation-fixture-v1/`
(manifest `7373bc82…`) before replacement; the active fixture README/SHA256SUMS
were updated and manifests refreshed. **Provenance caveat:** this is a real
archive-derived run, not the original Dec 16-29 replay coverage DB vintage
(that DB and Task 2 predictions/Sleeper sources remain absent), so the exact
original-vintage numbers cannot be claimed; the rebuilt DB is disclosed in
the evidence. The Part II.6 rerun/re-pin of its archived v1 outputs remains
blocked (scenario A needs `predictions-merged.npz` and Sleeper run sources);
the v2 fixture loads through `challenger_joint_weekly.load_rotation_package`
with no code change, and hard-coded v1 ids in
`tests/test_challenger_joint_weekly.py` were updated to v2. `rotation-version-gate.json`
records status `real-v2-regenerated-from-rebuilt-archive-db; ii6-rerun-blocked`.

**Commands when inputs are restored** (from repo root with the pinned
interpreter and `PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
OMP_NUM_THREADS=1`):

```sh
# real v2 regeneration (requires --replace-fixture to replace archived v1 in place)
model/.venv/bin/python implementation/prospective-2027/part-2-task-5/build_diagnostic.py --replace-fixture
model/.venv/bin/python implementation/prospective-2027/part-2-task-5/build_diagnostic.py --check
# after fixture README/report/pin edits: refresh only evidence/fixture manifests
model/.venv/bin/python implementation/prospective-2027/part-2-task-5/build_diagnostic.py --manifests-only
# Part II.6 rerun + tests (needs Task 2 artifacts, main DB, Sleeper sources)
model/.venv/bin/python implementation/prospective-2027/part-2-task-6/run_diagnostic.py
model/.venv/bin/python -m unittest model.test_challenger_joint_weekly
```

**Synthetic rehearsal reproduction** (safe; writes only under
`part-1-fix-5/rotation-synthetic/`): run
`rotation-synthetic/run_synthetic_rehearsal.py`; or extract
`rehearsal-outputs.tar.gz` under `rotation-synthetic/rehearsal/` and run
`build_diagnostic.py --check --db .../synthetic-coverage.sqlite3 --out
.../rehearsal/evidence --fixture-root .../rehearsal/fixture`. The rehearsal was
generated before this report existed, so the archived `evidence/hashes.json`
`reports` group covers the archived v1 report only; code, evidence and fixture
entries are covered. If code/tests change, rerun the rehearsal script.

## 6. Part II.6 dependency recheck

Recheck note: [`part-2-task-6/rotation-ot-fix-recheck.md`](prospective-2027/part-2-task-6/rotation-ot-fix-recheck.md).
Summary: current II.6 outputs pin v1 (`7373bc82…`) and were **not modified**;
`challenger_joint_weekly.py` is version-agnostic and loads a v2-shaped fixture
unchanged (verified on the synthetic rehearsal fixture: `source=
real_rotation_fixture`, fixtureId v2, matching manifest hash, 114 player-games,
11 team-games). Full rerun is blocked on the same inputs; when v2 lands, rerun
`run_diagnostic.py` (scenario B metrics and all rotation pins change; scenario A
arms expected unchanged apart from the rotation metadata block), update the two
hard-coded v1 ids in `tests/test_challenger_joint_weekly.py` (~lines 572, 1232),
re-pin `part-2-task-6` handoff/runbook/report/`SHA256SUMS`, and refresh
`tests/test_challenger_rotation.py` archived-v1 assertions.

## 7. Verification commands and results

```sh
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  model/.venv/bin/python -m unittest model.test_challenger_rotation          # Ran 67 tests — OK
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  model/.venv/bin/python -m unittest model.test_challenger_joint_weekly      # Ran 31 tests — OK
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  model/.venv/bin/python -m model.fixture_integrity verify                   # ok: true, problems: []
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  model/.venv/bin/python implementation/prospective-2027/part-1-fix-5/rotation-synthetic/run_synthetic_rehearsal.py
# -> rehearsal ok, reproducible true, archive b7a3eacb…, DB 8b60abdc…, fixture manifest a711b68f…
```

Archived v1 bytes unchanged: fixture manifest `7373bc82…`; evidence
`diagnostic-summary.json` `b29a504a…`, `handoff.md` `6868b6b3…`.

## 8. Current hashes (real files; synthetic evidence marked)

| File / artifact | SHA-256 |
| --- | --- |
| `model/challenger_rotation.py` (v2) | `6e1b99fb9f3b797fa33f40c3f04fcb4f2dd7da6505c57db13c8205e71ed9815d` |
| `tests/test_challenger_rotation.py` | `75f8f8bdc13cc74e0c6fa250228b06e088f40372b03bb0b05afb09bbb147c0bd` |
| `implementation/.../part-2-task-5/build_diagnostic.py` (v2) | `f45465b3659711eca0066ff9ad1aa64d8abaf2fd38a597e7ce231afc24deea7d` |
| `part-1-fix-5/rotation-v1-code/build_diagnostic.py` | `5e6a7cd114a5a1a7c9b41def399b437faa3b8bbc5de0202a25dcedcd875ebdef` |
| `part-1-fix-5/rotation-v1-code/challenger_rotation.py` | `6bc1e227b1e73228a8697c5373acdd2a9c45a45b69fe871ed16771a5b8ca1b5c` |
| `part-1-fix-5/rotation-v1-code/test_challenger_rotation.py` | `4bd9e76540542186ad8a69de2b84920e4631a43cef55b790817a787c3ddca278` |
| Archived v1 fixture `manifest.json` | `7373bc82dfa86a20d25bbdc4bc7ea28ef883b87be41a8b36f1d191d3173f1d62` |
| Archived v1 fixtureData | `bb45a57dac4b4d568c33d47cc1db62f3ce8644adbdabdbd808a2fbddfecb5b7b` |
| Synthetic DB (synthetic) | `8b60abdc20c9255cf64865885027f79f2af0ba0027ce7c2076fe1f4080391faa` |
| Rehearsal summary (synthetic) | `7d52bc5a8f314b4cc0e0e98cbafd5c2ed577dccca571e104d8ca73dc65689811` |
| Rehearsal archive (synthetic) | `b7a3eacb8b8c2635841406024140e11561388e47d5822e6897ea87377151c86f` (2,012,093 B) |
| Synthetic v2 fixture manifest (synthetic, NOT a real re-pin) | `a711b68fe5568f845777dd948e46dd254916de7776810abdf31d2a257bf3655a` |
| Synthetic v2 fixtureData (synthetic, NOT a real re-pin) | `c26e94d30ab13d6598b6d539356585dca5dd64e2323041abc5da856a83c7badc` |

Report/handoff/gate/II.6-note/rehearsal-summary/DB/archive/script hashes are in
`rotation-changed-files.json`; it is written after this report and includes
this report's SHA-256 together with the handoff, gate, II.6 note, v1 code
snapshots, scripts, DB, summary and archive.

## 9. Complementarity with Fix 5b

Fix 5b (`prior-empty-history-fix-handoff.md`, owner `fix5-prior`) changes the
zero-history prior exposure in `model/online_role_eval.py`; Fix 5a changes OT
inference/fixture versioning in `model/challenger_rotation.py` +
`build_diagnostic.py`. The two changes are disjoint: Fix 5b touches
`online_role_eval.py` and its own fixtures/tests; the `rotation-v1-code/`
snapshots contain baseline `c6a4104` bytes, so they show only the v1 state.
No Fix 5b file was touched by this pass.
