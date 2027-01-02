# Fix 5a handoff — rotation OT-period inference and version-2 rotation fixture

- **Owner / task:** `fix5-rotation`, shared task `task-2`; baseline commit `c6a4104`.
- **Plan item:** `plan/tasks.md` Part I Fix 5, "Rotation OT counts" — sum overtime across both teams with 50 total player-minutes per OT period (or one complete team at 25); verify zero/one/two OT; before reusing the rotation package, regenerate under a new version, re-pin fixture hashes, and recheck the dependent joint-weekly diagnostic.
- **Report:** `implementation/part-1-fix-5-rotation-ot-20270101-162946.md`.
- **Version/gate marker:** `implementation/prospective-2027/part-1-fix-5/rotation-version-gate.json` (machine-readable: prior/next version, blocker, exact reproduction commands, synthetic evidence pins).
- **Changed-file SHA-256 manifest:** `implementation/prospective-2027/part-1-fix-5/rotation-changed-files.json`.
- **Part II.6 recheck note:** `implementation/prospective-2027/part-2-task-6/rotation-ot-fix-recheck.md`.
- **Status:** **code fix + tests + synthetic end-to-end rehearsal complete; real version-2 regeneration, real fixture re-pin and Part II.6 rerun are BLOCKED by missing data inputs.** No archived version-1 evidence or fixture byte was modified; no Part II.6 output was modified; no git commit.

**Convention:** SHA-256 values are file-byte digests unless labelled canonical.

## 1. The defect and the fix

Version 1 (`implementation/prospective-2027/part-2-task-5/build_diagnostic.py`, old `_game_ot_periods`) summed every row's `quarter[4:]` OT seconds across **both teams** and divided by 25 team-minutes/period. Each OT period is 5 minutes per team with five players on court = **25 team player-minutes (1500 player-seconds) per team, 50 player-minutes (3000 player-seconds) across both teams**, so drawn OT was double-counted: `{0, 2}` instead of `{0, 1, 2}` (archived v1 real games `0022500318`/`0022500320`, actually 0OT, drew `{0:294, 2:26}` / `{0:318, 2:2}`). The dead `_team_ot_seconds` helper implemented the per-team 25-minute rule correctly but was never called.

**New DB-free helper:** `model/challenger_rotation.py::infer_ot_periods(appearances, *, played=None, ...)`, with `OT_GAME_MINUTES_PER_PERIOD = 50.0`, `OT_INFERENCE_VERSION = "ot-period-inference-1"`, `OT_INFERENCE_POLICY`. Evidence priority:

1. **Explicit verified game period evidence** — row `gamePeriods`/`gamePeriod`, or reconciled `closing.periods`/`closing.overtimePeriods` (max across played rows; `OT = periods - 4`). Same fields `final_coverage` treats as verified duration evidence; never inferred from totals.
2. **Quarter OT exposure** (`quarter[:4]` regulation, `quarter[4:]` overtime; non-verified `periodEvidence.quarter.status` disqualifies the row, same contract as `challenger_robust_workload.minutes_parts`). A team is *quarter-complete* only when it has ≥ 5 active played rows, every active row has valid nonnegative quarter cells, team regulation quarter player-minutes are within 2.0 of 240, team OT player-seconds are within 0.02 periods (~30 s) of a 25-minute multiple, and each active row's quarter minutes are within 1.0 of `min`.
   - two or more complete teams that agree: both teams' OT player-seconds / **3000 s (50 team-minutes)**;
   - exactly one complete team: that team's OT player-seconds / **1500 s (25 team-minutes)**;
   - complete teams disagree: the largest complete-team count.
3. **Team total minutes fallback** (partial/absent quarter cells): `round-half-up((teamMinutes - 240) / 25)` per team; most common candidate wins, ties to the larger count.
4. **Unknown/no exposure → 0** (also all-zero/regulation games). Result clipped to `[0, MAX_OT_PERIODS]` (6); `estimate_ot_probabilities(max_periods=2)` folds 3OT+ into the 2-period bucket.

**Audited related inference:**

| Function | Audit |
| --- | --- |
| `_game_ot_periods` | **Fixed**: thin wrapper over `cr.infer_ot_periods(..., played=_is_played)`. Used by `ReplayDB.league_ot_histories` (league prior), `_build_real_team_game` (team OT history) and target-game `gameOt`. |
| `_team_ot_seconds` / `_ot_seconds` | Removed dead code; `_team_ot_seconds` had the correct per-team 25-minute rule but was never used. The per-team rule is now the one-complete-team branch of the shared helper and is unit-tested. |
| `_realized_team_minutes` | Per-team total-based realized OT was **correct** for complete teams (one team at 25 player-minutes/period; never a both-team sum). Now routes the team's OT count through `infer_ot_periods(team_rows, played=_is_played)` so complete quarter evidence uses the 25-minute rule and partial data falls back to team minutes; participants/minutes still come from that team's played rows so the realized budget stays matched to its actual total. |
| `_league_ot_prior` | **Fixed via `_game_ot_periods`**; game-level 50-minute rule; 3OT folded to 2 by `estimate_ot_probabilities`. |
| `_build_real_team_game` | `team_ot_history` **fixed via `_game_ot_periods`**; prior team/minutes and residual accounting unaffected. |
| `_game_ot_probabilities` | Unchanged (team histories + league prior, prior strength 8, support `{0,1,2}`); now receives correct 0/1/2 histories. |
| `_fit_availability`, `_game_ot_probabilities` rescue of histories | Unaffected. `historyGames`/abilities do not infer OT. |

## 2. Changed / added files (write scope only)

| Path | Kind | Notes |
| --- | --- | --- |
| `model/challenger_rotation.py` | modified | `infer_ot_periods` + OT constants/policy; generation defaults bumped to `rotation-fixture-2` / `prospective-2027-rotation-fixture-2`; archived v1 ids kept as `ARCHIVED_FIXTURE_ID`/`ARCHIVED_FIXTURE_VERSION`; v2 manifest `otInference`; serialization/loader docstrings updated. `ROTATION_VERSION` unchanged (`shared-team-rotation-1`; sampler semantics unchanged). |
| `implementation/prospective-2027/part-2-task-5/build_diagnostic.py` | modified | OT wrappers/audit; `EDITION=part-2-task-5-team-rotation-diagnostic-2`; `EVIDENCE_DIR_V2=.../part-2-task-5/diagnostic-2`; `--db`, `--replace-fixture` (refuses to replace archived v1 fixture without it); default `--out` = `diagnostic-2/`; `otInference`, `gameOt` histories, `fixture` id/version, dynamic oracle/line-audit/serialized-tolerance notes; serialized tolerance derived from bucket count (`max(1e-5, bucketCountMax*0.5e-6+1e-9)`; v1's 5.0e-6/1e-5 note archived unchanged); out-of-tree paths allowed in manifests for temp rehearsals; `--check` validates v2 ids/otInference. |
| `tests/test_challenger_rotation.py` | modified | 67 tests total. New: `OvertimeInferenceTests` (6), `BuilderOtWiringTests` (4), `V2FixtureGenerationTests` (1), archived-v1 snapshot test, `Fix5VersionGateTests` (6). Archived `FixtureTests` assertions now pin v1 identity/hashes and verify v1 code/builder entries against preserved snapshots. |
| `implementation/prospective-2027/part-1-fix-5/rotation-v1-code/{challenger_rotation.py,test_challenger_rotation.py,build_diagnostic.py}` | new | Byte-identical `git show c6a4104:` snapshots of the three files whose v1 hashes the archived `hashes.json`/`SHA256SUMS` pin. |
| `implementation/prospective-2027/part-1-fix-5/rotation-synthetic/build_synthetic_replay_db.py` | new | Deterministic compact synthetic replay DB generator (from archived target rosters/outcomes + synthetic prior/league games). |
| `implementation/prospective-2027/part-1-fix-5/rotation-synthetic/run_synthetic_rehearsal.py` | new | One-command rehearsal: DB → fixed builder → `--check` → loader checks → summary → deterministic archive. |
| `implementation/prospective-2027/part-1-fix-5/rotation-synthetic/synthetic-coverage.sqlite3` (+ `build-summary.json`) | new evidence | Synthetic DB (1,155,072 B; SHA-256 `8b60abdc…`) and its build summary. |
| `implementation/prospective-2027/part-1-fix-5/rotation-synthetic/{rehearsal-summary.json,rehearsal-outputs.tar.gz}` | new evidence | Compact rehearsal evidence + deterministic archive of generated v2 evidence/fixture bytes (2,012,093 B; SHA-256 `b7a3eacb…`); extracted dirs removed. |
| `implementation/prospective-2027/part-1-fix-5/rotation-version-gate.json` | new | Version/gate/blocker marker (this fix). |
| `implementation/prospective-2027/part-1-fix-5/rotation-handoff.md` | new | This file. |
| `implementation/prospective-2027/part-1-fix-5/rotation-changed-files.json` | new | SHA-256/byte manifest for all changed/added files (excludes itself). |
| `implementation/prospective-2027/part-2-task-6/rotation-ot-fix-recheck.md` | new | II.6 dependency recheck + rerun/re-pin list; no II.6 output edited. |
| `implementation/part-1-fix-5-rotation-ot-20270101-162946.md` | new | Report. |

No edits to `plan/*.md`, `implementation/README.md`, `part-2-task-5` evidence/fixture bytes, `part-2-task-6` outputs, `challenger_joint_weekly.py`, or other agents' files. `build_diagnostic.py` is the only file under `part-2-task-5/` that changed (it is code and was also listed in the archived evidence manifests; preserved v1 bytes verify the archived pin).

## 3. Version / gate / archived-v1 handling

- **Archived v1 preserved byte-identically:** `model/fixtures/prospective-2027/rotation/` still has manifest `7373bc82…`, fixtureData `bb45a57d…`, team-games `93ecc38a…`, draws `6faba58e…`, expected `2a37c6fe…`, README `f83ac8d6…`; `part-2-task-5/` diagnostic artifacts/evidence unchanged (`diagnostic-summary.json` `b29a504a…`, `handoff.md` `6868b6b3…`).
- **Archived v1 manifests still verify:** `hashes.json`/`SHA256SUMS` code+builder entries pin v1 bytes, which are preserved under `rotation-v1-code/` and unit-tested; all other entries verify directly. No hash was hand-edited or blessed.
- **v2 ready to emit:** defaults now `rotation-fixture-2` / `prospective-2027-rotation-fixture-2` / `part-2-task-5-team-rotation-diagnostic-2` / `ot-period-inference-1`; evidence defaults to `part-2-task-5/diagnostic-2/`; replacing the archived v1 fixture requires `--replace-fixture`.
- **Do not reuse v1 for OT:** v1's `{0,2}` OT distribution is superseded; the gate marker sets `reuseAllowed=false`. Current II.6 outputs stay valid only as the archived v1 comparison.

## 4. Verification evidence (zero / one / two OT)

**Unit tests** (`model.test_challenger_rotation` → **67 tests OK**):
- both-team 50-minute rule: 0/1/2 periods → 0/1/2; explicitly asserts the legacy formula returns 2 for 1OT and 4 for 2OT;
- one complete team at 25/period → 1 and 2 (other team missing/partial quarter cells; also 6-player team);
- partial/unknown teams → team-minutes fallback (262→1, 278→2, 252.5→1 half-up, 250→0, missing/empty → 0);
- all-zero/regulation games → 0;
- explicit verified period evidence precedence (`gamePeriods`/`gamePeriod`/closing; malformed ignored; capped at 6);
- inconsistent complete teams → max; unverified quarter evidence → fallback; four-player "team" incomplete;
- builder wrappers (`_game_ot_periods`, `_realized_team_minutes`) and `--replace-fixture` guard.

**Synthetic end-to-end rehearsal** (`rotation-synthetic/rehearsal-summary.json`; NOT real replay data):
- DB: 108 games (98 prior/league + 10 target), 2,614 appearance rows, 788 report rows, 1,155,072 B, SHA-256 `8b60abdc20c9255cf64865885027f79f2af0ba0027ce7c2076fe1f4080391faa`.
- Fixed builder emitted v2: edition `part-2-task-5-team-rotation-diagnostic-2`, fixture `…-fixture-2` / `rotation-fixture-2`, fixture manifest SHA-256 `a711b68fe5568f845777dd948e46dd254916de7776810abdf31d2a257bf3655a`, fixtureData `c26e94d30ab13d6598b6d539356585dca5dd64e2323041abc5da856a83c7badc`; `--check` → `reproducible: true`, `mismatchedSections: []`, `artifactManifests.ok: true` (22 entries).
- Legacy-vs-fixed inference over the 108 games: **21 differ** (double-counted complete games + the quarter-missing fallback game `9012060000`: fixed 1, legacy 0).
- Target actual OT: `0022500321` = 1 (archived actual; realized budget 265 on both teams), `0022500324` = **synthetic 2OT override** (top-five +10 min; realized budget 290; archived actual was 0), all other target games 0; realized budgets/residuals match team totals (240/265/290, `budgetResidual=0`).
- Team histories: all 15 teams' last-10 prior games include 1OT and 2OT; league prior 0/1/2/3 = 79/9/9/1 (3OT folded to 2). Every target game's drawn OT counts include 0, 1 and 2; every target game has nonzero 1OT probability and correct histories.
- Fixture real games `0022500318`: `{0:257, 1:36, 2:27}`, budget mean 247.03125; `0022500320`: `{0:260, 1:29, 2:31}`, budget mean 247.109375; synthetic `shared_ot` pair: `{0:140, 1:146, 2:34}` budget mean 256.71875, identical for both teams. (v1 had `{0:294, 2:26}` / `{0:318, 2:2}` and 1OT probability 0.)
- Constraints: team total == budget, bounds, residual bounds, nonnegative all 1.0; official-zero exactly zero true; max abs error 1.7e-13. Serialized fixture: bucketCountMax 19 → rounding bound 9.5e-6, tolerance 1e-5, max observed 8.0e-6 (v1 note unchanged in archive). Line audit: 21,760 real-fixture lines + 89,920 independent lines, 0 score/identity/canonical mismatches.
- Reader checks: `cr.load_rotation_fixture(rehearsal/fixture, verify=True)` and `challenger_joint_weekly.load_rotation_package(rehearsal/fixture)` both load v2 (`source=real_rotation_fixture`, fixtureId v2, manifest hash matches, 114 player-games).
- Cohort note (honest difference): 347 modelled player-games (219 verified_played / 42 verified_dnp / 86 unverified) vs archived 338 (217/42/79) because synthetic prior rosters are the static union of each team's target-game players; TOR 1630639/1642918 are modelled in synthetic `0022501202` (so only NYK 1641755 falls back, vs archived 3 fallback players). The 2OT override and static rosters are clearly labelled in `build-summary.json` and the generator docstring.

**Commands run:** rehearsal script (above), `model.test_challenger_rotation` (67 OK), `model.test_challenger_joint_weekly` (31 OK), `model.fixture_integrity verify` (`ok: true`, `problems: []`; active fixture `prospective-2027/rotation/SHA256SUMS` 5/5 ok), joint-weekly loader check. Report/handoff/changed-files hashes are in `rotation-changed-files.json`.

## 5. Regeneration status and exact commands

**Update 2027-01-02 UTC — real v2 regenerated and active; II.6 rerun still blocked.**
The main DB `data/player-projections.sqlite3` was rebuilt on 2027-01-01/02 from
Sleeper + public archive (see `plan/implementation-agent.md`; snapshot
`dfc8c5be…`). The fixed runner was run against it with
`--out implementation/prospective-2027/part-2-task-5/diagnostic-2
--fixture-root model/fixtures/prospective-2027/rotation --replace-fixture`
(68.24 s): v2 evidence written to `diagnostic-2/`, active fixture replaced
with `prospective-2027-rotation-fixture-2` (`manifest.json` `fb442881…`,
`fixtureDataSha256` `0174711d…`), `--check` reproducible (24 artifact entries
ok, saved/current/fresh manifest match), archived v1 fixture copied
byte-identically to `part-1-fix-5/rotation-fixture-v1/` (`7373bc82…`) before
replacement. OT draws are now `{0:294,1:17,2:9}` / `{0:318,1:2}` per
real team-game vs v1 `{0:294,2:26}` / `{0:318,2:2}`; constraints 1.0; line
audit 0 mismatches. **Provenance caveat:** the original
`data/eval/20261229/dec16-29/working/coverage.sqlite3` remains absent, so the
regeneration used the rebuilt archive-derived DB (different
provenance/`known_from`/vintage); disclose this in any use. A partial II.6 v2 recheck ran
(`part-2-task-6/rotation-v2-recheck/`: fixture arms unchanged;
`ii5-feasible-real-games` 68 player-games/44 supported with all 5 arms
slightly changed, e.g. weekly-high CRPS 3.104713→3.113891). Full Part II.6
rerun/re-pin (scenario A + diagnostic summary) remains blocked on missing
Task 2 `predictions-merged.npz` and Dec 29 Sleeper run sources; archived II.6
outputs stay valid only for the archived v1 fixture. `rotation-version-gate.json` records the regeneration and the
remaining blocker.

No real v2 diagnostic/fixture was generated; no fixture hash was re-pinned on real data; no II.6 output was rerun. The synthetic rehearsal v2 hashes are **not** real pins.

**When the replay DB is restored** (from project root, pinned interpreter, `PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`):

```sh
# 1) archive v1 fixture/evidence if side-by-side retention is wanted (git c6a4104 has v1 bytes)
# 2) real v2 regeneration (replaces model/fixtures/prospective-2027/rotation/ in place):
model/.venv/bin/python implementation/prospective-2027/part-2-task-5/build_diagnostic.py --replace-fixture
model/.venv/bin/python implementation/prospective-2027/part-2-task-5/build_diagnostic.py --check
# 3) after fixture README / report / pin edits, refresh only the manifests:
model/.venv/bin/python implementation/prospective-2027/part-2-task-5/build_diagnostic.py --manifests-only
# 4) Part II.6 (needs Task 2 artifacts + main DB + Sleeper run sources):
model/.venv/bin/python implementation/prospective-2027/part-2-task-6/run_diagnostic.py
model/.venv/bin/python -m unittest model.test_challenger_joint_weekly
# 5) refresh gate marker/report/tests (see recheck note §3) and re-run:
model/.venv/bin/python -m unittest model.test_challenger_rotation
model/.venv/bin/python -m model.fixture_integrity verify
```

**Rehearsal reproduction (no real DB needed; safe, writes only under `rotation-synthetic/`):**

```sh
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  model/.venv/bin/python implementation/prospective-2027/part-1-fix-5/rotation-synthetic/run_synthetic_rehearsal.py
# extract + no-write check against the archived rehearsal bytes:
mkdir -p implementation/prospective-2027/part-1-fix-5/rotation-synthetic/rehearsal && \
  tar -xzf implementation/prospective-2027/part-1-fix-5/rotation-synthetic/rehearsal-outputs.tar.gz \
    -C implementation/prospective-2027/part-1-fix-5/rotation-synthetic/rehearsal && \
  PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 model/.venv/bin/python \
    implementation/prospective-2027/part-2-task-5/build_diagnostic.py --check \
    --db implementation/prospective-2027/part-1-fix-5/rotation-synthetic/synthetic-coverage.sqlite3 \
    --out implementation/prospective-2027/part-1-fix-5/rotation-synthetic/rehearsal/evidence \
    --fixture-root implementation/prospective-2027/part-1-fix-5/rotation-synthetic/rehearsal/fixture
```

The rehearsal was generated before this report existed (expected: `hashes.json` `reports` covers the archived v1 report only; code, evidence and fixture entries are covered). If code/tests change, rerun the rehearsal script so the archive's code hashes and summary source hashes refresh.

## 6. Source / evidence hashes

- v1 archived fixture: manifest `7373bc82dfa86a20d25bbdc4bc7ea28ef883b87be41a8b36f1d191d3173f1d62`; fixtureData `bb45a57dac4b4d568c33d47cc1db62f3ce8644adbdabdbd808a2fbddfecb5b7b`.
- v1 code snapshot: module `6bc1e227…`, tests `4bd9e765…`, builder `5e6a7cd1…` (match archived `hashes.json`).
- Current code: `model/challenger_rotation.py` `6e1b99fb9f3b797fa33f40c3f04fcb4f2dd7da6505c57db13c8205e71ed9815d`; `tests/test_challenger_rotation.py` `75f8f8bdc13cc74e0c6fa250228b06e088f40372b03bb0b05afb09bbb147c0bd`; `implementation/prospective-2027/part-2-task-5/build_diagnostic.py` `f45465b3659711eca0066ff9ad1aa64d8abaf2fd38a597e7ce231afc24deea7d`; generator `d698a98a…`; rehearsal script `62866dd3…` (in `rotation-changed-files.json`).
- Synthetic evidence: DB `8b60abdc20c9255cf64865885027f79f2af0ba0027ce7c2076fe1f4080391faa`; rehearsal summary `7d52bc5a8f314b4cc0e0e98cbafd5c2ed577dccca571e104d8ca73dc65689811`; archive `b7a3eacb8b8c2635841406024140e11561388e47d5822e6897ea87377151c86f`; fixture manifest `a711b68f…`, fixtureData `c26e94d3…`; evidence artifactDigest `8fdc4e2a…` (**synthetic, not real pins**).

## 7. Open follow-ups

1. Real v2 regeneration + fixture re-pin once `coverage.sqlite3` is restored (commands §5); update fixture README (v2 OT policy/counts, `serializedToleranceMinutes` from the v2 diagnostic), `part-2-task-5` handoff/addendum, gate marker (blocker cleared), report; archive v1 fixture bytes if side-by-side retention is wanted.
2. Part II.6 rerun/re-pin with v2 fixture (see `part-2-task-6/rotation-ot-fix-recheck.md` §3): update the two hard-coded v1 ids in `tests/test_challenger_joint_weekly.py`; rerun `run_diagnostic.py`; re-pin scenario-B metrics, `diagnostic-summary` rotation pins, handoff/runbook/report, `SHA256SUMS`; verify scenario A arms unchanged apart from metadata.
3. Update `tests/test_challenger_rotation.py` archived-v1 assertions once v2 replaces the active fixture path (point archive tests at a retained v1 copy or replace with v2 pins); refresh `Fix5VersionGateTests`/changed-files manifest.
4. Optional deeper audit: `ReplayDB.player_rows` caches by player only (ignores `known_bound`); for the v1 target schedule it was harmless because no games occurred between `known_bound` dates, but it is a latent history-staleness risk if target dates span games — not changed in this OT-only pass.
