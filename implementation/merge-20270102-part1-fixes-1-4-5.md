# Part I.5 audit fixes integration — Fixes 1, 4 and 5

**Date (UTC):** 2027-01-02
**Baseline:** `c6a4104` (clean tree at start; Fixes 2–3 were `ef58540` + docs `f882490`)
**Integrated revision:** `43219ed` (Part I integration commit; followed by
docs-only commits `4931c8d`, `95b4128` and the live-run commit `b7c1b9b`; only
Part I paths staged)
**Coordinator:** lead session (`fix1-clock`, `fix4-protocol`, `fix5-rotation`, `fix5-prior` teammates)
**Plan:** [Part I Fixes 1, 4, 5](../plan/tasks.md#p5-prospective-capture-and-grading-audit-fixes)

## Outcome

All five Part I audit fixes are complete as code, tests, protocol/fixture
artifacts and synthetic evidence. Fixes 2–3 shipped earlier; this integration
adds Fix 1 (live publication clock and freeze boundary), Fix 4 (successor H24
protocol v2, missed-slot accountancy, rolling fit-cutoff policy, baseline
component fallback accounting and leakage hard gate) and Fix 5 (rotation OT
counts and zero-history prior).

**No serving, dashboard or predictive-release change.** The serving model
remains `quarter-role-closing-6`; `activationAllowed=false`; no candidate
advances; the first-pair pending grade and original forecasts are preserved.

**Live-data steps at initial integration.** The initial Part I.5 integration
started in a checkout with no `data/` directory, so the Fix 4 fresh-snapshot
capture/preflight/regrade and the Fix 5 real reruns were then blocked and not
claimed (exact commands were left in
[the Fix 4 runbook v2 commands](prospective-2027/part-1-fix-4/runbook-v2-commands.md)).
The gitignored data was subsequently rebuilt from reachable public sources
and the Fix 4 live steps were executed; see "Post-integration data rebuild and
live run" below and the
[live-run report](part-1-fix-4-successor-protocol-live-run-20270102.md). The
Fix 5 real rotation v2 regeneration/II.6 rerun and Task 2/Part II.1 reruns
remain blocked on historical artifacts.

## Integrated artifacts

| Work | Code / artifacts | Evidence |
| --- | --- | --- |
| Fix 1 live clock | `model/pretip_capture.py` `38c07e87…`, `model/pretip_serving.py` `db43c179…`, `tests/test_pretip_capture.py` `80a45dea…` | [Report](part-1-fix-1-live-publication-clock-20270101-161705Z.md) · [Handoff](prospective-2027/part-1-fix-1/handoff.md) · [Timing contract](prospective-2027/part-1-fix-1/timing-contract.md) · [Before/after](prospective-2027/part-1-fix-1/reproduction-comparison.json) |
| Fix 4 successor protocol | `model/prospective_protocol.py` `0ff54ad4…`, `model/pretip_grade.py` `7ce814fc…`, `tests/test_prospective_protocol_successor.py` `e9945cb4…`; v2 `protocol.json` `5fd85b11…` (`rulesSha256 e569279a…`, frozen `2027-01-01T16:19:58Z`, `firstEligibleSlotUtc 2027-01-01T18:00:00Z`), manifest `fedfc8fa…`; v1 archive `41e92e5d…`; successor fixture `model/fixtures/prospective-2027/successor/` (12 files) | [Report](part-1-fix-4-successor-protocol-20270101-161958Z.md) · [Handoff](prospective-2027/part-1-fix-4/handoff.md) · [Runbook v2](prospective-2027/part-1-fix-4/runbook-v2-commands.md) · [Dry-run](prospective-2027/part-1-fix-4/dry-run-v2/) · [Frozen rehearsal](prospective-2027/part-1-fix-4/frozen-rehearsal-summary.json) |
| Fix 5a rotation OT | `model/challenger_rotation.py` `6e1b99fb…`, `implementation/prospective-2027/part-2-task-5/build_diagnostic.py` `f45465b3…`, `tests/test_challenger_rotation.py` `75f8f8bd…` | [Report](part-1-fix-5-rotation-ot-20270101-162946.md) · [Handoff](prospective-2027/part-1-fix-5/rotation-handoff.md) · [Version gate](prospective-2027/part-1-fix-5/rotation-version-gate.json) · [Synthetic rehearsal](prospective-2027/part-1-fix-5/rotation-synthetic/rehearsal-summary.json) · [II.6 recheck](prospective-2027/part-2-task-6/rotation-ot-fix-recheck.md) |
| Fix 5b zero-history prior | `model/online_role_eval.py`, `model/challenger_prior.py`, `tests/test_online_role_eval.py`, `tests/test_challenger_prior.py`, `model/fixtures/prospective-2027/prior/` (`expected.json` `6e0be9c0…`, README `73fd91d4…`; artifact/cases/schema unchanged) | [Report](part-1-fix-5-prior-empty-history-20270101-151653.md) · [Handoff](prospective-2027/part-1-fix-5/prior-empty-history-fix-handoff.md) · [Parity/impact](prospective-2027/part-1-fix-5/prior-baseline-vs-fixed.json) · [Task 2 correction record](evaluation-run-20261230/online-role-updates/fix5-prior/correction-record.json) · [II.1 correction record](prospective-2027/part-2-task-1/fix5-prior/correction-record.json) |

Full changed-file manifests and hashes are in each handoff and in
`prospective-2027/part-1-fix-{1,4,5}/`; the integration log is
[the merge log](prospective-2027/coordinator/merge-log.md).

### Protocol v2 summary (Fix 4)

- `firstEligibleSlotUtc=2027-01-01T18:00:00Z` (game `0022600492`; per review
  §7.2); freeze `2027-01-01T16:19:58Z` strictly earlier; `firstEligiblePublicationUtc=null`;
  `captureStoreAtFreeze={present:false, h24RecordCount:0}` at
  `data/eval/prospective-2027/capture-v2/store`.
- Rolling fit-cutoff policy: `floorUtc=2026-12-09T12:00:00Z`; per-arm floors
  baseline `2026-12-15T00:00:00Z`, candidate `2026-12-09T12:00:00Z`; each
  record's cutoff strictly before its own origin and not after issue/commit;
  v1 strict-before-first-origin rule retained for v1; fixed mode still
  supported.
- Missed slots reported in `scorecard.coverage.accountancy` separately from
  capture-conditional coverage denominators/matched/gates: 10-slot declared
  predecessor gap (1 captured v1 23:00Z/48 cases retained as v1 evidence; 9
  uncaptured; 306/354 uncaptured through 2026-12-31T02:00Z; 44 known at
  2026-12-31T22:00Z; four 2027-01-01 early slot counts recorded as null, not
  guessed) plus label-derived missed slot `H24@2027-01-01T22:00:00Z` (2 cases
  lower bound) in the successor fixture.
- Baseline component fallbacks: declared policy plus labelled historical
  first-pair evidence (47 fallback/1 abstained; closing 42/6, role 47/1,
  matchup 48/0) and scratch 22:00Z evidence; live counts explicitly
  `pending_data_restore`. Scorecard extracts per-record component statuses
  without borrowing historical counts for live evidence.
- Leakage is a recursive forbidden-field + long-token scan and a hard release
  gate; diagnostic/fixture clock evidence is denied in depth.
- Dry-run pins: `grade-2a5dea335f3ffd8d`, scorecard `558ba983…`,
  fixtureStore `29614984…`, rules `e569279a…`, command and test result
  recorded in `freeze.dryRun`; re-running the fixture grade replays the same
  content hash. Frozen-v2 synthetic rehearsal: 8 explicit pairs, 5
  release-eligible, exact denials `fit_cutoff_not_before_record_origin`,
  `publication_commit_outside_origin_window`,
  `fit_cutoff_before_declared_floor`; conclusion
  `pending_headline_minimum`; `activationAllowed=false`.

### Fix 5 verification highlights

- **Rotation OT:** `infer_ot_periods` verified independently for 0/1/2 OT
  periods under both-team 50-minute and one-complete-team 25-minute rules
  (the old both-teams-divided-by-25 formula gave 2/4). Synthetic rehearsal
  reproduces the fixed builder end-to-end in ~48 s, `--check` reproducible:
  real fixture games now draw `{0:257,1:36,2:27}` and `{0:260,1:29,2:31}`
  versus v1 `{0:294,2:26}` / `{0:318,2:2}`; target 1OT/2OT realized budgets
  265/290; constraints 1.0; line audit 0 mismatches; joint-weekly loader
  accepts the v2 fixture unchanged. Archived v1 fixture hashes are unchanged
  (`7373bc82…`, `bb45a57d…`, `team-games` `93ecc38a…`, `draws` `6faba58e…`,
  `expected` `2a37c6fe…`) and the v1 package is marked `reuseAllowed=false`.
- **Zero-history prior:** independently verified rates `[0.16,0.06,0.06]`
  (= 1× prior; legacy `[0.32,0.12,0.12]`), count means equal prior rates
  (legacy 2×), conversion/minutes/sigma unchanged, and populated-history
  profiles identical under v2 and legacy (`mHat` 25.1724 both) and
  bit-identical to the pre-fix module for the recorded cases. `EVAL_VERSION`
  is `online-role-eval-2`; archived scripts and `run_diagnostic.py` default to
  `v1_double_empty`, and the erratum frozen-evidence checksum list is 11/11
  OK. Synthetic prior `debut_zero_history` FPTS median 49.7→22.25 with
  `archivedV1` blocks; other cases unchanged.

## Integration checks

Run from the project root with the pinned interpreter
`model/.venv/bin/python` and `PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`.

- `model.test_pretip_capture` — 25 tests OK (1 data-dependent skip;
  includes `LivePublicationClockTests` 10 and the two-slot
  interruption/recovery + grader flow).
- `model.test_pretip_grade` — 33 tests OK (file unchanged by Fix 4).
- `model.test_prospective_protocol_successor` — 22 tests OK.
- `model.test_prospective_contract` — 18 OK; `model.test_prospective_eval` —
  18 OK (2 skips); `model.test_prospective_capture` — 22 OK.
- `model.test_online_role_eval` — 10 OK; `model.test_challenger_prior` — 23
  OK; `model.test_challenger_rotation` — 67 OK;
  `model.test_challenger_joint_weekly` — 31 OK;
  `model.test_online_predict_timing` — 4 OK; `model.test_episode_grade` — 24
  OK; `model.test_model_readiness` — 30 OK (2 skips).
- Broad Part I/II relevant run — **418 tests OK (5 data-dependent skips)**;
  `model.fixture_integrity verify` — `ok=true`, 0 problems (23 SHA256SUMS
  manifests, 9 sidecars, 123 verified entries).
- `model.prospective_protocol validate`: v2 frozen valid (`5fd85b11…` /
  `e569279a…`); archived v1 valid (`41e92e5d…` / `11f4fd7f…`); all protocol
  sidecars verify.
- Synthetic merge-instruction checks: `test_recovered_and_unrecoverable_slots_flow_through_grader`
  and `test_interruption_before_publication_resume_and_replay` pass; bad
  timing, forged/fixture clocks, audited overrides, mismatched provenance and
  wrong fit cutoffs produce zero release-eligible pairs; replay preserves
  forecast record bytes and original publication evidence.
- Preserved evidence: tracked first-pair evidence untouched; archived v1
  protocol byte-identical; rotation v1 fixture/evidence, prior artifacts and
  Task 2 frozen evidence byte-unchanged; `git diff` over the archived evidence
  directories clean.
- Independent lead re-runs on the committed tree (2027-01-01T17:56Z):
  `part-1-fix-1/reproduce_fix1.py --label fixed` reproduced all six
  before/after scenarios with identical decisions, evidence fields and grader
  results (only the live-wall-clock scenario's timestamps moved, as expected);
  `part-1-fix-4/verify_successor_frozen.py` reproduced the frozen-v2
  rehearsal with 162/163 recorded fields identical (only `runAtUtc` changed)
  and protocol SHA `5fd85b11…`; artifact manifests re-verified (protocol
  24/24, Fix 4 40/40, Fix 1 4/4, prior 19/19, rotation 16/16).

## Coordination and clean-up

- A concurrent Part II Tasks 2–3 session shared the working tree; a
  [coordination note](prospective-2027/coordinator/part-1-fixes-coordination-note.md)
  records paths and the successor-protocol change. Only Part I paths were
  staged in this commit; Part II Tasks 2–3 files remain with their owner.
- All test/rehearsal scratch used temporary directories and was removed; no
  `data/` directory was created; the only new retained synthetic DB/archive is
  Fix 5a's bounded rotation rehearsal under
  `implementation/prospective-2027/part-1-fix-5/rotation-synthetic/`
  (`synthetic-coverage.sqlite3` 1.16 MB, archive 2.01 MB), clearly labelled
  synthetic and not real replay data.

## Remaining work (external-artifact/future blockers; see task list)

**Update after the 2027-01-01/02 live run:** items 1–2 below were executed
from the rebuilt data (v2 live capture/replay/pending grade and the v1
original-pair regrade); the calibration-artifact gap, future v2 outcomes,
rotation replay DB and Task 2 artifacts remain open. See the next section for
the executed results.

1. Restore `data/` (DB + fresh origin-known snapshot + v1 capture store/grade
   + verified finals + replay DB + Task 2 artifacts) and rerun the commands in
   `part-1-fix-4/runbook-v2-commands.md`: fresh snapshot, preflight next
   eligible slot (`2027-01-01T18:00:00Z` or the next H24 origin >= it), v2
   capture/resume/grade, and original-pair regrade under the archived v1
   protocol. Expect 48 played / 47 release pairs / `pending_headline_minimum`
   for the v1 regrade once verified finals exist.
2. Regenerate the real rotation v2 package and re-pin fixture hashes with
   `build_diagnostic.py --replace-fixture`, then rerun Part II.6
   (`run_diagnostic.py`) and update the two hardcoded v1 fixture pins in
   `tests/test_challenger_joint_weekly.py` plus archived-v1 assertions as
   listed in `rotation-ot-fix-recheck.md`.
3. Rerun the archived online-role-updates predictor/verify (legacy pin for
   exact reproduction) and a corrected v2 Part II.1 diagnostic in a fresh
   versioned evidence dir; regenerate retained controls/anchor comparisons
   and re-tune under v2 if that comparison is to be published.
4. Reviewer-owned live release decision and continued H24 collection to
   `2027-04-11`.

## Post-integration data rebuild and live run (2027-01-01/02 UTC)

**Data rebuild.** `implementation/scripts/fetch_local_data.py` fetched live
Sleeper saved inputs, the `basketball-data.billmill.org` Parquet archive
(through 2026-12-31; NBA CDN/injury-report hosts return 403) and synthesized
`data/schedule.json`; `model refresh --offline
--archive-dir data/archive` built
`data/player-projections.sqlite3` (~32 min, 233,627,648 bytes; 45,687
appearances; game `0022600482` verified final/complete) and a consistent
snapshot `data/eval/prospective-2027/working/pretip-v2-20270101T2200Z.sqlite3`
(`dfc8c5be…`). The complete recipe, timings, digests and gotchas are in
[plan/implementation-agent.md](../plan/implementation-agent.md). **All local
data now lives inside this checkout's gitignored `data/` tree** (DB, archive,
saved Sleeper inputs, schedule, fetch report, snapshots and stores); the
inputs were initially fetched to the parent Documents folder and relocated
into `data/` on 2027-01-02, with the old external folder removed.

**Live v2 capture.** `H24@2027-01-01T22:00:00Z` (game `0022600493`):
preflight `ok=true` (45 eligible cases/90 rows, 23.3 min inside window);
capture `published` with real wall-clock issue/commit `2027-01-01T22:26:10Z`,
`clockMode=live`, `diagnostic=false`, `withinPublicationWindow=true`,
`lateIssuance=false`, `qualifiesForRelease=true`; 90 rows appended (baseline
44 fallback + 1 abstain, candidate 45 issued, 0 official zeros). Store
SHA-256s: records `0d901e33…`, capture manifest `1c168f95…`, universe
`94f3ac22…`, store manifest `a5f8e8a4…`. `resume` replayed with 0 appended,
same record bytes and original issue/commit evidence preserved. v2 grade
`grade-e1c3ff80677e99e8` (`lbl-5ac143ad0074a8af`): protocol consistent
against v2, 45 full/primary eligible cases, 45 pending outcomes, 0
matched/release pairs, `pending_no_verified_played_outcomes`; accountancy
captured 1 slot/45 cases, 0 derived missed in-study slots (the earlier
`18:00Z` slot has no captured cases/labels), predecessor gap 9 uncaptured
slots/350 known cases. The baseline is **not release-eligible** because the
rebuilt DB lacks archived calibration artifacts/pooled maps: each baseline
record is denied on calibration provenance
(`non_authoritative_uncalibrated_diagnostic`). Live component fallbacks:
closing 39 applied/6 unavailable, role 44/1, matchup 45/0, injury n/a 45;
44 fallback + 1 abstained. The diagnostic prior pool is a locally
reconstructed diagnostic-block pool (`312705d8…`,
`rookiePoolStatus=fallback_league_pool`) re-pinned in a local metadata copy,
not the archived Task 2 pickle (`2392b9ed…`).

**v1 original-pair regrade.** Reconstructed a scratch store from the tracked
immutable first-pair evidence (hashes matched `store-sha256-at-grade.txt`) and
graded with the rebuilt DB + archived v1 protocol: `grade-7603562ab76bdf77`
(`lbl-07da86cccbd6b07a`), protocol consistent against v1; 48 cases; 27
verified played, 21 missing, 0 pending; 27 matched and release-eligible pairs;
`pending_headline_minimum`; `activationAllowed=false`; no release denials for
eligible pairs. The 21 missing outcomes are roster players without status/box
rows in the archive for game `0022600482` (archive status: 35 rows = 27
played + 8 inactive); the original DB snapshot had broader DNP evidence.

**Evidence:** `implementation/prospective-2027/part-1-fix-4/live-20270101/`
with `live-run-summary.json`; tracked first-pair and pending-grade evidence is
byte-unchanged. **Second v2 live slot (2027-01-02T00:00:00Z).** Preflight `ok=true` (85
cases/170 rows, 10.8 min before origin); capture published at issue/commit
`2027-01-01T23:52:00Z` (`clockMode=live`, `qualifiesForRelease=true`, 170
rows; baseline 82 fallback + 3 abstained, candidate 85 issued, 0 official
zeros; records SHA-256 `78e0b24e…`); replay preserved evidence. Cumulative
two-slot v2 grade `grade-951f961f5b9d0f81` (`lbl-de38f20263c1e6d0`): 130
primary eligible cases, 130 pending outcomes, 0 matched/release pairs,
`pending_no_verified_played_outcomes`; accountancy captured 2 slots/130 cases;
baseline calibration provenance still denies release.

**Slots 3 and 4 (2027-01-02T00:30:00Z / 01:00:00Z).** Two further windows
were captured: `00:30Z` (game `0022600496`; 48 cases/96 rows; issue/commit
`2027-01-02T00:51:45Z`; baseline 46 fallback + 2 abstained, candidate 48
issued; records `4be59770…`) and `01:00Z` (games `0022600497`/`0022600498`;
99 cases/198 rows; distinct issue `00:55:24Z` / commit `00:55:25Z`; baseline
95 fallback + 4 abstained, candidate 99 issued; records `32adb9b3…`), both
live-clock `qualifiesForRelease=true` with replay preserving evidence.
Cumulative four-slot grade `grade-ae2c936830217551`
(`lbl-a4e7a47e1a67752c`): 277 primary eligible cases, 277 pending outcomes,
0 matched/release pairs; accountancy captured 4 slots/277 cases, 0 derived
missed; baseline calibration provenance still denies release.

**Rotation v2 regenerated and re-pinned (Fix 5a).** Using the rebuilt
archive-derived DB (`dfc8c5be…`; original Dec 16-29 replay DB absent),
`build_diagnostic.py --db data/player-projections.sqlite3 --out
implementation/prospective-2027/part-2-task-5/diagnostic-2 --fixture-root
model/fixtures/prospective-2027/rotation --replace-fixture` regenerated the
real v2 package (68.24 s): active fixture now
`prospective-2027-rotation-fixture-2` (`manifest.json` `fb442881…`,
`fixtureDataSha256` `0174711d…`; real-game OT draws `{0:294,1:17,2:9}` /
`{0:318,1:2}` per team vs v1 `{0:294,2:26}` / `{0:318,2:2}`), `--check`
reproducible (`reproducible=true`, 24 artifact entries ok, saved/current/fresh
manifest match); archived v1 fixture preserved byte-identically under
`part-1-fix-5/rotation-fixture-v1/` (`7373bc82…`). Tests updated for active v2
and archived v1; 98 rotation/joint-weekly tests OK. Partial Part II.6 recheck
performed (`part-2-task-6/rotation_v2_recheck.py` → `rotation-v2-recheck/`):
fixture evaluation counts and arms unchanged; `ii5-feasible-real-games`
reproduces 68 player-games / 44 supported with all 5 arms changed slightly
(weekly-high CRPS 3.104713→3.113891, meanBrier 0.084984→0.085152; matchup
home-win Brier changes per arm, e.g. independent 0.037754→0.036216); scenario
A (`task2-real-team-weeks`) was not rerun because Task 2
`predictions-merged.npz` and Dec 29 Sleeper run sources are absent, so the
archived II.6 outputs remain untouched and v1-only. Provenance caveat: v2 used
the rebuilt archive DB, not the original Dec 16-29 replay DB vintage.

**Still open:** release-eligible calibrated baseline, future
v2 outcomes after the archive advances, a fresh snapshot for later v2
captures, the missed `18:00Z` slot (not label-derivable until a
capture-manifest expected-slots enhancement or protocol revision), full
Part II.6 scenario-A/regrade re-pin (Task 2 predictions + Sleeper sources
absent; partial v2 recheck recorded), and Task 2/Part II.1 reruns
(predictions/prior pickle/run sources absent).
