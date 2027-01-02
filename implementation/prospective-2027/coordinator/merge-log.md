# Prospective-2027 batch — ordered merge and evidence log

Coordinator/lead: root agent (`lead`). Baseline commit at batch start:
`d84d5e8`. All agents share the working tree; the lead commits milestones
and owns shared files (`plan/tasks.md`, `plan/plan.md`,
`plan/next-model-improvements-legacy.md`, `implementation/README.md`,
`plan/runbook.md`, `usage.md`, `model/prospective_contract.py`,
`model/prospective_eval.py`).

## Ownership and write scopes

| Task | Owner | Primary files / evidence |
| --- | --- | --- |
| Checkpoint 0 baseline | `baseline-fix` | tests/docs rename; `coordinator/baseline-rename-handoff.md` |
| I.1 erratum + timing | `i1-erratum` | `implementation/scripts/eval_online_20261230_predict.py` timing; `implementation/evaluation-run-20261230/online-role-updates/erratum-*`; `tests/test_online_predict_timing.py`; report `part-1-task-1-*` |
| I.2 episode grader | `i2-episode` | `model/episode_grade.py`; `tests/test_episode_grade.py`; `model/fixtures/part1_task2/`; `implementation/prospective-2027/part-1-task-2/`; report `part-1-task-2-*` |
| I.3 pre-tip producer | `i3-capture` | `model/pretip_capture.py`, `model/pretip_serving.py`; `tests/test_pretip_capture.py`; `model/fixtures/prospective-2027/capture/`; `data/eval/prospective-2027/working/` + `capture/`; report `part-1-task-3-*` |
| I.4 grader + protocol | `i4-grader` | `model/pretip_grade.py`, `model/prospective_protocol.py`; `tests/test_pretip_grade.py`; `model/fixtures/prospective-2027/grading/`; `implementation/prospective-2027/protocol/`; `data/eval/prospective-2027/grading/`; report `part-1-task-4-*` |
| II.1 opening-role prior | `ii1-prior` | `model/challenger_prior.py`; `tests/test_challenger_prior.py`; `model/fixtures/prospective-2027/prior/`; evidence `part-2-task-1/`; report `part-2-task-1-*` |
| II.2 robust workload | `ii2-robust` | `model/challenger_robust_workload.py`; `tests/test_challenger_robust_workload.py`; `model/fixtures/prospective-2027/robust_workload/`; evidence `part-2-task-2/`; report `part-2-task-2-*` |
| II.3 duration transitions | `ii3-duration` | `model/challenger_duration.py`; `tests/test_challenger_duration.py`; `model/fixtures/prospective-2027/duration/`; evidence `part-2-task-3/`; report `part-2-task-3-*` |
| II.4 minutes dispersion | `ii4-dispersion` | `model/challenger_dispersion.py`; `tests/test_challenger_dispersion.py`; `model/fixtures/prospective-2027/dispersion/`; evidence `part-2-task-4/`; report `part-2-task-4-*` |
| II.5 team rotation | `ii5-rotation` | `model/challenger_rotation.py`; `tests/test_challenger_rotation.py`; `model/fixtures/prospective-2027/rotation/`; evidence `part-2-task-5/`; report `part-2-task-5-*` |
| II.6 joint weekly | `ii6-weekly` | `model/challenger_joint_weekly.py`; `tests/test_challenger_joint_weekly.py`; `model/fixtures/prospective-2027/weekly/`; evidence `part-2-task-6/`; report `part-2-task-6-*` |
| II.7 adaptive ensemble | `ii7-ensemble` | `model/challenger_ensemble.py`; `tests/test_challenger_ensemble.py`; `model/fixtures/prospective-2027/ensemble/`; evidence `part-2-task-7/`; report `part-2-task-7-*` |
| II.8 sequence minutes | `ii8-sequence` | `model/challenger_sequence.py`; `tests/test_challenger_sequence.py`; `model/fixtures/prospective-2027/sequence/`; evidence `part-2-task-8/`; report `part-2-task-8-*` |
| Part II follow-up Task 2 signed median bias | `ii2-bias` (lead finalized artifacts) | `model/challenger_bias.py`; `tests/test_challenger_bias.py`; `model/fixtures/prospective-2027/bias/`; evidence `part-2-task-2-bias/`; report `part-2-task-2-signed-median-bias-20270101-172300Z.md` |
| Part II follow-up Task 3 teammate-absence redistribution | `ii3-absence` (lead finalized artifacts) | `model/challenger_absence.py`; `tests/test_challenger_absence.py`; `model/fixtures/prospective-2027/absence/`; evidence `part-2-task-3-absence/`; report `part-2-task-3-absence-redistribution-20270101-171520.md` |
| Part II follow-up independent review | `ii23-review` | `coordinator/review-ii-tasks-2-3-<UTC>.md` |

## Ordered log

### Entry 0 — baseline and shared contract (2026-12-30)

- Baseline: Task 2 evidence at `d84d5e8`; package rename `fantasy_projections`
  -> `model` only partially migrated. Smoke set before repair: 142 tests,
  6 failures + 4 errors (all rename-caused). `baseline-fix` migrated live
  tests/live model code/live docs; smoke set after repair: 163 tests, OK.
  Full-suite result recorded below when complete.
- Shared contract published: `model/prospective_contract.py`,
  `model/prospective_eval.py`, versioned example at
  `model/fixtures/prospective-2027/contract/`, synthetic envelope at
  `model/fixtures/prospective-2027/envelope/`, tests
  `tests/test_prospective_contract.py` + `tests/test_prospective_eval.py`.
  Contract tests: 36 tests, OK.
- Defect fixed during dispatch: retrospective envelope loader did not merge
  Task 2 case-label/cohort fields; fixed and cache invalidated
  (`ENVELOPE_BUILD=envelope-build-2`); verified `env.select(cohorts=...)`.
- Shared task board: task-1 (baseline), task-2 (I.1), task-3 (I.2), task-4
  (I.3), task-5 (I.4), task-6..13 (II.1..II.8).

### Entry 1 — I.1 erratum and timing patch (accepted 2026-12-30T18:13Z)

- Accepted handoff from `i1-erratum`: erratum
  `evaluation-run-20261230/online-role-updates/erratum-20261230-181325.md`
  (SHA-256 `80829daa…`; revision 2 after independent review), `erratum-timing/` recomputation and timed-batch
  evidence, report `part-1-task-1-erratum-and-timing-20261230-181325.md`.
- Timing-only patch to `implementation/scripts/eval_online_20261230_predict.py`:
  `80c2559f…` → `fcac98c5…`. 10-case batch: pre vs patched 134/134 arrays
  identical (npz byte-identical) and patched vs retained merged predictions
  134/134 identical; patched `caseLoopSeconds=1.761` vs pre-patch
  `3,597,294,841.845`. Test `model.test_online_predict_timing`: 4 tests OK.
- Frozen Task 2 evidence verified byte-identical to `d84d5e8` (`git diff
  --quiet`); original predictor at `d84d5e8` hash `80c2559f…` recorded.
- Key corrections: role-off is 0.1363/0.0212 min *better* (sign-reversed
  sentence); online_update CRPS +0.0088 / −0.0311 (fails 1% and paired
  upper bound); scored-block authoritative availability 99.02% HMM / 100%
  candidates (not 76.02%/76.77% of 47,538). No decision change.
- Status: accepted; merge into docs at final documentation commit (legacy
  wording reconciled; frozen report untouched).

### Entry 2 — I.2 episode grading (accepted 2026-12-30T20:27Z)

- Accepted handoff from `i2-episode`: `model/episode_grade.py`
  (`fe2bab9b…`), tests `model.test_episode_grade` (24 tests OK), fixtures
  `model/fixtures/part1_task2/`, diagnostic
  `implementation/prospective-2027/part-1-task-2/` (episode metrics/tables/
  alerts/labels, 76 s), report
  `part-1-task-2-role-episode-grading-20261230-202751.md`.
- Original next-game metric parity: 312 block×cohort×subset×arm checks, 0
  mismatches; early response 48/48 exact; baselines and follow-up counts
  matched Task 2 manifest; FPTS rescore parity 0/18,624 mismatches.
- Separate sustained-expansion endpoint: role expansion 1,398 episodes
  (confirmation 922 + final 476); 1,368 evaluable; 317 sustained; false
  alerts 60.8–66.1% across arms; missed sustained 22.7–55.5%; controls show
  overreaction is not role-specific. Endpoint descriptive; original 25%
  gate failure and no-advance decision carried forward.
- Status: accepted; wired into I.4 (`episode_grade` real module, no stub).

### Entry 3 — I.3/I.4 producer, grader, protocol and first pair (accepted 2026-12-30T23:40Z)

- I.3 accepted: `model/pretip_serving.py` (`5cf3a85d…`),
  `model/pretip_capture.py` (`9e532370…`), tests
  `model.test_pretip_capture` (16 tests; 10 unit + 6 integration, 203 s),
  capture fixture `model/fixtures/prospective-2027/capture/` (8 scenarios/15
  rows, consumed by I.4 grading fixture), evidence
  `implementation/prospective-2027/part-1-task-3/`, report
  `part-1-task-3-pretip-producer-20261230-231000Z.md`.
- I.4 accepted: `model/prospective_protocol.py`, `model/pretip_grade.py`
  (`5a38873b…` after grader-only P1–P3 patches), tests
  `model.test_pretip_grade` (26 tests), grading fixture
  `model/fixtures/prospective-2027/grading/`, protocol
  `implementation/prospective-2027/protocol/protocol.json`, evidence
  `implementation/prospective-2027/part-1-task-4/`, report
  `part-1-task-4-pretip-grader-and-frozen-h24-protocol-20261230-221500.md`.
- Freeze: v1 `f045959a…` frozen 21:56:52Z, superseded before any publication
  by v2 `41e92e5db1c17bbb05c3927880f9fcfb03ddf5005304593e969b6802645110cf`
  at `2026-12-30T22:06:57Z` (rules `11f4fd7f…`); no capture store/records
  existed at freeze (`captureStoreAtFreeze.present=false`); first eligible
  publication `2026-12-30T23:01:03Z`. 20:00Z and 21:00Z origins were held at
  the grader's direction and not retro-published.
- First pair: slot `H24@2026-12-30T23:00:00Z`, game `0022600482` (SAC-BKN),
  48 eligible cases / 96 immutable records — baseline 47 `fallback`
  (`DISCIPLINE_PARTIALLY_VERIFIED`) + 1 `abstained`
  (`abstained_no_personal_history`), candidate 48 `issued`; 0 official
  zeros/late/error/missing. Store hashes: manifest canonical `26d7caff…`,
  records `5ec4d121…`, universe `0fb1cb67…`, capture-manifest `ede0cc5a…`.
- First-pair grade: `grade-d0dd6f6d3bf03bd3`, content `9c02dd89…`, label
  package `lbl-53f1c103da8754a4`; 48/48 pending outcomes, 0 matched pairs,
  `comparator.valid=null`, `releaseConclusion=pending_no_verified_played_outcomes`,
  `releaseEligible=false`, `activationAllowed=false`; coverage baseline
  47/48 = 97.92% usable, candidate 48/48 = 100%; 31 episodes → 13 fired
  alerts (baseline 8, candidate 5), follow-ups censored. Grader-only
  post-freeze patches P1–P3 logged (`post-freeze-patch.md`); pre-patch
  grade `grade-82b3612e7d3f091a` preserved as historical reference.
- Main DB `ce5e85d2…` unchanged; capture used private snapshot `a5ec3230…`.
- Status: accepted.

### Entry 4 — Part II challengers II.1–II.8 (accepted 2026-12-31T00:00Z)

| Task | Adapter SHA (prefix) | Tests | Evidence | Gate recommendation |
| --- | --- | --- | --- | --- |
| II.1 | `challenger_prior.py` `6e24177a…` | 22 OK | `part-2-task-1/` 28 MB; hashes verified (42 entries; inputs match Task 2 source hashes; prior artifacts match) | Do not advance standalone; `recent_workload` stronger; retest combined with origin-known position/static bios |
| II.2 | `challenger_robust_workload.py` `aa7ba816…` | 18 OK | `part-2-task-2/` 30 MB; 1,258-case store; real I.2 grader wired | Do not advance; trigger too permissive; keep auditable adapter/control |
| II.3 | `challenger_duration.py` `e044d538…` | 15 OK | `part-2-task-3/` 38 MB; 5,600-record store; isolation audit | Do not advance; duration signal small/late; II.2 composition diagnostic-optional |
| II.4 | `challenger_dispersion.py` `e9436382…` | 26 OK | `part-2-task-4/` 100 MB; 2 stores; hashes verified (38/38) | Do not advance partially pooled; pooled dispersion-only strongest simpler arm/control |
| II.5 | `challenger_rotation.py` | 43 OK | `part-2-task-5/` 6.7 MB; fixture 13 MB; constraint hit rates 1.0 | Do not advance; keep as II.6 diagnostic component |
| II.6 | `challenger_joint_weekly.py` `df0b7a62…` | 31 OK | `part-2-task-6/` 1.9 MB; SHA256SUMS 21/21; II.5 fixture `7373bc82…` integrated | No arm recommended; same-game coupling only non-worsening; locked-choice deferred |
| II.7 | `challenger_ensemble.py` | 31 OK | `part-2-task-7/` 82 MB; 9,996-record store; fit cutoff 2026-04-17 < 2026-10-14 | Do not advance; adaptive−frozen CI spans 0; calibration regression vs best single |
| II.8 | `challenger_sequence.py` `30df4643…` | 23 OK | `part-2-task-8/` 39 MB; 3,600-record store; hashes verified (5 entries); inventory | Do not advance; cold-start/thin-history signal; under-covered; recalibrate first |

- All diagnostics: 320 aligned draws where applicable, earlier chronological
  fit/development folds, inspected Task 2 blocks labelled
  development/diagnostic, records `retrospective_diagnostic`,
  `activationAllowed=false`; no release/activation; no shared-module edits.
- Cross-reconciliation: II.5 rotation fixture `7373bc82…` pinned by both
  II.5 and II.6 (0/539 overlap with Task 2 2026-12 weeks; 68 real player-games
  = 44 verified_played + 7 verified_dnp + 17 unverified, never zero-filled);
  II.3 ran II.2 module before its late narrow edit (params/signature unchanged;
  current SHA `aa7ba816…` pinned; composition diagnostic-optional).
- Status: accepted; independent reviewer handoffs at
  `implementation/prospective-2027/coordinator/review-ii1-ii4.md` and
  `review-ii5-ii8.md`.

### Entry 5 — integration verification and documentation (2026-12-31)

- Full package-qualified suite with loopback (114 modules):
  run 1 `Ran 2523 tests in 3118.175s; FAILED (failures=11, errors=2,
  skipped=5)`; two failures were new-batch evidence hygiene (duplicate
  `part-1-task-4/protocol/` copy with dangling sidecars; removed).
  Run 2 after deletion: `Ran 2523 tests in 3021.669s; FAILED (failures=9,
  errors=2, skipped=5)` — exactly the 11 pre-existing non-rename failures
  (2 errors `test_d12_publication_availability`, 6 failures
  `test_d01b_calibration_serving`, 1 each `test_form_replay`,
  `test_model_readiness`, `test_revision_store`), zero batch-introduced
  failures. `model.test_fixture_integrity` 43/43; `fixture_integrity verify`
  `ok=true`.
- Focused new-module run after reviewer corrections: 13 modules, 308 tests
  OK (`prospective_contract`+`prospective_eval` 36, `online_predict_timing`
  4, `episode_grade` 24, `pretip_grade` 26, 8 challenger modules 218);
  `pretip_capture` 16 tests separately (included in full-suite runs) →
  **324 new tests** across 14 modules. The full-suite run 2 predates the
  final reviewer-correction follow-ups (rotation 43→49, ensemble 31→32,
  sequence 23→25); those modules were rerun with final counts, and no
  existing module changed in the follow-ups.
- Protocol validate, read-only preflight for the next slot
  (`2026-12-31T22:00:00Z`, 88 expected rows pending capture), grading-fixture
  dry-run (`fullEligible=8, primaryEligible=7, matchedPairs=1,
  releaseEligiblePairs=0, invalid_comparator`), capture store validation
  (96/96 keys), main-DB unchanged (`ce5e85d2…`), frozen Task 2 evidence
  `git diff --quiet d84d5e8` clean, hash manifest spot checks (II.4 38/38,
  II.6 SHA256SUMS, II.1 42 entries, II.8 hashes) all passed; see merge
  report.
- Independent review: four reviewer handoffs under
  `implementation/prospective-2027/coordinator/review-*.md`:
  I.1 pass-with-findings / I.2 pass; I.3 pass / I.4 pass with continuation
  caveats; II.1–II.4 all pass-with-findings; II.5–II.8 all
  pass-with-findings (II.8 report/evidence corrections required). No gate,
  release or selection conclusion changed.
- Corrections applied during integration:
  - I.1 erratum revision 2 (`80829daa…`): §3.4/§3.5/§4.3/§5 rows 4–6, 8, 9,
    15; revision 1 preserved at `6d0ecab`; frozen Task 2 evidence untouched.
    I.2 handoff link and parenthetical fixed.
  - I.3/I.4 review D1–D8: contract hashes updated; component-level baseline
    fallbacks disclosed; slot table/missed-slot note; D1/D2/D5/D6 recorded as
    protocol v2 requirements in tasks P.1/P.3 and the runbook; I.4
    `post-freeze-patch.md` and `source-and-artifact-hashes.txt` remain the
    grader patch record.
  - II.8 final evidence: report `33a51fae…`, handoff `3c48284c…`, model
    `c1c61c3e…`, tests `6a6db750…` (25 tests), `hashes.json` `43802bf5…`
    (16/16 verified), candidate SHA `f890744a…` unchanged, coherence
    1,200/1,200 rescore-exact, coherent ranges minutes `[0.5, 58.0]`, FPTS
    `[−2.7, 109.15]`; inventory `8e45b608…`, minutes diagnostic
    `6efc5190…`, store records `3671addd…`, FPTS scorecard `ba388cf3…`.
  - II.1 tuning/control tables and paired-CI wording; II.2 FPTS-medMAE
    contrast CIs, opportunity-MAE prose and usable counts; II.3 teammate
    hazard referent, `run.log` note and composition arm marked
    non-reproducible-pending; II.4 persisted zero-dispersion audit, tail
    calibration tables, played-only framing, raw-parity check; II.5 shared-OT
    wording, serialized tolerance, oracle-coverage footnote, float64 npz,
    manifests + checksum records, new OT-period inference disclosure; II.6
    exact-vs-empirical labels, Brier overclaim, pending-final/eligibility
    handling, reproducible pair Spearman, counts; II.7 dates/cutoff,
    coverage diffs, paths, best-component/L1 wording, persisted full-block
    probe, fixture SHA256SUMS; II.8 coherence-range aggregation fix with
    regression test + deterministic rerun, PIT deciles, missingness and
    held-out cold-start disclosures, count/staleness fixes.
  - Batch-level: dangling duplicate protocol sidecar removed;
    `fixture_integrity verify` ok.
- Docs updated: `plan/tasks.md` (completed batch + open continuation items),
  `plan/next-model-improvements-legacy.md`, `implementation/README.md`,
  `plan/runbook.md`, `plan/directory.md`, `plan/plan.md`,
  `plan/model-experiments.md`, `tests/README.md`, this log, and the merge
  report.
- Commits: `30e2a02` (Checkpoint 0), `f8a780c` (baseline migration +
  pre-existing dashboard/serving work), `6d0ecab` (Part I), `c0f5e27`
  (Part II), final integration commit containing reviewer corrections, docs,
  reviewer handoffs and the merge report (pushed to `origin/main`).

## Part I.5 audit fixes — Fixes 1, 4 and 5 integration (2027-01-01/02 UTC)

**Integrated revision:** baseline `c6a4104` plus the Part I.5 Fixes 1/4/5
integration commit `43219ed` (followed by a docs-only commit recording this
hash and the final verification run); Fixes 2 and 3 were the earlier
`ef58540` commit. Work was parallelized across four teammates (`fix1-clock`,
`fix4-protocol`, `fix5-rotation`, `fix5-prior`) with disjoint write scopes and
coordinated through shared tasks 1–4. A concurrent Part II Tasks 2–3 session
shared the tree; only Part I paths are committed here (see
`part-1-fixes-coordination-note.md`).

- **Fix 1 live publication clock/freeze boundary**
  (`model/pretip_capture.py` `38c07e87…`, `model/pretip_serving.py`
  `db43c179…`, `tests/test_pretip_capture.py` `80a45dea…`): all capture paths
  default to live wall clock; explicit clocks only in fixture mode on
  temp/scratch roots (refused on live roots and live resume of fixture
  staging); frozen protocol with canonical `frozenAtUtc` required; hard
  issue/commit `> frozenAtUtc`, protocol ±30 min window and strict pre-tip
  cutoff on both pre-write issue and post-append commit; origin >=
  `firstEligibleSlotUtc`; commit evidence recorded after the atomic append in
  capture-manifest slot and staging publication (immutable records retain
  only issue evidence); fixture/audited override captures are diagnostic
  (`diagnostic=true`, `provenance.kind=retrospective_diagnostic`) and grade
  to zero release-eligible pairs; a commit crossing window/tipoff raises
  after persisting non-qualifying manifest evidence; replay samples no clock
  and preserves issue/commit/verdict evidence; `build_store_manifest` v1
  bytes unchanged (`d053b38f…`) and v2-aware policy prose.
- **Fix 4 successor H24 protocol v2** (`model/prospective_protocol.py`
  `0ff54ad4…`, `model/pretip_grade.py` `7ce814fc…`,
  `tests/test_prospective_protocol_successor.py` `e9945cb4…`): v2 frozen at
  `2027-01-01T16:19:58Z`, `protocol.json` `5fd85b11…`, rules `e569279a…`,
  `firstEligibleSlotUtc=2027-01-01T18:00:00Z`, store
  `prospective-2027-h24-v2` at `data/eval/prospective-2027/capture-v2`; v1
  archived byte-identically (`41e92e5d…`, manifest `57c2f70c…`); rolling
  fit-cutoff policy with per-arm floors enforced, recursive leakage hard gate,
  missed-slot accountancy separate from capture-conditional denominators,
  baseline component fallback extraction/declaration, refreshed dry-run pins
  (`grade-2a5dea335f3ffd8d`, `558ba983…`), deterministic successor fixture
  (12 files), 22 new tests, and frozen-v2 synthetic rehearsal (8 explicit
  pairs, 5 release-eligible, exact fit/timing denials). Default grader store
  paths now target `capture-v2`; v1 regrade uses explicit v1 paths + archived
  v1 protocol.
- **Fix 5a rotation OT counts** (`model/challenger_rotation.py`
  `6e1b99fb…`, `implementation/prospective-2027/part-2-task-5/build_diagnostic.py`
  `f45465b3…`, `tests/test_challenger_rotation.py` `75f8f8bd…`): DB-free
  `infer_ot_periods` (both-team 50-min/period, one-complete-team 25-min/period,
  explicit verified period evidence, team-minutes fallback) verified 0/1/2;
  builder routes game OT, league prior, team histories and realized arm
  through it; v2 identities/edition, `--replace-fixture` guard, dynamic
  serialized tolerance; synthetic rehearsal `{0,1,2}` draws and reproducible
  `--check`; archived v1 fixture/evidence untouched
  (`7373bc82…`/`bb45a57d…`) and marked `reuseAllowed=false`; real v2
  regeneration/re-pin and II.6 rerun data-blocked with recheck steps in
  `part-2-task-6/rotation-ot-fix-recheck.md`.
- **Fix 5b zero-history prior** (`model/online_role_eval.py`, 
  `model/challenger_prior.py`, prior fixture/tests, archived predictor/verify
  scripts): empty-history prior exposure now enters once (rates = prior rates,
  count means = prior rates, conversion/minutes/sigma unchanged); populated
  histories bit-identical to pre-fix baseline; `EVAL_VERSION=online-role-eval-2`
  with `v2_single_empty` default and `v1_double_empty` legacy switch;
  archived predictor/verify and `run_diagnostic.py` pin legacy so archived
  comparison stays reproducible (erratum frozen evidence 11/11 OK); synthetic
  prior fixtures regenerated data-free (`debut_zero_history` FPTS median
  49.7→22.25, `archivedV1` retained); real predictor/diagnostic reruns
  data-blocked, analytic impact recorded only.
- **Verification:** broad Part I/II relevant run 418 tests OK (5
  data-dependent skips), including `test_pretip_capture` 25 (1 skip),
  `test_pretip_grade` 33, `test_prospective_protocol_successor` 22,
  `test_prospective_contract` 18, `test_prospective_eval` 18 (2 skips),
  `test_prospective_capture` 22, `test_online_role_eval` 10,
  `test_challenger_prior` 23, `test_challenger_rotation` 67,
  `test_challenger_joint_weekly` 31, `test_online_predict_timing` 4,
  `test_episode_grade` 24, `test_model_readiness` 30 (2 skips);
  `model.fixture_integrity verify` ok 0 problems (23 SHA256SUMS manifests, 9
  sidecars); v2 and archived v1 protocols validate; tracked first-pair
  evidence, archived rotation/prior/Task 2 evidence byte-unchanged.
- **Data-blocked (no `data/` tree in this checkout; not run and not
  claimed):** fresh origin-known v2 snapshot, live next-slot preflight/capture
  and v2 grade, original-pair regrade under archived v1 protocol with verified
  finals, real rotation v2 package regeneration/re-pin and Part II.6 rerun,
  real online-role-updates / Part II.1 reruns, and restored-DB write tests /
  saved API reads / first-pair store-byte hashes. Exact commands are in
  `part-1-fix-4/runbook-v2-commands.md` and `plan/runbook.md`.
- **Docs updated:** `plan/tasks.md` (Fix 1/4/5 status + Part I merge
  instructions), `plan/next-model-improvements-legacy.md` (Fixes 1/4/5
  section and waves table), `implementation/README.md`, `plan/runbook.md`,
  `plan/directory.md`, `plan/plan.md`, `tests/README.md`, this log.

## Part II follow-up Tasks 2 and 3 integration (2027-01-01 UTC)

Baseline `c6a4104`; integrated on top of Part I commit `43219ed`. Only
Part II Tasks 2–3 paths were staged. Raw `data/` is absent in this checkout,
so both tasks are bounded **retained-evidence** diagnostics on the Part II.4
`hmm_current` base artifacts (`fit`/`confirmation_late`/`diagnostic_repeat`),
the Task 2 manifest/outcomes/episodes, retained frozen `recent_workload`
stores and the Task 5 E1 cohort. Every record is `retrospective_diagnostic`
with `activationAllowed=false`; no serving, dashboard, protocol or main-DB
change; **no arm advanced**. [Merge report](../../merge-20270101-180500.md) ·
[Brief](part-2-tasks-2-3-brief.md) · [Input manifest](part-2-tasks-2-3-input-manifest.json)

- **Task 2 signed median bias** (`model/challenger_bias.py` `2c126992…`,
  `tests/test_challenger_bias.py` `04900bed…`, 44 tests; fixtures
  `model/fixtures/prospective-2027/bias/`; evidence `part-2-task-2-bias/`;
  report `part-2-task-2-signed-median-bias-20270101-172300Z.md`): outcome-
  balanced signed-error scorecard on 4,248 retained cases / 1,412 outcomes
  (fit/confirmation_late/diagnostic_repeat; 2,308/952/960 usable base).
  Released simulator core FPTS signed median bias +0.567/+0.702/+0.930
  (MAE 4.226/4.960/4.240) and minutes −0.038/+1.173/+0.707 (MAE
  5.402/6.437/4.853); season-to-date median uniformly more biased and worse
  in MAE; retained frozen `recent_workload` matched only 63/40/124 cases
  (60/38/124 usable; three-arm 222 cases/210 outcomes) with small uncertain
  differences on diagnostic_repeat. Predeclared earlier-block recurrence gate
  failed: FPTS W15 sign flip (−0.106; fit/conf pooled +0.572/+0.080) and
  opportunity-rate magnitude 0.0086 < 0.05 (minutes passed), so no center
  adjustment was fitted/evaluated on diagnostic_repeat (evidence
  insufficient; transform/fit remain tested code with a documented
  integer-rounding conversion caveat). Repeated-origin, DNP/provisional
  (full manifest 20,397 DNP / 48,390 provisional; 0 zero-filled actuals),
  recent-workload parity, scoring parity and Murray example audits recorded.
- **Task 3 teammate-absence redistribution** (`model/challenger_absence.py`,
  `tests/test_challenger_absence.py` 50 tests; fixtures
  `model/fixtures/prospective-2027/absence/`; evidence
  `part-2-task-3-absence/`; report
  `part-2-task-3-absence-redistribution-20270101-171520.md`): origin-known
  report-confirmed absence selection (late/start-on-target runs excluded at
  R1/R3/R7; 0 played-conflict/team-change exclusions), share-weighted
  partial pooling by recipient × absent role with chronological-fold OOF
  shrinkage (fit k minutes 160/FGA 40/AST 160/FTA 320; pooled effects
  +0.0880/+0.0307/−0.0176/−0.1025), unadjusted fallbacks, coherent lines
  with per-draw conversion preserved and exact rescoring. Fit 2,109 adjusted
  cases/725 outcomes + 147 controls/60 outcomes; eval confirmation_late
  789/278/2wk and diagnostic_repeat 854/295/3wk. Raw diagnostic_repeat FPTS
  CRPS 2.9888, minutes CRPS 3.7072, min medMAE 4.879; minutes arm
  overcorrected (+0.816→−1.285 mean signed; medMAE +0.256 [0.090,0.485]; FPTS
  CRPS +0.010); attempts-only FPTS CRPS −0.0219 [−0.0304,+0.0154], FGA-rate
  signed −0.0185 [−0.0192,−0.0119] but FGA error worsened and primary
  ISO-week upper bound +0.0154 not <0; assists ~identity; combined FPTS
  CRPS +0.0022. Gates: attempts-only passes G1/G2/G4/G5/G6, fails G3; no arm
  passes all gates, baseline retained, feasible-rotation ablation deferred
  (no full-team coherent draws). Task 5 E1 audit: 66 official zeros known at
  E1 (65 out/1 doubtful), 84 run-pairs known at E1, 17 start-on-target runs
  excluded at R1/R3/R7; physical-identity/share/bounds/exact-rescoring audits
  clean.
- **Verification:** `model.test_challenger_bias` 44 OK,
  `model.test_challenger_absence` 50 OK, combined affected run 138 tests OK
  (2 skips); `model.fixture_integrity verify` ok 0 problems; Task 3
  `finalize_artifacts.py --check` 43/43 ok; both evidence `SHA256SUMS`
  verified; Task 2/3 input hashes match manifest; reproducibility checks
  recorded. Independent review `ii23-review` in
  `coordinator/review-ii-tasks-2-3-20270101-190917Z.md` (Task 2 PASS, Task 3
  PASS WITH MINOR FINDINGS; no gate-changing issues).
- **Agent timeout note:** both modeling teammates delivered modules, fixtures,
  tests, diagnostics, reports and handoffs before session timeout; the lead
  renamed the Task 2 report to its correct UTC timestamp, generated Task 2
  `hashes.json`/`SHA256SUMS`, ran verification, wrote root docs and the merge
  report, and integrated the batch.
- **Integration commit:** `9f0d5a9` (first integration commit, made by the
  coordinating session after this Part II session timed out; includes all
  Task 2/3 code, tests, fixtures, evidence, reports, brief, independent review
  and root docs). A follow-up docs/evidence commit applies the reviewer
  findings 1/3/5/6/7 (UTC date label, usable-case base-draw counts,
  root-relative `sha256sum -c`, Task 3 conversion-rounding caveat,
  confirmation-late target end 2026-04-12), refreshes Task 2/3
  report/handoff/hash/SHA bytes and records final verification.

## Part I.5 post-integration data rebuild and live run (2027-01-01/02 UTC)

- **Why:** the Part I.5 integration initially recorded the Fix 4 live steps and
  Fix 5 real reruns as data-blocked because the checkout had no `data/` tree
  and the sibling data workspace (`/home/aether/Documents/fantasy/data`) was
  absent. The user asked for the data to be fetched/derived and for the goal
  to resume.
- **Data rebuild (`b7c1b9b`):** added
  `implementation/scripts/fetch_local_data.py` and
  `plan/implementation-agent.md`. Reachable sources: Sleeper API (200) and
  `basketball-data.billmill.org` archive (200; season 2027 through
  2026-12-31); NBA CDN and injury-report PDF hosts return 403. The script
  wrote saved Sleeper inputs, 14 archive partitions and a synthesized
  `schedule.json` under `data/` (initially fetched to the parent Documents folder, then moved into the workspace `data/` tree on 2027-01-02); `model refresh
  --offline --archive-dir ...` built `data/player-projections.sqlite3`
  (~32 min, 233,627,648 bytes; appearances 45,687; team-games 3,470;
  final-coverage 2,460; game `0022600482` verified final/complete). Snapshot
  `data/eval/prospective-2027/working/pretip-v2-20270101T2200Z.sqlite3`
  (`dfc8c5be…`).
- **Prior pool:** archived Task 2 diagnostic pickle absent; rebuilt a local
  diagnostic-block prior pool from the rebuilt DB at prior-fit origin
  `2026-12-09T12:00:00Z` (`known_from` backdated for pre-origin rows; bios
  absent → `rookiePoolStatus=fallback_league_pool`), SHA-256 `312705d8…`
  (archived `2392b9ed…`), re-pinned in a local
  `data/eval/prospective-2027/working/priors-local/prior-pools-local.json` (initially under the parent Documents folder, moved into the workspace); this
  substitution is disclosed in the live evidence and must not be presented as
  the archived Task 2 artifact.
- **Live v2 capture:** `H24@2027-01-01T22:00:00Z` (game `0022600493`),
  preflight `ok=true` (45 cases/90 rows, 23.3 min inside window); capture
  published at issue/commit `2027-01-01T22:26:10Z` (`clockMode=live`,
  `qualifiesForRelease=true`, 90 appended; baseline 44 fallback + 1 abstain,
  candidate 45 issued, 0 official zeros); store SHA-256s records
  `0d901e33…`, capture manifest `1c168f95…`, universe `94f3ac22…`, store
  manifest `a5f8e8a4…`. `resume` replayed with 0 appended and original
  issue/commit evidence preserved.
- **v2 grade:** `grade-e1c3ff80677e99e8` / `lbl-5ac143ad0074a8af`; protocol
  consistent against v2; 45 full/primary eligible cases; 45 pending outcomes;
  0 matched/release pairs; `pending_no_verified_played_outcomes`. Baseline
  records denied release on calibration provenance
  (`non_authoritative_uncalibrated_diagnostic` — rebuilt DB has no archived
  calibration artifacts/pooled maps). Accountancy: 1 captured slot/45 cases,
  0 derived in-study missed slots, predecessor gap 10 slots/1 captured/9
  uncaptured/350 known uncaptured cases.
- **v1 original-pair regrade:** scratch store reconstructed from tracked
  first-pair evidence (hashes matched `store-sha256-at-grade.txt`), archived
  v1 protocol + rebuilt DB: `grade-7603562ab76bdf77` /
  `lbl-07da86cccbd6b07a`; 48 cases; 27 verified played, 21 missing, 0 pending;
  27 matched and release-eligible pairs; `pending_headline_minimum`; no
  release denials for eligible pairs. 21 missing are roster players absent
  from archive status/box rows (archive `player_game_status`: 35 rows = 27
  played + 8 inactive).
- **Evidence:** `implementation/prospective-2027/part-1-fix-4/live-20270101/`
  (`live-run-summary.json`), report
  `implementation/part-1-fix-4-successor-protocol-live-run-20270102.md`.
  Tracked first-pair and pending-grade evidence untouched.
- **Concurrent Part II Tasks 2-3 batch:** the other coordinator session
  completed its batch and wrote root docs/merge report
  (`implementation/merge-20270101-180500.md`) but timed out before committing.
  The surviving lead committed that batch as `9f0d5a9` (its paths + its root
  docs edits + reviewer handoff; 94 new tests verified OK) and then layered
  the Part I live-run doc updates in the follow-up commit. Data blended into
  the shared docs is preserved in both directions.
- **Still open:** release-eligible calibrated baseline; future v2 outcomes
  after archive update; fresh snapshot for later v2 captures; missed
  `18:00Z` slot enhancement; real rotation v2 regeneration/II.6 (replay DB
  absent); Task 2/Part II.1 reruns (predictions/prior pickle/run sources
  absent).

## Part I.5 round-4 addendum — second v2 live slot and real rotation v2 regeneration (2027-01-02 UTC)

- **Second v2 live H24 slot `H24@2027-01-02T00:00:00Z`** (games
  `0022600494`/`0022600495`, target `2027-01-03`): preflight `ok=true` (85
  cases/170 rows, 10.8 min before origin); capture published at issue/commit
  `2027-01-01T23:52:00Z` on the live wall clock (`clockMode=live`,
  `diagnostic=false`, `qualifiesForRelease=true`, 170 appended; baseline 82
  fallback + 3 abstained, candidate 85 issued, 0 official zeros; records
  SHA-256 `78e0b24e…`); `resume` replayed with 0 appended and original
  issue/commit evidence preserved. Cumulative two-slot v2 grade
  `grade-951f961f5b9d0f81` (`lbl-de38f20263c1e6d0`): protocol consistent
  against v2; 130 full/primary eligible cases, 130 pending outcomes, 0
  matched/release pairs, `pending_no_verified_played_outcomes`; accountancy
  captured 2 slots/130 cases, 0 derived missed in-study slots; baseline
  calibration provenance still denies release (uncalibrated fallback).
  Evidence: `implementation/prospective-2027/part-1-fix-4/live-20270101/v2-slot2/`
  and `live-run-summary.json` (`v2LiveCaptureSlot2`).
- **Real rotation v2 regeneration + re-pin (Fix 5a).** Run against the rebuilt
  archive-derived DB (`data/player-projections.sqlite3`, snapshot
  `dfc8c5be…`): `build_diagnostic.py --db ... --out
  implementation/prospective-2027/part-2-task-5/diagnostic-2 --fixture-root
  model/fixtures/prospective-2027/rotation --replace-fixture` (68.24 s;
  `--check` reproducible true, 24 artifact entries ok, saved/current/fresh
  fixture manifest `fb442881…`). Active fixture is now
  `prospective-2027-rotation-fixture-2` (`manifest.json` `fb442881…`,
  `fixtureDataSha256` `0174711d…`; real-game OT draws `{0:294,1:17,2:9}` for
  `0022500318` and `{0:318,1:2}` for `0022500320` per team vs v1
  `{0:294,2:26}` / `{0:318,2:2}`; constraints 1.0; 0 line-audit mismatches).
  Archived v1 fixture copied byte-identically to
  `implementation/prospective-2027/part-1-fix-5/rotation-fixture-v1/`
  (`7373bc82…`, `bb45a57d…`) before replacement; v1 evidence under
  `part-2-task-5/` remains untouched. Tests updated for active v2 + archived
  v1 (`tests/test_challenger_rotation.py`, `tests/test_challenger_joint_weekly.py`
  hard-coded ids); rotation/joint-weekly suites 98 tests OK; broad Part I/II
  integration run 512 tests OK (3 data-dependent skips);
  `model.fixture_integrity verify` ok. Gate updated to
  `real-v2-regenerated-from-rebuilt-archive-db; ii6-rerun-blocked`.
  **Provenance caveat:** the original Dec 16-29 replay coverage DB remains
  absent; v2 used the rebuilt archive DB (disclosed in gate/evidence), so it
  is not an exact original-vintage rerun. **Still blocked:** full Part II.6
  rerun/re-pin (Task 2 `predictions-merged.npz` + Dec 29 Sleeper run sources
  absent; archived II.6 outputs stay v1-only), Task 2/Part II.1 reruns,
  release-eligible calibrated baseline, future v2 outcomes after archive
  update, fresh snapshot for later captures, missed `18:00Z` slot.
- Commits: live-run evidence/docs and data-fetch tooling in `b7c1b9b`; docs
  update in `85d0908`; this round's second-slot + rotation v2 changes in the
  follow-up commit recorded in `git log`.

## Part I.5 round-5 addendum — slots 3-4 and partial II.6 v2 recheck (2027-01-02 UTC)

- **Slots 3 and 4 captured:** `H24@2027-01-02T00:30:00Z` (game
  `0022600496`; preflight ok, 48 cases/96 rows; issue/commit
  `2027-01-02T00:51:45Z`; baseline 46 fallback + 2 abstained, candidate 48
  issued; records `4be59770…`) and `H24@2027-01-02T01:00:00Z` (games
  `0022600497`/`0022600498`; preflight ok, 99 cases/198 rows; distinct issue
  `00:55:24Z` / commit `00:55:25Z`; baseline 95 fallback + 4 abstained,
  candidate 99 issued; records `32adb9b3…`). Both live-clock
  `qualifiesForRelease=true`; slot 4 replay-preserved with 0 appended.
  Cumulative four-slot grade `grade-ae2c936830217551`
  (`lbl-a4e7a47e1a67752c`): 277 primary eligible cases / 277 pending
  outcomes, 0 matched/release pairs, accountancy captured 4 slots/277 cases,
  0 derived missed in-study slots; baseline calibration provenance still
  denies release. Evidence: `part-1-fix-4/live-20270101/v2-slot3-4/` and
  `live-run-summary.json` (`v2LiveCaptureSlot3/4/Multi`).
- **Partial II.6 v2 recheck:** new `part-2-task-6/rotation_v2_recheck.py`
  ran the two scenarios that do not need Task 2 merged predictions against
  the active v2 fixture (14 s), evidence in
  `part-2-task-6/rotation-v2-recheck/` (`recheck-summary.json` etc.):
  fixture evaluation counts and armRows unchanged; `ii5-feasible-real-games`
  reproduces 68 player-games / 44 supported / 68 one-game weeks with all five
  arms changed slightly (weekly-high CRPS 3.104713→3.113891, meanBrier
  0.084984→0.085152; matchup home-win Brier e.g. independent
  0.037754→0.036216, feasible_team_combined 0.036758→0.035352). Scenario A
  (`task2-real-team-weeks`) not rerun: `predictions-merged.npz` and Dec 29
  Sleeper run sources absent. Archived II.6 outputs remain untouched/v1-only;
  gate `ii6Dependency.recheckPerformed` records the recheck.
- Docs updated: tasks, legacy completed work, implementation README, runbook,
  plan, directory, implementation-agent, live-run report, merge report, gate,
  rotation handoff/recheck note, rotation changed-files manifest.


## Workspace data-location cleanup (2027-01-02 UTC)

- Per operator instruction, **all local data folders now live inside the
  session workspace under this checkout's gitignored `data/` tree**, not in
  `/home/aether/Documents/data`:
  - `data/archive/` (14 Parquet partitions), `data/sleeper/1411448359499075584/`
    (`league-2026.json`, `rosters.json`), `data/schedule.json`,
    `data/fetch-report.json` (paths rewritten project-relative; hashes/bytes
    unchanged; `relocatedFrom`/`relocatedAtUtc` recorded).
  - `data/eval/prospective-2027/` snapshots/capture-v2 store/grading plus
    `data/eval/prospective-2027/working/priors-local/` (local prior pool and
    meta); the old external `priors-local` duplicate and the parent
    `/home/aether/Documents/data` directory were removed.
- Code now resolves project data directly: `model.sources.DATA_ROOT =
  PROJECT_ROOT / "data"` (used by `saved_inputs`), `model.service` schedule
  fallback reads `data/schedule.json`, `fetch_local_data.py` defaults its
  workspace root to this checkout, and `model/subagent_work/data` was
  repointed from the old external path to `../../data` (resolves to
  `data/`). `tests/test_schedule_import.py` reads `sources.DATA_ROOT`.
  `plan/implementation-agent.md`, `plan/runbook.md`, `plan/directory.md`,
  `plan/tasks.md`, legacy completed-work notes, live-run/merge reports and the
  II.6 recheck script/notes were updated accordingly.
- Verification (2027-01-02T04:50Z): `sources.saved_inputs` loads 8 rosters /
  133 roster players from `data/sleeper/1411448359499075584/`; `data/schedule.json`
  loads via `sources.DATA_ROOT` (1,230 regular-season games, seasonYear
  `2026-27`); all 18 `fetch-report.json` paths exist and archive/sleeper
  SHA-256s match the recorded digests; `model/subagent_work/data` resolves to
  `/home/aether/Documents/fantasy-basketball-projections/data`;
  `model.test_schedule_import` 25 OK; `model.test_pretip_capture
  model.test_pretip_grade model.test_model_readiness model.test_prospective_capture
  model.test_challenger_rotation model.test_challenger_joint_weekly` 208 OK
  (1 skip); `rotation_v2_recheck.py` reran in 14.2 s with the same comparison
  (fixture counts/arms equal; real-games arms changed slightly);
  `model.fixture_integrity verify` ok; no `data/` content is tracked (still
  gitignored) and `/home/aether/Documents/data` is gone.
- Commit: docs/code/evidence relocation in the follow-up commit recorded in
  `git log` (on top of `ff68e52`).

## Clean rebuild applied on this machine (2027-01-02T06:51Z fetch)

- Applied the new clean-rebuild and v1-regrade instructions added in commit
  `26ea4e0` (`plan/implementation-agent.md` §3–§4). Preserved the previous
  vintage under `data/backups/pre-rebuild-20270102T064900Z/` (raw old main DB
  `dfc8c5be…`, `.backup` `7c6f5c09…`, old archive/Sleeper/schedule and old
  fetch report `7011028b…`).
- Forced fetch → `data/fetch-report-20270102T065500Z.json` (SHA-256
  `ef9fcdd1…`; archive 14 files / 20,542,197 bytes through 2027-01-01;
  schedule 1,230 games / 511 final, SHA-256 `9220065f…`; Sleeper
  `dd787b…`/`9570d7…`). Offline refresh ran 06:51:47→07:31:50Z (~40 min) into
  `data/player-projections-rebuild-20270102T065500Z.sqlite3` (234,086,400
  bytes, SHA-256 `4963e0fc077bc0db85044811ad1d75fa22d2759bd1ff013925a0a17699027c9d`).
- Verified with the guide's script: 17/17 source hashes; `integrity_check=ok`;
  no FK violations; appearances 45,837; team_games 3,482; final_game_coverage
  2,460; injury_report_editions 1,291; latest appearance/verified final
  2027-01-01; snapshot issued `2027-01-02T06:51:47.708950+00:00`.
- Promoted the verified DB and report to `data/player-projections.sqlite3` and
  `data/fetch-report.json` per the consolidation plan; the old live DB was
  copied to the backup first. Pinned v2 snapshot `dfc8c5be…`, capture-v2
  store, grading pointers/dirs, priors-local and `reconstructed-v1/` are
  unchanged.
- v1 regrade on the rebuilt DB under
  `data/eval/prospective-2027/regrade-v1-20270102T065500Z/`: label
  `lbl-71099a3a11b06196`, grade `grade-9086890e3a5138ee`, 48 cases,
  27 verified_played / 21 missing, 27 matched/release-eligible pairs,
  `pending_headline_minimum`, `releaseEligible=false`. Canonical v1 grade
  `grade-7603562ab76bdf77` untouched.
- Original-machine transfer-list hashes were checked; all three historical
  paths are absent on this machine, so no transfer/original rerun was
  performed.
- Verification: 155 targeted tests OK (2 skips), 178 broader
  prospective/rotation tests OK (2 skips), `fixture_integrity verify` ok,
  latest v2 slot `resume --check-only` replayed, `pretip_grade show` summary
  unchanged (`grade-ae2c936830217551`, 277 eligible, 0 matched).
- Evidence: [clean rebuild report](../../clean-db-rebuild-20270102.md) and
  [evidence copies](../clean-rebuild-20270102/).
