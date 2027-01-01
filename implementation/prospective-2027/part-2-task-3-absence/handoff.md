# Part II Task 3 handoff — opportunity redistribution after confirmed teammate absences

- **Assignment:** Part II Task 3 (`plan/tasks.md` §Part II.3), shared task board
  `task-2`; owner `ii3-absence`.
- **Status:** implementation, synthetic fixture, 50 focused tests, bounded
  retrospective diagnostic, timing audit and predeclared gate evaluation
  complete. **Retrospective/diagnostic only; `activationAllowed=false`;
  `anyArmRecommended=false`; no serving default, dashboard, protocol or
  main-database change.** No git commit or push by this agent.
- **Report:** [implementation/part-2-task-3-absence-redistribution-20270101-171520.md](../../part-2-task-3-absence-redistribution-20270101-171520.md)
  (SHA-256 `4b9c513607bc1e9ed491f31e0fd44e4ff0215559eb0463e3f184a11712707aba`,
  UTC creation `2027-01-01T17:15:20Z`).
- **Evidence dir:** `implementation/prospective-2027/part-2-task-3-absence/`
  (the pre-existing `implementation/prospective-2027/part-2-task-3/` tree holds
  the prior Part II.3 duration-transitions evidence and was **not** modified).
- **Baseline:** commit `c6a4104f6aae1accc4d4d7bdbb517d0a66dafe6f`; the shared
  working tree also contained unrelated concurrent Part I Fix 5 edits, none of
  which were edited, reverted, staged, committed or called by this task.
- **Predeclaration:** `predeclaration.json` SHA-256
  `47a5e9d378ff863aac5acd72b724f14110b38660163a32550359073c763ce1e4`
  (created `2027-01-01T15:46:45Z`; `predeclaration.md`
  `cbde596c03c41ab3e43b6b3b8f35649563cdcb45b1bfc56b70aadcc42d3a8800`),
  frozen after the fit-slice-only probe (`fit-probe.json` `0da8bb68…`) and
  before any evaluation-block outcome/draw/residual/metric was opened.
- **Full hash manifest:** [hashes.json](hashes.json) (report hash filled last;
  bytes verified after writing). Evidence `SHA256SUMS` uses project-relative
  paths with a header comment.

## Changed / added files (write scope only)

| Path | Role | SHA-256 |
|---|---|---|
| `model/challenger_absence.py` | evaluation-only adapter: origin-known absence selection, roles/shares, partial-pooling fit + OOF shrinkage, coherent draw transform, metrics/bootstrap, audits, feasible-budget helper, fixture loader | `4eb4f2c56312a1ca3f2d4adcba85a2676c54f71d506ce9cba50b7f25574f791d` |
| `tests/test_challenger_absence.py` | 50 focused tests | `c9a10d2d567bfb4c9ea3a020cd7bd3c6abd30780f0bf7b0ce000f96a2f92bbd0` |
| `model/test_challenger_absence.py` | symlink → `../tests/test_challenger_absence.py` | same target |
| `model/fixtures/prospective-2027/absence/` | `build_fixtures.py`, `cases.json` (16), `fit-example.json` (157 records), `apply-example.json` (5 scenarios), `manifest.json`, `README.md`, `SHA256SUMS` | manifest `45543f087fd1591b2ba79b1c0d5aece3f9d4fb1c96effe56afaa2d8bf3013977`; SHA256SUMS `0b9ad39dbb53cbdec2355bb8fa74ab6075bc0bed2bff017be60c2047778d9e10` |
| `implementation/prospective-2027/part-2-task-3-absence/fit_probe.py` + `fit-probe.json` | fit-slice-only cohort/residual probe generated before predeclaration | `be8609fb…` / `0da8bb68…` |
| `.../predeclaration.json` / `predeclaration.md` | frozen design, constants, gates | `47a5e9d3…` / `cbde596c…` |
| `.../run_diagnostic.py` | reproducible evidence runner (`--check` recomputes + compares; no writes) | `e91366dc6c9a7f407e50265107f993cdae3d4130be30e82d7bb3e28157c403fa` |
| `.../evaluate_gates.py` | applies predeclared G1–G6 gates → `decision.json` | see `hashes.json` |
| `.../finalize_artifacts.py` | writes/verifies `hashes.json` (report hash last) + evidence `SHA256SUMS` | see `hashes.json` |
| `.../fit.json` | fit params, OOF tables, control/cell/shrinkage, raw-residual sensitivity | `66948797…` |
| `.../cohort-summary.json` | per-slice cohort/role/fallback/audit counts | in `hashes.json` |
| `.../evaluation-confirmation_late.json`, `evaluation-diagnostic_repeat.json` | overall arms, paired contrasts (week/outcome/R1 bootstraps), subgroups, audits | in `hashes.json` |
| `.../timing-audit.json` | Task 5 E1 official-zero + R1/R3/R7 late-report audit | in `hashes.json` |
| `.../decision.json` | per-arm G1–G6 results and final decision | in `hashes.json` |
| `.../run-metadata.json` | input/code hashes, before/after input hash check, runtime, environment | in `hashes.json` |
| `.../scorecard-tables.md` | compact evidence tables | in `hashes.json` |
| `implementation/part-2-task-3-absence-redistribution-20270101-171520.md` | report | `8a5d87e2…` |

No edits to root docs, `plan/*`, `implementation/README.md`, `tests/README.md`,
Part I Fix 5 paths, Part II.5 paths, `data/`, or the prior `part-2-task-3/`
evidence. Evidence JSON total ≈ 12 MB; the bulk is the descriptive paired
outcome-cluster bootstrap diagnostics (cluster lists/means for 278–295
outcomes per contrast) in the two evaluation files.

## Data blocker and evidence status

The raw-data workspace is absent (`model/subagent_work/data ->` broken symlink;
no `data/player-projections.sqlite3`, replay DB, prior pools or Task 2
`predictions-merged.npz`). No fresh outcomes and no full serving-path replay
could be produced. The diagnostic uses the retained Task 4 `hmm_current` base
draws (`released_simulator_core`) plus Task 2 outcomes/episodes and the Task 5
E1 cohort. The full calibrated serving path (`quarter-role-closing-6`) is not
reconstructible and is not claimed. Fresh-outcome prospective, serving-path and
release/activation claims remain open.

Inputs were pinned by SHA-256 from
`implementation/prospective-2027/coordinator/part-2-tasks-2-3-input-manifest.json`
and verified **before and after** the run (`run-metadata.json` →
`inputHashesStable: true`); all matched, so no frozen-copy fallback was needed.
The exact bytes used are listed in `hashes.json` → `inputs` (Task 4
`fit`/`confirmation_late`/`diagnostic_repeat` cases/base/profiles; Task 2
`cases/outcomes/episodes.jsonl.gz`; Task 5 `case-meta.json`, `cases.jsonl`,
`predictions.npz`, `outcomes.jsonl`).

## Exact commands, tests and observed results

```bash
# from the project root, pinned interpreter
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python \
  -m unittest model.test_challenger_absence
# Ran 50 tests in ~0.3 s — OK

PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python \
  model/fixtures/prospective-2027/absence/build_fixtures.py
# deterministic: 16 selection scenarios, 157 fit records, 5 apply scenarios;
# manifest 45543f08…, SHA256SUMS 0b9ad39d…

PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python \
  implementation/prospective-2027/part-2-task-3-absence/run_diagnostic.py
# full run incl. exact per-draw rescoring: 275.1 s

PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python \
  implementation/prospective-2027/part-2-task-3-absence/run_diagnostic.py --check
# {"files": {... all ok: true}, "ok": true}  (recomputes and compares; no writes)

PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python \
  implementation/prospective-2027/part-2-task-3-absence/evaluate_gates.py
# writes decision.json; anyArmRecommended=false; passingArms=[]

PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python \
  -m model.fixture_integrity verify
# ok: true, problems: []; model/fixtures/prospective-2027/absence/SHA256SUMS
# discovered as active_fixture, all entries ok

PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python \
  implementation/prospective-2027/part-2-task-3-absence/finalize_artifacts.py
# writes/verifies hashes.json + evidence SHA256SUMS
```

`run_diagnostic.py --check` passed (`ok: true`) over `fit.json`,
`cohort-summary.json`, both evaluation files, `timing-audit.json`,
`run-metadata.json` and `scorecard-tables.md` (volatile timestamps/runtime
stripped). The run was repeated once after fixing a false-negative physical-
identity audit accumulator (`ok` was set false unconditionally while every
violation count was 0); the saved evidence now reports `physicalIdentity.ok =
true` with all violation counts 0.

## Cohort, fallback and audit counts

| Slice | Usable cases | Adjusted | No-absence controls | Fallbacks (no known absent role) | Adjusted outcomes | ISO weeks |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `fit` (2026-03-20..29) | 2,308 | 2,109 | 147 | 52 | 725 | 2026-W12..W13 |
| `confirmation_late` (2026-04-05..15) | 952 | 789 | 136 | 27 | 278 | 2026-W14..W15 |
| `diagnostic_repeat` (2026-12-16..28) | 960 | 854 | 101 | 5 | 295 | 2026-W51..W53 |

- Fit cases/outcomes: 2,308 cases / 772 outcomes; 147 controls = 60 outcomes,
  weight 49.0 (only **3 teams** — disclosed limitation); 13 outcomes appear as
  control under one lead and adjusted under another (origin-known sets change
  with lead; confirmation 21, diagnostic 19). Fit adjusted weight 703.0.
- Selection audit (case-episode counts): late reports (`firstMissedDate > origin
  day`) fit 3,043 / confirmation 1,327 / diagnostic 1,196; runs starting on the
  target date fit 1,973 / confirmation 837 / diagnostic 772 (all late at
  R1/R3/R7). `playedParticipantExcluded` = **0** and `teamChangeExcluded` = 0
  in all three slices (safeguards fixture-tested; they removed nothing in these
  windows, so evaluation was not filtered on target outcomes).
  Duplicate/recipient/other-team exclusions: recipient 0, duplicate 0,
  other-team 9,983 / 3,674 / 4,417.
- Audit-only return-to-lineup counts: `returnToLineupTeammates` (any played
  teammate with a prior run returned on/before target) fit 18,656 /
  confirmation 7,730 / diagnostic 7,908; narrow `returnToLineupOnTargetTeammates`
  (`returnGameId == target` or `returnDate == targetDate`) 1,922 / 650 / 471;
  `priorAbsenceEndedBeforeTargetTeammates` 18,958 / 7,878 / 8,124;
  `returnToLineupRecipient` 1,930 / 801 / 837. These are **audit-only counts,
  never adjustment features**.
- Partial role evidence (some absent teammate unknown role, adjusted on known
  shares): 872 / 187 / 351. Fallback reasons in all Task 4 slices:
  `fallback_no_known_absent_role` only.
- Absence multiplicity (adjusted): fit single 296 / multiple 1,813;
  confirmation 228 / 561; diagnostic 48 / 806. Recipient role (adjusted):
  fit low 746 / mid 674 / high 689; confirmation 294 / 259 / 236; diagnostic
  370 / 219 / 265. Dominant absent role (diagnostic): low 176 / mid 289 /
  high 389.
- Actual-FPTS parity vs Task 2 outcomes: 2,308 / 952 / 960 checked, 0
  mismatches, max abs diff 0.0. Retained `baseScores` vs `fast_score_lines` of
  reconstructed base lines: 2,308 / 952 / 960 checked, 0 mismatches.

## Fit (fit slice only)

`status = fitted`; OOF-selected `k`: `y_min` **160**, `y_fga` **40**, `y_ast`
**160**, `y_fta` **320**. Pooled effects (difference-in-differences vs
role-matched no-absence controls): minutes **+0.0880**, FGA/min **+0.0307**,
AST/min **−0.0176**, FTA/min **−0.1025**. Pooled control means: −0.1511,
−0.0776, −0.0851, −0.1444. Shrunk cell ranges: minutes +0.027..+0.137; FGA
−0.067..+0.204; AST −0.069..+0.039; FTA −0.146..−0.062 (`n_eff` 62.8–95.8).
OOF weighted-MSE tables in `fit.json`. **Raw-residual sensitivity** (`c=0`,
audit only) flips the signs: minutes −0.0703, FGA −0.0498, AST −0.0948,
FTA −0.2456 → the fitted signs depend on the 60-outcome/3-team control base.

## Evaluation summary and decision

- **Primary `diagnostic_repeat`** (854 adjusted cases / 295 outcomes / 3 weeks):
  raw FPTS CRPS 2.9888, minutes CRPS 3.7072, min median MAE 4.879, min mean
  signed +0.816, Brier 0.10712. `attempts`: FPTS CRPS **2.9669** (delta −0.0219;
  week 95% CI [−0.0304, +0.0154]; outcome CI [−0.0495, +0.0038]; R1 −0.0206)
  but FGA rate signed worsens −0.0708 → −0.0893 and attempts abs error
  2.579 → 2.597. `minutes`: FPTS CRPS 2.9986 (+0.0098), minutes CRPS 3.8255
  (+0.1183), median MAE 5.135 (+0.256, week CI [+0.090, +0.485]), mean signed
  −1.285 (overcorrection; raw already underprojected by +0.82 min).
  `assists`: FPTS CRPS 2.9887 (−0.0001), AST rate signed +0.0004 (effectively
  identity). `combined`: 2.9910 (+0.0022), minutes CRPS +0.1183.
  `combined_with_fta_secondary`: 2.9859 (−0.0028), inherits minutes
  overcorrection; FTA rate signed −0.2802 → −0.1914.
- **Intermediate `confirmation_late`** (789 adjusted / 278 outcomes / 2 weeks):
  raw FPTS CRPS 3.5638 / minutes CRPS 5.0753 / mean signed +1.091. `attempts`
  3.5591 (−0.0047; week [−0.0075, +0.0142]); `minutes` 3.5604 (−0.0033),
  minutes CRPS 5.0421 (−0.0332; week [−0.4078, +0.0230]), mean signed −0.956
  (overcorrection); `assists` 3.5634; `combined` 3.5685; secondary 3.5652. Same
  pattern as primary.
- **Subgroups** (diagnostic_repeat, exploratory): minutes harm concentrated in
  high-role recipients (+0.125 FPTS CRPS, week [+0.113, +0.234]; mean signed
  −3.15). Attempts FPTS CRPS improves for low/mid dominant absent role (−0.027
  week [−0.038, −0.003]; −0.052 week [−0.077, −0.024]) and single-absence
  cases (n=48: −0.047 week [−0.058, −0.039]) but not high dominant role
  (+0.002) and not for multiple absences (−0.020 week [−0.030, +0.015]).
- **Audits on every adjusted draw in both blocks (6 arms incl. raw)**:
  identity checks 978 / 636 with 0 mismatches; physical identity
  1,514,880 / 1,639,680 draws with 0 violations; exact rescoring 252,480 /
  273,280 draws per arm with 0 invalid lines and max abs diff 0.0; bounds: 0
  newly out-of-bounds (47 / 33 retained raw draws <0.5 are inherited bit-for-bit
  by `raw`/`attempts`/`assists`); share audit all ok; 0 cases reached caps.
  Minutes drift mean +2.05 / +2.10 (max |mean shift| 3.97 / 3.82; 756/789 and
  848/854 cases > 0.5).
- **Gates (`decision.json`)**: G1 sample passes for all arms; G6 audits pass.
  `attempts` passes G1/G2/G4/G5/G6 and **fails only G3** (week 95% upper +0.0154
  not < 0). `minutes`, `assists`, `combined`, `combined_with_fta_secondary`
  fail G2 (and G3/G5). **`anyArmRecommended=false`; no arm passes G1–G6; retain
  the unadjusted baseline.** The individual-forecast evidence does not justify
  a future prospective arm on this diagnostic.
- **Feasible-rotation budget ablation: deferred.** Retained Task 4 slices hold
  individual player-games only (960 cases per eval slice, 320 sampled outcomes;
  no complete team rosters, team-level coherent draws or team-minute budget).
  The retained Part II.5 rotation package covers 10 games / 20 team-games in
  Dec 2025 with 68 real modelled player-games on 4 team-games and is being
  regenerated concurrently by Part I Fix 5a; this task must not depend on
  `challenger_rotation` or edit Part II.5 paths. A self-contained
  `allocate_feasible_minutes` helper with synthetic tests is implemented
  (design-only, not applied). Revisit only if G1–G6 pass and a full-team
  coherent draw set exists.

## Task 5 E1 timing audit

- 10 games / 20 team-games / 338 modelled player-games on 2025-12-02,
  2025-12-03, 2025-12-09; E1 origin `targetDate-1T23:45Z` (after the 23:30Z
  report edition); 66 official zeros (raw out 65, doubtful 1).
- **All 66 official zeros are report-known at E1**: 66/66 `inReport=true`, raw
  status out/doubtful (outcome states: 59 unverified, 6 verified DNP, 1
  verified played).
- Episode-source cross-check: **64/66** are report-confirmed runs covering the
  target game with `firstMissedDate <= targetDate` at E1. Exceptions disclosed:
  (1) `1641725` (2025-12-02, out, verified played 11.72 min) appears only as a
  return-game/horizon of `abs|1641725|2025|2025-10-29|0022500134` — the played-
  participant safeguard correctly refuses a played conflict; (2) `1630169`
  (2025-12-03, out, unverified) has **no 2025 episode coverage** in the retained
  Task 2 source (only 2026 appearance rows) — missing evidence, never treated
  as zero/absence feature.
- **R1/R3/R7 rule**: 84 episode run-game pairs touch the Task 5 games; 17 start
  on the target game date. At E1 all 84 are known (incl. the 17); at R1/R3/R7
  all 17 target-date starts are excluded, plus later starts: known/late =
  67/17 (R1), 63/21 (R3), 53/31 (R7). `ruleCheck.ok=true`. Cohort counts at
  E1/R1/R3/R7: adjusted 246/244/241/233; controls 2/3/5/8; fallbacks
  90/91/92/97; absent instances 1,352/1,083/1,019/860; late reports excluded
  0/269/333/492 (start on target 0/269/269/269); multiple-absence cases
  302/281/250/202; return-to-lineup on target (audit) 239 at all origins;
  played/team-change exclusions 0.

## Open limitations / follow-ups

1. Missing raw data: no fresh outcomes, no full serving-path replay; all fresh-
   evidence claims stay open and data-blocked.
2. Inspected retrospective blocks; 2–3 ISO weeks → coarse week-block CIs; no
   fresh confirmation.
3. Fit controls are 147 cases / 60 outcomes from 3 teams; signs flip without
   the control offset; within-player/same-team controls over more teams and
   outcomes are needed before trusting effect magnitudes.
4. Multi-absence share mixes dominate (806/854 in diagnostic_repeat); single-
   absence evidence is limited (48 cases).
5. Report-confirmed Out/Doubtful episodes only; one Task 5 official zero lacks
   2025 episode coverage; team-change exclusions were 0 in these windows
   (fixture-tested only).
6. Assists are a box-derived `ast/min` proxy (not potential assists); FTA is a
   secondary rate only; conversion is preserved per draw and never fitted.
7. Played-only Task 4 slices (DNP/unverified excluded); DNP handling is
   fixture-tested, not evaluated here.
8. Feasible-rotation ablation deferred (reason above).
9. `run-metadata.json` `codeHashes` covers the diagnostic run inputs
   (module/tests/fixture/runner/predeclaration/probe); the downstream
   `evaluate_gates.py` and `finalize_artifacts.py` were added after the run and
   are covered by `hashes.json`.

## Artifact inventory

`predeclaration.json`, `predeclaration.md`, `fit-probe.json`, `fit_probe.py`,
`run_diagnostic.py`, `evaluate_gates.py`, `finalize_artifacts.py`, `fit.json`,
`cohort-summary.json`, `evaluation-confirmation_late.json`,
`evaluation-diagnostic_repeat.json`, `timing-audit.json`, `decision.json`,
`run-metadata.json`, `scorecard-tables.md`, `handoff.md`, `hashes.json`,
`SHA256SUMS`. Fixture: `model/fixtures/prospective-2027/absence/`
(`build_fixtures.py`, `cases.json`, `fit-example.json`, `apply-example.json`,
`manifest.json`, `README.md`, `SHA256SUMS`). `hashes.json` is the authoritative
artifact manifest (project-relative paths; inputs, code, fixtures, evidence,
report, predeclaration, `artifactDigest`; `verification.ok` after writing).
