# Part II Tasks 2 and 3 — shared coordinator brief

Owner: lead (coordinator). Read together with `plan/tasks.md` (Part II Tasks 2
and 3), `plan/workflow.md`, `plan/model-experiments.md`,
`implementation/prospective-2027/coordinator/contract.md` and your assignment.

## 1. Objective and evidence status

Complete Part II Tasks 2 and 3 as **experimental, evaluation-only modeling
improvements**:

- **Task 2**: measure signed median bias by player context, build the paired
  scorecard, and predeclare/test a pooled center adjustment only if bias recurs.
- **Task 3**: estimate opportunity redistribution after confirmed teammate
  absences and compare the same simulator with and without an adjustment.

**Baseline and source.** Git HEAD at dispatch is `c6a4104` (clean commit), but
the shared working tree currently also contains **unrelated concurrent Part I
Fix 5 work** (`model/online_role_eval.py`, `model/challenger_prior.py`,
`model/challenger_rotation.py`, `model/prospective_protocol.py`, their
fixtures/tests and `implementation/prospective-2027/part-1-fix-5/`). Do not
edit, revert, stage or commit any of those paths. This brief's authors own only
the paths listed in §7.

**Data availability (important).** The local raw-data workspace is not present
in this checkout: `model/subagent_work/data -> /home/aether/Documents/fantasy/data`
is a broken symlink, and there is no `data/player-projections.sqlite3`,
`data/eval/…` replay database, prior-pool pickle or Task 2
`predictions-merged.npz`. Therefore:

- No fresh prospective outcomes and no full serving-path replay can be
  generated here. All evidence produced in this round is a **bounded
  retrospective diagnostic** (`provenance.kind = "retrospective_diagnostic"`,
  `diagnostic = true`) and may not certify release, activation or a prospective
  protocol.
- Use the **retained, tracked artifacts** listed in §2 as the authoritative
  inputs. They were produced by earlier Part II runs and are immutable.
- Do not fabricate unseen data, do not substitute synthetic fixtures for the
  real diagnostic, and do not change serving defaults, the dashboard, the
  frozen H24 protocol or the main database.
- Every report must state this blocker explicitly, what was tested instead, and
  which fresh-data claim remains open.

## 2. Retained input manifest (SHA-256 of bytes read)

Primary cohort: the frozen `hmm_current` base draws and case manifests from
Part II.4's bounded diagnostics. `base.npz` holds aligned 320-draw `counts`
(16 ordered counts: `fgm,fga,fg3m,fg3a,ftm,fta,oreb,dreb,ast,stl,blk,tov,pf,tf,ff,pts`),
`lineMinutes`, `baseMinutes`, `baseScores` and `usable`; `baseScores` equals
`fast_score_lines` of the reconstructed lines exactly. These are the same
released `hmm_current` simulator-core draws used as the raw comparator in
Part II.4; label them `released_simulator_core` / `hmm_current` and disclose
that the full calibrated serving path (`quarter-role-closing-6`) is not
reconstructible without the missing database.

| Role | Path | SHA-256 |
| --- | --- | --- |
| Fit slice cases / base / profiles | `implementation/prospective-2027/part-2-task-4/fit/{cases.jsonl,base.npz,profiles.jsonl}` | `ca3f0da4…` / `7675e0a7…` / `c7916caa…` |
| Confirmation-late cases / base / profiles | `implementation/prospective-2027/part-2-task-4/confirmation_late/{cases.jsonl,base.npz,profiles.jsonl}` | `52b85702…` / `3b176fb0…` / `21f359b0…` |
| Diagnostic-repeat cases / base / profiles | `implementation/prospective-2027/part-2-task-4/diagnostic_repeat/{cases.jsonl,base.npz,profiles.jsonl}` | `e6a5fe65…` / `8a93eb18…` / `0adaf998…` |
| Task 2 cases | `implementation/evaluation-run-20261230/online-role-updates/case-manifest/cases.jsonl.gz` | `9017aaee…` |
| Task 2 outcomes | `implementation/evaluation-run-20261230/online-role-updates/case-manifest/outcomes.jsonl.gz` | `0aadce05…` |
| Task 2 absence episodes | `implementation/evaluation-run-20261230/online-role-updates/case-manifest/episodes.jsonl.gz` | `2b0e8688…` |
| Retained frozen `recent_workload` (Task 8 diagnostic store, `task2-retained-recent_workload`) | `implementation/prospective-2027/part-2-task-8/diagnostic-store/forecast-records.jsonl` | `3671addd…` |
| Retained `recent_workload` records (Part II.2 store) | `implementation/prospective-2027/part-2-task-2/store/forecast-records.jsonl` | `05b3d2eb…` |
| Task 5 rotation cohort metadata / cases | `implementation/prospective-2027/part-2-task-5/{case-meta.json,cases.jsonl}` | `29db6aae…` / `3aece063…` |
| Task 5 rotation predictions / outcomes | `implementation/prospective-2027/part-2-task-5/{predictions.npz,outcomes.jsonl}` | `9d6fa5b6…` / `7ec61be5…` |
| Scoring/evaluation helpers (stable functions only) | `model/{online_role_eval.py,challenger_dispersion.py,prospective_eval.py,scoring_line.py,model.py}` | recorded in evidence `hashes.json` |
| Task 4 report and retained evidence | `implementation/prospective-2027/part-2-task-4/`, `implementation/part-2-task-4-minutes-dispersion-20261230-210531.md` | — |

Full hashes are in `implementation/prospective-2027/coordinator/part-2-tasks-2-3-input-manifest.json`.

**Task 2 context join.** All 4,248 Task-4 cases match their Task 2 manifest
case by `legacyCaseId == caseId` (100%) and their outcome by
`targetDate|gameId|playerId` (100%); `actualMinutes` matches the outcome
`minutes` exactly and `fast_score_lines(boxScore)` matches `actualFpts`
exactly. Use the Task 2 case record for context labels:
`roleChange`, `roleDirection` (`expansion`/`contraction`/missing),
`roleTriggerTypes`, `stableRole`, `earlyBucket`, `debut`, `injuryReturn`,
`returnHorizon`, `priorVerifiedAppearances`, `teammateAbsenceOpening`,
`hotShootingTrigger`, `overtimeTrigger`, `oneGameSpike`. Use Task 2 outcomes
for prior-game histories (verified played, positive minutes) and box counts
(`fga`, `fta`, `ast`, `minutes`).

**Task 3 absence join.** Use Task 2 `episodes.jsonl.gz` (report-confirmed
Out/Doubtful absence runs built from publication-timed archived reports) as the
confirmed-absence source. Absence of teammate `t` for target game `G` and
origin day `O = origin[:10]` is **origin-known** when the run covers `G` and
`firstMissedDate <= O` (a missed game on or before the origin day was reported
before that game; any report for the target game itself is published
`targetDate-1 23:30Z`, after the R1/R3/R7 `12:00Z` origins). Runs starting on or
after the target game date are **late reports** for these origins and must not
be applied. `episodes.jsonl.gz` covers 2025-10-21..2026-12-28. Use team
membership at the target game (Task 2 outcomes team for participants plus the
episode team for absent non-participants), dedupe absent teammate IDs and
exclude the recipient themself.

**Task 5 timing cross-check cohort.** 10 verified games / 20 team-games /
338 modelled player-games on 2025-12-02, 2025-12-03 and 2025-12-09, at
`E1 = targetDate-1T23:45Z` after the 23:30Z report edition; 66 official zeros
(65 `out`, 1 `doubtful`), 42 verified DNP, 79 unverified, 259 joined Task 2
outcomes (217 verified played). Use it for the late-report/return-to-lineup
and report-timing audit; do not treat its `unverified` rows as zeros.

## 3. Shared evaluation contract for this round

- **League/scoring:** league `1411448359499075584`, scoring revision
  `37f110a6426b573b`, weights `online_role_eval.PRIMARY_WEIGHTS`
  (reproduced in the module under test); strict thresholds
  `(10.6, 16.5, 19.95, 22.35)`.
- **Draws:** 320 aligned draw IDs `0..319`; paired arms use the same case seed
  and draw index. Never mix arms from different case sets without a matched
  subset label.
- **Case identity:** `caseKey = season|gameId|playerId|scoringRevision|slotName@origin`;
  `legacyCaseId = origin|targetDate|playerId|gameId`; `outcomeId =
  targetDate|gameId|playerId`; `playerGameKey = season|gameId|playerId`.
- **Repeated origins:** each outcome has up to three lead origins
  (`R1/R3/R7`, offsets 1/3/7 days at 12:00Z). Preserve all leads for an
  outcome together; per-case weight = `1/n_leads` (1/3 when all three are
  present) so each distinct outcome has total weight 1. Report **cases,
  distinct outcomes, weight sum, ISO weeks**; never let repeated origins
  inflate the effective sample. ISO week = `targetDate.isocalendar()` label
  `YYYY-Www` (e.g. `2026-W12`).
- **Uncertainty:** paired uncertainty by ISO week: block bootstrap over ISO
  weeks (or outcome-cluster within weeks), 2,000 replicates, seed `20261220`;
  report point delta and 95% interval plus cases/outcomes/weeks. Also report
  lead-only (`R1` only) sensitivity when repeated origins matter.
- **Chronology (both tasks):**
  - `fit` slice: targets 2026-03-20..2026-03-29, 2,328 cases / 776 outcomes,
    2,308 usable base cases, ISO weeks 2026-W12..W13 — fit/development.
  - `confirmation_late` slice: targets 2026-04-05..2026-04-12 in the retained
    Task 4 cases (the Task 4 report/plan label "late" extends through
    2026-04-15, but the retained `cases.jsonl` spans 04-05..04-12; the Task 2
    report uses the actual max date), 960 cases /
    320 outcomes, 952 usable, weeks 2026-W14..W15 — intermediate
    validation/diagnostic.
  - `diagnostic_repeat` slice: targets 2026-12-16..2026-12-28, 960 cases /
    320 outcomes, 960 usable, weeks 2026-W51..W53, new season — later
    evaluation/diagnostic block.
  - All three slices were already inspected by Part II.4 and are labelled
    `retrospective_diagnostic`; no fresh-outcome claim is possible. Predeclare
    the fit/evaluation split, candidate form, shrinkage and decision gates in
    a timestamped `predeclaration.json` (plus a short `predeclaration.md` if
    useful) **before** running the evaluation block, and record its SHA-256.
- **Identity/fallback checks:** adjusted arm must equal raw bit-for-bit when no
  adjustment applies or when the fitted effect is zero; respect bounds
  (`[0.5, 58.0]` minutes unless a documented OT-aware bound is predeclared),
  physical box identities, coherent integer lines and exact league rescoring
  (`model.scoring_line` / `model.score` parity).
- **Decision framing:** `activationAllowed=false` for every arm. A candidate
  advances only if the predeclared fresh-evidence gates pass; with no fresh
  evidence, the result is at most a diagnostic recommendation/control for a
  future protocol. Report failure/insufficient-evidence cases explicitly.

## 4. Task 2 — signed median bias by player context (owner: Task 2 agent)

**Required measurement.**
- Paired scorecard with per-case signed errors `actual − forecast P50` and
  `actual − forecast mean` for FPTS and minutes. Arms:
  1. `released_simulator_core` = retained `hmm_current` base draws
     (`baseScores`/`baseMinutes` P50 and mean), usable cases only; label the
     full serving-path limitation.
  2. `season_to_date_median` = per-player median of verified played games in
     the current season strictly before the origin day (`targetDate < origin[:10]`),
     FPTS computed from the Task 2 box score under primary weights and minutes
     from `minutes`. Predeclare the no-current-season fallback (recommended:
     prior-season played median through origin, flag `fallback`; then
     `unavailable` if no prior NBA played game). Report full-cohort
     availability and fallback counts separately.
  3. `recent_workload` = retained frozen Task 2 arm records from the Task 8
     store (`task2-retained-recent_workload`), with the Part II.2 store as a
     secondary parity check, matched on `caseKey`; P50/mean from its 320 draws.
     Only ~227 of the 4,248 retained cases have a matched retained
     `recent_workload` case (`fit` 63, `confirmation_late` 40,
     `diagnostic_repeat` 124); report the three-arm matched subset honestly
     and the unmatched availability separately.
- Report per arm and contrast: weighted signed median error (mean of
  `actual − P50`), median signed error, mean signed error, median MAE,
  fraction above P50, sample counts (cases/outcomes/weeks), and paired ISO-week
  uncertainty. Slice by:
  - stable role (`stableRole` true) vs role change (`roleChange` true);
  - first few NBA appearances (`priorVerifiedAppearances <= 10`, plus debut /
    zero-history and `<= 5` sensitivity);
  - injury return (`injuryReturn` true; h0 vs later horizons if reported);
  - expansion vs contraction (`roleDirection` == `expansion`/`contraction`);
  - also lead bin, role uncertainty/history strata, and controls
    (`hotShootingTrigger`, `overtimeTrigger`, `oneGameSpike`,
    `teammateAbsenceOpening`, `debut`).
- Audits to report: repeated origins (cases vs distinct outcomes; R1-only
  sensitivity), DNP and zero-history debut handling (no zero-filled outcomes;
  availability counts), hot shooting, overtime, provisional stat rows from the
  full Task 2 manifest (audit-only summary from `scorecard/case-labels` or
  `case-manifest`), and a traceable **Jamal Murray** example (his player ID in
  `model/nba-player-names.json`; show dates, prior-game sample sizes, P50s,
  actuals and signed errors for the arms present).
- **Conditional center adjustment.** Only if signed bias recurs across the
  earlier blocks (predeclare the recurrence/magnitude rule; e.g. same sign in
  fit and confirmation_late ISO week blocks and non-trivial pooled magnitude),
  predeclare a **shrinkage-weighted change to the minutes center and per-minute
  opportunity rate** at a **verified role shift** (`roleChange` true with known
  `roleDirection`), holding shooting conversion on its existing slower update.
  Define opportunity as `fga + 0.44*fta + ast` for Task 2. Fit on the fit slice
  (and optionally tune only within fit/confirmation_late), then evaluate the
  adjustment alone against raw on the later `diagnostic_repeat` block (and
  report confirmation_late as intermediate), independently of Task 1's
  dispersion transform (do not use or apply `hmm_dispersion`/`task2_dispersion_1p5`).
  Report where evidence is too sparse or inconsistent to justify an
  adjustment; if not justified, say so and do not force an arm. If implemented,
  compare raw vs adjusted (and any pooled control) on the same cases/seeds:
  signed median/mean error, MAE, fraction above P50, FPTS CRPS, 50%/80%
  coverage and width, strict-threshold Brier, median drift, bounds/identity
  audits, and paired ISO-week uncertainty.
- **Model improvement deliverable:** `model/challenger_bias.py` (evaluation-only,
  never changes serving defaults), synthetic fixtures, focused tests
  (`tests/test_challenger_bias.py`, symlink `model/test_challenger_bias.py`),
  a reproducible diagnostic runner and evidence under the **new**
  `implementation/prospective-2027/part-2-task-2-bias/` (the existing
  `part-2-task-2/` directory is retained evidence from the prior Part II.2
  robust-workload batch and must not be modified), and report
  `implementation/part-2-task-2-signed-median-bias-<UTC>.md`.

## 5. Task 3 — opportunity redistribution after confirmed teammate absences (owner: Task 3 agent)

**Required model.**
- `model/challenger_absence.py` (evaluation-only): given a recipient
  player-game, its 320 retained base lines/minutes/profile, and the
  origin-known confirmed-absent teammate set (roles known), estimate and apply
  recipient changes in:
  1. minutes,
  2. per-minute shot attempts (`fga`; optionally also report `fta` rate),
  3. per-minute assist opportunities (box-derived proxy `ast/min`; actual
     potential assists are not available in retained evidence — label clearly),
  separately and as a combined arm. Keep shooting conversion on the existing
  slower update: do not fit/update conversion; preserve each draw's conversion
  when scaling attempts/makes.
- **Role definitions (predeclare):** absent teammate role from prior verified
  played games before origin (e.g. trailing 10-game mean minutes: `<20` low,
  `20–28` mid, `>=28` high; require a minimum prior sample, else role unknown).
  Recipient role from the recipient's baseline P50 minutes or trailing minutes
  with the same bins. Partially pool cell effects by (recipient role, absent
  teammate role), shrink toward the pooled effect with a predeclared shrinkage
  grid/constant, handle multiple absences without double-counting (dedupe
  player IDs, exclude recipient, each absent teammate contributes once, cap
  extreme combined adjustments or use a documented share-weighted rule), and
  fall back to the **unadjusted** baseline when absence/role evidence is
  missing or the cell/pooled sample is below the predeclared minimum.
- **Cohort / fit / evaluation:** build the absence cohort from the three
  retained Task-4 slices using the origin-known rule in §2. Fit on `fit`;
  evaluate on `confirmation_late` and primarily `diagnostic_repeat` (same
  cases/seeds for raw and adjusted arms). No-absence cases are an identity
  control: the adjusted arm must equal raw for them. Include return-to-lineup
  (prior absence run ended before target; must not be treated as absent),
  multiple absences, trade/team change, missing roster/status evidence and
  missing role evidence as both fixture tests and diagnostic counts.
- **Audit/decision metrics:** signed and absolute error in minutes, attempts
  and assists (relative to baseline expected rates / actual outcomes), FPTS
  CRPS, minutes CRPS/median MAE, 50%/80% coverage and width, strict-threshold
  Brier, over all eligible absence cases and subgroups (absent role, recipient
  role, single vs multiple absences, lead bin, no-absence control). Paired
  uncertainty by ISO week (2,000 replicates, seed 20261220). Check that
  overlapping adjustments do not double-count the same minutes/opportunities
  and that coherent lines rescore exactly.
- **Timing audit:** use the Task 5 E1 cohort to verify all 66 official zeros
  are report-known at E1, and verify the R1/R3/R7 rule excludes reports that
  start on the target game date; report late-report, return-to-lineup,
  multiple-absence and missing-evidence counts. Do not call `challenger_rotation`
  in a way that depends on the concurrent Fix 5 edits; if a feasible-rotation
  budget ablation cannot be run on retained full-team coherent draws, implement
  the helper/fixture tests if useful and report it as deferred with the exact
  reason (partial team coverage in the retained slices).
- **Decision framing:** `activationAllowed=false`; report whether the
  individual-forecast evidence is strong/consistent enough to justify a
  separate rotation-budget ablation or a future prospective arm. Sparse or
  inconsistent effects must fall back to the unadjusted baseline and be
  reported as such.
- **Deliverables:** module, synthetic fixtures under
  `model/fixtures/prospective-2027/absence/`, focused tests
  (`tests/test_challenger_absence.py`, symlink `model/test_challenger_absence.py`),
  reproducible runner/evidence under the **new**
  `implementation/prospective-2027/part-2-task-3-absence/` (the existing
  `part-2-task-3/` directory is retained evidence from the prior Part II.3
  duration-transitions batch and must not be modified), report
  `implementation/part-2-task-3-absence-redistribution-<UTC>.md`.

## 6. Verification requirements

- Run from project root with
  `PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python`;
  the pinned venv has Python 3.14.10, NumPy 2.5.5, SciPy 1.18.1,
  scikit-learn 1.10.0, PyArrow 26.0.1.
- Tests: `python -m unittest model.test_challenger_bias` /
  `model.test_challenger_absence`; add the symlink under `model/`.
  Include behavior tests for normal path, missing/partial inputs, boundary
  cases, fallback, identity, exact rescoring, deterministic replay and
  fixture round-trip where relevant.
- Run `model.fixture_integrity verify` after adding fixtures; if you add a
  fixture manifest/SHA256SUMS, follow existing fixture conventions and verify
  it. Do not break existing tests; run the affected existing challenger suites
  if you touch shared helpers.
- Record in `evidence_dir/hashes.json`: baseline commit, module/test/fixture
  hashes, input artifact hashes, report hash (fill report hash last), and
  predeclaration hash; verify bytes after writing.
- No git commit/push by agents. The lead integrates, updates root docs
  (`plan/tasks.md`, `plan/next-model-improvements-legacy.md`,
  `implementation/README.md`, `tests/README.md`, merge report) and commits.

## 7. Write scopes (disjoint; lead owns root docs)

| Owner | Paths |
| --- | --- |
| Task 2 agent | `model/challenger_bias.py`; `tests/test_challenger_bias.py`; `model/test_challenger_bias.py`; `model/fixtures/prospective-2027/bias/**`; `implementation/prospective-2027/part-2-task-2-bias/**`; `implementation/part-2-task-2-signed-median-bias-<UTC>.md` |
| Task 3 agent | `model/challenger_absence.py`; `tests/test_challenger_absence.py`; `model/test_challenger_absence.py`; `model/fixtures/prospective-2027/absence/**`; `implementation/prospective-2027/part-2-task-3-absence/**`; `implementation/part-2-task-3-absence-redistribution-<UTC>.md` |
| Lead only | `plan/tasks.md`, `plan/next-model-improvements-legacy.md`, `plan/runbook.md`, `plan/plan.md`, `plan/model-experiments.md`, `implementation/README.md`, `tests/README.md`, `implementation/merge-*.md`, `implementation/prospective-2027/coordinator/**` |

Do not edit rows/files owned by the concurrent Fix 5 work listed in §1. If you
find a defect in shared material, record it in your handoff and message the
lead; do not fix it in someone else's scope.
