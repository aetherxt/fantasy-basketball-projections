# Part II Task 3 — opportunity redistribution after confirmed teammate absences

- **Assignment:** Part II Task 3 (`plan/tasks.md` §Part II.3), shared task board
  `task-2`; owner `ii3-absence`.
- **Status:** implementation, synthetic fixture, focused tests, bounded
  retrospective diagnostic and timing audit complete. **Descriptor/diagnostic
  only — no release, no activation, no serving-default, dashboard, protocol or
  main-database change.** Every arm is `retrospective_diagnostic` with
  `activationAllowed=false`. **Decision: no arm passes the predeclared gates;
  retain the unadjusted baseline; the individual-forecast evidence does not
  justify a separate feasible-rotation budget ablation or a future prospective
  arm.**
- **Baseline commit:** `c6a4104f6aae1accc4d4d7bdbb517d0a66dafe6f` (working tree
  also contained unrelated concurrent Part I Fix 5 edits; none were edited,
  reverted, staged, committed or used).
- **Evidence directory:** `implementation/prospective-2027/part-2-task-3-absence/`
  (the pre-existing `implementation/prospective-2027/part-2-task-3/` tree holds
  the prior Part II.3 duration-transitions evidence and was not modified).
- **Predeclaration:** [predeclaration.json](prospective-2027/part-2-task-3-absence/predeclaration.json),
  SHA-256 `47a5e9d378ff863aac5acd72b724f14110b38660163a32550359073c763ce1e4`,
  created `2027-01-01T15:46:45Z` (short form: [predeclaration.md](prospective-2027/part-2-task-3-absence/predeclaration.md)).
  It was frozen after a fit-slice-only probe ([fit-probe.json](prospective-2027/part-2-task-3-absence/fit-probe.json))
  and before any `confirmation_late` / `diagnostic_repeat` outcome, draw,
  residual or metric was opened for this task.
- **Evidence tables:** [scorecard-tables.md](prospective-2027/part-2-task-3-absence/scorecard-tables.md);
  full JSON: [fit.json](prospective-2027/part-2-task-3-absence/fit.json),
  [cohort-summary.json](prospective-2027/part-2-task-3-absence/cohort-summary.json),
  [evaluation-diagnostic_repeat.json](prospective-2027/part-2-task-3-absence/evaluation-diagnostic_repeat.json),
  [evaluation-confirmation_late.json](prospective-2027/part-2-task-3-absence/evaluation-confirmation_late.json),
  [timing-audit.json](prospective-2027/part-2-task-3-absence/timing-audit.json),
  [decision.json](prospective-2027/part-2-task-3-absence/decision.json),
  [run-metadata.json](prospective-2027/part-2-task-3-absence/run-metadata.json),
  [hashes.json](prospective-2027/part-2-task-3-absence/hashes.json).
- **Handoff:** [handoff.md](prospective-2027/part-2-task-3-absence/handoff.md).

## 1. Data availability, what was actually tested, and the open claim

The local raw-data workspace is **absent** in this checkout:
`model/subagent_work/data -> /home/aether/Documents/fantasy/data` is a broken
symlink and there is no `data/player-projections.sqlite3`, `data/eval/…` replay
database, prior-pool pickle or Task 2 `predictions-merged.npz`. Consequently:

- No fresh prospective outcomes and **no full serving-path replay** could be
  generated. The full calibrated serving path (`quarter-role-closing-6`) is not
  reconstructible here and is not claimed.
- What was tested instead is a **bounded retrospective diagnostic** on the
  retained, tracked, immutable artifacts: Task 4 `hmm_current` base draws,
  cases and profiles for `fit`, `confirmation_late` and `diagnostic_repeat`
  (labelled `released_simulator_core` / `hmm_current`), joined to the Task 2
  outcomes and publication-timed absence episodes, plus the Task 5 E1 cohort
  for the timing audit.
- All three slices were already inspected by Part II.4, so every result is
  diagnostic. **The fresh-outcome prospective comparison, serving-path
  equivalence and any release/activation claim remain open and blocked on the
  missing raw data and a frozen prospective protocol.**

Inputs were pinned by exact SHA-256 from
`implementation/prospective-2027/coordinator/part-2-tasks-2-3-input-manifest.json`;
the runner verifies every Task 4 / Task 2 / Task 5 input hash before and after
the run (`run-metadata.json` → `inputHashesBefore` / `inputHashesAfter` /
`inputHashesStable`; `hashes.json` → `inputs`). Both checks matched the pinned
bytes; no frozen-copy fallback was needed. The exact bytes used are the
project-relative files listed in `hashes.json` (Task 4 `fit`/`confirmation_late`/
`diagnostic_repeat` cases/base/profiles; Task 2 `cases.jsonl.gz`,
`outcomes.jsonl.gz`, `episodes.jsonl.gz`; Task 5 `case-meta.json`, `cases.jsonl`,
`predictions.npz`, `outcomes.jsonl`).

## 2. What was implemented

### 2.1 `model/challenger_absence.py` (evaluation-only; never changes serving defaults)

`MODEL_VERSION = challenger-absence-1`; uses only stable helpers
(`online_role_eval.fast_score_lines` / `PRIMARY_WEIGHTS` / `THRESHOLDS` /
bootstrap constants, `challenger_dispersion.full_metrics_for_draws` /
`verify_rescoring`, `model.scoring_line.score_scoring_line`). It never calls
`build_pooled_profile`, `build_recent_profile`, `run_hmm_common` or
`challenger_rotation`, and does not import `challenger_rotation`.

- **Origin-known absence selection.** `index_from_records` /
  `load_manifest_index` / `select_case_absence`: a teammate is confirmed absent
  for target game `G` and origin day `O = origin[:10]` when a Task 2
  `absenceEpisode` covers `G` (`G in runGameIds`), has the recipient's team,
  `playerId != recipient`, and `firstMissedDate <= cutoff` (cutoff = origin UTC
  date for noon-UTC R1/R3/R7 origins; an E1 origin at `targetDate-1T23:45Z`
  follows the 23:30Z report edition so the timing audit passes
  `report_cutoff_day=targetDate`). Teammate ids are deduped, the recipient is
  excluded, and runs are not treated as absent if the target outcome is a
  verified-played participant (return-to-lineup/played conflict) or belongs to
  another team (trade/team-change mismatch). A target date outside the episode
  coverage window (`2025-10-21..2026-12-28`) is missing absence evidence →
  fallback unadjusted.
- **Roles.** Absent teammate role = trailing-10 verified played
  positive-minute games strictly before `O` (minimum 5 games, else unknown);
  recipient role = bin of the case `baseMedian` (P50 of retained base draws;
  fallback trailing-10 mean minutes; else unknown). Bins: `<20` low,
  `20–<28` mid, `>=28` high.
- **Shares and partial pooling.** Share weight per absent teammate = prior
  trailing-10 mean minutes; weights over known-role absences sum to 1. Unknown-
  role absent teammates contribute no weight (partial role evidence is counted
  and still adjusted on known shares; no known roles → unadjusted fallback).
  `fit_absence_model` fits on the `fit` slice only: role-matched no-absence
  controls give the generic bias `c_r` (shrunk toward the pooled control with
  `K_C=20`); excess `z = y − c_r`; raw cells are share-weighted least squares
  per recipient role over absent-role shares (`n_eff < 5` → pooled); shrinkage
  `(n_eff·raw + k·pooled)/(n_eff + k)` over `k ∈ {0,5,10,20,40,80,160,320}`,
  selected per outcome by out-of-fold weighted MSE with chronological folds
  (`captureDate <= 2026-03-24` vs later). `combined_log_effect` is a
  share-weighted average — each absent teammate contributes once, no additive
  stacking.
- **Coherent application.** `arm_effect` → multipliers `M` (minutes), `A` (FGA
  per-minute rate), `S` (box-derived AST per-minute proxy), secondary `F` (FTA
  per-minute rate), capped at minutes `[0.7,1.5]`, FGA `[0.7,1.5]`, AST
  `[0.65,1.6]`, FTA `[0.7,1.5]`. `transform_case_draws` /
  `apply_absence_adjustment`: if the arm's active multipliers are all 1.0 the
  retained base lines/minutes/scores are returned **bit-for-bit**; otherwise
  minutes are `clip(m*M, 0.5, 58.0)`, per-minute counts scale with `r_m=m'/m`,
  shooting attempts scale with `r_m*A`, each draw's realized conversion
  (`p2=(fgm−fg3m)/(fga−fg3a)`, `p3=fg3m/fg3a`, `pft=ftm/fta`) is preserved,
  makes are `round(attempts·p)` clipped to attempts, assists scale with
  `r_m*S`, FTA with `r_m*F`, other counts with `r_m`, and `pts` is rebuilt from
  made shots. Lines are coherent integer 16-count box scores; scores are
  `fast_score_lines` with exact `scoring_line` / `model.score` parity audits.
  No conversion parameter is fitted or updated. Realized per-draw conversion
  is preserved only up to integer rounding (`round(attempts·p)` clipped to
  attempts): low-attempt draws and attempts-weighted cohort conversion can
  drift slightly, and no conversion-drift audit field is included in the
  evaluation audits (fixture tests check exact preservation where
  `attempts·p` is representable).
- **Metrics/uncertainty.** `case_metrics` (Task 4/II.4 conventions for FPTS
  CRPS, minutes CRPS/median MAE, 50%/80% coverage and width, strict-threshold
  Brier, tails, plus signed/absolute minutes/attempts/assists/FTA count and
  per-minute-rate errors), `aggregate_case_metrics`, `paired_contrast`,
  `paired_cluster_bootstrap` / `paired_week_bootstrap` /
  `paired_outcome_bootstrap` (ISO-week block bootstrap primary, outcome-cluster
  secondary, 2,000 replicates, seed `20261220`).
- **Audits.** `audit_physical_identities`, `audit_minutes_bounds` (separates
  adjustment-introduced out-of-bounds minutes from base draws inherited
  bit-for-bit by non-minutes arms), `audit_exact_rescoring`,
  `audit_share_vector`, `baseline_expectations`, `case_residuals`.
- **Deferred rotation design helper.** `allocate_feasible_minutes` is a
  self-contained common-scale team-minute budget projection with player caps,
  floors and a residual bucket; it does not import `challenger_rotation` and is
  **not** applied to the retained individual-player slices. It is exercised by
  fixture-style tests only (see §7).
- **Fixture loader.** `load_absence_fixture` verifies `SHA256SUMS`.

### 2.2 Fixture, tests, runner and evidence scripts

- `model/fixtures/prospective-2027/absence/`: `build_fixtures.py`,
  `cases.json` (16 selection scenarios), `fit-example.json` (157 synthetic fit
  records + expected fit), `apply-example.json` (base/identity/caps/conversion
  golden), `manifest.json`, `README.md`, `SHA256SUMS`. Fixture manifest SHA-256
  `45543f087fd1591b2ba79b1c0d5aece3f9d4fb1c96effe56afaa2d8bf3013977`.
- `tests/test_challenger_absence.py` + symlink
  `model/test_challenger_absence.py -> ../tests/test_challenger_absence.py`:
  **50 tests** covering selection/dedupe/late reports/return-to-lineup/trade/
  played conflict/missing coverage/role fallbacks, share-weighted partial
  pooling and shrinkage, OOF selection and insufficient-sample fallback,
  per-arm transforms, conversion preservation, coherent integer lines and exact
  rescoring, identity paths, caps/bounds, metrics/bootstrap, feasible-budget
  helper, fixture checksum tamper detection, and a selection → residual → fit →
  adjustment end-to-end chain.
- `implementation/prospective-2027/part-2-task-3-absence/run_diagnostic.py`:
  reproducible evidence runner (`--check` recomputes and compares saved
  evidence without writing; `--skip-exact-rescoring` for debug only).
- `evaluate_gates.py`: applies the predeclared G1–G6 gates to saved evidence
  and writes `decision.json`.
- `finalize_artifacts.py`: writes `hashes.json` (report hash last) and verifies
  bytes after writing.
- `fit_probe.py` / `fit-probe.json`: fit-slice-only cohort probe generated
  before the predeclaration.

## 3. Fit (fit slice only: targets 2026-03-20..29, ISO 2026-W12..W13)

Fit cohort: 2,308 usable cases / 772 distinct outcomes = **2,109 adjusted**
(725 outcomes, weight 703.0) + **147 no-absence controls** (60 outcomes, weight
49.0) + **52 fallback no-known-role** (42 outcomes). 13 outcomes appear as a
control under one lead and as adjusted under another because origin-known
absence sets change with the origin day; per-case weight 1/n_leads keeps each
outcome's total weight at 1. Controls are concentrated in only 3 teams
(60 outcomes) — a disclosed limitation.

| Outcome | selected k | pooled effect | control pooled | raw cells | shrunk cells |
| --- | ---: | ---: | ---: | --- | --- |
| `y_min` (minutes) | 160 | +0.0880 | −0.1511 | −0.121..+0.241 | +0.027..+0.137 |
| `y_fga` (FGA/min rate) | 40 | +0.0307 | −0.0776 | −0.111..+0.276 | −0.067..+0.204 |
| `y_ast` (box AST/min proxy) | 160 | −0.0176 | −0.0851 | −0.168..+0.166 | −0.069..+0.039 |
| `y_fta` (secondary) | 320 | −0.1025 | −0.1444 | −0.292..+0.113 | −0.146..−0.062 |

Control means by recipient role (`y_min`): low −0.220, mid −0.139, high −0.110.
OOF weighted-MSE tables and effective cell counts (`n_eff` 62.8–95.8) are in
`fit.json`. The selected k is large for minutes/assists (160) and maximal for
FTA (320): cells are noisy relative to the pooled effect.

**Generic-bias sensitivity (audit only).** With the no-absence control offset
removed (`c=0`), the pooled raw residuals flip sign: minutes **−0.0703**, FGA
rate **−0.0498**, AST rate **−0.0948**, FTA rate **−0.2456** (OOF k 80/80/320/320).
The fitted signs therefore depend entirely on the role-matched control
correction; the 60-outcome, 3-team control base is the fragile part of the fit,
and this foreshadows the evaluation results.

## 4. Cohorts

Case-episode audit counts are per recipient case (an episode may be counted
once per lead/case evaluated against it). `returnToLineupTeammates` counts every
played participant who has any prior report-confirmed run that returned on or
before the target; `returnToLineupOnTargetTeammates` narrows this to
`returnGameId == target` or `returnDate == targetDate`; both — like
`priorAbsenceEndedBeforeTargetTeammates` and `returnToLineupRecipient` — are
**audit-only counts, never adjustment features**.

| Slice | Cases | Adjusted | Controls | Fallbacks | Adjusted outcomes | Weeks |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `fit` | 2,308 | 2,109 | 147 | 52 | 725 | 2026-W12..W13 |
| `confirmation_late` | 952 | 789 | 136 | 27 | 278 | 2026-W14..W15 |
| `diagnostic_repeat` | 960 | 854 | 101 | 5 | 295 | 2026-W51..W53 |

- `playedParticipantExcluded` = **0** in every slice and team-change exclusions
  = 0; no episode was dropped by the postgame played/team safeguards in these
  windows. The synthetic fixture exercises both rules; the diagnostic count
  shows the evaluation cohort was not filtered on target outcomes.
- Fallbacks in all Task 4 slices are `fallback_no_known_absent_role` (all
  present absent teammates had <5 prior verified games).
- Late reports excluded (firstMissedDate > origin day): fit 3,043;
  confirmation 1,327; diagnostic 1,196 case-episode instances. Runs starting on
  the target date: fit 1,973; confirmation 837; diagnostic 772 instances — all
  late at R1/R3/R7.
- Recipient role (adjusted): fit low 746 / mid 674 / high 689; confirmation
  294 / 259 / 236; diagnostic 370 / 219 / 265. Dominant absent role (diagnostic):
  low 176 / mid 289 / high 389. Absence count (diagnostic): **multiple 806 /
  single 48** (fit 1,813 / 296); multi-absence share mixes dominate, so the
  single-absence subgroup is small.
- Partial role evidence (some absent teammate with unknown role, still adjusted
  on known shares): fit 872, confirmation 187, diagnostic 351. An outcome can
  belong to both control and adjusted groups across leads (overlap: fit 13,
  confirmation 21, diagnostic 19).
- Task 4 cohorts are played-only; DNP and unverified outcomes are absent from
  these slices (as in Part II.4), so metrics describe played outcomes only.

## 5. Evaluation results

Arms: `raw`, `minutes`, `attempts` (FGA rate), `assists` (AST rate proxy),
`combined` (minutes + FGA + AST), and secondary `combined_with_fta_secondary`
(combined + FTA rate). All contrasts are paired on the same adjusted cases and
draw indices; arm − raw, weighted by 1/n_leads.

### 5.1 Primary block `diagnostic_repeat` (854 adjusted cases / 295 outcomes / 3 ISO weeks)

| Arm | FPTS CRPS | Min CRPS | Min medMAE | Min mean signed | FGA rate signed | AST rate signed | Brier | FPTS c80 | Min c80 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw` | 2.9888 | 3.7072 | 4.879 | +0.816 | −0.0708 | −0.1884 | 0.10712 | 0.7307 | 0.5796 |
| `minutes` | 2.9986 | 3.8255 | 5.135 | −1.285 | −0.0393 | −0.1260 | 0.10714 | 0.7717 | 0.5843 |
| `attempts` | **2.9669** | 3.7072 | 4.879 | +0.816 | −0.0893 | −0.1884 | 0.10626 | 0.7389 | 0.5796 |
| `assists` | 2.9887 | 3.7072 | 4.879 | +0.816 | −0.0708 | −0.1881 | 0.10712 | 0.7307 | 0.5796 |
| `combined` | 2.9910 | 3.8255 | 5.135 | −1.285 | −0.0603 | −0.1187 | 0.10680 | 0.7646 | 0.5843 |
| `combined_with_fta_secondary` | 2.9859 | 3.8255 | 5.135 | −1.285 | −0.0603 | −0.1187 | 0.10657 | 0.7623 | 0.5843 |

Key paired contrasts (arm − raw; ISO-week 95% CI | outcome-cluster 95% CI | R1-only delta):

| Arm | Metric | delta | week 95% CI | outcome 95% CI | R1-only |
| --- | --- | ---: | --- | --- | ---: |
| `minutes` | FPTS CRPS | +0.0098 | [−0.0061, +0.0685] | [−0.0519, +0.0717] | +0.0103 |
| `minutes` | minutes CRPS | +0.1183 | [−0.0304, +0.3148] | [−0.0410, +0.2864] | +0.1150 |
| `minutes` | minutes median MAE | +0.2561 | [+0.0901, +0.4853] | [+0.0330, +0.4835] | +0.2585 |
| `minutes` | minutes mean signed | −2.1009 | [−2.1512, −1.9040] | [−2.2005, −2.0009] | −2.0865 |
| `minutes` | FGA rate signed | +0.0315 | [+0.0296, +0.0430] | [+0.0284, +0.0347] | +0.0332 |
| `minutes` | AST rate signed | +0.0624 | [+0.0612, +0.0637] | [+0.0588, +0.0660] | +0.0621 |
| `minutes` | FPTS cov80 | +0.0410 | [+0.0256, +0.0600] | [+0.0236, +0.0589] | +0.0272 |
| `attempts` | FPTS CRPS | **−0.0219** | [−0.0304, +0.0154] | [−0.0495, +0.0038] | −0.0206 |
| `attempts` | FGA rate signed | −0.0185 | [−0.0192, −0.0119] | [−0.0240, −0.0126] | −0.0182 |
| `attempts` | Brier | −0.0009 | [−0.0011, +0.0009] | [−0.0021, +0.0003] | −0.0008 |
| `attempts` | FPTS cov80 | +0.0082 | [+0.0000, +0.0114] | [+0.0012, +0.0175] | +0.0034 |
| `assists` | FPTS CRPS | −0.0001 | [−0.0004, +0.0001] | [−0.0003, +0.0002] | −0.0001 |
| `assists` | AST rate signed | +0.0004 | [+0.0003, +0.0004] | [+0.0002, +0.0006] | +0.0004 |
| `combined` | FPTS CRPS | +0.0022 | [−0.0307, +0.1106] | [−0.0715, +0.0785] | +0.0021 |
| `combined` | minutes CRPS | +0.1183 | [−0.0304, +0.3148] | [−0.0410, +0.2864] | +0.1150 |
| `combined` | FPTS cov80 | +0.0340 | [+0.0256, +0.0371] | [+0.0164, +0.0527] | +0.0272 |
| `combined_with_fta_secondary` | FPTS CRPS | −0.0028 | [−0.0385, +0.1041] | [−0.0733, +0.0694] | −0.0023 |

- **Minutes overcorrects.** Absence cases already underprojected minutes in this
  block (raw mean signed error +0.82 min). The fitted +8.8% minutes multiplier
  adds ~2.10 min on average and flips the signed error to −1.29 min, worsening
  minutes CRPS (+0.118), median MAE (+0.256, week CI wholly >0) and FPTS CRPS
  (+0.010). Coverage rises (FPTS c80 +0.041, minutes c80 +0.005) only because
  the distribution is shifted up around the wrong center.
- **Attempts FPTS CRPS gain is not robust to the primary uncertainty unit.**
  The point improvement (−0.022 on diagnostic_repeat, −0.005 on
  confirmation_late, R1-only −0.021) is accompanied by a *worse* FGA rate
  signed error (−0.071 → −0.089) and worse attempts absolute error
  (2.579 → 2.597); it looks like a small distribution-scaling side effect, not
  absence redistribution. Its primary ISO-week bootstrap upper bound is
  **+0.0154** (not < 0).
- **Assists is effectively identity.** The fitted AST effect shrinks to near
  zero (`k=160`; shrunk cells −0.069..+0.039) and the arm changes AST rate
  signed error by +0.0004 and FPTS CRPS by −0.0001.
- **Secondary FTA** reduces FTA rate (fit −0.103, `k=320`), improving FTA rate
  signed error from −0.280 to −0.191, but moves FPTS CRPS only −0.0028 and
  inherits the minutes overcorrection; FTA count signed error is unchanged
  (+0.193 → +0.196).

### 5.2 Intermediate block `confirmation_late` (789 adjusted cases / 278 outcomes / 2 ISO weeks)

| Arm | FPTS CRPS | Min CRPS | Min medMAE | Min mean signed | FGA rate signed | AST rate signed | Brier | FPTS c80 | Min c80 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw` | 3.5638 | 5.0753 | 6.572 | +1.091 | −0.0276 | −0.1025 | 0.13529 | 0.6312 | 0.4360 |
| `minutes` | 3.5604 | 5.0421 | 6.621 | −0.956 | +0.0054 | −0.0388 | 0.13529 | 0.6603 | 0.4994 |
| `attempts` | 3.5591 | 5.0753 | 6.572 | +1.091 | −0.0531 | −0.1025 | 0.13544 | 0.6337 | 0.4360 |
| `assists` | 3.5634 | 5.0753 | 6.572 | +1.091 | −0.0276 | −0.1025 | 0.13528 | 0.6312 | 0.4360 |
| `combined` | 3.5685 | 5.0421 | 6.621 | −0.956 | −0.0291 | −0.0365 | 0.13682 | 0.6578 | 0.4994 |
| `combined_with_fta_secondary` | 3.5652 | 5.0421 | 6.621 | −0.956 | −0.0291 | −0.0365 | 0.13670 | 0.6578 | 0.4994 |

The same pattern reproduces: `minutes` adds ~2.05 min (raw signed +1.09 →
−0.96), `attempts` FPTS CRPS −0.0047 with week CI [−0.0075, +0.0142] and FGA
rate worse (−0.028 → −0.053), `assists` changes FPTS CRPS by −0.0003, and
`combined` FPTS CRPS is +0.0048 with Brier +0.0015. `combined_with_fta` FTA
rate signed improves −0.163 → −0.076 but FPTS CRPS is +0.0014.

### 5.3 Subgroups (diagnostic_repeat; exploratory only)

- **Recipient role.** `minutes` harm concentrates in high-role recipients
  (FPTS CRPS +0.125, week [+0.113, +0.234]; minutes CRPS +0.443; mean signed
  −3.15) while low-role recipients show a small minutes CRPS gain (−0.063) and
  FPTS CRPS −0.010 (week [−0.019, +0.001]). `attempts` FPTS CRPS deltas: low
  −0.0003, mid −0.071 (week [−0.092, +0.098]), high −0.011 (week [−0.017, +0.001]).
- **Dominant absent role.** `attempts` FPTS CRPS improves when the dominant
  absent role is low (−0.027, week [−0.038, −0.003]) or mid (−0.052, week
  [−0.077, −0.024]) but not high (+0.002). `minutes` FPTS CRPS is +0.126 for low
  dominant, −0.073 for mid, +0.019 for high.
- **Single vs multiple absences.** Single-absence cases are only 48 of 854.
  `attempts` FPTS CRPS −0.047 (week [−0.058, −0.039]) and `combined` −0.129
  there, but the week interval is based on 3 weeks and the subgroup is small;
  multiple-absence cases show `attempts` −0.020 (week [−0.030, +0.015]) and
  `minutes` +0.012.
- **Lead bin.** `attempts` FPTS CRPS is negative at R1 (−0.021), R3 (−0.026)
  and R7 (−0.019); `minutes` FPTS CRPS is positive at all leads (+0.010, +0.015,
  +0.004) with week intervals crossing zero.

Per the predeclaration, partial/subgroup gains are exploratory and do not pass
the gates on their own.

## 6. Audits

All audits cover every adjusted draw in both evaluation slices (6 arms,
including raw):

| Audit | confirmation_late | diagnostic_repeat |
| --- | ---: | ---: |
| Identity checks (controls + fallbacks × 6 arms) | 978, 0 mismatches | 636, 0 mismatches |
| Physical box identities (draws) | 1,514,880, 0 violations | 1,639,680, 0 violations |
| Exact rescoring draws per arm | 252,480; 0 invalid, max diff 0.0 | 273,280; 0 invalid, max diff 0.0 |
| Bounds: inherited below 0.5 / newly out of bounds | 47 / 0 | 33 / 0 |
| Share audit (sum=1, each teammate once) | all ok | all ok |
| Multiplier caps reached | 0 cases | 0 cases |
| Base `fast_score` vs retained `baseScores` parity | 952/952, max 0.0 | 960/960, max 0.0 |
| Actual FPTS parity vs Task 2 outcome | 952/952, max 0.0 | 960/960, max 0.0 |

- `minutes`/`combined`/`combined_with_fta_secondary` clip minutes to
  `[0.5, 58.0]` (0 out-of-bounds). `raw`/`attempts`/`assists` preserve minutes
  bit-for-bit, so 47 (confirmation) and 33 (diagnostic) retained base draws
  below 0.5 are inherited from raw; the adapter introduces **zero** new
  out-of-bounds draws.
- Median drift: `minutes`/`combined` mean minutes shift +2.05 (confirmation)
  and +2.10 (diagnostic); max |mean shift| 3.97 / 3.82; cases with |mean shift|
  > 0.5: 756/789 and 848/854. `attempts`/`assists`/`raw` have zero minutes
  drift. Attempts/assists arms change only shooting/assist counts (conversion
  preserved up to integer rounding; `pts` rebuilt).
- No case reached a multiplier cap; the predeclared caps are therefore a
  safety bound only on these blocks (the synthetic fixture exercises them).

## 7. Decision gates (predeclared G1–G6, `decision.json`)

Primary block `diagnostic_repeat`, adjusted cohort. G1 sample: 854 cases ≥100,
295 outcomes ≥40, 3 ISO weeks ≥3 → pass for all arms. G6 audits: all pass.
Gate details: `decision.json`.

| Arm | G1 | G2 accuracy | G3 uncertainty | G4 calibration | G5 consistency | G6 audits | Result |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `minutes` | pass | **fail** (FPTS +0.010; min CRPS +0.118) | fail | pass | **fail** | pass | not supported |
| `attempts` | pass | pass (FPTS −0.022) | **fail** (week upper +0.0154) | pass | pass | pass | not supported |
| `assists` | pass | **fail** (−0.0001) | fail | pass | **fail** | pass | not supported |
| `combined` | pass | **fail** (+0.002 / +0.118) | fail | pass | **fail** | pass | not supported |
| `combined_with_fta_secondary` | pass | **fail** (−0.003 / +0.118) | fail | pass | **fail** | pass | not supported |

**Decision.** No arm passes all predeclared gates. `attempts` fails only G3
(ISO-week 95% upper bound +0.0154 not < 0; outcome-cluster upper +0.0038 < 0.02
alone is not sufficient). The fitted dimensions have nominal "material signal"
by the predeclared magnitude rule (`y_min` pooled +0.088, `y_fga` +0.031,
`y_ast` −0.018, `y_fta` −0.103), but out-of-sample behaviour is inconsistent:
minutes overcorrects, attempts improves FPTS CRPS while worsening FGA rate and
is not week-robust, assists collapses to identity, and combined inherits the
minutes overcorrection. **Retain the unadjusted baseline. The individual-
forecast evidence does not justify a future prospective arm on this diagnostic.**

**Feasible-rotation budget ablation — deferred.** The retained Task 4 slices
hold individual player-games only (960 cases per evaluation slice, 320 sampled
outcomes; no complete team rosters, no team-level coherent draws and no
team-minute budget). The retained Part II.5 rotation package covers 10 games /
20 team-games in Dec 2025 with only 68 real modelled player-games on 4
team-games and is being regenerated concurrently by Part I Fix 5a; this task
must not depend on `challenger_rotation` or edit Part II.5 paths. A full-team
feasible-rotation budget ablation therefore cannot be run on these retained
inputs. A self-contained `allocate_feasible_minutes` helper with synthetic
tests is implemented as design-only and **not** applied. Revisit only if G1–G6
pass and a full-team coherent draw set is available.

## 8. Task 5 E1 timing audit (`timing-audit.json`)

Cohort: 10 games / 20 team-games / 338 modelled player-games on 2025-12-02,
2025-12-03 and 2025-12-09; E1 origin `targetDate-1T23:45Z`, after the 23:30Z
report edition. 66 official zeros (raw report status out 65, doubtful 1;
collapsed out 66).

- **All 66 official zeros are report-known at E1**: 66/66 have
  `inReport=true` and raw status out/doubtful; E1 is 15 minutes after the report
  edition. Outcome states: 59 unverified, 6 verified DNP, 1 verified played.
- **Cross-check against the retained Task 2 episode source**: 64/66 official
  zeros are report-confirmed absence runs covering the target game with
  `firstMissedDate <= targetDate` at E1. Two exceptions are documented rather
  than hidden:
  1. `1641725` (2025-12-02, out, verified played 11.72 min) appears only as a
     return-game/horizon of an earlier episode (`abs|1641725|2025|2025-10-29|0022500134`);
     the target game was excluded from absence runs because the player played —
     this is the known created-zero played conflict, and the played-participant
     safeguard correctly refuses to treat them as absent.
  2. `1630169` (2025-12-03, out, unverified) has **no 2025 episode coverage**
     in the retained Task 2 episode source (that player only has 2026 appearance
     rows; the episode source covers 2025-10-21..2026-12-28). This is a retained
     source gap: the Task 5 report lists the player Out at E1, but the episode
     source cannot represent the 2025 run. It is reported as missing evidence
     and never treated as a zero/absence feature.
- **R1/R3/R7 late-report rule.** 84 episode run-game pairs touch the Task 5
  games; 17 of them start on the target game date. At E1 (after the 23:30Z
  edition) all 84 are report-known, including the 17 target-date starts. At
  R1/R3/R7 the noon-UTC origin rule (`firstMissedDate <= origin day`) excludes
  all 17 target-date starts (and further later starts): known/late = 67/17 at
  R1, 63/21 at R3, 53/31 at R7. `ruleCheck.ok = true`; no start on the target
  date is known at any noon-UTC origin.
- **Cohort counts for the 338 modelled cases by origin**:

| Origin | Absent instances | Adjusted | Controls | Fallbacks | Late reports excluded | of which start on target | Multiple-absence cases | Unknown-role instances | Return-to-lineup on target (audit) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| E1 (E1 cutoff) | 1,352 | 246 | 2 | 90 | 0 | 0 | 302 | 571 | 239 |
| R1 | 1,083 | 244 | 3 | 91 | 269 | 269 | 281 | 474 | 239 |
| R3 | 1,019 | 241 | 5 | 92 | 333 | 269 | 250 | 457 | 239 |
| R7 | 860 | 233 | 8 | 97 | 492 | 269 | 202 | 377 | 239 |

  Fallbacks are 43–48 `fallback_recipient_role_unknown` (Task 5 players with
  <5 prior verified games and no baseMedian) plus 47–49
  `fallback_no_known_absent_role`. `playedParticipantExcluded` and
  `teamChangeExcluded` are 0 in this cohort too. The same late-report rule
  applies to the Task 4 evaluation slices (late case-episode counts above), so
  no report for the target game or starting after the origin day enters a
  forecast.

## 9. Limitations and open items

1. **Missing raw data / no serving path.** The diagnostic uses retained
   `hmm_current` simulator-core draws, not the full calibrated serving path;
   fresh-outcome prospective evidence, serving replay and release/activation
   remain open and blocked.
2. **Retrospective inspected blocks.** `diagnostic_repeat` (3 ISO weeks) and
   `confirmation_late` (2 ISO weeks) were already inspected by Part II.4.
   ISO-week block bootstrap with only 2–3 blocks gives coarse intervals (one
   block can dominate), and the outcome-cluster bootstrap is descriptive; no
   fresh confirmation exists.
3. **Control-base fragility.** `fit` no-absence controls are 147 cases / 60
   outcomes from only 3 teams; the fitted signs flip without the control
   correction (raw-residual sensitivity), and the evaluation blocks show the
   minutes adjustment overshooting. A within-player or same-team control with
   more outcomes and more teams would be needed before trusting the magnitude.
4. **Repeated origins and changing absence sets.** 13–21 outcomes per slice are
   controls under one lead and adjusted under another because origin-known
   absence sets change with lead; case weights keep each outcome's total weight
   at 1, but the same outcome contributes to different groups/leads.
5. **Absence evidence limitations.** Episodes are report-confirmed Out/Doubtful
   runs from publication-timed archived reports; one Task 5 official zero has
   no 2025 episode coverage, and runs are built on each player's primary season
   team. Team-change exclusions were 0 in these windows (fixture-tested only).
   `playedParticipantExcluded` is 0 in all slices; the safeguard uses the
   target outcome only to refuse a clearly impossible absence and never added a
   feature in practice.
6. **Proxy labels.** Assists are a box-derived `ast/min` proxy; actual potential
   assists are unavailable in retained evidence and not claimed. Attempts are
   `fga` (2PT+3PT); FTA is a secondary rate only. Shooting conversion is
   never fitted/updated and is preserved per draw up to integer rounding
   (`round(attempts·p)`, clipped to attempts); low-attempt rounding can shift
   realized or aggregate conversion slightly. No pooled conversion-drift audit
   is claimed.
7. **Played-only cohorts.** Retained slices exclude DNP/unverified outcomes;
   metrics estimate accuracy on played outcomes only. DNP handling is
   fixture-tested, not evaluated here.
8. **Role/sample heuristics.** Role bins (`<20/20–28/≥28`) and the 5-game
   minimum are predeclared heuristics; multi-absence share mixes dominate
   (806/854 in diagnostic_repeat), leaving 48 single-absence cases.
9. **Feasible-rotation ablation deferred** (see §7); the budget helper is
   design/fixture-only and not applied to the retained slices.

## 10. Verification commands and observed results

```bash
# from the project root
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python \
  -m unittest model.test_challenger_absence
# Ran 50 tests in ~0.3 s — OK

PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python \
  model/fixtures/prospective-2027/absence/build_fixtures.py
# deterministic: 16 scenarios, 157 fit records, 5 apply scenarios;
# manifest SHA-256 45543f08…, SHA256SUMS 0b9ad39d…

PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python \
  implementation/prospective-2027/part-2-task-3-absence/fit_probe.py
# fit-slice probe: 2,308 usable = 2,109 adjusted / 147 control / 52 fallback

PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python \
  implementation/prospective-2027/part-2-task-3-absence/run_diagnostic.py
# full run with exact per-draw rescoring: 275.1 s; writes evidence JSON/MD

PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python \
  implementation/prospective-2027/part-2-task-3-absence/run_diagnostic.py --check
# reproducibility check (recomputes and compares saved evidence; no writes)

PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python \
  implementation/prospective-2027/part-2-task-3-absence/evaluate_gates.py
# writes decision.json: no arm passes G1–G6; attempts fails only G3

PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python \
  -m model.fixture_integrity verify
# ok: true, problems: []; absence SHA256SUMS discovered as active_fixture (all entries ok)

PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python \
  implementation/prospective-2027/part-2-task-3-absence/finalize_artifacts.py
# writes/verifies hashes.json (report hash last) and evidence SHA256SUMS
```

No git commit or push was made by this agent. Concurrent Part I Fix 5 paths and
root docs were not edited. The pre-existing `part-2-task-3/` duration-transitions
evidence was not modified; the new evidence lives in
`part-2-task-3-absence/`. No scratch files remain in the project tree.

## 11. Links

- Plan entry: [Part II Task 3](../plan/tasks.md#part-ii-further-modeling)
  (owner: lead; this report covers the Task 3 diagnostic only).
- Predeclaration: [JSON](prospective-2027/part-2-task-3-absence/predeclaration.json)
  · [MD](prospective-2027/part-2-task-3-absence/predeclaration.md)
- Evidence: [scorecard-tables.md](prospective-2027/part-2-task-3-absence/scorecard-tables.md)
  · [fit.json](prospective-2027/part-2-task-3-absence/fit.json)
  · [cohort-summary.json](prospective-2027/part-2-task-3-absence/cohort-summary.json)
  · [evaluation-diagnostic_repeat.json](prospective-2027/part-2-task-3-absence/evaluation-diagnostic_repeat.json)
  · [evaluation-confirmation_late.json](prospective-2027/part-2-task-3-absence/evaluation-confirmation_late.json)
  · [timing-audit.json](prospective-2027/part-2-task-3-absence/timing-audit.json)
  · [decision.json](prospective-2027/part-2-task-3-absence/decision.json)
  · [hashes.json](prospective-2027/part-2-task-3-absence/hashes.json)
  · [handoff.md](prospective-2027/part-2-task-3-absence/handoff.md)
- Code: [model/challenger_absence.py](../model/challenger_absence.py)
  · [tests/test_challenger_absence.py](../tests/test_challenger_absence.py)
  · [fixture](../model/fixtures/prospective-2027/absence/README.md)
- Related retained evidence: [Part II.4 report](part-2-task-4-minutes-dispersion-20261230-210531.md)
  · [Part II.5 report](part-2-task-5-team-rotation-20261230-211358.md)
  · [Task 2 final summary](../implementation/evaluation-run-20261230/online-role-updates/final-summary.md)
