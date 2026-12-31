# Part II.3 — Duration-aware role transitions (retrospective diagnostic)

**Status:** retrospective/diagnostic only. `activationAllowed=false`; nothing here
qualifies an arm for release or enters the dashboard. Fit block `development`
(already inspected; used for tuning/validation only), evaluation block
`diagnostic_repeat` (already inspected in Task 2; `evidenceRole=diagnostic`).
All 5,600 store records are `retrospective_diagnostic` with `diagnostic=true`.
No candidate is recommended for advancement; see §9.

**Owner:** `ii3-duration` (shared task `task-8`).
**Evidence:** `implementation/prospective-2027/part-2-task-3/`
**Module:** `model/challenger_duration.py` (sha256 `e044d538557897d99aab2dda08af4c76f618c09030f04638438acc4cd2191a6e`)
**Tests:** `tests/test_challenger_duration.py` → symlink `model/test_challenger_duration.py`
**Fixtures:** `model/fixtures/prospective-2027/duration/`
**Handoff:** `implementation/prospective-2027/part-2-task-3/handoff.md`

**Review (2026-12-31):** independent review verdict **pass-with-findings**
(`implementation/prospective-2027/coordinator/review-ii1-ii4.md`, §3.3);
findings applied in "Reviewer corrections applied" below. Metrics artifacts,
store and gate/do-not-advance recommendation are unchanged.

---

## Reviewer corrections applied (2026-12-31)

Independent review: `implementation/prospective-2027/coordinator/review-ii1-ii4.md`
(§3.3, pass-with-findings; do-not-advance unchanged; no gate-changing
findings). Corrections applied within this task's write scope, without
changing the store, the hazard parameters, the scorecards or the gate:

1. **Teammate-return hazard increment (report §2, §8.3).** Corrected the
   referent: at age 1 duration hazard is returned **0.5377** vs still-absent
   **0.4775** = **+0.060**; the previously quoted **+0.034** is returned
   (0.5377) vs pooled/default (0.5038). Constant arm: returned 0.446 vs
   absent 0.404 = +0.042 (+0.026 vs default). Direction unchanged; magnitude
   relative to still-absent was understated.
2. **`run.log` traceback explained.** The historical log is preserved
   unchanged; `implementation/prospective-2027/part-2-task-3/run-log-note.md`
   records the timeline and validation. The `KeyError: 'caseKey'` came from
   the old inline evaluation block *after* the complete store and transition
   audit had been written; evaluation ran afterwards from the frozen artifacts
   via `evaluate_slices.py`, and `run_diagnostic.py` was then refactored to
   delegate to `evaluate_slices.py`/`finalize_artifacts.py`. §10 explains the
   timeline; store validates and all reported numbers re-derive (reviewer
   independently recomputed and matched them).
3. **II.2 composed arm marked non-reproducible/pending.** The 04:07–04:16Z run
   used the prior II.2 module; its sha was not recorded by this task (and is
   not in II.2's handoff), while the current module is `aa7ba816…`.
   `build_robust_profile`'s missing-count prior behaviour differs between
   those builds for rows with missing raw counts (per II.2: 275/64,549 history
   rows; unquantified on this slice). The composed arm's metrics are
   unchanged, diagnostic-optional and **not used in the gate** (§7, §9);
   `case-manifest.json`/`run-summary.json` now record
   `status=non-reproducible-pending`, `runTimeModuleSha=null` and
   `reproducibleFromCurrentSources=false`. Garbled hash wording in §7/§10 and
   the handoff is fixed.
4. **Hash convention stated.** Report-equivalent manifest value `748847c3…`
   is the **canonical manifest hash** carried in records and
   `run-summary.manifestSha256`; `store/manifest.json` on disk has file
   SHA-256 `c2452002…` (now recorded as `manifestFileSha256`). Other file
   hashes are SHA-256 of file bytes.

No metric, contrast, coverage count, store record or gate conclusion changed.

## 1. Question and design

Compare a **constant** per-appearance role-reversion hazard with a
**discrete-time duration-dependent** hazard, holding the **role emissions and
workload update rule identical**, on the shared prospective-2027 envelope.

**Role episode.** A verified role trigger (`online_cohorts.role_event_summary`:
minutes jump up/down, opportunity jump up/down, starter change) starts an
episode. Whether a follow-up appearance still belongs to the shifted role is
the frozen half-jump rule (`appearance_still_shifted`): expansion persists while
minutes ≥ trailing mean + 0.5·jump **or** opportunity rate ≥ trailing rate +
0.5·(trigger rate − trailing rate); mirrored for contraction; a verified
`starter_change` persists while the player keeps starting. Missing opportunity
never counts as persistence; missing minutes reverts.

**Episode target / censoring.** At the forecast origin with a recent trigger
(`roleChange`, `roleForecastIndex` 1..5), `age` = appearances since the trigger
already observed (`priorPlayedCount − triggerIndex`). For the primary R1 lead
the target is the player's next appearance, so the target's hazard is
`h(age)`. If any observed post-trigger appearance already fails the half-jump
rule, the episode is treated as reverted before the origin (`w=0`).

**Hazard models** (both include direction and verified teammate evidence):
- `constant`: `logit h = α + β_contr·1[contraction] + β_abs·1[teammate absent at trigger] + β_ret·1[teammate verified returned before appearance]`
- `duration`: adds a duration basis `g(t)`; candidates `log(t)` (`duration_log`),
  per-duration dummies, or `log(t)+1[t=1]`. Selected on the later development
  fold.

**Emissions and mixture (identical for both arms).** No role-specific emission
parameters are fitted. Two frozen recent-workload profiles are built with the
Task 2 `recent_workload` adapter (same prior pool + tuning):
- `all_profile`: all origin-known played rows;
- `pre_profile`: pre-trigger rows only (the workload level to revert to).

For an active role episode at origin the issued profile is the moment-matched
mixture `w·all_profile + (1−w)·pre_profile` (minutes mean/variance via a
two-component Gaussian mixture; rates/conversion/count means linear; quarter
grid rebuilt with the same template machinery), where
`w = 1 − h(age, x)` for the duration arm and `w = 1 − h_const(x)` for the
constant arm. Stable/non-role-change origins (including early persistent roles
after the five-appearance trigger window) get `all_profile` unchanged in both
arms. The simulator, `PRIMARY_WEIGHTS`, case seed and 320 aligned draws are the
same as Task 2 (`online_role_eval.simulate_profile`).

**No look-ahead.** The forecast path filters rows to `date < origin_day` (strict
noon-UTC bound) before building any profile; no realized return date, future
teammate appearance or target-game result is read. Verified teammate absence
comes from the trigger game (strictly before origin) and verified teammate
returns only from appearances strictly after the trigger and before the origin
bound (`origin_day − 1`). The audit fixtures verify that changing/removing
future rows leaves issued draws bit-identical.

## 2. Hazard fit (development folds)

Source: Task 2 `roleEpisode` records whose `blocks` include `development`
(`episodes.jsonl.gz` sha256 `2b0e8688…`), outcomes for verified teammate
evidence (`outcomes.jsonl.gz` sha256 `1c732d13…`). Reversions labelled from
follow-up played appearances under the half-jump rule; right-censored at the
5-appearance window end or season/data end and included in the discrete-time
survival likelihood (person-period rows).

| Quantity | Value |
| --- | --- |
| Development episodes | 1,061 (expansion 586, contraction 475) |
| Observed reversions / exposure | 963 events / 2,169 appearance-exposures |
| Reversions by duration t=1..5 | 554 / 216 / 107 / 58 / 28 |
| Right-censored | 98, all at t=5 (window end); 0 season-end in this development slice |
| Teammate-absent-at-trigger episodes | 94 |
| Fit fold (`triggerDate ≤ 2025-12-15`) | 572 episodes, 1,130 exposures, 527 events |
| Validation fold (`triggerDate > 2025-12-15`) | 489 episodes, 1,039 exposures, 436 events |

Selection: validation-fold discrete-time survival NLL over forms × ridge
penalty `{0.25, 1, 4}`; among candidates within 0.25 NLL of the best, prefer
fewer parameters then larger penalty; refit selected form on all development
episodes. Both arms selected `penalty=4.0` (strong shrinkage of the sparse
teammate covariates):
- constant: validation NLL 713.04; fit-fold NLL 776.43; refit NLL 1,486.17.
- duration: `duration_log` (5 parameters vs 6 for `duration_log_t1`, which was
  0.06 NLL better and rejected by the parsimony rule); validation NLL 692.98
  (vs 713.04 constant, Δ = −20.06); fit-fold NLL 761.48; refit NLL 1,451.58.

| Model | coefficients (SE) | hazard t=1 | t=2 | t=3 | t=4 | t=5 |
| --- | --- | --- | --- | --- | --- | --- |
| constant | α −0.322 (0.060); contr +0.219 (0.087); abs −0.067 (0.194); ret +0.172 (0.245) | 0.420 | 0.420 | 0.420 | 0.420 | 0.420 |
| duration | α +0.015 (0.073); log t −0.638 (0.079); contr +0.187 (0.088); abs −0.105 (0.196); ret +0.241 (0.247) | 0.504 | 0.395 | 0.335 | 0.295 | 0.267 |

Derived curves (`hazard-params.json`): contraction constant 0.474; duration
contraction t=2..5 = 0.440/0.378/0.336/0.305. Teammate absent (still out)
duration t=1..5 = 0.477/0.370/0.312/0.274/0.247; verified returned duration =
0.538/0.428/0.366/0.324/0.294. Constant returned 0.446, absent 0.404.

Reading: the pooled duration curve falls from 0.50 at the first follow-up to
0.27 by the fifth; the duration and constant curves cross (0.504 > 0.420 at
age 1; 0.267 < 0.420 at age 5). At age 1 the duration hazard is **0.5377**
when a verified high-minute teammate has returned, vs **0.4775** when the
teammate was absent at the trigger and has not returned — **+0.060 relative to
still-absent**; the previously quoted +0.034 is returned (0.5377) vs the
pooled/default curve (0.5038). Constant arm: returned 0.446 vs still-absent
0.404 = +0.042 (+0.026 vs default). The teammate terms are weakly identified
(SE 0.20–0.25): their direction agrees with the audit hypothesis ("rotation
opening reverts after the teammate returns") while the magnitude is uncertain.
Contractions revert faster than expansions in both arms.

## 3. Audit fixtures

`model/fixtures/prospective-2027/duration/` — `audit-cases.json` (synthetic
replay-shaped rows; future target boxes and realized teammate-return dates
included deliberately), `fit-episodes.json` (synthetic episodes for censoring
and teammate-return tests), `prior-pool.json` (minimal prior pool),
`hazard-params.json` (frozen development fit, sha256 `c5bb5872…`),
`expected.json`. All values below come from `build_fixtures.py` and are
recomputed by `tests/test_challenger_duration.py`.

| Audit case | Origin age | Active at origin | Duration h / w | Constant h / w | Issued `mHat` (fixed / constant / duration) | Future-row/realized-return invariant |
| --- | --- | --- | --- | --- | --- | --- |
| `short_rotation_teammate_return` (teammate verified absent at trigger, verified back 2026-03-26, origin 2026-03-27, target 2026-03-29 realized 15 min) | 1 | yes | 0.538 / 0.462 | 0.446 / 0.554 | 17.97 / 16.90 / 16.68 | yes (target box 15→41 min and future rows ignored) |
| `durable_midseason_increase` (4 shifted follow-ups, no teammate evidence, origin 2026-02-20) | 5 | yes | 0.267 / 0.733 | 0.420 / 0.580 | 20.93 / 18.33 / 19.28 | yes |
| `no_teammate_evidence` (1 shifted follow-up, age 2) | 2 | yes | 0.395 / 0.605 (= pooled duration curve) | 0.420 / 0.580 | 18.87 / 17.50 / 17.58 | yes |
| `season_end_censoring` (final game 2026-04-12, origin 2026-04-11, target realized 25 min) | 4 | yes | 0.295 / 0.705 | 0.420 / 0.580 | 20.53 / 18.48 / 19.09 | yes (forecast issued; future target box ignored) |

Audit assertions (all true in `expected.json`): short rotation duration weight
< constant weight and returned hazard > pooled; durable duration weight >
constant; no-teammate-evidence hazard equals the pooled duration curve at age 2;
all future variants identical; season-end forecast issued.

Censoring tests (`fit-episodes.json`): 6 synthetic episodes → 3 events at
t=1/2, 2 right-censored (at 3 = `season_end_or_data_end`, at 5 =
`window_end`), 1 with no follow-up excluded from exposure; censored rows are
present in the person-period likelihood and an intercept-only MLE reproduces
events/exposure = 3/13. Teammate-return covariate: `ep-teammate-return` is
absent at trigger and returned at t=2 only (`[False, True]`), with prior-5 mean
30 min and a verified DNP at the trigger game.

**No-leakage audit:** across all 1,400 diagnostic cases, the resolved trigger
date is strictly before the origin day (923/923 role cases), resolved age and
direction match the origin-known Task 2 labels 923/923, and the
`audit_no_return_leakage` variants are identical for all four fixtures. The
adapter's `origin_known_rows` filters `date < origin_day`; the latest date read
is strictly before the origin.

## 4. Diagnostic case slice and coverage

Selection (no outcome state used): block `diagnostic_repeat` (2026-12-16..28),
primary R1 lead (`leadOffsetDays=1`, noon-UTC day before target), all 923
origin-known role-change cases + deterministic sha256(`part-2-task-3|caseKey`)
sample of 477 stable cases = **1,400 cases**, 12 origins, 3 ISO weeks
(2026-W51/W52/W53), 320 aligned draws per case, 4 arms = 5,600 store records
(33 MB; validated, 0 conflicts). **No abstentions/fallbacks** in any arm
(4×1,400 issued; 100% result-bearing `retrospective_diagnostic` coverage).
One-std: `hmm_current` retained control is absent/abstained on 3 of 1,400
cases.

**Primary next-appearance slice:** the one-appearance-ahead hazard is
horizon-matched only when the target is the player's next verified appearance.
235 of 1,400 selected cases have one verified played appearance on the origin
day (back-to-back; target is a second appearance ahead). They are **excluded
from the primary slice** (not used as a predictor; no schedule look-ahead) and
reported separately as a sensitivity slice. Primary slice: **1,165 cases**
(role cohort 764, stable 401), **513 authoritative** verified-played outcomes
(role 355, stable 158), 3 ISO weeks. Outcome states on the primary slice:
verified_played 513, verified_dnp 153, unverified 499 (Task 2 provisional
labels, not scored).

Cohort counts (primary slice): role active at origin 382, reverted before
origin 382; early role horizon (forecast index 1–2) 368, late (3–5) 396;
expansion 455, contraction 309; verified teammate absent at trigger 105
(returned before origin 93; still out 12); no teammate evidence 659.
Role-age distribution active-at-origin: age 1 = 219, age 2 = 107, age 3 = 16,
age 4 = 25, age 5 = 15.

`fixed_workload` reproduces retained `recent_workload` exactly: 1,400/1,400
cases, minutes draws identical, max FPTS absolute difference 3.05e-6
(float32 rounding), scorecard contrasts `retained_recent_workload − fixed = 0`.

## 5. Matched metrics (primary next-appearance slice)

Primary all (1,165 cases, 513 authoritative, 3 ISO weeks; weighted by
`caseWeight`, 320 draws; common mask = all arms result-bearing; retained
`hmm_current` missing 3 → abstained on those cases):

| Arm | FPTS CRPS | FPTS med MAE | Brier | Min med MAE | FPTS cov50/80 | Min cov50/80 |
| --- | --- | --- | --- | --- | --- | --- |
| `fixed_workload` (control) | **2.9176** | **4.157** | **0.1027** | **4.933** | 0.50 / 0.81 | 0.55 / 0.82 |
| `constant_hazard` | 2.9695 | 4.219 | 0.1048 | 5.041 | 0.50 / 0.82 | 0.56 / 0.82 |
| `duration_hazard` | 2.9654 | 4.203 | 0.1044 | 5.029 | 0.50 / 0.82 | 0.55 / 0.82 |
| `ii2_robust_duration` (composed) | 2.9900 | 4.252 | 0.1054 | 5.039 | 0.48 / 0.82 | 0.57 / 0.83 |
| retained `hmm_current` | 3.0488 | 4.301 | 0.1042 | 5.119 | 0.41 / 0.71 | 0.32 / 0.56 |

Role cohort (764 cases, 355 authoritative):

| Arm | FPTS CRPS | FPTS med MAE | Brier | Min med MAE | FPTS cov50/80 | Min cov50/80 |
| --- | --- | --- | --- | --- | --- | --- |
| `fixed_workload` | **2.8471** | **4.048** | **0.1030** | **4.836** | 0.50 / 0.83 | 0.55 / 0.83 |
| `constant_hazard` | 2.9221 | 4.137 | 0.1061 | 4.992 | 0.51 / 0.85 | 0.56 / 0.84 |
| `duration_hazard` | 2.9161 | 4.114 | 0.1056 | 4.975 | 0.51 / 0.84 | 0.56 / 0.83 |
| `ii2_robust_duration` | 2.9321 | 4.147 | 0.1066 | 4.976 | 0.49 / 0.84 | 0.57 / 0.86 |
| retained `hmm_current` | 2.9804 | 4.209 | 0.1047 | 5.147 | 0.43 / 0.72 | 0.34 / 0.58 |

Stable cohort (401 cases, 158 authoritative): `fixed_workload`,
`constant_hazard` and `duration_hazard` are **identical** (CRPS 3.0760, FPTS
med MAE 4.402, Brier 0.1019, min med MAE 5.151; contrasts exactly 0 with
0-width CI); `ii2_robust_duration` differs only by its robust emission
(CRPS 3.1200, +0.0440 [+0.0413, +0.0619] vs fixed); retained `hmm_current`
CRPS 3.2024, FPTS cov50/80 0.37/0.68, min cov50/80 0.26/0.52.

### Paired week-block bootstrap contrasts (2,000 reps, seed 20261220; 3 week blocks)

`duration_hazard − constant_hazard` (same emissions/update rule; negative is
better):

| Slice (authoritative n) | Δ FPTS CRPS [95% CI] | Δ FPTS med MAE [95% CI] | Δ min med MAE [95% CI] | Δ Brier |
| --- | --- | --- | --- | --- |
| Primary all (513) | −0.0041 [−0.0097, +0.0299] | −0.016 [−0.022, +0.037] | −0.012 [−0.021, +0.047] | −0.0004 |
| Role cohort (355) | −0.0059 [−0.0142, +0.0434] | −0.023 [−0.031, +0.055] | −0.017 [−0.030, +0.068] | −0.0005 |
| **Early horizon, index 1–2 (173)** | +0.0049 [−0.0069, +0.0620] | −0.025 [−0.034, +0.154] | 0.000 [−0.012, +0.012] | −0.0007 |
| **Late horizon, index 3–5 (182)** | −0.0163 [−0.0230, +0.0212] | **−0.022 [−0.065, −0.007]** | −0.033 [−0.044, +0.150] | −0.0003 |
| Expansion (203) | −0.0030 [−0.0112, +0.0618] | −0.008 [−0.028, +0.043] | +0.007 [+0.000, +0.011] | −0.0003 |
| Contraction (152) | −0.0099 [−0.0182, +0.0114] | −0.044 [−0.063, +0.075] | −0.049 [−0.077, +0.188] | −0.0009 |
| **Teammate verified returned (29, 2 weeks)** | **−0.0361 [−0.0446, −0.0293]** | +0.007 [−0.073, +0.072] | −0.009 [−0.016, +0.000] | **−0.0031** |
| Teammate absent at trigger (30, 2 weeks) | −0.0349 [−0.0414, −0.0293] | +0.007 [−0.068, +0.072] | −0.008 [−0.016, 0.000] | −0.0030 |
| No teammate evidence (325) | −0.0032 [−0.0124, +0.0434] | −0.026 [−0.030, +0.055] | −0.018 [−0.033, +0.068] | −0.0003 |
| Active at origin (178) | −0.0118 [−0.0262, +0.0597] | −0.046 [−0.069, +0.075] | −0.034 [−0.067, +0.094] | −0.0011 |
| Reverted before origin (177) | 0.0000 [0.0000, 0.0000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.0000 |

`duration_hazard − fixed_workload` (primary all, n=513): FPTS CRPS
**+0.0477 [+0.0053, +0.0498]**, FPTS med MAE +0.045 [+0.041, +0.050], min med
MAE +0.096 [+0.087, +0.107], Brier +0.0017. `constant_hazard − fixed_workload`:
+0.0518 [−0.0246, +0.0596], +0.062 [+0.009, +0.063], +0.107 [+0.044, +0.111],
+0.0021. Retained `hmm_current − fixed`: +0.1312 [+0.0277, +0.1760] FPTS CRPS,
+0.143 [−0.005, +0.168] FPTS med MAE, +0.186 [−0.598, +0.233] min med MAE.
`ii2_robust_duration − fixed`: +0.0723 [−0.0562, +0.0840] FPTS CRPS, +0.095
[+0.030, +0.120] FPTS med MAE, +0.105 [+0.013, +0.116] min med MAE.

Cohort-level vs fixed (FPTS CRPS): role +0.0690 [+0.0077, +0.0727] duration,
+0.0749 [−0.0357, +0.0868] constant; early +0.0267 [+0.0045, +0.0608] /
+0.0217 [−0.0085, +0.0525]; late +0.1092 [−0.0560, +0.1194] / +0.1255
[−0.0772, +0.1329]; expansion +0.0623 [+0.0238, +0.1826] / +0.0653
[+0.0350, +0.1208]; contraction +0.0779 [−0.2982, +0.1368] / +0.0878
[−0.3096, +0.1550]; **teammate returned** duration −0.0015 [−0.0136, +0.0083]
vs constant +0.0346 [+0.0310, +0.0375] (duration effectively ties fixed on
those 29 authoritative cases while the constant arm over-reverts); stable 0.

Sensitivity only — `intervening_excluded` (235 cases, 102 authoritative, 2
weeks; target is a second appearance ahead, one-step hazard not
horizon-matched): duration − constant FPTS CRPS +0.0096 [+0.0035, +0.0102],
FPTS med MAE −0.015 [−0.075, −0.009], min med MAE 0.000; duration − fixed
−0.0177 [−0.0195, +0.0010], constant − fixed −0.0273 [−0.0297, −0.0025], both
with min med MAE +0.150 [+0.146, +0.194]. `all_selected` (1,400 cases, 615
authoritative): duration − constant FPTS CRPS −0.0018 [−0.0097, +0.0204];
duration − fixed +0.0369 [+0.0038, +0.0498].

Per-horizon matched metrics (FPTS CRPS / FPTS med MAE / min med MAE):
early horizon: fixed 3.0595 / 4.409 / 4.526; constant 3.0812 / 4.451 / 4.669;
duration 3.0862 / 4.426 / 4.669. Late horizon: fixed 2.6453 / 3.706 / 5.131;
constant 2.7707 / 3.839 / 5.298; duration 2.7545 / 3.817 / 5.265.
Teammate-returned: fixed 3.4210 / 5.106 / 4.509; constant 3.4556 / 5.158 /
4.877; duration 3.4195 / 5.165 / 4.868.

## 6. Duration-effect isolation

By construction and verified from the issued artifacts
(`duration-effect-isolation.json`):

| Check | Result |
| --- | --- |
| Same all-rows emission profile across `fixed`/`constant`/`duration` | 1,400/1,400 cases (`allMHat` identical) |
| Same pre-trigger emission profile across `constant`/`duration` | 1,400/1,400 cases |
| Weight = 1 − hazard for both role arms | 916/916 active role-arm rows |
| Stable cases identical across `fixed`/`constant`/`duration` draws | 477/477 (also exactly 0 contrast on the 158 authoritative stable cases) |
| Role cases where constant and duration differ | 458/923; the 465 identical cases are exactly those reverted before origin (w=0 both arms) |
| Resolved role age/direction matches Task 2 origin-known labels | 923/923 |
| Role trigger strictly before origin day | 923/923 (0 violations) |
| Composed arm hazard/weight identical to duration | 1,400/1,400 |
| Fixed arm vs retained `recent_workload` | 1,400/1,400 issued; minutes identical; max FPTS diff 3.05e-6 |

Active-at-origin cases by role age (mean; the duration effect in weights):

| Age | Cases active | Constant hazard / weight | Duration hazard / weight | Issued mean minutes fixed / constant / duration |
| --- | --- | --- | --- | --- |
| 1 | 219 | 0.445 / 0.555 | 0.526 / 0.474 | 23.30 / 23.32 / 23.31 |
| 2 | 107 | 0.448 / 0.552 | 0.418 / 0.582 | 23.64 / 24.68 / 24.65 (active subset) |
| 3 | 16 | 0.460 / 0.540 | 0.367 / 0.633 | 24.98 / 25.89 / 25.52 |
| 4 | 25 | 0.453 / 0.551 | 0.319 / 0.681 | 21.66 / 20.52 / 20.34 |
| 5 | 15 | 0.463 / 0.537 | 0.297 / 0.703 | 22.52 / 20.45 / 19.95 |

(All-case mean issued minutes mix active and reverted-before-origin cases; they
are in `duration-effect-isolation.json`.) Early in an episode the duration arm
reverts more than the constant arm (age 1: weight 0.47 vs 0.55); once a shift
has survived several appearances it retains more of it (age 4–5: weight
0.68–0.70 vs 0.54–0.55). Because the emission mixture is the same function of
`w` in both arms, the empirical contrast between the two arms is attributable
to duration dependence alone.

## 7. II.2 composition (diagnostic-optional; executed, non-reproducible/pending)

`model.challenger_robust_workload.build_robust_profile` (frozen II.2 params
`robust-params.json` sha256 `ad6a88483e68…`) was available and was used as the
shared emission builder for `ii2_robust_duration`; the duration hazard,
mixture rule, simulator and seed are the same as `duration_hazard` (hazard and
weight identical 1,400/1,400). **The run used the II.2 module prior to ii2's
04:22Z edit; its sha was not recorded by this task (and is not in II.2's
handoff), so the run-time module sha is unknown.** The current module sha is
`aa7ba8167108e1da0290631aee58f5531383709cd8801faa81fea5053005c182`; frozen
params, `build_robust_profile` signature/draws and the simulator adapter are
unchanged, but the missing-count prior behaviour of `build_robust_profile`
**does differ** for rows with missing raw counts (per II.2: 275/64,549 history
rows, 0.43%; unquantified on this 1,400-case slice). The composed arm is
therefore **non-reproducible from current sources / pending** until rebuilt
under the pinned current module sha; `case-manifest.json` and
`run-summary.json` record `status=non-reproducible-pending` and
`runTimeModuleSha=null`. Its metrics are diagnostic-optional and are **not
used in the gate**. Composition status: executed, diagnostic-optional,
non-reproducible/pending. It is
**not** duration-isolated: no robust-only arm is in this store, so
`ii2_robust_duration − fixed_workload` mixes robust workload emission with the
role transition. On the primary slice the composed arm is worse than fixed
(FPTS CRPS +0.0723 [−0.0562, +0.0840]; FPTS med MAE +0.095 [+0.030, +0.120];
min med MAE +0.105 [+0.013, +0.116]) and worse than `duration_hazard` on
stable cases (+0.0440 CRPS, emission-only difference). It does not change the
gate recommendation.

## 8. Interpretation and limitations

1. **The fixed recent-workload baseline is the strongest arm on this slice.**
   Both role-transition arms are slightly worse overall than
   `fixed_workload`; on the primary all slice the duration arm's FPTS CRPS is
   +0.048 [+0.005, +0.050] and minutes median MAE +0.096 [+0.087, +0.107].
   The mixture that reverts toward the pre-trigger profile is the main
   source: for the 382 primary cases already reverted before origin (w=0,
   pre-profile), both arms are clearly worse than fixed (+0.109 CRPS
   [+0.096, +0.307]); durable late-shift cases also still prefer fixed.
2. **Duration dependence is real but its incremental effect is small and only
   locally resolved.** The fitted hazard falls 0.50→0.27 over the window and
   crosses the constant hazard. Early-horizon cases revert more under the
   duration arm (age 1 weight 0.47 vs 0.55; early-horizon CRPS +0.005
   [−0.007, +0.062] vs constant; not resolved), while late-horizon cases
   retain more: duration beats constant on late-horizon FPTS median MAE
   (−0.022 [−0.065, −0.007]) and on the verified-teammate-return subset
   (FPTS CRPS −0.036 [−0.045, −0.029], Brier −0.003; n=29 authoritative, 2
   weeks, exploratory). The constant-hazard arm pays for over-reverting those
   cases (teammate-returned: constant − fixed +0.035 [+0.031, +0.038]).
3. **Teammate evidence is directionally supported but weakly identified.**
   At age 1 the fitted duration hazard is 0.5377 with a verified teammate
   return vs 0.4775 with the teammate still absent (+0.060 vs still-absent;
   +0.034 vs the pooled/default curve 0.5038; constant arm +0.042 vs
   still-absent); only 94 development episodes have a verified absent teammate
   at trigger and the covariate SEs are 0.20–0.25, so the magnitude is
   shrunk. The no-teammate-evidence arm uses the pooled duration curve.
4. **Limitations.** (a) Evaluation covers 3 ISO weeks in a single inspected
   block and the primary R1 lead only; week-block bootstrap has only 3 blocks
   and intervals are wide, so "significance" here is descriptive, not a
   confirmation-grade test. (b) 235 selected cases (102 authoritative) where
   the target is a second appearance ahead are excluded from the primary
   must-be-horizon-matched slice and reported only as sensitivity. (c)
   Teammate-return/absence subsets are small (29–30 authoritative). (d) The
   pre-trigger emission profile is stale by construction (decayed toward the
   prior); a reversion target closer to `all_profile` or a shrunken mixture
   weight is the natural follow-up. (e) The 8 beta/hazard parameters were
   selected on a development validation fold; the diagnostic slice was
   already inspected in Task 2 and is not confirmation evidence.

## 9. Gate recommendation (descriptive; no release)

**No release / not eligible.** Retrospective diagnostic only;
`activationAllowed=false`; diagnostic records can never qualify an arm.

**Do not advance `duration_hazard` or `constant_hazard` as standalone
challengers on this evidence.** Keep the fixed recent-workload adapter (or a
frozen II.2 robust workload arm) as the simpler eligible control. The
duration-aware transition mechanism shows the intended directional separation
from a constant hazard — more reversion at early age, more persistence at late
age, and a better outcome on verified teammate-return and late-horizon cases —
but it does not improve accuracy over the fixed workload baseline on the
primary slice, and the pre/all mixture emission is the dominant error source.
If a follow-up is desired (reviewer decision), it should: shrink or reshape the
reversion emission, fit/tune the mixture on earlier folds, and preregister a
fresh eligible origin window with more weeks and the primary lead plus a
horizon-aware lead mapping before any confirmation-grade comparison.

## 10. Reproducibility and artifacts

Commands (from repository root, `PYTHONDONTWRITEBYTECODE=1
OPENBLAS_NUM_THREADS=1 TMPDIR=/tmp model/.venv/bin/python …`):

1. `-m unittest model.test_challenger_duration` — 15 tests, OK (1.2 s).
2. `implementation/prospective-2027/part-2-task-3/build_fixtures.py` — freezes
   the development hazard fit, writes fixtures/expected (deterministic
   parameters; `generatedAtUtc` in `hazard-params.json` changes on rerun and
   therefore its hash).
3. `implementation/prospective-2027/part-2-task-3/run_diagnostic.py` — evidence
   extraction, forecasts, chunked store append (idempotent on replay), calls
   `evaluate_slices.py` and `finalize_artifacts.py`. Observed cost: evidence
   index 19.3 s; forecast loop 392 s (1,400 cases × 4 arms, single process);
   peak RSS 2,597 MB (slightly above the ~2.5 GB guidance; feasible on the
   30 GB host); store 33 MB.
4. `evaluate_slices.py` (18.7 s) and `finalize_artifacts.py` can be rerun
   independently from the frozen store/audit.

**Run timeline and `run.log`.** The forecast run at 04:07–04:16Z wrote the
complete store (5,600 records) and `transition-audit.jsonl`; its old inline
evaluation block then raised `KeyError: 'caseKey'` (it looked up the case key
at the record top level instead of `record["case"]["caseKey"]`). `run.log` is
that historical stdout/stderr, preserved unchanged; `run-log-note.md` records
the timeline. Evaluation was moved to `evaluate_slices.py` and run afterwards
from the frozen store/audit (04:25–04:38Z), then `run_diagnostic.py` was
refactored to call `evaluate_slices.py` and `finalize_artifacts.py` (current
sha256 `24692d2b…`); `finalize_artifacts.py` wrote the manifests. The
forecast chain was not re-run end-to-end during the review correction; the
store validates (`prospective_contract.validate_store`: 5,600 records, 5,600
distinct row keys, 0 conflicts, all `issued`/`retrospective_diagnostic`) and
every number in this report re-derives from the store + audit + envelope
(`evaluate_slices.py` reruns in ~19 s; the independent reviewer recomputed the
same metrics and contrasts). Re-running the current chain would reproduce the
same store/audit idempotently with the same frozen hazard parameters.

Key hashes:
- `model/challenger_duration.py` `e044d538557897d99aab2dda08af4c76f618c09030f04638438acc4cd2191a6e`
- `tests/test_challenger_duration.py` `3945fbe4500edc1ae62f2bd228d7be1b82368de4601678a1206e24557571f054`
- `hazard-params.json` (evidence and fixtures) `c5bb587223a6f9edc5ea30848cbb2d2171fdedaaf71c44e4f9f2388e74d36ad3`
- fixtures: `audit-cases.json` `d977e613…`, `expected.json` `8bcd4a35…`, `fit-episodes.json` `56e47c38…`, `prior-pool.json` `9a78697f…`
- store: 5,600 records, records sha256 `f2fe05d0c129e8ea79570d305f5e664b5e77e2758ed7cc8ebce26bd750ee552f`;
  canonical manifest hash `748847c3955d42e040870851b79979b640eff3520ca8812cbf28e50ecdaf4909`
  (carried in records and `run-summary.manifestSha256`; **hash convention:**
  this is the canonical manifest digest, not the file digest);
  `store/manifest.json` file SHA-256
  `c2452002710a061a5831af6cb7d7cc5c488c30aee8363a81488093be389c7de1`
  (recorded as `run-summary.manifestFileSha256`). Validated by
  `prospective_contract.validate_store` (0 conflicts; 5,600 distinct row keys).
- source: dataset cases `8cd323c9…`, dataset outcomes `1c732d13…`, tuning `acd01da5…`; episodes `2b0e8688…`.
- II.2: frozen params `ad6a8848…`; current module `aa7ba816…`; **run-time module sha not recorded** (prior build, pre-04:22Z edit) → composed arm non-reproducible/pending (§7). `build_robust_profile` missing-count prior behaviour differs between the run-time prior build and current `aa7ba816…`.

## 11. Open dependencies

- **II.2 composition:** available and executed as `ii2_robust_duration`
  (frozen params `ad6a8848…`) but **non-reproducible/pending**: the run used
  the prior II.2 module (pre-04:22Z; run-time sha not recorded), whose
  missing-count prior behaviour differs from current `aa7ba816…`. The
  composed arm's metrics are diagnostic-optional and not used in the gate;
  rebuilding it under the pinned current module sha is a pending dependency
  (requires re-extracting origin-known histories and re-scoring the composed
  arm; not done here). A robust-only arm is not in this store, so composition
  is not duration-isolated; the II.2 adapter's own store/scorecard remains the
  reference for robust workload alone. No composition artifact was produced
  by II.2; this module owns the composed arm.
- **Confirmation evidence:** none; this block is inspected diagnostic.
- **Fresh-origin follow-up:** required before any release consideration; the
  duration effect is too small/locally resolved here to justify advancing on
  its own.
