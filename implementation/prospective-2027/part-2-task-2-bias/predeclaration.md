# Part II Task 2 — predeclaration (signed median bias + conditional center adjustment)

- **Created:** 2027-01-01T15:23:02Z (UTC), before any evaluation-block outcome was
  opened; machine-readable source of truth is
  [predeclaration.json](predeclaration.json) (SHA-256
  `bee37872a770c913fc29b101334b0bed47228d28eb4f32c1ec369f43221990d8`).
- **Owner:** Task 2 agent (`ii2-bias`), shared task board `task-1`.
- **Evidence role:** `bounded_retrospective_diagnostic`, `activationAllowed=false`,
  `diagnostic=true`. No raw-data workspace exists in this checkout
  (`model/subagent_work/data` is a broken symlink; no `data/` SQLite/replay DB,
  prior pool or Task 2 `predictions-merged.npz`). No data is fabricated or
  downloaded. Base draws are the retained `hmm_current` simulator-core draws from
  Part II.4; the full calibrated serving path (`quarter-role-closing-6`) is not
  reconstructible and is **not** evaluated. All three slices were already
  inspected by Part II.4; no fresh prospective outcomes exist.

## Chronology and fit/evaluation split

| Slice | Targets | ISO weeks | Cases / outcomes / usable base | Role |
|---|---|---|---|---|
| `fit` | 2026-03-20..2026-03-29 | 2026-W12..W13 | 2,328 / 776 / 2,308 | recurrence check + adjustment fit only |
| `confirmation_late` | 2026-04-05..2026-04-15 | 2026-W14..W15 | 960 / 320 / 952 | earlier block for recurrence check; intermediate diagnostic only; never fit/tuned |
| `diagnostic_repeat` | 2026-12-16..2026-12-28 | 2026-W51..W53 | 960 / 320 / 960 | later evaluation block; opened once after predeclaration and frozen fit; never fit/tuned |

Task 4 cases (verified-played authoritative outcomes only; 0 DNP, 0 provisional)
provide the cohort, base draws and actuals; Task 2 case records (joined
`legacyCaseId == caseId`, 100%) provide origin-known context labels; Task 2
outcomes (joined `targetDate|gameId|playerId`, verified played only) provide
pre-origin histories and box counts. Outcomes after an origin never enter a
forecast or arm.

## Arms

1. `released_simulator_core` — retained `hmm_current` base draws (`baseScores` /
   `baseMinutes` P50 and mean); usable cases only. Label: simulator core, not
   the full `quarter-role-closing-6` serving path.
2. `season_to_date_median` — per-player median of verified played games in the
   current season strictly before the origin day (`targetDate < origin[:10]`),
   FPTS from the Task 2 outcome box score under reproduced `PRIMARY_WEIGHTS`,
   minutes from outcome `minutes`. Fallback: prior-season verified played median
   through the origin (flag `fallback`), else `unavailable`. No zero-filled DNP
   rows. Full-cohort availability/fallback counts reported separately.
3. `recent_workload` — retained frozen Task 2 arm: Task 8 diagnostic store
   (`task2-retained:recent_workload`) primary, Part II.2 store
   (`task2-retained-recent_workload-1`) secondary parity, matched on `caseKey`,
   union availability, P50/mean from its 320 draws.
4. `conditional_center_adjustment` — attempted **only** if the recurrence gate
   below passes on `fit` + `confirmation_late`; evaluated alone against raw,
   independently of Task 1 dispersion. Additive `deltaMin` and `deltaRate`
   (opportunity `fga + 0.44*fta + ast`) applied to raw draws at verified role
   shifts (`roleChange` true, known `roleDirection`), conversion fixed per draw,
   minutes bounds `[0.5, 58.0]`, coherent integer lines, exact league rescoring,
   bit-for-bit identity when unadjusted.

## Weighting and uncertainty

Each distinct outcome carries total weight 1; per-case weight = `1/n_leads`
(1/3 with R1/R3/R7). Report cases, distinct outcomes, weight sum and ISO weeks,
plus R1-only sensitivity. Paired uncertainty: ISO-week block bootstrap, 2,000
replicates, seed `20261220`; contrasts only on matched cases/seeds.

## Conditional recurrence/magnitude rule (earlier blocks only)

Target cohort: usable cases with `roleChange=true` and `roleDirection` in
{`expansion`, `contraction`}. Channels: minutes bias
(`actualMinutes − raw P50`), opportunity-rate bias
(`actualOpp/actualMinutes − raw rate P50`), FPTS bias (`actualFpts − raw P50`).
A channel recurs iff: (R1) fit-pooled and confirmation-pooled weighted signed
median biases are nonzero and same sign; (R2) all four earlier ISO-week blocks
(W12, W13, W14, W15) have that same sign; (R3) pooled combined |bias| ≥
thresholds (minutes 0.25, opportunity rate 0.05/min, FPTS 0.25); (R4) fit
role-shift cohort ≥ 100 distinct outcomes and confirmation role-shift cohort
≥ 60. Attempt gate: **all three** channels recur. Otherwise no adjustment arm
is forced; report evidence-insufficient.

## Fit rule (only if attempt gate passes)

On `fit` role-shift cases per channel `c` and direction `d`: raw bias
`b_{c,d}`, pooled bias `b_c`, weight sum `n_d` (distinct outcomes). Shrink
toward pooled: `w_d = n_d/(n_d+50)` when `n_d ≥ 20` else 0 (k = 50 distinct
outcomes); `delta_{c,d} = w_d·b_{c,d} + (1−w_d)·b_c`; caps
`deltaMin ∈ [−6, +6]` min, `deltaRate ∈ [−0.20, +0.20]` opp/min. Fit and frozen
(hashed) before `diagnostic_repeat` is opened; no tuning on
`confirmation_late` or `diagnostic_repeat`.

## Decision gates

- `activationAllowed=false` for every arm; no serving/dashboard/protocol/main-DB
  change. Fresh-evidence claim remains open: `diagnostic_repeat` has 320 outcomes
  over 3 weeks, below project confirmation (≥200 outcomes/≥4 weeks) and
  development (≥500/≥8) minima, and all slices are inspected.
- Bias scorecard is descriptive only; no arm activated.
- If the attempt gate passes, the frozen adjustment is recommended at most as a
  control/candidate for a future predeclared prospective test only if D1–D7 all
  hold: D1 recurrence; D2 on `diagnostic_repeat` the paired ISO-week bootstrap
  (2,000 reps, seed `20261220`) oriented improvement `|raw bias| − |adjusted
  bias|` has point > 0 and 95% CI lower bound > 0 for minutes and
  opportunity-rate (and FPTS signed median error moves the same direction);
  D3 full-cohort FPTS CRPS relative point change ≤ +0.5% and upper 95% CI
  ≤ +1.0% of raw; D4 coverage |Δ| ≤ 2 pp at 50%/80%, Brier Δ ≤ +0.001;
  D5 identity/bounds/coherence/rescoring/conversion/median-drift audits pass;
  D6 eligible cohort ≥ 50 outcomes and ≥ 3 weeks; D7 chronology/seed audit.
  Any failure ⇒ do not advance; report exact failure.
