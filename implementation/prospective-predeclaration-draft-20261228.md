# Draft prospective evaluation predeclaration — 2026-27 late-season comparison

**Status: DRAFT for reviewer approval. Not approved.** No prospective scored
cases have been collected, no protected outcomes have been opened for grading,
and no candidate has been frozen for release. The reviewer must approve or amend
the protocol, candidate lineup, windows and capture schedule before collection.

**Draft date:** 2026-12-28 (UTC retrieval context 2026-12-27T16:xxZ)
**League / season:** Sleeper league `1411448359499075584`, NBA 2026-27
**Baseline:** `quarter-role-closing-6` through its ordinary production-equivalent
path, canonical primary Sleeper scoring version `37f110a6426b573b`.
**Source audit:** [source coverage](evaluation-run-20261228/source-coverage-20261228.md) and
[coverage table](evaluation-run-20261228/coverage-table-20261228.md).

## 1. Why a new prospective window is proposed

The authoritative historical intersection is **0 cases** for the released model
and every challenger because origin-known roster/schedule/final/discipline/label
revisions are missing. The retrospective diagnostic exports in
`data/eval/20261227/` are development evidence only.

The original confirmation block began 2026-12-16. No frozen side-by-side
challenger captures exist for 2026-12-16 through 2026-12-27; only production
snapshots for 2026-12-16/17 were saved, and NBA completion metadata for the
elapsed games was checked without reading outcome values. The original
confirmation block therefore cannot be used as a challenger comparison. The
original final holdout (2027-02-01 through 2027-03-31) has not started and is
proposed to remain the final holdout under this plan.

If the reviewer does not accept the retrospective diagnostic development basis
or cannot approve/capture before the proposed confirmation start, this draft
must be revised and both confirmation and holdout deferred to the 2027-28
season. That fallback is specified below.

## 2. Proposed evaluation windows

The official 2026-27 schedule currently shows:

- 2027-01-04..2027-01-31: **212 games / 28 dates / 4 ISO weeks** (ISO weeks 1-4
  of 2027), sufficient scheduled volume for a confirmation minimum of 200
  distinct outcomes and 4 weeks.
- 2027-02-01..2027-03-31: **401 games / 53 dates / 9 ISO weeks** (weeks 5-13),
  sufficient scheduled volume for the untouched holdout minimum.
- 2026-12-28..2027-01-03 is currently scheduled for 55 games but is proposed to
  be excluded to avoid a mixed approval-dependent window.

Proposed blocks:

| Block | Proposed window | Minimum sample | Status |
|---|---|---:|---|
| New confirmation | 2027-01-04..2027-01-31 | >=200 distinct matched played outcomes over >=4 ISO weeks | Requires reviewer approval before 2027-01-04 and live paired capture by the first eligible origin |
| Final holdout | 2027-02-01..2027-03-31 (preserved) | >=200 distinct outcomes over >=4 ISO weeks | Untouched unless the reviewer accepts a documented replacement |

The original confirmation dates 2026-12-16 through 2027-01-03 are excluded from
this challenger comparison. They may be analyzed later only as a retrospective
released-model diagnostic unless the reviewer supplies contemporaneous frozen
candidate captures for those dates.

**Fallback if the proposed confirmation start is missed:** defer to the 2027-28
regular season and submit exact dates in a revised predeclaration before any
collection. Do not use the current season's partial confirmation or holdout
after it has been opened for another purpose.

**Approval condition:** the reviewer must approve the protocol change, candidate
lineup, capture start, and the use of the original holdout dates. Approval must
be recorded before collecting the first scored case.

## 3. Candidate lineup (proposed starting lineup)

All challenger fits are frozen at the fold-6 static cutoff
`2026-10-22T11:59:59.999999Z` (training targetDate <= 2026-10-21). They will not
be refit during confirmation or holdout. The existing v2 OOF artifacts are
available in `data/eval/20261227/`; final hashes will be recorded in the review
freeze manifest.

| Arm | Suggested identifier/version | Representation | Frozen configuration / weights |
|---|---|---|---|
| Released model | `quarter-role-closing-6` | Production ordinary forecast | Production-equivalent path; all rolling/calibrated components as ordinarily selected at each origin |
| Direct head | `direct_gbdt_score_quantile` / `part2-task2-direct-quantile-2` | Score-only, 23-quantile grid | 15 leaves, 80 min leaf, 200 iterations, lr 0.05, l2 1.0, seed 20261220; fold-6 artifact and earlier-only calibration |
| Forest head | `forest_historical_box_score_simulator` / `part2-task3-forest-weighted-box-lines-2` | Coherent 16-field box lines | 200 trees, depth 10, leaf 40, max features 0.75, seed 20261220; fold-6 artifact |
| Composed head | proposed `part2-task7-composed-prospective-1` | Coherent 16-field box lines with aligned minutes | Minutes + shooting + counts fold-6 component artifacts; role/minutes-matched earlier complete-discipline donors; deterministic donor stream |
| Score mixture (base) | proposed `score-mixture-direct-forest-recent-v1` | Score-only mixture of direct/forest/recent draws | Fold 1-4 weights: direct `0.7146371842869518`, forest `0.21888674290046467`, recent `0.06647607281258344` |
| Score mixture (extended) | proposed `score-mixture-four-arm-v1` | Score-only mixture of direct/forest/recent/composed draws | Fold 1-4 weights: direct `0.43096811210011515`, forest `0.14314790925872772`, recent `0.03663165295632291`, composed `0.3892523256848343` |
| Coherent-box mixture | proposed `box-mixture-forest-composed-v1` | Mixture of forest/composed complete lines | Fold 1-4 weights: forest `0.36832957266990635`, composed `0.6316704273300936` |

The recent-empirical arm is a diagnostic reference, not the released production
model. The released model is always a separate comparator arm and is not
represented as the recent-empirical baseline. All arms must be captured at the
same case, origin, scoring version, seed and game/player identity.

If the reviewer prefers a smaller starting lineup, the minimum proposed arms are
the released model, direct head, forest head, composed head, and the base score
mixture; the extended score and box mixtures are optional challengers. The
reviewer may remove any arm; adding a new arm after approval requires a protocol
amendment before opening scored cases.

### Evidence currently supporting the proposed lineup

All of the following are retrospective diagnostics (not authoritative and not
release evidence):

- Completed development folds 5-6 common universe: 12,050 cases, 4,057
  outcomes, 7 ISO weeks. CRPS: direct `3.289394`, forest `3.268076`, composed
  `3.254636`, recent reference `3.775836`, frozen four-arm score mixture
  `3.231504`, frozen forest+composed coherent-box mixture `3.222759`.
- On the 1,268-case cohort's apples-to-apples authoritative subset (786 cases,
  7 ISO weeks), CRPS against the released diagnostic comparator:
  comparator `3.344511`, direct `3.376087`, forest `3.350040`, composed
  `3.342381`, base three-arm score mixture `3.344957`, extended four-arm score
  mixture `3.319669`, coherent-box mixture `3.308397`. The box mixture has the
  best point estimate, but its paired CRPS difference is `-0.036114` with 95%
  CI `[-0.133192, +0.049844]`; no arm has a lower-CI upper endpoint below zero,
  the comparator is non-authoritative, and the cohort has only 7 ISO weeks.

The coherent-box mixture is therefore the lead proposed challenger for the
freeze, with the extended four-arm score mixture as the secondary score-only
challenger and the individual arms retained for attribution and ablations. The
reviewer may select a smaller or different lineup.

## 4. Eligible population and game set

- **Universe:** all NBA players in the canonical player metadata with an
  origin-known team assignment and a scheduled regular-season game in the
  window. Do not select cases using outcomes.
- **Separate report:** coverage on the user's Sleeper roster (league
  `1411448359499075584`) will be reported separately from the league-wide
  eligible population.
- **Games:** NBA regular-season games only, using canonical game IDs and the
  latest official schedule revision known at the forecast origin. Exclude
  preseason, All-Star and playoff games. Postponed games scheduled before the
  origin are retained with an exclusion reason if they do not occur; games
  rescheduled after capture are handled with the original capture preserved and
  the final game identity checked.
- **Forecast origins:** capture at two predeclared pre-tip horizons:
  - `H24`: approximately 24 hours before scheduled tipoff (±30 minutes
    operationally allowed; actual issuance time recorded).
  - `H2`: approximately 2 hours before scheduled tipoff (±15 minutes
    operationally allowed; actual issuance time recorded).
  The actual publication timestamp is the case origin. A capture is eligible
  only if it is published before the scheduled tipoff and all input data used
  are known at that origin.
- **Repeated origins:** if both horizons are available for an outcome, each
  eligible origin receives weight `1 / n_outcomes_origins`, so the per-outcome
  total weight is 1. Report both horizons and the pooled weighted result.
- **Availability and official status:** apply the official NBA status policy to
  all arms. Official Doubtful/Out is the existing external zero override; do not
  invent a played-game line for it. Unknown/unavailable status is recorded with
  a reason; conditional-on-playing metrics use verified played outcomes, while
  end-to-end metrics include the declared fallback/zero policy separately.
- **Role/form/absence/closing:** feature ablations and Part I challengers are not
  activated by this predeclaration; they remain pending their own predeclared
  evidence gates.

## 5. Capture and publication rules

A reproducible capture run must, for each origin:

1. Read the official schedule revision and team/player roster state known at the
   origin; save raw schedule, injury-report, roster and source metadata with
   retrieval time, any independently supported publication time, URL and
   SHA-256. Never backdate a later observation.
2. Use the latest known finals/box scores strictly before the origin. Do not use
   target-game outcomes. Record the maximum input availability and revision
   identity per source.
3. Call the released model through its ordinary production-equivalent path and
   generate every approved challenger distribution for the same
   canonical case IDs, seeds, scoring weights and draw count (320).
4. Persist released and challenger distributions side by side before tipoff,
   with actual issuance timestamp, model/code hashes, source bundle hash,
   calibration disposition, coverage status, fallback flags, and forecast
   coverage for each arm.
5. Record `requested / eligible / predicted / fallback / unavailable` counts and
   reason codes. Missing forecasts are retained in the manifest and never
   silently replaced by a different model. A fixed fallback is allowed only
   where an arm's approved serving policy defines one.
6. Write a per-origin manifest and append-only index. Do not update or overwrite
   a previously published origin. Late, duplicated or post-tip publications are
   flagged and ineligible.

No scored outcome values are read during confirmation or holdout capture for
tuning or candidate selection. After the reviewer opens a block, grade against
verified finals using the same canonical game/player/origin identities.

## 6. Scoring, thresholds and uncertainty

- Scoring: exact Sleeper primary weights including all active bonuses
  (`pts`, rebounds, assists, steals, blocks, turnovers, fg attempts/misses,
  threes, double/triple-double and 40/50-point bonuses, technical/flagrant
  fouls as configured); official Doubtful/Out zero; strict Lock-In
  `FPTS > scoreToBeat` (ties do not beat).
- Primary distribution score: paired mean CRPS on the common matched played
  outcomes.
- Report median MAE, quantile pinball at 0.10/0.50/0.90, empirical 50%/80%
  interval coverage and width, strict-threshold Brier and reliability at the
  frozen grid `[10.6, 16.5, 19.95, 22.35]` (strict `>`).
- Paired differences: fixed week-block bootstrap, 2,000 replicates, seed
  `20261220`; report 95% intervals and upper endpoints. Use ISO week blocks for
  the bootstrap and reported week counts, matching the existing gate code.
- Lead-time strata: H24 and H2; report counts and results for each, plus any
  allowed subgroup (role, history, minutes, schedule) with at least 50 distinct
  outcomes and 4 ISO weeks. Smaller cells are descriptive only.
- Lock-In secondary evidence: only independently evidenced contemporaneous
  decisions with decision time, eligible game set and score to beat count.
  If none are recorded in the window, Lock-In Brier/calibration gates remain
  pending and no activation is allowed. Do not fabricate decisions from
  retrospective simulations.

## 7. Sample minimums and existing gates

Apply the existing release gates unchanged:

- Development: at least 500 distinct matched played outcomes over at least 8
  distinct NBA game weeks (the existing gate implementation counts ISO week
  blocks; the prospective proposal will report both ISO and NBA weeks).
- Confirmation: at least 200 distinct matched played outcomes over at least 4
  weeks.
- Holdout: same minimums as confirmation.

Every primary gate must pass: at least 1% paired mean CRPS improvement versus
the released model; mean strict-Brier deterioration no greater than +0.001
across the frozen threshold grid; 50%/80% coverage error no worse than 2
percentage points at either interval; and the upper endpoint of the 95% paired
week-block bootstrap CRPS-difference interval below zero. All secondary gates,
including median MAE, pinball relative deterioration, per-threshold Brier,
Lock-In odds Brier/mean calibration error and worst subgroup results, must pass
as well. Candidate weights, calibration and hyperparameters are frozen from
earlier folds and development only; no confirmation/holdout tuning is allowed.

The retrospective diagnostic development evidence (folds 1-6 plus Dec 1-15) is
proposed as the candidate-selection/development basis, with the caveat that it
is not authoritative point-in-time evidence. If the reviewer requires an
authoritative prospective development block instead, this predeclaration must be
revised to add a new prospective development window before confirmation; the
proposed 2026-27 confirmation/holdout dates cannot then be used without a new
predeclaration.

## 8. Exclusions and fallbacks

- No case is imputed as a zero for a missing NBA outcome.
- Missing/unavailable challenger distributions are counted by reason and excluded
  from paired quality metrics; the anchored end-to-end view reports them under
  the arm's approved fallback policy only.
- Official Doubtful/Out zero distributions are reported separately from
  conditional-on-playing accuracy.
- Postponed/cancelled games, schedule revisions that invalidate origin
  evidence, late publications, missing canonical identity, inconsistent scoring
  version, or any outcome overlap are excluded with reason codes.
- Source or parser failures are recorded, not converted into synthetic cases.

## 9. Reviewer decisions required before collection

1. Approve the provisional protocol change: exclude 2026-12-16..2027-01-03
   from the challenger comparison and use 2027-01-04..2027-01-31 as new
   confirmation, with 2027-02-01..2027-03-31 as the holdout.
2. Approve the proposed starting lineup and remove or add arms. If added later,
   require a new predeclaration before opening scored data.
3. Decide whether the retrospective diagnostic development evidence is enough to
   freeze the proposed candidates, or require a new prospective development
   block. The latter delays confirmation/holdout to a revised window.
4. Approve the capture schedule (H24 and H2), the source bundle, the grader and
   the isolated-copy storage location before the first origin.
5. Approve the Lock-In collection procedure or explicitly record that Lock-In
   gates remain pending. No activation can occur without it.

After approval, the execution agent will freeze the exact artifact hashes and
capture manifest, prepare the isolated copy and dry-run the capture/grading
workflow with fixtures before the first scored origin. The reviewer remains the
owner of the release-gate decision and any serving activation; this draft makes
no activation claim.
