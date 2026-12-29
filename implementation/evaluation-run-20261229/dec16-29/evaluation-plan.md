# December 16-29, 2026 evaluation plan (frozen decisions)

**Status:** predeclared before opening any December 16-29 outcome or
scorecard. This record freezes the training cut, arm lineup, blend, and cohort
rules for the short-window evaluation requested in `plan/tasks.md`.

## Scope

Compare the released `quarter-role-closing-6` model with the direct, forest and
composed challengers and one previously evaluated frozen blend on matched
pregame cases for NBA target dates `2026-12-16` through `2026-12-29`. This is a
short-window diagnostic check, not an activation-eligible confirmation or
holdout evaluation. The existing release gates and their sample minima remain
in force.

## Training cut and frozen inputs

- **Training cutoff:** `2026-12-16T11:59:59.999999+00:00`, one microsecond
  before the first eligible test origin.
- **Conservative training label limit:** `targetDate <= 2026-12-15`. All
  training outcomes must be dated on or before December 15, and no test outcome
  may be consumed while fitting.
- **Training inputs:** the existing `pit-ml-features-2` dataset
  `data/eval/20261227/v2-diagnostic-full` (127,638 cases, 42,546 outcomes,
  target dates through 2026-12-15). The dataset is read-only and already ends
  on the training date.
- **Training input hashes:** manifest
  `3c5cc071c5e38d51290036be7872b47c962f1bae3257e01891012f1108b6d580`;
  features `3343a1d029e687d52f91e76e0db873b7ffa2d250d0052b9e046b1767925ef16d`.
- **Scoring:** Sleeper primary weights and scoring version
  `37f110a6426b573b`, identical on every arm.
- **Case weights:** the dataset case weights (`1/originsPerOutcome`) and the
  existing eligibility rules for authoritative played outcomes.

The historical feature dataset lacks corrected per-case `inputProvenance`.
This run therefore remains retrospective diagnostic evidence. Cases whose
origin-known inputs cannot be verified must be flagged and reported.

## Frozen arms and choices

1. **Released comparator:** `quarter-role-closing-6` through the
   production-equivalent released path, reconstructed at the same origins.
2. **Direct:** the predeclared gradient-boosted quantile head with settings
   from the earlier direct tuning artifact:
   `max_leaf_nodes=15`, `min_samples_leaf=80`, `max_iter=200`,
   `learning_rate=0.05`, `l2_regularization=1.0`, `early_stopping=False`,
   `random_state=20261220`, `loss=quantile`.
   Calibration is the existing earlier-block PIT block from
   `data/eval/20261227/direct-oof/diagnostic/calibration.json` (fit through
   `2026-11-23`, folds 1-6; no test or December outcomes used).
3. **Forest:** `ForestDonorCandidate` with the frozen configuration
   `nEstimators=200`, `maxDepth=10`, `minSamplesLeaf=40`,
   `maxFeatures=0.75`, `randomState=20261220`, `nJobs=2`; no retuning and no
   post-hoc calibration.
4. **Composed:** the existing composed box model built from the minutes,
   shooting and non-shooting count heads with the module defaults and
   earlier-fold dispersion calibration already used in the December 27 OOF
   run. The component heads are refit through the frozen training cut; the
   donor-discipline pool uses training outcomes through 2026-12-15 only.
5. **Frozen blend:** the previously evaluated extended 4-arm score mixture
   `direct + forest + recent + composed` with weights fit on folds 1-4 and
   frozen from `data/eval/20261227/scorecard-oof/weights.json`:
   - direct `0.43096811210011515`
   - forest `0.14314790925872772`
   - recent `0.03663165295632291`
   - composed `0.3892523256848343`
   The recent component is the existing `RecentEmpiricalBaseline` fitted on
   outcomes through the training cut. This is a score-only mixture, not a
   coherent-box ensemble.

No arm uses December 16-29 outcomes for fitting, hyperparameter selection,
calibration, mixture membership or weight fitting.

## Test eligibility

A test case is eligible only if:

- its target date is in `2026-12-16..2026-12-29`;
- its origin is strictly after the training cutoff
  `2026-12-16T11:59:59.999999+00:00` and strictly before its scheduled
  tipoff;
- its origin uses the dataset's noon-UTC lead rule with lead offsets
  `[1, 3, 7]` days.

With that rule, every `2026-12-16` horizon begins before the training freeze
and is ineligible. `2026-12-17` and `2026-12-18` have only the one-day horizon
eligible; `2026-12-19` through `2026-12-22` have the one- and three-day
horizons; `2026-12-23` through `2026-12-29` have all three horizons. Cases
outside these eligible origin/horizon combinations are reported as ineligible,
not backfilled.

The comparison uses one common case set per matched comparison. Missing arms,
missing origins and unverifiable inputs remain explicit exclusions. A
December 29 game enters the scored sample only after its official final is
verified.

## Scoring and gate reporting

Report per-arm and paired:

- matched case counts, distinct played outcomes, actual weeks covered and
  exclusions by reason;
- CRPS, median absolute error, 50%/80% interval coverage and width, and strict
  threshold Brier at `[10.6, 16.5, 19.95, 22.35]`;
- paired differences with a 2,000-replicate ISO-week-block bootstrap, seed
  `20261220`;
- separate gate status for the existing sample/evidence requirements. A
  two-week diagnostic cannot satisfy the 8-week development minimum or the
  prospective confirmation/holdout evidence requirements, so no activation
  claim may follow from it.

## Role HMM ablation (released model)

Replay the released model on the same eligible cases, origins, input
revisions, seed, scoring and calibration with:

- `role-hmm-4` enabled (normal released path), and
- the role signal disabled (the production forecast's role ablation/disabled
  path).

Record whether the HMM actually applied at each origin, count missing HMM
states and thin donor history, and retain provenance distinguishing
unavailable evidence from a deliberate ablation.

Predeclared cohorts:

- **Rookie:** no prior completed NBA game in the origin-known history.
- **Thin history:** 1-7 prior completed NBA games at the origin.
- **Established recent role change:** at least 8 prior completed games in the
  origin-known history, and the most recent detected role-change event is
  one to five player-games before the target game. A role-change event is
  either (a) a completed game with at least 24 minutes and at least 8 minutes
  above the mean of the previous five completed games, or (b) a completed
  game in which the player started while the prior eight-game start rate was
  below 0.25. Detection uses only data visible at the origin. Cases are
  grouped by forecast index 1-5 after the change.
- **One-game spike:** the most recent completed game in the origin-known
  history is a minutes-jump event (at least 24 minutes and at least 8 above
  the player's previous five-game mean).
- **Upward revision / false breakout:** for a one-game-spike case with a
  valid HMM-enabled forecast, the HMM-enabled median minutes forecast for the
  target game exceeds the prior five-game mean by at least 3 minutes. A
  false breakout is a verified played target game whose minutes are below
  the prior five-game mean plus 4. Non-played outcomes and missing finals are
  reported separately, never counted as sustained or zero-filled.

Report paired minutes MAE, fantasy-point CRPS, interval coverage/width, lag
after a documented role change, upward-revision frequency and false-breakout
rate by cohort. Sparse cohorts remain descriptive.
