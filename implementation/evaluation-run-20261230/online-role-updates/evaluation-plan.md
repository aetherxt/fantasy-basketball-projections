# Online role update backtest (Task 2): frozen evaluation plan

**Status:** predeclared before opening confirmation, final-validation or
diagnostic outcomes for any Task 2 candidate. Development outcomes are used
only for the tuning rules below. This is a retrospective, non-authoritative
comparison of online role-update candidates against the current role HMM and
simple references; no activation claim may follow from it.

The plan freezes evaluation dates, source/cohort coverage rules, candidate
definitions, fallback policy, tuning grids, metrics, sample minima and
acceptance criteria. Numeric settings selected on the development block are
written to `freeze.json` before confirmation outcomes are scored.

## Data source and provenance

- Source database: `data/eval/20261229/dec16-29/working/coverage.sqlite3`
  (read-only), the captured replay copy with 1,708 regular-season games dated
  2025-10-21 through 2026-12-28, 45,075 final appearance rows, 1,258 archived
  injury-report editions (1,257 `NBA_INJURY_REPORT_ARCHIVE` + 1 live edition)
  and 2,460 final-coverage rows.
- Case dataset: `data/eval/20261230/online-role-updates/dataset` built with
  `python -m model ml build-features --db <source> --start
  2025-10-21 --end 2026-12-28 --scoring primary --origins 3`. It contains
  45,075 outcomes and 135,225 cases (`targetDate - {1,3,7}` days at 12:00 UTC).
  Case IDs, outcome IDs and seeds follow the shared contract; each outcome has
  three lead origins and case weight `1/3`.
- Primary scoring: Sleeper league `1411448359499075584`, scoring version
  `37f110a6426b573b`, weights as recorded in the dataset manifest. Case
  weights are `1/3`; repeated origins are collapsed by case weighting.
- Lifetime/known-source limitations (verified before freezing):
  - Appearance rows dated before 2026-12-16 resolve through legacy blank
    `known_from` revision bodies. They are available by date cutoff but are not
    a verified original ingestion vintage. Team rows, schedule revisions and
    scoring snapshots have the same limitation. `career-start` identity is
    verified separately from archived NBA.com player bio pages
    (`player-bios/`, fetched 2026-12-30, used only for cohort labels).
  - Archived injury editions carry the original publication time
    (`published_at`) but all were observed on 2026-12-29. Strict origin
    availability therefore has no injury evidence before 2026-12-29;
    injury-return cohort labels use publication-timed archive reports only
    and are explicitly labelled non-strict. Forecast arms do not use injury
    status inputs (all arms assume the player plays; outcomes are graded
    conditional on verified played appearances).
  - Archived origin histories before 2026-12-16 do not contain `starter`.
    Role-expansion triggers for the broad blocks use minutes and per-minute
    opportunity changes; starter-based triggers are reported only in the
    2026-12-16..2026-12-28 diagnostic block where starter evidence exists.
  - No `role_events` rows exist. "Documented" role changes are unavailable;
    previously observed minutes/opportunity changes define the role cohort.
  - Calibration artifacts and origin scoring snapshots exist only from
    2026-12-16. All arms therefore use a common uncalibrated simulation
    configuration for the broad blocks; the ordinary released production
    comparator from the December 16-29 run is reported separately as a
    non-paired production reference for the diagnostic repeat.

## Chronological blocks

All target dates are inclusive in UTC and use the dataset's three noon-UTC
lead origins. The prior-pool fit cutoff for each block is the earliest origin
in that block; histories available at that origin are strictly earlier than
the block's first target.

| Block | Target dates | Earliest origin / prior-pool fit | Purpose |
| --- | --- | --- | --- |
| Warm-up | 2025-10-21..2025-11-21 | n/a | Seed histories and donor pools only; never scored |
| Development | 2025-11-22..2026-01-15 | 2025-11-15T12:00:00Z | Tune candidate settings and dispersion factor |
| Confirmation | 2026-01-16..2026-04-15 | 2026-01-09T12:00:00Z | Frozen paired comparison |
| Final validation | 2026-10-21..2026-12-15 | 2026-10-14T12:00:00Z | Frozen paired comparison, later season |
| Diagnostic repeat | 2026-12-16..2026-12-28 | 2026-12-09T12:00:00Z | Previously inspected December window; diagnostic only |

A case is eligible when its target date is in a scored block and its origin is
one of the three noon-UTC lead origins strictly before the target date. All
eligible outcomes are retained for coverage reporting, including verified
DNPs, missing/unverified finals and provisional-played outcomes. Accuracy
metrics use authoritative played outcomes only (`verified_played` plus
authoritative scoring with verified discipline evidence). Provisional played
outcomes are reported separately and never enter authoritative accuracy.
Non-played outcomes are excluded from conditional-on-playing accuracy, never
zero-filled.

## Arms

All arms use 320 draws, the same case seed, the same league scorer,
`historicalWeight=0`, no matchup/closing/calibration adjustment, and the same
Gamma–Poisson count support for `oreb, dreb, ast, stl, blk, tov`. The shared
simulation configuration is `{"historicalWeight": 0.0, "matchupEnabled":
false, "countStats": ["oreb","dreb","ast","stl","blk","tov"],
"boxScoreCountStats": []}`, passed as the model arm configuration. This holds
the long-term game simulator, scoring rules and draw budget constant so
differences measure the role/workload/opportunity inputs.

1. **`hmm_current`** — current serving model core (`quarter-role-closing-6`)
   with `role-hmm-4` enabled and role priors prefix-fitted strictly at each
   origin (common simulation configuration, uncalibrated, no context/closing,
   no injury status). This is the current role HMM path under the common
   configuration; it is not the full production serving path.
2. **`hmm_role_off`** — the same arm with the role signal disabled
   (`include_role=false`), preserving every other input. Control for the
   effect of the current role signal.
3. **`hmm_dispersion`** — `hmm_current` draws with a symmetric workload
   dispersion transform applied at the final draw stage: for each draw,
   `m' = clip(c + d * (m - c), 0.5, 58)` where `c` is the case's median base
   minutes and `d` is a single pooled factor fitted on development. Chance
   positions are re-simulated conditionally on `m'` from the same profile
   rates, conversion and count parameters, and the whole line is rescored.
   Role probabilities and central minutes are retained except for the
   dispersion transform; no role or donor-weight change is made.
4. **`recent_workload`** — simple reference: calendar-time EWMA of played
   minutes with shrinkage to a long-run personal/league prior, separate
   half-lives for minutes, per-minute opportunity rates and conversion, and a
   development-fitted residual scale. No role HMM, no cohort pooling beyond
   the long-run shrinkage.
5. **`pooled_fixed`** — fixed prior. The starting prior is the block-start
   pooled role/league prior; for verified true rookies in the debut/early
   cohort it is a pooled verified-rookie prior built from true rookies' first
   10 career appearances before the block fit cutoff (fallback to the league
   pool if fewer than 200 rows). Personal state is frozen at the case's
   anchor: career start for debut/early rookies, last played game before the
   absence for injury returns, last played game before the trigger event for
   expanded/contracted-role cases, otherwise the block's prior-pool cutoff.
   No verified appearances after the anchor are used.
6. **`online_update`** — the same starting prior and hyperparameters as
   `pooled_fixed`, with minutes, per-minute attempts/counts and conversion
   updated after every verified appearance strictly before the forecast
   origin. Minutes use a calendar-time EWMA shrunk to the starting prior;
   attempts and counting stats use Gamma–Poisson posterior rates weighted by
   verified exposure; shooting conversion uses a Beta–Binomial posterior with
   its own slower half-life. DNPs contribute no minutes, attempts or makes;
   a played zero-attempt game contributes exposure and zero attempts, not a
   conversion trial; missing attempts contribute no likelihood for that
   channel. Injury returns retain the longer-run pre-absence rates (half-life
   multiplier 3.0) and start with a wider minutes distribution
   (`returnExtraSigma=2.5` minutes, decaying by 0.6 per post-return verified
   appearance); debut/early rookies start from the pooled rookie prior and
   update after each verified appearance.

`hmm_dispersion` is the only arm that post-processes the current model's
draws; `recent_workload`, `pooled_fixed` and `online_update` build alternative
profiles and run them through the same `model.forecast` simulator. The
`pooled_fixed` vs `online_update` pair shares the identical starting prior and
tuning; their difference measures online learning.

## Cohort definitions (frozen)

Cohorts may overlap; overlaps and distinct counts are reported explicitly.

- **Rookie/debut** — NBA.com player bio evidence verifies `firstSeasonYear`;
  a player is a true rookie when `firstSeasonYear == seasonYear(target)`.
  Prior appearances are counted from origin-known played histories. Debut:
  zero prior verified appearances. Early buckets: 1, 2, 3, 4 and 5 prior
  verified appearances. `sustainedOpeningStart` (analysis-only subgroup
  labelled from later outcomes): the player started at least 3 of their first
  5 verified played appearances. Eligible cases are all true-rookie cases in
  the block; missing/fallback forecasts are counted against the full eligible
  cohort.
- **Injury return** — from archived injury report editions (publication times,
  positive Out/Doubtful rows only) joined to team game calendars and verified
  participation. An absence run is a maximal sequence of team games where the
  player did not play and each game has an Out/Doubtful report published
  before that game; runs shorter than 1 game are ignored and a return must
  occur within 10 team games. Absence-length buckets: 1, 2–3, 4–7, 8+ missed
  team games. Horizons: return game (h0) and the next five verified played
  appearances (h1–h5); intervening team-game DNPs and missing/fallback
  forecasts are reported. Report-gap/ambiguous cases are counted separately
  and remain descriptive.
- **Expanded or contracted role** — established players with at least 8 prior
  verified played appearances at the origin. Triggers computed from
  origin-known histories (played rows only): `minutes_jump_up` (prior-5 mean
  minutes ≥12, minutes ≥24 and ≥ prior-5 mean + 10), `minutes_jump_down`
  (prior-5 mean minutes ≥24, minutes ≤18 and ≤ prior-5 mean − 10),
  `opportunity_jump_up` (prior-8 mean `fga + 0.44*fta + ast` ≥6, minutes ≥15,
  `(fga + 0.44*fta + ast)/min` ≥ prior-8 mean rate × 1.50 and
  `fga + 0.44*fta + ast` ≥ prior-8 mean + 3),
  `opportunity_jump_down` (prior-8 mean opportunities ≥8, minutes ≥10, the
  same rate ≤ prior-8 mean rate × 0.60 and
  `fga + 0.44*fta + ast` ≤ prior-8 mean − 3), plus
  `starter_change` only where starter evidence exists. A case is
  in the role cohort when its origin-known history has a trigger event 1–5
  player-games before the target (the Dec role-change index rule). Direction
  is the latest trigger's direction (expansion/contraction).
- **Controls** — control flags use the most recent completed played game in
  the origin-known history: `oneGameSpike` (most recent completed played game is a
  minutes jump: ≥24 and ≥ prior-5 mean + 8); `overtimeTrigger` (trigger game
  had overtime); `hotShootingTrigger` (trigger game `fg3m ≥ 4` or `fga ≥ 10`
  and `fgm/fga ≥ 0.65`); `teammateAbsenceOpening` (a teammate with prior-5
  mean ≥28 minutes was DNP in the trigger game). These are reported as
  control event groups and also flagged inside the role/rookie cohorts.
- **Stable role / all eligible** — `stableRole` excludes early-rookie,
  return-horizon and role-trigger cases and one-game spikes; all eligible
  authoritative played outcomes are reported as the pooled regression view.

Fold and cohort outcomes stay together: all origins of one outcome use the
same target-date ISO week and case weight; no outcome is split across blocks.

## Tuning rules (development block only)

Tuning uses development authoritative played outcomes with case weights; it
never uses confirmation/final-validation outcomes.

- **`pooled_fixed`/`online_update`**: minutes grid `h_min ∈ {7,14,21,28,45}`
  days, `n_min ∈ {2,4,6,8,12,16}` pseudo-games; selected by weighted minutes
  MAE of the point estimate, tie-break weighted RMSE then larger `h_min`.
  Opportunity grid `h_rate ∈ {14,21,28,45,60}` days, `e0_rate ∈
  {60,90,120,180,240}` minutes; selected by weighted summed Poisson deviance
  over `fga2,fga3,fta,ast,oreb,dreb,stl,blk,tov`, tie-break smaller `h_rate`.
  Conversion grid `h_conv ∈ {120,300,1000}` days, `a0_conv ∈ {25,50,100}`
  attempts; selected by weighted summed Beta–Binomial negative log-likelihood
  over `fg2,fg3,ft`. Residual scale grid `s0 ∈ {2,3,4,5,6}`,
  `s1 ∈ {5,10,15,20,25,30}` with `sigma = sqrt(s0^2 + s1^2/(E_eff+n_min))`,
  selected by weighted Gaussian negative log-likelihood of minutes residuals.
  Return settings are fixed at 3.0 / 2.5 / 0.6 as above.
- **`recent_workload`**: minutes grid `h_ref ∈ {7,14,21,28,45}`,
  `n_ref ∈ {1,2,4,6,8}`; opportunity grid `h_rate_ref ∈ {7,14,28,45}`,
  `e0_ref ∈ {15,30,60,120}` minutes; conversion grid `h_conv_ref ∈
  {120,300,1000}`, `a0_conv_ref ∈ {10,25,50}` attempts; residual grid
  `s0_ref ∈ {2,3,4,5,6}`, `s1_ref ∈ {5,10,15,20,25,30}`. The same respective
  deviance/MAE/NLL objectives are used. Long-run personal prior shrinkage is
  fixed at `h_long=365` days, 4 pseudo-games for minutes, 120 prior minutes
  for rates and 50 prior attempts for conversion.
- **`hmm_dispersion`**: factor grid `d ∈ {1.00,1.05,...,1.60}` selected on
  development `hmm_current` draws by lowest sum of weighted FPTS CRPS and
  weighted minutes CRPS; tie-break lower weighted FPTS Brier.
- Selected values, source/plan/script hashes and `confirmationOutcomesOpened:
  false` are written to `freeze.json` before any confirmation case is scored.
  An unsuccessful or null tuning result is retained as such.

## Metrics and paired uncertainty

Per arm on its own present set and on the common matched set:

- FPTS CRPS, FPTS median MAE, 50% and 80% interval coverage and width,
  strict-threshold Brier score at `[10.6, 16.5, 19.95, 22.35]` with strict
  `FPTS > threshold` and their mean;
- minutes median MAE, minutes 50%/80% coverage and width;
- opportunity error: weighted median absolute error for `fga`, `fg3a`, `fta`,
  `ast` and the per-minute error for those channels over verified positive
  minutes, with the denominator stated;
- case/outcome/week counts, arm-present, fallback and unavailable counts and
  reasons, by cohort and block.

Paired differences use the same common matched cases, ISO-week blocks of
target date, 2,000 bootstrap replicates, seed `20261220`, and case weights.
A player-cluster bootstrap (same seed/replicates, resampling whole player IDs)
is reported as a sensitivity check for the primary contrast. Cohort counts and
denominators are reported for each block; no repeated origins are treated as
independent outcomes.

## Early response and false alarms

- **Role expansion/contraction**: using the primary 1-day lead cases, the
  first five eligible target-game forecasts whose origin knows the trigger.
  Forecast movement is measured relative to the pre-trigger trailing baseline
  (prior-5 mean minutes; for opportunity triggers the prior-8 mean
  opportunities `fga+0.44*fta+ast` and FPTS). Movement criterion for
  expansion: median minutes ≥ trailing minutes + 2.0, or for opportunity
  triggers mean opportunities ≥ trailing + 2.0; contraction uses symmetric
  −2.0/−2.0 thresholds. `updatesToCriterion` is the first horizon 1–5 meeting
  the criterion; cases not meeting it by horizon 5 or with fewer than five
  eligible forecasts are censored and reported separately, never treated as
  failures. Elapsed days from trigger to the criterion origin are reported.
- **Debut/early rookies**: response is measured relative to the fixed rookie
  prior forecast; criterion is online median minutes ≥ fixed-prior median
  minutes + 2.0 in early buckets 1–5; `updatesToCriterion` is the first
  prior-appearance bucket meeting it (censoring as above). Sustained opening
  workload vs one-game spikes is reported for the full cohort and the
  predeclared sustained-start subgroup.
- **Injury returns**: response from h0 to h5 relative to the fixed return
  prior; criterion is online median minutes ≥ fixed median + 2.0 or online
  median FPTS ≥ fixed median + 1.5; horizons and censoring reported.
- **False breakout / overreaction**: case-level upward revision is an arm's
  median forecast minutes ≥ pre-trigger trailing mean + 3.0 (or for
  opportunity triggers mean opportunities ≥ trailing + 2.0); a false breakout
  is a verified played target outcome with minutes below trailing mean + 4.0
  (or opportunities below trailing + 2.0). Episode-level overreaction uses
  the same trigger episodes: among expansion episodes with any upward
  revision, a false positive is a non-sustained follow-up (next five played
  games mean minutes < trailing mean + 4.0, or opportunity rate < trailing
  × 1.15); follow-up with fewer than 3 played games is incomplete/censored.
  Controls (one-game spike, overtime, hot shooting, teammate absence) report
  the same upward-revision and false-breakout rates; a control rate per
  eligible no-change event is reported. Missing/DNP outcomes are reported
  separately and never treated as sustained or zero.

## Sample minima, acceptance criteria and decision rule

- **Primary block evidence**: at least 500 distinct authoritative played
  outcomes over at least 8 ISO weeks in each of confirmation and final
  validation. Cohorts require at least 50 distinct authoritative played
  outcomes over at least 4 ISO weeks; debut/early claims require at least 20
  distinct authoritative outcomes across at least 2 verified draft/rookie
  seasons. Smaller cohorts are descriptive only.
- **A candidate earns a larger prospective test only if, on both confirmation
  and final validation blocks** (sample minima met), it satisfies all of:
  1. mean FPTS CRPS improves by at least 1.0% relative to `hmm_current` and
     the paired 95% week-block bootstrap upper bound of the CRPS difference
     is below zero;
  2. mean strict-threshold Brier deterioration versus `hmm_current` is no more
     than +0.001 absolute;
  3. 50% and 80% coverage error versus nominal is no more than 2 percentage
     points worse than `hmm_current` for both FPTS and minutes (widths
     reported);
  4. minutes median MAE is not worse than `hmm_current` by more than 0.5%;
  5. usable-forecast coverage is at least `hmm_current`'s in each focal
     cohort and at least 90% of authoritative eligible cases overall;
  6. role-expansion false-breakout rate among upward-revised cases is ≤25%
     and no more than 10 percentage points above `hmm_current`, and early
     response meets the movement criterion within five updates for at least
     30% of eligible expansion episodes with median updates no worse than
     `hmm_current`'s.
- `online_update` additionally must improve mean FPTS CRPS by at least 0.5%
  relative to `pooled_fixed` on the common matched set (paired upper bound
  below zero) to demonstrate online-learning value. `hmm_dispersion` is
  judged for interval calibration: it must not worsen FPTS CRPS by more than
  0.5%, must not worsen Brier by more than +0.001, and must reduce the mean
  absolute 80% coverage error (FPTS and minutes) by at least 2 percentage
  points versus `hmm_current`.
- A candidate that fails or is inconclusive remains documented; no serving
  default changes. A candidate that passes only earns a larger prospective
  test with separate approval, rollback and serving verification.

## Evidence to save

The run saves the commands, source/DB/dataset/bio/script hashes, the frozen
predeclaration and `freeze.json`, the case/cohort manifest, per-case
predictions (score and minutes draws, arm presence/status, forecast
opportunity summaries, cohort labels), paired scorecard JSON, early-response/
false-alarm tables, a markdown summary and reproduction commands under
`implementation/evaluation-run-20261230/online-role-updates/` and
`data/eval/20261230/online-role-updates/`. Large raw draws remain under
`data/eval/` and are referenced by SHA-256.
