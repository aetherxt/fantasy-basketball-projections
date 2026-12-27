# Role and form player lookup: methodology and validation

This implements the optional `form` section of the player-lookup JSON described in [Player lookup for role changes, skill trends, and outlier games](../plan/player-lookup-form.md). The lookup answers two separate questions: what drove recent fantasy scores, and how much of that change is likely to carry into future games if the player appears. Playing time, opportunity/production rates, persistent efficiency, and the latest-game surprise remain separate estimates with their own evidence and coverage; they are never collapsed into one form score.

The optional `form` object is returned by `player-lookup` over HTTP and the CLI from the same saved snapshot JSON. It is a read-only explanation: new form signals do not change default fantasy forecasts or Lock-In odds. The saved snapshot's default forecasts continue to use the existing `quarter-role-closing-6` pipeline, including the separate role/closing state work already in `model.py`/`service.py`. Conditional form scenarios are analysis output only. Historical snapshots created before this feature omit `form`, and `asOf` reads of those revisions omit it as well.

## Model

### Observations, exposure, and missing games

- A played appearance contributes its observed minutes and pace-adjusted exposure (`minutes × pace / 100`) to rate updates and simulations. A verified on-court possession count is used when present; otherwise minutes are the exposure basis. Assists and rebounds are marked as production rates rather than direct chance measures.
- A DNP adds no exposure, attempts, or minutes. An injury-shortened or very short appearance contributes only its observed exposure. Starting status is estimated separately and is not an HMM emission.
- Minutes states use regulation minutes reconstructed from the first four quarters, excluding overtime. Games without usable regulation minutes are skipped by the minutes HMM and flagged in coverage.
- Updates decay by elapsed calendar days, not by appearance count. The evidence window is the last **8 played games**; the baseline period is the prior **20 played games**. Both windows are constants in `form.py`.
- Role cohorts come from deterministic k-means over pre-cutoff player rate profiles, pooled toward league means. Thin or new players fall back to the league prior. Player skill priors persist across trades and coach changes while the minutes state adapts separately.

### Playing time (`role-hmm-4`)

- Three ordered hidden states: `reduced`, `typical`, `expanded`, fitted on per-player-centred log regulation minutes. The model is fit on pooled history strictly before the cutoff (`fit_hmm`), with MAP priors on state means/variances (~4,000 effective pseudo-games).
- Transitions are estimated per played appearance and propagated by elapsed calendar days through a daily transition matrix. DNPs and missing-regulation rows are skipped.
- Very short games have tempered state evidence with a reliability floor of `0.35`. Starting/bench labels are used for display and as a mild similarity weight, not as emissions.
- Documented `role_events` (with `knownFrom`/`publishedAt`, `effectiveDate`, and optional `endDate`) blend with the propagated prior at half weight (`EVENT_PRIOR_BLEND = 0.5`). An event is never visible before `knownFrom <= asOf`, and trade events derived from team changes become visible only after the first game with the new team.
- The filtered state at the last appearance is propagated by elapsed days to the target game date. Upcoming scenario role probabilities apply the transition and blend events active on that target date. `suspectedChangeDate` is the start of the current Viterbi run when both baseline and current states are confident and the run began within 120 days.

### Fast opportunity and production rates

Discounted Gamma–Poisson updates use per-stat elapsed-day half-lives selected only on the development block (see tuning below). Shapes and rates are updated with exposure; counts use the same pace-adjusted exposure unless verified possessions are available.

| Stat | Role in lookup | Half-life (days) | Prior exposure |
| --- | --- | ---: | ---: |
| `fga2` | 2-point attempt rate (opportunity) | 180 | 150 |
| `fga3` | 3-point attempt rate (opportunity) | 600 | 120 |
| `fta` | Free-throw attempt rate (opportunity) | 30 | 100 |
| `ast` | Assists (production rate) | 60 | 120 |
| `oreb` | Offensive rebounds (production rate) | 180 | 120 |
| `dreb` | Defensive rebounds (production rate) | 600 | 120 |
| `stl` | Steals (production rate) | 120 | 220 |
| `blk` | Blocks (production rate) | 600 | 220 |
| `tov` | Turnovers (auxiliary simulation rate) | 60 | 120 |
| `pf` | Personal fouls (auxiliary simulation rate) | 120 | 120 |
| `tf` | Technical fouls (auxiliary simulation rate) | 90 | 500 |
| `ff` | Flagrant fouls (auxiliary simulation rate) | 5 | 500 |

Lookup groups signals into scoring (`fga2`, `fga3`, `fta`), playmaking (`ast`), and rebounding (`oreb`, `dreb`). Each shows baseline/current estimates, observed evidence, change with an 80% central interval, probability the change is positive, relative percent change, and coverage flags (`FEW_EVIDENCE_GAMES`, `THIN_EXPOSURE`, `INTERVAL_INCLUDES_ZERO`, etc.).

### Persistent efficiency

Shooting conversion uses Beta–Binomial updates by shot type, with slow half-lives and cohort-shrunk priors:

| Shot | Half-life (days) | Prior attempts |
| --- | ---: | ---: |
| `fg2` | 3000 | 200 |
| `fg3` | 120 | 120 |
| `ft` | 3000 | 100 |

Slow count-production estimates use separate Gamma–Poisson rates for `ast` (90 days, prior exposure 180), `oreb` (600 days, 180), `dreb` (1200 days, 180), `stl` (240 days, 320), and `blk` (1200 days, 320). These are reported as production rates, not shot-quality or chance data.

An updated-efficiency scenario is only included when at least one shot type meets the evidence gate: evidence attempts ≥ 80 (`fg2`), 60 (`fg3`), or 40 (`ft`), **and** posterior direction probability ≥ 0.80. The gate reports `probabilityThreshold` and `minimumAttempts`. Changes keep a central 80% interval for display; that interval excludes zero only around 90% one-sided confidence, which rarely activates. The gate is applied per shot type: the updated scenario substitutes updated conversion only for shot types that pass their own gate, while thin or inconclusive shot types keep baseline conversion. The gate reports per-shot decisions in `shotTypes` and the substituted shot types in `updatedShotTypes` and `changedShotTypes`. When withheld, the scenario value is `null`, `updatedEfficiencyGate.included` is false, and `coverage.reasons` includes `UPDATED_EFFICIENCY_SCENARIO_WITHHELD`.

### Latest-game surprise

The latest game is assessed against a pregame baseline using only data, pooled parameters, expected pace, and events known before that game:

- **Point-in-time parameters and pace:** pooled HMM and role-prior parameters are fitted strictly before the target game date (service refresh supplies a cached fit for each target latest-game date; direct callers passing only refresh-time parameters get a pregame player-local fit or neutral fallback). Expected pace comes from the player's pregame known-pace games, never from the target game's realized pace. Realized pace still affects only explicitly conditional exposure checks such as actual minutes/exposure.
- **Minutes:** tail probability of the actual regulation minutes under the pregame role mixture propagated to the game date.
- **Attempts:** predictive attempt distribution from pregame role minutes (including normal overtime chance), pregame fast rates, and expected pregame pace. This separates unusual playing time/opportunity from unusual conversion; changing realized attempts leaves this predictive distribution unchanged.
- **Conversion:** conditional on the actual attempts, an exact Beta–Binomial upper tail (`pAtLeastObserved`) plus `midTailProbability`, the average of ≥ observed and ≥ observed+1. For example, it reports the chance of seven or more makes given nine threes attempted under the pregame baseline rate. Because it is conditional on realized attempts, changing those attempts can change the conversion tail.
- **Counts:** Negative-Binomial upper tail (`pAtLeastObserved`) conditional on actual minutes/exposure for assists, rebounds, steals, and blocks.
- **FPTS:** pregame simulated distribution tail and percentile under league scoring using pregame parameters and expected pace.

Coverage flags note missing regulation minutes and limitations such as unavailable shot quality/location and conditioning on realized opportunities. Postgame evidence updates future estimates separately; it is not mixed into the surprise comparison.

### Conditional scenarios

For every upcoming forecast in the player lookup, the form builder simulates full-game box scores under three scenarios:

1. `priorRoleBaselineConversion`: baseline role state and baseline rates, with baseline conversion.
2. `currentRoleBaselineConversion`: current role state and current fast rates, with baseline conversion.
3. `currentRoleUpdatedEfficiency`: current role/rates with updated shooting conversion **only** for shot types that pass their own efficiency gate (other shot types keep baseline conversion), and **only** when at least one shot type passes; otherwise `null`.

Scenarios share random draws for role, minutes, overtime, pace, and attempts within each game (common random numbers), and apply the selected Sleeper league scoring to every draw. Opponent identity, pace context, overtime probability, and the status rule are held fixed. Each scenario reports `projectedFpts` and `minutesIfPlays` quantiles (`p10`–`p90`, including median and P25–P75). `official_status_zero` forecasts inherit the official Doubtful/Out zero rule: all scenario FPTS are zero and the gate is not evaluated. `unavailable` forecasts return no scenarios. Public summaries use 1,000 scenario draws and 3,000 interval draws; raw draws are not stored in snapshots.

The `closing` object in the service response comes from the existing closing model (`closing.py`) and is separate from the form scenarios.

## Historical tuning and validation

The validation harness is `fantasy_projections/form_validation.py`. Run:

```sh
python3 -m fantasy_projections.form_validation \
  --db data/player-projections.sqlite3 \
  --output /tmp/opencode/validation_final.json
```

The frozen splits are:

| Block | Dates | Use |
| --- | --- | --- |
| Burn-in | 2025-10-21 to 2025-12-31 | Initial history only |
| Tuning/development | 2026-01-01 to 2026-04-30 | Select half-lives and alert thresholds |
| Confirmation | 2026-10-01 to 2026-11-30 | First untouched evaluation block |
| Holdout | 2026-12-01 to 2026-12-15 | Later untouched evaluation block |

Historical data used: **674 players**, **42,546 appearances**, **35,084 played appearances**, **34,914 with regulation minutes**, through **2026-12-15**. HMM/cohort parameters and rate priors are fit strictly before each evaluation block start.

Half-lives were chosen by rolling next-played-game log score on the development block only, using bounded grids (fast rates 5–600 days, efficiency 30–3000 days, slow counts 60–1200 days). Selected boundary values are kept as grid caps because the rolling score surface is nearly flat for long-lived rates and shooting skill: `fga3`, `dreb`, `blk`, `ff` hit the fast-rate cap; `fg2`, `ft` hit the efficiency cap; `dreb`, `blk` hit the slow-count cap. Thresholds for persistence alerts (role 1.10, usage 1.10) were also selected on the development block.

### Rolling next-game rate log scores

Higher (less negative) is better: values are mean log probability of the realized next-game count or attempts. `recency45` is a 45-day exponential weighting over the prior 45 played games. Baselines shrink last-5/prior-20/recency-45 observed rates toward the same cohort prior as the form updates. All four candidates are scored on the same matched player-games; cold starts use an explicit prior-only fallback (zero observed count and exposure) for every candidate, and the harness reports `targets`, `matchedCases`, and `coldStartFallbacks`.

**Confirmation block** (6,728 matched target player-games for rate stats; 5,817 `fg2`, 5,362 `fg3`, 3,770 `ft`; cold-start fallbacks 67 rate targets, and 43/38/27 for `fg2`/`fg3`/`ft`):

| Stat | Form | Last 5 | Prior 20 | Recency 45 |
| --- | ---: | ---: | ---: | ---: |
| `fga2` | -1.9893 | -2.0307 | -1.9950 | -2.0140 |
| `fga3` | -1.7305 | -1.7809 | -1.7308 | -1.7671 |
| `fta` | -1.8356 | -1.8462 | -1.8373 | -1.8302 |
| `ast` | -1.6415 | -1.6591 | -1.6406 | -1.6478 |
| `oreb` | -1.2448 | -1.2684 | -1.2512 | -1.2613 |
| `dreb` | -1.7668 | -1.7945 | -1.7702 | -1.7853 |
| `stl` | -1.0529 | -1.0635 | -1.0551 | -1.0601 |
| `blk` | -0.7664 | -0.7896 | -0.7701 | -0.7835 |
| `tov` | -1.3350 | -1.3470 | -1.3384 | -1.3386 |
| `pf` | -1.5880 | -1.6092 | -1.5937 | -1.5992 |
| `tf` | -0.0903 | -0.0939 | -0.0929 | -0.0922 |
| `ff` | -0.0537 | -0.0544 | -0.0553 | -0.0547 |
| `fg2` | -1.3777 | -1.3849 | -1.3795 | -1.3829 |
| `fg3` | -1.2496 | -1.2513 | -1.2521 | -1.2506 |
| `ft` | -1.0717 | -1.0901 | -1.0790 | -1.0878 |

**Holdout block** (1,707 matched rate targets; 1,488 `fg2`, 1,337 `fg3`, 978 `ft`; cold-start fallbacks 6 rate targets, and 2/2/1 for `fg2`/`fg3`/`ft`):

| Stat | Form | Last 5 | Prior 20 | Recency 45 |
| --- | ---: | ---: | ---: | ---: |
| `fga2` | -1.9867 | -2.0272 | -1.9775 | -1.9833 |
| `fga3` | -1.7153 | -1.7581 | -1.7048 | -1.7177 |
| `fta` | -1.8653 | -1.8966 | -1.8731 | -1.8658 |
| `ast` | -1.6128 | -1.6380 | -1.6197 | -1.6140 |
| `oreb` | -1.2157 | -1.2401 | -1.2217 | -1.2237 |
| `dreb` | -1.7717 | -1.8025 | -1.7782 | -1.7821 |
| `stl` | -1.0749 | -1.0922 | -1.0804 | -1.0801 |
| `blk` | -0.8012 | -0.8170 | -0.8053 | -0.8063 |
| `tov` | -1.3569 | -1.3751 | -1.3601 | -1.3582 |
| `pf` | -1.5863 | -1.6095 | -1.5922 | -1.5916 |
| `tf` | -0.1278 | -0.1327 | -0.1310 | -0.1300 |
| `ff` | -0.0666 | -0.0667 | -0.0684 | -0.0672 |
| `fg2` | -1.3976 | -1.4049 | -1.3993 | -1.4006 |
| `fg3` | -1.2576 | -1.2602 | -1.2585 | -1.2583 |
| `ft` | -1.0287 | -1.0660 | -1.0444 | -1.0517 |

On the matched cases the online form update beats the last-five model on all 15 rate and shot stats in both blocks. Against prior-20 it wins 14 of 15 stats in confirmation (only `ast` is narrowly better with prior-20) and 13 of 15 in holdout (`fga2` and `fga3` favor prior-20). Against recency-45 it wins 14 of 15 in confirmation (only `fta`) and 14 of 15 in holdout (only `fga2`). Cold starts are a small share of matched cases and use the same prior-only fallback for every candidate. The tuned online rates are therefore a stronger single-step signal than simple last-five averages, while slower baselines remain competitive for a few stats; use them as a fast, exposure-weighted signal alongside slower baselines rather than as a universal replacement.

### Role replay, persistence probabilities, and alerts

Role replay uses fixed block-start HMM/cohort parameters and elapsed-day transitions. `formHmm` is the HMM expected minutes; baseline comparators are last-5 mean, prior-20 mean, and recency-45 observed minutes.

| Metric | Confirmation | Holdout |
| --- | ---: | ---: |
| Targets | 5,790 | 1,659 |
| Form HMM minutes MAE | 5.6020 | 4.8818 |
| Last-5 MAE | 5.1327 | 4.5197 |
| Prior-20 MAE | 5.4904 | 4.9323 |
| Recency-45 MAE | 4.7831 | 4.5491 |
| Change targets | 2,911 | 682 |
| Persistence targets | 5,401 | 266 |
| Persistence Brier | 0.2028 | 0.1474 |

The HMM expected-minutes point estimate is not better than simple last-5/recency-45 averages in MAE; its value is the state distribution, change interval, suspected date, and persistence probability. Persistence probabilities are directionally informative, but in the highest confirmation bin the predicted probability exceeds the observed frequency (mean predicted 0.861 vs 0.613 realized persistence, i.e. overconfident there); holdout realized persistence rises to 0.926–0.929 in the top two bins.

Persistence alerts define a role alert as last-8 mean regulation minutes ≥ 1.10× the prior-20-before-evidence mean, and a usage alert as last-8 `FGA + 0.44×FTA` per pace-adjusted exposure ≥ 1.10× prior-20. Persistence means the next five played-game mean stays ≥ 1.08× the baseline (`ROLE_PERSISTENCE_MULTIPLIER`/`USAGE_PERSISTENCE_MULTIPLIER`).

| Block / signal | Targets | Alerts | Precision | Recall | F1 | Persistent base rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Development role | 12,196 | 3,115 | 0.6494 | 0.5346 | 0.5865 | 0.3103 |
| Development usage | 12,196 | 3,387 | 0.5409 | 0.4185 | 0.4719 | 0.3590 |
| Confirmation role | 5,130 | 1,153 | 0.6878 | 0.5013 | 0.5799 | 0.3084 |
| Confirmation usage | 5,130 | 1,284 | 0.5117 | 0.4673 | 0.4885 | 0.2741 |
| Holdout role | 235 | 76 | 0.9079 | 0.7419 | 0.8166 | 0.3957 |
| Holdout usage | 235 | 53 | 0.4340 | 0.3651 | 0.3966 | 0.2681 |

False-positive checks around isolated events:

| Subset | Confirmation role alerts / precision | Holdout role alerts / precision | Confirmation usage alerts / precision | Holdout usage alerts / precision |
| --- | ---: | ---: | ---: | ---: |
| After a hot 3-point shooting game | 46 / 0.739 | 6 / 1.000 | 52 / 0.538 | 3 / 0.000 |
| After an overtime game | 38 / 0.711 | 0 / — | 37 / 0.757 | 0 / — |
| After a teammate absence | 476 / 0.664 | 49 / 0.939 | 498 / 0.470 | 32 / 0.375 |
| After a recent trade | 149 / 0.604 | 0 / — | 163 / 0.460 | 0 / — |

Trade lead time: confirmation had 117 trades, 38 with a role alert within 14 days, median 0 days from trade to alert; holdout had 10 trades and 0 role alerts within 14 days, so the trade subset is too small to draw a holdout conclusion. Role alerts were more precise than usage alerts, especially in holdout; usage false positives remain common around hot shooting and teammate absences.

### Updated-efficiency alerts

The slow shooting updates were also graded on future attempt windows after the efficiency gate passed. Each window requires enough evidence attempts (80/60/40 by shot) and direction probability ≥ 0.80; the follow-up window looks up to 100 attempts ahead.

| Metric | Confirmation | Holdout |
| --- | ---: | ---: |
| Attempt windows | 1,682 | 430 |
| Windows passing gate | 19 | 1 |
| Alerts evaluated | 17 | 0 |
| Mean evidence attempts | 68.88 | — |
| Mean future attempts | 71.76 | — |
| Direction accuracy | 0.8824 | — |
| Mean log-score gain vs baseline | 0.50937 | — |
| Future rate 80% interval coverage | 0.7647 | — |
| Up alerts direction accuracy | 1.0000 | — |
| Down alerts direction accuracy | 0.8462 | — |

The confirmation sample is small (17 alerts) and the holdout block produced only one gated window with no eligible follow-up alert. The gate plus the central-display interval is deliberately conservative, so the updated-efficiency scenario is shown only for a small minority of players; the evidence is not sufficient to use updated efficiency for default forecasts.

### Latest-game surprise calibration

Calibration sampled 100 target player-games per block with pregame baselines using 100 simulation draws per game; each game contributes up to three attempt/conversion streams and five count streams. Values in the table are empirical coverage of nominal 80% intervals or fractions of predictive tail probabilities at or below 0.05/0.10/0.20 (for a calibrated continuous predictive distribution these should be near the nominal tail fraction).

| Metric | Confirmation | Holdout |
| --- | ---: | ---: |
| Minutes 80% interval coverage (n) | 0.7917 (96) | 0.7677 (99) |
| Attempts 80% interval coverage (n) | 0.8333 (300) | 0.8533 (300) |
| FPTS 80% interval coverage (n) | 0.6900 (100) | 0.7400 (100) |
| FPTS PIT mean | 0.4569 | 0.5175 |
| FPTS PIT fraction ≤ 0.10 / ≥ 0.90 | 0.21 / 0.10 | 0.11 / 0.16 |
| Conversion mid-tail mean | 0.5072 | 0.5085 |
| Conversion mid-tail fraction ≤ 0.05 / ≤ 0.10 | 0.013 / 0.036 | 0.032 / 0.056 |
| Count tail fraction ≤ 0.05 / ≤ 0.20 | 0.024 / 0.094 | 0.040 / 0.114 |
| Minute tail fraction ≤ 0.05 / ≤ 0.20 | 0.063 / 0.229 | 0.040 / 0.273 |
| FPTS tail fraction ≤ 0.05 / ≤ 0.20 | 0.040 / 0.180 | 0.060 / 0.300 |

Minute, attempt, conversion, and count tails are reasonably calibrated overall. FPTS intervals are too narrow (coverage 0.69–0.74 vs nominal 0.80) because the simulated full-game FPTS distribution excludes some sources of uncertainty and opponent context; the FPTS surprise tail should be read as directional rather than a precise probability.

### Fantasy impact vs the current model

The comparison grades next-game and complete player-week distributions using league scoring. The current-model baseline is the raw `model.forecast()` quarter draw distribution (200 draws, `quarter-role-closing-6`) with **no matchup, calibration, role-state, or closing inputs**; week totals permute independent per-game draw order per game ID using a hash seed, matching the Lock-In independence assumption for selected games. All form scenarios use the same 200 scenario draws in validation. Beat threshold is 22 points per game (week threshold = 22 × games), strict `>`; ties fail.

**Next game, uniform date sample (n = 80 per block):**

| Block / scenario | CRPS | Median MAE | 80% interval coverage | Beat Brier |
| --- | ---: | ---: | ---: | ---: |
| Confirmation current model | 3.84224 | 5.12594 | 0.6625 | 0.10062 |
| Confirmation prior role | 3.52269 | 4.82563 | 0.8000 | 0.08594 |
| Confirmation current role | 3.47750 | 4.84531 | 0.7500 | 0.08481 |
| Holdout current model | 2.87432 | 4.14594 | 0.6875 | 0.06522 |
| Holdout prior role | 3.06967 | 4.40937 | 0.7250 | 0.06888 |
| Holdout current role | 2.84908 | 4.11969 | 0.7875 | 0.06609 |

**Rest of week, complete player-week sample (confirmation n = 38, mean 3.16 games; holdout n = 40, mean 2.45 games):**

| Block / scenario | CRPS | Median MAE | 80% interval coverage | Beat Brier |
| --- | ---: | ---: | ---: | ---: |
| Confirmation current model | 6.96066 | 9.76184 | 0.6579 | 0.05540 |
| Confirmation prior role | 7.59391 | 10.78750 | 0.6842 | 0.06173 |
| Confirmation current role | 6.92238 | 10.11645 | 0.6842 | 0.05732 |
| Holdout current model | 4.98015 | 7.27438 | 0.7250 | 0.02392 |
| Holdout prior role | 6.34955 | 8.92063 | 0.6750 | 0.03071 |
| Holdout current role | 5.69777 | 7.97750 | 0.7000 | 0.01922 |

The current-role scenario gives a small next-game CRPS improvement over the raw current-model reference in both blocks, but rest-of-week results are mixed/worse, interval coverage is not consistently better, and the current-model reference omits the service's normal matchup/calibration/role/closing inputs. This is not sufficient to replace the published forecast.

**Updated-efficiency gate oversample** (separate from the uniform sample):

- Confirmation next game: 19 candidates passed the approximate gate and all 19 were sampled. CRPS: current model 4.22407, prior role 5.47794, current role 4.47653, updated efficiency **4.62737** (worse than current role and current model); 80% coverage 0.684 for updated efficiency.
- Holdout next game: 1 gated case; updated efficiency CRPS 2.67804 vs current role 2.30550 and current model 4.45051 — too small to interpret.
- Confirmation rest of week: 4 gated weeks; updated efficiency CRPS **21.01712** vs current role 19.89182 and current model 18.03166. Holdout rest of week had no gated weeks.

### Evidence needed before using form signals in Lock-In

The fantasy replay above compares the lookup scenarios with a stripped-down reference forecast. Before using any form signal in Lock-In, run a paired replay against the deployed model with its usual matchup, calibration, and role inputs, and include closing adjustments where verified history supports them. Grade weekly odds using the chance of at least one game beating the reference score, which is the event the Lock-In API returns. Until that evidence exists, form remains explanation-only.

**Conclusion:** publish the explanation and conditional scenarios in lookup only. No new form signal (including the current-role scenario or updated-efficiency scenario) is used to alter default fantasy forecasts or Lock-In odds.

## Storage, refresh, and API behavior

- `service.py` creates `form_states` with primary key `(player, as_of, form_version)` and stores a compressed compact summary plus `state_hash`; `role_events` stores documented dated events from `role-event`. Snapshots include a `forms` mapping keyed by NBA player ID. Form state is updated only during an explicit refresh, and states older than the earliest retained snapshot are pruned. Raw simulation draws are never stored publicly; `build_form(..., capture_draws=True)` is used only by the validation harness.
- `state_hash` covers version strings, cutoff, prior appearance fields (game/date/team/minutes/counts/start), and visible role events (`knownFrom <= asOf`). Future-known events do not change the hash or lookup output.
- `service.py` fits one HMM and role-prior catalog per refresh cutoff and caches the fitted HMM in `inputs` keyed by cutoff and history signature. For latest-game surprise, refresh builds point-in-time pooled HMM/role-prior fits strictly before each player's latest played-game date (cached per target date) and derives expected pace from team history with a cutoff strictly before that game; target-game realized pace is not used for predictive attempts or FPTS. The form lookup does not call external network sources; it reads the refreshed history and saved schedule/status inputs.
- Optional `form` is added only for player lookup responses (`include_form=True` in HTTP/CLI); roster projections and older snapshots do not include it. Date-filtered player lookups return only `form.scenarios` matching the selected forecast game IDs while keeping historical form summaries, and never mutate the saved snapshot. Historical `asOf` snapshots published before the feature omit `form`, preserving previous revisions.
- Refresh persists compact scorecard evaluation inputs before pruning old snapshots; see [task-1-scorecard-first-pass-20261216-142034.md](task-1-scorecard-first-pass-20261216-142034.md) for revision retention, lead-time selection, resolved-roster filtering, cutoff-frozen thresholds, and lead-time-matched model comparisons.
- On a refreshed archive (2026-12-17), the latest snapshot contains **579 form summaries** and **579 `form_states` rows**; compressed snapshot size is **3,493,780 bytes** (about 3.3 MiB; form state rows **2,281,954 bytes**, about 2.2 MiB) and a full offline refresh completed in about **47 s** with the vectorized scoring path. The workspace database `data/player-projections.sqlite3` holds this refreshed snapshot; its earlier snapshots were retained and omit `form`. These are operational measurements on the local 674-player archive, not validation results.

Public output defaults: 1,000 scenario draws, 3,000 posterior/interval draws. Validation uses 200 scenario draws and 250 interval draws to keep the replay tractable; all validation tables above are from that harness. Refresh is a manual operation; reads use the saved snapshot and never trigger fitting.

## Reproduction

```sh
# Full validation (tunes half-lives on development block, then grades blocks)
python3 -m fantasy_projections.form_validation \
  --db data/player-projections.sqlite3 \
  --output /tmp/opencode/validation_final.json

# Skip tuning and use constants in form.py (historical report only)
python3 -m fantasy_projections.form_validation \
  --db data/player-projections.sqlite3 --skip-tuning --quiet

# Unit tests
python3 -m unittest fantasy_projections.test_form fantasy_projections.test_projections -v

# Record a documented role event (visible only after knownFrom)
python3 -m fantasy_projections role-event \
  --player 1627750 --type minutes_cap \
  --effective-date 2026-12-18 --known-from 2026-12-17T10:00:00+00:00 \
  --end-date 2026-12-19 --note "documented cap"

# Read lookup form from saved snapshot
python3 -m fantasy_projections player-lookup \
  --league 1411448359499075584 --roster 7 --player 1627750
```

The validation JSON includes the full tuning score grids (`tuning.details`), rate log-score tables, role replay/reliability, persistence alert precision/recall, efficiency alerts, surprise calibration, and fantasy impact metrics.

## Limitations

- No verified on-court possessions, shot quality/location, or verified assist/rebound chances are archived; shot and rebound/assist models are rates/production until those inputs exist. Opponent defense is not adjusted in the form scenarios.
- Historical replay has no dated coach/lineup events, no archived injury-status zero conditioning, and no archived status-zero conditioning; derived trade events are conservative and the holdout trade sample is small.
- The efficiency gate is intentionally conservative; the confirmation gate sample is small and holdout has almost no gated windows. Updated-efficiency scenarios are withheld for most players and have not shown held-out fantasy improvement.
- The current-model comparison in validation is a raw baseline without the published pipeline's matchup, calibration, role-state, or closing adjustments; it is a reference for lift, not a claim that form scenarios should replace the published model.
- FPTS surprise intervals are undercovered relative to nominal 80%, so tail probabilities should be treated as approximate.
- The `form` explanation is conditional on the player appearing, except where an official Doubtful/Out status triggers the inherited zero rule. It does not forecast availability.
