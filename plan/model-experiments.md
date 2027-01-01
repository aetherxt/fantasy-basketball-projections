# Planned model improvements and tests

**Prospective-2027 batch outcome (2026-12-31):** the experiments below were
executed as bounded, retrospective/diagnostic challengers in the
[prospective-2027 batch](next-model-improvements-legacy.md#prospective-2027-workload-study-and-challengers-parts-i-and-ii):
opening-role prior (II.1), robust workload update (II.2), duration-aware role
transitions (II.3), minutes dispersion (II.4), shared team rotation (II.5),
joint weekly/matchup draws (II.6), adaptive ensemble (II.7) and the shared
sequence minutes benchmark (II.8). No arm advanced; the H24 pair is
collecting and open follow-ups are in
[tasks](tasks.md#open-items-and-continuation). The text below retains the
original research rationale.

**Part II follow-up (2027-01-01 UTC):** Tasks 2 and 3 were completed as
bounded retained-evidence diagnostics because the raw `data/` tree is absent
in this checkout. The signed median bias scorecard found FPTS underprojection
in the retained `hmm_current` core but the predeclared recurrence gate failed
(confirmation-week sign flip and sub-threshold opportunity-rate magnitude), so
no center adjustment was fitted or evaluated. The teammate-absence
redistribution evaluation found the minutes arm overcorrected; the
attempts-only arm passed five of six predeclared gates but failed the primary
ISO-week uncertainty gate, and no arm was recommended. No serving default
changed; fresh-data confirmation of both experiments remains open.
[Completed work](next-model-improvements-legacy.md#part-ii-follow-up-signed-median-bias-and-teammate-absence-redistribution) ·
[Merge report](../implementation/merge-20270101-180500.md)

The first study should answer three questions. Does a better prior help when a player's current role is uncertain? Does updating that prior after each verified appearance improve the next forecast? Does recalibrating the current model's minutes distribution improve its coverage? The December comparison showed better median minutes error with the role HMM and narrower, less reliable minutes intervals. It also had no matched rookie cases. The completed Task 2 backtest broadened the sample to two seasons, verified career starts and publication-timed injury reports: the online update beat its fixed prior and improved coverage, but no candidate earned a larger prospective test and the serving model is unchanged. [Cross-domain literature review](../research-notes/cross-domain-data-modeling.md) · [December role HMM ablation](../implementation/evaluation-run-20261229/dec16-29/final-summary.md#role-hmm-ablation) · [Task 2 results](../implementation/evaluation-run-20261230/online-role-updates/final-summary.md)

## 1. Verify the replay before comparing models

- **Test observation timing.** Verify that an injury edition, lineup update, or final becomes eligible only under the declared availability policy. Replay a final received after a forecast, a duplicate delivery, and a later correction to an older game. The original forecast must retain its inputs. The duplicate should leave the state identical, and processing the correction should produce the same final state as rebuilding from the corrected prefix. Report historical releases with verified publication but unknown original ingestion separately from operationally observed releases. [Origin-aware replay](../model/replay_origin.py)
- **Test what counts as a zero.** A verified played game with zero attempts contributes minutes and zero attempts to the opportunity estimate. Zero attempts supply no shooting conversion trials. A played game with missing attempts can update minutes and leaves the corresponding shooting inputs untouched. A DNP contributes zero played exposure. The existing Doubtful/Out rule applies equally to each arm. Retain the specific cause for a missing or excluded forecast.
- **Audit cohort identity.** Confirm true career debuts with prior NBA career coverage. Check dates for injury absences and role signals. Count eligible outcomes and report losses at each join or filter for each arm. Keep the examined December window as a diagnostic and choose earlier development and later confirmation blocks with enough supported cases. Keep multiple forecast origins for one player-game together when splitting and estimating uncertainty.

## 2. Compare model changes one at a time

Use the same available inputs, league scoring, underlying game model, draw budget, forecast horizons, and paired seeds where supported. Grade final simulated minutes and fantasy-point draws.

| Comparison | Proposed change | What to measure |
| --- | --- | --- |
| Released model, role-off ablation, and recent-workload baseline | Compare the existing role HMM with the same model without the role signal and a simple shrinkage-weighted recent minutes estimate. Learn the baseline's decay on development cases. | Measure how much the current HMM improves workload and fantasy-point accuracy over simpler controls. Include stable roles in the evaluation. |
| Released model vs. minutes recalibration | Fit a pooled dispersion adjustment on earlier final-draw residuals. Hold role probabilities and the central minutes estimate fixed as far as bounds permit. Verify the output draws actually widen and check for unintended median movement. | Check 50% and 80% minutes coverage and width, boundary hits, median error, and fantasy-point CRPS and threshold calibration. |
| Broad rookie prior vs. comparable-rookie prior | Use the same simulator for both. Compare a broad pooled NBA rookie prior with one that uses age, position, draft range or prior-league production when verified before tipoff. Use the broad prior when those inputs are missing. | Score true debuts on matched cases and report forecast availability over the full eligible cohort. Check whether the gain holds across draft classes. |
| Fixed prior vs. the same prior with online learning | Use the same starting distribution for each episode. Update minutes and per-minute opportunities quickly and conversion efficiency more slowly, weighted by verified exposure. For injury returns, retain longer-run personal rates and test a wider initial workload distribution informed by any documented restriction. | Across the next five appearances, measure how quickly minutes and opportunities converge to sustained workload and how much fantasy-point accuracy improves. Count false alarms after one-game spikes and missed cases where a player's workload genuinely shifts. Compare the first game back and later return appearances separately. |
| Poisson vs. overdispersed opportunity model | With identical minutes exposure, compare the current count distribution to a pooled overdispersed alternative on supported stats. Treat a separate hurdle model as a later test if both simpler arms systematically miss zero rates. | Check stat-specific CRPS, observed versus predicted zero frequencies, upper-tail coverage and fantasy bonus probabilities. Report per-minute production separately where only box counts are available. |

For expanded and contracted roles, freeze thresholds for starts, minutes and opportunity changes using earlier data. Grade the first one through five eligible forecasts after a known rotation change or an observed workload shift, including documented teammate absences. Use overtime, a short-lived rotation opening and isolated shooting conversion as false-alarm checks. Later workload can label persistence during grading. At the forecast origin, predictors must come from evidence already available. [Rookie, return and role cohorts](../research-notes/online-role-updates.md#backtest-specification-for-task-2)

## 3. Later experiments

These are planned follow-ups to evaluate after identifying a reliable workload update. Run each against the strongest simpler version with the same evaluation design.

1. **Temporary role duration.** Compare the base transition model with one that also uses time since the role change, teammate availability and verified appearances since an injury return. Evaluate whether a temporary starter's minutes fall back at the right time and whether sustained promotions retain their forecast gains. Track unfinished roles at the end of the data as censored episodes.
2. **Robust change detection.** Test the same online updater with and without a bounded-loss change trigger on workload residuals. Check response time to sustained changes and false triggers after overtime, a temporary opportunity spike or an unusual shooting game.
3. **Lineup uncertainty and team minutes.** Compare the current simulation with one that draws a shared lineup scenario and allocates feasible teammate minutes. Respect 240 team minutes in regulation plus 25 per overtime period, accounting for unmodeled bench players with a residual slot. Score with pre-tip lineup information. Use the realized lineup only in a separate diagnostic to estimate how much error comes from lineup uncertainty. Check individual calibration and how often and by how much the team constraints change player draws.
4. **Joint fantasy outcomes.** Test separate changes to same-game stat dependence and cross-game role persistence. Hold per-game marginal distributions fixed where possible and compare with the existing weekly methods. Preserve whole stat lines, derive points from made shots, and apply custom bonuses within each draw. Compare joint event calibration and weekly best-score CRPS and Brier scores for strict Lock-In thresholds. [Existing joint draw methods](../model/joint.py) · [Weekly distribution and path methods](../model/weekly.py)
5. **Adaptive ensemble weights.** Compare frozen weights with a pooled adaptive mixture that learns only from verified outcomes whose forecasts were already issued. Sample one component per joint draw. Track whether weighting improves across later time blocks and whether missing component forecasts bias the comparison. Compare accuracy, coverage, and week-to-week stability against the frozen mixture.
6. **Global time-series benchmark.** When a broader dated dataset is available, compare a shared model such as DeepAR or a pretrained minutes-only model with the pooled workload baseline. Audit pretraining overlap and test held-out players and time blocks. Grade the minutes distribution and debut coverage before considering how to use its outputs in coherent box-score forecasts.

## Evaluation decisions and deliverables

Before scoring the confirmation block, record the chronology, eligibility rules, candidate and fallback definitions, sample minima, practical improvement margins and acceptable calibration regressions. Report paired minutes median MAE, fantasy-point CRPS, strict-threshold Brier scores, and 50% and 80% interval coverage and width. Supplement averages with distinct game outcomes and independent week counts, paired block uncertainty, coverage and fallback rates on the eligible population, and false-trigger rates per assessed episode. A paired gain on a small subset is exploratory evidence.

For each comparison, retain the case manifest and cutoff evidence, settings and source hashes, saved forecast draws or an exact reproduction method, and a scorecard with reasons for exclusions. Use replay correctness and feasible simulated draws as acceptance checks. Use accuracy, calibration and cohort coverage together to decide which candidate merits a prospective test. [Earlier evaluation methodology and gates](next-model-improvements-legacy.md#evaluation-protocol)
