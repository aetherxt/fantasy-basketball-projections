# Completed work

[Active tasks](tasks.md) · [Implementation records](../implementation/README.md)

## December evaluation and role HMM ablation

The December 27 diagnostic comparison used an uncalibrated reconstruction of the released model and failed the development gate. A post hoc direct-plus-forest blend scored 3.259383 CRPS versus 3.256126 for the three-arm blend on the same 12,050 development cases. The paired 95% week-block interval for the difference was [−0.001318, +0.009722]. The proposed prospective collection was canceled and closed as backtest-only. The original diagnostic and closeout reports are listed in [Git recovery](#recover-older-reports).

The December 29 evaluation refit through December 15 and scored eligible games from December 17–28. December 16 had no eligible post-freeze origin. Nine December 29 games were pending at the scoring cutoff. On 2,189 matched cases the frozen blend and composed model had the lowest diagnostic CRPS. The comparator used reconstructed inputs and the sample covered three ISO weeks, so the results support keeping `quarter-role-closing-6` as the serving model. The role HMM improved minutes median MAE from 5.195 to 5.075 and reduced nominal 80% interval coverage from 66.8% to 57.6%. The matched cohort had zero cases with no prior NBA appearances. [Frozen evaluation plan](../implementation/evaluation-run-20261229/dec16-29/evaluation-plan.md) · [Results](../implementation/evaluation-run-20261229/dec16-29/final-summary.md) · [Role HMM detail](../implementation/evaluation-run-20261229/dec16-29/role-hmm-detail.json)

## Online role-update research (Task 1)

Reviewed cross-domain and NBA methods for debut forecasts, injury returns and midseason role changes. The research shortlisted HMM dispersion and pooled online workload updates and defined the backtest controls. [Online role update research](../research-notes/online-role-updates.md) · [Cross-domain review](../research-notes/cross-domain-data-modeling.md)

## Online role-update backtest (Task 2)

The Task 2 retrospective backtest replayed six arms over two NBA seasons
(confirmation 2026-01-16..2026-04-15 and final validation
2026-10-21..2026-12-15, plus the previously inspected December 16–28
diagnostic repeat): the current role HMM in a common uncalibrated
configuration, its role-off ablation, a dispersion-only calibration transform,
a calendar-time recent-workload reference, a fixed pooled prior and the same
prior with online updates. Career starts were verified from archived NBA.com
bio pages; injury-return episodes used publication-timed archived reports.
No candidate met the predeclared advance criteria on both gate blocks.
`online_update` beat the same fixed prior in every block and materially
improved interval coverage. Its FPTS CRPS was worse than the HMM path in
confirmation and slightly better in final validation, below the required
improvement on both blocks. It also worsened minutes median error and
exceeded the 25% role-expansion false-breakout limit.
`hmm_dispersion` passed the confirmation calibration checks but failed final validation on CRPS and Brier deterioration. The
current HMM path produced no usable debut forecasts, while candidate arms
covered all debuts; the fixed rookie prior was over-dispersed relative to the
recent-workload reference. The serving model remains `quarter-role-closing-6`.
[Final summary](../implementation/evaluation-run-20261230/online-role-updates/final-summary.md) · [Frozen plan](../implementation/evaluation-run-20261230/online-role-updates/evaluation-plan.md) · [Scorecard](../implementation/evaluation-run-20261230/online-role-updates/scorecard/tables.md) · [Replay verification](../implementation/evaluation-run-20261230/online-role-updates/replay-verification.json)

## Evaluation protocol

1. **Freeze the comparison.** Record the source/DB hashes, league, season, exact Sleeper scoring weights and bonuses, baseline and candidate versions, forecast horizons, scoring and outcome rules, fit cutoffs, case IDs, random seeds, thresholds and gates. Use `quarter-role-closing-6` through its ordinary production-equivalent path as the baseline. Start with the direct fantasy-score head, forest-weighted box model and composed model. Fit and test an ensemble after individual runs produce comparable distributions. Compare score-only forecasts and coherent box-draw models on league fantasy points. Use alternative weights and per-stat calibration only on arms with rescoreable box draws.
2. **Build one chronological case universe.** Identify each case by player, canonical game, forecast origin and scoring version. Use league-wide eligible players, and report coverage on the user's roster separately. Recover dated inputs as they were known at each origin, with separate verified final outcomes for grading. Keep all origins of the same realized player-game on the same side of a split. Use a common predeclared weighting rule for repeated origins, and report lead-time strata. Verify publication before tipoff for saved prospective forecasts and distinguish simulations from saved decisions.
3. **Build and verify earlier out-of-fold predictions.** Fit each fold only on observations and realized labels available by its cutoff. Use genuine earlier folds for component tuning and ensemble weights. The December evaluation used folds 1–4 for these fits. Build the released comparator and each candidate export on the same canonical IDs. Keep inspected periods in development diagnostics. Use a fixed baseline fallback wherever it is part of an arm's serving policy.
4. **Score two views.** Compare the paired intersection for the quality of forecasts on shared cases, and compare the anchored eligible universe with the frozen fallbacks for end-to-end usefulness. Report requested, eligible, evaluated, fallback and excluded counts with reason codes by model. Keep pending and unverified finals out of authoritative metrics. Evaluate conditional-on-playing forecasts on verified played outcomes. Report the current Doubtful/Out zero policy and availability exclusions separately from conditional accuracy.
5. **Measure distributions and decisions.** Use paired CRPS as the primary distribution score. Report median MAE, quantile pinball loss, empirical coverage and average width for 50% and 80% intervals, and strict-threshold Brier score and reliability at the frozen grid. Report paired differences with a fixed-seed week-block bootstrap. Check lead time, thin history, minutes/role, and schedule subgroups, with counts and week coverage. Grade weekly Lock-In chances against the same verified eligible game set and saved score to beat. Separate retrospective scenarios from independently verified contemporaneous decisions. Include one-game weeks and ties explicitly.
6. **Freeze the candidate before confirmation.** Set ensemble membership, weights, calibration and hyperparameters using earlier folds and development only. Run the declared confirmation and untouched holdout evaluation on the frozen candidate and released comparator. Insufficient authoritative data yields a pending result. Failed or inconclusive comparisons stay documented as such. Apply the [predeclared release gates](#historical-release-gates).
7. **Deliver a reproducible comparison.** Save the command, code/DB/artifact hashes, case and split manifests, producing fit cutoff and consumed-evidence ledger, prediction distributions or exact reconstructible draws, scorecard, paired uncertainty, exclusions and gate verdict. Keep large raw inputs in shared storage and use compact exports. The reviewer should independently recompute representative cases and the paired headline metrics before recommending an arm.

## Historical release gates

These are the gates for the earlier main-model challenger comparison. Freeze the metrics, sample and activation criteria for each new study before opening its evaluation outcomes. The reviewer independently checks the comparison and authorizes any serving change.

- **Part II task 8/7 gate thresholds.** Development requires at least 500 distinct matched played outcomes over at least 8 distinct NBA game weeks; confirmation and untouched holdout each require at least 200 outcomes over at least 4 weeks. Require paired mean CRPS improvement of at least 1% versus the released model, strict-threshold Brier deterioration no greater than +0.001 absolute averaged across the frozen threshold grid `[10.6, 16.5, 19.95, 22.35]` (strict `>` rule), absolute 50%/80% coverage error no more than 2 percentage points worse than baseline at either interval (report widths), and upper endpoint of the 95% paired week-block bootstrap CRPS-difference interval (2,000 replicates, frozen seed `20261220`) below zero. Subgroup claims require at least 50 distinct outcomes over at least 4 weeks; smaller cohorts are descriptive only. All secondary launch criteria, including median MAE, pinball relative deterioration, per-threshold strict Brier, Lock-In odds Brier/mean calibration error and worst subgroup results, must pass. Revised minima or tolerances may only be set on earlier development and documented before opening holdout.

## Completed implementation waves

| Work | Outcome and retained evidence |
| --- | --- |
| Runtime, player lookup and Lock-In | Added versioned scoring, form and weekly history, game-set and verified-final handling, scorecard retention, thresholds and experimental shared weekly paths. The current feature contract is in [API usage](../usage.md) and [OpenAPI](../model/openapi.json). |
| Forecast experiments | Added point-in-time feature datasets and direct, forest and composed distributions, followed by score and coherent-box blends. The retained [evaluation index](../implementation/README.md#model-comparisons) links to the runs and mechanisms for reproduction. |
| A–C corrective merges | Fixed point-in-time evidence selection, source authority, grading, candidate artifact provenance and portable fixtures. Reports in Git include `merge-20261222-210553.md`, `merge-20261223-101609.md`, and `merge-20261224-192318.md`. |
| D promotion and debugging | Promoted the integrated correction batch to main, repaired remaining fixture and code failures, and optimized repeat snapshot reads in D51. Reports in Git include `merge-20261226-163115.md`, `merge-20261227-051122.md`, and `merge-20261227-083143.md`. |

## Recover older reports

Read the earlier reports or extract a historical checkout from commit `666004347481d883510f014605178e29db6927b5`. Run these from the project root.

```sh
git ls-tree -r --name-only 666004347481d883510f014605178e29db6927b5 -- plan implementation
git show 666004347481d883510f014605178e29db6927b5:implementation/evaluation-status-20261227.md
git show 666004347481d883510f014605178e29db6927b5:implementation/evaluation-run-20261229/backtest-completion-report.md
git show 666004347481d883510f014605178e29db6927b5:plan/corrective-d-legacy.md
git show 666004347481d883510f014605178e29db6927b5:plan/next-model-improvements-legacy.md
```

Use [the work archive inventory](../implementation/artifacts/historical-work-archive/README.md) when reproducing older runs that require a retained database or other files outside Git.
