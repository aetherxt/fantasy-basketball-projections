# Tasks

## Start here

| To reproduce | Read or run from the project root |
| --- | --- |
| See what the prospective-2027 batch delivered | [Merge report](../implementation/merge-20261231-043000.md) · [Completed work](next-model-improvements-legacy.md#prospective-2027-workload-study-and-challengers-parts-i-and-ii) · [Implementation index](../implementation/README.md#prospective-2027-workload-study-and-challengers) |
| Collect the next H24 pair or regrade the first one | [Runbook: prospective H24 capture and grading](runbook.md#prospective-h24-capture-grading-and-first-pair-regrade) · [Frozen protocol](../implementation/prospective-2027/protocol/protocol.json) |
| Find the pipeline and its inputs | [Directory map](directory.md#main-pipeline) · [Project plan](plan.md) |
| Serve the local API or read a saved forecast | [Runbook](runbook.md#run) · [CLI and API usage](../usage.md) · [OpenAPI contract](../model/openapi.json) |
| Trace refresh, prediction, or a historical read | [CLI and HTTP entry point](../model/__main__.py) · [Refresh and saved reads](../model/service.py) · [Origin-scoped evidence and replay](../model/replay_origin.py) · [Forecast model](../model/model.py) |
| Set up safe scratch, write a task, or verify a merge | [Project workflow](workflow.md) · [File organization](workflow.md#file-organization) · [Temporary directories and database copies](workflow.md#baseline-workspace-and-storage) · [Regression test commands](../tests/README.md) |
| Review the model evaluation method | [Archived evaluation protocol](next-model-improvements-legacy.md#evaluation-protocol) · [Algorithm research](../research-notes/algorithm-research.md) · [Source and data methodology](../research-notes/data-acquisition.md) |
| Trace why a contract or test exists | [Implementation records index](../implementation/README.md) · [Completed task index](next-model-improvements-legacy.md) |

<a id="open-items-and-continuation"></a>

## Part I. Fixes

<a id="p5-prospective-capture-and-grading-audit-fixes"></a>

Use the first-pair evidence as a read-only control. The saved pair records actual issue at `2026-12-30T23:01:03Z` and publication one second later, after the freeze and inside the H24 window. Reproduce failures with existing synthetic helpers in private scratch. Preserve the frozen protocol, original forecasts and previous grades.

### Fix 1. Enforce the live publication clock and freeze boundary

- **Owner and reproduction.** Own the capture clock and freeze checks in [pretip_capture.py](../model/pretip_capture.py:1045) and the corresponding capture tests. Point the default capture root at scratch and use a frozen fixture declaring `20:15Z`. With a `20:00Z` H24 origin and `--now 20:01Z`, the live command currently saves the records with `withinPublicationWindow=true`, despite the issue timestamp predating the freeze and the actual write happening later.
- **Fix.** Use the actual wall clock for live publication, with a separate fixture-only clock path whose output is ineligible for release. Apply the live rules to new stores and alternate paths as well as the default path. Require a valid frozen protocol before issue and enforce the frozen H24 window and strict pre-tip cutoff. Retain the real commit time as distinct evidence. Account for a write crossing the window or tipoff so it cannot qualify based only on a pre-write timestamp. Treat an audited timing override as diagnostic. Pass the timing contract and tested boundary cases to Fix 2 and Fix 3.
- **Acceptance.** Exercise a normal H24 commit, a forged clock, issue before or equal to freeze, a commit crossing the window or at tipoff, and an already-ineligible diagnostic capture. Verify a rejected live attempt leaves the prospective store unchanged. Verify replay keeps the original issue and commit evidence.

**Completed in this cycle:** Fix 2 (consistent capture provenance for release eligibility) and Fix 3 (recover metadata for the specific interrupted slot) are complete; see [completed work](next-model-improvements-legacy.md#prospective-2027-audit-fixes-part-i5-fixes-2-and-3) and the [implementation report](../implementation/part-1-fix-2-3-release-provenance-and-resume-recovery-20261231-180925.md).

### Fix 4. Verify the successor H24 protocol before live capture

- Freeze a new protocol and store with a fresh origin-known snapshot. Declare the first eligible slot, record missed slots separately from capture-conditional coverage, and choose a fixed fit cutoff or an explicit rolling-fit rule. Enforce the declared rule and leakage checks in the grader. Refresh the dry-run pins and record baseline component fallbacks. Preflight the next eligible slot using the current schedule.
- Regrade the original pair under its original protocol once verified finals exist. Keep the pending grade and original forecasts intact. [Frozen protocol](../implementation/prospective-2027/protocol/protocol.json) · [Runbook](runbook.md#prospective-h24-capture-grading-and-first-pair-regrade)

### Fix 5. Correct diagnostic inputs before reusing them

- **Rotation OT counts.** The [rotation diagnostic](../implementation/prospective-2027/part-2-task-5/build_diagnostic.py:289) sums overtime across both teams. Use 50 total player-minutes per OT period, or infer periods from one complete team at 25 player-minutes per period. Verify zero, one, and two OT periods. Before reusing the rotation package, regenerate it under a new version, re-pin its fixture hashes, and recheck the dependent joint-weekly diagnostic.
- **Zero-history prior.** Before fitting a new opening-role prior, correct the [pooled profile](../model/online_role_eval.py:561) path that adds the same prior contribution twice for empty histories. Verify the prior contributes its specified exposure once in the empty-history case and check parity for a populated history. Version affected artifacts and keep the archived comparison reproducible.

<a id="part-iii-forecast-calibration-and-role-modeling"></a>

## Part II. Further modeling

Run Tasks 1 and 2 first. They test interval width and median bias separately. Tasks 3 and 4 can prepare evidence inventories and fixtures in parallel, then run their comparisons against the same verified baseline. Freeze all fits, feature availability rules, sample minima and decision criteria before grading fresh outcomes. Use the released path under the reference league scoring. Keep the original H24 study and forecasts intact. [Part II evidence](../implementation/merge-20261231-043000.md#part-ii--bounded-retrospective-diagnostics-descriptive-only)

### 1. Confirm pooled minutes dispersion on fresh forecasts

**Owner and design.** Compare the released simulator, the same simulator with pooled minutes widening, and `recent_workload` as a reference. Start with Part II.4's pooled multiplier of about 1.55. Freeze the exact multiplier and any change to it using earlier data only. Scale minutes deviations around the original draw median. Keep the original center and per-minute production model fixed as far as exposure bounds permit. Regenerate coherent stat lines conditional on adjusted minutes and apply the same Sleeper scoring within each draw. Use verified lead time and compare the raw and widened arms on the same player-games and seeds. [Part II.4 report](../implementation/part-2-task-4-minutes-dispersion-20261230-210531.md)

**Audit and decision.** Verify zero-dispersion behavior, exposure caps, regulation and OT bounds (including a baseline draw above 48 minutes), and exact rescoring. Report median drift, 50% and 80% coverage and width, lower and upper misses, minutes and FPTS CRPS, median MAE, and strict-threshold Brier scores. Predeclare the minimum coverage gain and tolerances for width and accuracy. Include a positive control that widens genuinely undercovered draws and a control where an already calibrated distribution should gain nothing. Use fresh, pre-tip evidence for a release recommendation.

### 2. Measure signed median bias by player context

**Owner and design.** Build a paired scorecard using `actual − forecast P50` for FPTS and minutes. Positive values indicate underprojection. Compare the serving model, a season-to-date played-game median through the origin, and the frozen `recent_workload` arm. Grade the same verified played outcomes and show full-cohort availability and fallback counts separately. Report signed median error, mean signed error, MAE, fraction above P50, sample counts, and paired uncertainty by ISO week. Slice by stable role, first few NBA appearances, injury return, and expansion or contraction. Separate origin-known context from realized sustained workload labels, which belong to grading.

**Audit and decision.** Verify repeated origins do not inflate sample sizes, and check DNP, zero-history debut, hot shooting, overtime, and provisional stat rows. Use a traceable Murray example to show the comparison and sample size. If bias recurs across earlier blocks, predeclare a pooled center adjustment before testing on fresh cases. Start with a shrinkage-weighted change to minutes and per-minute opportunity rates at a verified role shift. Keep shooting conversion on its existing slower update. Compare the adjustment alone against raw, independently of Task 1's dispersion transform. Report where evidence is too sparse or inconsistent to justify an adjustment.

### 3. Estimate opportunity redistribution after confirmed teammate absences

**Owner and design.** Compare the same simulator with and without an adjustment triggered by an official teammate absence known before the forecast. Estimate recipient changes in minutes and per-minute shot attempts and assist opportunities separately. Start with within-player and same-team role comparisons, partially pooled by absent teammate role and recipient role. Use actual opportunity denominators where verified and label box-derived proxies separately. Fit on earlier games, shrink sparse effects toward the pooled estimate, and use the unadjusted baseline when evidence is insufficient. Combine redistribution with a feasible rotation budget only as a separate ablation after measuring the effect on individual forecasts.

**Audit and decision.** Verify late reports only affect later origins. Include return-to-lineup, multiple absences, a trade or team change, missing roster/status evidence, and a no-absence control. Check that overlapping adjustments do not double-count the same minutes and opportunities. Grade signed and absolute error in minutes, attempts and assists, FPTS CRPS, interval calibration, and coverage over all eligible absence cases. Use verified backtests as diagnostics when origin-known injury history is sparse. [Rotation study and evidence limits](../implementation/part-2-task-5-team-rotation-20261230-211358.md)

### 4. Isolate the value of closing-game tendencies

**Owner and design.** Compare the released quarter and closing path with a closing-off ablation that keeps the ordinary quarter features, role weights, scoring and shared simulation inputs fixed. Use reconciled on-court windows to estimate player closing exposure and per-minute opportunities. Separate shot volume from conversion. Any probability of a close finish must come from pre-tip inputs. Use the realized score margin only for grading or a separately labelled diagnostic. Compare all eligible cases and the matched subset with enough verified closing history. Include Murray as a traceable example alongside other players.

**Audit and decision.** Check close and lopsided games, overtime, mismatched substitutions or quarter totals, sparse history, and no closing evidence. Ensure the closing-off comparison uses the same eligible donors and records any unavoidable changes to exposure. Grade fourth-quarter minutes and volume to explain any effect, then judge the change on full-game FPTS CRPS, MAE, coverage, and strict-threshold Brier. Keep dashboard projections at full-game granularity. [Current closing path](../model/model.py:1328)

## Part III. Additional NBA player data experiments

Test five NBA data groups as independent additions to the current forecast. Start with lineup exposure and rotation, then add tracking groups as source coverage permits. A read-only inventory found **zero** rows in both `player_advanced_features` and `opportunity_features`. The closing archive has **1,712 reconciled games and 8 rejected games**. Audit when those inputs were available for each forecast before relying on them in a replay. Begin with local archives and the existing Python extractors. Use a bounded sample of dated public NBA and play-by-play sources when local coverage is missing. [Source inventory and methodology](../research-notes/data-acquisition.md) · [Advanced feature extractor](../model/advanced_stats.py)

**Shared comparison.** Before grading, freeze the cohort, feature definitions, chronological fit cutoffs, scoring, sample minima and gates. For every feature group, compare the released model with the same model plus that group on the same player-games, using paired draws where supported. Test effects on the Monte Carlo path and the role scenario separately when a feature applies to both. Retain a local-data fallback. Count usable inputs and fallback reasons on the full eligible population, then report paired results on the supported subset. Grade stat- and minutes-level error, FPTS CRPS and median MAE, 50% and 80% interval coverage and width, and strict-threshold Brier. Use provider, unit, game/player identity and availability timestamp in the compact feature records. Distinguish recorded zero, missing and rejected source data. An inspected historical window supports diagnostics. A genuine fresh forecast comparison follows the Part I capture checks.

### 1. Lineup stints and on-court possessions

- Derive five-player lineups, stint durations, offensive and defensive on-court possessions, and teammate overlap from reconciled rotations and play-by-play. Reuse the possession denominator contract. Record possession definition and overtime separately. Verify five players per team per valid interval, player exposure against the official box, team-minute totals and possession boundaries. Reject or flag games with ambiguous substitutions.
- Compare minutes-based rates with possession-based exposure first. Then test a separate lineup-conditioned arm using historical teammate overlap, shots and assists with partial pooling. At a forecast origin, use available lineup and confirmed absence evidence with a pooled fallback. The actual target lineup can appear in an oracle diagnostic only. Hand off exposure and lineup fixtures to Tasks 2–5 and the Part II teammate-absence comparison.

### 2. Touches, possession time, drives, and shot volume

- Verify source-native touches, possession time in seconds, drives, and attempts by 2PT, 3PT and FT. Compare the existing box-score opportunity rates with rates augmented by those recent usage signals. Test touches, seconds and drives as separate groups first. Use reconciled shot attempts alone as a separately named box/play-by-play arm where tracking is missing.
- Use an earlier-only fit to estimate whether those signals predict sustained workload changes. Grade next-game shot volume and FPTS plus the episode grader's false alerts and delays. Include hot shooting at unchanged volume, increased volume at unchanged conversion, and a legitimate recorded zero.

### 3. Potential assists and rebound chances

- Use genuine provider opportunity counts as denominators. Fit opportunity volume separately from conversion, and preserve the league's separate offensive and defensive rebound scoring. Fit side-specific chances only when the provider reports them. When only total rebound chances exist, use the documented shared-denominator contract and check that observed or simulated side totals respect available chances.
- Compare per-minute or per-possession box counts against direct potential-assist and rebound-chance arms, one stat family at a time. If tracking is sparse, test on-court missed-shot or possession proxies as separately named arms. Credited assists on made shots alone cannot identify potential assists. Test zero opportunities, a missing denominator, and a real counted conversion. Verify full-line rescoring. [Opportunity denominator contract](../model/opportunity_denominator.py)

### 4. Shot location and contest context

- Test shot zones from reconciled event locations first. If verified tracking is available, add contest distance and catch-and-shoot versus pull-up classification in separate ablations. Use earlier shots to estimate pooled conversion by shot type and shot mix. Feed forecast attempts and makes into the same box-score scorer so that missed attempts and made threes carry the correct league weights.
- Check coordinate orientation, units, made and missed shot coverage, including shots with unknown location or tracking. Compare volume and conversion calibration separately, then FPTS and upper-tail accuracy. Keep the features derived from actual target-game defenders or shot mix confined to grading or an explicitly labelled oracle.

### 5. Rotation by score margin and foul count

- Extend the Part II closing ablation with reconciled substitution and personal-foul timing. Derive first substitution, fourth-quarter re-entry, minutes by score-margin state, and minutes after a player enters foul trouble. Keep separate regulation and OT exposure. Estimate the frequency and impact of those states from earlier games. Simulate possible states from pre-tip evidence. Reserve realized margin and fouls for grading or oracle comparisons.
- Compare the existing closing model, score-margin rotations, foul-sensitive rotations, and their combination only if the standalone arms are supported. Verify an early foul-related exit, normal fourth-quarter return, blowout rest, an ambiguous substitution, and overtime. Grade minutes downside and FPTS tail calibration alongside paired overall accuracy.

## Merge instructions for Part I

1. Fixes 2 and 3 are complete. Fix 1 remains active against the common baseline and slot fixture; the coordinator owns shared changes to the capture module and its tests. Integrate its clock contract first, then rerun the completed resume-recovery and grader-validation checks. Fix 5 can proceed independently.
2. Run the normal capture, resume, and grade commands through a two-slot interruption and recovery. Verify that bad timing or mismatched provenance produces zero release-eligible pairs and that replay preserves forecast bytes and original publication evidence.
3. Run `model.test_pretip_capture`, `model.test_pretip_grade`, `model.test_prospective_contract`, and `model.test_prospective_eval` with the pinned interpreter. Verify the original first-pair hashes, saved API reads, and serving model. Use restored databases for write tests.
4. Complete Fix 4 after the capture and grading checks pass. Record the integrated revision, test results and artifact manifests. Archive completed fixes and clean up scratch under the [project workflow](workflow.md#editing-and-update-instructions).

## Merge instructions for Part II

1. The coordinator owns the exported case identity, draw format, scoring revision, origin rules and holdout manifest. Dispatch Tasks 1 and 2 as independent first-wave briefs. Give Tasks 3 and 4 the shared fixture and authorize evidence inventory and fixture work in parallel. Use separate experimental adapters and targeted tests. The coordinator reconciles shared simulator and scorecard changes.
2. Integrate the raw and recent-workload controls first. Verify fixed-seed parity and a same-case scorecard. Merge Tasks 1 and 2 independently so width changes and center changes each have a standalone comparison. Grade their combination as a separate predeclared arm if both stand-alone tests merit it. Integrate Tasks 3 and 4 independently with controls for sparse or missing source evidence. Keep already inspected samples diagnostic.
3. Start fresh capture only after the Part I checks pass and the applicable protocol is frozen. Each handoff includes exact commands, data vintages and fit cutoffs, manifests, fallback counts, matched scores, and an explicit blocked reason for unsupported sources. Verify coherent rescoring, no post-origin inputs, and normal serving reads from the integrated copy. Reviewer approval and sufficient fresh evidence are required before promoting any arm. Use the [workflow](workflow.md#editing-and-update-instructions) for documentation, cleanup and milestone commits.

## Merge instructions for Part III

1. The coordinator publishes the feature record, exposure definition, shared case manifest and scoring contract. Dispatch all five source inventories and fixture builds in parallel. Task 1 owns the exposure export. Tasks 2–5 build against versioned fixtures until reconciled real exports are ready. Coordinate shared extractor edits through the integration owner.
2. Integrate the Task 1 provider first. Wire Task 5's rotation adapter into the existing Part II closing ablation. Integrate Tasks 2–4 independently with source-native and proxy inputs kept distinct. Assert that missing tracking triggers the declared fallback and that late additions cannot backfill an earlier forecast. Verify releases from the same frozen comparator and record results and usable counts per feature group.
3. Run existing advanced, opportunity, closing and period regressions plus an end-to-end replay through the normal experimental runner. Validate score and minute alignment, exact rescoring and full-cohort coverage from integrated artifacts. Record source gaps with verified counts and continue other tracks. Keep raw archive pulls temporary and retain only compact features, fit manifests and enough forecast evidence to reproduce scores. Use the [project workflow](workflow.md#editing-and-update-instructions) for verification, cleanup and milestone commits.
