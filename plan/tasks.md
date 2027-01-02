# Tasks

## Start here

**Keep this file open-work only.** In the same change that closes a task,
write its outcome and evidence links in [completed work](next-model-improvements-legacy.md),
remove its brief and completed status from this file, and update the dispatch
order and merge instructions. If implementation is complete but a live check,
data dependency or rerun remains, archive the implementation and leave a
short, separate task for the outstanding check. Keep the original IDs of
open tasks.

Before dispatch, inventory and hash the required inputs on the machine that
will run the work. Transfer the original gitignored artifacts for an exact
rerun. Use the [rebuild guide](implementation-agent.md) for a new data
vintage. Report code verification, historical diagnostics, genuine pre-tip
evidence and release eligibility separately.

| To reproduce | Read or run from the project root |
| --- | --- |
| See what the prospective-2027 batch delivered | [Merge report](../implementation/merge-20261231-043000.md) · [Completed work](next-model-improvements-legacy.md#prospective-2027-workload-study-and-challengers-parts-i-and-ii) · [Implementation index](../implementation/README.md#prospective-2027-workload-study-and-challengers) |
| Regrade archived H24 evidence or prepare the next study | [Runbook: prospective H24 capture and grading](runbook.md#prospective-h24-capture-grading-and-first-pair-regrade) · [Frozen protocol](../implementation/prospective-2027/protocol/protocol.json) |
| Find the pipeline and its inputs | [Directory map](directory.md#main-pipeline) · [Project plan](plan.md) |
| Serve the local API or read a saved forecast | [Runbook](runbook.md#run) · [CLI and API usage](../usage.md) · [OpenAPI contract](../model/openapi.json) |
| Trace refresh, prediction, or a historical read | [CLI and HTTP entry point](../model/__main__.py) · [Refresh and saved reads](../model/service.py) · [Origin-scoped evidence and replay](../model/replay_origin.py) · [Forecast model](../model/model.py) |
| Set up safe scratch, write a task, or verify a merge | [Project workflow](workflow.md) · [File organization](workflow.md#file-organization) · [Temporary directories and database copies](workflow.md#baseline-workspace-and-storage) · [Regression test commands](../tests/README.md) |
| Review the model evaluation method | [Archived evaluation protocol](next-model-improvements-legacy.md#evaluation-protocol) · [Algorithm research](../research-notes/algorithm-research.md) · [Source and data methodology](../research-notes/data-acquisition.md) |
| Trace why a contract or test exists | [Implementation records index](../implementation/README.md) · [Completed task index](next-model-improvements-legacy.md) |

<a id="fix-1-enforce-the-live-publication-clock-and-freeze-boundary"></a>
<a id="fix-4-verify-the-successor-h24-protocol-before-live-capture"></a>

[Completed capture and protocol fixes](next-model-improvements-legacy.md#prospective-2027-audit-fixes-part-i5-fixes-1-4-and-5)

<a id="open-items-and-continuation"></a>
<a id="p5-prospective-capture-and-grading-audit-fixes"></a>

<a id="part-i-remaining-verification-and-fixes"></a>

## Part I. Debugging

### Fix 6. Enforce model artifact availability before the origin

The first v2 slot started at `22:00Z`, but its substitute prior was built at
`22:20:47Z` after freeze, from archives assigned assumed historical
availability in scratch. The same capture used an uncalibrated baseline.
Keep those captures available for diagnostic grading.

- Bind the exact baseline calibration and candidate artifact hashes, their actual fit/creation times, training cutoffs, and source availability evidence into the next freeze. Use the verified original prior or a new fit with a new identity. Validate at preflight and grading. A nominal fit cutoff alone does not establish that a fit existed at the origin.
- Reproduce the late-built substitute. Verify that a legitimate earlier artifact qualifies, while the substitute, a hash mismatch, a post-origin fit, unknown availability and an ineligible calibration fallback are denied release credit with specific reasons. Keep separate timing eligibility and model comparison eligibility. Freeze a new protocol and store before the next qualifying origin. [Rebuild guide and provenance](implementation-agent.md#4-regrade-and-restore-evaluation-artifacts)

### Fix 7. Verify earlier slots against their own publication prefix

After a later slot appends, `resume --check-only` currently returns
`metadata_conflict` for an earlier valid slot. The earlier slot pins the
store prefix at its publication. Validate against that prefix and its append
evidence. Keep the current whole-store hash as a separate check. Verify two
successive slots, the earlier slot after a healthy append, an actual prefix
mismatch, and interrupted metadata recovery. A valid replay must preserve
records, metadata and original issue/commit evidence.
[Known resume behavior](db-consolidation.md#what-resume---check-only-does-and-does-not-check)

### Fix 8. Make data-dependent checks portable

The rotation version-gate test fails on the original machine because it
asserts two historical paths are absent. Verify the recorded historical
blocker as run metadata. Use controlled temporary roots to test absent and
present inputs, and independently verify restored artifacts when supplied.
Report real-data skips with the exact input and reason. Run the relevant
tests on a clean-data root and with the verified retained inputs.
[Failing assertions](../tests/test_challenger_rotation.py:1931) · [Transfer and hash checks](implementation-agent.md#transfer-the-original-historical-dataset)

### Verification 9. Grade outstanding captures and use restored evaluation inputs

- Regrade the four archived v2 slots when verified finals become available. Use a separate label snapshot, preserve the pending grades and captures, and keep the results diagnostic under their original provenance. Report pending, missing, verified and excluded outcomes separately. Reconcile missed slots against origin-known schedule evidence rather than inferring coverage from captured rows. [Live-run evidence](../implementation/part-1-fix-4-successor-protocol-live-run-20270102.md)
- The original machine has checksum-matched Dec. 29 replay data, the Task 2 prior and predictions, and retained refresh inputs. Verify the full required manifests on the execution machine, then run the outstanding Task 2/Part II.1 zero-history-prior impact comparisons and the full Part II.6 rotation v2 recheck. Reproduce the archived controls with their original versions, write new hashes and outputs for changed arms, and record exactly which real scenarios ran. If an input is unavailable on that machine, name it and complete independent checks. [Exact inputs and transfer steps](implementation-agent.md#transfer-the-original-historical-dataset) · [Rotation recheck](../implementation/prospective-2027/part-2-task-6/rotation-ot-fix-recheck.md)

### Fix 10. Wire the fresh dispersion study through capture and grading

The H24 producer currently builds only `released_baseline` and
`recent_workload`, and the protocol builder supports v1 and v2. A new SQLite
database cannot add a third model to that study. Add versioned arm selection
for the released simulator, its pooled minutes-dispersion variant, and
`recent_workload`. Validate the same IDs in preflight, universe row counts,
append, resume and scorecard. Grade widened-vs-raw as the primary comparison,
and report recent-workload as a reference on its matched subset. Verify the
same cases, seeds and league weights and exact rescoring. Rehearse a
three-arm two-slot capture with a missing arm and ensure the existing
two-arm historical stores remain readable. Freeze this study only after
Fix 6 passes. [Current capture arms](../model/pretip_serving.py:59) · [Protocol versions](../model/prospective_protocol.py:50)

### Fix 11. Resolve dated data revisions before experimental replay

**11a. Advanced cohort priors.** The advanced replay pools the latest
feature rows filtered by observation date. A later correction to an older
game can change the earlier prior. The fixture reproduction moved pooled
assists per 36 from 3.6 to 4.2; resolving at the original cutoff held it
steady. Fit or resolve priors using the declared fit cutoff and resolve
inputs independently at each forecast origin. Inner validation folds need
their own eligible priors. Include both prior and rolling sources in the
consumed-evidence ledger. Check that late corrections and an explicitly
post-origin fit cutoff cannot enter an earlier fit. In the same replay,
resolve team and opponent from origin evidence; the current collector
takes them from the target result row. Test a later roster correction and
an unresolved team. Keep archive-based timing approximations diagnostic.
[Prior fit](../model/advanced_validation.py:741) · [Target-row identity](../model/advanced_validation.py:510)

**11b. Opportunity revisions.** The opportunity CLI resolves features at
latest, then filters that list at each origin. With one feature active
before the origin and a correction arriving after it, the correction makes
the earlier list empty. The as-of resolver still returns the original
rate. Resolve opportunity and appearance revisions at each origin before
building rolling profiles and training samples. Reuse revision indexes to
avoid repeated full scans. Test that the original rate survives at the early
origin, the correction applies later, and an unknown availability time
cannot count as verified evidence. Exercise the CLI on an isolated fixture.
[Opportunity CLI](../model/opportunity_validation.py:571) · [As-of feature loader](../model/opportunities.py:470)


### Merge instructions for debugging

1. Dispatch Fixes 6–8 and 11a/11b independently on a common baseline. Assign Fix 10 alongside Fix 6 with a shared artifact/arm contract and a fixture clock. The coordinator reconciles the capture/grade modules and integrates 6 and 7 before 10. Verification 9 can check the retained inputs and regrade archived captures independently.
2. Verify the integrated producer, resume and grader through real entry points on isolated two-arm and three-arm stores. Cover a healthy older slot, damaged prefix, interrupted recovery, missing arm and wrong or late artifact. For Fix 11, run a replay before and after a future revision arrives and compare earlier fits, draws and eligibility. Include a later roster revision and historic rows missing availability. Rerun targeted suites and saved forecast reads. Preserve frozen bytes.
3. Archive the checked work and record remaining diagnostic or live evidence separately under the [workflow](workflow.md#editing-and-update-instructions).

<a id="part-iii-forecast-calibration-and-role-modeling"></a>

<a id="part-ii-further-modeling"></a>

## Part II. Modeling

### Forecast calibration and closing

Prepare Forecast Tasks 1 and 4 in parallel. Fresh capture for Task 1 depends on Debugging Fixes 6 and 10. Use the released path under the reference league scoring. Freeze fits, input availability rules, sample minima and gates before collecting fresh evaluation forecasts. [Earlier diagnostics](next-model-improvements-legacy.md#part-ii-follow-up-signed-median-bias-and-teammate-absence-redistribution)

#### 1. Confirm pooled minutes dispersion on fresh forecasts

**Owner and design.** Compare the released simulator, the same simulator with pooled minutes widening, and `recent_workload` as a reference. Start with Part II.4's pooled multiplier of about 1.55. Freeze the exact multiplier and any change to it using earlier data only. Scale minutes deviations around the original draw median. Keep the original center and per-minute production model fixed as far as exposure bounds permit. Regenerate coherent stat lines conditional on adjusted minutes and apply the same Sleeper scoring within each draw. Use verified lead time and compare the raw and widened arms on the same player-games and seeds. [Part II.4 report](../implementation/part-2-task-4-minutes-dispersion-20261230-210531.md)

**Audit and decision.** Verify zero-dispersion behavior, exposure caps, regulation and OT bounds (including a baseline draw above 48 minutes), and exact rescoring. Report median drift, 50% and 80% coverage and width, lower and upper misses, minutes and FPTS CRPS, median MAE, and strict-threshold Brier scores. Predeclare the minimum coverage gain and tolerances for width and accuracy. Include a positive control that widens genuinely undercovered draws and a control where an already calibrated distribution should gain nothing. Use fresh, pre-tip evidence for a release recommendation.

#### 4. Isolate the value of closing-game tendencies

**Owner and design.** Compare the released quarter and closing path with a closing-off ablation that keeps the ordinary quarter features, role weights, scoring and shared simulation inputs fixed. Use reconciled on-court windows to estimate player closing exposure and per-minute opportunities. Separate shot volume from conversion. Any probability of a close finish must come from pre-tip inputs. Use the realized score margin only for grading or a separately labelled diagnostic. Compare all eligible cases and the matched subset with enough verified closing history. Include Murray as a traceable example alongside other players.

**Replay handoff.** Reuse [role_validation.py](../model/role_validation.py:477)
in an explicitly named incremental comparison. Its legacy `currentModel`
turns both role and closing off. The released-vs-closing-off comparison
uses `fastRoleAndClosing` versus `fastRole`, or an equivalent pair produced
through the serving adapter. Verify parity with a saved release forecast for
the same frozen inputs where available. The old closing gate can recommend
promotion from one pair, so use the new predeclared distinct-game and
week minima and paired uncertainty. Verify insufficient samples cannot
produce a release recommendation.

**Audit and decision.** Check close and lopsided games, overtime, mismatched substitutions or quarter totals, sparse history, and no closing evidence. Ensure the closing-off comparison uses the same eligible donors and records any unavoidable changes to exposure. Grade fourth-quarter minutes and volume to explain any effect, then judge the change on full-game FPTS CRPS, MAE, coverage, and strict-threshold Brier. Keep dashboard projections at full-game granularity. [Current closing path](../model/model.py:1328)

<a id="part-iii-additional-nba-player-data-experiments"></a>

### Additional NBA player data experiments

Test five NBA data groups as independent additions to the current forecast. Start with lineup exposure and rotation, then add tracking groups as source coverage permits. A read-only inventory found **zero** rows in both `player_advanced_features` and `opportunity_features`. The closing archive has **1,712 reconciled games and 8 rejected games**. Audit when those inputs were available for each forecast before relying on them in a replay. Begin with local archives and the existing Python extractors. Use a bounded sample of dated public NBA and play-by-play sources when local coverage is missing. [Source inventory and methodology](../research-notes/data-acquisition.md) · [Advanced feature extractor](../model/advanced_stats.py)

**Shared comparison.** Before grading, freeze the cohort, feature definitions, chronological fit cutoffs, scoring, sample minima and gates. For every feature group, compare the released model with the same model plus that group on the same player-games, using paired draws where supported. Test effects on the Monte Carlo path and the role scenario separately when a feature applies to both. Retain a local-data fallback. Count usable inputs and fallback reasons on the full eligible population, then report paired results on the supported subset. Grade stat- and minutes-level error, FPTS CRPS and median MAE, 50% and 80% interval coverage and width, and strict-threshold Brier. Use provider, unit, game/player identity and availability timestamp in the compact feature records. Distinguish recorded zero, missing and rejected source data. An inspected historical window supports diagnostics. Inventory and fixture work can proceed alongside debugging. Before generating advanced or opportunity scorecards with the existing replay paths, complete Debugging Fix 11. Genuine fresh forecasts follow the capture checks.

#### 1. Lineup stints and on-court possessions

- Derive five-player lineups, stint durations, offensive and defensive on-court possessions, and teammate overlap from reconciled rotations and play-by-play. Reuse the possession denominator contract. Record possession definition and overtime separately. Verify five players per team per valid interval, player exposure against the official box, team-minute totals and possession boundaries. Reject or flag games with ambiguous substitutions.
- Compare minutes-based rates with possession-based exposure first. Then test a separate lineup-conditioned arm using historical teammate overlap, shots and assists with partial pooling. At a forecast origin, use available lineup and confirmed absence evidence with a pooled fallback. The actual target lineup can appear in an oracle diagnostic only. Hand off exposure and lineup fixtures to Tasks 2–5 and retain the documented artifact for a future teammate-absence comparison.

#### 2. Touches, possession time, drives, and shot volume

- Verify source-native touches, possession time in seconds, drives, and attempts by 2PT, 3PT and FT. Compare the existing box-score opportunity rates with rates augmented by those recent usage signals. Test touches, seconds and drives as separate groups first. Use reconciled shot attempts alone as a separately named box/play-by-play arm where tracking is missing.
- Use an earlier-only fit to estimate whether those signals predict sustained workload changes. Grade next-game shot volume and FPTS plus the episode grader's false alerts and delays. Include hot shooting at unchanged volume, increased volume at unchanged conversion, and a legitimate recorded zero.

#### 3. Potential assists and rebound chances

- Use genuine provider opportunity counts as denominators. Fit opportunity volume separately from conversion, and preserve the league's separate offensive and defensive rebound scoring. Fit side-specific chances only when the provider reports them. When only total rebound chances exist, use the documented shared-denominator contract and check that observed or simulated side totals respect available chances.
- Compare per-minute or per-possession box counts against direct potential-assist and rebound-chance arms, one stat family at a time. If tracking is sparse, test on-court missed-shot or possession proxies as separately named arms. Credited assists on made shots alone cannot identify potential assists. Test zero opportunities, a missing denominator, and a real counted conversion. Verify full-line rescoring. [Opportunity denominator contract](../model/opportunity_denominator.py)

#### 4. Shot location and contest context

- Test shot zones from reconciled event locations first. If verified tracking is available, add contest distance and catch-and-shoot versus pull-up classification in separate ablations. Use earlier shots to estimate pooled conversion by shot type and shot mix. Feed forecast attempts and makes into the same box-score scorer so that missed attempts and made threes carry the correct league weights.
- Check coordinate orientation, units, made and missed shot coverage, including shots with unknown location or tracking. Compare volume and conversion calibration separately, then FPTS and upper-tail accuracy. Keep the features derived from actual target-game defenders or shot mix confined to grading or an explicitly labelled oracle.

#### 5. Rotation by score margin and foul count

- Extend Forecast Task 4’s closing ablation with reconciled substitution and personal-foul timing. Derive first substitution, fourth-quarter re-entry, minutes by score-margin state, and minutes after a player enters foul trouble. Keep separate regulation and OT exposure. Estimate the frequency and impact of those states from earlier games. Simulate possible states from pre-tip evidence. Reserve realized margin and fouls for grading or oracle comparisons.
- Compare the existing closing model, score-margin rotations, foul-sensitive rotations, and their combination only if the standalone arms are supported. Verify an early foul-related exit, normal fourth-quarter return, blowout rest, an ambiguous substitution, and overtime. Grade minutes downside and FPTS tail calibration alongside paired overall accuracy.

### Merge instructions for modeling

1. The coordinator owns shared case and draw formats, feature timing, scoring and the holdout manifest. Integrate matched controls first. Keep lineup exposure and tracking providers independent until their fixtures agree. Wire the score-margin/foul track to the verified closing comparison.
2. Test every feature group and its fallback separately on the same frozen cohorts. Freeze fresh capture only after the relevant debugging checks pass. Run the advanced, opportunity, closing and period regressions plus end-to-end replays. Verify full-cohort denominators, paired uncertainty, exposure bounds, exact rescoring and ordinary saved reads.
3. Record source gaps and their impact on matched samples. Retain compact feature, fit and score evidence with reproducible commands. Archive completed diagnostics and keep the outstanding fresh comparisons active. A release recommendation requires independent review.
