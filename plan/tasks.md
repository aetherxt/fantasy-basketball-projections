# Tasks

## Start here

| To reproduce | Read or run from the project root |
| --- | --- |
| Find the pipeline and its inputs | [Directory map](directory.md#main-pipeline) · [Project plan](plan.md) |
| Serve the local API or read a saved forecast | [Runbook](runbook.md#run) · [CLI and API usage](../usage.md) · [OpenAPI contract](../model/openapi.json) |
| Trace refresh, prediction, or a historical read | [CLI and HTTP entry point](../model/__main__.py) · [Refresh and saved reads](../model/service.py) · [Origin-scoped evidence and replay](../model/replay_origin.py) · [Forecast model](../model/model.py) |
| Set up safe scratch, write a task, or verify a merge | [Project workflow](workflow.md) · [File organization](workflow.md#file-organization) · [Temporary directories and database copies](workflow.md#baseline-workspace-and-storage) · [Regression test commands](../tests/README.md) |
| Review the model evaluation method | [Archived evaluation protocol](next-model-improvements-legacy.md#evaluation-protocol) · [Algorithm research](../research-notes/algorithm-research.md) · [Source and data methodology](../research-notes/data-acquisition.md) |
| Trace why a contract or test exists | [Implementation records index](../implementation/README.md) · [Completed task index](next-model-improvements-legacy.md) |

## Starting point

The deployed `quarter-role-closing-6` forecast stays the dashboard and evaluation reference. Task 2 found that `recent_workload` had the lowest fantasy-point CRPS in both retrospective blocks and failed the predeclared false-breakout gate. This batch prepares a new pre-tip shadow comparison and implements additional challengers for controlled tests. The overnight finish line is integrated code, verified capture and grading commands, bounded diagnostic results, and a frozen protocol for arms ready to collect. Fresh outcomes follow the NBA schedule. The dashboard starts next using the existing serving API. [Task 2 evidence](next-model-improvements-legacy.md#online-role-update-backtest-task-2) · [Research and experiment rationale](model-experiments.md) · [Dashboard roadmap](plan.md#dashboard-roadmap)

## Part I. Prospective workload comparison

### 1. Reconcile Task 2 reporting and repair elapsed timing

**Owner and inputs.** One agent owns the erratum and the timing patch in [the Task 2 predictor](../implementation/scripts/eval_online_20261230_predict.py). Read the [original report](../implementation/evaluation-run-20261230/online-role-updates/final-summary.md) and [scorecard JSON](../implementation/evaluation-run-20261230/online-role-updates/scorecard/scorecard.json) as frozen evidence.

**Implementation.** Recompute the role-off minus current minutes median MAE and the online-updater minus current CRPS for each block. State whether each change met the frozen criterion. Correct forecast-availability denominators separately for eligible scored cases, focal cohorts and distinct outcomes. Document that the elapsed-time bug subtracts a monotonic start from wall-clock time. Use monotonic time for both reads in future runs.

**Audit and handoff.** Include the exact calculations and source hashes in an erratum. Show a small timed batch with plausible nonnegative elapsed values and unchanged predictions for fixed inputs and seed. Preserve the original reports, artifacts and checksums. Record the original source commit for historical verification.

### 2. Test role-episode grading

**Owner and inputs.** One agent owns the episode grader and its fixtures. Use retained Task 2 predictions, episode IDs, labels and [original definitions](../implementation/evaluation-run-20261230/online-role-updates/evaluation-plan.md#early-response-and-false-alarms). Implement a separately importable evaluation function so Part I.4 can integrate it.

**Implementation.** Reproduce the original next-game metric, including the +3-minute median forecast trigger and +4-minute realized minutes cutoff. Test a separate sustained-expansion metric. Use one alert per player episode and arm, the earliest qualifying revision among the first five eligible H24 targets after the trigger is known. Freeze the pre-trigger baseline. Label persistence from the next five verified played appearances after the trigger using the frozen minutes and opportunity definitions separately. Censor episodes with fewer than three observed appearances and report three-to-four-game follow-up separately from complete episodes. Count each episode once, report false alerts among alerts, missed changes among sustained episodes, and response delay. Compare stable-role, overtime and hot-shooting controls. Use post-trigger outcomes only as grading labels.

**Audit and handoff.** Cover a durable change, isolated spike, repeated origins, a late or corrected final, DNP, and censored follow-up. Hand off the tested function, field definitions, label denominators and a suggested decision rule based on earlier evidence. If the data cannot justify a threshold, label this endpoint descriptive and keep activation pending. Carry forward the original 25% result and original decision as issued.

### 3. Build the pre-tip producer and serving adapters

**Owner and inputs.** One agent owns capture/source adapters and the capture command. Reuse [service.py](../model/service.py), [online_role_eval.py](../model/online_role_eval.py) and patterns from the [closed capture runner](../implementation/scripts/stage2_live_capture_20261228.py). Work to the shared contract below.

**Implementation.** Enumerate eligible player-games from origin-known roster and schedule, independently of whether an arm forecasts. Obtain the deployed baseline through the ordinary settings and calibration path. Pin recent-workload parameters, prior, simulator and fallback to retained Task 2 artifacts. Give any required refit a new identity and a cutoff strictly before the first origin. Pass both arms the same origin-known inputs, scoring revision and official injury rule. Capture the actual issue timestamp and the resolved schedule revision. Use paired seeds where supported. Append one immutable record or explicit abstention per arm and canonical case to an isolated evaluation store. Log the forecast's consumed evidence and actual calibration so the grader can distinguish verified serving outputs from diagnostic reconstructions.

**Audit and handoff.** Exercise an eligible pair, a debut with a baseline abstention, official Doubtful/Out zero, revised tipoff, post-tip issuance, duplicate replay, and interruption before publication. Verify no write to the main database and no target final exposed to the forecast adapter. Export exact capture and resume commands, a synthetic fixture consumed by Part I.4, and a read-only live preflight.

### 4. Build the grader and freeze the protocol

**Owner and inputs.** One agent owns final-label ingestion, grading, scorecard and protocol draft. Develop against a contract-shaped capture fixture before Part I.3 lands and use a test stub for I.2 until its grader is available. Reuse the project's verified final and scoring evidence resolvers.

**Implementation.** Join canonical player-game identities and verified label revisions after capture. Resolve schedule changes before choosing eligible revisions. Retain original forecasts through late or corrected finals and make repeated grades for the same label revision idempotent. Keep played game CRPS and minutes MAE on common eligible pairs. Report issued, official-zero, verified DNP, pending, missing, fallback and diagnostic counts on the full eligible cohort separately from matched performance. Use regular-season games. For H24 require both the common input origin and actual publication within 30 minutes of 24 hours before the origin-known tipoff. Select the latest common eligible origin in that slot, show each arm’s eligible issuance or absence reason in the coverage table, and verify actual publication was also before final tipoff. Exclude revised game identities or unverified tipoff from the primary score with a reason. Freeze that rule, any secondary lead windows, scoring revision and strict Brier thresholds, effect margins, stop date and eligibility before prospective collection. Keep secondary origins outside the H24 primary aggregates. Use 500 distinct verified played outcomes over eight ISO weeks as the headline minimum, with focal minima predeclared and small cohorts descriptive. Start with the original 1% CRPS target and paired 95% week-block upper bound below zero, the original minutes, Brier and coverage tolerances, and the separately frozen episode rule from I.2. Report 50% and 80% coverage and widths, minutes median MAE, CRPS, strict-threshold Brier, paired uncertainty, origin counts and episode metrics. Analyze verified debuts, first few appearances, returns and sustained expansion/contraction separately.

**Audit and handoff.** Verify the pair and the candidate-only debut against independently expected denominators. Test strict ties, DNP versus pending, rescheduling, a corrected final and an invalid comparator. Run the same command against the I.3 real producer during integration. Freeze approved study artifacts after dry-run verification and before the first eligible publication. When there is an eligible fresh window, record the first pair. Otherwise report the exact timing or evidence blocker and the ready-to-run schedule. A diagnostic comparator cannot qualify an arm for release.

## Part II. Prospective model challengers

Each task owns an experimental adapter, its focused tests and one bounded retrospective diagnostic or a documented feasibility blocker. Use the shared input envelope, scoring and evaluation runner. Use 320 aligned draws per eligible case for the main comparison. Fit on earlier chronological folds, group multiple origins for the same outcome, and label already inspected blocks as development or diagnostic. Start stub-based work in parallel. The frozen Part I pair may collect while Part II is being integrated. Register ready challengers in a separately versioned protocol with fresh eligible origins, frozen fits and declared comparisons. The reviewer selects which diagnostic arms to advance. Use the strongest simpler eligible arm as the additional control where indicated. No candidate can enter the dashboard from this batch.

### 1. Comparable-player opening-role prior

**Implementation.** Compare the current broad rookie/return pool in [online_role_eval.py](../model/online_role_eval.py) and [thin_history.py](../model/thin_history.py) with a partially pooled prior stratified by pre-tip position, age and verified draft band where supported. Learn effective sample-size shrinkage on earlier development folds. Fit minutes and opportunities separately. Keep the player's established per-minute rates with exposure-based shrinkage for injury returns. Use broad rookie, return or league strata when candidate covariates or comparable donors are missing. Run both arms through the same simulator with the same update rule.

**Audit and handoff.** Include a verified debut with zero personal history, a thin-history midseason promotion, a return with meaningful pre-injury history, and missing draft data. Confirm no later bio or first NBA box enters a debut forecast. Report cohort coverage before matched accuracy, first-through-fifth appearances, debut counts by rookie class and minutes calibration. Give the coordinator a prior artifact and simulator adapter. Single-class results are descriptive.

### 2. Robust online workload update

**Implementation.** Compare the existing `recent_workload` against a fast workload state with a robust change trigger. Track minutes and per-minute opportunities separately. Standardize residuals by earlier pooled scale, clip each update's influence, and require repeated same-direction evidence before shifting to a fast forgetting rate. Fit clipping, persistence and decay parameters on earlier chronological folds. Keep slower exposure-weighted conversion in both arms. OT minutes must be isolated in reconciled data or flagged for the robust update. Use actual exposure for rates and verified zero attempts as zero opportunity events. Missing opportunities leave that state untouched.

**Audit and handoff.** Inject persistent increases and decreases, isolated overtime, an early exit, a hot-shooting game and missing attempts. Check that a duplicate final is idempotent, a late final leaves earlier issued forecasts unchanged, and a correction matches a prefix rebuild. Export one-step forecasts and use the Part I.2 episode grade. Evaluate response delay, missed sustained shifts and false alerts with per-game accuracy. Keep the base control runnable for II.3.

### 3. Duration-aware role transitions

**Implementation.** Compare a constant transition hazard with a discrete-time duration-dependent hazard on the same role emissions and workload baseline. Model stable, temporarily shifted and persistent roles using only as-of evidence, such as appearances since the shift and teammate availability when verified. Use a pooled duration curve for sparse player histories and include right-censored episodes in the fit. Verify independently using a fixed workload adapter, then optionally compose with the frozen II.2 output using the same case set.

**Audit and handoff.** Test a short rotation opportunity reverting after a teammate returns, a durable midseason increase, no teammate evidence and season-end censoring. No realized return date may enter the prior origin. Report early and late forecast horizons separately and isolate the effect of duration from any changed emissions or update rule.

### 4. Role- and lead-aware minutes dispersion

**Implementation.** Extend the existing dispersion transform in [online_role_eval.py](../model/online_role_eval.py). Compare raw, pooled dispersion-only and partially pooled scale variants using earlier out-of-fold final-draw residuals. Stratify by actual forecast lead time, role uncertainty and verified history depth. Shrink sparse groups to the pooled transform. Center on the issued median, bound minutes to valid game exposure, and report any post-bound median shifts. Feed transformed exposure through the same count/shot simulator or the existing coherent line generator before rescoring.

**Audit and handoff.** Check sparse buckets, near-tip and multi-day leads, zero dispersion, minute caps, overtime and exact rescoring after transform. Hold base minutes center and opportunity model fixed as far as bounds permit. Report 50% and 80% coverage and width, median drift, tail calibration and FPTS CRPS. Distinguish forecast lead from days between a player's games.

### 5. Shared team rotation and feasible minutes

**Implementation.** Build a game/team scenario sampler that draws availability/rotation context once per team draw, from origin-known evidence. Keep official status policy unchanged. Allocate regulation and shared OT minutes to eligible players by projecting independent target exposures onto the feasible total under player bounds. Account for unmodeled players with a residual rotation bucket. The budget is 240 regulation minutes plus 25 per OT period per team. Regenerate count and shot draws conditional on the resulting exposure. Compare with the same simulator using independent exposures.

**Audit and handoff.** Test two players competing for the same open minutes, a confirmed teammate absence, a bench player missing from the feed, infeasible caps, no OT and shared OT. Fail or abstain on infeasible inputs with a reason. Grade individual calibration, minutes transfers and constraint hit rates. A simulation using the realized lineup belongs in a separate upper-bound diagnostic. Provide aligned team draw IDs and a feasible rotation fixture to II.6.

### 6. Joint weekly and matchup draws

**Implementation.** Compare existing independent weekly paths in [weekly.py](../model/weekly.py) with a joint variant using complete lines and common draw IDs. Test same-game dependence and cross-game role persistence independently before combining them. Use a rank-based coupling of whole player-game draws where feasible so the dependence-only ablation preserves each marginal. Test II.5's feasible team draws as a separate combined arm. Select legal lineups from as-issued medians before any simulation or outcome join. Keep verified settled scores fixed, include eligible bench players, and use each player at most once and one counted game per slot. Compute win/loss/tie distributions and weekly high CRPS using verified game sets.

**Audit and handoff.** Test shared opponents, schedule correction, a one-game week, restrictive slot plus flex, a fixed settled slot and a tie. Recheck exact custom scoring and strict beat probabilities. Use schedule/lineup fixtures before II.5; swap in its actual fixture in integration. Report matchup reliability and joint metrics only on supported cases. Real locked-choice grading remains deferred.

### 7. Adaptive ensemble

**Implementation.** Compare the best fixed component and a frozen simplex mixture with the same mixture updated using only already-issued forecasts whose verified labels were known before the next update. Fit the fixed mixture on prior chronological OOF exports. Use a pooled, regularized update on recent component CRPS with a weight cap and a prior pull toward the fixed weights. Tune the decay and caps in development. For each joint draw, select one compatible component and retain its full line/dependence semantics. Define score-only and rescoreable mixtures separately and predeclare deterministic fallback when a component is missing.

**Audit and handoff.** Test delayed and corrected finals, ties, missing components, scoring or case mismatches, and resume with exactly the same weights. Respect the same cohort across matched runs and show coverage over the full cohort. Report CRPS, calibration and week-to-week weight stability against frozen and single-component controls. Develop against fixture exports. Fit real weights only after earlier paired exports exist and bind the fit cutoff to the ensemble manifest.

### 8. Shared sequence minutes benchmark

**Implementation.** First inventory dated league-wide player-game coverage and verified observation times. If there is sufficient legal input for rolling-origin fits, implement a compact global autoregressive minutes model inspired by DeepAR. Use a bounded distributional head with player histories, as-of covariates and missingness indicators, followed by the same coherent downstream simulator. Include an unseen-player fallback to the pooled prior. Train on earlier chronological folds with a held-out player slice, and keep `recent_workload` and II.1 as controls. Prefer a locally trained model. Any pretrained model requires auditable data-vintage and overlap checks before its results can enter the comparison.

**Audit and handoff.** Cover cold starts, missing covariates, no DNP-as-played zeros, repeatable fit and forecast cutoffs, and a held-out-player control. Report paired minutes scores, calibration and debut coverage before assessing FPTS. Run a bounded proof of concept only if coverage and memory support it. Otherwise hand off the runnable feasibility probe, its output and the specific evidence needed for a fit.

## Implementation order and shared handoff

1. **Coordinator publishes the contract first.** Pin one source commit, input snapshot/manifest, scoring revision and test environment. Use a single read-only reference DB with private writable copies only where needed. Publish one versioned example with a normal pair, an official zero and an abstention. Assign module and fixture ownership before dispatch.
2. **Parallel first wave.** Dispatch I.1, I.2, I.3 and I.4 independently. In Part II, dispatch 1–5 once the fixture is available, along with 6 and 7 on fixture inputs and 8 on its data inventory. Give each agent only its brief, required references and the contract. Limit concurrent heavy jobs with `free -h`, measured per-worker peak RSS, a memory-aware hard cap and disk headroom. Reserve a staggered slot for bounded retrospective runs.
3. **Real handoffs.** I.4 consumes I.2's real episode grader and I.3's real producer. II.3 can be verified independently, then checked with the II.2 adapter. II.6 consumes II.5's aligned team draw package. II.7 consumes compatible, genuinely earlier OOF component exports. II.8 consumes II.1's prior only after the prior's independent control is verified. A stub handoff supports parallel coding. Mark a missing real dependency as pending in the final report.
4. **Reviewer handoff.** The implementation coordinator integrates and tests the batch in a local copy. The reviewer owns independent matched comparisons, candidate selection, gate conclusions and final release decisions. Fresh capture can proceed for the frozen Part I pair on its own schedule. Keep Part II evidence and model choices separate from that pair's protocol.

**Minimum producer/consumer contract.** The manifest identifies the protocol, representation, scoring and candidate artifact versions, source/fit hashes, draw count, seed, and origin/cutoff policy. The canonical case binds season, NBA game ID, NBA player ID, league/scoring revision and scheduled origin slot. Record forecast revision, actual issue UTC, verified tipoff UTC and schedule revision, fit and consumed-source cutoffs, evidence IDs and provenance separately. A result carries arm status/reason, aligned draw IDs and minutes plus FPTS or exact reconstructible coherent box lines, with joint group IDs when applicable. Verify stat identities and exact league rescoring for box lines. Status zeros, missing forecasts, verified nonappearances and missing finals carry distinct reasons. Final evidence and its revision ID are grader inputs and live in a separate package. Use one canonical row per arm/case/revision; distinguish immutable replay from a conflicting duplicate. Agents pass the coordinator their actual schema, tests, checksum manifest, expected draw/origin counts and command to reproduce one package.

## Merge instructions

Use the pinned interpreter and current package paths. A smoke set from the project root is:

```sh
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python -m unittest \
  model.test_online_role_eval model.test_online_cohorts model.test_online_grade \
  model.test_prospective_capture model.test_weekly_release \
  model.test_api_contract model.test_saved_forecast_reads
```

Run task-owned suites during each checkpoint and the full suite with loopback at final integration, using the current `model.test_*` package names.

| Checkpoint | Merge and ownership | Evidence required before proceeding |
| --- | --- | --- |
| 0. Baseline and fixture | Coordinator owns shared types, schema, manifest validation, case fixture and run entry points. Shared edits to service, replay, tests or documentation arrive as focused patches. | Fixture round trip with explicit missing states. Check the input cutoffs and hash identities; reject a mismatched scoring revision, draw IDs or malformed lines. Record the integrated source revision. |
| 1. Task 2 audit | Apply I.1's minimal patch and link the erratum; merge I.2's episode metrics and test fixture. | Verify archived manifests against their original source, reproduce scorecard arithmetic and episode labels, and confirm plausible timing in a bounded run. |
| 2. Prospective producer and grader | Apply I.3, then I.4. Wire the real I.2 grader, remove the fixture stand-in from the executable path, and publish runbook commands. Keep the capture writer and label reader separate. | Run real-serving preflight and a separate fixture grade via the integrated commands. Verify both normal and missing arms, official zero, schedule change, late or corrected final, duplicate retry, cutoff rejection and baseline calibration provenance. Save the frozen protocol and actual start status. |
| 3. Individual challengers | Merge II.1, II.2 and II.4 independently, then II.3 and II.8's eligible adapter or feasibility probe. Coordinator reconciles adapter registration once. | Run each arm beside its simpler control from the same origin and seed. Verify a real fit cutoff, abstention reasons, sparse cases, minutes/box invariants and scoring. Keep conditional or fixture-only paths explicit. |
| 4. Team and ensemble challengers | Merge II.5 before II.6 real-package joint tests. Merge II.7's validator and fit pipeline against compatible earlier exports after the required component producers. | Verify feasible team totals, single-slot and one-game behavior, marginal preservation for dependence-only arms, strict ties, exact line rescoring and ensemble label cutoff checks. Report separately whether earlier real exports were available. |
| 5. Integrated verification | Coordinator reruns the grouped tests and clean-checkout round trips, then hands one integrated revision and report to the reviewer. | Compare normal roster and lookup reads with the baseline, confirm refresh-on-request and serving defaults, and reproduce one bounded experimental run and paired scorecard from the integrated commands. Label test fixtures, retrospective replays and genuine prospective counts separately. |

- Apply focused patches to the common integration revision. Keep an ordered log with task ID, files, contract/hash changes, targeted commands and pass/fail evidence. Rerun producer/consumer tests when a shared interface changes. If eligible cases, fit policy, scoring, provenance or draw representation change after freeze, assign a new protocol version and regenerate only affected packages under the new manifest. Keep previously issued forecasts immutable.
- Each handoff includes the baseline commit, patch, exact commands, test results, source and artifact hashes, cutoff and cohort counts, fallback rates, and open dependencies. The coordinator owns registration, any shared migrations, scorecard wiring, and the final status and evidence links. Use the [report naming rules](workflow.md#implementation-documentation-naming).
- Keep compact durable artifacts and one recovery point as applicable. Before closing, verify commands run without the temporary copies, remove finished worktrees and run-owned scratch, and log any retained dependency. Archive completed tasks with report links. Leave live collection or unresolved comparisons as specific open items. Commit and push verified milestones under the [project workflow](workflow.md#editing-and-update-instructions).
- When tasks change, update the dispatch order, ownership and this merge sequence together. Preserve stable task IDs within each part and keep the first open goal in place.
