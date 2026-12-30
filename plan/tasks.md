# Tasks

## Start here

| To reproduce | Read or run from the project root |
| --- | --- |
| Find the pipeline and its inputs | [Directory map](directory.md#main-pipeline) · [Project plan](plan.md) |
| Serve the local API or read a saved forecast | [Runbook](runbook.md#run) · [CLI and API usage](../usage.md) · [OpenAPI contract](../fantasy_projections/openapi.json) |
| Trace refresh, prediction, or a historical read | [CLI and HTTP entry point](../fantasy_projections/__main__.py) · [Refresh and saved reads](../fantasy_projections/service.py) · [Origin-scoped evidence and replay](../fantasy_projections/replay_origin.py) · [Forecast model](../fantasy_projections/model.py) |
| Set up safe scratch, write a task, or verify a merge | [Project workflow](workflow.md) · [File organization](workflow.md#file-organization) · [Temporary directories and database copies](workflow.md#baseline-workspace-and-storage) · [Regression test commands](../tests/README.md) |
| Review the model evaluation method | [Archived evaluation protocol](next-model-improvements-legacy.md#evaluation-protocol) · [Algorithm research](../research-notes/algorithm-research.md) · [Source and data methodology](../research-notes/data-acquisition.md) |
| Trace why a contract or test exists | [Implementation records index](../implementation/README.md) · [Completed task index](next-model-improvements-legacy.md) |

## Completed work

### Task 1. Online role update research — complete

- Reviewed published statistical research, NBA forecasting methodologies, and GitHub repositories for rookie debuts, injury returns, and midseason role changes.
- Audited the current HMM, the December results, and the local data available for replay. Shortlisted an HMM dispersion adjustment and a pooled online update for minutes and opportunities, with the current model and a recent-workload baseline as controls.
- Delivered the research report and draft backtest specification. [Online role update research](../research-notes/online-role-updates.md) · [Draft backtest specification](../research-notes/online-role-updates.md#backtest-specification-for-task-2)

### Cross-domain modeling literature review — complete

Reviewed evidence from macroeconomics, retail, ecology, industrial process control, longitudinal studies, weather forecasting and forecast evaluation. The review documents how to test data vintages, missing observations, partial pooling, regime persistence, calibration and coherent simulations. [Cross-domain literature review](../research-notes/cross-domain-data-modeling.md)

### Task 2. Online role update backtest — complete

Backtested the shortlisted workload, opportunity, dispersion and online-update candidates against the current role HMM on two NBA seasons (confirmation 2026-01-16..2026-04-15, final validation 2026-10-21..2026-12-15, plus the inspected December diagnostic repeat). The frozen retrospective run used verified NBA.com career-start bios, publication-timed injury reports, origin-known histories, matched case IDs, 320-draw paired seeds and predeclared gates. No candidate met the advance criteria on both gate blocks: `online_update` improved over the same fixed prior and improved interval coverage but did not beat the current path on FPTS CRPS or minutes median error and exceeded the false-breakout limit; `hmm_dispersion` passed the confirmation calibration checks but failed final validation. The serving model remains unchanged. [Final summary](../implementation/evaluation-run-20261230/online-role-updates/final-summary.md) · [Frozen plan](../implementation/evaluation-run-20261230/online-role-updates/evaluation-plan.md) · [Scorecard](../implementation/evaluation-run-20261230/online-role-updates/scorecard/tables.md) · [Replay verification](../implementation/evaluation-run-20261230/online-role-updates/replay-verification.json)

## Active work

No active Task 2 work remains. Follow-up model experiments are tracked in [model-experiments.md](model-experiments.md); any prospective confirmation test needs fresh contemporaneous origins and separate approval.
