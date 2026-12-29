# Implementation records

Use the [historical run summaries](../plan/directory.md#historical-run-summaries) to find the merge, audit and evidence for a specific phase. The [active backlog](../plan/tasks.md) lives in `plan/`.

| Path | Contents |
| --- | --- |
| `merge-*.md`, `merge-log-*.json` | Integration decisions, checkpoints and logs. |
| `audit-*.md`, `goal-corrective-*.md` | Independent findings and corrective assignment handoffs. |
| `part-*-task-*.md`, `feature-*.md` | Feature implementation, model experiments and predeclarations. |
| `integration-source-manifest-*.json` | Live or historical source inventories and their checksum sidecars. |
| `artifacts/`, `archived-corrective-handoffs/` | Reproductions, rollback inputs and retained verification evidence. |
| `fixtures/`, `contract/`, `manifest/`, `scripts/` | Support material for historical runs and reproducibility. |

Historical records and checksummed artifact paths are retained in place so saved reports and prototypes remain reproducible.

## Stage 2 prospective evaluation (2026-12-28)

- [Provisional protocol decisions](stage2-provisional-protocol-decisions-20261228.md)
- [Live-capture implementation decisions](stage2-live-capture-implementation-decisions-20261228.md)
- [Final provisional predeclaration](prospective-predeclaration-stage2-20261228.md)
- [Stage 2 pre-capture package](stage2-pre-capture-20261228/stage2-pre-capture-report.md)
- [Source-coverage audit](evaluation-run-20261228/source-adapter-report.md)
- [Live-refresh rehearsal](evaluation-run-20261228/live-refresh-rehearsal-report.md)
- [Archive/final-coverage conflict fix](evaluation-run-20261228/archive-refresh-conflict-fix.md)
- [Live-capture runner](scripts/stage2_live_capture_20261228.py) and [focused tests](../tests/test_stage2_live_capture.py)
- [Live-capture preflight/start-confirmation tool](scripts/stage2_live_preflight_20261228.py) and [tests](../tests/test_stage2_live_preflight.py)
- [Live-capture operator runbook](stage2-live-capture-runbook-20261228.md)
- [Storage, capacity and retention record](stage2-storage-retention-20261228.md)
- [Final live-capture rehearsal smoke](evaluation-run-20261228/live-capture-smoke-report.md)
- [Live-capture readiness and start checklist](stage2-live-readiness-20261228.md)
- [Backtest-only evaluation completion](evaluation-run-20261229/backtest-completion-report.md)
- Official append-only stores: `data/eval/prospective-2027/confirmation/` and `data/eval/prospective-2027/holdout/`
