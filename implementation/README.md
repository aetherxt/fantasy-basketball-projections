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
