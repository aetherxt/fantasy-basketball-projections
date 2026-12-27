# Subagent work area

Use this area only for temporary isolated track copies, integration copies, frozen working baselines, shared input files and run state. Keep the single pinned Python environment at `../.venv` and durable backups in the main project's `data/backups/`.

The `data`, `fantasy-web`, and `research` symlinks preserve the parent workspace layout for nested tracks. Never follow those links when cleaning up.

After each verified handoff, remove redundant completed tracks. At the end of the merge, verify durable reports, manifests, reproducible artifacts and baseline backups, then remove the remaining completed run directories and scratch files. Keep this README and the parent-layout symlinks. Follow the [cleanup checklist](../../plan/workflow.md#required-cleanup-of-completed-implementation-runs).

Historical copies cleared in the previous cleanup are indexed in the [completed work archive](../../implementation/artifacts/historical-work-archive/README.md).

## D promotion handoff

Main contains the D staging source as of the [promotion report](../../implementation/merge-20261226-163115.md) plus the completed promoted-main debug fixes recorded in the [debug batch merge report](../../implementation/merge-20261227-051122.md). Use [tasks.md](../../plan/tasks.md) for the active evidence and verification backlog. The frozen pre-D baseline, D staging copy and `d-goal-tools` were retired after the debug batch closed; the rollback patch/source archive and retired tool copy are under [implementation/artifacts/main-debug-d-20261227-051122/](../../implementation/artifacts/main-debug-d-20261227-051122/).

The 50 D assignment copies were retired after exact reconstruction from the frozen baseline and selected patches was verified. The [patch inventory](../../implementation/merge-log-d-20261226-144500.json) identifies the input for each assignment.
