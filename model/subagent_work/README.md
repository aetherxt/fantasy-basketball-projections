# Subagent work area

Use this area only for temporary isolated track copies, integration copies, frozen working baselines, shared input files and run state. Keep the single pinned Python environment at `../.venv` and durable backups in the main project's `data/backups/`.

The `data` symlink points to this checkout's gitignored `data/` tree (`../../data`), where all local runtime data lives; `fantasy-web` and `research` are retained historical parent-workspace links (not data). Never follow those links when cleaning up.

After each verified handoff, remove redundant completed tracks. At the end of the merge, verify durable reports, manifests, reproducible artifacts and baseline backups, then remove the remaining completed run directories and scratch files. Keep this README and the parent-layout symlinks. Follow the [cleanup checklist](../../plan/workflow.md#required-cleanup-of-completed-implementation-runs).

Historical copies cleared in the previous cleanup are indexed in the [completed work archive](../../implementation/artifacts/historical-work-archive/README.md).
