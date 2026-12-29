# Pre-Git work archive

The compressed worktree archive is stored outside the project checkout in the surrounding Fantasy workspace at `archive/fantasy-projections/pre-git-work-20261222/`. That directory contains `completed-work.zip`, its SHA-256 sidecar, the inventory and the original cleanup summary. Run `sha256sum -c completed-work.zip.sha256` from the archive directory to verify the bundle.

The archive preserves unique historical files and references byte-identical SQLite backups kept under `data/backups/`. [Inventory used by fixture verification](inventory.json)

To recover a file, look up its former worktree-relative path in `inventory.json`. Extract its `archiveMember` from the ZIP or use the project-relative `durableBackup` path, then verify the bytes against the entry's `sha256`. The archive directory also keeps a copy of the inventory for offline recovery.

[Recover older tracked reports from Git](../../../plan/next-model-improvements-legacy.md#recover-older-reports)
