# Completed subagent work archive

The completed implementation worktrees were retired after the corrective-goal main merge. The main project, its current database, and the durable backups remain in their original locations.

- [Main merge report](../../merge-20261222-210553.md)
- [Cleanup inventory](inventory.json) and [storage summary](cleanup-summary.json)
- [Compressed historical archive](completed-work.zip) and [SHA-256](completed-work.zip.sha256)

The archive contains one copy of each distinct historical source, report, artifact and database byte sequence that was present in the temporary trees, except database files whose exact SHA-256 already matches a retained main backup. Prior diagnostic and synthetic experiments retain their original evidence status. The compressed archive is indexed by the former path relative to `fantasy_projections/subagent_work/`; cache files, empty SQLite WALs and the superseded environment are excluded, and symbolic links are recorded without following their targets. The archive was verified by streaming the decompressed bytes of every member through SHA-256 before deletion.

The archived files are for historical reference and reproducibility. Normal runtime and current experimental commands use the merged source, durable manifests/artifacts and the shared `fantasy_projections/.venv`.

## Recover a specific file

Read its original relative path in `inventory.json`. Entries with `durableBackup` point to the byte-identical file under the main project's `data/backups/`. Entries with `archiveMember` map to a single content-addressed member in the zip. Extract only the file needed and verify its digest before use. For example, from the main project root:

```python
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

archive = Path("implementation/artifacts/historical-work-archive")
index = json.loads((archive / "inventory.json").read_text())
entry = index["entries"]["<original-relative-path>"]
destination = Path("/tmp/recovered-artifact")
if "archiveMember" in entry:
    with ZipFile(archive / "completed-work.zip") as z:
        content = z.read(entry["archiveMember"])
else:
    content = Path(entry["durableBackup"]).read_bytes()
assert hashlib.sha256(content).hexdigest() == entry["sha256"]
destination.write_bytes(content)
```

The main pre-corrective backup used by real-data regression tests is `data/backups/player-projections-main-backup-20261221-022627.sqlite3`. It matches the archived frozen baseline's SHA-256. Tests may also use an explicit `FANTASY_PROJECTIONS_BASELINE_DB` path.

## Post-cleanup verification

The two restored-baseline regression tests and portable replay runner test passed after removal (3 tests in 46.711 seconds, no skips). Historical input retention and import recovery now default to the durable baseline backup. The main database SHA-256 matches the completed merge report. Exact test commands and storage amounts are recorded in the cleanup summary.
