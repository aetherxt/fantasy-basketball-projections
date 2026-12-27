#!/usr/bin/env python3
"""Consistent sqlite3 backup of main DB via sqlite3 backup API + verification."""
import hashlib
import json
import os
import sqlite3
import sys

MAIN = os.path.abspath(sys.argv[1])
DEST = os.path.abspath(sys.argv[2])
OUT = os.path.abspath(sys.argv[3])


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def db_summary(path, read_only=True):
    info = {
        "path": path,
        "size": os.path.getsize(path),
        "sha256": sha256_file(path),
    }
    if read_only:
        con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        con.execute("PRAGMA query_only=ON")
    else:
        con = sqlite3.connect(path)
    info["journal_mode"] = con.execute("PRAGMA journal_mode").fetchone()[0]
    info["page_count"] = con.execute("PRAGMA page_count").fetchone()[0]
    info["page_size"] = con.execute("PRAGMA page_size").fetchone()[0]
    info["schema_version"] = con.execute("PRAGMA schema_version").fetchone()[0]
    tables = [r[0] for r in con.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name")]
    info["table_count"] = len(tables)
    info["tables"] = tables
    info["integrity_check"] = [r[0] for r in con.execute("PRAGMA integrity_check").fetchall()]
    info["foreign_key_violations"] = len(con.execute("PRAGMA foreign_key_check").fetchall())
    counts = {}
    for t in tables:
        try:
            counts[t] = con.execute(f'SELECT COUNT(*) FROM "{t}"').fetchone()[0]
        except Exception as exc:  # pragma: no cover
            counts[t] = f"ERR:{type(exc).__name__}:{exc}"
    info["table_row_counts"] = counts
    info["snapshot_rows"] = con.execute(
        "SELECT league, roster, issued FROM snapshots ORDER BY league, roster, issued").fetchall()
    info["migration_ledgers"] = {}
    for t in tables:
        if "migration" in t.lower():
            info["migration_ledgers"][t] = [
                list(row) for row in con.execute(f'SELECT * FROM "{t}" ORDER BY 1').fetchall()
            ]
    con.close()
    return info


def main():
    if os.path.exists(DEST):
        raise SystemExit(f"refusing to overwrite existing backup: {DEST}")
    main_pre = {
        "size": os.path.getsize(MAIN),
        "sha256": sha256_file(MAIN),
        "wal_size": os.path.getsize(MAIN + "-wal") if os.path.exists(MAIN + "-wal") else None,
        "shm_size": os.path.getsize(MAIN + "-shm") if os.path.exists(MAIN + "-shm") else None,
    }
    src = sqlite3.connect(f"file:{MAIN}?mode=ro", uri=True)
    src.execute("PRAGMA query_only=ON")
    dst = sqlite3.connect(DEST)
    dst.execute("PRAGMA journal_mode=DELETE")
    src.backup(dst)
    dst.commit()
    dst.close()
    src.close()
    main_post = {
        "size": os.path.getsize(MAIN),
        "sha256": sha256_file(MAIN),
        "wal_size": os.path.getsize(MAIN + "-wal") if os.path.exists(MAIN + "-wal") else None,
        "shm_size": os.path.getsize(MAIN + "-shm") if os.path.exists(MAIN + "-shm") else None,
    }
    summary = {
        "command": "sqlite3 backup API: src=file:<main>?mode=ro, dst=sqlite3.connect(dest); src.backup(dst)",
        "main_before": main_pre,
        "backup": db_summary(DEST),
        "main_after": main_post,
        "main_raw_unchanged_by_backup": main_pre["sha256"] == main_post["sha256"],
    }
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, sort_keys=True)
        f.write("\n")
    print(json.dumps({
        "backup_path": DEST,
        "backup_sha256": summary["backup"]["sha256"],
        "backup_size": summary["backup"]["size"],
        "backup_tables": summary["backup"]["table_count"],
        "backup_integrity": summary["backup"]["integrity_check"],
        "backup_fk": summary["backup"]["foreign_key_violations"],
        "snapshots": len(summary["backup"]["snapshot_rows"]),
        "main_before_sha256": main_pre["sha256"],
        "main_after_sha256": main_post["sha256"],
        "main_raw_unchanged_by_backup": summary["main_raw_unchanged_by_backup"],
    }, indent=2))


if __name__ == "__main__":
    main()
