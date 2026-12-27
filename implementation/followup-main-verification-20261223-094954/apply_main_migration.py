#!/usr/bin/env python3
"""Apply rehearsed follow-up migrations once to the main DB via normal service.connect()."""
import hashlib
import json
import os
import sqlite3
import sys

MAIN = os.path.abspath(sys.argv[1])
DB = os.path.join(MAIN, "data/player-projections.sqlite3")
BACKUP = os.path.join(MAIN, sys.argv[2])
OUT = os.path.abspath(sys.argv[3])
EXPECTED_BEFORE = "cf735fab082458ae36fab7c4fb4e422d3219eb929bae6722f10d113312b62d31"
EXPECTED_BACKUP = "f98529d907c76bb13e90ce779d888662f7f18790eb7927477d831fdbcaeefff7"

sys.path.insert(0, MAIN)
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
import fantasy_projections.service as service  # noqa: E402

assert os.path.realpath(service.__file__).startswith(MAIN + os.sep), service.__file__


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def connect(path, read_only=False):
    if read_only:
        con = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=60)
        con.execute("PRAGMA query_only=ON")
    else:
        con = sqlite3.connect(path, timeout=60)
    return con


def row_hash(con, table, columns=None):
    cols = columns or [r[1] for r in con.execute(f'PRAGMA table_info("{table}")')]
    col_sql = ",".join('"' + c.replace('"', '""') + '"' for c in cols)
    rows = con.execute(f'SELECT {col_sql} FROM "{table}"').fetchall()
    serial = sorted(repr(tuple(row)) for row in rows)
    h = hashlib.sha256()
    for line in serial:
        h.update(line.encode("utf-8"))
        h.update(b"\n")
    return {"count": len(rows), "hash": h.hexdigest(), "columns": cols}


def schema_snapshot(con):
    tables = {}
    for (name,) in con.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"):
        tables[name] = [[r[0], r[1], r[2], r[3], r[4], r[5]] for r in con.execute(f'PRAGMA table_info("{name}")')]
    indexes = [[r[0], r[1], r[2]] for r in con.execute(
        "SELECT name, tbl_name, sql FROM sqlite_master WHERE type='index' AND sql IS NOT NULL ORDER BY name")]
    return {"tables": tables, "indexes": indexes}


def data_state(con, before_schema):
    tables = {}
    for (name,) in con.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"):
        if name in before_schema["tables"]:
            before_cols = [c[1] for c in before_schema["tables"][name]]
            tables[name] = row_hash(con, name, before_cols)
        else:
            tables[name] = row_hash(con, name)
    return tables


def integrity(con):
    return {
        "integrity_check": [r[0] for r in con.execute("PRAGMA integrity_check").fetchall()],
        "foreign_key_violations": len(con.execute("PRAGMA foreign_key_check").fetchall()),
    }


def migration_ledgers(con):
    out = {}
    for (name,) in con.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' "
            "AND (lower(name) LIKE '%migration%' OR lower(name) LIKE '%ledger%') ORDER BY name"):
        rows = [list(r) for r in con.execute(f'SELECT * FROM "{name}" ORDER BY 1')]
        out[name] = {"row_count": len(rows), "rows": rows}
    return out


def main():
    pre_sha = sha256_file(DB)
    if pre_sha != EXPECTED_BEFORE:
        raise SystemExit(f"ABORT: main DB pre-migration hash {pre_sha} != expected {EXPECTED_BEFORE}")
    backup_sha = sha256_file(BACKUP)
    if backup_sha != EXPECTED_BACKUP:
        raise SystemExit(f"ABORT: backup hash {backup_sha} != expected {EXPECTED_BACKUP}")
    pre_size = os.path.getsize(DB)
    con = connect(DB, read_only=True)
    before_schema = schema_snapshot(con)
    before_data = data_state(con, before_schema)
    before_integrity = integrity(con)
    before_ledgers = migration_ledgers(con)
    before_snapshots = [list(r) for r in con.execute(
        "SELECT league, roster, issued FROM snapshots ORDER BY league, roster, issued")]
    con.close()

    # Apply migrations once through verified normal main entrypoint.
    db = service.connect(DB)
    db.close()

    post_sha = sha256_file(DB)
    post_size = os.path.getsize(DB)
    con = connect(DB, read_only=True)
    after_schema = schema_snapshot(con)
    after_data = data_state(con, before_schema)
    after_integrity = integrity(con)
    after_ledgers = migration_ledgers(con)
    after_snapshots = [list(r) for r in con.execute(
        "SELECT league, roster, issued FROM snapshots ORDER BY league, roster, issued")]
    con.close()

    added_tables = sorted(set(after_schema["tables"]) - set(before_schema["tables"]))
    removed_tables = sorted(set(before_schema["tables"]) - set(after_schema["tables"]))
    added_columns = {}
    for t in sorted(set(before_schema["tables"]) & set(after_schema["tables"])):
        b = [c[1] for c in before_schema["tables"][t]]
        a = [c[1] for c in after_schema["tables"][t]]
        new = [c for c in a if c not in b]
        removed = [c for c in b if c not in a]
        if new or removed:
            added_columns[t] = {"added": new, "removed": removed}
    b_idx = {i[0] for i in before_schema["indexes"]}
    a_idx = {i[0] for i in after_schema["indexes"]}
    added_indexes = sorted(a_idx - b_idx)
    removed_indexes = sorted(b_idx - a_idx)
    changed_rows = {}
    for t in sorted(before_data):
        if after_data[t]["count"] != before_data[t]["count"] or after_data[t]["hash"] != before_data[t]["hash"]:
            changed_rows[t] = {"before": before_data[t], "after": after_data[t]}
    new_table_counts = {t: after_data[t]["count"] for t in added_tables}
    ledger_changes = {}
    for t in sorted(set(before_ledgers) | set(after_ledgers)):
        b = before_ledgers.get(t)
        a = after_ledgers.get(t)
        if b is None or a is None or b["rows"] != a["rows"]:
            ledger_changes[t] = {"before_rows": None if b is None else b["row_count"],
                                 "after_rows": None if a is None else a["row_count"],
                                 "after": None if a is None else a["rows"]}
    result = {
        "service_module": service.__file__,
        "database": DB,
        "backup": BACKUP,
        "backup_sha256": backup_sha,
        "main_before": {"sha256": pre_sha, "size": pre_size},
        "main_after": {"sha256": post_sha, "size": post_size},
        "before_table_count": len(before_schema["tables"]),
        "after_table_count": len(after_schema["tables"]),
        "added_tables": added_tables,
        "removed_tables": removed_tables,
        "added_columns": added_columns,
        "added_indexes": added_indexes,
        "removed_indexes": removed_indexes,
        "changed_rows": changed_rows,
        "new_table_counts": new_table_counts,
        "migration_ledger_changes": ledger_changes,
        "before_integrity": before_integrity,
        "after_integrity": after_integrity,
        "snapshots_preserved": before_snapshots == after_snapshots,
        "snapshot_count_before": len(before_snapshots),
        "snapshot_count_after": len(after_snapshots),
        "before_counts": {t: v["count"] for t, v in before_data.items()},
        "after_counts": {t: v["count"] for t, v in after_data.items()},
        "row_hashes_before": before_data,
        "row_hashes_after": after_data,
    }
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, sort_keys=True)
        f.write("\n")
    print(json.dumps({
        "service_module": service.__file__,
        "main_before": result["main_before"],
        "main_after": result["main_after"],
        "before_table_count": result["before_table_count"],
        "after_table_count": result["after_table_count"],
        "added_tables": added_tables,
        "added_columns": added_columns,
        "added_indexes": added_indexes,
        "changed_rows": changed_rows,
        "new_table_counts": new_table_counts,
        "migration_ledger_changes": {k: [v["before_rows"], v["after_rows"]] for k, v in ledger_changes.items()},
        "after_integrity": after_integrity,
        "snapshots_preserved": result["snapshots_preserved"],
        "snapshot_count": [result["snapshot_count_before"], result["snapshot_count_after"]],
        "selected_counts_before": {k: result["before_counts"].get(k) for k in ["appearances", "appearance_revisions", "team_games", "snapshots", "inputs", "lock_in_decisions", "lock_in_decision_results", "lock_in_decision_evidence", "lock_in_evidence_records", "scorecard_records", "closing_evidence"]},
        "selected_counts_after": {k: result["after_counts"].get(k) for k in ["appearances", "appearance_revisions", "team_games", "snapshots", "inputs", "lock_in_decisions", "lock_in_decision_results", "lock_in_decision_evidence", "lock_in_evidence_records", "scorecard_records", "closing_evidence"]},
    }, indent=2))


if __name__ == "__main__":
    main()
