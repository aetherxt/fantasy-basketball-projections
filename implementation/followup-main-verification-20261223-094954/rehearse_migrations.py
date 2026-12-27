#!/usr/bin/env python3
"""Rehearse follow-up migrations on a temp copy of the backup using integration source."""
import hashlib
import json
import os
import shutil
import sqlite3
import sys

BACKUP = os.path.abspath(sys.argv[1])
COPY = os.path.abspath(sys.argv[2])
INTEGRATION = os.path.abspath(sys.argv[3])
OUT = os.path.abspath(sys.argv[4])

# Ensure integration source is imported, never main source.
sys.path.insert(0, INTEGRATION)
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

import fantasy_projections.service as service  # noqa: E402
from fantasy_projections import final_coverage, lock_in_migrations, revision_store  # noqa: E402

assert os.path.realpath(service.__file__).startswith(os.path.realpath(INTEGRATION)), service.__file__


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def connect(path):
    con = sqlite3.connect(path, timeout=60)
    con.row_factory = sqlite3.Row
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
    cols_by_table = {}
    for (name,) in con.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"):
        info = []
        for r in con.execute(f'PRAGMA table_info("{name}")'):
            info.append([r[0], r[1], r[2], r[3], r[4], r[5]])
        cols_by_table[name] = info
    indexes = []
    for r in con.execute(
            "SELECT name, tbl_name, sql FROM sqlite_master WHERE type='index' AND sql IS NOT NULL ORDER BY name"):
        indexes.append([r[0], r[1], r[2]])
    all_objects = [[r[0], r[1], r[2] or ""] for r in con.execute(
        "SELECT type, name, COALESCE(sql,'') FROM sqlite_master WHERE name NOT LIKE 'sqlite_%' ORDER BY type, name")]
    return {"tables": cols_by_table, "indexes": indexes, "objects": all_objects}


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
        cols = [r[1] for r in con.execute(f'PRAGMA table_info("{name}")')]
        rows = [list(r) for r in con.execute(f'SELECT * FROM "{name}" ORDER BY 1')]
        out[name] = {"columns": cols, "row_count": len(rows), "rows": rows}
    return out


def main():
    os.makedirs(os.path.dirname(COPY), exist_ok=True)
    if os.path.exists(COPY):
        raise SystemExit(f"refusing to overwrite {COPY}")
    shutil.copy2(BACKUP, COPY)
    result = {"backup": BACKUP, "backup_sha256": sha256_file(BACKUP), "copy": COPY,
              "integration_source": INTEGRATION, "service_module": service.__file__}

    con = connect(COPY)
    before_schema = schema_snapshot(con)
    before_data = data_state(con, before_schema)
    before_integrity = integrity(con)
    before_ledgers = migration_ledgers(con)
    before_counts = {t: v["count"] for t, v in before_data.items()}
    before_snapshots = [list(r) for r in con.execute(
        "SELECT league, roster, issued FROM snapshots ORDER BY league, roster, issued")]
    con.close()
    result["before"] = {
        "schema": before_schema, "table_count": len(before_schema["tables"]),
        "index_count": len(before_schema["indexes"]),
        "counts": before_counts, "integrity": before_integrity,
        "migration_ledgers": before_ledgers, "snapshots": before_snapshots,
    }

    # First connect through normal service entry point.
    db = service.connect(COPY)
    db.close()
    con = connect(COPY)
    after1_schema = schema_snapshot(con)
    after1_data = data_state(con, before_schema)
    after1_integrity = integrity(con)
    after1_ledgers = migration_ledgers(con)
    con.close()

    added_tables = sorted(set(after1_schema["tables"]) - set(before_schema["tables"]))
    removed_tables = sorted(set(before_schema["tables"]) - set(after1_schema["tables"]))
    added_columns = {}
    for t in sorted(set(before_schema["tables"]) & set(after1_schema["tables"])):
        b = [c[1] for c in before_schema["tables"][t]]
        a = [c[1] for c in after1_schema["tables"][t]]
        new = [c for c in a if c not in b]
        removed = [c for c in b if c not in a]
        if new or removed:
            added_columns[t] = {"added": new, "removed": removed}
    before_index_names = {i[0] for i in before_schema["indexes"]}
    after1_index_names = {i[0] for i in after1_schema["indexes"]}
    added_indexes = sorted(after1_index_names - before_index_names)
    removed_indexes = sorted(before_index_names - after1_index_names)
    changed_rows = {}
    for t in sorted(before_data):
        if after1_data[t]["count"] != before_data[t]["count"] or after1_data[t]["hash"] != before_data[t]["hash"]:
            changed_rows[t] = {"before": before_data[t], "after": after1_data[t]}
    new_table_counts = {t: after1_data[t]["count"] for t in added_tables}
    ledger_changes = {}
    for t in sorted(set(before_ledgers) | set(after1_ledgers)):
        b = before_ledgers.get(t)
        a = after1_ledgers.get(t)
        if b is None or a is None or b["rows"] != a["rows"]:
            ledger_changes[t] = {"before_rows": None if b is None else b["row_count"],
                                 "after_rows": None if a is None else a["row_count"],
                                 "before": None if b is None else b["rows"],
                                 "after": None if a is None else a["rows"]}
    snapshots_after1 = None
    con = connect(COPY)
    snapshots_after1 = [list(r) for r in con.execute(
        "SELECT league, roster, issued FROM snapshots ORDER BY league, roster, issued")]
    con.close()
    result["connect_once"] = {
        "schema": after1_schema, "table_count": len(after1_schema["tables"]),
        "index_count": len(after1_schema["indexes"]), "integrity": after1_integrity,
        "added_tables": added_tables, "removed_tables": removed_tables,
        "added_columns": added_columns, "added_indexes": added_indexes,
        "removed_indexes": removed_indexes, "changed_rows": changed_rows,
        "new_table_counts": new_table_counts, "migration_ledger_changes": ledger_changes,
        "snapshots_preserved": snapshots_after1 == before_snapshots,
        "snapshots": snapshots_after1,
        "counts": {t: v["count"] for t, v in after1_data.items()},
        "row_hashes": after1_data,
    }

    # Second connect through normal service entry point (must be schema/ledger/data no-op).
    db2 = service.connect(COPY)
    db2.close()
    con = connect(COPY)
    after2_schema = schema_snapshot(con)
    after2_data = data_state(con, before_schema)
    after2_integrity = integrity(con)
    after2_ledgers = migration_ledgers(con)
    con.close()
    result["connect_twice"] = {
        "schema_identical_to_first": after2_schema == after1_schema,
        "rows_identical_to_first": after2_data == after1_data,
        "ledgers_identical_to_first": after2_ledgers == after1_ledgers,
        "integrity": after2_integrity,
    }

    # Direct idempotent repeats of the two primary migration entry points.
    con = connect(COPY)
    direct_final = final_coverage.migrate(con)
    direct_lock = lock_in_migrations.migrate(con)
    direct_rev = revision_store.migrate(con)
    con.commit()
    after3_schema = schema_snapshot(con)
    after3_data = data_state(con, before_schema)
    after3_integrity = integrity(con)
    after3_ledgers = migration_ledgers(con)
    con.close()
    result["direct_repeat"] = {
        "final_coverage_migrate": direct_final,
        "lock_in_migrations_migrate": direct_lock,
        "revision_store_migrate": direct_rev,
        "schema_identical_to_first": after3_schema == after1_schema,
        "rows_identical_to_first": after3_data == after1_data,
        "ledgers_identical_to_first": after3_ledgers == after1_ledgers,
        "integrity": after3_integrity,
    }
    result["copy_sha256_after"] = sha256_file(COPY)

    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, sort_keys=True)
        f.write("\n")
    print(json.dumps({
        "integration_source": INTEGRATION,
        "table_count_before": result["before"]["table_count"],
        "table_count_after": result["connect_once"]["table_count"],
        "added_tables": added_tables,
        "added_columns": added_columns,
        "added_indexes": added_indexes,
        "removed_tables": removed_tables,
        "removed_indexes": removed_indexes,
        "changed_rows": changed_rows,
        "new_table_counts": new_table_counts,
        "migration_ledger_changes": {k: [v["before_rows"], v["after_rows"]] for k, v in ledger_changes.items()},
        "integrity_after_first": after1_integrity,
        "snapshots_preserved": result["connect_once"]["snapshots_preserved"],
        "second_connect_noop": result["connect_twice"],
        "direct_repeat": result["direct_repeat"],
    }, indent=2))


if __name__ == "__main__":
    main()
