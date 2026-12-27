"""Idempotent schema migration for scorecard regrading evidence and provenance.

Part I task 4 extends the scorecard schema without rewriting forecast history:

* ``scorecard_inputs`` keeps a draw-expiry marker (``draws_expired_at``).
* ``scorecard_records`` stores the verified appearance revision and resolved
  timing provenance used for its current grade.
* ``scorecard_distribution_evidence`` stores exact compact empirical FPTS
  histograms before full draws expire.
* ``scorecard_grade_audit`` is an append-only history of grades, removals and
  evidence-unavailable invalidations.

Calling :func:`migrate` repeatedly, or opening an existing database through
``service.connect()``, preserves every existing row and is safe to run on an
older scorecard schema.
"""
from __future__ import annotations

SCHEMA_VERSION = 2

RECORD_PROVENANCE_COLUMNS = (
    ("result_known_from", "TEXT"),
    ("result_hash", "TEXT"),
    ("resolved_timing", "TEXT"),
    ("evidence_source", "TEXT"),
)

EVIDENCE_TABLE = "scorecard_distribution_evidence"
AUDIT_TABLE = "scorecard_grade_audit"

SCHEMA = f"""
CREATE TABLE IF NOT EXISTS {EVIDENCE_TABLE} (
  league TEXT NOT NULL,
  roster TEXT NOT NULL,
  player TEXT NOT NULL,
  game TEXT NOT NULL,
  scoring_version TEXT NOT NULL,
  model_version TEXT NOT NULL,
  issued_at TEXT NOT NULL,
  format_version INTEGER NOT NULL,
  sample_count INTEGER NOT NULL,
  precision INTEGER NOT NULL,
  payload BLOB NOT NULL,
  recorded_at TEXT NOT NULL,
  PRIMARY KEY(league, roster, player, game, scoring_version, model_version, issued_at)
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS {AUDIT_TABLE} (
  audit_id INTEGER PRIMARY KEY AUTOINCREMENT,
  league TEXT NOT NULL,
  roster TEXT NOT NULL,
  player TEXT NOT NULL,
  game TEXT NOT NULL,
  scoring_version TEXT NOT NULL,
  model_version TEXT NOT NULL,
  issued_at TEXT NOT NULL,
  grade_status TEXT NOT NULL,
  reason TEXT,
  forecast_id TEXT,
  date TEXT,
  week INTEGER,
  tipoff TEXT,
  lead_hours REAL,
  actual_fpts REAL,
  quantiles TEXT,
  probabilities TEXT,
  crps REAL,
  median_abs_error REAL,
  result_known_from TEXT,
  result_hash TEXT,
  resolved_timing TEXT,
  evidence_source TEXT,
  recorded_at TEXT NOT NULL,
  detail TEXT
);
CREATE INDEX IF NOT EXISTS scorecard_grade_audit_revision
  ON {AUDIT_TABLE}(league, roster, player, game, scoring_version, model_version, issued_at, audit_id);

CREATE TABLE IF NOT EXISTS scorecard_thresholds (
  league TEXT NOT NULL, scoring_version TEXT NOT NULL, thresholds TEXT NOT NULL,
  basis TEXT NOT NULL, based_through TEXT, cutoff TEXT,
  incomplete_history INTEGER NOT NULL DEFAULT 0,
  missing_evidence TEXT NOT NULL DEFAULT '[]', created_at TEXT NOT NULL,
  PRIMARY KEY(league, scoring_version)
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS scorecard_grid_evidence (
  league TEXT NOT NULL, scoring_version TEXT NOT NULL, cutoff TEXT NOT NULL,
  payload BLOB NOT NULL, recorded_at TEXT NOT NULL,
  PRIMARY KEY(league, scoring_version, cutoff)
) WITHOUT ROWID;
"""


def _table_exists(db, table):
    return bool(db.execute(
        """SELECT 1 FROM sqlite_master WHERE type='table' AND name=?""",
        (table,)).fetchone())


def migrate(db):
    """Apply task 4's additive scorecard schema migration idempotently."""
    input_columns = {row[1] for row in db.execute("PRAGMA table_info(scorecard_inputs)")}
    if input_columns and "draws_expired_at" not in input_columns:
        db.execute("ALTER TABLE scorecard_inputs ADD COLUMN draws_expired_at TEXT")
        input_columns.add("draws_expired_at")
    if input_columns and "threshold_stats" not in input_columns:
        db.execute("ALTER TABLE scorecard_inputs ADD COLUMN threshold_stats TEXT")
        input_columns.add("threshold_stats")
    record_columns = {row[1] for row in db.execute("PRAGMA table_info(scorecard_records)")}
    if record_columns:
        for name, column_type in RECORD_PROVENANCE_COLUMNS:
            if name not in record_columns:
                db.execute(
                    f"ALTER TABLE scorecard_records ADD COLUMN {name} {column_type}")
    if input_columns or record_columns:
        for statement in SCHEMA.split(";"):
            if statement.strip():
                db.execute(statement)
    return {
        "schemaVersion": SCHEMA_VERSION,
        "tables": [EVIDENCE_TABLE, AUDIT_TABLE],
    }
