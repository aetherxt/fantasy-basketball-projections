#!/usr/bin/env bash
# Part I.4 first-pair grading runbook script (run from the project root after
# i3-capture publishes the 23:00Z store; read-only on capture store and main DB).
set -euo pipefail
cd "$(dirname "$0")/../../../.."
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
PY=model/.venv/bin/python
EV=implementation/prospective-2027/part-1-task-4/first-pair
STORE=data/eval/prospective-2027/capture/store
UNIVERSE=data/eval/prospective-2027/capture/universe.jsonl
CAPMAN=data/eval/prospective-2027/capture/capture-manifest.json
DB=data/player-projections.sqlite3
PROTOCOL=implementation/prospective-2027/protocol/protocol.json
AS_OF="${1:-}"
mkdir -p "$EV"
{
  echo "== run at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "== store manifest sha: $(sha256sum "$STORE/manifest.json" | cut -d' ' -f1)"
  echo "== records sha: $(sha256sum "$STORE/forecast-records.jsonl" | cut -d' ' -f1)"
  echo "== universe sha: $(sha256sum "$UNIVERSE" | cut -d' ' -f1)"
  echo "== capture-manifest sha: $(sha256sum "$CAPMAN" | cut -d' ' -f1)"
  echo "== db sha: $(sha256sum "$DB" | cut -d' ' -f1)"
  echo "== protocol sha: $(sha256sum "$PROTOCOL" | cut -d' ' -f1)"
} | tee "$EV/store-sha256-at-grade.txt"
if [ -n "$AS_OF" ]; then
  "$PY" -m model.pretip_grade ingest-labels --store "$STORE" --universe "$UNIVERSE" \
    --capture-manifest "$CAPMAN" --db "$DB" --as-of "$AS_OF" --protocol "$PROTOCOL" \
    | tee "$EV/ingest-labels.json"
  "$PY" -m model.pretip_grade grade --store "$STORE" --universe "$UNIVERSE" \
    --capture-manifest "$CAPMAN" --db "$DB" --as-of "$AS_OF" --protocol "$PROTOCOL" \
    | tee "$EV/grade-command.json"
else
  "$PY" -m model.pretip_grade ingest-labels --store "$STORE" --universe "$UNIVERSE" \
    --capture-manifest "$CAPMAN" --db "$DB" --protocol "$PROTOCOL" \
    | tee "$EV/ingest-labels.json"
  "$PY" -m model.pretip_grade grade --store "$STORE" --universe "$UNIVERSE" \
    --capture-manifest "$CAPMAN" --db "$DB" --protocol "$PROTOCOL" \
    | tee "$EV/grade-command.json"
fi
GRADE_DIR=$("$PY" -c "import json;print(json.load(open('$EV/grade-command.json'))['gradeDir'])")
cp "$GRADE_DIR/scorecard.json" "$EV/scorecard.json"
cp "$GRADE_DIR/scorecard-tables.md" "$EV/scorecard-tables.md"
cp "$GRADE_DIR/grade-manifest.json" "$EV/grade-manifest.json"
if [ -f "$GRADE_DIR/episode-summary.json" ]; then cp "$GRADE_DIR/episode-summary.json" "$EV/episode-summary.json"; fi
echo "== copied grade evidence from $GRADE_DIR"
