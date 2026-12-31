#!/usr/bin/env bash
# Reproduce the Task 2 erratum timed batch (run from the project root).
# Original source commit: d84d5e8 (HEAD when the Task 2 run was frozen).
set -euo pipefail
ROOT=/home/aether/Documents/fantasy/fantasy-projections
cd "$ROOT"
SCRATCH=$(mktemp -d "${TMPDIR:-/tmp}/i1-erratum-batch.XXXXXX")
trap 'rm -rf "$SCRATCH"' EXIT
B=implementation/evaluation-run-20261230/online-role-updates/erratum-timing/timing-batch

# 1. Pre-patch predictor exactly as committed at d84d5e8.
git show d84d5e8:implementation/scripts/eval_online_20261230_predict.py > "$SCRATCH/predict-prefix.py"

# 2. The 10-case sample (2 confirmation origin groups; 6 normal + 2 debut + 2 normal).
cp "$B/sample-cases.jsonl.gz" "$SCRATCH/sample-cases.jsonl.gz"

# 3. Run the patched predictor (timing-only diff, workers=2).
PYTHONPATH="$ROOT" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 \
  model/.venv/bin/python implementation/scripts/eval_online_20261230_predict.py \
  --db data/eval/20261229/dec16-29/working/coverage.sqlite3 \
  --cases "$SCRATCH/sample-cases.jsonl.gz" \
  --priors data/eval/20261230/online-role-updates/priors \
  --tuning implementation/evaluation-run-20261230/online-role-updates/tuning.json \
  --output "$SCRATCH/patched.npz" --summary "$SCRATCH/patched-summary.json" \
  --blocks confirmation --workers 2 > "$SCRATCH/patched-run.log" 2>&1

# 4. Run the pre-patch predictor on the same inputs/seed/tuning.
PYTHONPATH="$ROOT" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 \
  model/.venv/bin/python "$SCRATCH/predict-prefix.py" \
  --db data/eval/20261229/dec16-29/working/coverage.sqlite3 \
  --cases "$SCRATCH/sample-cases.jsonl.gz" \
  --priors data/eval/20261230/online-role-updates/priors \
  --tuning implementation/evaluation-run-20261230/online-role-updates/tuning.json \
  --output "$SCRATCH/pre-patch.npz" --summary "$SCRATCH/pre-patch-summary.json" \
  --blocks confirmation --workers 2 > "$SCRATCH/pre-patch-run.log" 2>&1

# 5. Compare arrays: pre vs patched, and patched vs retained merged predictions.
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 model/.venv/bin/python \
  implementation/evaluation-run-20261230/online-role-updates/erratum-timing/timing-batch/compare_batch.py \
  --scratch "$SCRATCH" \
  --merged data/eval/20261230/online-role-updates/predictions/predictions-merged.npz \
  --out "$SCRATCH/comparison.json"
