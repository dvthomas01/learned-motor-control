#!/usr/bin/env bash
# B3 (tune + 5x3M) then B5 labels then B5 training. Restart skips completed seeds.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
export PYTHONUNBUFFERED=1
export MPLCONFIGDIR="${TMPDIR:-/tmp}/mpl-gaingen"
mkdir -p "$MPLCONFIGDIR" experiments/results/b3 experiments/results/b5
LOG="$ROOT/experiments/results/m5.log"
PY="$ROOT/.venv-arm/bin/python"
{
  echo "==== $(date -u +%Y-%m-%dT%H:%M:%SZ) M5 start pid $$ ===="
  echo "---- B3 ----"
  "$PY" "$ROOT/scripts/train_b3.py"
  echo "---- B5 labels ----"
  "$PY" "$ROOT/scripts/make_b5_labels.py" --workers 8
  echo "---- B5 train ----"
  "$PY" "$ROOT/scripts/train_b5.py"
  echo "==== $(date -u +%Y-%m-%dT%H:%M:%SZ) M5 done exit $? ===="
} >>"$LOG" 2>&1
