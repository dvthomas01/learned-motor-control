#!/usr/bin/env bash
# Launch M4 3M training. Resume skips seeds with summary.yaml; killed seeds restart.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
mkdir -p experiments/results/m4_3m
LOG="$ROOT/experiments/results/m4_3m/train.log"
export PYTHONUNBUFFERED=1
{
  echo "==== $(date -u +%Y-%m-%dT%H:%M:%SZ) start pid $$ ===="
  "$ROOT/.venv-arm/bin/python" "$ROOT/scripts/train_m4.py" --config "$ROOT/configs/train_m4_3m.yaml"
  echo "==== $(date -u +%Y-%m-%dT%H:%M:%SZ) done exit $? ===="
} >>"$LOG" 2>&1
