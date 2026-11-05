#!/usr/bin/env bash
# Launch M4 3M training. Resume skips seeds with summary.yaml; killed seeds restart.
# Re-exec under bash. zsh leaves PIPESTATUS unset, and nounset then aborts a check of it.
if [ -n "${ZSH_VERSION:-}" ]; then
  exec bash "$0" "$@"
fi
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
mkdir -p experiments/results/m4_3m
LOG="$ROOT/experiments/results/m4_3m/train.log"
export PYTHONUNBUFFERED=1
{
  echo "==== $(date -u +%Y-%m-%dT%H:%M:%SZ) start pid $$ ===="
  exit_code=0
  "$ROOT/.venv-arm/bin/python" "$ROOT/scripts/train_m4.py" --config "$ROOT/configs/train_m4_3m.yaml" || exit_code=$?
  echo "==== $(date -u +%Y-%m-%dT%H:%M:%SZ) done exit ${exit_code} ===="
  exit "${exit_code}"
} >>"$LOG" 2>&1
