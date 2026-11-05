#!/usr/bin/env bash
# B3 (tune + 5x3M) then B5 labels then B5 training. Restart skips completed seeds.
# Re-exec under bash. Exit status uses $?, which is set in both bash and zsh.
# Do not read PIPESTATUS: zsh leaves it unset, and nounset then fails the script.
if [ -n "${ZSH_VERSION:-}" ]; then
  exec bash "$0" "$@"
fi
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
export PYTHONUNBUFFERED=1
export MPLCONFIGDIR="${TMPDIR:-/tmp}/mpl-gaingen"
mkdir -p "$MPLCONFIGDIR" experiments/results/b3 experiments/results/b5
LOG="$ROOT/experiments/results/m5.log"
PY="$ROOT/.venv-arm/bin/python"

run_step() {
  local label="$1"
  shift
  local exit_code=0
  echo "---- ${label} ----"
  "$@" || exit_code=$?
  echo "---- ${label} exit ${exit_code} ----"
  return "${exit_code}"
}

{
  echo "==== $(date -u +%Y-%m-%dT%H:%M:%SZ) M5 start pid $$ ===="
  exit_code=0
  run_step "B3" "$PY" "$ROOT/scripts/train_b3.py" || exit_code=$?
  if [ "${exit_code}" -eq 0 ]; then
    run_step "B5 labels" "$PY" "$ROOT/scripts/make_b5_labels.py" --workers 8 || exit_code=$?
  fi
  if [ "${exit_code}" -eq 0 ]; then
    run_step "B5 train" "$PY" "$ROOT/scripts/train_b5.py" || exit_code=$?
  fi
  echo "==== $(date -u +%Y-%m-%dT%H:%M:%SZ) M5 done exit ${exit_code} ===="
  exit "${exit_code}"
} >>"$LOG" 2>&1
