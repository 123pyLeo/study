#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
workspace=/oss/data
scene="$workspace/va/turbovla_wrench/rit_mujoco_insert_panda_fig2/leap_dp_night"
source "$scene/runtime.sh"
export PYTHONPATH="$PWD/.deps:$workspace/va/turbovla_wrench/throughput_insert/deps:$PYTHONPATH"
if [[ "${1:-}" == audit ]]; then
  shift
  exec "$PANDA_PYTHON" -B -u tests/wrench_ppo_audit.py "$@"
fi
exec "$PANDA_PYTHON" -B -u run.py "$@"
