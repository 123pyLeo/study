#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
run="$PWD/runs/wrench_dp_parallel_launch"
source /oss/data/va/turbovla_wrench/rit_mujoco_insert_panda_fig2/leap_dp_night/runtime.sh
export PYTHONPATH="$PWD/.deps:/oss/data/va/turbovla_wrench/throughput_insert/deps:$PYTHONPATH"
exec 8>/tmp/foresight_dp_rotate_0120_eval.lock
flock -n 8
printf '%s\n' "$$" > "$run/rotate/eval_0120.pid"
trap 'rc=$?; printf "{\"exit\":%s}\n" "$rc" > "$run/rotate/eval_0120_exit.json"' EXIT
taskset -c 10,11 "$PANDA_PYTHON" -B -u tests/evaluate_saved_rotate.py \
  --run "$run" --checkpoint "$run/rotate/checkpoints/iteration0120.pt" --iteration 120
