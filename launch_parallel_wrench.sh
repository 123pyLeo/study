#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
run="$PWD/runs/wrench_dp_parallel_launch"
mkdir -p "$run"
exec 9>/tmp/foresight_dp_wrench_parallel_local.lock
flock -n 9
printf '%s\n' "$$" > "$run/launcher.pid"
phase=initializing
on_exit() {
  rc=$?
  printf '{"phase":"%s","exit":%d}\n' "$phase" "$rc" > "$run/launcher_exit.part"
  mv "$run/launcher_exit.part" "$run/launcher_exit.json"
}
trap on_exit EXIT
phase=validating
if [[ ! -s "$run/preflight.json" ]]; then
  source /oss/data/va/turbovla_wrench/rit_mujoco_insert_panda_fig2/leap_dp_night/runtime.sh
  export PYTHONPATH="$PWD/.deps:/oss/data/va/turbovla_wrench/throughput_insert/deps:$PYTHONPATH"
  "$PANDA_PYTHON" -B -u tests/parallel_wrench_check.py --workers 10 --out "$run/preflight.json"
fi
phase=training_and_evaluating
export FORESIGHT_RENDER_ACCELERATION_PROOF="$run/verified_render_acceleration.json"
bash run_wrench.sh train --backend wrench-dp --config configs/wrench_dp_parallel.json --device cuda:0 --out "$run"
test -s "$run/train_complete.json"
test -s "$run/paired_result.json"
phase=complete
