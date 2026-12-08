#!/usr/bin/env bash
set -eu -o pipefail
cd "$(dirname "$(realpath "$0")")"
source /oss/data/va/turbovla_wrench/rit_mujoco_insert_panda_fig2/leap_dp_night/runtime.sh
export PYTHONPATH="$PWD/.deps:/oss/data/va/turbovla_wrench/throughput_insert/deps:$PYTHONPATH"
exec 9>/tmp/foresight_wrench_rotate_exploration.lock
flock -n 9
out="$PWD/runs/rotation_exploration"
printf '%s\n' "$$" >"$out/launcher.pid"
trap 'rc=$?; echo "$rc" >"$out/launcher.exit"' EXIT
# Pick up the screening process already in flight, or restore its per-arm records.
while [[ ! -s "$out/selection.json" ]] && [[ -r /proc/1535412/cmdline ]] &&
      tr '\0' ' ' </proc/1535412/cmdline | grep -Fq 'runs/rotation_exploration/start_screen.py'; do
    sleep 3
done
if [[ ! -s "$out/selection.json" ]]; then
    "$PANDA_PYTHON" -B -u "$out/start_screen.py"
fi
for attempt in 1 2 3; do
    if "$PANDA_PYTHON" -B -u rotation_exploration.py; then exit 0; fi
    if [[ "$attempt" -lt 3 ]]; then sleep 10; fi
done
exit 1
