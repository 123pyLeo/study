#!/usr/bin/env bash
set -euo pipefail
code_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export DP_Q_WORKSPACE="${DP_Q_WORKSPACE:-/oss/data}"
export DP_Q_OUTPUT="${DP_Q_OUTPUT:-$DP_Q_WORKSPACE/dp_counterfactual_q_runs/cpu_osmesa}"
mkdir -p -- "$DP_Q_OUTPUT"
export DP_Q_OUTPUT="$(realpath -- "$DP_Q_OUTPUT")"
lock_key="$(printf '%s' "$DP_Q_OUTPUT" | sha256sum | cut -d' ' -f1)"
exec 9>"${XDG_RUNTIME_DIR:-/tmp}/dp-counterfactual-q-$lock_key.lock"
flock -n 9
trap 'rc=$?; printf "%s\n" "$rc" > "$DP_Q_OUTPUT/run.exit"; exit "$rc"' EXIT
printf '%s\n' "$$" > "$DP_Q_OUTPUT/run.pid"
printf 'running\n' > "$DP_Q_OUTPUT/run.exit"
bash "$code_dir/run.sh" "$@"
