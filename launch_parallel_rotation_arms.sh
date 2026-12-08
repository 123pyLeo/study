#!/usr/bin/env bash
set -eu -o pipefail
cd "$(dirname "$(realpath "$0")")"
source /oss/data/va/turbovla_wrench/rit_mujoco_insert_panda_fig2/leap_dp_night/runtime.sh
export PYTHONPATH="$PWD/.deps:/oss/data/va/turbovla_wrench/throughput_insert/deps:$PYTHONPATH"
exec "$PANDA_PYTHON" -B -u parallel_rotation_arms.py "$@"
