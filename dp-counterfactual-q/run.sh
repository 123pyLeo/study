#!/usr/bin/env bash
set -euo pipefail
code_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export DP_Q_WORKSPACE="${DP_Q_WORKSPACE:-/oss/data}"
export DP_Q_OUTPUT="${DP_Q_OUTPUT:-$DP_Q_WORKSPACE/dp_counterfactual_q_runs/cpu_osmesa}"
export DP_Q_CONFIG="${DP_Q_CONFIG:-$code_dir/config.json}"

# A custom machine can use an already activated environment, or provide a compatible setup script.
runtime="${DP_Q_RUNTIME-$DP_Q_WORKSPACE/va/turbovla_wrench/rit_mujoco_insert_panda_fig2/leap_dp_night/runtime.sh}"
if [[ -n "$runtime" ]]; then
  [[ -r "$runtime" ]] || { printf 'Runtime setup not found: %s\n' "$runtime" >&2; exit 2; }
  source "$runtime"
fi
py="${DP_Q_PYTHON:-${PANDA_PYTHON:-python3}}"
export MUJOCO_GL=osmesa OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 LP_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
if [[ "${1:-}" == --preflight ]]; then
  PYTHONPATH="$code_dir${PYTHONPATH:+:$PYTHONPATH}" "$py" -B - <<'PY'
import json
import engine
import dp_q_branch_study
print(json.dumps(dict(workspace=str(engine.WORKSPACE), output=str(engine.ROOT), config=str(engine.CONFIG_PATH),
                       benchmark=str(engine.BASE), backend=engine.CFG['run_backend'],
                       torch=engine.torch.__version__, mujoco=engine.mj.__version__), indent=2))
PY
  exit
fi
[[ "$#" == 0 ]] || { printf 'Usage: %s [--preflight]\n' "$0" >&2; exit 2; }
exec "$py" -B -u "$code_dir/orchestrate.py"
