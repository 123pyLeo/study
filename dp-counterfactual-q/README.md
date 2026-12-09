# DP Counterfactual Q Study

Estimate the probability of completing a MuJoCo wrench task after committing to one action chunk and then continuing with a frozen diffusion policy (DP). The experiment measures command-space Q slices, compares native action candidates, and traces failure recovery across stage boundaries. It does not train a critic or a new policy.

## What is included

- `engine.py` loads the frozen specialists, captures integration and controller state, and runs branches from a decision boundary.
- `dp_q_branch_study.py` defines onset calibration, recovery, candidate comparison, and paired analysis.
- `orchestrate.py` gates the work on restore checks, saves per-task results, and applies the rollout budget.
- `config.json` freezes protocol settings, including the 16,000-rollout cap. See [design.md](design.md) for the rationale.

Model weights, MuJoCo assets, original benchmark code, and experiment outputs are external to this repository.

## Run on a machine with the original benchmark workspace

The verified implementation uses Python 3.12, MuJoCo, PyTorch, NumPy and CPU OSMesa. The existing benchmark runtime supplies dependencies, cameras and robot assets. The checkpoint loader expects the workspace's grasp epoch 50, insertion epoch 116, and rotation epoch 50 together with their evaluation manifests. The shared benchmark imports and workspace paths must be available on the target server.

```sh
export DP_Q_WORKSPACE=/oss/data
export DP_Q_OUTPUT=/oss/data/dp_counterfactual_q_runs/cpu_osmesa
bash run.sh --preflight
bash launch.sh
```

`--preflight` checks imports and configuration. Running the study additionally loads the referenced checkpoints and checks their saved SHA-256 values. For a different setup, use `DP_Q_RUNTIME` to point to a compatible environment script, `DP_Q_PYTHON` to choose the interpreter, and `DP_Q_BENCHMARK_ROOT` to locate the benchmark code and stage artifacts if they are not in the standard workspace directory. `DP_Q_RUNTIME=` can be used with an already prepared environment. `DP_Q_CONFIG` selects a separate config file.

Use one writer per output directory. The launcher lock is local to a host. Repeating the command with the same code, runtime and config resumes validated output instead of repeating completed work. Use a new output directory when changing those inputs. The runner does not impose a wall-clock time limit.

The published study is the **CPU/OSMesa** implementation. A machine with a 3090 can run it with that backend if the required software is installed. EGL rendering and CUDA inference are not included in this revision.

## Read outputs

All files below are relative to `DP_Q_OUTPUT`.

| Output | Purpose |
| --- | --- |
| `progress.json`, `rollout_ledger.json` | Active phase, remaining budget, and reserved rollout work |
| `snapshot_acceptance.json`, `formal_snapshot_audits.json` | Replay acceptance and per-stage exclusion rate |
| `heldout_failure_anchors.json`, `handoff_quality.json` | Failure anchors and downstream outcomes by handoff quality |
| `results/q_*.json`, `results/recovery_*.json` | Paired command slices, candidate results, and replay points |
| `summary.json` | Final stage-wise readout |

Local `bank/` files are Python pickle snapshots written by this run. Do not use snapshots from an untrusted source.
