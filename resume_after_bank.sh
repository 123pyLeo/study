#!/usr/bin/env bash
# Upgrade the already-running train process after its training starts are durable.
# The registered optimizer configuration and data are unchanged.
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
run="$PWD/runs/wrench_dp_parallel_launch"
exec 8>/tmp/foresight_dp_wrench_restart_after_bank.lock
flock -n 8
old=${1:?Original launcher PID required}
learner=${2:?Original learner PID required}
status="$run/changeover.json"
status_save() {
  printf '{"stage":"%s","pid":%s,"time":"%s"}\n' "$1" "$$" "$(date -Is)" > "$status.part"
  mv "$status.part" "$status"
}
matches() {
  kill -0 "$old" 2>/dev/null &&
  kill -0 "$learner" 2>/dev/null &&
  [[ "$(ps -o pgid= -p "$learner" | tr -d ' ')" == "$old" ]] &&
  tr '\0' ' ' < "/proc/$learner/cmdline" | rg -Fq -- "--out $run"
}
status_save waiting_for_saved_start_bank
until [[ -s "$run/start_banks.pt" ]]; do
  if ! matches; then status_save original_process_exited; exit 3; fi
  sleep 1
done
if ! matches; then status_save original_process_exited; exit 3; fi
# Atomic bank file is written before the first PPO update. In case the handover
# is late, wait for a recoverable, complete optimizer checkpoint with matching
# progress rather than throwing away completed updates.
while true; do
  kill -STOP "$learner"
  if [[ ! -e "$run/rotate/progress.json" ]]; then break; fi
  if [[ -s "$run/rotate/latest.pt" ]] && [[ "$run/rotate/latest.pt" -nt "$run/rotate/progress.json" ]]; then break; fi
  kill -CONT "$learner"
  sleep 1
  if ! matches; then status_save original_process_exited; exit 3; fi
done
kill -TERM -- "-$old"
kill -CONT "$learner" 2>/dev/null || true
for ((i=0;i<15;i++)); do
  if ! kill -0 "$learner" 2>/dev/null; then break; fi
  if [[ "$(ps -o stat= -p "$learner" | tr -d ' ')" == Z* ]]; then break; fi
  sleep 1
done
if [[ -n "$(ps -o stat= -p "$learner" | tr -d 'Z ')" ]]; then
  status_save waiting_old_process_failed
  exit 4
fi
status_save resuming_with_same_bank
if [[ -f "$run/launcher_exit.json" ]]; then mv "$run/launcher_exit.json" "$run/launcher_previous_exit.json"; fi
exec bash launch_parallel_wrench.sh
