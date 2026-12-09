#!/bin/bash
# Stop a GRPO run right after it saves a given checkpoint (CPU). Waits until <run>/checkpoints/checkpoint-<n> holds a
# complete adapter (adapter_model.safetensors + trainer_state.json, size unchanged for 2 min), then scancels the run and
# writes <run>/final_state.json {global_step, final_checkpoint, reason}. The checkpoint is then the run's final.
#   sbatch jobs/stop_after_checkpoint.sbatch <grpo_jobid> <run_dir> <n> <reason>
#SBATCH --job-name=rsh_stop_after_ck
#SBATCH --wckey=retreat-2026
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=03:00:00
#SBATCH --output=/home/%u/retreat-2026/logs/%x_%j.out
set -euo pipefail
JOB=$1; RUN=$2; N=$3; REASON=$4
CK=$RUN/checkpoints/checkpoint-$N
until [ -f "$CK/trainer_state.json" ] && [ -f "$CK/adapter_model.safetensors" ]; do
  squeue -h -j "$JOB" | grep -q . || { echo "$(date -u +%H:%M) run $JOB ended before checkpoint-$N"; exit 1; }
  sleep 30
done
prev=-1; cur=$(stat -c %s "$CK/adapter_model.safetensors")
while [ "$cur" != "$prev" ]; do sleep 120; prev=$cur; cur=$(stat -c %s "$CK/adapter_model.safetensors"); done
scancel "$JOB"
printf '{"global_step": %s, "final_checkpoint": "%s", "stopped_utc": "%s", "reason": "%s"}\n' \
  "$N" "$CK" "$(date -u +%FT%TZ)" "$REASON" > "$RUN/final_state.json"
echo "$(date -u +%H:%M) stopped $JOB after checkpoint-$N"
