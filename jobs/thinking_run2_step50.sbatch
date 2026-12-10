#!/bin/bash
# Blog gap check 3: thinking ON for the run-2 humanization checkpoint at step 50 (adapter 44757_humanization_eval/final,
# evaluated thinking-off as 14B_grpo_humanization_final, job 45018). Same settings as the run-3 thinking check
# (standalone_eval.sbatch THINKING=1 THINK_SAMPLING=qwen3: T 0.6, top_p 0.95, top_k 20), 60 eval prompts x 8.
#SBATCH --job-name=rsh_thinking_run2s50
#SBATCH --wckey=retreat-2026
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-gpu=120G
#SBATCH --time=03:00:00
#SBATCH --nice=100
#SBATCH --output=/home/%u/retreat-2026/logs/%x_%j.out
set -uo pipefail
PROJ=$HOME/retreat-2026
cd "$PROJ/repo"
export THINKING=1 THINK_SAMPLING=qwen3 FAMILY=14B MODEL=Qwen/Qwen3-14B
bash jobs/standalone_eval.sbatch 14B_grpo2_humanization_step50_think "$PROJ/checkpoints/grpo14/44757_humanization_eval/final/adapter"
echo "done $(date -u +%H:%M)"
