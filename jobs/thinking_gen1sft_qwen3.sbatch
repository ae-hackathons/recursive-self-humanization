#!/bin/bash
# Like-for-like thinking ON for the 14B writer-route fine-tuned model (lane 3 Gen 1-SFT, adapter sft_v2/14B/L3v2_lr5e5/gen1),
# at Qwen3's thinking settings (THINK_SAMPLING=qwen3: T 0.6, top_p 0.95, top_k 20, 6,144 tokens), as the run-3 step 150
# and run-2 step 50 checks. 60 eval prompts x 8. Thinking OFF: standalone 43212. (Job 44795 used chat sampling, T 0.7.)
#SBATCH --job-name=rsh_thinking_gen1sft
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
bash jobs/standalone_eval.sbatch 14B_L3v2_lr5e5_gen1_think_qwen3 "$PROJ/checkpoints/sft_v2/14B/L3v2_lr5e5/gen1/adapter"
echo "done $(date -u +%H:%M)"
