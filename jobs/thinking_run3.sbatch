#!/bin/bash
# Thinking-ON check for run 3 at step 150 (humanization 45946, control 45948): the 60 held-out eval prompts x 8,
# Qwen3 thinking ON (standalone_eval.sbatch THINKING=1 THINK_SAMPLING=qwen3: T 0.6, top_p 0.95, top_k 20, 6,144 tokens, final answer scored only), one GPU,
# both checkpoints in sequence -> results/standalone/14B_grpo3_<arm>_step150_think_<job>.
#SBATCH --job-name=rsh_thinking_run3
#SBATCH --wckey=retreat-2026
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-gpu=120G
#SBATCH --time=05:00:00
#SBATCH --nice=100
#SBATCH --output=/home/%u/retreat-2026/logs/%x_%j.out
set -uo pipefail
PROJ=$HOME/retreat-2026
CK=$PROJ/checkpoints/grpo14
cd "$PROJ/repo"
export THINKING=1 THINK_SAMPLING=qwen3 FAMILY=14B MODEL=Qwen/Qwen3-14B
for m in "14B_grpo3_humanization_step150=$CK/45946_humanization_eval/step150/adapter" \
         "14B_grpo3_random_control_step150=$CK/45948_random_control_eval/step150/adapter"; do
  echo "== ${m%%=*} $(date -u +%H:%M)"; bash jobs/standalone_eval.sbatch "${m%%=*}_think" "${m#*=}" || echo "FAILED ${m%%=*}"
done
echo "done $(date -u +%H:%M)"
