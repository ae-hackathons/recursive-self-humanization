#!/bin/bash
# Blog gap check 2: blind pairwise QUALITY judge (evals/humanness_pairwise.py --question quality; Claude via OpenRouter,
# both orders, 4 pairs per prompt, 60 prompts): run-3 humanization step 150 vs its start, and vs run-3 control step 150.
# CPU only.
#SBATCH --job-name=rsh_quality_run3
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:30:00
#SBATCH --nice=100
#SBATCH --output=/home/%u/retreat-2026/logs/%x_%j.out
set -euo pipefail
PROJ=$HOME/retreat-2026
source "$PROJ/venv/bin/activate"
set -a; . "$PROJ/.env"; set +a   # OPENROUTER_API_KEY (chmod 600, never echoed)
cd "$PROJ/repo"
S=$PROJ/results/standalone
H=$S/14B_grpo3_humanization_step150_46218/scored_14B_grpo3_humanization_step150.jsonl
python -m evals.humanness_pairwise --question quality --name 14B_grpo3_humanization_step150_vs_start --candidate "$H" \
  --start "$S/14B_L3v2_lr5e5_gen1_43212/scored_14B_L3v2_lr5e5_gen1.jsonl" --out "$PROJ/results/humanness"
python -m evals.humanness_pairwise --question quality --name 14B_grpo3_humanization_step150_vs_control_step150 --candidate "$H" \
  --start "$S/14B_grpo3_random_control_step150_46310/scored_14B_grpo3_random_control_step150.jsonl" --out "$PROJ/results/humanness"
