#!/bin/bash
# Blind pairwise humanness judge (evals/humanness_pairwise.py; Claude via OpenRouter, order swapped, 60 prompts).
# CPU only.   sbatch jobs/humanness.sbatch <name> <candidate_scored.jsonl> <start_scored.jsonl> [start_offset=0]
# 4 answer pairs per prompt (candidate sample k vs start sample offset+k); start-vs-start null: offset 4.
#SBATCH --job-name=rsh_humanness
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:45:00
#SBATCH --output=/home/%u/retreat-2026/logs/%x_%j.out
set -euo pipefail
PROJ=$HOME/retreat-2026
source "$PROJ/venv/bin/activate"
set -a; . "$PROJ/.env"; set +a   # OPENROUTER_API_KEY (chmod 600, never echoed)
cd "$PROJ/repo"
python -m evals.humanness_pairwise --name "$1" --candidate "$2" --start "$3" --start-offset "${4:-0}" \
  --out "$PROJ/results/humanness"
