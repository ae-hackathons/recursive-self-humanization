#!/bin/bash
# Offline choice of the EditLens word-window size (no judge calls). 1 GPU.
#   sbatch jobs/window_analysis.sbatch <reward_perturbation_jobid>
#SBATCH --job-name=rsh_window_analysis
#SBATCH --wckey=retreat-2026
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-gpu=64G
#SBATCH --time=00:45:00
#SBATCH --output=/home/%u/retreat-2026/logs/%x_%j.out
set -euo pipefail
PROJ=$HOME/retreat-2026
OUT=$PROJ/results/window_analysis/${SLURM_JOB_ID}
export HF_HUB_CACHE=$PROJ/hf_cache
SCRATCH=/tmp/rsh_${SLURM_JOB_ID}
mkdir -p "$SCRATCH" "$OUT"
trap 'rm -rf "$SCRATCH"' EXIT
export TMPDIR=$SCRATCH
source "$PROJ/venv/bin/activate"
cd "$PROJ/repo"
git rev-parse HEAD > "$OUT/git_commit.txt"
python evals/window_analysis.py --rows "$PROJ/results/reward_perturbation/$1/rows.jsonl" --out "$OUT/summary.json"
