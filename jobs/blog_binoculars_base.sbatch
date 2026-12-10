#!/bin/bash
# Blog gap check 1, Binoculars part: the 14B probe-grid BASE generations (job 39917, 60 prompts x 8), Llama-3.1-8B pair
# from our own HF cache (never the shared folder), calibration as before.
#SBATCH --job-name=rsh_blog_binoc_base
#SBATCH --wckey=retreat-2026
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-gpu=80G
#SBATCH --time=01:00:00
#SBATCH --nice=100
#SBATCH --output=/home/%u/retreat-2026/logs/%x_%j.out
set -euo pipefail
PROJ=$HOME/retreat-2026
OUT=$PROJ/results/binoculars/blog_base_${SLURM_JOB_ID}
mkdir -p "$OUT"
cd "$PROJ/repo"
git rev-parse HEAD > "$OUT/git_commit.txt"
HF_HOME=$PROJ/hf_home HF_HUB_CACHE=$PROJ/hf_home/hub RSH_SHARED_HF_CACHE=/nonexistent HF_HUB_OFFLINE=1 \
  $PROJ/venv/bin/python -m evals.binoculars score-many --cal "$PROJ/results/binoculars/calibration.json" --outdir "$OUT" \
  --sets 14B_BASE_grid=$PROJ/results/probe_grid/39917_14B/scored_BASE.jsonl
echo "results: $OUT"
