#!/bin/bash
# Fit the random-detector control arm's quantile map on Gen 0 (rsh.control). 1 GPU, ~10 min.
#SBATCH --job-name=rsh_fit_control
#SBATCH --wckey=retreat-2026
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-gpu=64G
#SBATCH --time=00:40:00
#SBATCH --output=/home/%u/retreat-2026/logs/%x_%j.out
set -euo pipefail
PROJ=$HOME/retreat-2026
OUT=$PROJ/results/control_fit/${SLURM_JOB_ID}
export HF_HUB_CACHE=$PROJ/hf_cache
mkdir -p "$OUT"
source "$PROJ/venv/bin/activate"
cd "$PROJ/repo"
git rev-parse HEAD > "$OUT/git_commit.txt"
# args: [gen0_jobid=36620] [target_detector=editlens] [window=64] [max_abs_spearman: neutral-seed search]  (job 39380: defaults)
python -m rsh.control --gen0 "$PROJ/data/gen0/${1:-36620}/gen0_scored.jsonl" --out "$OUT/random_control.json" \
  --target-detector "${2:-editlens}" --window "${3:-64}" ${4:+--max-abs-spearman $4}
