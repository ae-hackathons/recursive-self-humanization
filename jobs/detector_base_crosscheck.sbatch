#!/bin/bash
# Re-score 20 smoke-test texts on the official meta-llama base. Usage:
#   sbatch jobs/detector_base_crosscheck.sbatch <smoke_jobid>
#SBATCH --job-name=rsh_detector_crosscheck
#SBATCH --wckey=retreat-2026
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-gpu=64G
#SBATCH --time=00:30:00
#SBATCH --output=/home/%u/retreat-2026/logs/%x_%j.out
set -euo pipefail
PROJ=$HOME/retreat-2026
export HF_HUB_CACHE=$PROJ/hf_cache
SCRATCH=/tmp/rsh_${SLURM_JOB_ID}
mkdir -p "$SCRATCH"
trap 'rm -rf "$SCRATCH"' EXIT
export TMPDIR=$SCRATCH HF_DATASETS_CACHE=$SCRATCH/hf_datasets
source "$PROJ/venv/bin/activate"
cd "$PROJ/repo"
python evals/detector_base_crosscheck.py --run "$PROJ/results/detector_smoke/$1" \
  --base-model meta-llama/Llama-3.2-3B --n 20 --out "$PROJ/results/detector_base_crosscheck/${SLURM_JOB_ID}"
