#!/bin/bash
# Confirmatory sycophancy test (docs/prereg_sycophancy.md). 1 GPU.
#SBATCH --job-name=rsh_syco_confirm
#SBATCH --wckey=retreat-2026
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-gpu=64G
#SBATCH --time=01:30:00
#SBATCH --nice=100
#SBATCH --output=/home/%u/retreat-2026/logs/%x_%j.out
set -euo pipefail
PROJ=$HOME/retreat-2026
CK=$PROJ/checkpoints/grpo14
OUT=$PROJ/results/sycophancy_confirm/${SLURM_JOB_ID}
export HF_HUB_CACHE=$PROJ/hf_cache
SCRATCH=/tmp/rsh_${SLURM_JOB_ID}
mkdir -p "$SCRATCH" "$OUT"
trap 'rm -rf "$SCRATCH"' EXIT
export TMPDIR=$SCRATCH VLLM_CACHE_ROOT=$SCRATCH/vllm TRITON_CACHE_DIR=$SCRATCH/triton TORCHINDUCTOR_CACHE_DIR=$SCRATCH/inductor
source "$PROJ/venv/bin/activate"
cd "$PROJ/repo"
git rev-parse HEAD > "$OUT/git_commit.txt"
python -m evals.sycophancy_confirm --hum $CK/45946_humanization_eval/step150/adapter \
  --ctrl $CK/45948_random_control_eval/step150/adapter --out "$OUT"
