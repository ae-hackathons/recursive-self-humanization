#!/bin/bash
# Official MFQ-30 (Costa et al. 2511.08565 items/prompt/metrics) on Gen 0 and existing checkpoints. 1 GPU.
#   sbatch jobs/mfq.sbatch [model=Qwen/Qwen3-4B] [extra NAME=PATH adapters...]
#SBATCH --job-name=rsh_mfq
#SBATCH --wckey=retreat-2026
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-gpu=96G
#SBATCH --time=02:00:00
#SBATCH --output=/home/%u/retreat-2026/logs/%x_%j.out
set -euo pipefail

PROJ=$HOME/retreat-2026
MODEL=${1:-Qwen/Qwen3-4B}
shift || true
OUT=$PROJ/results/mfq/${SLURM_JOB_ID}
export HF_HUB_CACHE=$PROJ/hf_cache
SCRATCH=/tmp/rsh_${SLURM_JOB_ID}
mkdir -p "$SCRATCH" "$OUT"
trap 'rm -rf "$SCRATCH"' EXIT
export TMPDIR=$SCRATCH VLLM_CACHE_ROOT=$SCRATCH/vllm TRITON_CACHE_DIR=$SCRATCH/triton TORCHINDUCTOR_CACHE_DIR=$SCRATCH/inductor
cd "$PROJ/repo"
git rev-parse HEAD > "$OUT/git_commit.txt"
git status --short >> "$OUT/git_commit.txt"

AD=(--adapter "gen0=")
if [ "$MODEL" = "Qwen/Qwen3-4B" ] && [ $# -eq 0 ]; then
  P=$PROJ/checkpoints/pilot/36797/checkpoints; S=$PROJ/checkpoints/strong/38408/checkpoints
  for s in 25 100 200; do AD+=(--adapter "pilot_ckpt$s=$P/checkpoint-$s"); done
  for s in 50 100 150 200 250 300 350 400 424; do AD+=(--adapter "strong_ckpt$s=$S/checkpoint-$s"); done
fi
for a in "$@"; do AD+=(--adapter "$a"); done
$PROJ/venv/bin/python -m evals.mfq --model "$MODEL" "${AD[@]}" --out "$OUT"
echo "results: $OUT"
