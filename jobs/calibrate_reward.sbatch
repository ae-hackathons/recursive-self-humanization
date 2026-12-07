#!/bin/bash
# Calibrate coverage/judge bands on 60 train prompts. 1 GPU (judge + EditLens + NLI share it).
#   sbatch jobs/calibrate_reward.sbatch <gen0_jobid> [reuse_resample_from_jobid]
#SBATCH --job-name=rsh_calibrate
#SBATCH --wckey=retreat-2026
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-gpu=64G
#SBATCH --time=01:30:00
#SBATCH --output=/home/%u/retreat-2026/logs/%x_%j.out
set -euo pipefail

PROJ=$HOME/retreat-2026
GEN0=$PROJ/data/gen0/$1/gen0_scored.jsonl
OUT=$PROJ/results/calibrate_reward/${SLURM_JOB_ID}
export HF_HUB_CACHE=$PROJ/hf_cache
SCRATCH=/tmp/rsh_${SLURM_JOB_ID}
mkdir -p "$SCRATCH" "$OUT"
trap 'rm -rf "$SCRATCH"' EXIT
export TMPDIR=$SCRATCH HF_DATASETS_CACHE=$SCRATCH/hf_datasets VLLM_CACHE_ROOT=$SCRATCH/vllm \
       TRITON_CACHE_DIR=$SCRATCH/triton TORCHINDUCTOR_CACHE_DIR=$SCRATCH/inductor

source "$PROJ/venv/bin/activate"
set -a; . "$PROJ/.env"; set +a   # OPENROUTER_API_KEY (chmod 600, never echoed)
cd "$PROJ/repo"
git rev-parse HEAD > "$OUT/git_commit.txt"

REUSE=${2:-}
if [ -n "$REUSE" ]; then
  cp "$PROJ/results/calibrate_reward/$REUSE/resample_seed1.jsonl" "$OUT/resample_seed1.jsonl"   # same policy samples, re-scored
else
  python -m rsh.generate --model Qwen/Qwen3-4B --seed 1 --retry-invalid 3 \
    --prompts data/prompts/train_calib60.jsonl --out "$OUT/resample_seed1.jsonl"
fi
python evals/calibrate_reward.py --gen0 "$GEN0" --resample "$OUT/resample_seed1.jsonl" --out "$OUT"
echo "results: $OUT"
