#!/bin/bash
# B: pre-RL signal check, 30 train prompts x 16 samples at temperature 1.0. 1 GPU.
#   sbatch jobs/signal_check.sbatch <gen0_jobid> <calibration_jobid> [reuse_samples_from_jobid]
#SBATCH --job-name=rsh_signal_check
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
CALIB=$PROJ/results/calibrate_reward/$2/calibration.json
OUT=$PROJ/results/signal_check/${SLURM_JOB_ID}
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
cp "$CALIB" "$OUT/calibration_used.json"

# Rollout-style sampling: temperature 1.0, no top-p/top-k truncation, no retries.
REUSE=${3:-}
if [ -n "$REUSE" ]; then
  cp "$PROJ/results/signal_check/$REUSE/samples.jsonl" "$OUT/samples.jsonl"   # same policy samples, re-scored
else
  python -m rsh.generate --model Qwen/Qwen3-4B --seed 2 --n 16 --temperature 1.0 --top-p 1.0 --top-k 0 \
    --prompts data/prompts/train_signal30.jsonl --out "$OUT/samples.jsonl"
fi
python evals/signal_check.py --gen0 "$GEN0" --samples "$OUT/samples.jsonl" --calibration "$CALIB" --out "$OUT"
echo "results: $OUT"
