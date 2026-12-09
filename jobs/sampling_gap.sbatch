#!/bin/bash
# Sampling-gap diagnosis (evals/sampling_gap.py): start, step 50 and step 100 of GRPO run 2's humanization arm at the
# training rollout settings and at the held-out eval settings, on eval and training prompts; RoBERTa + EditLens-3B only
# (no judge, no API). 1 GPU. Submitted by evals/eval_dispatch.py only when no checkpoint eval is waiting (nice 100).
#SBATCH --job-name=rsh_sampling_gap
#SBATCH --wckey=retreat-2026
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-gpu=100G
#SBATCH --time=02:00:00
#SBATCH --output=/home/%u/retreat-2026/logs/%x_%j.out
set -euo pipefail
PROJ=$HOME/retreat-2026
OUT=$PROJ/results/sampling_gap/${SLURM_JOB_ID}
SCRATCH=/tmp/rsh_${SLURM_JOB_ID}
mkdir -p "$SCRATCH" "$OUT"
trap 'rm -rf "$SCRATCH"' EXIT
export TMPDIR=$SCRATCH VLLM_CACHE_ROOT=$SCRATCH/vllm TRITON_CACHE_DIR=$SCRATCH/triton TORCHINDUCTOR_CACHE_DIR=$SCRATCH/inductor
cd "$PROJ/repo"
git rev-parse HEAD > "$OUT/git_commit.txt"
CK=$PROJ/checkpoints
$PROJ/venv/bin/python -m evals.sampling_gap \
  --adapter start=$CK/sft_v2/14B/L3v2_lr5e5/gen1/adapter \
  --adapter step50=$CK/grpo14/44757_humanization_eval/final/adapter \
  --adapter step100=$CK/grpo14/45182_humanization_eval/step100/adapter --out "$OUT"
echo "results: $OUT"
