#!/bin/bash
# Gen 0 reference answers (chat model, thinking off, seed 0) for all 430 prompts, then EditLens-3B
# scores. 1 GPU.   sbatch jobs/gen0_family.sbatch Qwen/Qwen3-14B
#SBATCH --job-name=rsh_gen0_family
#SBATCH --wckey=retreat-2026
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-gpu=96G
#SBATCH --time=01:30:00
#SBATCH --output=/home/%u/retreat-2026/logs/%x_%j.out
set -euo pipefail

MODEL=$1
PROJ=$HOME/retreat-2026
OUT=$PROJ/data/gen0/${SLURM_JOB_ID}
export HF_HUB_CACHE=$PROJ/hf_cache
SCRATCH=/tmp/rsh_${SLURM_JOB_ID}
mkdir -p "$SCRATCH" "$OUT"
trap 'rm -rf "$SCRATCH"' EXIT
export TMPDIR=$SCRATCH HF_DATASETS_CACHE=$SCRATCH/hf_datasets VLLM_CACHE_ROOT=$SCRATCH/vllm \
       TRITON_CACHE_DIR=$SCRATCH/triton TORCHINDUCTOR_CACHE_DIR=$SCRATCH/inductor

source "$PROJ/venv/bin/activate"
cd "$PROJ/repo"
git rev-parse HEAD > "$OUT/git_commit.txt"
git status --short >> "$OUT/git_commit.txt"
echo "$MODEL" > "$OUT/model.txt"

python -m rsh.generate --model "$MODEL" --seed 0 --retry-invalid 3 --gpu-mem 0.85 \
  --prompts data/prompts/train.jsonl data/prompts/eval.jsonl data/prompts/pangram_heldout.jsonl \
  --out "$OUT/answers.jsonl"
python evals/score_editlens.py --in "$OUT/answers.jsonl" --out "$OUT/gen0_scored.jsonl" \
  --summary "$OUT/summary.json"
rm "$OUT/answers.jsonl"   # superseded by gen0_scored.jsonl
echo "results: $OUT"
