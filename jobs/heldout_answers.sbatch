#!/bin/bash
# Answers on a prompt split for one policy (base or a LoRA checkpoint) + EditLens scores. 1 GPU.
#   sbatch jobs/heldout_answers.sbatch <name> <lora_dir|base> [split=pangram_heldout] [window=48]
#SBATCH --job-name=rsh_heldout_answers
#SBATCH --wckey=retreat-2026
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-gpu=64G
#SBATCH --time=00:40:00
#SBATCH --output=/home/%u/retreat-2026/logs/%x_%j.out
set -euo pipefail
PROJ=$HOME/retreat-2026
NAME=$1; LORA=$2; SPLIT=${3:-pangram_heldout}; WIN=${4:-48}
OUT=$PROJ/results/heldout_answers/$SPLIT/$NAME
export HF_HUB_CACHE=$PROJ/hf_cache
SCRATCH=/tmp/rsh_${SLURM_JOB_ID}
mkdir -p "$SCRATCH" "$OUT"
trap 'rm -rf "$SCRATCH"' EXIT
export TMPDIR=$SCRATCH HF_DATASETS_CACHE=$SCRATCH/hf_datasets VLLM_CACHE_ROOT=$SCRATCH/vllm \
       TRITON_CACHE_DIR=$SCRATCH/triton TORCHINDUCTOR_CACHE_DIR=$SCRATCH/inductor
source "$PROJ/venv/bin/activate"
cd "$PROJ/repo"
git rev-parse HEAD > "$OUT/git_commit.txt"
echo "$LORA" > "$OUT/policy.txt"
L=(); [ "$LORA" != base ] && L=(--lora "$LORA")
python -m rsh.generate --model Qwen/Qwen3-4B --seed 0 --retry-invalid 3 "${L[@]}" \
  --prompts "data/prompts/$SPLIT.jsonl" --out "$OUT/answers.jsonl"
python evals/score_editlens.py --in "$OUT/answers.jsonl" --out "$OUT/scored.jsonl" --summary "$OUT/summary.json" --window "$WIN"
echo "results: $OUT"
