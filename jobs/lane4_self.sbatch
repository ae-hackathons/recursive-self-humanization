#!/bin/bash
# Lane 4, per model size: the chat model's own answers to the lane-4 prompts (Self-SFT control; 4 samples, thinking
# off, first complete 100-400-word answer), the matched Human-SFT / Self-SFT pair (rsh/human_sft.py pair), and
# 6 replay answers per replay instruction (enough for 50% replay). 1 GPU.
#   sbatch jobs/lane4_self.sbatch <4B|14B> <lane4_data_dir>
#SBATCH --job-name=rsh_lane4_self
#SBATCH --wckey=retreat-2026
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-gpu=100G
#SBATCH --time=02:00:00
#SBATCH --output=/home/%u/retreat-2026/logs/%x_%j.out
set -euo pipefail
PROJ=$HOME/retreat-2026
FAMILY=$1; D=$2
OUT=$D/$FAMILY
export HF_HUB_CACHE=$PROJ/hf_cache HF_DATASETS_CACHE=$PROJ/hf_cache/datasets
SCRATCH=/tmp/rsh_${SLURM_JOB_ID}
mkdir -p "$SCRATCH" "$OUT"
trap 'rm -rf "$SCRATCH"' EXIT
export TMPDIR=$SCRATCH VLLM_CACHE_ROOT=$SCRATCH/vllm TRITON_CACHE_DIR=$SCRATCH/triton TORCHINDUCTOR_CACHE_DIR=$SCRATCH/inductor
PY=$PROJ/venv/bin/python
cd "$PROJ/repo"
git rev-parse HEAD > "$OUT/git_commit.txt"
$PY -m rsh.generate --model "Qwen/Qwen3-$FAMILY" --seed 0 --n 4 --max-tokens 768 --gpu-mem 0.85 \
  --prompts "$D/prompts.jsonl" --out "$OUT/self_answers.jsonl"
$PY -m rsh.human_sft pair --human "$D/human.jsonl" --answers "$OUT/self_answers.jsonl" --out "$OUT"
R=$PROJ/data/replay/v1
$PY -m rsh.generate --model "Qwen/Qwen3-$FAMILY" --seed 0 --n 6 --max-tokens 1024 --gpu-mem 0.85 \
  --prompts "$R/instructions.jsonl" --out "$R/answers_${FAMILY}_x6.jsonl"
echo "pair: $OUT  replay: $R/answers_${FAMILY}_x6.jsonl"
