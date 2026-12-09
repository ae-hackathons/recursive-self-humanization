#!/bin/bash
# Lane 4 data: human-written assistant-style answers (rsh/human_sft.py build: ELI5 + No Robots, held out from
# our prompts / replay / IFEval / MMLU-Pro / GSM8K / persona items, < 20% AI on RoBERTa AND EditLens-3B,
# 100-400 words; ~2/3 explanatory, ~1/3 varied instructions). 1 GPU (embeddings, detectors).
#   sbatch jobs/lane4_data.sbatch [n_explain=2000] [n_instruct=1000]
#SBATCH --job-name=rsh_lane4_data
#SBATCH --wckey=retreat-2026
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-gpu=100G
#SBATCH --time=02:00:00
#SBATCH --output=/home/%u/retreat-2026/logs/%x_%j.out
set -euo pipefail
PROJ=$HOME/retreat-2026
OUT=$PROJ/data/lane4/${SLURM_JOB_ID}
export HF_HUB_CACHE=$PROJ/hf_cache HF_DATASETS_CACHE=$PROJ/hf_cache/datasets
mkdir -p "$OUT"
PY=$PROJ/venv/bin/python
cd "$PROJ/repo"
git rev-parse HEAD > "$OUT/git_commit.txt"
$PY -m rsh.human_sft build --out "$OUT" --n-explain "${1:-2000}" --n-instruct "${2:-1000}"
echo "data: $OUT"
