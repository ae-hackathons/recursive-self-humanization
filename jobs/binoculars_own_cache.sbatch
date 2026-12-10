#!/bin/bash
# Binoculars with the Llama-3.1-8B pair downloaded into OUR cache (~/retreat-2026/hf_home), because the shared
# cache folder for it is no longer readable to us (we never touch the shared folder). Loads the pair once and
# scores every set given as name=scored.jsonl -> results/binoculars/own_cache/<name>.json. 1 GPU, nice 100.
#   sbatch jobs/binoculars_own_cache.sbatch name=scored.jsonl ...
#SBATCH --job-name=rsh_binoculars_own
#SBATCH --wckey=retreat-2026
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-gpu=96G
#SBATCH --time=02:00:00
#SBATCH --nice=100
#SBATCH --output=/home/%u/retreat-2026/logs/%x_%j.out
set -euo pipefail
PROJ=$HOME/retreat-2026
export HF_HOME=$PROJ/hf_home HF_HUB_CACHE=$PROJ/hf_home/hub RSH_SHARED_HF_CACHE=/nonexistent
mkdir -p "$HF_HUB_CACHE"
PY=$PROJ/venv/bin/python
cd "$PROJ/repo"
for m in NousResearch/Meta-Llama-3.1-8B NousResearch/Meta-Llama-3.1-8B-Instruct; do
  $PY -c "from huggingface_hub import snapshot_download as s; print(s('$m', allow_patterns=['*.json','*.safetensors','tokenizer*']))"
done
$PY -m evals.binoculars score-many --cal "$PROJ/results/binoculars/calibration.json" \
  --outdir "$PROJ/results/binoculars/own_cache" --sets "$@"
