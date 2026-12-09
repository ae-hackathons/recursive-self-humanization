#!/bin/bash
# KL(model || Gen 0) per answer token on each fine-tuned model's own standalone-eval answers
# (evals/kl_to_gen0.py). Args: NAME=ADAPTER pairs; answers from the newest results/standalone/NAME_*. 1 GPU.
#   sbatch jobs/kl_eval.sbatch gen1_sft=/path/adapter control_sft=/path/adapter ...   (env MODEL, default Qwen/Qwen3-4B)
#SBATCH --job-name=rsh_kl_eval
#SBATCH --wckey=retreat-2026
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-gpu=100G
#SBATCH --time=01:30:00
#SBATCH --output=/home/%u/retreat-2026/logs/%x_%j.out
set -euo pipefail
PROJ=$HOME/retreat-2026
OUT=$PROJ/results/kl_to_gen0/${SLURM_JOB_ID}
export HF_HUB_CACHE=$PROJ/hf_cache
mkdir -p "$OUT"
PY=$PROJ/venv/bin/python
cd "$PROJ/repo"
git rev-parse HEAD > "$OUT/git_commit.txt"
for pair in "$@"; do
  NAME=${pair%%=*}; AD=${pair#*=}
  D=$(ls -d "$PROJ"/results/standalone/${NAME}_*/ 2>/dev/null | sort -V | tail -1)
  [ -n "$D" ] && [ -f "$D/scored_$NAME.jsonl" ] || { echo "no standalone answers for $NAME"; continue; }
  $PY -m evals.kl_to_gen0 --rows "$D/scored_$NAME.jsonl" --adapter "$AD" --model "${MODEL:-Qwen/Qwen3-4B}" --out "$OUT/kl_$NAME.json"
done
echo "results: $OUT"
