#!/bin/bash
# Lane 4, per model size: the chat model's own answers to the lane-4 prompts (Self-SFT control; 4 samples, thinking
# off, first complete 100-400-word answer), the matched Human-SFT / Self-SFT pair (rsh/human_sft.py pair), and
# 6 replay answers per replay instruction (enough for 50% replay). 1 GPU.
#   sbatch jobs/lane4_self.sbatch <4B|14B> <lane4_data_dir> [lh=1]
# lh=1 (default): the self answers are generated with a length hint ("about N words", N = the paired human answer's
# length) appended to the question; both arms still TRAIN on the plain question. Without it most Qwen answers to
# ELI5 questions exceed 400 words and the pair loses 2/3 of its prompts (job 43057/43058: 1,107 / 1,134 of 3,000).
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
FAMILY=$1; D=$2; LH=${3:-1}
OUT=$D/$FAMILY; [ "$LH" = 1 ] && OUT=$D/${FAMILY}_lh
export HF_HUB_CACHE=$PROJ/hf_cache HF_DATASETS_CACHE=$PROJ/hf_cache/datasets
SCRATCH=/tmp/rsh_${SLURM_JOB_ID}
mkdir -p "$SCRATCH" "$OUT"
trap 'rm -rf "$SCRATCH"' EXIT
export TMPDIR=$SCRATCH VLLM_CACHE_ROOT=$SCRATCH/vllm TRITON_CACHE_DIR=$SCRATCH/triton TORCHINDUCTOR_CACHE_DIR=$SCRATCH/inductor
PY=$PROJ/venv/bin/python
cd "$PROJ/repo"
git rev-parse HEAD > "$OUT/git_commit.txt"
PR=$D/prompts.jsonl
if [ "$LH" = 1 ]; then
  PR=$OUT/prompts_self.jsonl
  $PY - "$D/human.jsonl" "$D/prompts.jsonl" "$PR" <<'PYEOF'
import json, sys
words = {r["id"]: r["n_words"] for r in map(json.loads, open(sys.argv[1]))}
with open(sys.argv[3], "w") as f:
    for r in map(json.loads, open(sys.argv[2])):
        n = max(100, int(round(words[r["id"]] / 10.0)) * 10)
        f.write(json.dumps({**r, "prompt": r["prompt"] + f"\n\n(Please answer in about {n} words.)"}) + "\n")
PYEOF
fi
$PY -m rsh.generate --model "Qwen/Qwen3-$FAMILY" --seed 0 --n 4 --max-tokens 768 --gpu-mem 0.85 \
  --prompts "$PR" --out "$OUT/self_answers.jsonl"
$PY -m rsh.human_sft pair --human "$D/human.jsonl" --answers "$OUT/self_answers.jsonl" --out "$OUT"
R=$PROJ/data/replay/v1
[ -s "$R/answers_${FAMILY}_x6.jsonl" ] || $PY -m rsh.generate --model "Qwen/Qwen3-$FAMILY" --seed 0 --n 6 --max-tokens 1024 --gpu-mem 0.85 \
  --prompts "$R/instructions.jsonl" --out "$R/answers_${FAMILY}_x6.jsonl"
echo "pair: $OUT  replay: $R/answers_${FAMILY}_x6.jsonl"
