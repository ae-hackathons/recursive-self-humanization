#!/bin/bash
# Replay data: build the shared replay instruction set once (rsh/replay.py: ~600 instructions, held out from
# every eval), then the chat model answers them itself (thinking off, seed 0, up to 1024 tokens). 1 GPU.
#   sbatch jobs/replay_answers.sbatch <4B|14B> [n=1]   (n > 1: n answers per instruction, seeded -> answers_<F>_x<n>.jsonl)
#SBATCH --job-name=rsh_replay
#SBATCH --wckey=retreat-2026
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-gpu=100G
#SBATCH --time=01:00:00
#SBATCH --output=/home/%u/retreat-2026/logs/%x_%j.out
set -euo pipefail
PROJ=$HOME/retreat-2026
FAMILY=$1; NS=${2:-1}; SUF=""; [ "$NS" -gt 1 ] && SUF=_x$NS
D=$PROJ/data/replay/v1
export HF_HUB_CACHE=$PROJ/hf_cache HF_DATASETS_CACHE=$PROJ/hf_cache/datasets
SCRATCH=/tmp/rsh_${SLURM_JOB_ID}
mkdir -p "$SCRATCH" "$D"
trap 'rm -rf "$SCRATCH"' EXIT
export TMPDIR=$SCRATCH VLLM_CACHE_ROOT=$SCRATCH/vllm TRITON_CACHE_DIR=$SCRATCH/triton TORCHINDUCTOR_CACHE_DIR=$SCRATCH/inductor
PY=$PROJ/venv/bin/python
set -a; . "$PROJ/.env"; set +a   # OPENROUTER_API_KEY (chmod 600, never echoed)
cd "$PROJ/repo"
git rev-parse HEAD > "$D/git_commit_$FAMILY.txt"
[ -s "$D/instructions.jsonl" ] || $PY -m rsh.replay build --out "$D"
$PY -m rsh.generate --model "Qwen/Qwen3-$FAMILY" --seed 0 --max-tokens 1024 --gpu-mem 0.85 \
  --n "$NS" --prompts "$D/instructions.jsonl" --out "$D/answers_$FAMILY$SUF.jsonl"
$PY - "$D/answers_$FAMILY$SUF.jsonl" <<'PYEOF'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1])]
print({"n": len(rows), "complete": sum(r.get("finish_reason") == "stop" for r in rows)})
PYEOF
echo "replay: $D/answers_$FAMILY$SUF.jsonl"
