#!/bin/bash
# Start-anchored gates for one GRPO arm (rsh.start_anchor): the starting model's own answers on the training prompts
# (8 per prompt, eval decoding, seed 2) give the per-prompt median length; samples 0 and 1 are judged (reward parts,
# factcheck-v2) to fit the completeness 25th percentile (sample 0) and report the gate pass rate (sample 1). 1 GPU.
#   sbatch jobs/start_anchor.sbatch <tag> <init_adapter>      -> results/start_anchor/<tag>
#SBATCH --job-name=rsh_start_anchor
#SBATCH --wckey=retreat-2026
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-gpu=120G
#SBATCH --time=01:30:00
#SBATCH --output=/home/%u/retreat-2026/logs/%x_%j.out
set -euo pipefail
TAG=$1; INIT=$2
PROJ=$HOME/retreat-2026
GEN0=$PROJ/data/gen0/39915/gen0_scored.jsonl
GRID=$PROJ/results/probe_grid/39917_14B
OUT=$PROJ/results/start_anchor/$TAG
export HF_HUB_CACHE=$PROJ/hf_cache
SCRATCH=/tmp/rsh_${SLURM_JOB_ID}
mkdir -p "$SCRATCH" "$OUT"
trap 'rm -rf "$SCRATCH"' EXIT
export TMPDIR=$SCRATCH HF_DATASETS_CACHE=$SCRATCH/hf_datasets VLLM_CACHE_ROOT=$SCRATCH/vllm \
       TRITON_CACHE_DIR=$SCRATCH/triton TORCHINDUCTOR_CACHE_DIR=$SCRATCH/inductor
PY=$PROJ/venv/bin/python
set -a; . "$PROJ/.env"; set +a   # OPENROUTER_API_KEY (chmod 600, never echoed)
cd "$PROJ/repo"
git rev-parse HEAD > "$OUT/git_commit.txt"; git status --short >> "$OUT/git_commit.txt"
echo "tag=$TAG init=$INIT" > "$OUT/inputs.txt"
$PY -m evals.probes.generate --size 14B --family chat --variants G0 --tag START --lora "$INIT" \
  --prompts data/prompts/train.jsonl --gen0 "$GEN0" --n 8 --seed 2 --gpu-mem 0.85 --out "$OUT"
$PY -c "
import json,sys
with open('$OUT/STARTAB.jsonl','w') as f:
    for l in open('$OUT/START.jsonl'):
        if json.loads(l)['sample'] in (0, 1): f.write(l)"
$PY -m evals.probes.score --gen0 "$GEN0" --calibration "$GRID/calibration_used.json" --dir "$OUT" \
  --answers "STARTAB=$OUT/STARTAB.jsonl" --examples 0
$PY -m rsh.start_anchor --answers "$OUT/START.jsonl" --scored "$OUT/scored_STARTAB.jsonl" \
  --base-thresholds "$GRID/grid/thresholds_14B.json" --gen0 "$GEN0" --out "$OUT"
echo "results: $OUT"
