#!/bin/bash
# Stage 1 probes (no training): generate G0/P0 (chat) and P1/P2/P3 (base), then score. 1 GPU.
#   sbatch jobs/probes.sbatch <gen0_jobid> <calibration_jobid> [prompts=data/prompts/eval.jsonl] [n=8] [reuse_jobid]
# reuse_jobid: copy that job's generations (same prompts/n/seed) and only re-score.
#SBATCH --job-name=rsh_probes
#SBATCH --wckey=retreat-2026
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-gpu=96G
#SBATCH --time=02:30:00
#SBATCH --output=/home/%u/retreat-2026/logs/%x_%j.out
set -euo pipefail

PROJ=$HOME/retreat-2026
GEN0=$PROJ/data/gen0/$1/gen0_scored.jsonl
CALIB=$PROJ/results/calibrate_reward/$2/calibration.json
PROMPTS=${3:-data/prompts/eval.jsonl}
N=${4:-8}
OUT=$PROJ/results/probes/${SLURM_JOB_ID}
export HF_HUB_CACHE=$PROJ/hf_cache
SCRATCH=/tmp/rsh_${SLURM_JOB_ID}
mkdir -p "$SCRATCH" "$OUT"
trap 'rm -rf "$SCRATCH"' EXIT
export TMPDIR=$SCRATCH HF_DATASETS_CACHE=$SCRATCH/hf_datasets VLLM_CACHE_ROOT=$SCRATCH/vllm \
       TRITON_CACHE_DIR=$SCRATCH/triton TORCHINDUCTOR_CACHE_DIR=$SCRATCH/inductor

PY=$PROJ/venv/bin/python
set -a; . "$PROJ/.env"; set +a   # OPENROUTER_API_KEY (chmod 600, never echoed)
cd "$PROJ/repo"
git rev-parse HEAD > "$OUT/git_commit.txt"
git status --short >> "$OUT/git_commit.txt"   # uncommitted (rsynced) changes, if any
cp "$CALIB" "$OUT/calibration_used.json"

REUSE=${5:-}
if [ -n "$REUSE" ]; then
  for f in G0 P0 P1 P2 P3r2 P3r3; do cp "$PROJ/results/probes/$REUSE/$f.jsonl" "$OUT/"; done
  cp "$PROJ/results/probes/$REUSE/"{fewshot_used.json,P1_prompt_example.txt,P2_prompt_example.txt} "$OUT/"
  echo "generations reused from job $REUSE" > "$OUT/reused_from.txt"
else
$PY -m evals.probes.generate --family chat --variants G0 P0 --prompts "$PROMPTS" --gen0 "$GEN0" --n "$N" --out "$OUT"
$PY -m evals.probes.generate --family base --variants P1 P3 --prompts "$PROMPTS" --gen0 "$GEN0" --n "$N" --out "$OUT"
fi
$PY -m evals.probes.score --gen0 "$GEN0" --calibration "$CALIB" --dir "$OUT" --variants G0 P0 P1 P2 P3r2 P3r3
echo "results: $OUT"
