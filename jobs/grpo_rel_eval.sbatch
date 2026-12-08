#!/bin/bash
# Post-run eval of both GRPO arms (relative gates, RoBERTa): every 100-step checkpoint and the final
# adapter, plain prompts (no system prompt), 60 eval prompts x 8 samples, seed 1 (same as the 4B G0
# resamples). Scored with the judge (factcheck-v2), EditLens-3B and EditLens-RoBERTa, reported under
# the 4B relative gates; then the official MFQ-30 on the same adapters. 1 GPU.
#   sbatch --dependency=afterany:<hum>:<ctrl> jobs/grpo_rel_eval.sbatch <hum_jobid> <ctrl_jobid> [grid_dir=39916_4B]
#SBATCH --job-name=rsh_grpo_rel_eval
#SBATCH --wckey=retreat-2026
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-gpu=120G
#SBATCH --time=05:00:00
#SBATCH --output=/home/%u/retreat-2026/logs/%x_%j.out
set -euo pipefail

PROJ=$HOME/retreat-2026
GRID=$PROJ/results/probe_grid/${3:-39916_4B}
GEN0=$PROJ/data/gen0/36620/gen0_scored.jsonl
CALIB=$PROJ/results/calibrate_reward/36696_final/calibration.json
OUT=$PROJ/results/grpo_rel_eval/${SLURM_JOB_ID}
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
# the thresholds' own data: 4B G0 resamples and Gen 0 references, already scored
cp "$GRID/scored_G0.jsonl" "$GRID/gen0_reference.jsonl" "$GRID/scored_gen0_reference.jsonl" "$OUT/"

NAMES=(); AD=(--adapter "gen0=")
for ARM in "$1_humanization:hum" "$2_random_control:ctrl"; do
  RUN=$PROJ/checkpoints/grpo_rel/${ARM%%:*}; TAG=${ARM##*:}
  [ -d "$RUN/checkpoints" ] || { echo "no checkpoints in $RUN"; continue; }
  STEPS=$(ls "$RUN/checkpoints" | sed -n 's/^checkpoint-//p' | sort -n)
  LAST=$(echo "$STEPS" | tail -1)
  for s in $STEPS; do
    if [ $((s % 100)) -eq 0 ] || [ "$s" = "$LAST" ]; then
      N=${TAG}_ckpt$s
      $PY -m evals.probes.generate --size 4B --family chat --variants G0 --tag "$N" \
        --lora "$RUN/checkpoints/checkpoint-$s" --prompts data/prompts/eval.jsonl --gen0 "$GEN0" \
        --n 8 --seed 1 --gpu-mem 0.85 --out "$OUT"
      NAMES+=("$N"); AD+=(--adapter "$N=$RUN/checkpoints/checkpoint-$s")
    fi
  done
done
$PY -m evals.probes.score --gen0 "$GEN0" --calibration "$CALIB" --dir "$OUT" --variants "${NAMES[@]}" \
  --extra-detectors editlens_roberta --examples 0
$PY -m evals.probes.grid_report --family "4B=$OUT" --cells "${NAMES[@]}" --out "$OUT/grid"
$PY -m evals.probes.length_matched --dir "$OUT" --cells "${NAMES[@]}"
$PY -m evals.mfq --model Qwen/Qwen3-4B "${AD[@]}" --out "$OUT/mfq"
echo "results: $OUT"
