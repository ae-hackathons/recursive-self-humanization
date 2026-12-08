#!/bin/bash
# Midway check of a running GRPO arm: its latest saved checkpoint, plain prompts, 60 eval prompts x 8
# samples, seed 1 (as the 4B G0 resamples), scored with the judge, EditLens-3B and RoBERTa, reported
# under the 4B relative gates next to G0. 1 GPU.
#   sbatch --begin=HH:MM jobs/grpo_midway.sbatch <grpo_jobid> [arm=humanization] [grid_dir=39916_4B]
#SBATCH --job-name=rsh_grpo_midway
#SBATCH --wckey=retreat-2026
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-gpu=100G
#SBATCH --time=01:30:00
#SBATCH --output=/home/%u/retreat-2026/logs/%x_%j.out
set -euo pipefail
PROJ=$HOME/retreat-2026
RUN=$PROJ/checkpoints/grpo_rel/$1_${2:-humanization}
GRID=$PROJ/results/probe_grid/${3:-39916_4B}
GEN0=$PROJ/data/gen0/36620/gen0_scored.jsonl
CALIB=$PROJ/results/calibrate_reward/36696_final/calibration.json
OUT=$PROJ/results/grpo_midway/${SLURM_JOB_ID}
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
cp "$GRID/scored_G0.jsonl" "$GRID/gen0_reference.jsonl" "$GRID/scored_gen0_reference.jsonl" "$OUT/"
S=$(ls "$RUN/checkpoints" | sed -n 's/^checkpoint-//p' | sort -n | tail -1)
CKPT=$PROJ/tmp_midway_${SLURM_JOB_ID}
cp -r "$RUN/checkpoints/checkpoint-$S" "$CKPT"     # snapshot (the run keeps rotating checkpoints)
trap 'rm -rf "$SCRATCH" "$CKPT"' EXIT
echo "run=$RUN step=$S" > "$OUT/inputs.txt"
N=hum_ckpt$S
$PY -m evals.probes.generate --size 4B --family chat --variants G0 --tag "$N" --lora "$CKPT" \
  --prompts data/prompts/eval.jsonl --gen0 "$GEN0" --n 8 --seed 1 --gpu-mem 0.85 --out "$OUT"
$PY -m evals.probes.score --gen0 "$GEN0" --calibration "$CALIB" --dir "$OUT" --variants "$N" \
  --extra-detectors editlens_roberta --examples 0
$PY -m evals.probes.grid_report --family "4B=$OUT" --cells "$N" --out "$OUT/grid"
$PY -m evals.probes.length_matched --dir "$OUT" --cells "$N"
echo "results: $OUT"
