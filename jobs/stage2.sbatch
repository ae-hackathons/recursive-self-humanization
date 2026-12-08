#!/bin/bash
# Stage 2: best probe variant on the 270 train prompts (16 samples), keep the best passing
# sample per prompt, LoRA-SFT Qwen3-4B chat on them ("Gen 1-SFT"), then evaluate it standalone
# (plain prompts, no system prompt / no rewrite pipeline) on the 60 eval prompts, 8 samples.
#   sbatch jobs/stage2.sbatch <gen0_jobid> <calibration_jobid> <variant: P0|P1|P2|P3r2|P3r3>
#SBATCH --job-name=rsh_stage2
#SBATCH --wckey=retreat-2026
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-gpu=120G
#SBATCH --time=04:00:00
#SBATCH --output=/home/%u/retreat-2026/logs/%x_%j.out
set -euo pipefail

PROJ=$HOME/retreat-2026
GEN0=$PROJ/data/gen0/$1/gen0_scored.jsonl
CALIB=$PROJ/results/calibrate_reward/$2/calibration.json
V=$3
OUT=$PROJ/results/stage2/${SLURM_JOB_ID}
CK=$PROJ/checkpoints/sft/${SLURM_JOB_ID}
export HF_HUB_CACHE=$PROJ/hf_cache
SCRATCH=/tmp/rsh_${SLURM_JOB_ID}
mkdir -p "$SCRATCH" "$OUT" "$CK"
trap 'rm -rf "$SCRATCH"' EXIT
export TMPDIR=$SCRATCH HF_DATASETS_CACHE=$SCRATCH/hf_datasets VLLM_CACHE_ROOT=$SCRATCH/vllm \
       TRITON_CACHE_DIR=$SCRATCH/triton TORCHINDUCTOR_CACHE_DIR=$SCRATCH/inductor
PY=$PROJ/venv/bin/python
set -a; . "$PROJ/.env"; set +a   # OPENROUTER_API_KEY (chmod 600, never echoed)
cd "$PROJ/repo"
git rev-parse HEAD > "$OUT/git_commit.txt"; git status --short >> "$OUT/git_commit.txt"

case $V in
  P0) FAM=chat; GV=P0 ;;
  P1) FAM=base; GV=P1 ;;
  P2) FAM=base; GV=P2 ;;
  P3r*) FAM=base; GV=P3 ;;
esac
# 1. generate on the train prompts (16 samples) and score with the full reward
$PY -m evals.probes.generate --family $FAM --variants $GV --prompts data/prompts/train.jsonl --gen0 "$GEN0" \
  --n 16 --seed 100 --out "$OUT/train_gen"
$PY -m evals.probes.score --gen0 "$GEN0" --calibration "$CALIB" --dir "$OUT/train_gen" --variants $V --examples 0
# 2. best passing sample per prompt -> SFT data
$PY -m evals.probes.select_sft --scored "$OUT/train_gen/scored_$V.jsonl" --out "$OUT/sft_data.jsonl"
# 3. LoRA SFT (adapter only)
$PY -m rsh.sft --data "$OUT/sft_data.jsonl" --out "$CK"
# 4. standalone eval: plain prompts, Gen 1-SFT, 8 samples on the 60 eval prompts (same seed as G0)
$PY -m evals.probes.generate --family chat --variants G0 --tag SFT --lora "$CK/adapter" \
  --prompts data/prompts/eval.jsonl --gen0 "$GEN0" --n 8 --seed 0 --out "$OUT/eval"
$PY -m evals.probes.score --gen0 "$GEN0" --calibration "$CALIB" --dir "$OUT/eval" --variants SFT
echo "adapter: $CK/adapter"
echo "results: $OUT"
