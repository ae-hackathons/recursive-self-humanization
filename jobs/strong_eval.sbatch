#!/bin/bash
# Held-out eval of strong-run checkpoints on the 60 eval prompts with the training reward
# (windowed EditLens, all gates). 1 GPU.
#   sbatch jobs/strong_eval.sbatch <strong_jobid> <step> [<step> ...]     (0 = Gen 0 resample)
#SBATCH --job-name=rsh_strong_eval
#SBATCH --wckey=retreat-2026
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-gpu=96G
#SBATCH --time=02:00:00
#SBATCH --output=/home/%u/retreat-2026/logs/%x_%j.out
set -euo pipefail
PROJ=$HOME/retreat-2026
RUN=$PROJ/checkpoints/strong/$1; shift
GEN0=$PROJ/data/gen0/36620/gen0_scored.jsonl
CALIB=$PROJ/results/calibrate_reward/36696_final/calibration.json
OUT=$PROJ/results/strong_eval/${SLURM_JOB_ID}
ANS=$PROJ/results/strong_eval/answers
export HF_HUB_CACHE=$PROJ/hf_cache
SCRATCH=/tmp/rsh_${SLURM_JOB_ID}
mkdir -p "$SCRATCH" "$OUT" "$ANS"
trap 'rm -rf "$SCRATCH"' EXIT
export TMPDIR=$SCRATCH VLLM_CACHE_ROOT=$SCRATCH/vllm TRITON_CACHE_DIR=$SCRATCH/triton TORCHINDUCTOR_CACHE_DIR=$SCRATCH/inductor
source "$PROJ/venv/bin/activate"
set -a; . "$PROJ/.env"; set +a
cd "$PROJ/repo"
git rev-parse HEAD > "$OUT/git_commit.txt"
SPECS=()
for s in "$@"; do
  f=$ANS/$(basename $RUN)_step$s.jsonl
  if [ ! -s "$f" ]; then
    if [ "$s" = 0 ]; then
      python -m rsh.generate --model Qwen/Qwen3-4B --seed 1 --prompts data/prompts/eval.jsonl --out "$f"
    else
      python -m rsh.generate --model Qwen/Qwen3-4B --seed 1 --lora "$RUN/checkpoints/checkpoint-$s" \
        --prompts data/prompts/eval.jsonl --out "$f"
    fi
  fi
  SPECS+=("step$s=$f")
done
python evals/checkpoint_eval.py --gen0 "$GEN0" --calibration "$CALIB" --answers "${SPECS[@]}" --out "$OUT" \
  --reward-override window_words=64 --reward-override window_reference_norm=true
echo "results: $OUT"
