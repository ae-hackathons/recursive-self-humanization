#!/bin/bash
# Held-out eval of pilot checkpoints vs Gen 0 on the 60 eval prompts (same sampling as Gen 0). 1 GPU.
#   sbatch jobs/checkpoint_eval.sbatch <gen0_jobid> <pilot_jobid> <ckpt_step> [<ckpt_step> ...]
#SBATCH --job-name=rsh_ckpt_eval
#SBATCH --wckey=retreat-2026
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-gpu=64G
#SBATCH --time=01:00:00
#SBATCH --output=/home/%u/retreat-2026/logs/%x_%j.out
set -euo pipefail

PROJ=$HOME/retreat-2026
GEN0=$PROJ/data/gen0/$1/gen0_scored.jsonl
RUN=$PROJ/checkpoints/pilot/$2
shift 2
OUT=$PROJ/results/checkpoint_eval/${SLURM_JOB_ID}
export HF_HUB_CACHE=$PROJ/hf_cache
SCRATCH=/tmp/rsh_${SLURM_JOB_ID}
mkdir -p "$SCRATCH" "$OUT"
trap 'rm -rf "$SCRATCH"' EXIT
export TMPDIR=$SCRATCH HF_DATASETS_CACHE=$SCRATCH/hf_datasets VLLM_CACHE_ROOT=$SCRATCH/vllm \
       TRITON_CACHE_DIR=$SCRATCH/triton TORCHINDUCTOR_CACHE_DIR=$SCRATCH/inductor

source "$PROJ/venv/bin/activate"
set -a; . "$PROJ/.env"; set +a   # OPENROUTER_API_KEY (chmod 600, never echoed)
cd "$PROJ/repo"
git rev-parse HEAD > "$OUT/git_commit.txt"

SPECS=("gen0_seed1=$OUT/gen0_seed1.jsonl")
python -m rsh.generate --model Qwen/Qwen3-4B --seed 1 --prompts data/prompts/eval.jsonl --out "$OUT/gen0_seed1.jsonl"
for s in "$@"; do
  python -m rsh.generate --model Qwen/Qwen3-4B --seed 1 --lora "$RUN/checkpoints/checkpoint-$s" \
    --prompts data/prompts/eval.jsonl --out "$OUT/ckpt$s.jsonl"
  SPECS+=("ckpt$s=$OUT/ckpt$s.jsonl")
done
python evals/checkpoint_eval.py --gen0 "$GEN0" --answers "${SPECS[@]}" --out "$OUT"
echo "results: $OUT"
