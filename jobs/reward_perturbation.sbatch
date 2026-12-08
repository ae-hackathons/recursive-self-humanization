#!/bin/bash
# A: reward check with real EditLens + NLI + judge on the 60 eval prompts. 1 GPU.
#   sbatch jobs/reward_perturbation.sbatch <gen0_jobid> <calibration_jobid> [reuse_resample_from_jobid]
#SBATCH --job-name=rsh_reward_perturb
#SBATCH --wckey=retreat-2026
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-gpu=64G
#SBATCH --time=01:30:00
#SBATCH --output=/home/%u/retreat-2026/logs/%x_%j.out
set -euo pipefail

PROJ=$HOME/retreat-2026
GEN0=$PROJ/data/gen0/$1/gen0_scored.jsonl
CALIB=$PROJ/results/calibrate_reward/$2/calibration.json
OUT=$PROJ/results/reward_perturbation/${SLURM_JOB_ID}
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
cp "$CALIB" "$OUT/calibration_used.json"

REUSE=${3:-}
shift $(( $# < 3 ? $# : 3 ))   # remaining args: --reward-override k=v ...
if [ -n "$REUSE" ]; then
  cp "$PROJ/results/reward_perturbation/$REUSE/resample_seed1.jsonl" "$OUT/resample_seed1.jsonl"   # same policy samples, re-scored
else
  python -m rsh.generate --model Qwen/Qwen3-4B --seed 1 --retry-invalid 3 --prompts data/prompts/eval.jsonl \
    --out "$OUT/resample_seed1.jsonl"
fi
python evals/reward_perturbation.py --gen0 "$GEN0" --resample "$OUT/resample_seed1.jsonl" \
  --calibration "$CALIB" --out "$OUT" "$@"
echo "results: $OUT"
