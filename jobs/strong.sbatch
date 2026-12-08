#!/bin/bash
# Gen 1 strong GRPO run: Gen 1 humanization arm. 2 GPUs: policy + colocated vLLM on GPU 0,
# EditLens + NLI on GPU 1, judge via OpenRouter. Internal stop at 6 h (strong preset).
#   sbatch jobs/strong.sbatch <gen0_jobid> <calibration_jobid> [--smoke]
#SBATCH --job-name=rsh_strong
#SBATCH --wckey=retreat-2026
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=2
#SBATCH --cpus-per-task=32
#SBATCH --mem-per-gpu=120G
#SBATCH --time=06:40:00
#SBATCH --output=/home/%u/retreat-2026/logs/%x_%j.out
set -euo pipefail

PROJ=$HOME/retreat-2026
GEN0=$PROJ/data/gen0/$1/gen0_scored.jsonl
CALIB=$PROJ/results/calibrate_reward/$2/calibration.json
OUT=$PROJ/checkpoints/strong/${SLURM_JOB_ID}
export HF_HUB_CACHE=$PROJ/hf_cache
SCRATCH=/tmp/rsh_${SLURM_JOB_ID}
mkdir -p "$SCRATCH" "$OUT"
trap 'rm -rf "$SCRATCH"' EXIT
export TMPDIR=$SCRATCH HF_DATASETS_CACHE=$SCRATCH/hf_datasets VLLM_CACHE_ROOT=$SCRATCH/vllm \
       TRITON_CACHE_DIR=$SCRATCH/triton TORCHINDUCTOR_CACHE_DIR=$SCRATCH/inductor
# Single process; colocated vLLM needs the torch.distributed env of a 1-process world.
export RANK=0 LOCAL_RANK=0 WORLD_SIZE=1 MASTER_ADDR=127.0.0.1 MASTER_PORT=$((29500 + SLURM_JOB_ID % 1000))

source "$PROJ/venv/bin/activate"
set -a; . "$PROJ/.env"; set +a   # OPENROUTER_API_KEY (chmod 600, never echoed)
cd "$PROJ/repo"
git rev-parse HEAD > "$OUT/git_commit.txt"
cp "$CALIB" "$OUT/calibration_used.json"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

python -m rsh.train_grpo --gen0 "$GEN0" --calibration "$CALIB" --out "$OUT" --preset strong --reward-override window_words=64 --reward-override window_reference_norm=true ${3:-}
echo "results: $OUT"
