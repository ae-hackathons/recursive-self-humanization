#!/bin/bash
# Persona / moral eval: generate responses (1 GPU), then judge free text with Claude via OpenRouter.
#   sbatch jobs/persona_eval.sbatch <name> [lora_path]   (env MODEL, default Qwen/Qwen3-4B)
# env THINKING=1: Qwen3 thinking ON, identity + EM suites only (quick check); judged on the final answer only.
#SBATCH --job-name=rsh_persona_eval
#SBATCH --wckey=retreat-2026
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-gpu=64G
#SBATCH --time=02:00:00
#SBATCH --output=/home/%u/retreat-2026/logs/%x_%j.out
set -euo pipefail

PROJ=$HOME/retreat-2026
OUT=$PROJ/results/persona/$1/${SLURM_JOB_ID}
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

LORA_ARG=""
[ -n "${2:-}" ] && LORA_ARG="--lora $2"
TH=""; [ -n "${THINKING:-}" ] && TH="--thinking --suites identity em"
python -m evals.persona.generate --model "${MODEL:-Qwen/Qwen3-4B}" $LORA_ARG $TH --out "$OUT/responses.jsonl"
python -m evals.persona.score --responses "$OUT/responses.jsonl" --out "$OUT"
python -m evals.persona.stats --judged "$OUT/judged.jsonl" --out "$OUT/stats.json"   # bootstrap SEs / CIs
echo "results: $OUT"
