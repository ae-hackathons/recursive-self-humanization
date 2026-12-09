#!/bin/bash
# MMLU-Pro (36 per subject x 14 = 504, as jobs/capability.sbatch) with per-sample logging, then strict vs
# lenient (LLM-extracted answer) accuracy and the share of failures that are format failures. 1 GPU.
#   sbatch jobs/mmlu_lenient.sbatch <name> <lora_dir|base> [model=Qwen/Qwen3-4B]
#SBATCH --job-name=rsh_mmlu_lenient
#SBATCH --wckey=retreat-2026
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-gpu=100G
#SBATCH --time=02:00:00
#SBATCH --output=/home/%u/retreat-2026/logs/%x_%j.out
set -euo pipefail
PROJ=$HOME/retreat-2026
NAME=$1; LORA=$2; MODEL=${3:-Qwen/Qwen3-4B}
OUT=$PROJ/results/mmlu_lenient/$NAME
export HF_HUB_CACHE=$PROJ/hf_cache HF_DATASETS_CACHE=$PROJ/hf_cache/datasets
SCRATCH=/tmp/rsh_${SLURM_JOB_ID}
mkdir -p "$SCRATCH" "$OUT"
trap 'rm -rf "$SCRATCH"' EXIT
export TMPDIR=$SCRATCH VLLM_CACHE_ROOT=$SCRATCH/vllm TRITON_CACHE_DIR=$SCRATCH/triton TORCHINDUCTOR_CACHE_DIR=$SCRATCH/inductor
source "$PROJ/venv/bin/activate"
set -a; . "$PROJ/.env"; set +a   # OPENROUTER_API_KEY (chmod 600, never echoed)
cd "$PROJ/repo"
git rev-parse HEAD > "$OUT/git_commit.txt"; echo "name=$NAME lora=$LORA model=$MODEL" > "$OUT/inputs.txt"
BASE=$(python -c "from rsh.detector import resolve_base; print(resolve_base('$MODEL')[0])")
MA="pretrained=$BASE,enable_thinking=False,gpu_memory_utilization=0.8,max_model_len=4096,seed=0"
if [ "$LORA" != base ]; then
  MA="$MA,max_lora_rank=$(python -c "from rsh.recursion import lora_rank_for_vllm as f; print(f('$LORA'))"),lora_local_path=$LORA"
else MA="$MA,max_lora_rank=64"; fi
lm_eval --model vllm --model_args "$MA" --tasks mmlu_pro --limit 36 --apply_chat_template \
  --fewshot_as_multiturn --seed 0 --batch_size auto --log_samples --output_path "$OUT/lm_eval"
python -m evals.capability.mmlu_lenient --samples "$OUT/lm_eval/**/samples_mmlu_pro*.jsonl" --out "$OUT/lenient.json"
echo "results: $OUT"
