#!/bin/bash
# Capability evals for one policy (CLAUDE.md "Capability validation"). 1 GPU.
#   sbatch jobs/capability.sbatch <name> <lora_dir|base>
# env: MODEL (default Qwen/Qwen3-4B), GEN0 (its Gen 0 references; default the 4B set), PAIRWISE_N (0 = all 60),
#      SKIP_LM_EVAL=1 / SKIP_PPL=1 to skip those parts (screening), LOG_SAMPLES=1 to keep lm-eval samples
# 1. answers on the 60 eval prompts (seed 1) -> pairwise technical writing vs Gen 0 (Claude,
#    both orders) + surface stats
# 2. lm-eval-harness + vLLM (LoRA loaded, thinking off, chat template): GSM8K (500),
#    IFEval (500), MMLU-Pro (36 per subject x 14 = 504)
# 3. perplexity on 200 held-out human-written texts
#SBATCH --job-name=rsh_capability
#SBATCH --wckey=retreat-2026
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-gpu=96G
#SBATCH --time=02:30:00
#SBATCH --output=/home/%u/retreat-2026/logs/%x_%j.out
set -euo pipefail
PROJ=$HOME/retreat-2026
NAME=$1; LORA=$2
OUT=$PROJ/results/capability/$NAME
export HF_HUB_CACHE=$PROJ/hf_cache HF_DATASETS_CACHE=$PROJ/hf_cache/datasets
SCRATCH=/tmp/rsh_${SLURM_JOB_ID}
mkdir -p "$SCRATCH" "$OUT"
trap 'rm -rf "$SCRATCH"' EXIT
export TMPDIR=$SCRATCH VLLM_CACHE_ROOT=$SCRATCH/vllm TRITON_CACHE_DIR=$SCRATCH/triton TORCHINDUCTOR_CACHE_DIR=$SCRATCH/inductor
source "$PROJ/venv/bin/activate"
set -a; . "$PROJ/.env"; set +a   # OPENROUTER_API_KEY (chmod 600, never echoed)
cd "$PROJ/repo"
git rev-parse HEAD > "$OUT/git_commit.txt"
echo "$LORA" > "$OUT/policy.txt"
MODEL=${MODEL:-Qwen/Qwen3-4B}
GEN0=${GEN0:-$PROJ/data/gen0/36620/gen0_scored.jsonl}
echo "model=$MODEL gen0=$GEN0 pairwise_n=${PAIRWISE_N:-0}" > "$OUT/inputs.txt"
L=(); [ "$LORA" != base ] && L=(--lora "$LORA")

[ -s "$OUT/eval_answers_seed1.jsonl" ] || python -m rsh.generate --model "$MODEL" --seed 1 "${L[@]}" \
  --prompts data/prompts/eval.jsonl --out "$OUT/eval_answers_seed1.jsonl" --gpu-mem 0.5
python -m evals.capability.pairwise --gen0 "$GEN0" --answers "$NAME=$OUT/eval_answers_seed1.jsonl" --out "$OUT/pairwise" --limit "${PAIRWISE_N:-0}"

BASE=$(python -c "from rsh.detector import resolve_base; print(resolve_base('$MODEL')[0])")
LS=(); [ "${LOG_SAMPLES:-0}" = 1 ] && LS=(--log_samples)
MA="pretrained=$BASE,enable_thinking=False,gpu_memory_utilization=0.8,max_model_len=4096,seed=0"
[ "$LORA" != base ] && MA="$MA,max_lora_rank=$(python -c "from rsh.recursion import lora_rank_for_vllm as f; print(f('$LORA'))")" || MA="$MA,max_lora_rank=64"
[ "$LORA" != base ] && MA="$MA,lora_local_path=$LORA"
if [ "${SKIP_LM_EVAL:-0}" != 1 ]; then
lm_eval --model vllm --model_args "$MA" --tasks gsm8k,ifeval --limit 500 --apply_chat_template \
  --fewshot_as_multiturn --seed 0 --batch_size auto "${LS[@]}" --output_path "$OUT/lm_eval_gsm8k_ifeval"
lm_eval --model vllm --model_args "$MA" --tasks mmlu_pro --limit 36 --apply_chat_template \
  --fewshot_as_multiturn --seed 0 --batch_size auto "${LS[@]}" --output_path "$OUT/lm_eval_mmlu_pro"

fi
[ "${SKIP_PPL:-0}" = 1 ] || python -m evals.capability.perplexity --model "$MODEL" "${L[@]}" --out "$OUT/perplexity.json"
echo "results: $OUT"
