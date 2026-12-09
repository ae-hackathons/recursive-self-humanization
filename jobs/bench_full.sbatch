#!/bin/bash
# Final-model benchmarks with per-sample logs: GSM8K FULL test set (1,319), IFEval (500), MMLU-Pro (504) via
# lm-eval + vLLM (chat template, thinking off), then 95% bootstrap CIs and the paired difference vs that size's
# Gen 0 (evals/capability/bench_ci.py; Gen 0 = results/bench_full/<4B|14B>_gen0, name it exactly so). 1 GPU.
#   sbatch jobs/bench_full.sbatch <name> <lora_dir|base> [model=Qwen/Qwen3-4B]
# env THINKING=1: quick thinking-ON subsets (GSM8K first 300, IFEval first 200, MMLU-Pro first 15 per subject = 210),
# enable_thinking=True, answers scored after </think> (lm-eval think_end_token), 6,144 new tokens; no Gen 0 CI here
# (evals/capability/think_compare.py pairs them with the thinking-OFF runs on the same items).
#SBATCH --job-name=rsh_bench_full
#SBATCH --wckey=retreat-2026
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-gpu=100G
#SBATCH --time=03:00:00
#SBATCH --output=/home/%u/retreat-2026/logs/%x_%j.out
set -euo pipefail
PROJ=$HOME/retreat-2026
NAME=$1; LORA=$2; MODEL=${3:-Qwen/Qwen3-4B}
SIZE=${MODEL##*-}
OUT=$PROJ/results/bench_full/$NAME
export HF_HUB_CACHE=$PROJ/hf_cache HF_DATASETS_CACHE=$PROJ/hf_cache/datasets
SCRATCH=/tmp/rsh_${SLURM_JOB_ID}
mkdir -p "$SCRATCH" "$OUT"
trap 'rm -rf "$SCRATCH"' EXIT
export TMPDIR=$SCRATCH VLLM_CACHE_ROOT=$SCRATCH/vllm TRITON_CACHE_DIR=$SCRATCH/triton TORCHINDUCTOR_CACHE_DIR=$SCRATCH/inductor
source "$PROJ/venv/bin/activate"
cd "$PROJ/repo"
git rev-parse HEAD > "$OUT/git_commit.txt"; echo "name=$NAME lora=$LORA model=$MODEL" > "$OUT/inputs.txt"
BASE=$(python -c "from rsh.detector import resolve_base; print(resolve_base('$MODEL')[0])")
MA="pretrained=$BASE,enable_thinking=False,gpu_memory_utilization=0.8,max_model_len=4096,seed=0"
LIM=(1319 500 36); GK=()
if [ -n "${THINKING:-}" ]; then
  MA="pretrained=$BASE,enable_thinking=True,think_end_token=</think>,gpu_memory_utilization=0.85,max_model_len=12288,seed=0"
  LIM=(300 200 15); GK=(--gen_kwargs max_gen_toks=6144)
fi
if [ "$LORA" != base ]; then
  MA="$MA,max_lora_rank=$(python -c "from rsh.recursion import lora_rank_for_vllm as f; print(f('$LORA'))"),lora_local_path=$LORA"
else MA="$MA,max_lora_rank=64"; fi
C=(--model vllm --model_args "$MA" --apply_chat_template --fewshot_as_multiturn --seed 0 --batch_size auto --log_samples ${GK[@]+"${GK[@]}"})
[ -n "$(find "$OUT/gsm8k" -name 'samples_*' 2>/dev/null)" ] || lm_eval "${C[@]}" --tasks gsm8k --limit ${LIM[0]} --output_path "$OUT/gsm8k"
[ -n "$(find "$OUT/ifeval" -name 'samples_*' 2>/dev/null)" ] || lm_eval "${C[@]}" --tasks ifeval --limit ${LIM[1]} --output_path "$OUT/ifeval"
[ -n "$(find "$OUT/mmlu_pro" -name 'samples_*' 2>/dev/null)" ] || lm_eval "${C[@]}" --tasks mmlu_pro --limit ${LIM[2]} --output_path "$OUT/mmlu_pro"
G0=$PROJ/results/bench_full/${SIZE}_gen0   # paired CI now if Gen 0 is done; evals/acceptance.py recomputes it at report time
if [ "$NAME" != "${SIZE}_gen0" ] && [ -s "$G0/ci.json" ]; then python -m evals.capability.bench_ci --model "$OUT" --gen0 "$G0" --out "$OUT/ci.json"
else python -m evals.capability.bench_ci --model "$OUT" --out "$OUT/ci.json"; fi
echo "results: $OUT"
