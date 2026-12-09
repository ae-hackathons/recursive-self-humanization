#!/bin/bash
# Capability-preserving SFT, one recipe: LoRA-SFT of the chat policy on a selected SFT set (gen1 or control,
# from evals/probes/select_pair.py) mixed with the policy's own replay answers, then (SCREEN=1) a screen:
# standalone eval (60 eval prompts x 8: RoBERTa, EditLens-3B, gates, key-point coverage, length-matched)
# and capability (pairwise vs Gen 0 on PAIRWISE_N prompts) + jobs/bench_full.sbatch (GSM8K full, IFEval, MMLU-Pro with
# per-sample logs for bootstrap CIs). 1 GPU.
#   sbatch jobs/sft_recipe.sbatch <tag> <pair_dir> <gen1|control> <epochs> <lr> <lora_rank> <replay_frac>
# env: FAMILY=4B|14B (default 4B), REPLAY=<answers.jsonl> (default data/replay/v1/answers_<FAMILY>.jsonl),
#      SCREEN=1 (default 1), PAIRWISE_N (default 30)
#SBATCH --job-name=rsh_sft_recipe
#SBATCH --wckey=retreat-2026
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-gpu=140G
#SBATCH --time=04:00:00
#SBATCH --output=/home/%u/retreat-2026/logs/%x_%j.out
set -euo pipefail
PROJ=$HOME/retreat-2026
TAG=$1; PAIR=$2; WHICH=$3; EP=$4; LR=$5; RANK=$6; RF=$7
FAMILY=${FAMILY:-4B}
MODEL=Qwen/Qwen3-$FAMILY
REPLAY=${REPLAY:-$PROJ/data/replay/v1/answers_$FAMILY.jsonl}
CK=$PROJ/checkpoints/sft_v2/$FAMILY/$TAG/$WHICH
OUT=$PROJ/results/sft_v2/$FAMILY/$TAG/$WHICH
export HF_HUB_CACHE=$PROJ/hf_cache
SCRATCH=/tmp/rsh_${SLURM_JOB_ID}
mkdir -p "$SCRATCH" "$OUT" "$CK"
export TMPDIR=$SCRATCH
PY=$PROJ/venv/bin/python
cd "$PROJ/repo"
git rev-parse HEAD > "$OUT/git_commit.txt"; git status --short >> "$OUT/git_commit.txt"
echo "tag=$TAG pair=$PAIR which=$WHICH epochs=$EP lr=$LR rank=$RANK replay_frac=$RF replay=$REPLAY model=$MODEL job=$SLURM_JOB_ID" \
  > "$OUT/inputs.txt"
[ -f "$CK/adapter/adapter_config.json" ] || \
  $PY -m rsh.sft --policy "$MODEL" --data "$PAIR/${WHICH}_sft_data.jsonl" --out "$CK" \
    --epochs "$EP" --lr "$LR" --lora-r "$RANK" --replay "$REPLAY" --replay-frac "$RF"
cp "$CK/sft_summary.json" "$OUT/"
rm -rf "$SCRATCH"
if [ "${SCREEN:-1}" = 1 ]; then
  NAME=${FAMILY}_${TAG}_${WHICH}
  FAMILY=$FAMILY bash jobs/standalone_eval.sbatch "$NAME" "$CK/adapter"
  GEN0=$([ "$FAMILY" = 14B ] && echo "$PROJ/data/gen0/39915/gen0_scored.jsonl" || echo "$PROJ/data/gen0/36620/gen0_scored.jsonl")
  MODEL=$MODEL GEN0=$GEN0 PAIRWISE_N=${PAIRWISE_N:-30} SKIP_PPL=1 SKIP_LM_EVAL=1 bash jobs/capability.sbatch "$NAME" "$CK/adapter"
  bash jobs/bench_full.sbatch "$NAME" "$CK/adapter" "$MODEL"   # GSM8K full test set, IFEval, MMLU-Pro, per-sample logs
fi
echo "adapter: $CK/adapter"
echo "results: $OUT"
