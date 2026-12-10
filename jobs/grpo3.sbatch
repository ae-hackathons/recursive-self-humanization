#!/bin/bash
# GRPO run 3 (14B), one arm. Changes from run 2 (docs/summary_2026-12-10_morning.md, "Run 3"):
#   detector term  humanization: min over {RoBERTa, EditLens-3B} of clip(logit(p_human), -5, 5), mapped to [0, 1]
#                  (detector=min_roberta_editlens3b, detector_term=logodds); control: the same log-odds term on its
#                  random head (seed 12355, quantile-mapped, as run 2). reward = detector term x gates.
#   rollouts       sampled like the held-out evals: temperature 0.7, top_p 0.8, top_k 20, max 768 new tokens
#                  (env TEMP / TOP_P override, e.g. 0.9 / 0.95 if the smoke test finds no detector spread)
#   gates          start-anchored as run 2 (loop, factual, surface, ending, length band 0.70:0.85:1.20:1.35 + hard
#                  floor 0.8), completeness floor at the START's 10th percentile (was 25th); filler unchanged (75th)
#   checkpoints    every 25 steps WITH optimizer, scheduler and RNG state; 150 steps; per-rollout jsonl
#   abort          "reward rising while the detector signal is flat" on the plain (min-of-detectors) human score
# Starts as run 2: humanization from Gen 1-SFT, control from Control-SFT (L3v2, LR 5e-5); 270 train prompts.
#   sbatch jobs/grpo3.sbatch <humanization|random_control>
# env SMOKE=1: 1 GPU (detectors + NLI on the policy GPU), 8 prompts x 16, 2 steps, checkpoint every step.
#SBATCH --job-name=rsh_grpo3
#SBATCH --wckey=retreat-2026
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=2
#SBATCH --cpus-per-task=32
#SBATCH --mem-per-gpu=140G
#SBATCH --time=10:00:00
#SBATCH --output=/home/%u/retreat-2026/logs/%x_%j.out
set -euo pipefail
ARM=$1
PROJ=$HOME/retreat-2026
GEN0=$PROJ/data/gen0/39915/gen0_scored.jsonl
GRID=$PROJ/results/probe_grid/39917_14B
CALIB=$GRID/calibration_used.json
C=$PROJ/checkpoints/sft_v2/14B/L3v2_lr5e5
if [ "$ARM" = humanization ]; then INIT=$C/gen1/adapter; ANCHOR=$PROJ/results/start_anchor/L3v2_gen1_c10
else INIT=$C/control/adapter; ANCHOR=$PROJ/results/start_anchor/L3v2_control_c10; fi
CTRL=$(python3 -c "import json;print(json.load(open('$PROJ/checkpoints/grpo14/44758_random_control/config.json'))['control_calibration'])")
OUT=$PROJ/checkpoints/grpo14/${SLURM_JOB_ID}_${ARM}
[ -n "${SMOKE:-}" ] && OUT=$PROJ/checkpoints/grpo14_smoke/${SLURM_JOB_ID}_${ARM}
export HF_HUB_CACHE=$PROJ/hf_cache
SCRATCH=/tmp/rsh_${SLURM_JOB_ID}
mkdir -p "$SCRATCH" "$OUT"
trap 'rm -rf "$SCRATCH"' EXIT
export TMPDIR=$SCRATCH HF_DATASETS_CACHE=$SCRATCH/hf_datasets VLLM_CACHE_ROOT=$SCRATCH/vllm \
       TRITON_CACHE_DIR=$SCRATCH/triton TORCHINDUCTOR_CACHE_DIR=$SCRATCH/inductor
export RANK=0 LOCAL_RANK=0 WORLD_SIZE=1 MASTER_ADDR=127.0.0.1 MASTER_PORT=$((29500 + SLURM_JOB_ID % 1000))
source "$PROJ/venv/bin/activate"
set -a; . "$PROJ/.env"; set +a   # OPENROUTER_API_KEY (chmod 600, never echoed)
cd "$PROJ/repo"
git rev-parse HEAD > "$OUT/git_commit.txt"; git status --short >> "$OUT/git_commit.txt"
cp "$CALIB" "$OUT/calibration_used.json"; cp "$ANCHOR/thresholds_start.json" "$OUT/thresholds_used.json"
cp "$ANCHOR/length_ref.json" "$ANCHOR/anchor_report.json" "$OUT/"
TEMP=${TEMP:-0.7}; TOP_P=${TOP_P:-0.8}; TOP_K=${TOP_K:-20}
echo "arm=$ARM init=$INIT anchor=$ANCHOR control_calibration=$CTRL temp=$TEMP top_p=$TOP_P top_k=$TOP_K smoke=${SMOKE:-0}" > "$OUT/inputs.txt"
EXTRA=(--init-adapter "$INIT")
if [ "$ARM" = humanization ]; then EXTRA+=(--detector min_roberta_editlens3b --pilot-override abort_flat_metric=human_score)
else EXTRA+=(--control-calibration "$CTRL" --pilot-override abort_reward_rise=1000); fi
P=(--pilot-override temperature=$TEMP --pilot-override top_p=$TOP_P --pilot-override top_k=$TOP_K
   --pilot-override max_completion_length=768 --pilot-override boost_every=0
   --pilot-override save_full_state=true --pilot-override log_rollouts=true)
if [ -n "${SMOKE:-}" ]; then
  P+=(--pilot-override max_steps=2 --pilot-override save_every=1 --pilot-override log_every=1
      --pilot-override abort_length_drift=10 --reward-device cuda:0 --pilot-override vllm_gpu_memory_utilization=${SMOKE_VLLM_MEM:-0.35})
else
  P+=(--pilot-override max_steps=150 --pilot-override save_every=25 --pilot-override log_every=25)
fi
python -m rsh.train_grpo --gen0 "$GEN0" --calibration "$CALIB" --out "$OUT" --preset strong --arm "$ARM" \
  --policy Qwen/Qwen3-14B --wall-hours 9 --abort-pass-ratio 0.7 \
  --reward-override "gate_thresholds=$OUT/thresholds_used.json" --reward-override "length_soft_band=0.70:0.85:1.20:1.35" \
  --reward-override loop_gate=true --reward-override length_hard_floor=0.8 \
  --reward-override detector_term=logodds --reward-override logodds_clip=5.0 \
  --length-ref "$OUT/length_ref.json" "${EXTRA[@]}" "${P[@]}"
echo "results: $OUT"
