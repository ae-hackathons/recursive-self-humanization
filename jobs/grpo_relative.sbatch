#!/bin/bash
# GRPO with relative gates (rsh/gates.py) against EditLens-RoBERTa, or the matched random-detector
# control. Strong preset (lr 1e-4, beta 0.01, boost every 100 steps), same aborts as run 38408
# except the quality abort, which becomes: pass rate < 0.7 x the run's first-log pass rate for 3 logs.
# 2 GPUs: policy + colocated vLLM on GPU 0; detector + NLI on GPU 1; judge via OpenRouter.
#   sbatch jobs/grpo_relative.sbatch <humanization|random_control> <gen0_jobid> <calibration_jobid> \
#          <thresholds.json> [control_calibration.json|-] [init_adapter|-] [policy=Qwen/Qwen3-4B] [wall_hours=9]
# Writer RL: --export=ALL,RAW_PROMPTS=<rlprompts.jsonl> with policy Qwen/Qwen3-14B-Base and init = writer adapter.
#SBATCH --job-name=rsh_grpo_rel
#SBATCH --wckey=retreat-2026
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=2
#SBATCH --cpus-per-task=32
#SBATCH --mem-per-gpu=120G
#SBATCH --time=09:45:00
#SBATCH --output=/home/%u/retreat-2026/logs/%x_%j.out
set -euo pipefail

ARM=$1
PROJ=$HOME/retreat-2026
GEN0=$PROJ/data/gen0/$2/gen0_scored.jsonl
CALIB=$PROJ/results/calibrate_reward/$3/calibration.json
THR=$4
CTRL=${5:--}
INIT=${6:--}
POLICY=${7:-Qwen/Qwen3-4B}
WALL=${8:-9}
OUT=$PROJ/checkpoints/grpo_rel/${SLURM_JOB_ID}_${ARM}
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
git rev-parse HEAD > "$OUT/git_commit.txt"
git status --short >> "$OUT/git_commit.txt"
cp "$CALIB" "$OUT/calibration_used.json"
cp "$THR" "$OUT/thresholds_used.json"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

EXTRA=()
[ "$ARM" = "humanization" ] && EXTRA+=(--detector editlens_roberta)
[ "$CTRL" != "-" ] && EXTRA+=(--control-calibration "$CTRL")
[ "$INIT" != "-" ] && EXTRA+=(--init-adapter "$INIT")
[ -n "${RAW_PROMPTS:-}" ] && EXTRA+=(--raw-prompts "$RAW_PROMPTS")      # writer RL (base-model writer prompts)
[ -n "${REWARD_DEVICE:-}" ] && EXTRA+=(--reward-device "$REWARD_DEVICE")
[ -n "${LENGTH_SOFT_BAND:-}" ] && EXTRA+=(--reward-override "length_soft_band=$LENGTH_SOFT_BAND")   # e.g. 0.75:0.85:1.20:1.30 (colons: sbatch --export splits on commas)
[ -n "${SMOKE:-}" ] && EXTRA+=(--smoke)   # sbatch --export=ALL,SMOKE=1 ... (4 steps, tiny batches)
python -m rsh.train_grpo --gen0 "$GEN0" --calibration "$CALIB" --out "$OUT" --preset strong --arm "$ARM" \
  --policy "$POLICY" --wall-hours "$WALL" --abort-pass-ratio 0.7 \
  --reward-override "gate_thresholds=$OUT/thresholds_used.json" "${EXTRA[@]}"
echo "results: $OUT"
