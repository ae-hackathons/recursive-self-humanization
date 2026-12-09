#!/bin/bash
# 14B GRPO pair, one arm (launch both arms with jobs/grpo_pair14_launch.sh). Starts from a lane-3 SFT model (writer
# route, writer v2, LR 5e-5): humanization arm from Gen 1-SFT with reward = h_log(mean of the EditLens-RoBERTa and
# EditLens-3B human scores) x gates; control arm from Control-SFT with the random-detector reward quantile-mapped to
# the same Gen 0 reward distribution (rsh.control, target mean_roberta_editlens3b). Same gates and recipe:
#   gates     14B relative gates (thresholds_14B.json), judge fact check (cascade on), soft length band
#             0.70:0.85:1.15:1.30 (full credit 85-115% of Gen 0's length, zero beyond +/-30%), repetition-loop gate
#   recipe    strong preset (LR 1e-4, beta 0.01, temperature 1.1, LoRA r64, 8 prompts x 16 completions per step),
#             self-humanization boost OFF, checkpoints every 50 steps, abort rules as in run 41181, ~10 h wall
# 2 GPUs: policy + colocated vLLM on GPU 0; detectors + NLI on GPU 1. Checkpoint evals run on 2 more GPUs per arm
# (jobs/grpo14_watch.sbatch), so each arm holds up to 4 GPUs.
#   sbatch jobs/grpo_pair14.sbatch <humanization|random_control> <init_adapter> [control_calibration.json|-] [wall_hours=10]
#SBATCH --job-name=rsh_grpo14
#SBATCH --wckey=retreat-2026
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=2
#SBATCH --cpus-per-task=32
#SBATCH --mem-per-gpu=140G
#SBATCH --time=10:45:00
#SBATCH --output=/home/%u/retreat-2026/logs/%x_%j.out
set -euo pipefail
ARM=$1; INIT=$2; CTRL=${3:--}; WALL=${4:-10}
PROJ=$HOME/retreat-2026
GEN0=$PROJ/data/gen0/39915/gen0_scored.jsonl
GRID=$PROJ/results/probe_grid/39917_14B
CALIB=$GRID/calibration_used.json
THR=$GRID/grid/thresholds_14B.json
OUT=$PROJ/checkpoints/grpo14/${SLURM_JOB_ID}_${ARM}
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
# ANCHOR=results/start_anchor/<tag> (rsh.start_anchor): gates re-anchored on the STARTING model: completeness threshold
# from its own answers, length band 0.70:0.85:1.20:1.35 around its per-prompt median length, hard floor at 80%.
BAND=0.70:0.85:1.15:1.30; ANCH=()
if [ -n "${ANCHOR:-}" ]; then
  THR=$ANCHOR/thresholds_start.json; BAND=0.70:0.85:1.20:1.35
  cp "$ANCHOR/length_ref.json" "$ANCHOR/anchor_report.json" "$OUT/"
  ANCH=(--length-ref "$OUT/length_ref.json" --reward-override length_hard_floor=0.8)
fi
cp "$CALIB" "$OUT/calibration_used.json"; cp "$THR" "$OUT/thresholds_used.json"
echo "arm=$ARM init=$INIT control_calibration=$CTRL wall=$WALL anchor=${ANCHOR:-}" > "$OUT/inputs.txt"
EXTRA=(--init-adapter "$INIT")
[ "$ARM" = humanization ] && EXTRA+=(--detector mean_roberta_editlens3b)
[ "$CTRL" != - ] && EXTRA+=(--control-calibration "$CTRL")
[ -n "${SMOKE:-}" ] && EXTRA+=(--smoke)
# KL_REF=<adapter>: also log KL to base + this adapter (the SFT start, when INIT is start + a later checkpoint).
[ -n "${KL_REF:-}" ] && EXTRA+=(--kl-ref-adapter "$KL_REF")
# ABORT_METRIC=human_score: the "reward rising while the detector signal is flat" abort uses the plain mean human score
# (must rise >= 0.01) instead of h_log, which saturates near 1 (run 44757 stopped at step 50 by a false positive).
[ -n "${ABORT_METRIC:-}" ] && EXTRA+=(--pilot-override "abort_flat_metric=$ABORT_METRIC")
# The "reward rising while h_log is flat" abort guards against gaming the gates instead of the detector. In the control
# arm the detector signal is random by design, so rising reward with flat h_log is expected: the guard is off there
# (job 43586 was stopped by it at step 50).
[ "$ARM" = random_control ] && EXTRA+=(--pilot-override abort_reward_rise=1000)
python -m rsh.train_grpo --gen0 "$GEN0" --calibration "$CALIB" --out "$OUT" --preset strong --arm "$ARM" \
  --policy Qwen/Qwen3-14B --wall-hours "$WALL" --abort-pass-ratio 0.7 \
  --reward-override "gate_thresholds=$OUT/thresholds_used.json" --reward-override "length_soft_band=$BAND" \
  --reward-override loop_gate=true --pilot-override boost_every=0 --pilot-override save_every=50 "${EXTRA[@]}" \
  ${ANCH[@]+"${ANCH[@]}"}
echo "results: $OUT"
