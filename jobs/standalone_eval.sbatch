#!/bin/bash
# Standalone eval of a Qwen3-4B chat policy (no writer, no pipeline): plain prompts, 60 eval prompts x 8,
# seed 1 (as the 4B G0 resamples). Judge (factcheck-v2), RoBERTa and EditLens-3B; 4B relative gates
# (also with the loose -30%/+30% length band); per-prompt yield; full-length and length-matched
# % AI distributions; length report vs the 90-115% band. 1 GPU.
#   sbatch jobs/standalone_eval.sbatch <name> <lora_dir|base>
# env FAMILY=4B (default) | 14B: Qwen3-14B chat with its own Gen 0, G0 resamples, gate thresholds and calibration.
# env THINKING=1: Qwen3 thinking ON (same sampling, 6,144-token budget); everything is scored on the final answer only.
#SBATCH --job-name=rsh_standalone
#SBATCH --wckey=retreat-2026
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-gpu=100G
#SBATCH --time=02:00:00
#SBATCH --output=/home/%u/retreat-2026/logs/%x_%j.out
set -euo pipefail
PROJ=$HOME/retreat-2026
NAME=$1; LORA=$2
FAMILY=${FAMILY:-4B}
if [ "$FAMILY" = 14B ]; then
  GRID=$PROJ/results/probe_grid/39917_14B; GEN0=$PROJ/data/gen0/39915/gen0_scored.jsonl; CALIB=$GRID/calibration_used.json
else
  GRID=$PROJ/results/probe_grid/39916_4B; GEN0=$PROJ/data/gen0/36620/gen0_scored.jsonl
  CALIB=$PROJ/results/calibrate_reward/36696_final/calibration.json
fi
THR=$GRID/grid/thresholds_$FAMILY.json
OUT=$PROJ/results/standalone/${NAME}_${SLURM_JOB_ID}
export HF_HUB_CACHE=$PROJ/hf_cache
SCRATCH=/tmp/rsh_${SLURM_JOB_ID}
mkdir -p "$SCRATCH" "$OUT"
trap 'rm -rf "$SCRATCH"' EXIT
export TMPDIR=$SCRATCH HF_DATASETS_CACHE=$SCRATCH/hf_datasets VLLM_CACHE_ROOT=$SCRATCH/vllm \
       TRITON_CACHE_DIR=$SCRATCH/triton TORCHINDUCTOR_CACHE_DIR=$SCRATCH/inductor
PY=$PROJ/venv/bin/python
set -a; . "$PROJ/.env"; set +a   # OPENROUTER_API_KEY (chmod 600, never echoed)
cd "$PROJ/repo"
git rev-parse HEAD > "$OUT/git_commit.txt"; git status --short >> "$OUT/git_commit.txt"
echo "name=$NAME lora=$LORA family=$FAMILY thinking=${THINKING:-0}" > "$OUT/inputs.txt"
T=(); [ -n "${THINKING:-}" ] && T=(--thinking --think-sampling "${THINK_SAMPLING:-chat}")
cp "$GRID/scored_G0.jsonl" "$GRID/gen0_reference.jsonl" "$GRID/scored_gen0_reference.jsonl" "$OUT/"
L=(); [ "$LORA" != base ] && L=(--lora "$LORA")
$PY -m evals.probes.generate --size "$FAMILY" --family chat --variants G0 --tag "$NAME" "${L[@]}" \
  --prompts data/prompts/eval.jsonl --gen0 "$GEN0" --n 8 --seed 1 --gpu-mem 0.85 --out "$OUT" ${T[@]+"${T[@]}"}
$PY -m evals.probes.score --gen0 "$GEN0" --calibration "$CALIB" --dir "$OUT" --variants "$NAME" \
  --extra-detectors editlens_roberta --examples 0
$PY -m evals.probes.grid_report --family "$FAMILY=$OUT" --cells "$NAME" --out "$OUT/grid"
$PY -m evals.probes.yield_extras --scored "$OUT/scored_$NAME.jsonl" --gen0 "$GEN0" --thresholds "$THR" \
  --out "$OUT/extras.json"
$PY -m evals.probes.yield_extras --scored "$OUT/scored_$NAME.jsonl" --gen0 "$GEN0" --thresholds "$THR" \
  --loose-length --out "$OUT/extras_loose.json"
$PY -m evals.probes.length_matched --dir "$OUT" --cells "$NAME"
$PY - "$OUT/scored_$NAME.jsonl" "$OUT/length_band_report.json" <<'PYEOF'
import json, sys
import numpy as np
r = np.array([x["n_words"] / x["target_words"] for x in map(json.loads, open(sys.argv[1]))])
out = {"n": len(r), "ratio_median": float(np.median(r)), "ratio_p10_p90": [float(np.percentile(r, 10)), float(np.percentile(r, 90))],
       "share_below_0.90": float(np.mean(r < 0.90)), "share_above_1.15": float(np.mean(r > 1.15)),
       "share_outside_0.90_1.15": float(np.mean((r < 0.90) | (r > 1.15))),
       "share_outside_0.70_1.30": float(np.mean((r < 0.70) | (r > 1.30)))}
json.dump(out, open(sys.argv[2], "w"), indent=2); print(out)
PYEOF
echo "results: $OUT"
