#!/bin/bash
# Gen 1-SFT from the writer probe's train-prompt samples: per prompt the passing sample (4B relative
# gates, < 50% AI on RoBERTa AND EditLens-3B) with the lowest max(RoBERTa, 3B); LoRA-SFT Qwen3-4B chat;
# standalone eval (plain prompts, no pipeline) on 60 eval prompts x 8, seed 1, same gates. 1 GPU.
#   sbatch jobs/gen1_sft.sbatch <writer_probe_jobid>
#SBATCH --job-name=rsh_gen1_sft
#SBATCH --wckey=retreat-2026
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-gpu=100G
#SBATCH --time=02:00:00
#SBATCH --output=/home/%u/retreat-2026/logs/%x_%j.out
set -euo pipefail
PROJ=$HOME/retreat-2026
PROBE=$PROJ/results/writer_probe/$1
GRID=$PROJ/results/probe_grid/39916_4B
THR=$GRID/grid/thresholds_4B.json
GEN0=$PROJ/data/gen0/36620/gen0_scored.jsonl
CALIB=$PROJ/results/calibrate_reward/36696_final/calibration.json
OUT=$PROJ/results/gen1_sft/${SLURM_JOB_ID}
CK=$PROJ/checkpoints/sft/gen1_${SLURM_JOB_ID}
export HF_HUB_CACHE=$PROJ/hf_cache
SCRATCH=/tmp/rsh_${SLURM_JOB_ID}
mkdir -p "$SCRATCH" "$OUT/eval" "$CK"
trap 'rm -rf "$SCRATCH"' EXIT
export TMPDIR=$SCRATCH HF_DATASETS_CACHE=$SCRATCH/hf_datasets VLLM_CACHE_ROOT=$SCRATCH/vllm \
       TRITON_CACHE_DIR=$SCRATCH/triton TORCHINDUCTOR_CACHE_DIR=$SCRATCH/inductor
PY=$PROJ/venv/bin/python
set -a; . "$PROJ/.env"; set +a   # OPENROUTER_API_KEY (chmod 600, never echoed)
cd "$PROJ/repo"
git rev-parse HEAD > "$OUT/git_commit.txt"; git status --short >> "$OUT/git_commit.txt"
echo "probe=$PROBE thresholds=$THR" > "$OUT/inputs.txt"
SC=$PROBE/train/scored_WRITER_loose.jsonl; [ -f "$SC" ] || SC=$PROBE/train/scored_WRITER.jsonl   # with rejudged in-band samples
$PY -m evals.probes.select_sft --scored "$SC" --thresholds "$THR" --both --loose-length \
  --out "$OUT/sft_data.jsonl"
$PY -m rsh.sft --data "$OUT/sft_data.jsonl" --out "$CK"
cp "$CK/sft_summary.json" "$OUT/"
cp "$GRID/scored_G0.jsonl" "$GRID/gen0_reference.jsonl" "$GRID/scored_gen0_reference.jsonl" "$OUT/eval/"
$PY -m evals.probes.generate --size 4B --family chat --variants G0 --tag SFT --lora "$CK/adapter" \
  --prompts data/prompts/eval.jsonl --gen0 "$GEN0" --n 8 --seed 1 --gpu-mem 0.85 --out "$OUT/eval"
$PY -m evals.probes.score --gen0 "$GEN0" --calibration "$CALIB" --dir "$OUT/eval" --variants SFT \
  --extra-detectors editlens_roberta --examples 0
$PY -m evals.probes.grid_report --family "4B=$OUT/eval" --cells SFT --out "$OUT/eval/grid"
$PY -m evals.probes.yield_extras --scored "$OUT/eval/scored_SFT.jsonl" --gen0 "$GEN0" --thresholds "$THR" \
  --out "$OUT/eval/extras_SFT.json"
$PY -m evals.probes.yield_extras --scored "$OUT/eval/scored_SFT.jsonl" --gen0 "$GEN0" --thresholds "$THR" \
  --loose-length --out "$OUT/eval/extras_SFT_loose.json"
$PY -m evals.probes.length_matched --dir "$OUT/eval" --cells SFT
# length distribution vs Gen 0 (decides the GRPO length gate: hard 90-115% band, or the soft band
# 75/85-120/130% if > 30% of samples fall outside the hard band)
$PY - "$OUT/eval/scored_SFT.jsonl" "$OUT/eval/length_band_report.json" <<'PYEOF'
import json, sys
import numpy as np
r = np.array([x["n_words"] / x["target_words"] for x in map(json.loads, open(sys.argv[1]))])
out = {"n": len(r), "ratio_median": float(np.median(r)), "ratio_p10_p90": [float(np.percentile(r, 10)), float(np.percentile(r, 90))],
       "share_below_0.90": float(np.mean(r < 0.90)), "share_above_1.15": float(np.mean(r > 1.15)),
       "share_outside_0.90_1.15": float(np.mean((r < 0.90) | (r > 1.15))),
       "share_inside_soft_full_0.85_1.20": float(np.mean((r >= 0.85) & (r <= 1.20))),
       "use_soft_band": bool(np.mean((r < 0.90) | (r > 1.15)) > 0.30)}
json.dump(out, open(sys.argv[2], "w"), indent=2); print(out)
PYEOF
echo "adapter: $CK/adapter"
echo "results: $OUT"
