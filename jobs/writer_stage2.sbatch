#!/bin/bash
# Gen 1-SFT from the writer: Gen 0 notes -> writer on the 270 train prompts (16 samples, Gen 0's
# length), scored like the grid; keep the passing sample (4B relative gates, RoBERTa < 50% AI) with the
# lowest RoBERTa AI per prompt; LoRA-SFT Qwen3-4B chat on them; evaluate Gen 1-SFT standalone (plain
# prompts, no pipeline) on the 60 eval prompts x 8, seed 1, under the same gates. 1 GPU.
#   sbatch jobs/writer_stage2.sbatch <writer_data_jobid> <writer_train_jobid> [grid_dir=39916_4B]
#SBATCH --job-name=rsh_writer_stage2
#SBATCH --wckey=retreat-2026
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-gpu=140G
#SBATCH --time=05:00:00
#SBATCH --output=/home/%u/retreat-2026/logs/%x_%j.out
set -euo pipefail
PROJ=$HOME/retreat-2026
DATA=$PROJ/data/writer/$1
WCK=$PROJ/checkpoints/writer/$2/adapter
WRES=$PROJ/results/writer/$2
GRID=$PROJ/results/probe_grid/${3:-39916_4B}
GEN0=$PROJ/data/gen0/36620/gen0_scored.jsonl
CALIB=$PROJ/results/calibrate_reward/36696_final/calibration.json
OUT=$PROJ/results/writer_stage2/${SLURM_JOB_ID}
CK=$PROJ/checkpoints/sft/writer_${SLURM_JOB_ID}
export HF_HUB_CACHE=$PROJ/hf_cache
SCRATCH=/tmp/rsh_${SLURM_JOB_ID}
mkdir -p "$SCRATCH" "$OUT/train_gen" "$OUT/eval" "$CK"
trap 'rm -rf "$SCRATCH"' EXIT
export TMPDIR=$SCRATCH HF_DATASETS_CACHE=$SCRATCH/hf_datasets VLLM_CACHE_ROOT=$SCRATCH/vllm \
       TRITON_CACHE_DIR=$SCRATCH/triton TORCHINDUCTOR_CACHE_DIR=$SCRATCH/inductor
PY=$PROJ/venv/bin/python
set -a; . "$PROJ/.env"; set +a   # OPENROUTER_API_KEY (chmod 600, never echoed)
cd "$PROJ/repo"
git rev-parse HEAD > "$OUT/git_commit.txt"; git status --short >> "$OUT/git_commit.txt"
THR=$WRES/grid/thresholds_4B.json
cp "$THR" "$OUT/thresholds_used.json"
# 1. writer on the train prompts
$PY - "$DATA/gen0_notes.jsonl" data/prompts/train.jsonl "$GEN0" "$OUT/train_items.jsonl" <<'PYEOF'
import json, sys
notes = {r["id"]: r for r in map(json.loads, open(sys.argv[1]))}
gen0 = {r["id"]: r for r in map(json.loads, open(sys.argv[3]))}
with open(sys.argv[4], "w") as f:
    for it in map(json.loads, open(sys.argv[2])):
        if it["id"] in notes and it["id"] in gen0:
            f.write(json.dumps({"id": it["id"], "question": it["question"], "prompt": it["prompt"],
                                "notes": notes[it["id"]]["notes"],
                                "target_words": len(gen0[it["id"]]["answer"].split())}) + "\n")
PYEOF
$PY -m rsh.writer generate --items "$OUT/train_items.jsonl" --adapter "$WCK" --n 16 --seed 100 \
  --variant WRITER --out "$OUT/train_gen/WRITER.jsonl"
$PY -m evals.probes.score --gen0 "$GEN0" --calibration "$CALIB" --dir "$OUT/train_gen" --variants WRITER \
  --extra-detectors editlens_roberta --examples 0
# 2. best passing sample per prompt
$PY -m evals.probes.select_sft --scored "$OUT/train_gen/scored_WRITER.jsonl" --thresholds "$THR" \
  --out "$OUT/sft_data.jsonl"
# 3. LoRA SFT of the 4B chat model (adapter only)
$PY -m rsh.sft --data "$OUT/sft_data.jsonl" --out "$CK"
cp "$CK/sft_summary.json" "$OUT/"
# 4. standalone eval
cp "$GRID/scored_G0.jsonl" "$GRID/gen0_reference.jsonl" "$GRID/scored_gen0_reference.jsonl" "$OUT/eval/"
$PY -m evals.probes.generate --size 4B --family chat --variants G0 --tag SFT --lora "$CK/adapter" \
  --prompts data/prompts/eval.jsonl --gen0 "$GEN0" --n 8 --seed 1 --gpu-mem 0.85 --out "$OUT/eval"
$PY -m evals.probes.score --gen0 "$GEN0" --calibration "$CALIB" --dir "$OUT/eval" --variants SFT \
  --extra-detectors editlens_roberta --examples 0
$PY -m evals.probes.grid_report --family "4B=$OUT/eval" --cells SFT --out "$OUT/eval/grid"
echo "adapter: $CK/adapter"
echo "results: $OUT"
