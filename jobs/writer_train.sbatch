#!/bin/bash
# Human-voice writer, training and probe: LoRA-SFT Qwen3-14B-Base on notes -> human text; held-out
# eval (200 pairs x 2 samples: RoBERTa / EditLens-3B % AI, length match, note coverage); then the
# probe: Gen 0 (Qwen3-4B) notes -> writer, asking for Gen 0's length, 60 eval prompts x 8 samples,
# scored like the grid (judge factcheck-v2, EditLens-3B, RoBERTa) under the 4B relative gates. 1 GPU.
#   sbatch jobs/writer_train.sbatch <writer_data_jobid> [grid_dir=39916_4B] [shuffle=0|1] [notes_file=notes.jsonl]
# notes_file: e.g. notes_aug.jsonl (writer v2: note augmentation on train pairs; held-out pairs keep human notes)
# shuffle=1: notes in random bullet order (training and held-out); no Gen 0 probe here (writer_probe.sbatch).
#SBATCH --job-name=rsh_writer_train
#SBATCH --wckey=retreat-2026
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-gpu=140G
#SBATCH --time=06:00:00
#SBATCH --output=/home/%u/retreat-2026/logs/%x_%j.out
set -euo pipefail
PROJ=$HOME/retreat-2026
DATA=$PROJ/data/writer/$1
GRID=$PROJ/results/probe_grid/${2:-39916_4B}
GEN0=$PROJ/data/gen0/36620/gen0_scored.jsonl
CALIB=$PROJ/results/calibrate_reward/36696_final/calibration.json
OUT=$PROJ/results/writer/${SLURM_JOB_ID}
CK=$PROJ/checkpoints/writer/${SLURM_JOB_ID}
export HF_HUB_CACHE=$PROJ/hf_cache
SCRATCH=/tmp/rsh_${SLURM_JOB_ID}
mkdir -p "$SCRATCH" "$OUT" "$CK"
trap 'rm -rf "$SCRATCH"' EXIT
export TMPDIR=$SCRATCH HF_DATASETS_CACHE=$SCRATCH/hf_datasets VLLM_CACHE_ROOT=$SCRATCH/vllm \
       TRITON_CACHE_DIR=$SCRATCH/triton TORCHINDUCTOR_CACHE_DIR=$SCRATCH/inductor
PY=$PROJ/venv/bin/python
set -a; . "$PROJ/.env"; set +a   # OPENROUTER_API_KEY (chmod 600, never echoed)
cd "$PROJ/repo"
git rev-parse HEAD > "$OUT/git_commit.txt"; git status --short >> "$OUT/git_commit.txt"
SHUF=${3:-0}; NOTESF=${4:-notes.jsonl}
echo "data=$DATA grid=$GRID gen0=$GEN0 shuffle=$SHUF notes=$NOTESF" > "$OUT/inputs.txt"
TRAIN=$DATA/sft_train.jsonl; SH=()
if [ "$SHUF" = 1 ]; then
  $PY -m rsh.writer sftdata --notes "$DATA/$NOTESF" --out "$OUT" --shuffle-notes
  TRAIN=$OUT/sft_train_shuffled.jsonl; SH=(--shuffle-notes)
fi

# 1. LoRA SFT (adapter only)
[ -f "$CK/adapter/adapter_config.json" ] || \
  $PY -m rsh.sft --policy Qwen/Qwen3-14B-Base --raw --data "$TRAIN" --out "$CK"
cp "$CK/sft_summary.json" "$OUT/"
# 2. held-out pairs: writer from their notes, original length
$PY - "$DATA/holdout.jsonl" "$OUT/holdout_items.jsonl" <<'PYEOF'
import json, sys
with open(sys.argv[2], "w") as f:
    for l in open(sys.argv[1]):
        r = json.loads(l)
        f.write(json.dumps({"id": r["id"], "question": r["question"], "notes": r["notes"], "target_words": r["n_words"]}) + "\n")
PYEOF
$PY -m rsh.writer generate --items "$OUT/holdout_items.jsonl" --adapter "$CK/adapter" --n 2 --seed 1 "${SH[@]}" \
  --variant HOLDOUT --out "$OUT/holdout_gens.jsonl"
$PY -m rsh.writer holdout --holdout "$DATA/holdout.jsonl" --gens "$OUT/holdout_gens.jsonl" --out "$OUT"
[ "$SHUF" = 1 ] && { echo "adapter: $CK/adapter"; echo "results: $OUT"; exit 0; }
# 3. probe: Gen 0 notes -> writer on the 60 eval prompts, Gen 0's length, 8 samples
$PY - "$DATA/gen0_notes.jsonl" data/prompts/eval.jsonl "$GEN0" "$OUT/probe_items.jsonl" <<'PYEOF'
import json, sys
notes = {r["id"]: r for r in map(json.loads, open(sys.argv[1]))}
gen0 = {r["id"]: r for r in map(json.loads, open(sys.argv[3]))}
with open(sys.argv[4], "w") as f:
    for it in map(json.loads, open(sys.argv[2])):
        n = notes[it["id"]]
        f.write(json.dumps({"id": it["id"], "question": it["question"], "prompt": it["prompt"], "notes": n["notes"],
                            "target_words": len(gen0[it["id"]]["answer"].split())}) + "\n")
PYEOF
cp "$GRID/scored_G0.jsonl" "$GRID/gen0_reference.jsonl" "$GRID/scored_gen0_reference.jsonl" "$OUT/"
$PY -m rsh.writer generate --items "$OUT/probe_items.jsonl" --adapter "$CK/adapter" --n 8 --seed 1 \
  --variant WRITER --out "$OUT/WRITER.jsonl"
$PY -m evals.probes.score --gen0 "$GEN0" --calibration "$CALIB" --dir "$OUT" --variants WRITER \
  --extra-detectors editlens_roberta --examples 0
$PY -m evals.probes.grid_report --family "4B=$OUT" --cells WRITER --out "$OUT/grid"
echo "adapter: $CK/adapter"
echo "results: $OUT"
