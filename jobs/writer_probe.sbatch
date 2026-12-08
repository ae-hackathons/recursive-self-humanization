#!/bin/bash
# Writer probe with abstract Gen 0 notes (~11 bullets/100 words, no 3-word sequence shared with the
# Gen 0 answer). (1) abstract notes for all 430 Gen 0 answers (once per data dir); (2) eval probe:
# 60 eval prompts x 8, scored like the grid + copy rate / per-prompt yield; (3) GO check: 270 train
# prompts x NTRAIN samples (cheap-gate cascade on), per-prompt yield on RoBERTa AND EditLens-3B. 1 GPU.
#   sbatch jobs/writer_probe.sbatch <writer_data_jobid> <writer_train_jobid> [shuffle=0|1] [ntrain=24] [length_scale=1.0]
#SBATCH --job-name=rsh_writer_probe
#SBATCH --wckey=retreat-2026
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-gpu=140G
#SBATCH --time=04:00:00
#SBATCH --output=/home/%u/retreat-2026/logs/%x_%j.out
set -euo pipefail
PROJ=$HOME/retreat-2026
DATA=$PROJ/data/writer/$1
WCK=$PROJ/checkpoints/writer/$2/adapter
SHUF=${3:-0}; NTRAIN=${4:-24}; LS=${5:-1.0}
GRID=$PROJ/results/probe_grid/39916_4B
GEN0=$PROJ/data/gen0/36620/gen0_scored.jsonl
CALIB=$PROJ/results/calibrate_reward/36696_final/calibration.json
OUT=$PROJ/results/writer_probe/${SLURM_JOB_ID}
export HF_HUB_CACHE=$PROJ/hf_cache
SCRATCH=/tmp/rsh_${SLURM_JOB_ID}
mkdir -p "$SCRATCH" "$OUT/train"
trap 'rm -rf "$SCRATCH"' EXIT
export TMPDIR=$SCRATCH HF_DATASETS_CACHE=$SCRATCH/hf_datasets VLLM_CACHE_ROOT=$SCRATCH/vllm \
       TRITON_CACHE_DIR=$SCRATCH/triton TORCHINDUCTOR_CACHE_DIR=$SCRATCH/inductor
PY=$PROJ/venv/bin/python
set -a; . "$PROJ/.env"; set +a   # OPENROUTER_API_KEY (chmod 600, never echoed)
cd "$PROJ/repo"
git rev-parse HEAD > "$OUT/git_commit.txt"; git status --short >> "$OUT/git_commit.txt"
echo "data=$DATA writer=$WCK shuffle=$SHUF ntrain=$NTRAIN length_scale=$LS" > "$OUT/inputs.txt"
SH=(--length-scale "$LS"); [ "$SHUF" = 1 ] && SH+=(--shuffle-notes)
NOTES=$DATA/gen0_notes_abstract.jsonl
[ -f "$NOTES" ] || $PY -m rsh.writer abstract_notes --inp "$GEN0" --before "$DATA/gen0_notes.jsonl" --out "$NOTES"
cp "${NOTES%.jsonl}.stats.json" "$OUT/notes_stats.json"
THR=$GRID/grid/thresholds_4B.json
[ -f "$THR" ] || THR=$PROJ/results/writer/40555/grid/thresholds_4B.json
items () {  # prompts file -> writer items with abstract notes and Gen 0's length
$PY - "$NOTES" "$1" "$GEN0" "$2" <<'PYEOF'
import json, sys
notes = {r["id"]: r for r in map(json.loads, open(sys.argv[1]))}
gen0 = {r["id"]: r for r in map(json.loads, open(sys.argv[3]))}
with open(sys.argv[4], "w") as f:
    for it in map(json.loads, open(sys.argv[2])):
        if it["id"] in notes:
            f.write(json.dumps({"id": it["id"], "question": it["question"], "prompt": it["prompt"],
                                "notes": notes[it["id"]]["notes"],
                                "target_words": len(gen0[it["id"]]["answer"].split())}) + "\n")
PYEOF
}
# 2. eval probe
items data/prompts/eval.jsonl "$OUT/probe_items.jsonl"
cp "$GRID/scored_G0.jsonl" "$GRID/gen0_reference.jsonl" "$GRID/scored_gen0_reference.jsonl" "$OUT/"
$PY -m rsh.writer generate --items "$OUT/probe_items.jsonl" --adapter "$WCK" --n 8 --seed 1 "${SH[@]}" \
  --variant WRITER --out "$OUT/WRITER.jsonl"
$PY -m evals.probes.score --gen0 "$GEN0" --calibration "$CALIB" --dir "$OUT" --variants WRITER \
  --extra-detectors editlens_roberta --examples 0
$PY -m evals.probes.grid_report --family "4B=$OUT" --cells WRITER --out "$OUT/grid"
$PY -m evals.probes.yield_extras --scored "$OUT/scored_WRITER.jsonl" --gen0 "$GEN0" --thresholds "$THR" \
  --out "$OUT/extras_WRITER.json"
$PY -m evals.probes.examples_vs_gen0 --dir "$OUT" --cell WRITER --title "Writer probe, abstract notes"
# 3. GO check on the train prompts
items data/prompts/train.jsonl "$OUT/train/items.jsonl"
$PY -m rsh.writer generate --items "$OUT/train/items.jsonl" --adapter "$WCK" --n "$NTRAIN" --seed 100 "${SH[@]}" \
  --variant WRITER --out "$OUT/train/WRITER.jsonl"
$PY -m evals.probes.score --gen0 "$GEN0" --calibration "$CALIB" --dir "$OUT/train" --variants WRITER \
  --extra-detectors editlens_roberta --examples 0 --reward-override judge_cascade=true
$PY -m evals.probes.yield_extras --scored "$OUT/train/scored_WRITER.jsonl" --gen0 "$GEN0" --thresholds "$THR" \
  --out "$OUT/train/extras_WRITER.json"
$PY - "$OUT/train/extras_WRITER.json" "$OUT/go.json" <<'PYEOF'
import json, sys
e = json.load(open(sys.argv[1]))
y = e["yield_both"]["prompts"]
go = {"rule": "GO if per-prompt yield (>=1 sample passing every gate, <50% AI on RoBERTa AND EditLens-3B) >= 40%",
      "per_prompt_yield_both": y, "per_prompt_yield_roberta": e["yield_roberta"]["prompts"],
      "samples_per_prompt": e["samples_per_prompt"], "go": y >= 0.40}
json.dump(go, open(sys.argv[2], "w"), indent=2); print(go)
PYEOF
echo "results: $OUT"
