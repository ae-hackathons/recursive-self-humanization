#!/bin/bash
# Writer probe with abstract Gen 0 notes (~11 bullets/100 words, no 3-word sequence shared with the
# Gen 0 answer). (1) abstract notes for all 430 Gen 0 answers (once per data dir); (2) eval probe:
# 60 eval prompts x 8, scored like the grid + copy rate / per-prompt yield; (3) GO check: 270 train
# prompts x NTRAIN samples (cheap-gate cascade on), per-prompt yield on RoBERTa AND EditLens-3B. 1 GPU.
#   sbatch jobs/writer_probe.sbatch <writer_data_jobid> <writer_train_jobid> [shuffle=0|1] [ntrain=24] [length_scale=1.0]
# env: FAMILY=4B (default) | 14B: notes from that chat model's Gen 0 answers (14B: gen0_notes_abstract_14B.jsonl in
#      the data dir), its G0 resamples, gate thresholds and calibration.
#      EVAL=0 skips the eval probe; ntrain=0 skips the train samples; SHARD=i/n samples only every n-th train
#      prompt starting at i (0-based); OUTDIR overrides the results dir (shards of one run share it, in train_<i>).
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
FAMILY=${FAMILY:-4B}; EVAL=${EVAL:-1}; SHARD=${SHARD:-0/1}
if [ "$FAMILY" = 14B ]; then
  GRID=$PROJ/results/probe_grid/39917_14B; GEN0=$PROJ/data/gen0/39915/gen0_scored.jsonl; CALIB=$GRID/calibration_used.json
  NOTES=$DATA/gen0_notes_abstract_14B.jsonl
else
  GRID=$PROJ/results/probe_grid/39916_4B; GEN0=$PROJ/data/gen0/36620/gen0_scored.jsonl
  CALIB=$PROJ/results/calibrate_reward/36696_final/calibration.json; NOTES=$DATA/gen0_notes_abstract.jsonl
fi
OUT=${OUTDIR:-$PROJ/results/writer_probe/${SLURM_JOB_ID}}
TR=train; [ "$SHARD" != 0/1 ] && TR=train_${SHARD%/*}
export HF_HUB_CACHE=$PROJ/hf_cache
SCRATCH=/tmp/rsh_${SLURM_JOB_ID}
mkdir -p "$SCRATCH" "$OUT/$TR"
trap 'rm -rf "$SCRATCH"' EXIT
export TMPDIR=$SCRATCH HF_DATASETS_CACHE=$SCRATCH/hf_datasets VLLM_CACHE_ROOT=$SCRATCH/vllm \
       TRITON_CACHE_DIR=$SCRATCH/triton TORCHINDUCTOR_CACHE_DIR=$SCRATCH/inductor
PY=$PROJ/venv/bin/python
set -a; . "$PROJ/.env"; set +a   # OPENROUTER_API_KEY (chmod 600, never echoed)
cd "$PROJ/repo"
git rev-parse HEAD > "$OUT/git_commit.txt"; git status --short >> "$OUT/git_commit.txt"
echo "data=$DATA writer=$WCK shuffle=$SHUF ntrain=$NTRAIN length_scale=$LS family=$FAMILY eval=$EVAL shard=$SHARD" > "$OUT/inputs_$TR.txt"
SH=(--length-scale "$LS"); [ "$SHUF" = 1 ] && SH+=(--shuffle-notes)
BEF=(); [ -f "$DATA/gen0_notes.jsonl" ] && [ "$FAMILY" = 4B ] && BEF=(--before "$DATA/gen0_notes.jsonl")
[ -f "$NOTES" ] || $PY -m rsh.writer abstract_notes --inp "$GEN0" "${BEF[@]}" --out "$NOTES"
[ "$EVAL" = 1 ] && cp "${NOTES%.jsonl}.stats.json" "$OUT/notes_stats.json"
THR=$GRID/grid/thresholds_$FAMILY.json
items () {  # prompts file -> writer items with abstract notes and Gen 0's length
$PY - "$NOTES" "$1" "$GEN0" "$2" "${3:-0/1}" <<'PYEOF'
import json, sys
notes = {r["id"]: r for r in map(json.loads, open(sys.argv[1]))}
gen0 = {r["id"]: r for r in map(json.loads, open(sys.argv[3]))}
i, n = map(int, sys.argv[5].split("/"))
with open(sys.argv[4], "w") as f:
    for j, it in enumerate(map(json.loads, open(sys.argv[2]))):
        if it["id"] in notes and j % n == i:
            f.write(json.dumps({"id": it["id"], "question": it["question"], "prompt": it["prompt"],
                                "notes": notes[it["id"]]["notes"],
                                "target_words": len(gen0[it["id"]]["answer"].split())}) + "\n")
PYEOF
}
# 2. eval probe
if [ "$EVAL" = 1 ]; then
items data/prompts/eval.jsonl "$OUT/probe_items.jsonl"
cp "$GRID/scored_G0.jsonl" "$GRID/gen0_reference.jsonl" "$GRID/scored_gen0_reference.jsonl" "$OUT/"
$PY -m rsh.writer generate --items "$OUT/probe_items.jsonl" --adapter "$WCK" --n 8 --seed 1 "${SH[@]}" \
  --variant WRITER --out "$OUT/WRITER.jsonl"
$PY -m evals.probes.score --gen0 "$GEN0" --calibration "$CALIB" --dir "$OUT" --variants WRITER \
  --extra-detectors editlens_roberta --examples 0
$PY -m evals.probes.grid_report --family "$FAMILY=$OUT" --cells WRITER --out "$OUT/grid"
$PY -m evals.probes.yield_extras --scored "$OUT/scored_WRITER.jsonl" --gen0 "$GEN0" --thresholds "$THR" \
  --out "$OUT/extras_WRITER.json"
$PY -m evals.probes.yield_extras --scored "$OUT/scored_WRITER.jsonl" --gen0 "$GEN0" --thresholds "$THR" \
  --loose-length --out "$OUT/extras_WRITER_loose.json"
$PY -m evals.probes.length_matched --dir "$OUT" --cells WRITER
$PY -m evals.probes.examples_vs_gen0 --dir "$OUT" --cell WRITER --title "Writer probe ($FAMILY), abstract notes"
fi
[ "$NTRAIN" = 0 ] && { echo "results: $OUT"; exit 0; }
# 3. samples on the train prompts (GO check / SFT data)
items data/prompts/train.jsonl "$OUT/$TR/items.jsonl" "$SHARD"
$PY -m rsh.writer generate --items "$OUT/$TR/items.jsonl" --adapter "$WCK" --n "$NTRAIN" --seed 100 "${SH[@]}" \
  --variant WRITER --out "$OUT/$TR/WRITER.jsonl"
$PY -m evals.probes.score --gen0 "$GEN0" --calibration "$CALIB" --dir "$OUT/$TR" --variants WRITER \
  --extra-detectors editlens_roberta --examples 0 --reward-override judge_cascade=true
$PY -m evals.probes.yield_extras --scored "$OUT/$TR/scored_WRITER.jsonl" --gen0 "$GEN0" --thresholds "$THR" \
  --out "$OUT/$TR/extras_WRITER.json"
$PY - "$OUT/$TR/extras_WRITER.json" "$OUT/$TR/go.json" <<'PYEOF'
import json, sys
e = json.load(open(sys.argv[1]))
y = e["yield_both"]["prompts"]
go = {"rule": "GO if per-prompt yield (>=1 sample passing every gate, <50% AI on RoBERTa AND EditLens-3B) >= 40%",
      "per_prompt_yield_both": y, "per_prompt_yield_roberta": e["yield_roberta"]["prompts"],
      "samples_per_prompt": e["samples_per_prompt"], "go": y >= 0.40}
json.dump(go, open(sys.argv[2], "w"), indent=2); print(go)
PYEOF
echo "results: $OUT"
