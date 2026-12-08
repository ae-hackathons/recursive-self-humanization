#!/bin/bash
# Run A evals: every 100-step checkpoint (and the last) of a writer-RL run. Writer + checkpoint delta
# stacked into one adapter (rsh.recursion.stack_adapters, scratch only), Gen 0 abstract notes in the
# run's format, Gen 0's length, 60 eval prompts x 8, seed 1. Judge, RoBERTa, EditLens-3B, 4B relative
# gates (also loose length), per-prompt yield, length-matched scores; curve in DIR/curve.json. 1 GPU.
#   sbatch jobs/writer_rl_eval.sbatch <run_jobid> [writer_jobid=40749] [shuffle=1]
#SBATCH --job-name=rsh_writer_rl_eval
#SBATCH --wckey=retreat-2026
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-gpu=140G
#SBATCH --time=06:00:00
#SBATCH --output=/home/%u/retreat-2026/logs/%x_%j.out
set -euo pipefail
PROJ=$HOME/retreat-2026
RUN=$PROJ/checkpoints/grpo_rel/$1_humanization
WRITER=$PROJ/checkpoints/writer/${2:-40749}/adapter
SHUF=${3:-1}
DATA=$PROJ/data/writer/40554
GRID=$PROJ/results/probe_grid/39916_4B
THR=$GRID/grid/thresholds_4B.json
GEN0=$PROJ/data/gen0/36620/gen0_scored.jsonl
CALIB=$PROJ/results/calibrate_reward/36696_final/calibration.json
OUT=$PROJ/results/writer_rl_eval/$1
export HF_HUB_CACHE=$PROJ/hf_cache
SCRATCH=/tmp/rsh_${SLURM_JOB_ID}
mkdir -p "$SCRATCH" "$OUT"
trap 'rm -rf "$SCRATCH"' EXIT
export TMPDIR=$SCRATCH HF_DATASETS_CACHE=$SCRATCH/hf_datasets VLLM_CACHE_ROOT=$SCRATCH/vllm \
       TRITON_CACHE_DIR=$SCRATCH/triton TORCHINDUCTOR_CACHE_DIR=$SCRATCH/inductor
PY=$PROJ/venv/bin/python
set -a; . "$PROJ/.env"; set +a   # OPENROUTER_API_KEY (chmod 600, never echoed)
cd "$PROJ/repo"
git rev-parse HEAD > "$OUT/git_commit_${SLURM_JOB_ID}.txt"
SH=(); [ "$SHUF" = 1 ] && SH=(--shuffle-notes)
$PY - "$DATA/gen0_notes_abstract.jsonl" data/prompts/eval.jsonl "$GEN0" "$OUT/items.jsonl" <<'PYEOF'
import json, sys
notes = {r["id"]: r for r in map(json.loads, open(sys.argv[1]))}
gen0 = {r["id"]: r for r in map(json.loads, open(sys.argv[3]))}
with open(sys.argv[4], "w") as f:
    for it in map(json.loads, open(sys.argv[2])):
        f.write(json.dumps({"id": it["id"], "question": it["question"], "prompt": it["prompt"],
                            "notes": notes[it["id"]]["notes"], "target_words": len(gen0[it["id"]]["answer"].split())}) + "\n")
PYEOF
cp "$GRID/scored_G0.jsonl" "$GRID/gen0_reference.jsonl" "$GRID/scored_gen0_reference.jsonl" "$OUT/"
STEPS=$(ls "$RUN/checkpoints" | sed -n 's/^checkpoint-//p' | sort -n)
LAST=$(echo "$STEPS" | tail -1)
for s in 0 $STEPS; do
  if [ "$s" != 0 ] && [ $((s % 100)) -ne 0 ] && [ "$s" != "$LAST" ]; then continue; fi
  N=rl_step$s
  [ -f "$OUT/extras_$N.json" ] && continue
  if [ "$s" = 0 ]; then AD=$WRITER; else
    AD=$SCRATCH/stack_$s
    $PY -c "from rsh.recursion import stack_adapters; stack_adapters(['$WRITER', '$RUN/checkpoints/checkpoint-$s'], '$AD')"
  fi
  $PY -m rsh.writer generate --items "$OUT/items.jsonl" --adapter "$AD" --n 8 --seed 1 "${SH[@]}" \
    --variant "$N" --out "$OUT/$N.jsonl"
  $PY -m evals.probes.score --gen0 "$GEN0" --calibration "$CALIB" --dir "$OUT" --variants "$N" \
    --extra-detectors editlens_roberta --examples 0 --summary-name "summary_$N.json"
  $PY -m evals.probes.yield_extras --scored "$OUT/scored_$N.jsonl" --gen0 "$GEN0" --thresholds "$THR" \
    --loose-length --out "$OUT/extras_loose_$N.json"
  $PY -m evals.probes.yield_extras --scored "$OUT/scored_$N.jsonl" --gen0 "$GEN0" --thresholds "$THR" \
    --out "$OUT/extras_$N.json"
  [ "$s" != 0 ] && rm -rf "$AD"
done
CELLS=$(ls "$OUT" | sed -n 's/^scored_\(rl_step[0-9]*\)\.jsonl$/\1/p' | sort -V)
$PY -m evals.probes.grid_report --family "4B=$OUT" --cells $CELLS --out "$OUT/grid"
$PY -m evals.probes.length_matched --dir "$OUT" --cells $CELLS
$PY - "$OUT" $CELLS <<'PYEOF'
import json, sys
d, cells = sys.argv[1], sys.argv[2:]
g = json.load(open(f"{d}/grid/summary.json"))["families"]["4B"]["cells"]
lm = json.load(open(f"{d}/length_matched.json"))["cells"]
curve = []
for c in cells:
    e, el = json.load(open(f"{d}/extras_{c}.json")), json.load(open(f"{d}/extras_loose_{c}.json"))
    curve.append({"step": int(c.replace("rl_step", "")), "roberta": g[c]["ai_roberta"], "editlens3b": g[c]["ai_editlens3b"],
                  "roberta_length_matched": lm[c]["roberta"]["length_matched"],
                  "editlens3b_length_matched": lm[c]["editlens3b"]["length_matched"],
                  "pass_rate": g[c]["pass_rate"], "pass_rate_loose_length": el["pass_rate"],
                  "yield_roberta_prompts": e["yield_roberta"]["prompts"],
                  "yield_roberta_prompts_loose_length": el["yield_roberta"]["prompts"],
                  "yield_both_prompts_loose_length": el["yield_both"]["prompts"],
                  "keypoints": g[c]["keypoint_coverage_mean"], "words": g[c]["words_mean"]})
json.dump(curve, open(f"{d}/curve.json", "w"), indent=2)
for c in curve:
    print(c["step"], round(c["roberta"]["frac_below_50"], 3), round(c["yield_roberta_prompts_loose_length"], 3),
          round(c["editlens3b"]["frac_below_50"], 3))
PYEOF
echo "results: $OUT"
