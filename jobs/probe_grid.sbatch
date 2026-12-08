#!/bin/bash
# Probe grid for one model family (no training): chat model G0 resamples (seed 1, set the relative
# gate thresholds), CHAT, NOTES notes; base model BASE, REWRITE, NOTES answers; then score every
# cell with the judge (factcheck-v2), EditLens-3B and EditLens-RoBERTa. 1 GPU.
#   sbatch jobs/probe_grid.sbatch <4B|14B> <gen0_jobid> <calibration_jobid> [reuse_probe_jobid]
# reuse_probe_jobid (4B): take CHAT/BASE/REWRITE generations from that Stage 1 job (P0/P1/P2,
# same prompts, n=8, seed 0, same templates) and only generate G0 and NOTES.
#SBATCH --job-name=rsh_probe_grid
#SBATCH --wckey=retreat-2026
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-gpu=120G
#SBATCH --time=04:00:00
#SBATCH --output=/home/%u/retreat-2026/logs/%x_%j.out
set -euo pipefail

SIZE=$1
PROJ=$HOME/retreat-2026
GEN0=$PROJ/data/gen0/$2/gen0_scored.jsonl
CALIB=$PROJ/results/calibrate_reward/$3/calibration.json
REUSE=${4:-}
PROMPTS=data/prompts/eval.jsonl
OUT=$PROJ/results/probe_grid/${SLURM_JOB_ID}_${SIZE}
export HF_HUB_CACHE=$PROJ/hf_cache
SCRATCH=/tmp/rsh_${SLURM_JOB_ID}
mkdir -p "$SCRATCH" "$OUT"
trap 'rm -rf "$SCRATCH"' EXIT
export TMPDIR=$SCRATCH HF_DATASETS_CACHE=$SCRATCH/hf_datasets VLLM_CACHE_ROOT=$SCRATCH/vllm \
       TRITON_CACHE_DIR=$SCRATCH/triton TORCHINDUCTOR_CACHE_DIR=$SCRATCH/inductor

PY=$PROJ/venv/bin/python
set -a; . "$PROJ/.env"; set +a   # OPENROUTER_API_KEY (chmod 600, never echoed)
cd "$PROJ/repo"
git rev-parse HEAD > "$OUT/git_commit.txt"
git status --short >> "$OUT/git_commit.txt"
cp "$CALIB" "$OUT/calibration_used.json"
echo "gen0=$GEN0 size=$SIZE reuse=$REUSE" > "$OUT/inputs.txt"

# this family's Gen 0 answers for the eval prompts (scored as a cell for reference)
$PY - "$GEN0" "$PROMPTS" "$OUT/gen0_reference.jsonl" <<'PYEOF'
import json, sys
ids = {json.loads(l)["id"] for l in open(sys.argv[2])}
with open(sys.argv[3], "w") as f:
    for l in open(sys.argv[1]):
        r = json.loads(l)
        if r["id"] in ids:
            f.write(json.dumps({"id": r["id"], "prompt": r["prompt"], "answer": r["answer"], "sample": 0}) + "\n")
PYEOF

CHAT_V="G0 CHAT NOTES"; BASE_V="BASE NOTES REWRITE"
if [ -n "$REUSE" ]; then
  $PY - "$PROJ/results/probes/$REUSE" "$OUT" <<'PYEOF'
import json, sys
for old, new in (("P0", "CHAT"), ("P1", "BASE"), ("P2", "REWRITE")):
    with open(f"{sys.argv[2]}/{new}.jsonl", "w") as f:
        for l in open(f"{sys.argv[1]}/{old}.jsonl"):
            f.write(json.dumps({**json.loads(l), "variant": new, "reused_from": old}) + "\n")
PYEOF
  echo "CHAT/BASE/REWRITE generations reused from probes job $REUSE (P0/P1/P2)" > "$OUT/reused_from.txt"
  CHAT_V="G0 NOTES"; BASE_V="NOTES"
fi
$PY -m evals.probes.generate --size "$SIZE" --family chat --variants $CHAT_V --prompts "$PROMPTS" \
  --gen0 "$GEN0" --n 8 --seed 1 --gpu-mem 0.85 --out "$OUT"
$PY -m evals.probes.generate --size "$SIZE" --family base --variants $BASE_V --prompts "$PROMPTS" \
  --gen0 "$GEN0" --n 8 --seed 0 --gpu-mem 0.85 --notes-dir "$OUT" --out "$OUT"
$PY -m evals.probes.score --gen0 "$GEN0" --calibration "$CALIB" --dir "$OUT" \
  --variants G0 CHAT BASE NOTES REWRITE --answers "gen0_reference=$OUT/gen0_reference.jsonl" \
  --extra-detectors editlens_roberta --examples 0
$PY -m evals.probes.grid_report --family "$SIZE=$OUT" --out "$OUT/grid"
echo "results: $OUT"
