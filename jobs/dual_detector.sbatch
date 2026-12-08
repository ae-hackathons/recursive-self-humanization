#!/bin/bash
# Score Gen 0, pilot (36797) and strong-run (38408) checkpoint answers, and every Stage 1 probe
# variant with the FIXED reward (EditLens-3B primary) plus EditLens RoBERTa-large as a second
# detector. Report-only: nothing trains on RoBERTa. 1 GPU.
#   sbatch jobs/dual_detector.sbatch <gen0_jobid> <calibration_jobid> <probes_jobid>
#SBATCH --job-name=rsh_dual_detector
#SBATCH --wckey=retreat-2026
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-gpu=96G
#SBATCH --time=02:00:00
#SBATCH --output=/home/%u/retreat-2026/logs/%x_%j.out
set -euo pipefail

PROJ=$HOME/retreat-2026
GEN0=$PROJ/data/gen0/$1/gen0_scored.jsonl
CALIB=$PROJ/results/calibrate_reward/$2/calibration.json
PROBES=$PROJ/results/probes/$3
OUT=$PROJ/results/dual_detector/${SLURM_JOB_ID}
export HF_HUB_CACHE=$PROJ/hf_cache
SCRATCH=/tmp/rsh_${SLURM_JOB_ID}
mkdir -p "$SCRATCH" "$OUT"
trap 'rm -rf "$SCRATCH"' EXIT
export TMPDIR=$SCRATCH HF_DATASETS_CACHE=$SCRATCH/hf_datasets
PY=$PROJ/venv/bin/python
set -a; . "$PROJ/.env"; set +a   # OPENROUTER_API_KEY (chmod 600, never echoed)
cd "$PROJ/repo"
git rev-parse HEAD > "$OUT/git_commit.txt"; git status --short >> "$OUT/git_commit.txt"

for v in G0 P0 P1 P2 P3r2 P3r3; do cp "$PROBES/$v.jsonl" "$OUT/"; done
# Gen 0 references (each scored against itself: gates trivially pass; detector numbers matter)
$PY - "$GEN0" "$OUT/gen0_reference.jsonl" <<'PYEOF'
import json, sys
ids = {json.loads(l)["id"] for l in open("data/prompts/eval.jsonl")}
with open(sys.argv[2], "w") as f:
    for l in open(sys.argv[1]):
        r = json.loads(l)
        if r["id"] in ids:
            f.write(json.dumps({"id": r["id"], "prompt": r["prompt"], "answer": r["answer"]}) + "\n")
PYEOF
CE=$PROJ/results/checkpoint_eval/37762
SE=$PROJ/results/strong_eval/answers
ANS=("gen0_reference=$OUT/gen0_reference.jsonl" "gen0_seed1=$CE/gen0_seed1.jsonl"
     "pilot_ckpt25=$CE/ckpt25.jsonl" "pilot_ckpt100=$CE/ckpt100.jsonl" "pilot_ckpt200=$CE/ckpt200.jsonl")
for s in 50 100 150 200 250 300 350 400 424; do ANS+=("strong_ckpt$s=$SE/38408_step$s.jsonl"); done
$PY -m evals.probes.score --gen0 "$GEN0" --calibration "$CALIB" --dir "$OUT" \
  --variants G0 P0 P1 P2 P3r2 P3r3 --answers "${ANS[@]}" --extra-detectors editlens_roberta
echo "results: $OUT"
