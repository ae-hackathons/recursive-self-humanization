#!/bin/bash
# GO check under the loose length gate (-30%/+30% of Gen 0) for a writer probe: judge the train samples
# the cost cascade skipped that fall inside the band, merge, recompute per-prompt yield (both detectors);
# length-matched scores for the eval cell and the G0 length sensitivity. 1 GPU.
#   sbatch jobs/writer_go.sbatch <writer_probe_jobid|dir name>
# env: FAMILY=4B|14B (default 4B: its Gen 0, gate thresholds, calibration); train shards (train_<i>/) are merged
#      into train/ first; SELECT=1 then builds the Gen 1-SFT / Control-SFT pair under the both-detectors rule
#      (evals/probes/select_pair.py --both, k=3) into results/sft_pair_v2/<FAMILY>/<jobid>.
#SBATCH --job-name=rsh_writer_go
#SBATCH --wckey=retreat-2026
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-gpu=100G
#SBATCH --time=02:00:00
#SBATCH --output=/home/%u/retreat-2026/logs/%x_%j.out
set -euo pipefail
PROJ=$HOME/retreat-2026
P=$PROJ/results/writer_probe/$1
FAMILY=${FAMILY:-4B}
if [ "$FAMILY" = 14B ]; then
  GRID=$PROJ/results/probe_grid/39917_14B; GEN0=$PROJ/data/gen0/39915/gen0_scored.jsonl; CALIB=$GRID/calibration_used.json
else
  GRID=$PROJ/results/probe_grid/39916_4B; GEN0=$PROJ/data/gen0/36620/gen0_scored.jsonl
  CALIB=$PROJ/results/calibrate_reward/36696_final/calibration.json
fi
THR=$GRID/grid/thresholds_$FAMILY.json
export HF_HUB_CACHE=$PROJ/hf_cache
SCRATCH=/tmp/rsh_${SLURM_JOB_ID}
mkdir -p "$SCRATCH" "$P/train/rj"
trap 'rm -rf "$SCRATCH"' EXIT
export TMPDIR=$SCRATCH HF_DATASETS_CACHE=$SCRATCH/hf_datasets
PY=$PROJ/venv/bin/python
set -a; . "$PROJ/.env"; set +a   # OPENROUTER_API_KEY (chmod 600, never echoed)
cd "$PROJ/repo"
git rev-parse HEAD > "$P/train/rj/git_commit.txt"
if ls -d "$P"/train_* >/dev/null 2>&1 && [ ! -s "$P/train/scored_WRITER.jsonl" ]; then
  cat "$P"/train_*/scored_WRITER.jsonl > "$P/train/scored_WRITER.jsonl"
  cat "$P"/train_*/WRITER.jsonl > "$P/train/WRITER.jsonl"
fi
$PY -m evals.probes.rejudge pick --scored "$P/train/scored_WRITER.jsonl" --thresholds "$THR" --out "$P/train/rj/RJ.jsonl"
if [ -s "$P/train/rj/RJ.jsonl" ]; then
  $PY -m evals.probes.score --gen0 "$GEN0" --calibration "$CALIB" --dir "$P/train/rj" --variants RJ \
    --extra-detectors editlens_roberta --examples 0
  $PY -m evals.probes.rejudge merge --scored "$P/train/scored_WRITER.jsonl" --rejudged "$P/train/rj/scored_RJ.jsonl" \
    --out "$P/train/scored_WRITER_loose.jsonl"
else
  cp "$P/train/scored_WRITER.jsonl" "$P/train/scored_WRITER_loose.jsonl"
fi
$PY -m evals.probes.yield_extras --scored "$P/train/scored_WRITER_loose.jsonl" --gen0 "$GEN0" --thresholds "$THR" \
  --loose-length --out "$P/train/extras_WRITER_loose.json"
$PY -m evals.probes.yield_extras --scored "$P/scored_WRITER.jsonl" --gen0 "$GEN0" --thresholds "$THR" \
  --loose-length --out "$P/extras_WRITER_loose.json"
$PY - "$P/train/extras_WRITER_loose.json" "$P/go_loose.json" <<'PYEOF'
import json, sys
e = json.load(open(sys.argv[1]))
y = e["yield_both"]["prompts"]
go = {"rule": "GO if per-prompt yield (>=1 sample passing every gate, length within -30%/+30% of Gen 0, "
              "<50% AI on RoBERTa AND EditLens-3B) >= 40%",
      "per_prompt_yield_both": y, "per_prompt_yield_roberta": e["yield_roberta"]["prompts"],
      "n_cascade_skipped_inside_band_after_merge": e["n_cascade_skipped_inside_band"],
      "samples_per_prompt": e["samples_per_prompt"], "go": y >= 0.40}
json.dump(go, open(sys.argv[2], "w"), indent=2); print(go)
PYEOF
[ -s "$P/scored_WRITER.jsonl" ] && $PY -m evals.probes.length_matched --dir "$P" --cells WRITER
if [ "${SELECT:-0}" = 1 ]; then
  SO=$PROJ/results/sft_pair_v2/$FAMILY/${SLURM_JOB_ID}
  $PY -m evals.probes.select_pair --scored "$P/train/scored_WRITER_loose.jsonl" --thresholds "$THR" --k 3 --both --out "$SO"
  echo "pair: $SO"
fi
echo "results: $P"
