#!/bin/bash
# Low priority: every result for the write-up in one table (evals/rescore_table.py). Re-scores the old
# held-out answers of the pilot (36797) and strong (38408) runs with the current judge (factcheck-v2),
# EditLens-3B and RoBERTa; gathers every already-scored cell (probe grids, writer probes, RL-only
# midway, tonight's standalone and writer-RL evals); length-matched scores vs each family's Gen 0. 1 GPU.
#   sbatch jobs/rescore_all.sbatch
#SBATCH --job-name=rsh_rescore_all
#SBATCH --wckey=retreat-2026
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-gpu=100G
#SBATCH --time=03:00:00
#SBATCH --output=/home/%u/retreat-2026/logs/%x_%j.out
set -euo pipefail
PROJ=$HOME/retreat-2026
R=$PROJ/results
OUT=$R/rescore_all/${SLURM_JOB_ID}
GEN0=$PROJ/data/gen0/36620/gen0_scored.jsonl
GEN0_14=$PROJ/data/gen0/39915/gen0_scored.jsonl
CALIB=$R/calibrate_reward/36696_final/calibration.json
export HF_HUB_CACHE=$PROJ/hf_cache
SCRATCH=/tmp/rsh_${SLURM_JOB_ID}
mkdir -p "$SCRATCH" "$OUT/14B"
trap 'rm -rf "$SCRATCH"' EXIT
export TMPDIR=$SCRATCH HF_DATASETS_CACHE=$SCRATCH/hf_datasets
PY=$PROJ/venv/bin/python
set -a; . "$PROJ/.env"; set +a   # OPENROUTER_API_KEY (chmod 600, never echoed)
cd "$PROJ/repo"
git rev-parse HEAD > "$OUT/git_commit.txt"
G4=$R/probe_grid/39916_4B; G14=$R/probe_grid/39917_14B
cp "$G4/scored_G0.jsonl" "$G4/gen0_reference.jsonl" "$G4/scored_gen0_reference.jsonl" "$OUT/"
cp "$G14/scored_G0.jsonl" "$G14/gen0_reference.jsonl" "$G14/scored_gen0_reference.jsonl" "$OUT/14B/"

# 1. old held-out answers (1 sample per prompt), re-scored
A=()
for f in gen0_seed1 ckpt25 ckpt100 ckpt200; do A+=("pilot36797_$f=$R/checkpoint_eval/37762/$f.jsonl"); done
for s in 0 50 100 150 200 250 300 350 400 424; do A+=("strong38408_step$s=$R/strong_eval/answers/38408_step$s.jsonl"); done
$PY -m evals.probes.score --gen0 "$GEN0" --calibration "$CALIB" --dir "$OUT" --answers "${A[@]}" \
  --extra-detectors editlens_roberta --examples 0 --summary-name summary_old_heldout.json

# 2. already-scored cells (copied under unique names)
cpc () { [ -f "$1" ] && cp "$1" "$2" && echo "$(basename "$2") <- $1" >> "$OUT/sources.txt" || true; }
for c in CHAT BASE NOTES REWRITE; do cpc "$G4/scored_$c.jsonl" "$OUT/scored_grid4B_$c.jsonl"; cpc "$G14/scored_$c.jsonl" "$OUT/14B/scored_grid14B_$c.jsonl"; done
cpc "$G4/scored_G0.jsonl" "$OUT/scored_gen0_resamples4B.jsonl"
cpc "$G14/scored_G0.jsonl" "$OUT/14B/scored_gen0_resamples14B.jsonl"
cpc "$R/writer/40555/scored_WRITER.jsonl" "$OUT/scored_writer_dense_40555.jsonl"
cpc "$R/writer_probe/40748/scored_WRITER.jsonl" "$OUT/scored_writer_abstract_40748.jsonl"
cpc "$R/writer_probe/40820/scored_WRITER.jsonl" "$OUT/scored_writer_abstract_shuffled_40820.jsonl"
cpc "$R/grpo_midway/40509/scored_hum_ckpt300.jsonl" "$OUT/scored_rl_only_40010_ckpt300.jsonl"
for d in "$R"/standalone/*_*/; do
  n=$(basename "$d"); name=${n%_*}
  cpc "$d/scored_$name.jsonl" "$OUT/scored_standalone_$n.jsonl"
done
for f in "$R"/writer_rl_eval/41046/scored_rl_step*.jsonl; do
  [ -f "$f" ] && cpc "$f" "$OUT/scored_writer_rl_41046_$(basename "$f" .jsonl | sed 's/^scored_//').jsonl"
done
C4=$(ls "$OUT" | sed -n 's/^scored_\(.*\)\.jsonl$/\1/p' | grep -v '^gen0_reference$\|^G0$')
C14=$(ls "$OUT/14B" | sed -n 's/^scored_\(.*\)\.jsonl$/\1/p' | grep -v '^gen0_reference$\|^G0$')

# 3. length-matched scores vs each family's Gen 0 reference
$PY -m evals.probes.length_matched --dir "$OUT" --cells $C4
$PY -m evals.probes.length_matched --dir "$OUT/14B" --cells $C14

# 4. table
$PY - "$OUT" "$R/probe_grid" <<'PYEOF'
import json, sys
from pathlib import Path
out, grid = Path(sys.argv[1]), Path(sys.argv[2])
thr4, thr14 = str(grid / "39916_4B/grid/thresholds_4B.json"), str(grid / "39917_14B/grid/thresholds_14B.json")
spec = []
for fam, d, thr in (("4B", out, thr4), ("14B", out / "14B", thr14)):
    for p in sorted(d.glob("scored_*.jsonl")):
        name = p.stem[len("scored_"):]
        if name in ("G0", "gen0_reference"):
            continue
        spec.append({"name": name, "family": fam, "scored": str(p), "thresholds": thr,
                     "length_matched": str(d / "length_matched.json"), "lm_cell": name})
spec.append({"name": "gen0_reference4B", "family": "4B", "scored": str(out / "scored_gen0_reference.jsonl"), "thresholds": thr4})
json.dump(spec, open(out / "spec.json", "w"), indent=2)
PYEOF
$PY -m evals.rescore_table --spec "$OUT/spec.json" --out "$OUT"
python3 -m evals.spend --since 2026-12-08T18:50 > "$OUT/spend_tonight.json" || true
echo "results: $OUT"
