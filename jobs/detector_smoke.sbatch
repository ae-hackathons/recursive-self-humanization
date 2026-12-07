#!/bin/bash
# EditLens detector smoke test: 1 GPU, ~10 min.
# Submit from ~/retreat-2026/repo:  sbatch jobs/detector_smoke.sbatch
#SBATCH --job-name=rsh_detector_smoke
#SBATCH --wckey=retreat-2026
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-gpu=64G
#SBATCH --time=01:00:00
#SBATCH --output=/home/%u/retreat-2026/logs/%x_%j.out
set -euo pipefail

PROJ=$HOME/retreat-2026
OUT=$PROJ/results/detector_smoke/${SLURM_JOB_ID}
# Base weights are read in place from the shared cache (rsh.detector.resolve_base; we can't
# write there). Small downloads (adapter, dataset) go to a private, project-tagged cache.
export HF_HUB_CACHE=$PROJ/hf_cache
# Job-local scratch, removed on exit whatever happens.
SCRATCH=/tmp/rsh_${SLURM_JOB_ID}
mkdir -p "$SCRATCH"
trap 'rm -rf "$SCRATCH"' EXIT
export TMPDIR=$SCRATCH HF_DATASETS_CACHE=$SCRATCH/hf_datasets

source "$PROJ/venv/bin/activate"
cd "$PROJ/repo"
curl -sfL https://raw.githubusercontent.com/pangramlabs/EditLens/main/data/test.csv -o "$SCRATCH/editlens_test.csv"

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python evals/detector_smoke.py --out "$OUT" --ref-csv "$SCRATCH/editlens_test.csv" "$@"
echo "results: $OUT"
