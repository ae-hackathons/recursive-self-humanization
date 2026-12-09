#!/bin/bash
# Writer v2 data: more long-form ELI5 (target N texts, same filters as v1: 150-300 words, RoBERTa < 20% AI,
# question cosine < 0.6 to our prompts, length-matched to Gen 0), terse notes for each (v1 prompt and model;
# cached calls reused), the notes -> text split (200 held out, human notes), then note augmentation on 40%
# of the TRAIN pairs (denser and/or assistant-style notes, human text kept as the target). 1 GPU.
#   sbatch jobs/writer_v2_data.sbatch [n=18000] [pool=60000]
#SBATCH --job-name=rsh_writer_v2_data
#SBATCH --wckey=retreat-2026
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-gpu=100G
#SBATCH --time=03:00:00
#SBATCH --output=/home/%u/retreat-2026/logs/%x_%j.out
set -euo pipefail
PROJ=$HOME/retreat-2026
N=${1:-18000}; POOL=${2:-60000}
GEN0=$PROJ/data/gen0/36620/gen0_scored.jsonl
OUT=$PROJ/data/writer/${SLURM_JOB_ID}
export HF_HUB_CACHE=$PROJ/hf_cache
SCRATCH=/tmp/rsh_${SLURM_JOB_ID}
mkdir -p "$SCRATCH" "$OUT"
trap 'rm -rf "$SCRATCH"' EXIT
export TMPDIR=$SCRATCH HF_DATASETS_CACHE=$SCRATCH/hf_datasets
PY=$PROJ/venv/bin/python
set -a; . "$PROJ/.env"; set +a   # OPENROUTER_API_KEY (chmod 600, never echoed)
cd "$PROJ/repo"
git rev-parse HEAD > "$OUT/git_commit.txt"; git status --short >> "$OUT/git_commit.txt"
echo "gen0=$GEN0 n=$N pool=$POOL version=v2" > "$OUT/inputs.txt"
$PY -m rsh.writer build --gen0 "$GEN0" --out "$OUT" --n "$N" --pool "$POOL"
$PY -m rsh.writer notes --inp "$OUT/texts.jsonl" --out "$OUT/notes.jsonl"
$PY -m rsh.writer notes --gen0 --inp "$GEN0" --out "$OUT/gen0_notes.jsonl"
$PY -m rsh.writer sftdata --notes "$OUT/notes.jsonl" --out "$OUT"
$PY -m rsh.writer augment --notes "$OUT/notes.jsonl" --holdout "$OUT/holdout.jsonl" --share 0.4 --out "$OUT/notes_aug.jsonl"
echo "data: $OUT"
