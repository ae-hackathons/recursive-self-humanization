#!/bin/bash
# Human-voice writer, data: ELI5 human explanations (150-300 words, RoBERTa < 20% AI, no overlap
# with our prompts), terse notes for each (non-Qwen model via OpenRouter), the same notes for every
# Gen 0 (Qwen3-4B) answer, and the notes -> text SFT split (200 held out). 1 GPU (embeddings, RoBERTa).
#   sbatch jobs/writer_data.sbatch [gen0_jobid=36620]
#SBATCH --job-name=rsh_writer_data
#SBATCH --wckey=retreat-2026
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-gpu=100G
#SBATCH --time=02:00:00
#SBATCH --output=/home/%u/retreat-2026/logs/%x_%j.out
set -euo pipefail
PROJ=$HOME/retreat-2026
GEN0=$PROJ/data/gen0/${1:-36620}/gen0_scored.jsonl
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
echo "gen0=$GEN0" > "$OUT/inputs.txt"
$PY -m rsh.writer build --gen0 "$GEN0" --out "$OUT"
$PY -m rsh.writer notes --inp "$OUT/texts.jsonl" --out "$OUT/notes.jsonl"
$PY -m rsh.writer notes --gen0 --inp "$GEN0" --out "$OUT/gen0_notes.jsonl"
$PY -m rsh.writer sftdata --notes "$OUT/notes.jsonl" --out "$OUT"
echo "data: $OUT"
