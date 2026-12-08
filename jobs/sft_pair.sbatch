#!/bin/bash
# Run B, training: Gen 1-SFT and Control-SFT data from scored writer samples on the train prompts
# (evals/probes/select_pair.py: up to 3 qualifying samples per prompt, lowest RoBERTa first; control =
# same prompts and counts, gate-passing samples with the highest RoBERTa % AI), then LoRA-SFT of
# Qwen3-4B chat on each with identical hyperparameters (rsh/sft.py defaults). 1 GPU.
#   sbatch jobs/sft_pair.sbatch <scored_train_samples.jsonl>
#SBATCH --job-name=rsh_sft_pair
#SBATCH --wckey=retreat-2026
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-gpu=100G
#SBATCH --time=02:00:00
#SBATCH --output=/home/%u/retreat-2026/logs/%x_%j.out
set -euo pipefail
PROJ=$HOME/retreat-2026
SCORED=$1
THR=$PROJ/results/probe_grid/39916_4B/grid/thresholds_4B.json
OUT=$PROJ/results/sft_pair/${SLURM_JOB_ID}
CK=$PROJ/checkpoints/sft_pair/${SLURM_JOB_ID}
export HF_HUB_CACHE=$PROJ/hf_cache
SCRATCH=/tmp/rsh_${SLURM_JOB_ID}
mkdir -p "$SCRATCH" "$OUT" "$CK"
trap 'rm -rf "$SCRATCH"' EXIT
export TMPDIR=$SCRATCH
PY=$PROJ/venv/bin/python
cd "$PROJ/repo"
git rev-parse HEAD > "$OUT/git_commit.txt"; git status --short >> "$OUT/git_commit.txt"
echo "scored=$SCORED thresholds=$THR" > "$OUT/inputs.txt"
$PY -m evals.probes.select_pair --scored "$SCORED" --thresholds "$THR" --k 3 --out "$OUT"
$PY -m rsh.sft --data "$OUT/gen1_sft_data.jsonl" --out "$CK/gen1"
$PY -m rsh.sft --data "$OUT/control_sft_data.jsonl" --out "$CK/control"
cp "$CK/gen1/sft_summary.json" "$OUT/gen1_sft_summary.json"
cp "$CK/control/sft_summary.json" "$OUT/control_sft_summary.json"
echo "adapters: $CK/gen1/adapter $CK/control/adapter"
echo "results: $OUT"
