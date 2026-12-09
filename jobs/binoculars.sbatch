#!/bin/bash
# Binoculars (evals/binoculars.py, Llama-3.1-8B observer/performer, eval only). 1 GPU.
#   sbatch jobs/binoculars.sbatch calibrate
#   sbatch jobs/binoculars.sbatch score <scored.jsonl> <out.json>
#SBATCH --job-name=rsh_binoculars
#SBATCH --wckey=retreat-2026
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-gpu=80G
#SBATCH --time=01:00:00
#SBATCH --output=/home/%u/retreat-2026/logs/%x_%j.out
set -euo pipefail
PROJ=$HOME/retreat-2026
CAL=$PROJ/results/binoculars/calibration.json
PY=$PROJ/venv/bin/python
cd "$PROJ/repo"
mkdir -p "$PROJ/results/binoculars"
if [ "$1" = calibrate ]; then $PY -m evals.binoculars calibrate --out "$CAL"
else $PY -m evals.binoculars score --scored "$2" --cal "$CAL" --out "$3"; fi
