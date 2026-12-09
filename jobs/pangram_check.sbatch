#!/bin/bash
# Pangram 4 held-out check (EVAL ONLY, cached, capped): 25 eval-prompt samples per source next to RoBERTa and
# EditLens-3B on the same samples (evals/pangram_check.py). CPU only.
#   sbatch jobs/pangram_check.sbatch <cap_new_usd> name=scored.jsonl ...
#SBATCH --job-name=rsh_pangram_check
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=/home/%u/retreat-2026/logs/%x_%j.out
set -euo pipefail
PROJ=$HOME/retreat-2026
CAP=$1; shift
OUT=$PROJ/results/pangram_check/${SLURM_JOB_ID}
mkdir -p "$OUT"
PY=$PROJ/venv/bin/python
set -a; . "$PROJ/.env"; set +a   # PANGRAM_API_KEY (chmod 600, never echoed)
cd "$PROJ/repo"
git rev-parse HEAD > "$OUT/git_commit.txt"
$PY -m evals.pangram_check prep --sources "$@" --out "$OUT"
A=(); for s in "$@"; do n=${s%%=*}; A+=("$n=$OUT/in_$n.jsonl"); done
$PY evals/pangram_eval.py --answers "${A[@]}" --out "$OUT/pangram" --cap-new-usd "$CAP" --limit 25
$PY -m evals.pangram_check join --out "$OUT"
echo "results: $OUT"
