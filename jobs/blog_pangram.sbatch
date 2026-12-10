#!/bin/bash
# Blog gap checks, Pangram part (EVAL ONLY, cached, one cap for all): on the same 25 held-out answers as every
# earlier Pangram check (pangram_check prep, seed 0; asserted equal to the 43508 manifest), in this order:
#   1. 14B_BASE_grid: Qwen3-14B-Base, no fine-tuning, the plain few-shot continuation template of the 14B probe grid
#      (job 39917, variant BASE; existing generations, re-used as they are, RoBERTa/EditLens-3B already scored)
#   4. 14B_grpo3_humanization_step150 (22 cached from 46964, 3 new) and 14B_grpo3_random_control_step150 (25 new)
# CPU only.   sbatch jobs/blog_pangram.sbatch <cap_new_usd>
#SBATCH --job-name=rsh_blog_pangram
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --nice=100
#SBATCH --output=/home/%u/retreat-2026/logs/%x_%j.out
set -euo pipefail
PROJ=$HOME/retreat-2026
CAP=$1
OUT=$PROJ/results/pangram_check/${SLURM_JOB_ID}
mkdir -p "$OUT"
PY=$PROJ/venv/bin/python
set -a; . "$PROJ/.env"; set +a   # PANGRAM_API_KEY (chmod 600, never echoed)
cd "$PROJ/repo"
git rev-parse HEAD > "$OUT/git_commit.txt"
S=$PROJ/results/standalone
SRC=(14B_BASE_grid=$PROJ/results/probe_grid/39917_14B/scored_BASE.jsonl
     14B_grpo3_humanization_step150=$S/14B_grpo3_humanization_step150_46218/scored_14B_grpo3_humanization_step150.jsonl
     14B_grpo3_random_control_step150=$S/14B_grpo3_random_control_step150_46310/scored_14B_grpo3_random_control_step150.jsonl)
$PY -m evals.pangram_check prep --sources "${SRC[@]}" --out "$OUT"
$PY - "$OUT/manifest.json" "$PROJ/results/pangram_check/43508/manifest.json" <<'PYEOF'
import json, sys
a, b = (json.load(open(p)) for p in sys.argv[1:])
assert a["prompt_ids"] == b["prompt_ids"] and a["sample_index"] == b["sample_index"], "manifest differs from 43508"
print("manifest matches 43508")
PYEOF
A=(); for s in "${SRC[@]}"; do n=${s%%=*}; A+=("$n=$OUT/in_$n.jsonl"); done
$PY evals/pangram_eval.py --answers "${A[@]}" --out "$OUT/pangram" --cap-new-usd "$CAP" --limit 25
$PY -m evals.pangram_check join --out "$OUT"
echo "results: $OUT"
