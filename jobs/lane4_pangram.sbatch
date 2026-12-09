#!/bin/bash
# Lane 4 Pangram 4 batch (EVAL ONLY, cached, capped): waits until every model's standalone answers exist, then
# 25 held-out eval-prompt answers per model (same prompts and sample index for all; evals/pangram_check.py) next to
# RoBERTa and EditLens-3B on the same answers. Models: Gen 0, Human-SFT, Self-SFT at 4B and 14B (14B tag = the
# lane-4 pick), Gen 1-SFT v2 (R5) and v2-hc. CPU only.
#   sbatch jobs/lane4_pangram.sbatch <cap_new_usd> <tag4B>
#SBATCH --job-name=rsh_lane4_pangram
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=10:00:00
#SBATCH --output=/home/%u/retreat-2026/logs/%x_%j.out
set -euo pipefail
PROJ=$HOME/retreat-2026; R=$PROJ/results
CAP=$1; T4=$2
newest () { ls -dt $R/standalone/$1_[0-9]* 2>/dev/null | head -1 || true; }
src () { local d; d=$(newest "$1"); [ -n "$d" ] && f=$(ls "$d"/scored_$1.jsonl 2>/dev/null) && echo "$f"; true; }
while true; do
  P=$(ls -t $R/sft_v2/14B/pick_human_*.json 2>/dev/null | head -1 || true)
  T14=$([ -n "$P" ] && $PROJ/venv/bin/python -c "import json;p=json.load(open('$P'))['pick'];print(p.split('_',1)[1].rsplit('_',1)[0] if p else '')" || true)
  S=(); MISS=0
  for spec in "gen0_14B=14B_gen0" "human_14B=14B_${T14}_human" "self_14B=14B_${T14}_self" "human_4B=4B_${T4}_human" \
              "self_4B=4B_${T4}_self" "gen1_sft_v2_R5=4B_R5_gen1" "gen1_sft_v2_hc=4B_R5hc_gen1"; do
    f=$([ -n "$T14" ] || [[ "$spec" != *14B_* ]] && src "${spec#*=}" || true)
    [ -n "$f" ] && S+=("${spec%%=*}=$f") || MISS=1
  done
  [ "$MISS" = 0 ] && break
  echo "$(date -u +%H:%M) waiting (14B tag: ${T14:-none yet}; have ${#S[@]}/7)"; sleep 300
done
S+=("gen0_4B=$R/standalone/gen0_41077/scored_gen0.jsonl")   # cached from the first check
printf '%s\n' "${S[@]}"
bash $PROJ/repo/jobs/pangram_check.sbatch "$CAP" "${S[@]}"
