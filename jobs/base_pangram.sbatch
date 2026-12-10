#!/bin/bash
# Qwen3-14B-Base (no fine-tuning) few-shot vs zero-shot on the 25 Gen 0 Pangram prompts (evals/base_pangram.py):
# generate (1 GPU), score with the judge + RoBERTa + EditLens-3B (evals.probes.score, 14B Gen 0 reference),
# Binoculars from our own HF cache, then Pangram 4 (cap $PANGRAM_CAP new spend, few-shot set first).
#SBATCH --job-name=rsh_base_pangram
#SBATCH --wckey=retreat-2026
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-gpu=100G
#SBATCH --time=02:00:00
#SBATCH --nice=100
#SBATCH --output=/home/%u/retreat-2026/logs/%x_%j.out
set -euo pipefail
PROJ=$HOME/retreat-2026
OUT=$PROJ/results/base_pangram/${SLURM_JOB_ID}
GRID=$PROJ/results/probe_grid/39917_14B; GEN0=$PROJ/data/gen0/39915/gen0_scored.jsonl; CALIB=$GRID/calibration_used.json
export HF_HUB_CACHE=$PROJ/hf_cache
SCRATCH=/tmp/rsh_${SLURM_JOB_ID}
mkdir -p "$SCRATCH" "$OUT"
trap 'rm -rf "$SCRATCH"' EXIT
export TMPDIR=$SCRATCH HF_DATASETS_CACHE=$SCRATCH/hf_datasets VLLM_CACHE_ROOT=$SCRATCH/vllm \
       TRITON_CACHE_DIR=$SCRATCH/triton TORCHINDUCTOR_CACHE_DIR=$SCRATCH/inductor
PY=$PROJ/venv/bin/python
set -a; . "$PROJ/.env"; set +a   # OPENROUTER_API_KEY, PANGRAM_API_KEY (chmod 600, never echoed)
cd "$PROJ/repo"
git rev-parse HEAD > "$OUT/git_commit.txt"
$PY -m evals.base_pangram --manifest $PROJ/results/pangram_check/43508/manifest.json --gen0 "$GEN0" --out "$OUT"
$PY -m evals.probes.score --gen0 "$GEN0" --calibration "$CALIB" --dir "$OUT" \
  --variants base14B_fewshot base14B_zeroshot --extra-detectors editlens_roberta --examples 0
HF_HOME=$PROJ/hf_home HF_HUB_CACHE=$PROJ/hf_home/hub RSH_SHARED_HF_CACHE=/nonexistent HF_HUB_OFFLINE=1 \
  $PY -m evals.binoculars score-many --cal "$PROJ/results/binoculars/calibration.json" --outdir "$OUT/binoculars" \
  --sets base14B_fewshot=$OUT/scored_base14B_fewshot.jsonl base14B_zeroshot=$OUT/scored_base14B_zeroshot.jsonl
P=$OUT/pangram_check; mkdir -p "$P"
$PY -m evals.pangram_check prep --out "$P" --sources base14B_fewshot=$OUT/scored_base14B_fewshot.jsonl \
  base14B_zeroshot=$OUT/scored_base14B_zeroshot.jsonl
$PY evals/pangram_eval.py --answers base14B_fewshot=$P/in_base14B_fewshot.jsonl base14B_zeroshot=$P/in_base14B_zeroshot.jsonl \
  --out "$P/pangram" --cap-new-usd "${PANGRAM_CAP:-8}" --limit 25
$PY -m evals.pangram_check join --out "$P"
echo "results: $OUT"
