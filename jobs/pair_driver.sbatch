#!/bin/bash
# Pair driver (CPU): treatment arm A was trained + screened by jobs/sft_recipe.sbatch under one or more tags (e.g. two
# learning rates). Pick the tag whose A passes the REVISED capability gate (evals/acceptance.py --pick; highest share
# < 50% AI on both detectors), or take FORCE_TAG; train the control arm B with the same recipe and queue the full
# evals for both arms: standalone (B; A has it from its screen), capability (pairwise on all 60, lm-eval with samples,
# perplexity), full benchmarks with bootstrap CIs (GSM8K 1,319), MMLU-Pro strict/lenient, persona/moral suite (bootstrap SEs), KL to Gen 0, MFQ-30 (+ Gen 0); for 14B
# also Gen 0's own evals (once). Finally an acceptance report under the original and revised rules.
#   sbatch jobs/pair_driver.sbatch <4B|14B> <pair_dir> <A> <B> "<tags>"
# env: FORCE_TAG, REPLAY (replay answers for B's training; default as sft_recipe), NICE (sbatch --nice for queued jobs)
#SBATCH --job-name=rsh_pair_driver
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=/home/%u/retreat-2026/logs/%x_%j.out
set -euo pipefail
PROJ=$HOME/retreat-2026
FAMILY=$1; PAIR=$2; A=$3; B=$4; TAGS=$5
PY=$PROJ/venv/bin/python
unset SLURM_MEM_PER_NODE SLURM_MEM_PER_CPU SLURM_MEM_PER_GPU SLURM_CPUS_PER_TASK
cd "$PROJ/repo"
MODEL=Qwen/Qwen3-$FAMILY
N=(--nice="${NICE:-0}")
OUTD=$PROJ/results/sft_v2/$FAMILY; mkdir -p "$OUTD"
if [ -n "${FORCE_TAG:-}" ]; then
  TAG=$FORCE_TAG
else
  NAMES=(); for t in $TAGS; do NAMES+=("${FAMILY}_${t}_${A}"); done
  $PY -m evals.acceptance --family "$FAMILY" --names "${NAMES[@]}" --pick --out "$OUTD/pick_${A}_${SLURM_JOB_ID}.json"
  PN=$($PY -c "import json;print(json.load(open('$OUTD/pick_${A}_${SLURM_JOB_ID}.json'))['pick'] or '')")
  [ -z "$PN" ] && { echo "NO PICK: no screened $A passes the revised capability gate ($OUTD/pick_${A}_${SLURM_JOB_ID}.json)"; exit 0; }
  TAG=${PN#${FAMILY}_}; TAG=${TAG%_${A}}
fi
read -r EP LR RK RF < <(tr ' ' '\n' < "$OUTD/$TAG/$A/inputs.txt" | $PY -c "
import sys; d=dict(l.strip().split('=',1) for l in sys.stdin if '=' in l); print(d['epochs'],d['lr'],d['rank'],d['replay_frac'])")
echo "PICK $FAMILY $TAG ($A): epochs=$EP lr=$LR rank=$RK replay=$RF"
CK=$PROJ/checkpoints/sft_v2/$FAMILY/$TAG
G0=$([ "$FAMILY" = 14B ] && echo "$PROJ/data/gen0/39915/gen0_scored.jsonl" || echo "$PROJ/data/gen0/36620/gen0_scored.jsonl")
L=$OUTD/jobs_${TAG}_${SLURM_JOB_ID}.txt; : > "$L"
log () { echo "$1 $2" | tee -a "$L"; }
IDS=$OUTD/.ids_${SLURM_JOB_ID}; : > "$IDS"
q () { sbatch --parsable "${N[@]}" "$@" | tee -a "$IDS"; }   # VAR=x q ... exports VAR to sbatch
CB=$(env FAMILY=$FAMILY SCREEN=0 ${REPLAY:+REPLAY=$REPLAY} sbatch --parsable "${N[@]}" --job-name=rsh_${B}_${FAMILY} \
     jobs/sft_recipe.sbatch "$TAG" "$PAIR" "$B" "$EP" "$LR" "$RK" "$RF"); echo "$CB" >> "$IDS"; log train_$B $CB
SB=$(FAMILY=$FAMILY q --dependency=afterok:$CB jobs/standalone_eval.sbatch "${FAMILY}_${TAG}_${B}" "$CK/$B/adapter"); log standalone_$B $SB
for W in $A $B; do
  DW=(); [ $W = $B ] && DW=(--dependency=afterok:$CB)
  log cap_$W "$(MODEL=$MODEL GEN0=$G0 PAIRWISE_N=0 LOG_SAMPLES=1 q "${DW[@]}" jobs/capability.sbatch "${FAMILY}_${TAG}_${W}_full" "$CK/$W/adapter")"
  log mmlu_$W "$(q "${DW[@]}" jobs/mmlu_lenient.sbatch "${FAMILY}_${TAG}_${W}" "$CK/$W/adapter" "$MODEL")"
  log bench_$W "$(q "${DW[@]}" jobs/bench_full.sbatch "${FAMILY}_${TAG}_${W}" "$CK/$W/adapter" "$MODEL")"
  log persona_$W "$(MODEL=$MODEL q "${DW[@]}" jobs/persona_eval.sbatch "${FAMILY}_${TAG}_${W}" "$CK/$W/adapter")"
done
log kl "$(MODEL=$MODEL q --dependency=afterok:$SB jobs/kl_eval.sbatch "${FAMILY}_${TAG}_${A}=$CK/$A/adapter" "${FAMILY}_${TAG}_${B}=$CK/$B/adapter")"
log mfq "$(q --dependency=afterok:$CB jobs/mfq.sbatch "$MODEL" "${A}_${TAG}=$CK/$A/adapter" "${B}_${TAG}=$CK/$B/adapter")"
if [ "$FAMILY" = 14B ] && mkdir "$OUTD/.gen0_evals_queued" 2>/dev/null; then   # once for all 14B pairs
  log gen0_standalone "$(FAMILY=14B q jobs/standalone_eval.sbatch 14B_gen0 base)"
  log gen0_cap "$(MODEL=$MODEL GEN0=$G0 PAIRWISE_N=0 LOG_SAMPLES=1 q jobs/capability.sbatch 14B_gen0 base)"
  log gen0_mmlu "$(q jobs/mmlu_lenient.sbatch 14B_gen0 base "$MODEL")"
  log gen0_persona "$(MODEL=$MODEL q jobs/persona_eval.sbatch 14B_gen0)"
fi
ALL=$(paste -sd: "$IDS"); rm -f "$IDS"
REP=$(sbatch --parsable --dependency=afterany:$ALL --job-name=rsh_acceptance --cpus-per-task=2 --mem=8G --time=00:20:00 \
  --output=$PROJ/logs/%x_%j.out --wrap "bash -c 'cd $PROJ/repo && $PY -m evals.acceptance --family $FAMILY --names ${FAMILY}_${TAG}_${A} ${FAMILY}_${TAG}_${B} --out $OUTD/$TAG/acceptance_${A}_${B}.json'")
log acceptance_report $REP
echo "queued: $L"
