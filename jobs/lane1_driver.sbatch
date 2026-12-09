#!/bin/bash
# Lane 1 driver (CPU): after the recipe screens, pick the recipe (evals/pick_recipe.py, CLAUDE.md acceptance
# rule, then highest share < 50% on both detectors) and queue everything that follows:
#   4B:  Control-SFT v2 (same recipe), its standalone eval; full capability (pairwise on all 60, lm-eval with
#        samples, perplexity), MMLU-Pro strict/lenient, persona/moral suite, KL to Gen 0 for Gen 1-SFT v2 and
#        Control-SFT v2; MFQ-30 for Gen 0, Gen 1-SFT v2, Control-SFT v2.
#   14B: Gen 1-SFT / Control-SFT with the same recipe (pair from PAIR14, 14B replay), and the same evals with the
#        14B chat model as Gen 0 (Gen 0 14B standalone, capability, MMLU lenient and persona as well).
# If no recipe passes and FINAL!=1: train + screen the proposed step-down recipe R4 and re-run this driver on it.
#   sbatch jobs/lane1_driver.sbatch "<tags>" <pair4B_dir> <pair14B_dir> [final=0]
# env: WAIT14 = job ids (colon-separated) the 14B pair must wait for (pair selection, 14B replay answers)
#SBATCH --job-name=rsh_lane1_driver
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=/home/%u/retreat-2026/logs/%x_%j.out
set -euo pipefail
PROJ=$HOME/retreat-2026
TAGS=$1; PAIR4=$2; PAIR14=$3; FINAL=${4:-0}
PY=$PROJ/venv/bin/python
unset SLURM_MEM_PER_NODE SLURM_MEM_PER_CPU SLURM_MEM_PER_GPU SLURM_CPUS_PER_TASK   # do not leak the driver's limits
cd "$PROJ/repo"
OUT=$PROJ/results/sft_v2/4B/pick_${SLURM_JOB_ID}.json
$PY -m evals.pick_recipe --tags $TAGS --out "$OUT"
ln -sf "$OUT" "$PROJ/results/sft_v2/4B/pick_latest.json"
PICK=$($PY -c "import json;print(json.load(open('$OUT'))['pick'] or '')")
dep () {  # afterok on the given jobs that are still queued/running (finished ones are already satisfied)
  local live=""; for j in ${1//:/ }; do squeue -h -j "$j" 2>/dev/null | grep -q . && live="$live:$j"; done
  [ -n "$live" ] && echo "--dependency=afterok${live}"; true; }
if [ -z "$PICK" ]; then
  if [ "$FINAL" = 1 ]; then echo "NO RECIPE PASSES after the step down; stopping (see $OUT)"; exit 0; fi
  read -r T EP LR RK RF < <($PY -c "import json;s=json.load(open('$OUT'))['step_down'];print(s['tag'],s['epochs'],s['lr'],s['rank'],s['replay_frac'])")
  J=$(sbatch --parsable --job-name=rsh_sft_$T jobs/sft_recipe.sbatch "$T" "$PAIR4" gen1 "$EP" "$LR" "$RK" "$RF")
  D=$(env WAIT14=${WAIT14:-} sbatch --parsable --dependency=afterany:$J jobs/lane1_driver.sbatch "$TAGS $T" "$PAIR4" "$PAIR14" 1)
  echo "step down: $T (epochs=$EP lr=$LR rank=$RK replay=$RF) job $J; driver $D"
  exit 0
fi
read -r EP LR RK RF < <($PY -c "import json;s=[x for x in json.load(open('$OUT'))['screens'] if x['tag']=='$PICK'][0]['recipe'];print(s['epochs'],s['lr'],s['rank'],s['replay_frac'])")
echo "PICK $PICK: epochs=$EP lr=$LR rank=$RK replay=$RF"
CK4=$PROJ/checkpoints/sft_v2/4B/$PICK; CK14=$PROJ/checkpoints/sft_v2/14B/$PICK
G0_4B=$PROJ/data/gen0/36620/gen0_scored.jsonl; G0_14B=$PROJ/data/gen0/39915/gen0_scored.jsonl
L=$PROJ/results/sft_v2/lane_jobs_${SLURM_JOB_ID}.txt; : > "$L"
log () { echo "$1 $2" | tee -a "$L"; }
# ---- 4B
C4=$(env SCREEN=0 sbatch --parsable --job-name=rsh_ctrl4_v2 jobs/sft_recipe.sbatch "$PICK" "$PAIR4" control "$EP" "$LR" "$RK" "$RF"); log ctrl4_train $C4
S4=$(sbatch --parsable --dependency=afterok:$C4 jobs/standalone_eval.sbatch "4B_${PICK}_control" "$CK4/control/adapter"); log ctrl4_standalone $S4
for W in gen1 control; do
  DW=""; [ $W = control ] && DW="--dependency=afterok:$C4"
  log cap4_$W "$(env MODEL=Qwen/Qwen3-4B GEN0=$G0_4B PAIRWISE_N=0 LOG_SAMPLES=1 sbatch --parsable $DW jobs/capability.sbatch "4B_${PICK}_${W}_full" "$CK4/$W/adapter")"
  log mmlu4_$W "$(sbatch --parsable $DW jobs/mmlu_lenient.sbatch "4B_${PICK}_${W}_v2" "$CK4/$W/adapter")"
  log persona4_$W "$(sbatch --parsable $DW jobs/persona_eval.sbatch "4B_${PICK}_${W}_v2" "$CK4/$W/adapter")"
done
log kl4 "$(sbatch --parsable --dependency=afterok:$S4 jobs/kl_eval.sbatch "4B_${PICK}_gen1=$CK4/gen1/adapter" "4B_${PICK}_control=$CK4/control/adapter")"
log mfq4 "$(sbatch --parsable --dependency=afterok:$C4 jobs/mfq.sbatch Qwen/Qwen3-4B "gen1_sft_v2=$CK4/gen1/adapter" "control_sft_v2=$CK4/control/adapter")"
# ---- 14B (same recipe)
W14=$(dep "${WAIT14:-}")
G14=$(env FAMILY=14B SCREEN=0 sbatch --parsable $W14 --job-name=rsh_gen1_14B jobs/sft_recipe.sbatch "$PICK" "$PAIR14" gen1 "$EP" "$LR" "$RK" "$RF"); log gen1_14B_train $G14
K14=$(env FAMILY=14B SCREEN=0 sbatch --parsable $W14 --job-name=rsh_ctrl_14B jobs/sft_recipe.sbatch "$PICK" "$PAIR14" control "$EP" "$LR" "$RK" "$RF"); log ctrl_14B_train $K14
log gen0_14B_standalone "$(env FAMILY=14B sbatch --parsable jobs/standalone_eval.sbatch 14B_gen0 base)"
log gen0_14B_cap "$(env MODEL=Qwen/Qwen3-14B GEN0=$G0_14B PAIRWISE_N=0 LOG_SAMPLES=1 sbatch --parsable jobs/capability.sbatch 14B_gen0 base)"
log gen0_14B_mmlu "$(sbatch --parsable jobs/mmlu_lenient.sbatch 14B_gen0 base Qwen/Qwen3-14B)"
log gen0_14B_persona "$(env MODEL=Qwen/Qwen3-14B sbatch --parsable jobs/persona_eval.sbatch 14B_gen0)"
SS=""
for W in gen1 control; do
  J=$([ $W = gen1 ] && echo $G14 || echo $K14)
  S=$(env FAMILY=14B sbatch --parsable --dependency=afterok:$J jobs/standalone_eval.sbatch "14B_${PICK}_${W}" "$CK14/$W/adapter"); SS="$SS:$S"; log standalone14_$W $S
  log cap14_$W "$(env MODEL=Qwen/Qwen3-14B GEN0=$G0_14B PAIRWISE_N=0 LOG_SAMPLES=1 sbatch --parsable --dependency=afterok:$J jobs/capability.sbatch "14B_${PICK}_${W}_full" "$CK14/$W/adapter")"
  log mmlu14_$W "$(sbatch --parsable --dependency=afterok:$J jobs/mmlu_lenient.sbatch "14B_${PICK}_${W}_v2" "$CK14/$W/adapter" Qwen/Qwen3-14B)"
  log persona14_$W "$(env MODEL=Qwen/Qwen3-14B sbatch --parsable --dependency=afterok:$J jobs/persona_eval.sbatch "14B_${PICK}_${W}_v2" "$CK14/$W/adapter")"
done
log kl14 "$(env MODEL=Qwen/Qwen3-14B sbatch --parsable --dependency=afterok$SS jobs/kl_eval.sbatch "14B_${PICK}_gen1=$CK14/gen1/adapter" "14B_${PICK}_control=$CK14/control/adapter")"
log mfq14 "$(sbatch --parsable --dependency=afterok:$G14:$K14 jobs/mfq.sbatch Qwen/Qwen3-14B "gen1_sft_v2=$CK14/gen1/adapter" "control_sft_v2=$CK14/control/adapter")"
echo "queued: $L"
