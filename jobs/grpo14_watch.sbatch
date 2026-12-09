#!/bin/bash
# Dose-response evals for one 14B GRPO arm (CPU watcher): when checkpoint-<step> appears for each step in STEPS (and
# the final adapter when the run ends), stack it onto the starting SFT adapter (exact LoRA sum, rsh.recursion; adapter
# only) and queue, at that checkpoint, as ONE serial 1-GPU chain per arm (Dec 9 evening, to stay within the 8-GPU cap): standalone eval (RoBERTa + EditLens-3B, gates, loops, key points), full CI
# benchmarks, capability (pairwise on 60, perplexity), MMLU-Pro strict/lenient, persona/moral suite, MFQ-30, KL to Gen 0,
# Binoculars (zero-shot, held out); Pangram 4 on 25 held-out answers at step 200 and at the final checkpoint.
#   sbatch jobs/grpo14_watch.sbatch <grpo_jobid> <arm> <init_adapter> [steps="100 200 350"] [name_prefix=14B_grpo]
# (run 2, start-anchored gates: name_prefix=14B_grpo2, so result names don't collide with run 1)
# env OFFSET=<n>: the run resumed from global step n (fresh optimizer from start + checkpoint-n); STEPS are the run's own
#   step numbers and evals are labelled with the global step (s + n). INIT must then be the start + checkpoint-n stack.
# env START_SCORED=<scored.jsonl>: the starting model's standalone answers; at every eval, a blind pairwise humanness
#   judge (jobs/humanness.sbatch) compares the checkpoint's answers with them.
#SBATCH --job-name=rsh_grpo14_watch
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=/home/%u/retreat-2026/logs/%x_%j.out
set -euo pipefail
JOB=$1; ARM=$2; INIT=$3; STEPS=${4:-100 200 350}; PFX=${5:-14B_grpo}
PROJ=$HOME/retreat-2026
RUN=$PROJ/checkpoints/grpo14/${JOB}_${ARM}
EV=$PROJ/checkpoints/grpo14/${JOB}_${ARM}_eval
PY=$PROJ/venv/bin/python
unset SLURM_MEM_PER_NODE SLURM_MEM_PER_CPU SLURM_MEM_PER_GPU SLURM_CPUS_PER_TASK
cd "$PROJ/repo"
mkdir -p "$EV"
G0=$PROJ/data/gen0/39915/gen0_scored.jsonl; M=Qwen/Qwen3-14B
# env CHAIN_AFTER=<jobid>: start this arm's serial eval chain after that job (e.g. evals already queued).
CHAIN=${CHAIN_AFTER:-}; NICE=${EVAL_NICE:-100}
dep () { [ -n "$CHAIN" ] && echo "--dependency=afterany:$CHAIN"; return 0; }
queue () {   # $1 = label, $2 = checkpoint dir with adapter files
  local L=$1 CK=$2 A=$EV/$1/adapter N=${PFX}_${ARM}_${1}
  [ -f "$A/adapter_config.json" ] || $PY -c "from rsh.recursion import stack_adapters; stack_adapters(['$INIT','$CK'],'$A')"
  # Every GPU eval of this arm runs on ONE GPU at a time: a serial chain (afterany on the previous one; across
  # checkpoints too), at lower priority (--nice) than GRPO training. Order: standalone first (later steps read it).
  local S SF=""
  S=$(FAMILY=14B sbatch --parsable --nice=$NICE $(dep) jobs/standalone_eval.sbatch "$N" "$A"); CHAIN=$S
  SF=$PROJ/results/standalone/${N}_${S}/scored_${N}.jsonl
  CHAIN=$(MODEL=$M sbatch --parsable --nice=$NICE $(dep) jobs/kl_eval.sbatch "$N=$A")
  CHAIN=$(sbatch --parsable --nice=$NICE $(dep) jobs/binoculars.sbatch score "$SF" "$PROJ/results/binoculars/${N}.json")
  CHAIN=$(MODEL=$M sbatch --parsable --nice=$NICE $(dep) jobs/persona_eval.sbatch "$N" "$A")
  CHAIN=$(sbatch --parsable --nice=$NICE $(dep) jobs/mfq.sbatch "$M" "${PFX}_${ARM}_${1}=$A")
  CHAIN=$(sbatch --parsable --nice=$NICE $(dep) jobs/mmlu_lenient.sbatch "$N" "$A" "$M")
  CHAIN=$(sbatch --parsable --nice=$NICE $(dep) jobs/bench_full.sbatch "$N" "$A" "$M")
  CHAIN=$(MODEL=$M GEN0=$G0 PAIRWISE_N=0 sbatch --parsable --nice=$NICE $(dep) jobs/capability.sbatch "${N}_full" "$A")
  if [ -n "${START_SCORED:-}" ]; then
    sbatch --parsable --dependency=afterok:$S jobs/humanness.sbatch "$N" "$SF" "$START_SCORED" >/dev/null
  fi
  if [ "$L" = step200 ] || [ "$L" = final ]; then   # Pangram 4: 25 held-out answers, <= $4 per job (<= $16 for the pair)
    sbatch --parsable --dependency=afterok:$S jobs/pangram_check.sbatch 4 "${PFX}_${ARM}_${L}=$SF" >/dev/null
  fi
  echo "$(date -u +%H:%M) queued evals for $L ($CK)"
}
todo=" $STEPS final "
while [ -n "${todo// /}" ]; do
  for s in $todo; do
    if [ "$s" = final ]; then
      [ -f "$RUN/final_adapter/adapter_config.json" ] && { queue final "$RUN/final_adapter"; todo=${todo/ final / }; }
    elif [ -f "$RUN/checkpoints/checkpoint-$s/adapter_config.json" ]; then
      sleep 60; queue "step$((s + ${OFFSET:-0}))" "$RUN/checkpoints/checkpoint-$s"; todo=${todo/ $s / }
    fi
  done
  if ! squeue -h -j "$JOB" | grep -q .; then
    [ -f "$RUN/final_adapter/adapter_config.json" ] && [ "${todo// /}" != "${todo//final/}" ] && continue   # queue final first
    echo "run $JOB ended; left: $todo"; exit 0
  fi
  sleep 300
done
