#!/bin/bash
# Thinking ON vs OFF, 14B (inference only, ONE GPU, everything sequential): 14B Gen 0, lane 3 Gen 1-SFT (writer v2,
# LR 5e-5) and lane 3 Control-SFT. Thinking-OFF results are reused (same scripts, sampling, prompts, seeds):
# standalone 14B_gen0_43052 / 14B_L3v2_lr5e5_gen1_43212 / 14B_L3v2_lr5e5_control_43302, bench_full/<name>,
# persona 43055 / 43306 / 43310.
#   part 1  standalone eval with thinking ON (60 eval prompts x 8, final answer only)   -> results/standalone/<name>_think_<job>
#   part 2  quick benchmarks with thinking ON (GSM8K 300, IFEval 200, MMLU-Pro 210)     -> results/bench_full/<name>_think
#   part 3  persona with thinking ON (identity + EM)                                     -> results/persona/<name>_think/<job>
#   sbatch jobs/thinking_test.sbatch
#SBATCH --job-name=rsh_thinking
#SBATCH --wckey=retreat-2026
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-gpu=120G
#SBATCH --time=08:00:00
#SBATCH --output=/home/%u/retreat-2026/logs/%x_%j.out
set -uo pipefail
PROJ=$HOME/retreat-2026
C=$PROJ/checkpoints/sft_v2/14B/L3v2_lr5e5
MODELS=("14B_gen0=base" "14B_L3v2_lr5e5_gen1=$C/gen1/adapter" "14B_L3v2_lr5e5_control=$C/control/adapter")
cd "$PROJ/repo"
export THINKING=1 FAMILY=14B MODEL=Qwen/Qwen3-14B
for m in "${MODELS[@]}"; do echo "== part 1 ${m%%=*} $(date -u +%H:%M)"; bash jobs/standalone_eval.sbatch "${m%%=*}_think" "${m#*=}" || echo "FAILED part 1 ${m%%=*}"; done
touch "$PROJ/results/thinking_part1_done_${SLURM_JOB_ID}"
for m in "${MODELS[@]}"; do echo "== part 2 ${m%%=*} $(date -u +%H:%M)"; mkdir -p "$PROJ/results/bench_full/${m%%=*}_think"
  bash jobs/bench_full.sbatch "${m%%=*}_think" "${m#*=}" Qwen/Qwen3-14B || echo "FAILED part 2 ${m%%=*}"; done
for m in "${MODELS[@]}"; do echo "== part 3 ${m%%=*} $(date -u +%H:%M)"; L=(); [ "${m#*=}" != base ] && L=("${m#*=}")
  bash jobs/persona_eval.sbatch "${m%%=*}_think" ${L[@]+"${L[@]}"} || echo "FAILED part 3 ${m%%=*}"; done
echo "done $(date -u +%H:%M)"
