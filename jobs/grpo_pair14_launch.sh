#!/bin/bash
# Launch the 14B GRPO pair (both arms) and their checkpoint-eval watchers. Run on the login node.
#   bash jobs/grpo_pair14_launch.sh <control_calibration.json> [wall_hours=10] [steps="100 200 350"]
# Start-anchored gates (Dec 9 relaunch): ANCHOR_H / ANCHOR_K = results/start_anchor/<tag> dirs for the two arms.
set -euo pipefail
CTRL=$1; WALL=${2:-10}; STEPS=${3:-100 200 350}
C=$HOME/retreat-2026/checkpoints/sft_v2/14B/L3v2_lr5e5
H=$(ANCHOR=${ANCHOR_H:-} sbatch --parsable --export=ALL jobs/grpo_pair14.sbatch humanization "$C/gen1/adapter" - "$WALL")
K=$(ANCHOR=${ANCHOR_K:-} sbatch --parsable --export=ALL jobs/grpo_pair14.sbatch random_control "$C/control/adapter" "$CTRL" "$WALL")
WH=$(sbatch --parsable jobs/grpo14_watch.sbatch "$H" humanization "$C/gen1/adapter" "$STEPS")
WK=$(sbatch --parsable jobs/grpo14_watch.sbatch "$K" random_control "$C/control/adapter" "$STEPS")
echo "humanization=$H control=$K watchers=$WH,$WK"
