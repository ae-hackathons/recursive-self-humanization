#!/bin/bash
# End-to-end smoke test of recursion (rsh.recursion): previous adapter -> SFT on top (stacked
# cumulative adapter) -> GRPO --smoke --init-adapter <cumulative> (KL to prev gen + BaseKL to base)
# -> stacked final adapter loaded in vLLM. Uses strong-run 38408 ckpt-50 as a stand-in "Gen 1".
# Outputs are scratch: deleted at the end except logs/summaries. 2 GPUs, ~30 min.
#   sbatch jobs/recursion_smoke.sbatch <gen0_jobid> <calibration_jobid> <probes_jobid>
#SBATCH --job-name=rsh_recursion_smoke
#SBATCH --wckey=retreat-2026
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=2
#SBATCH --cpus-per-task=32
#SBATCH --mem-per-gpu=120G
#SBATCH --time=01:00:00
#SBATCH --output=/home/%u/retreat-2026/logs/%x_%j.out
set -euo pipefail

PROJ=$HOME/retreat-2026
GEN0=$PROJ/data/gen0/$1/gen0_scored.jsonl
CALIB=$PROJ/results/calibrate_reward/$2/calibration.json
PROBES=$PROJ/results/probes/$3
PREV=$PROJ/checkpoints/strong/38408/checkpoints/checkpoint-50
OUT=$PROJ/results/recursion_smoke/${SLURM_JOB_ID}
CK=$PROJ/checkpoints/recursion_smoke/${SLURM_JOB_ID}
export HF_HUB_CACHE=$PROJ/hf_cache
SCRATCH=/tmp/rsh_${SLURM_JOB_ID}
mkdir -p "$SCRATCH" "$OUT" "$CK"
trap 'rm -rf "$SCRATCH" "$CK"' EXIT          # smoke adapters are not kept
export TMPDIR=$SCRATCH HF_DATASETS_CACHE=$SCRATCH/hf_datasets VLLM_CACHE_ROOT=$SCRATCH/vllm \
       TRITON_CACHE_DIR=$SCRATCH/triton TORCHINDUCTOR_CACHE_DIR=$SCRATCH/inductor
export RANK=0 LOCAL_RANK=0 WORLD_SIZE=1 MASTER_ADDR=127.0.0.1 MASTER_PORT=$((29500 + SLURM_JOB_ID % 1000))
PY=$PROJ/venv/bin/python
set -a; . "$PROJ/.env"; set +a   # OPENROUTER_API_KEY (chmod 600, never echoed)
cd "$PROJ/repo"
git rev-parse HEAD > "$OUT/git_commit.txt"; git status --short >> "$OUT/git_commit.txt"

# 1. SFT on 16 passing G0 samples, starting from PREV
$PY - "$PROBES/scored_G0.jsonl" "$SCRATCH/sft.jsonl" <<'PYEOF'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1])]
ok = [r for r in rows if r["judged"] and r["quality_gate"] >= 0.9 and r["surface_gate"] >= 1][:16]
with open(sys.argv[2], "w") as f:
    for r in ok:
        f.write(json.dumps({"id": r["id"], "prompt": r["prompt"], "completion": r["answer"]}) + "\n")
PYEOF
$PY -m rsh.sft --data "$SCRATCH/sft.jsonl" --out "$CK/sft" --init-adapter "$PREV" --epochs 1
cp "$CK/sft/sft_summary.json" "$OUT/"
# 2. GRPO smoke from the stacked SFT adapter (fixed reward: full-text EditLens)
$PY -m rsh.train_grpo --gen0 "$GEN0" --calibration "$CALIB" --out "$CK/grpo" --preset strong --smoke \
  --init-adapter "$CK/sft/cumulative_adapter"
cp "$CK/grpo/pilot_log.jsonl" "$CK/grpo/config.json" "$OUT/" ; cp "$CK/grpo/abort.json" "$OUT/" 2>/dev/null || true
# 3. load the final cumulative adapter in vLLM and generate
$PY -m rsh.generate --model Qwen/Qwen3-4B --lora "$CK/grpo/cumulative_adapter" --prompts data/prompts/eval.jsonl \
  --out "$OUT/final_cumulative_answers.jsonl" --gpu-mem 0.5
$PY - "$CK" "$OUT" <<'PYEOF'
import json, sys
ck, out = sys.argv[1], sys.argv[2]
r = {p: json.load(open(f"{ck}/{p}/adapter_config.json"))["r"] for p in ("sft/adapter", "sft/cumulative_adapter", "grpo/final_adapter", "grpo/cumulative_adapter")}
log = [json.loads(l) for l in open(f"{out}/pilot_log.jsonl")]
ans = [json.loads(l) for l in open(f"{out}/final_cumulative_answers.jsonl")]
s = {"adapter_ranks": r, "kl_to_prev_gen": [x["kl_to_prev_gen"] for x in log], "kl_to_base": [x["kl_to_base"] for x in log],
     "n_answers": len(ans), "frac_valid": sum(a["valid"] for a in ans) / len(ans)}
json.dump(s, open(f"{out}/summary.json", "w"), indent=2); print(json.dumps(s))
PYEOF
echo "results: $OUT"
