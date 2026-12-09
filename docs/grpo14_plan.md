# 14B GRPO pair: plan (prepared 2026-12-09, NOT launched)

## Design

Both arms start from the lane 3 14B pair (writer route, writer v2, LR 5e-5), which passes the final acceptance rule and is capability-matched.

| | Humanization arm | Control arm |
|---|---|---|
| Starts from | Gen 1-SFT (`checkpoints/sft_v2/14B/L3v2_lr5e5/gen1`) | Control-SFT (`.../control`) |
| Human score in the reward | mean of EditLens-RoBERTa's and EditLens-3B's human scores (`rsh.reward.MEAN2`) | random-head detector on the EditLens base, quantile-mapped onto the same Gen 0 reward distribution (`rsh.control`, fit job 43522; mapped and target log10 human means both −2.507 on the 430 14B Gen 0 answers; Spearman with the real score −0.14) |
| Reward | h_log(human score) × gates | same |

**Gates (both arms):**

- 14B relative gates (`thresholds_14B.json`)
- judge fact check with the cost cascade
- soft length band 0.70:0.85:1.15:1.30 (full credit at 85–115% of Gen 0's length, zero beyond ±30%)
- repetition-loop gate: reward 0 if a sentence appears 3 or more times (final rule)

**Recipe (both arms), the strong preset:**

- LR 1e-4, β 0.01, temperature 1.1, LoRA r64
- 8 prompts × 16 completions per step on the 270 train prompts
- self-humanization boost off
- checkpoints every 50 steps
- abort rules: pass rate < 0.7 × first log, KL, length drift, reward rising while the human score is flat
- 10 h wall time

**GPUs per arm (4):**

- 2 for training: policy + colocated vLLM on GPU 0; detectors + NLI on GPU 1. The trainer is single-process, so more GPUs would not speed training up without a multi-GPU rewrite.
- 2 for checkpoint evals, run by `jobs/grpo14_watch.sbatch` as checkpoints appear.

**Dose-response checkpoints:** steps 100, 200, 350 and the final adapter. At each, for both arms:

- both detectors (full and length-matched), gates, loops, key points
- full CI benchmarks (GSM8K 1,319 / IFEval 500 / MMLU-Pro 504)
- pairwise vs Gen 0, MMLU-Pro strict/lenient
- persona/moral suite with SEs, MFQ-30
- KL to Gen 0

Each checkpoint is judged under the three acceptance readings, and arm-vs-arm at matched steps.

**Launch:** `bash jobs/grpo_pair14_launch.sh ~/retreat-2026/results/control_fit/43522/random_control.json`

## Expected throughput

Measured on comparable runs: run A 41181, Qwen3-14B base, same preset and GPU layout, median 61.6 s/step over 52 steps; run 40010, Qwen3-4B chat, 45.2 s/step over 395 steps. The second detector (EditLens-3B on 128 texts per step) adds a few seconds.

- **~65 s/step → about 50–55 steps per hour per arm**
- **≈ 500–550 steps in 10 h**, after about 15 min of start-up

## Expected OpenRouter cost

Measured judge cost per 25 steps: run A $0.64–0.67 (cascade on, 14–20% of samples skipped); run 40010 $0.90–1.00 (no cascade). A 14B chat policy with the cascade should sit between them, about $0.70–0.95 per 25 steps:

| Item | Cost |
|---|---|
| Training judge, per arm (500–550 steps) | $14–21 |
| Training judge, both arms | $28–42 |
| Checkpoint evals (4 checkpoints × 2 arms: Claude pairwise and persona judge, fact-check judge, MMLU extractor), about $0.6 each | ~$5 |
| **Total** | **about $33–47** |

Today's OpenRouter spend so far: $23.71 of the $80 cap.
