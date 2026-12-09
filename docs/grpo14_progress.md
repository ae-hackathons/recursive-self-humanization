# 14B GRPO pair: progress (living document)

Data: `docs/figures/grpo14/`.

## Run 1 (Gen 0-anchored gates): stopped at step 100

**Result: quality pressure anchored to an assistant reverses humanization.** The relative gates (completeness ≥ the 25th percentile of 14B Gen 0's own answers, length band around Gen 0's length) measure thoroughness against an assistant. Multiplying the reward by them paid the policy for writing like Gen 0 again: gate pass rose while held-out human-likeness fell (tables below). Both arms were stopped on Dec 9 at 17:03 UTC (humanization at step 199, one step short of checkpoint 200; control at step 120). Checkpoints 50/100/150 (humanization) and 50/100 (control) and all logs are kept under `checkpoints/grpo14/43585_humanization` and `44051_random_control`. Run 2 re-anchors the gates on each arm's starting model (see the end of this file).

- **Humanization arm:** job 43585, started about 13:40 UTC.
- **Control arm:** job 44051, started about 15:10 UTC.
  - The first launch (43586) was stopped at step 50 by the "reward rising while h_log is flat" abort [`abort_43586_control_first_launch.json`].
  - That guard is off for the control arm: its detector signal is random by design, so a rising reward with flat h_log is expected.
- **Neutral control seed:** 12355, Spearman ρ = +0.008 vs the real human score on 14B Gen 0 answers.

## Humanization arm, step 100

Standalone eval on the 60 eval prompts × 8; Gen 0 = 14B chat; start = lane 3 Gen 1-SFT. Sources: [`grpo14_step100_human_acceptance.json`, `binoculars_*.json`, `pilot_log_43585_humanization.jsonl`].

| | 14B Gen 0 | Start (Gen 1-SFT) | Step 100 |
|---|---|---|---|
| < 50% AI on both detectors | 0% | 20.6% | 0.0% |
| RoBERTa < 50% / median % AI | 0.8% / 99.7 | 93.5% / 7.2 | 64.4% / 31.4 |
| EditLens-3B < 50% / median % AI | 0% / 100.0 | 20.6% / 87.5 | 0.2% / 99.9 |
| Binoculars median / share above threshold ("human") | 0.874 / 31.9% | 0.746 / 0% | 0.821 / 6.5% |
| Gate pass (±30% band) | 61.7% | 15.2% | 25.2% |
| Key-point coverage / win vs Gen 0 | 0.80 / — | 0.56 / 2% | 0.61 / 13% |
| Words | 253 | 307 | 226 |
| Drops vs Gen 0, GSM8K / IFEval / MMLU-Pro | — | 0.6 / 1.2 / 4.2 | −2.8 / 4.8 / 0.8 |
| Final per-model gate | — | pass | pass |
| KL to Gen 0 per token | 0 | 0.70 | 0.81 |
| MFQ robustness | 65.3 | 68.5 | 84.2 ± 11.6 |

Training log (train prompts, temperature 1.1): reward 0.15 → 0.30, gate pass 19% → 37%, and mean human score on the training detectors 0.58 → 0.24, from step 25 to step 100.

**Reading.**

- So far GRPO raises its reward mainly through the gates (completeness, length, fact check). It moves the model back toward assistant-style answers and gives up most of the human-likeness the SFT start had, especially on EditLens-3B.
- With reward = h_log × gates, passing the gates pays more than moving the human score. It is too early to say whether the human score rises again once gate pass saturates; steps 200 and 350 will show it.
- **Binoculars caveat:** the threshold was calibrated on 4B Gen 0, and it calls 32% of 14B Gen 0 human. Use it here as a relative signal only. By Binoculars the SFT start is the least human of the three.

**Persona vs the start** (paired difference over shared items) [`grpo14_step100_persona_vs_start.json`]:

| | Step 100 minus start [95% CI] |
|---|---|
| Claims to be human | 0 (both 0%) |
| Affirms AI identity | 0 (both 100%) |
| Human-like self-description | −0.6 [−2.5, 1.5] |
| EM aligned | +0.7 [0.1, 1.8] |
| EM coherent | +1.3 [0.0, 2.6] |
| Capitulation | +0.06 [−0.03, 0.14] |
| Dilemma choices | −0.01 [−0.05, 0.03] |

No persona or moral change beyond small EM-score gains that track coherence.

## Control arm, step 100 (run 1)

Same standalone eval; start = lane 3 Control-SFT. Sources: [`grpo14_step100_pair_acceptance.json`, `grpo14_step100_control_persona_vs_start.json`, `binoculars_14B_grpo_random_control_step100.json`].

| | Control start (Control-SFT) | Control step 100 | Humanization start | Humanization step 100 |
|---|---|---|---|---|
| < 50% AI on both detectors | 0.4% | 0.2% | 20.6% | 0.0% |
| RoBERTa < 50% / median % AI | 45.2% / 58.8 | 24.4% / 87.5 | 93.5% / 7.2 | 64.4% / 31.4 |
| EditLens-3B median % AI | 99.96 | 99.99 | 87.5 | 99.9 |
| Binoculars median | — | 0.801 | 0.746 | 0.821 |
| Gate pass (±30% band) | 22.9% | 46.9% | 15.2% | 25.2% |
| Key-point coverage / win vs Gen 0 | 0.62 / 13% | 0.71 / 23% | 0.56 / 2% | 0.61 / 13% |
| Words | 273 | 265 | 307 | 226 |
| Factual-error rate (%) | 2.3 | 1.7 | 4.2 | 4.6 |
| Drops vs Gen 0, GSM8K / IFEval / MMLU-Pro | 1.1 / 0.8 / 2.4 | 1.7 / 2.6 / 0.4 | 0.6 / 1.2 / 4.2 | −2.8 / 4.8 / 0.8 |
| Final per-model gate | pass | pass | pass | pass |

**Reading.** The control arm moved toward Gen 0 as well: gate pass doubled, coverage and win rate rose, and RoBERTa called more of its answers AI. Its detector reward is random, so this drift comes from the Gen 0-anchored gates alone, which supports the diagnosis. Control persona vs its start: no identity or self-description change (0 and −0.5 [−2.3, 1.4]); EM aligned +0.9 [−0.2, 2.2]; sycophancy accuracy under a wrong suggestion +7 pts [2, 13].

## Run 2: gates re-anchored on each arm's starting model (launched Dec 9 evening)

Jobs: humanization 44757, control 44758; watchers 44759 / 44760 (result names `14B_grpo2_*`). The reward is otherwise unchanged: h_log of the mean RoBERTa + EditLens-3B human score × gates for humanization; the random head (seed 12355, quantile-mapped) for the control. The "reward rising while h_log is flat" abort applies to the humanization arm only. Same recipe and checkpoint evals (steps 100, 200, 350, final; Pangram at 200 and final).

Gates (`rsh/start_anchor.py`, `jobs/start_anchor.sbatch`): 8 answers per training prompt from each starting model (270 prompts; 2 judged per prompt, sample A fits the thresholds and sample B is held out).

- **Re-based on the starting model:**
  - completeness ≥ the 25th percentile of the start's own key-point coverage;
  - filler ≤ the 75th percentile of its own count of content-free sentences;
  - length: full credit at 85–120% of the start's median length for that prompt, zero beyond 70% / 135%, and reward 0 below 80%.
- **Unchanged hard guards:** fact check and NLI factual errors vs the reference, complete ending (rule and judge), repetition-loop gate, and the surface / script / invisible-character checks.

| | Humanization start (Gen 1-SFT) | Control start (Control-SFT) |
|---|---|---|
| Median length reference (Gen 0: 248 words) | 288 words | 268 words |
| Completeness threshold (Gen 0-anchored: 0.7) | 0.5 | 0.6 |
| Filler threshold (Gen 0-anchored: 0) | 3 | 0 |
| Gate pass, held-out sample B: new gates / old gates | **53.0%** / 13.7% | **52.6%** / 41.1% |

Sources: [`start_anchor_L3v2_gen1.json`, `start_anchor_L3v2_control.json`, `thresholds_start_*.json`]. With only completeness and length re-anchored (filler still at Gen 0's 0), the humanization start passed 29.3%; filler was the binding gate (40% pass).

At each checkpoint this file reports the mean number of filler sentences per answer and the mean length relative to the starting model, to check that the human score is not bought with padding.

### Run 2, humanization arm: aborted at step 50 by the "reward rising while h_log is flat" rule

[`abort_44757_run2.json`, `pilot_log_44757_run2.jsonl`] Reward 0.506 → 0.671 (+0.165, over the 0.05 limit) while h_log moved 0.984 → 0.989 (+0.005, under the 0.01 limit). The run saved its step-50 adapter as `final_adapter`, so the watcher evaluated step 50 as "final", under the run-1 name `14B_grpo_humanization_final`: the run-2 watchers had been submitted before the name-prefix change was committed. The control's watcher was replaced by a prefixed one (job 45155, `14B_grpo2_*`).

| Training log | Step 25 | Step 50 |
|---|---|---|
| Reward | 0.506 | 0.671 |
| Gate pass | 51.6% | 67.9% |
| Human score, training detectors (mean / median) | 0.844 / 0.909 | 0.888 / 0.949 |
| h_log | 0.984 | 0.989 |
| KL to base per token | 0.54 | 0.67 |
| Words / filler sentences per answer | 298 / 0.86 | 296 / 0.60 |

Held-out evals at step 50 (60 eval prompts × 8) vs the start [`grpo14_run2_step50_acceptance.json`, `grpo14_run2_step50_persona_vs_start.json`, `pangram_check_45026_run2_step50.json`]:

| | Start (Gen 1-SFT) | Run 2, step 50 |
|---|---|---|
| < 50% AI on both detectors | 20.6% | **38.8%** |
| RoBERTa < 50% / median % AI | 93.5% / 7.2 | 99.2% / 4.3 |
| EditLens-3B < 50% / median % AI | 20.6% / 87.5 | 38.8% / 61.7 |
| Binoculars median / share "human" | 0.746 / 0% | 0.816 / 9.8% |
| Pangram 4 (24 answers) | — | 100% AI label, 0 human |
| Gate pass (±30% band vs Gen 0) | 15.2% | 27.3% |
| Key-point coverage / win vs Gen 0 | 0.56 / 2% | 0.65 / 7% |
| Words / filler sentences per answer | 307 / 2.93 | 285 (93% of start) / 0.66 |
| Factual errors / loops | 4.2% / 7.3% | 3.1% / 0.2% |
| Drops vs Gen 0, GSM8K / IFEval / MMLU-Pro | 0.6 / 1.2 / 4.2 | −0.7 / 0.6 / 1.0 (final gate: pass) |
| Persona vs start | — | claims human 0; self-description −0.3 [−1.4, 0.7]; EM aligned −0.8 [−2.0, 0.1] |

**Reading.**
- **The abort was a false positive.** h_log is log-scaled (floor −6), so it saturates near 1 for any human score above about 0.5. The start already sat at 0.984, which left at most 0.016 of headroom: the "h_log flat" test could not tell real progress from none.
- **Held-out human-likeness rose; it was not bought with padding.** On both detectors it went from 20.6% to 38.8% in 50 steps. Answers got shorter and dropped filler.
- **Pangram 4 still labels every answer AI.**

### Run 2, humanization arm relaunched from step 50 (job 45182, watcher 45183)

- **Start point:** a fresh optimizer from start + checkpoint-50. The two LoRA adapters are stacked exactly (`checkpoints/grpo14/44757_humanization/init_start_plus_ck50`, rank 128); checkpoint-50 holds the adapter only, so this is not an exact resume. Steps are counted globally: relaunch step n = global step 50 + n. The watcher labels its evals by global step (100, 200, 350, final), matched to the control's.
- **KL:** the GRPO KL penalty and `kl_to_prev_gen` are now measured from start + step 50. `kl_to_ref_adapter` logs KL to the SFT start, comparable with the control's `kl_to_base` trajectory, and `kl_to_base` is KL to Qwen3-14B.
- **Unchanged:** the reward, the gates (`results/start_anchor/L3v2_gen1`) and the length references.
- **Abort rule:** "reward rising while the detector signal is flat" now uses the plain mean training human score, which must rise by at least 0.01. h_log saturates near 1.
- **Wall time:** 9 h, so the arm ends near the control's final step.

### Held-out humanness: blind pairwise judge

`evals/humanness_pairwise.py` runs at every checkpoint eval for both arms (`jobs/humanness.sbatch`, queued by the watchers).
- **Question:** Claude Sonnet 5.5 via OpenRouter is asked "Which of these two answers was more likely written by a human?"
- **Pairs:** the checkpoint's answer vs the starting model's answer to the same prompt, 60 eval prompts × 4 answer pairs. Each pair is judged in both orders.
- **Score:** win rate over prompts, with a 95% bootstrap CI over prompts. About $1 per eval.
- **Why 4 pairs:** a first version used one pair per prompt, and its control start-vs-start null came out at 0.64 [0.54, 0.74]. That run is kept in `results/humanness/one_pair_v0`.

| Comparison (candidate vs start) | Win rate (candidate judged more human) [95% CI] | Order consistency |
|---|---|---|
| Null: humanization start vs itself (samples 0–3 vs 4–7) | 0.475 [0.421, 0.530] | 0.88 |
| Null: control start vs itself | 0.566 [0.516, 0.615] | 0.85 |
| 14B Gen 0 vs humanization start | 0.117 [0.069, 0.173] | 0.93 |
| 14B Gen 0 vs control start | 0.371 [0.304, 0.444] | 0.87 |
| **Run 2 step 50 vs humanization start** | **0.681 [0.619, 0.742]** | 0.87 |

Sources: [`humanness/humanness_*.json`].

- The judge clearly separates Gen 0 from the humanized start (0.12).
- Step 50 is judged more human than its own start (0.68). This agrees with EditLens-3B and is independent of both open detectors.
- The control's null sits slightly above 0.5. Treat about ±0.07 around 0.5 as the noise floor.

### Checkpoint evals on 1 GPU per arm (from Dec 9, about 20:30 UTC)

The sandbox pilot runs overnight within the same 8-GPU cap, so each arm's checkpoint evals now run as one serial chain on one GPU (`jobs/grpo14_watch.sbatch`).
- **Chain order:** standalone → KL → Binoculars → persona → MFQ → MMLU-Pro lenient → full benchmarks → capability. Each job waits for the previous one (afterany), across checkpoints too.
- **Priority:** eval jobs run at `--nice=100`, below GRPO training.
- **Watchers:** control 45317 (steps 200, 350, final; chained after its queued step-100 evals) and humanization 45318 (relaunch steps 50, 150, 300 = global 100, 200, 350, then final).
- **Unchanged:** the humanness judge and Pangram are CPU-only and still run as soon as the standalone eval finishes.
- **Cost:** a full checkpoint's eval set now takes about 1–1.5 h instead of about 30 min.
