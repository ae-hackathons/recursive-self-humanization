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
