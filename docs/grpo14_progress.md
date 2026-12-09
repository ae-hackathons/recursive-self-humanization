# 14B GRPO pair: progress (living document)

Data: `docs/figures/grpo14/`.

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

The control arm's step 100 is due about 1.5 h after the humanization arm's.
