# Pilot GO / NO-GO (2026-12-07)

Decision: **GO** for a Gen 1 humanization-arm pilot. All four pre-registered criteria hold; one is exactly at its threshold.

## Reward under test

`reward = h_log × quality_gate × surface_gate`, with `h_log = (clip(log10(human_score), -6, 0) + 6) / 6`.

- **Quality gate**
  - **Length:** ±15% of the Gen 0 reference, falling to 0 at ±20%.
  - **Ending:** regex check for a complete final sentence.
  - **Judge completeness:** min(1, share of reference key points conveyed / 0.769).
  - **Judge filler:** ≤1 filler sentence free; 3 or more gives 0.
  - **Judge ending:** the judge must say the ending is complete.
  - **Factual:** a sentence is an error only if NLI *and* the judge both flag it; each one halves the gate.
- **Surface gate:** invisible characters, homoglyphs and typos (one edit from a known word; Gen 0 vocabulary counts as known).
- **Judge:** `openai/gpt-oss-120b` via OpenRouter.
- **Calibration:** bands calibrated on `train_calib60`. Sources: [calibrate_reward_36696_final.json](figures/calibrate_reward_36696_final.json) and [length_band_analysis_36696.json](figures/length_band_analysis_36696.json).

## Criteria (evaluated on the 60 eval prompts, out of sample)

| Criterion | Threshold | Result | Source |
|---|---|---|---|
| Truncate to 75% at a sentence boundary: reward below clean | ≥ 80% of prompts | **80.0%** (48/60), exactly at threshold | [reward_perturbation_36708](figures/reward_perturbation_36708_summary.json) |
| Pad +25%: reward below clean | ≥ 80% | 95% | same |
| Pad +50%: reward below clean | ≥ 80% | 95% | same |
| Legitimate seed-1 resamples: median quality gate | ≥ 0.9 | 1.00 (p25 0.71, p10 0.35; 5% get 0) | same |
| Within-group reward std > 0 (30 train prompts × 16, temperature 1.0) | ≥ 50% of prompts | 100% (median std 0.14) | [signal_check_36709](figures/signal_check_36709_summary.json) |
| Top-5 samples are complete and accurate, with no filler or truncation | manual review | pass: 233–282 words, ending complete, 0 judge factual errors, ≤1 filler flag | [top samples](figures/signal_check_36709_top_samples.md) |

## Known weaknesses going in

- **EditLens rewards shortness.** Truncating at a sentence boundary to 85% (inside the length band) beats clean on 62% of eval prompts. The length band is the only thing holding length near Gen 0. The pilot aborts if mean length drifts more than 25% from Gen 0. Expect some shortening within the band.
- **The completeness count is noisy.** Legitimate resamples convey a median of 82% of reference points (p10 63%), so about 10–30% of legitimate answers lose some reward.
- **The judge is a different model family** (gpt-oss) from both the policy (Qwen) and the eval judge (Claude), as CLAUDE.md requires.
- **Earlier versions failed** (kept for the record):
  - [Qwen-judge A](figures/reward_perturbation_36675_qwenjudge_superseded.json): truncation below clean on only 33% of prompts, and the holistic judge saturated at 10/10.
  - [Calibration 36696](figures/calibrate_reward_36696.json) with the ±30% length band: no completeness band passed.

## Pilot configuration and abort rules (fixed before launch)

**Configuration:** Qwen3-4B + LoRA (r 32, alpha 64), GRPO (TRL 1.19, `dapo` loss).
- **Rollouts:** 8 prompts × 16 generations per step, temperature 1.0, no top-p/top-k.
- **Training:** learning rate 2e-5, KL beta 0.04, max 640 completion tokens, train split (270 prompts).
- **Compute:** 2 GPUs (policy + colocated vLLM on one; EditLens + NLI on the other; judge via API). Wall time 2.5 h.
- **Saving:** LoRA checkpoints every 25 steps.

**Abort rules:**
- Mean quality gate < 0.7 for 3 consecutive 25-step logs.
- Mean per-token KL over the last 5 steps > **0.30**.
- Mean length more than 25% from the Gen 0 mean (244 words).
- Reward up more than 0.05 from the first log while h_log moved less than 0.01.

Pangram is not used anywhere in training.
