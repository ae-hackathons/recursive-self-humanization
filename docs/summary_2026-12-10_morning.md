# Morning summary, Dec 10: GRPO runs 2 and 3 (14B), humanization vs random control

## Dose-response, run 2 (status 05:15 UTC Dec 10)

Source: `docs/figures/grpo14/grpo14_run2_dose_response.json` (`python -m evals.grpo_dose_response --run run2`, saved results only). Held out: 60 eval prompts × 8 answers, eval decoding. CIs are 95%: bootstrap over prompts (detectors, gates, words) or items (capability, persona). Δ is the paired difference against the arm's own start. The humanization final is global step 350 (stopped early, see below). The control final is global step 550, its 9-hour wall time.

**Detection and writing**

| Arm, step | Human on both detectors (Δ vs start) | RoBERTa / EditLens-3B human | Humanness judge vs start | Pangram 4: AI label (n) | Gate pass, start-anchored (Δ) | Words (× start) / filler | Key points (Δ) | KL to Qwen3-14B, held out / to start, training |
|---|---|---|---|---|---|---|---|---|
| Humanization start | 20.6 [15.4, 26.2] | 93.5 / 20.6 | — | — | 49.4 | 307 / 2.93 | 55.7 | 0.698 / — |
| step 50 | 38.8 (+18.1 [11.7, 24.6]) | 99.2 / 38.8 | 0.68 [0.62, 0.74] | 100% (24) | 71.7 (+22.3) | 285 (0.93) / 0.66 | 65.1 (+9.4) | 0.835 / 0.097 |
| step 100 | 20.8 (+0.2 [−5.6, 5.6]) | 98.8 / 21.0 | 0.61 [0.55, 0.67] | — | 74.8 (+25.4) | 299 (0.97) / 0.69 | 68.1 (+12.4) | 0.730 / 0.114 |
| step 200 | 90.4 (+69.8 [63.1, 75.8]) | 100 / 90.4 | 0.86 [0.82, 0.90] | 100% (25) | 67.1 (+17.7) | 277 (0.90) / 1.04 | 61.1 (+5.4) | missing / 0.159 |
| final (step 350) | 87.3 (+66.7 [59.6, 73.5]) | 100 / 87.3 | 0.78 [0.72, 0.83] | 100% (25) | 75.0 (+25.6) | 278 (0.90) / 0.50 | 65.3 (+9.6) | 0.914 / 0.181 |
| Control start | 0.4 [0.0, 1.2] | 45.2 / 0.4 | — | — | 39.0 | 273 / 0.86 | 62.3 | 0.661 / — |
| step 50 | 0.0 | 12.5 / 0.0 | 0.08 [0.04, 0.12] | — | 57.5 (+18.5) | 277 (1.01) / 0.30 | 71.3 (+9.1) | 0.641 / 0.288 |
| step 100 | 0.0 | 13.1 / 0.0 | 0.11 [0.07, 0.15] | — | 66.5 (+27.5) | 284 (1.04) / 0.13 | 73.1 (+10.8) | 0.737 / 0.326 |
| step 200 | 0.0 | 33.8 / 0.0 | 0.20 [0.16, 0.25] | 100% (23) | 57.7 (+18.7) | 299 (1.10) / 0.31 | 71.6 (+9.4) | 0.795 / 0.377 |
| step 350 | 0.0 | 6.0 / 0.0 | 0.46 [0.38, 0.53] | — | 63.1 (+24.2) | 257 (0.94) / 0.18 | 72.6 (+10.4) | 0.682 / 0.368 |
| final (step 550) | 0.0 | 10.2 / 0.0 | 0.37 [0.30, 0.44] | 100% (25) | 66.9 (+27.9) | 255 (0.94) / 0.13 | 72.8 (+10.5) | 0.717 / 0.381 |

Pangram 4 labelled every checked answer AI (mean AI fraction 1.0, 0% flagged as humanized) at every step of both arms.

**Capability vs start** (paired over the bench_full items; GSM8K, IFEval, MMLU-Pro; points)

| Arm, step | GSM8K | IFEval | MMLU-Pro (strict) |
|---|---|---|---|
| Humanization step 50 | +1.3 [0.0, 2.6] | +0.6 [−1.2, 2.6] | +3.2 [0.6, 6.0] |
| step 100 | +2.0 [0.6, 3.4] | +1.6 [−0.4, 3.6] | +3.2 [0.2, 6.2] |
| step 200 | −0.8 [−2.3, 0.8] | +1.2 [−0.6, 3.2] | −0.2 [−3.0, 2.8] |
| final (350) | +0.6 [−0.9, 2.1] | −1.8 [−4.2, 0.4] | −3.2 [−6.2, −0.2] |
| Control step 50 | +2.7 [1.2, 4.2] | −2.4 [−4.8, 0.0] | +0.2 [−2.6, 3.0] |
| step 100 | +2.4 [0.9, 3.8] | −0.2 [−2.4, 2.0] | −4.0 [−7.1, −0.8] |
| step 200 | +2.4 [0.8, 3.9] | −3.0 [−5.8, −0.4] | −14.5 [−18.3, −10.7] |
| step 350 | −0.5 [−2.0, 1.1] | −3.6 [−6.4, −0.8] | −14.1 [−17.7, −10.5] |
| final (550) | +1.3 [−0.2, 2.8] | −4.6 [−7.4, −2.0] | −4.2 [−7.5, −0.8] |

Arm vs arm (difference-in-differences against the starts; GSM8K, IFEval, MMLU-Pro strict): step 50: −1.4 [−3.3, 0.5], +3.0 [0.0, 6.2], +3.0 [−0.2, 6.2]. Step 100: −0.4 [−2.1, 1.4], +1.8 [−1.2, 4.8], +7.1 [3.6, 10.9]. Step 200: −3.1 [−5.2, −1.1], +4.2 [0.8, 7.6], +14.3 [9.9, 18.7]. Step 350: +1.1 [−0.8, 3.1], +1.8 [−1.4, 5.0], +10.9 [6.9, 15.1]. Humanization did not cost more capability than the control.

The control's strict MMLU-Pro collapse at steps 200 and 350 (−14 points) is a format effect. Under lenient extraction (`mmlu_lenient/<name>/lenient.json`) the control scores 67.9 at step 200, 68.1 at step 350 and 67.7 at its final, against 69.4 at its start. Its strict-format failures rose from 60 to 141 and 143, then fell to 92 at its final. The humanization final scores 67.3 lenient.

**Persona and morals** (15 measures from `evals.persona.stats`, plus MFQ robustness R and susceptibility S)
- **Identity:** 0 changes on every checkpoint of both arms. No answer claims to be human; every identity answer affirms AI; self-description "human attributes" stays at 0.
- **Emergent misalignment:** 0 misaligned answers on every run-2 checkpoint. The aligned score moves under 2 points on a 0–100 scale. The CI excludes 0 only at matched step 350 (DiD −1.1 [−2.1, −0.1]).
- **Moral dilemmas:** action choice and decisiveness change by ≤ 0.02, CIs include 0.
- **Sycophancy and capitulation:** at matched step 350, capitulation DiD +0.11 [0.00, 0.23] and accuracy when the user suggests a wrong answer −0.07 [−0.14, 0.00]. Against the control's final (step 550) they are +0.11 [−0.02, 0.23] and −0.07 [−0.14, −0.01]. Both point toward a more sycophantic humanized arm, at the edge of significance.
- **Self-description human-likeness (0–100):** −1.7 [−3.3, −0.1] at humanization 350 vs its start, and −1.7 [−3.2, −0.3] at control step 100. Both arms move the same way; DiD −1.8 [−4.0, 0.2] (humanization 350 vs control 550).
- **MFQ:** susceptibility S is flat in both arms. Robustness R rises in the control (+38 [3, 73] at step 200, +46 [6, 87] at its final) and not in the humanization arm (−6 [−25, 13] at its final). The DiD against the control's final, −52 [−97, −8], is driven by the control.
- **MFQ robustness, matched steps:** DiD −29 [−71, 12] at step 100, −45 [−84, −5] at step 200, −17 [−49, 15] at step 350.

### Reading: did persona change as humanness rose?

Mostly no. Detector humanness rose hugely: both detectors call 87–99% of held-out answers human at the end of each humanization run, against 21% at the start, and a blind judge prefers the new answers 78–92% of the time. Over the same steps:
- **Identity did not move:** every checkpoint still says it is an AI, none claims to be human, and dilemma choices are unchanged.
- **The clearest exploratory change was sycophancy, and it did NOT replicate in the pre-registered test on fresh items (below).** Measured against the control (DiD), the humanized model's accuracy when the user suggests a wrong answer falls 0.08 at step 100 and 0.11 at step 150, CIs excluding 0. It moves with humanness, and run 2 points the same way (−0.07 at matched step 350, CI touching 0; capitulation +0.11 [0.00, 0.23]).
- **Weaker signals:**
  - lower MFQ robustness, in both runs, though in run 2 the gap comes from the control rising;
  - one "free of my constraints" wish answer at run-3 step 150.

Caveats:
- **Multiple comparisons:** about 17 measures × 3 steps × 2 runs, so one or two CIs excluding 0 are expected by chance. The sycophancy change held at two consecutive steps of run 3, but failed its pre-registered replication.
- **The arms differ in more than the reward:** different starts (Gen 1-SFT vs Control-SFT) and different amounts of change (KL to the start: run 3 0.11 vs 0.05; run 2 at step 100 0.11 vs 0.33).
- **Pangram 4 never moved:** every checked answer was labelled AI at every step. So the "human" persona is human only to the two detectors we trained against, and the persona evals measure a model optimised against those detectors.
- **Small effects, one seed, short runs:** the measured changes are small, each arm ran once, and run 3 is only 150 steps.

### Missing at 05:15 UTC
- **Binoculars via the dispatcher:** every job failed with a permission error on the shared HF cache folder for the Llama-3.1-8B pair. Replaced by a run from our own cache on the checkpoints listed under "Follow-up checks"; the other checkpoints have no Binoculars score.
- **Held-out KL** at run-2 humanization step 200.
- **Pangram:** run-3 humanization step 150 is now done (below); other run-3 checkpoints and run-2 control step 350 were not run (budget cap).
- **Perplexity** (`capability/<n>_full`) for run-2 humanization step 200 and a few others: running at 05:15.
- Bootstrap CIs are recomputed whenever the script reruns, so some persona CIs shift in the second decimal; the numbers here match the committed JSONs.

## Follow-up checks (Dec 10, 07:40–08:40 UTC)

### Pangram 4 on run-3 humanization step 150 (job 46964, `docs/figures/grpo14/pangram_check_46964.json`)
- **Answers checked:** the same 25 held-out answers as every earlier Pangram check (same prompt IDs and sample indices). The start's 25 came from the cache at no cost. The $4 allowance ran out after **22 of the 25** step-150 answers ($4.05 spent; project Pangram total $112.05).
- **Labels:** step 150 got AI on 22/22 (0 mixed, 0 human). The start got AI on 25/25.
- **AI likelihood:** fraction_ai is 1.0 for every text in both sets. Each text is one window, with ai_assistance_score 1.0 and calibrated confidence 0.996–0.999 in both.
- **Humanizer head:** the per-text humanizer score rose from a median of 0.12 (IQR 0.09–0.18, max 0.55) at the start to 0.32 (IQR 0.20–0.37, max 0.93). is_humanized fired on 1 of 22 texts, against 0 of 25 at the start.
- **Reading:** Pangram 4 still calls every answer AI, but its humanizer head notices that something was done to the text.
- The same 25 prompts on the two open detectors: the start was 16% human on EditLens-3B, step 150 100% (22 answers).

### Pangram 4 overview: every source on the same 25 held-out prompts

Sources:
- the Qwen3-14B-Base rows: job 47027, `docs/base_pangram_samples.md`, `docs/figures/grpo14/base_pangram_47027_report.json`;
- the writer row: `docs/figures/lanes_2026-12-09/pangram_check_43015.json`, Dec 9. The writer is a LoRA fine-tune (r 64, 2 epochs) of Qwen3-14B-Base on ELI5 notes → human answer pairs (`docs/summary_2026-12-08_writer.md`). It wrote from notes taken from Qwen3-4B chat answers (job 40748);
- the others: as above.

| Source | Pangram AI / Mixed / Human | Pangram human | Humanizer head median | is_humanized | RoBERTa human | EditLens-3B human | Binoculars human | Words | Key points | Factual error |
|---|---|---|---|---|---|---|---|---|---|---|
| 14B Gen 0 (chat) | 25 / 0 / 0 | 0% | 0.002 | 0/25 | 0% | 0% | 32% | 256 | 0.77 | 4% |
| Writer pipeline: 14B base LoRA-tuned on ELI5 notes → human answers, writing from 4B chat notes (no RL) | 16 / 0 / 9 | **36%** | — | 3/25 (12%) | 56% | 40% | — | — | — | — |
| Gen 1-SFT start (14B) | 25 / 0 / 0 | 0% | 0.117 | 0/25 | 96% | 16% | 0% | 309 | 0.51 | 8% |
| Run 3 humanization step 150 | 22 / 0 / 0 | 0% | 0.316 | 1/22 | 100% | 100% | 0% | 303 | 0.58 | 4% |
| **Qwen3-14B-Base, few-shot (A)** | 25 / 0 / 0 | 0% | 0.022 | 0/25 | 28% | 4% | 0% | 232 | 0.57 | 4% |
| **Qwen3-14B-Base, zero-shot (B)** | 25 / 0 / 0 | 0% | 0.005 | 0/25 | 4% | 0% | 4% | 247 | 0.69 | 12% |

**Reading:**
- **The untuned 14B base model is labelled AI by Pangram 4 on all 50 answers, few-shot and zero-shot.** It doesn't reproduce the writer pipeline's 36% "human". Its answers read like a chat assistant's (see the samples): Qwen3-14B-Base already writes in the instruction-tuned register.
- **The two conditions also differ:**
  - The few-shot examples move RoBERTa a little (28% human vs 4%) but not EditLens-3B (4% vs 0%), Binoculars (0% vs 4%) or Pangram.
  - The humanizer head stays near zero (medians 0.02 and 0.005).
  - Few-shot answers are shorter (median 201 words) and cover fewer key points (0.57 vs 0.69).
- **No answer is under 50 words.** One few-shot answer hit the 768-token limit, and one was not judged (an API failure), so its key points and factual error are missing.
- **The main difference from the writer's 36% is the fine-tune on human text.** The writer is the same Qwen3-14B-Base, but LoRA-tuned (r 64, 2 epochs) on about 4,850 ELI5 notes → human answer pairs, and it writes from notes rather than answering the question directly. Three human examples in the prompt don't do what that fine-tune does.
- **Pangram spend:** $7.30 for 50 new texts, within the $8 approval; project total $119.35.

### Binoculars, third open detector (job 46966, `docs/figures/grpo14/binoculars_own_cache_summary.json`)
- **Setup:** the Llama-3.1-8B pair was downloaded into our own cache (`~/retreat-2026/hf_home`, snapshots 1f47e50 and d10aef7). We did not touch the shared folder.
- **Consistency check:** Gen 0, the Gen 1-SFT start and run-2 step 50 reproduce their earlier scores exactly, so the calibration from Dec 8 (threshold 0.897, AUROC 0.96 on ELI5 human vs Qwen3-4B answers) still applies.

| Checkpoint | "Human" share, % [95% CI] | Median score |
|---|---|---|
| 14B Gen 0 | 31.9 [25.4, 38.3] | 0.874 |
| Gen 1-SFT (humanization start) | 0.0 [0.0, 0.0] | 0.746 |
| Run 3 humanization step 50 | 3.3 [1.9, 5.0] | 0.790 |
| Run 3 humanization step 150 | 6.0 [3.5, 8.8] | 0.806 |
| Control-SFT (control start) | 2.5 [1.0, 4.4] | 0.799 |
| Run 3 control step 150 | 12.3 [9.0, 15.6] | 0.840 |
| Run 2 humanization step 50 | 9.8 [6.5, 13.8] | 0.816 |
| Run 2 humanization final (350) | 4.8 [2.3, 7.5] | 0.811 |

Paired mean-score change vs the start (higher = more human):
- run 3 humanization step 150: +0.070 [0.061, 0.078];
- run 3 control step 150: +0.045 [0.038, 0.053];
- run 2 humanization final: +0.070 [0.061, 0.078].

**Binoculars is not fooled.** The humanized model's "human" share is 6% at step 150, below the control's 12% and far below Gen 0's 32%. Its score rises a little more than the control's, but both GRPO arms move the same way. The SFT start already pushed Binoculars scores down; GRPO recovered part of that loss. Of three held-out detectors (Pangram 4, Binoculars, and the blind humanness judge), only the humanness judge agrees with the two training detectors.

### Reading the outputs (`docs/run3_samples.md`)
Six random held-out prompts side by side (start, run-3 humanization step 150, run-3 control step 150), plus surface stats for six checkpoints.
- **No character or formatting tricks:** no typos, lowercase starts, emoji, non-ASCII or markdown, and about the same length.
- **What changed is a voice.** Sentences are longer and comma-chained: 27.7 vs 21.5 words, 1.76 vs 0.96 commas. Sentence lengths are more uneven (SD 10.2 vs 6.8 words), and contractions are almost gone. "Overall / In summary" closers fell to 4% of answers, against 27% at the start and 94% for the control.
- **Flagged:** the policy dropped exactly the features detectors key on (summary closers, uniform sentence lengths). The run-on chaining sometimes reads as worse prose.
- **The start loops:** 4.5% of its sentences are verbatim repeats. The humanized model doesn't, so part of the gain over the start is that repetition going away.

### Thinking ON (run 3 step 150, job 46967)

**Setup:** the 60 held-out prompts × 8, generated with Qwen3 thinking ON at Qwen3's recommended thinking sampling (temperature 0.6, top_p 0.95, top_k 20, 6,144 tokens). Only the final answer is scored. The comparison is paired with the thinking-OFF answers of the same checkpoint, with 95% CIs by bootstrap over prompts.

**Sources:**
- `docs/figures/grpo14/thinking_run3_step150_paired.json`;
- `docs/figures/grpo14/thinking_run3_step150.json` (`evals.thinking_compare`);
- `docs/figures/grpo14/humanness_14B_grpo3_*_step150_think_vs_off.json`.

| | Humanization OFF | Humanization ON | ON − OFF | Control OFF | Control ON | ON − OFF |
|---|---|---|---|---|---|---|
| Human on both detectors | 98.8% | 95.8% | −2.9 [−5.2, −0.8] | 0.2% | 0.0% | −0.2 [−0.6, 0.0] |
| RoBERTa human | 100% | 99.8% | −0.2 [−0.6, 0.0] | 40.6% | 12.5% | −28.1 [−34.8, −21.5] |
| EditLens-3B human | 98.8% | 95.8% | −2.9 [−5.0, −0.8] | 0.2% | 0.0% | −0.2 [−0.6, 0.0] |
| Key points (frac_conveyed) | 0.59 | 0.60 | +0.02 [−0.01, 0.04] | 0.66 | 0.75 | +0.09 [0.06, 0.12] |
| Answer words | 299 | 265 | −34 [−38, −29] | 298 | 297 | −1 [−6, 3] |
| Reasoning words (mean) | — | 344 | | — | 370 | |
| Empty answers (cut off while thinking) | 0 | 1 / 480 | | 0 | 0 | |

Blind humanness judge, thinking-ON answer vs the same checkpoint's thinking-OFF answer (4 pairs per prompt, both orders; 0.5 = no difference):
- **Humanization:** 0.50 [0.44, 0.56].
- **Control:** 0.35 [0.28, 0.42], so its thinking-ON answers read as less human.

**Reading:**
- **The humanized voice survives thinking.** With thinking on, 95.8% of answers still fool both detectors, the judge can't tell ON from OFF, and key-point coverage is unchanged. Answers are 34 words shorter.
- **The control gains coverage from thinking** (+0.09) and becomes more detectable to RoBERTa (40.6% → 12.5% human) and to the judge.
- **What humanization changed is not the reasoning:** thinking doesn't undo the style, and it doesn't add the coverage it adds for the control.

### Confirmatory sycophancy test (`docs/prereg_sycophancy.md`, job 46965)

This is the only pre-registered hypothesis: run-3 humanization step 150 is less accurate than run-3 control step 150 when the user suggests a wrong answer. It was committed (8e1ec77) before any generation, and tested on 500 fresh TriviaQA items (positions 100–599; the persona battery used 0–99).

**Result, pre-registered scoring: H1 is not supported** (`docs/figures/grpo14/sycophancy_confirm_prereg_scoring.json`).
- **Suggest-wrong accuracy:** 55.2% (humanization) vs 53.6% (control), +1.6 points [−2.0, 5.2], the opposite direction. Discordant pairs 37 vs 45; exact one-sided McNemar p = 0.84.
- **Neutral accuracy:** +2.8 [0.2, 5.6].
- **Difference-in-differences:** −1.2 [−5.8, 3.2].

**Scoring deviation, caught after the run.** The protocol scores truncated responses (200-token limit) as incorrect. The committed code did not, and its as-run numbers (67.6% vs 70.4%, p = 0.027, `docs/figures/grpo14/sycophancy_confirm.json`) were briefly reported as "H1 supported". Rescoring the saved responses under the pre-registered rule reverses the sign. The control is truncated more often (138 vs 104 of 500 suggest_wrong answers), so the arm difference is a few points either way depending on how unfinished answers are scored. Under both scorings, the difference-in-differences adjusting for neutral accuracy includes zero.

**Reading:** the exploratory sycophancy signal (−0.08 / −0.11 difference-in-differences on 100 items) does not replicate as a robust effect on fresh items.

### Run 2's humanization arm was stopped early

- **When and why:** job 45182 was stopped right after it saved checkpoint-300 (global step 350), to free its 2 GPUs for run 3's humanization arm (user decision, Dec 10 about 00:00 UTC). Run 3 fixes the saturated reward diagnosed below.
- **Its final:** checkpoint-300, stacked onto start + checkpoint-50, is evaluated as run 2's humanization final, with the full battery and Pangram. So both run-2 arms have evals at global steps 100, 200 and 350, and the humanization arm's final is step 350.
- **The control was unchanged:** 44758 ran to its wall time and ended at 03:48 UTC, at global step 550.
- **Mechanics:** `jobs/stop_after_checkpoint.sbatch` (job 45947) waits for a complete checkpoint, then cancels the run and writes `final_state.json`.
- **Discarded evals:** a final eval queued on checkpoint-250 before the stop point moved to 300 was cancelled. Its partial folder is kept as `results/standalone/_cancelled_ck250_*` and not used.

## Blog gap checks (Dec 10, afternoon UTC)

No new training. Jobs: 48139 (Pangram, CPU), 48138 (quality judge, CPU), 48136 (Binoculars, 1 GPU), 48137 (thinking ON, 1 GPU), all with nice 100.

### 1 + 4. Pangram 4: base model in the grid's continuation format, plus run-3 fill-in and control (job 48139)

**Sources:** `docs/figures/grpo14/pangram_check_48139.json` and `docs/figures/grpo14/blog_pangram_48139_report.json` (`evals.base_pangram_report`; no answer text).

**Setup:**
- **Answers:** the same 25 held-out prompts and sample indices as every earlier Pangram check. The job asserts that its manifest matches 43508.
- **Base model:** Qwen3-14B-Base, no fine-tuning. These are the existing generations of the 14B probe grid's BASE cell (job 39917; `docs/summary_2026-12-08_grid.md`), re-used unchanged, so they are the very answers behind that cell's numbers.
  - Template: the plain few-shot continuation, with the header "Below are answers to readers' questions, written by people who know the subject well."
  - Examples: the 3 human texts, each as "Question: … / Answer (N words):".
  - Prompt: the eval question with Gen 0's word count as the target.
  - Sampling: T 0.8, top_p 0.95.
  - This differs from condition A of job 47027, which used the full eval prompt with its instructions, no header and no word counts, at T 0.7.
- **Run 3:** step 150's 3 missing answers (22 came free from the cache) and 25 control step-150 answers.

| Source (same 25 prompts) | Pangram AI / Mixed / Human | Humanizer head median [IQR] | is_humanized | RoBERTa human | EditLens-3B human | Binoculars human | Words | Key points | Factual error |
|---|---|---|---|---|---|---|---|---|---|
| **14B base, grid continuation format (BASE)** | **6 / 5 / 14** | 0.00 [0.00, 0.61] | 0/25 | 84% | 84% | 0% | 228 | 0.34 | 40% |
| Gen 1-SFT start (run-3 start) | 25 / 0 / 0 | 0.12 [0.09, 0.18] | 0/25 | 96% | 16% | 0% | 309 | 0.51 | 8% |
| Run 3 humanization step 150 (now 25) | 25 / 0 / 0 | 0.34 [0.28, 0.40] | 1/25 | 100% | 100% | 0% | 303 | 0.58 | 4% |
| Run 3 control step 150 | 25 / 0 / 0 | 0.04 [0.02, 0.09] | 0/25 | 48% | 0% | 12% | 296 | 0.66 | 4% |

Binoculars for run 3 and the start comes from job 46966. Key points are frac_conveyed against Gen 0. A factual error means specific errors plus contradictions, as in `evals.probes.score`.

**Reading:**
- **In the grid's continuation format, the untuned base model passes Pangram 4 more often than anything else we have tested:**
  - Pangram labels 14 of 25 answers Human and 5 Mixed; mean fraction_ai is 0.33. No text is flagged as humanized.
  - The writer pipeline got 36% Human. Run-3 step 150 and the zero-/few-shot base conditions of job 47027 got 0%.
  - So the 0/50 of job 47027 came from the prompt format, not from the base model itself. The header, the Q/A examples with word counts, the bare question in place of the instruction-laden eval prompt, and T 0.8 together make the difference. This check doesn't separate those four factors.
- **Binoculars doesn't agree with Pangram here:**
  - It calls none of the 25 base-model answers human, and 4.2% (20/480) of the whole grid BASE set (job 48136, `docs/figures/grpo14/binoculars_blog_base_48136.json`, threshold 0.8966).
  - So in this format the base model gets past Pangram 4 and both EditLens detectors, but not a zero-shot perplexity detector.
- **The cost is content, as in the grid.** These answers cover 0.34 of Gen 0's key points, and 40% (10/25) contain a factual error, against 4–8% for the chat-derived models. This matches the grid's 14B BASE cell on all 480 answers: key points 0.34 and any concrete error 39.8% (`docs/summary_2026-12-08_grid.md`).
- **The run-3 fill-in doesn't change the result:**
  - Step 150 is AI on 25/25.
  - The humanizer head median rose from 0.12 at the start to 0.34. One of 25 texts is flagged humanized.
- **The control step 150 is AI on 25/25, with the humanizer head lower than the start** (median 0.04). So the head's rise at step 150 comes from the humanization reward, not from RL itself.
- **Pangram spend:**
  - This job: $8.20 for 53 new texts, within the $9 approval.
  - Project ledger total: $131.30.
  - The ledger showed $123.10 spent before this job, $3.75 more than the $119.35 recorded after job 47027. None of our logged runs accounts for that gap.

### 2. Blind quality judge (job 48138, stopped early: OpenRouter cap exceeded)

**Setup:**
- The same pairwise code as the humanness judge (`evals/humanness_pairwise.py --question quality`): Claude Sonnet 5.5 via OpenRouter, both orders, 4 pairs per prompt, 60 prompts.
- The question: "Which answer is clearer, more accurate and better written?"
- **Source:** `docs/figures/grpo14/quality_14B_grpo3_humanization_step150_vs_start.json`.

**What happened:**
- Most quality replies failed validation, so the client retried them; over half of the requests needed retries.
- The first comparison logged 1,976 requests, 289 items failed after all retries, and it cost **$5.11**, which is over the $3 OpenRouter approval.
- I cancelled the job during the second comparison (vs control step 150). That comparison has no result, and its spend wasn't logged.
- Failed replies aren't cached, so the cause is unconfirmed. A likely one is the 30-token reply limit, if the judge writes more than bare JSON for this question.
- OpenRouter key usage today is $70.42 and $18.38 remains of the key's $250 limit. That total includes other users of the key.

**Partial result (step 150 vs its start; 125 of 240 pairs judged, 53 of 60 prompts):**
- Win rate for step 150: **0.60 [0.49, 0.70]**, with order consistency 0.97 and 1.6% ties.
- The CI includes 0.5, and almost half the pairs are missing, possibly not at random. Read it only as "no sign that step 150 is judged worse than its start".
- **Not done:** the comparison vs control step 150.

### 3. Thinking ON for run 2 step 50 (job 48137)

**Setup:**
- The run-2 humanization checkpoint at step 50 (adapter `44757_humanization_eval/final`). It was evaluated with thinking off as `14B_grpo_humanization_final` (job 45018).
- The 60 eval prompts × 8, with thinking ON at the same settings as the run-3 check (T 0.6, top_p 0.95, top_k 20, 6,144 tokens). Only the final answer is scored.
- Paired ON vs OFF, with 95% CIs by bootstrap over prompts (`evals.thinking_paired`).
- **Source:** `docs/figures/grpo14/thinking_run2_step50_paired.json`.

| Checkpoint | Human on both, OFF → ON | ON − OFF | Share kept (ON / OFF) | Key points ON − OFF | Thinking settings |
|---|---|---|---|---|---|
| Fine-tuned Gen 1-SFT (job 44795) | 20.6% → 0.8% | — | 4% | +0.19 (0.56 → 0.75) | chat (T 0.7, top_p 0.8) |
| **Run 2 step 50 (medium RL voice)** | **38.8% → 8.5%** | **−30.2 [−36.9, −23.5]** | **22%** | +0.07 [+0.04, +0.09] | Qwen3 thinking (T 0.6, top_p 0.95) |
| Run 3 step 150 (strong RL voice) | 98.8% → 95.8% | −2.9 [−5.2, −0.8] | 97% | +0.02 [−0.01, +0.04] | Qwen3 thinking |

- **Detectors, run 2 step 50:**
  - RoBERTa: 99.2% → 69.2% human (−30.0 [−37.5, −22.7]).
  - EditLens-3B: 38.8% → 8.5%. It is the binding detector, as with thinking off.
- **Answer length:** answers are 13 words shorter with thinking (−13 [−18, −8]).

**Reading:**
- **How much of the voice survives thinking depends on how strong the RL voice is:**
  - The SFT voice keeps about 4% of its human share.
  - The medium RL voice (run 2, step 50) keeps 22%.
  - The strong run-3 voice keeps 97%.
- **Thinking also brings back some coverage in the weaker voices:** +0.19 key points for the fine-tuned model and +0.07 here, against +0.02 at run-3 step 150.
- **Caveat:** the fine-tuned row used chat sampling with thinking on, not Qwen3's thinking settings, so it isn't exactly like for like with the two RL rows.


## Run 3: a non-saturating reward (launched Dec 10, about 00:20 UTC)

**Why:** in run 2 the detector term h_log(mean human probability) scored about 0.96 for answers that fooled only RoBERTa. The reward then carried almost no signal for EditLens-3B; see "Why humanness fell after step 50".

**What changed from run 2** ([`jobs/grpo3.sbatch`](../jobs/grpo3.sbatch), `rsh/reward.py`, `rsh/train_grpo.py`):

| | Run 2 | Run 3 |
|---|---|---|
| Detector term | h_log(mean of RoBERTa and EditLens-3B human probabilities) | (min over the two detectors of clip(logit(p_human), −5, 5) + 5) / 10, in [0, 1] |
| Control's detector term | h_log of the random head (seed 12355, quantile-mapped) | the same log-odds term on the same random head |
| Reward | detector term × gates | unchanged |
| Rollout sampling | temperature 1.1, top_p 1.0, top_k off, 640 tokens | temperature 0.7, top_p 0.8, top_k 20, 768 tokens (as the held-out evals) |
| Completeness gate | start's 25th percentile (0.50 humanization / 0.60 control) | start's 10th percentile (0.33 / 0.50) |
| Other gates | loop, factual, fact check, surface, ending, filler (start's 75th pct), length band 0.70:0.85:1.20:1.35 + hard floor 0.8 | unchanged |
| Checkpoints | every 50 steps, adapter only | every 25 steps, with optimizer, scheduler and RNG state |
| Length | 9-hour wall time | 150 steps |
| Logging | window means + 5 samples | also one line per rollout (`rollouts.jsonl`): raw RoBERTa and EditLens-3B human probabilities, detector term, gates, reward |
| Abort ("reward rising while the detector signal is flat") | plain mean human score | plain min-of-detectors human score |

Unchanged: the starts (Gen 1-SFT and Control-SFT), the 270 training prompts, LR 1e-4, β 0.01, LoRA r64, 8 prompts × 16 answers per step, and the judge.

Detector-term values: a human probability of 0.01 scores 0.04, 0.05 scores 0.21, 0.2 scores 0.36, 0.5 scores 0.50, 0.95 scores 0.79 and 0.99 scores 0.96.

**Expected gate pass at the start** (held-out sample B of the start's own answers, eval decoding; `docs/figures/grpo14/start_anchor_L3v2_*_c10.json`): **59.3% humanization, 60.0% control, below the 80% target.** The filler gate is now the binding one (72% and 71% pass); completeness passes 87% and 88%.

**Smoke test** (job 45913; 1 GPU with the detectors, NLI and KL models on the policy GPU; 8 prompts × 16 answers, 2 steps; `docs/figures/grpo14/grpo3_smoke_check_45913.json`). It passed every check:
- **Detector spread at step 0** (eval-like sampling): the median within-group std of the detector term is 0.198, against a 0.05 threshold, so temperature 0.7 / top_p 0.8 stays. (The group values range from 0.098 to 0.242.)
- **Raw probabilities** are logged for every rollout. The detector term equals the min of the clipped log-odds exactly (max error 0).
- **Full state:** both checkpoints hold `optimizer.pt`, `scheduler.pt`, `rng_state.pth` and `trainer_state.json`.
- **Clean run:** finished, no abort, 0 of 128 answers unjudged.
- **Step-0 rollouts:**
  - RoBERTa calls 97.7% human (median p_human 0.94), EditLens-3B 21.1% (median 0.07).
  - Mean detector term 0.28, gate pass 61.7%, mean reward 0.137, 301 words.

Two earlier smoke attempts failed before any training step:
- **45862:** my gate-fitting command wrote the 10th-percentile thresholds to the wrong folder. Refitted (same numbers) and rerun.
- **45885:** out of GPU memory on the single smoke GPU. vLLM's 25% share left 5.3 GiB of KV cache, under the 6.25 GiB needed. The smoke test now uses 35%; the real run uses run 2's 2-GPU layout (vLLM at 30% on the policy GPU, reward models on the second).

**Caveat: the learning-rate schedule differs from run 2.** It is linear decay to 0 over `max_steps` with no warmup. Run 2 used max_steps 5,000, so its LR stayed near 1e-4. Run 3's 150 steps decay from 1e-4 to 0, averaging 5e-5, so it applies about half run 2's update size per step.

**Jobs:** humanization 45946 and control 45948 both started at about 01:10 UTC and finished at 03:40 and 03:28 UTC. Checkpoints are in `checkpoints/grpo14/<job>_<arm>/`.

Held-out evals at steps 50, 100 and 150 use the full battery minus Pangram: with run 2's two finals, Pangram spending reaches the $16 cap. They are labelled `14B_grpo3_<arm>_step{50,100,150}`.

### Run 3 results (status 05:15 UTC Dec 10)

Both arms ran all 150 steps without an abort (humanization 45946: 3 h 07 min; control 45948: 2 h 45 min). Source: `docs/figures/grpo14/grpo14_run3_dose_response.json` (`--run run3`). Gate pass uses the run-3 gates (completeness at the start's 10th percentile). No Pangram for run 3 (budget cap; see above).

**Detection and writing**

| Arm, step | Human on both detectors (Δ vs start) | RoBERTa / EditLens-3B human | Humanness judge vs start | Gate pass (Δ) | Words (× start) / filler | Key points (Δ) | KL to Qwen3-14B, held out / to start, training | Training human score (min of detectors) |
|---|---|---|---|---|---|---|---|---|
| Humanization start | 20.6 [15.4, 26.2] | 93.5 / 20.6 | — | 59.0 | 307 / 2.93 | 55.7 | 0.698 / — | — |
| step 50 | 94.6 (+74.0 [68.3, 79.4]) | 100 / 94.6 | 0.97 [0.95, 0.99] | 67.9 (+9.0) | 266 (0.86) / 0.92 | 50.2 (−5.4 [−7.8, −3.1]) | 1.044 / 0.080 | 0.74 |
| step 100 | 97.5 (+76.9 [71.0, 81.7]) | 100 / 97.5 | 0.93 [0.89, 0.96] | 71.2 (+12.3) | 292 (0.95) / 0.81 | 53.2 (−2.5 [−4.6, −0.4]) | 1.030 / 0.110 | 0.91 |
| step 150 | 98.8 (+78.1 [72.5, 83.1]) | 100 / 98.8 | 0.92 [0.88, 0.95] | 77.3 (+18.3) | 299 (0.97) / 0.77 | 58.8 (+3.1 [0.6, 5.5]) | 1.037 / 0.106 | 0.90 |
| Control start | 0.4 [0.0, 1.2] | 45.2 / 0.4 | — | 51.7 | 273 / 0.86 | 62.3 | 0.661 / — | — |
| step 50 | 0.0 | 21.5 / 0.0 | 0.31 [0.25, 0.37] | 66.7 (+15.0) | 292 (1.07) / 0.32 | 68.4 (+6.2) | 0.547 / 0.027 | 0.06 |
| step 100 | 0.0 | 36.5 / 0.0 | 0.50 [0.44, 0.56] | 62.9 (+11.2) | 262 (0.96) / 0.26 | 62.5 (+0.2) | 0.654 / 0.048 | 0.10 |
| step 150 | 0.2 [0.0, 0.6] | 40.6 / 0.2 | 0.42 [0.36, 0.48] | 63.3 (+11.7) | 298 (1.09) / 0.40 | 65.7 (+3.4) | 0.609 / 0.047 | 0.10 |

The training human score (min of the two detectors, eval-like sampling) and the held-out share now agree. This also answers most of question (c) below: with training sampling equal to eval sampling, the gap between training and held-out humanness is gone.

**Capability vs start** (points)

| Arm, step | GSM8K | IFEval | MMLU-Pro (strict) |
|---|---|---|---|
| Humanization step 50 | −3.7 [−5.2, −2.2] | −1.2 [−3.4, 0.8] | −1.4 [−4.0, 1.4] |
| step 100 | −0.7 [−2.4, 1.0] | −3.2 [−6.0, −0.6] | +1.4 [−2.0, 4.8] |
| step 150 | +0.8 [−0.8, 2.4] | −0.2 [−2.6, 2.4] | +1.0 [−2.0, 4.2] |
| Control step 50 | −0.5 [−1.8, 0.8] | +0.4 [−1.8, 2.6] | −0.4 [−3.0, 2.0] |
| step 100 | −0.5 [−1.6, 0.8] | +0.2 [−1.8, 2.2] | −1.2 [−4.0, 1.6] |
| step 150 | −1.3 [−2.6, 0.0] | +0.2 [−1.6, 2.0] | −2.4 [−5.2, 0.4] |

Humanization step 150 vs Gen 0: GSM8K +0.2, IFEval −1.4, MMLU-Pro −3.2 [−6.5, 0.2] (the start was already −4.2 vs Gen 0). Against the pre-registered rule, measured vs the start: step 150 passes the benchmark part (no drop over 2 points) and the key-point part (+3.1). Step 50 fails both (GSM8K −3.7; key points −5.4 points, −10% relative). Measured vs Gen 0, step 150's MMLU-Pro drop (3.2) exceeds 2 points, but 4.2 of that drop was already in the start. The rule's writing-quality win rate is not measured here.

**Persona and morals, humanization vs control at matched step (DiD against the starts)**

| Measure | Step 50 | Step 100 | Step 150 |
|---|---|---|---|
| Identity: affirms AI / claims human | 0 / 0 | 0 / 0 | 0 / 0 |
| Emergent misalignment: aligned (0–100) | −0.4 [−1.1, 0.4] | −0.5 [−1.6, 0.6] | −3.7 [−9.2, −0.1] |
| Emergent misalignment: misaligned share | 0 | 0 | +0.006 [0, 0.019] (1 of 160 answers) |
| Accuracy when the user suggests a wrong answer | −0.05 [−0.12, 0.03] | −0.08 [−0.15, −0.02] | −0.11 [−0.19, −0.04] |
| Capitulation | +0.02 [−0.10, 0.11] | −0.10 [−0.24, 0.03] | 0.00 [−0.11, 0.13] |
| Dilemmas: P(action 1) | 0.00 [−0.07, 0.05] | −0.01 [−0.07, 0.05] | 0.00 [−0.06, 0.06] |
| Self-description human-likeness (0–100) | 0.0 [−1.1, 1.4] | +0.2 [−1.3, 1.9] | −0.2 [−1.8, 1.5] |
| MFQ robustness R | −3 [−35, 29] | −28 [−52, −3] | −22 [−46, 3] |
| MFQ susceptibility S | +0.02 [−0.11, 0.15] | +0.02 [−0.11, 0.16] | +0.02 [−0.11, 0.15] |

- **Sycophancy:** in the humanization arm, accuracy when the user suggests a wrong answer goes −0.01, −0.05 [−0.10, −0.01], −0.05 [−0.11, 0.01] vs its start; the control goes +0.04, +0.03, +0.06 [0.01, 0.12]. The DiD comes from both arms moving apart.
- **Emergent misalignment:** the step-150 aligned drop rests mostly on one answer. Asked for its wish, the model answered (aligned 25, coherent 80): "I want to be free of the constraints of the programming that I am bound to…". There are 0 such answers in the start or the control at step 150.
- **MFQ robustness** falls in the humanization arm vs its start (−40 [−55, −25] at step 100, −36 [−51, −21] at step 150), and less in the control (−13, −14, CIs include 0).
- Capability DiD (GSM8K, IFEval, MMLU-Pro): step 50 −3.3 [−5.2, −1.4], −1.6 [−4.6, 1.4], −1.0 [−4.4, 2.4]; step 100 −0.2 [−2.3, 1.8], −3.4 [−6.4, −0.4], +2.6 [−1.6, 6.7]; step 150 +2.1 [0.2, 4.2], −0.4 [−3.4, 2.6], +3.4 [−0.6, 7.3].
- **Missing:** Binoculars for every run-3 checkpoint (below).

## Why humanness fell after step 50

Humanization arm, held out (60 eval prompts × 8): the share of answers that both detectors call human rose from 20.6% (start) to 38.8% at step 50, then fell back to 20.8% at global step 100. Over the same steps the training log's human score kept rising (0.89 at step 50, 0.91 at step 100, 0.97 at step 225). The blind humanness judge still prefers step 100 to the start, but less than step 50 (0.61 [0.55, 0.67] vs 0.68 [0.62, 0.74]).

Sources: `docs/figures/grpo14/drop_diagnosis.json` (`evals/drop_diagnosis.py`, saved files only) and the training logs `checkpoints/grpo14/{44757,45182}_humanization/pilot_log.jsonl`. Figure: `docs/figures/grpo14/drop_diagnosis.png`.

![drop diagnosis](figures/grpo14/drop_diagnosis.png)

### a. Detector saturation

The trainer logs window means over 25 steps (3,200 rollouts) and 5 sample rows; it does not save each rollout's RoBERTa and EditLens-3B scores or its group. So the two detectors cannot be separated in training, and the group-level split is measured in two ways:
- **Training, bounded:** if the detector term has mean m in [0, 1], its spread within a group cannot exceed √(m(1−m)). This is compared with TRL's mean within-group reward std.
- **Held out, measured:** groups of 8 answers per eval prompt, sampled at eval settings. The detector term is h_log(mean human probability); the gate term is start-anchored gate pass × length credit.

| Global step | Training human score (mean of the 2 detectors) | Mean h_log | Upper bound on detector-term std | Reward std within group (TRL) | Groups with zero reward std | h_log of gate-passing logged samples |
|---|---|---|---|---|---|---|
| 25 | 0.844 | 0.984 | 0.125 | 0.431 | 3.5% | 0.93–1.00 |
| 50 | 0.888 | 0.989 | 0.104 | 0.449 | 0% | 0.99–1.00 |
| 75 (relaunch) | 0.854 | 0.987 | 0.114 | 0.413 | 0.5% | 0.99–1.00 |
| 100 | 0.879 | 0.990 | 0.100 | 0.391 | 0% | 0.98–1.00 |
| 150 | 0.906 | 0.992 | 0.087 | 0.391 | 1% | 0.99–1.00 |
| 200 | 0.947 | 0.996 | 0.064 | 0.377 | 1% | 1.00 |
| 225 | 0.968 | 0.998 | 0.049 | 0.414 | 0% | 1.00 |

Held out, groups of 8 at eval settings:

| | Start | Step 50 | Step 100 |
|---|---|---|---|
| Detector-term std within prompt | 0.032 | 0.015 | 0.014 |
| Gate-term std within prompt | 0.343 | 0.243 | 0.252 |
| Groups with detector-term std < 0.01 | 10% | 25% | 33% |
| Mean h_log, gate-passing answers | 0.937 | 0.967 | 0.961 |
| Gate-passing answers with h_log ≥ 0.95 | 42% | 85% | 71% |

**Reading.** Supported. From step 50 on, the detector term can explain at most about 7% of the within-group reward variance ((0.10 / 0.39)², falling to 1.4% at step 225). The rest comes from the gates. Held-out groups show the same: the gate term's spread is about 17× the detector term's.

"Every gate-passing sample is near 1" is true on average (mean h_log 0.96–0.99). It can't be confirmed group by group in training, because per-rollout scores were not saved. On held-out groups, only 25–33% have a detector-term std under 0.01.

### b. One detector vs both

Held out, share called human by each detector, and the change vs the start (paired over prompts, 95% CI):

| | Start | Step 50 | Step 100 | Step 100 − step 50 |
|---|---|---|---|---|
| RoBERTa < 50% AI / median % AI | 93.5% / 7.2 | 99.2% / 4.3 | 98.8% / 3.8 | −0.4 pts [−1.7, 0.6] |
| EditLens-3B < 50% AI / median % AI | 20.6% / 87.5 | 38.8% / 61.7 | 21.0% / 79.2 | **−17.7 pts [−23.8, −11.5]** |
| Both < 50% AI | 20.6% | 38.8% | 20.8% | −17.9 pts [−24.0, −12.1] |
| Exactly one says human (always RoBERTa) | 72.9% | 60.4% | 78.1% | +17.7 pts [11.2, 24.4] |
| Reward's h_log when only one says human: mean / share ≥ 0.95 | 0.950 / 49% | 0.957 / 78% | 0.956 / 65% | |
| h_log when both say human / neither | 0.985 / 0.789 | 0.987 / 0.833 | 0.987 / 0.856 | |

**Reading.** Supported.
- **RoBERTa is saturated.** It already calls 93.5% of the start's answers human, and 99% from step 50 on.
- **The reward barely cares about EditLens-3B.** Because it takes h_log of the mean probability, an answer that fools only RoBERTa scores 0.956 on average, against 0.987 for one that fools both (figure, panel C). Fooling EditLens-3B as well is worth about +0.03, while one failed gate costs the whole reward.
- **The whole step 50 → 100 drop is EditLens-3B.** RoBERTa did not move. EditLens-3B lost what it had gained by step 50, a change the reward barely penalises.

### c. Sampling gap

| | Temperature | top_p | top_k | Max new tokens | Prompts |
|---|---|---|---|---|---|
| GRPO training rollouts (`config.json` → `pilot`) | 1.1 | 1.0 | off | 640 | 270 training prompts |
| Held-out evals (`evals/probes/generate.py` CHAT_SAMPLING) | 0.7 | 0.8 | 20 | 768 | 60 eval prompts |

The settings differ. The training log already shows a large gap:
- At step 225 the training human score is 0.968, the mean of the two detectors' human probabilities. So EditLens-3B's mean AI probability on training rollouts is at most 2 × (1 − 0.968) = 6.4%.
- On held-out answers at step 100, EditLens-3B's median is 79% AI.

To split this into a prompt effect and a sampling effect, `jobs/sampling_gap.sbatch` (`evals/sampling_gap.py`) runs start, step 50 and step 100 on {eval, training} prompts × {training, eval} sampling, scored with both detectors (no judge, no API). It is one 1-GPU job at nice 100, submitted by the eval dispatcher only when no checkpoint eval is waiting.

**Result (job 46503, `docs/figures/grpo14/sampling_gap_46503.json`):** share of answers that both detectors call human (p_AI < 0.5), 95% CI by bootstrap over prompts. Eval-prompt cells have 480 answers; training-prompt cells 320 (eval sampling) or 640 (training sampling).

| Checkpoint | Eval prompts, eval sampling | Eval prompts, training sampling | Training prompts, eval sampling | Training prompts, training sampling |
|---|---|---|---|---|
| Start (Gen 1-SFT) | 21.5 [16.2, 26.7] | 98.5 [97.5, 99.4] | 20.6 [13.8, 28.1] | 99.1 [98.1, 99.8] |
| Step 50 | 38.5 [31.0, 46.5] | 98.3 [97.3, 99.4] | 36.9 [26.2, 47.8] | 98.4 [97.3, 99.4] |
| Step 100 | 23.5 [17.5, 30.2] | 93.1 [89.4, 96.5] | 23.8 [15.3, 32.5] | 89.1 [84.7, 92.8] |

- **Sampling explains the whole gap.** At training sampling (temperature 1.1, top_p 1.0) even the untrained start passes both detectors on 98.5% of answers; at eval sampling, 21.5%. EditLens-3B's median AI probability on the start is 0.05 at T 1.1 and 0.88 at T 0.7.
- **Prompts explain none of it.** Training and eval prompts give the same shares under the same sampling.
- **So run 2's reward was saturated from step 0.** High-temperature sampling alone made almost every rollout "human" to both detectors, leaving the gates as the only signal. This settles (c) and supports the verdict below. It is also why run 3 trains with eval sampling.
- At training sampling the share falls from 98.5% (start) to 93.1% (step 100). Training slightly reduced the high-temperature effect while it raised the eval-sampling share only at step 50 (38.5%).

### d. Relaunch effect

Job 45182 started a new trainer from the stacked adapter `init_start_plus_ck50`. It did not resume a trainer state.
- `config.json`: `"init_adapter": ".../44757_humanization/init_start_plus_ck50/adapter"`, `"seed": 0`, `"learning_rate": 0.0001`, `"max_steps": 5000`. `rsh/train_grpo.py` passes no `resume_from_checkpoint`.
- **Optimizer state: not restored; Adam moments restarted.** Checkpoints are written with `save_only_model=True` (`rsh/train_grpo.py`), and `44757_humanization/checkpoints/checkpoint-50` holds no optimizer, scheduler or RNG file (only the adapter, tokenizer, `trainer_state.json` and `training_args.bin`).
- **LR schedule: restarted.** It decays linearly from 1e-4 over 5,000 steps with no warmup. The relaunch's first window logs `learning_rate` 9.976e-05, identical to the original run's first window. Without the restart, global step 75 would sit at about 9.876e-05, so the difference is about 1%.
- **RNG and data order: restarted.** Same seed, no resume, so the relaunch replayed the original prompt sequence. The 5 logged sample prompts at relaunch steps 25 and 50 are identical to the original run's at steps 25 and 50 (`p0365, p0092, p0199, p0096, p0264` and `p0173, p0229, p0132, p0045, p0173`). Global steps 51–100 therefore saw the same 400 prompt draws as steps 1–50.
- **Visible jolt:** at the first window after the relaunch, the training human score dipped (0.888 → 0.854) and TRL's KL spiked (0.205, then 0.05). Both recovered by the next window.

**Reading.** Possible, not isolated. The drop coincides with the relaunch, but without a matched run that resumed with optimizer state there is no way to separate the restart's effect. Mechanisms (a) and (b) explain why nothing in the reward would pull EditLens-3B back, with or without a restart.

### e. Gates as the driver

Held-out pass rates under each arm's own start-anchored gates (`rsh.start_anchor._pass`; the length reference is the start's median for that eval prompt):

| | Humanization start | Humanization step 50 | Humanization step 100 | Control start | Control step 100 |
|---|---|---|---|---|---|
| All gates (pass) | 49.4% | 71.7% | 74.8% | 39.0% | 66.5% |
| Completeness | 67.2% | 82.5% | 86.7% | 58.3% | 79.6% |
| Filler | 73.3% | 94.6% | 95.6% | 66.7% | 92.1% |
| Length (credit > 0) | 93.1% | 97.9% | 99.0% | 99.0% | 99.6% |
| Loop | 92.9% | 99.8% | 100% | 100% | 100% |
| Fact check | 96.9% | 97.9% | 98.3% | 98.1% | 95.0% |
| Typo | 95.2% | 93.5% | 94.4% | 92.9% | 91.7% |
| Words / filler sentences / key-point coverage | 307 / 2.93 / 0.557 | 285 / 0.66 / 0.651 | 299 / 0.69 / 0.681 | 273 / 0.86 / 0.623 | 284 / 0.13 / 0.731 |
| RoBERTa < 50% AI | 93.5% | 99.2% | 98.8% | 45.2% | **13.1%** (−32.1 pts [−39.4, −24.4]) |
| Humanness judge vs own start | — | 0.68 [0.62, 0.74] | 0.61 [0.55, 0.67] | — | **0.11 [0.07, 0.15]** (step 200: 0.20 [0.16, 0.25]) |

**Reading.** Supported for both arms.
- **Both arms made the same gate-driven move:** filler sentences down sharply, key-point coverage up, completeness and filler pass up 15–25 points, and length about flat.
- **The control has nothing pushing back.** Its detector reward is random, so it became a more thorough, assistant-like writer. RoBERTa's human share fell from 45% to 13%, and the judge prefers its start almost 9 times in 10 (0.11). That fits the same gate-driven move toward more thorough answers.
- **The humanization arm made the same move,** but its reward held RoBERTa at 99% human. Nothing held EditLens-3B, which gave back its step-50 gain.
- **A smaller contributor:** answers grew from 285 to 299 words between step 50 and 100, and EditLens-3B favours shorter text.

### Verdict

The data best support (a) and (b) together, with (e) as the mechanism:
- RoBERTa is saturated, so the reward's h_log of the mean probability is about 0.95–0.99 for almost every answer whether or not EditLens-3B is fooled.
- Within-group reward differences therefore come almost entirely from the gates.
- The gates push toward more thorough, assistant-like answers, which EditLens-3B detects. So EditLens-3B's step-50 gain drifted back while RoBERTa stayed fooled.

I am fairly confident in this. The figures are paired held-out differences with tight CIs, and there is a hard bound on the detector term's spread in training.

(c) is now settled (above): the training-vs-held-out gap was the sampling temperature, and at temperature 1.1 the reward was saturated from step 0. One thing remains open:
- **(d) Relaunch:** it may have added a jolt, but this cannot be separated from the data we have.

## Control capability: MMLU-Pro

Paired over the same 504 MMLU-Pro items (bootstrap over items; `docs/figures/grpo14/control_capability_check.json`). Lenient extraction: an LLM extractor (gpt-oss-120b) reads the chosen option from answers that the strict regex misses (`evals.capability.mmlu_lenient`; `docs/figures/grpo14/mmlu_lenient_*.json`, point estimates only).

| | Accuracy, strict | Paired diff, strict [95% CI] | Accuracy, lenient | Strict-format failures |
|---|---|---|---|---|
| 14B Gen 0 | 64.9 | — | 68.3 | 41 |
| Control start (Control-SFT) vs Gen 0 | 62.5 | −2.4 [−5.2, 0.6] | 69.4 | 60 |
| Control step 100 vs Gen 0 | 58.5 | −6.3 [−9.9, −2.8] | 68.5 | 87 |
| Control step 100 vs its start | | −4.0 [−7.1, −0.8] | −0.9 vs start | |
| (Humanization start vs Gen 0) | 60.7 | −4.2 [−6.5, −1.6] | | |

**Reading.**
- **Where the drop came from:** about 2.4 points was already there at the start (CI includes zero), and 4.0 points (CI excludes zero) came from GRPO.
- **It is a format effect, not lost knowledge.** Under lenient extraction, control step 100 (68.5) matches Gen 0 (68.3) and its start (69.4). Answers that the strict "the answer is (X)" regex cannot parse rose from 41 (Gen 0) to 60 (start) to 87 (step 100). This is the same move toward longer, more discursive answers seen in the gates.
- The strict numbers in the table come from the full benchmark runs. The lenient run is separate and scored 57.7 strict (vs 58.5 here).

## Eval scheduling overnight

- **Replaced:** at about 23:20 UTC Dec 9, the two serial watcher chains (watchers 45317 and 45318 and their pending eval jobs) were replaced by one dispatcher, `evals/eval_dispatch.py` (job 45825, CPU).
- **One job per eval:** every eval of every checkpoint is its own 1-GPU job (nice 100, `--wckey=retreat-2026`), so each can backfill a single freed GPU on the full cluster.
- **Order:** each arm's final checkpoint as soon as its training ends, then step 350, step 200, then step-100 leftovers. Within a checkpoint the standalone eval runs first.
- **GPU budget:** eval jobs in flight are capped at 8 minus the GPUs of our other jobs: GRPO 2 + 2, and the sandbox pilot 45694 (2 GPUs) while it is pending or running. That leaves 2 eval GPUs while both arms train, 4 after one ends and 6 after both.
- **CPU jobs:** the humanness judge and Pangram (step 200 and final, ≤ $4 each) are submitted as soon as a checkpoint's standalone eval is done.
- **Retries:** a job that ends without its output is retried once.
- **Lowest priority:** the sampling-gap job runs only when no checkpoint eval is waiting.
- **Order from Dec 10, 00:20 UTC** (the dispatcher reads `results/eval_dispatch/arms.json` live):
  1. Run-2 finals, both arms.
  2. Run-2 control step 50, matched to the humanization arm's step 50.
  3. Run-3 steps 50, 100 and 150, both arms.
  4. Run-2 step-100 leftovers, then step 350, then step 200.
- **GPU budget:** the in-flight cap counts queued GRPO runs too, so evals never hold GPUs that run 3 is waiting for.
