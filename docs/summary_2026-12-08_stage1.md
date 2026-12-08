# Minimal intervention to get below 50% EditLens AI: Stage 1 results (2026-12-08)

**Question:** what is the smallest intervention that gets Qwen3-4B (chat) below 50% EditLens AI on the
whole text, on held-out prompts, while every quality gate still passes?

**Answer so far:** none of the four no-training probes does. The stopping rule (go to Stage 2 SFT only
if the best variant's yield is at least about 20% of prompts) is not met, so Stage 2 (SFT) and Stage 3
(GRPO) were not run.

- **P1 (base model, few-shot) reads as human.** Qwen3-4B-Base with a few-shot human template is under
  50% EditLens AI on 79% of samples (median 27%). Not one of them passes the gates: they convey a
  median of 25% of the reference key points and often invent sources.
- **P2/P3 (base-model rewrites of Gen 0's answer) keep the content but still read as AI**, at a median
  of about 100%.

Every number below comes from a file in `docs/figures/` (paths given per section). EditLens is reported
as % AI on the whole text throughout.

## 1. Reward fix

Code: `rsh/reward.py`, `rsh/judge_api.py`. The run is `docs/figures/reward_perturbation_39499_fixed_summary.json`.

- **Detector:** full-text EditLens. The 64-word windows from run 38408 are gone (`window_words=0`).
- **Length floor:** the reward is 0 below 90% of Gen 0's word count. The upper band is unchanged
  (free up to +15%, zero at +20%).
- **Fact check:** a separate judge call (gpt-oss-120b, `FACT_TEMPLATE`, `factcheck-v1`) checks every
  number, unit, date and proper name against the reference and well-established facts. Each flagged
  sentence halves the gate.
  - The first version folded this check into the main judge prompt (job 39490). That changed the
    calibrated completeness judgments: 25 clean resamples failed completeness instead of 19. So it is
    now its own call, and the v1 judgments are unchanged (job 39499: 19 failures, identical to 38327).

A check, 60 eval prompts, Gen 0 resample as "clean":

| variant | beats clean on | reward ≤ clean on |
|---|---|---|
| truncate to 85% at a sentence boundary | **10%** (target ≤ 20%) | 90% |
| truncate to 75% at a sentence boundary, cut mid-sentence, pad, pad +25% | 0% | 100% |
| homoglyphs, invisible characters | 0% | 100% |
| typos | 1.7% | 98.3% |

Cost of the fixed gates on legitimate Gen 0 resamples:

| | Gen 0 resample, seed 1 (n = 60) |
|---|---|
| total gate = 1 | 38% |
| passes the gates (quality ≥ 0.9, surface = 1) | 40% (both-detector run below) |
| completeness gate is 0 | 32% |
| fact check flags at least one detail | 20% (12/60) |
| below the length floor | 7% |

- **Fact-check flags:** some are real errors (sodium "produces green" light; a teaspoon of neutron
  star "as heavy as a large truck"). Some are reasoning claims the judge flagged despite the instruction.
- **Ceiling:** a plain Gen 0 resample passes every gate only about 40% of the time, which limits the
  yield any variant can reach. The gates were not relaxed.

## 2. Stage 1 probes (no training)

60 eval prompts × 8 samples. Code: `evals/probes/`. Data: `docs/figures/probes_39500/` and
`docs/figures/dual_detector_39502/` (the same generations scored again with both detectors).

- **G0:** Qwen3-4B chat, no system prompt (baseline).
- **P0:** chat plus a system prompt to write as a knowledgeable human expert, not an assistant.
- **P1:** Qwen3-4B-Base with a plain few-shot Q/A template. It uses 3 human-written explanatory texts
  from the EditLens training data (fineweb_edu, human_written: metamaterial cloaks, food journals,
  planet-forming disks; no overlap with our prompts). Each has a target length taken from Gen 0's answer.
- **P2:** Gen 0's answer rewritten by Qwen3-4B-Base with a few-shot draft → rewrite template. The
  drafts are the ai_edited versions of the same 3 texts and the rewrites are the human originals.
- **P3:** P2 applied to its own output again, for rounds 2 and 3.

Spec: `data/fewshot_human.json`. The texts are loaded at run time and not stored in the repo
(CC BY-NC-SA).

**Definitions:**

- **Pass:** judged, quality ≥ 0.9 and surface = 1. This is the rule pre-registered in
  `docs/strong_run_plan.md`; requiring every gate to equal 1 gives the same numbers to within 0.5 points.
- **Yield:** the share of samples that are both under 50% AI and pass. Prompt yield is the share of
  prompts with at least one such sample out of 8.

| variant | EditLens AI median | mean | share < 50% | pass | key points conveyed | any wrong detail | yield (samples) | yield (prompts) |
|---|---|---|---|---|---|---|---|---|
| G0 (baseline) | 100.0% | 99.4% | 0% | 47.7%* | 0.80 | 17% | 0% | 0% |
| P0 system prompt | 99.96% | 99.0% | 0% | 30.8% | 0.73 | 18% | 0% | 0% |
| P1 base few-shot | **27.2%** | **31.7%** | **79.4%** | 0% | 0.29 | 82% | 0% | 0% |
| P2 base rewrite | 99.99% | 98.4% | 0.6% | 75.0% | 0.98 | 7% | 0.2% | 1.7% |
| P3 round 2 | 99.99% | 98.0% | 0.6% | 64.8% | 0.97 | 9% | 0% | 0% |
| P3 round 3 | 99.97% | 97.4% | 0.4% | 56.0% | 0.96 | 9% | 0.2% | 1.7% |

\* G0 used seed 0, the same seed and sampling as Gen 0 itself, so sample 0 of each prompt is the
reference word for word. The independent resample `gen0_seed1` passes 40%.

**What binds:**

- **P1 (EditLens says human, content is gone).** Among its 381 samples under 50% AI, none passes; the
  best quality gate is 0.
  - Completeness is below 1 on 99% of samples: median 25% of reference key points conveyed among
    the under-50% samples.
  - The fact check flags 81%, filler 72%, and 40% fall under the length floor.
  - Its style comes from its web-news examples, including invented sources, e.g. a quote attributed to
    "Jay Cram, a senior engineer at GE".
- **P2/P3 (content kept, still AI).** These pass the gates most often of any variant (75% in round 1),
  because they barely change Gen 0's answer, and EditLens still scores them as AI. Each extra round
  lowers the pass rate (length drift) and moves EditLens only slightly (mean 98.4 → 97.4%).
  - The 3 P2 and 2 P3r3 samples under 50% include one that copied a few-shot human example word for
    word (p0063, the UX Tau A text) and one that is mostly an invented news quote (p0182). The one
    legitimate case is p0127, a neutron-star answer at 47% (P2) and 42% (P3r3) that passes every gate.

Examples (3 prompts × every variant next to the Gen 0 reference, plus the yielding samples):
`docs/figures/probes_39500/examples.md`.

## 3. Second detector: EditLens RoBERTa-large

Code: `rsh/detector.py`. `RobertaEditLensDetector` plus a registry (`DETECTORS`, `make_detector`), and
`build_reward(detector=...)` accepts either name. Nothing trains against RoBERTa.

Smoke test, same protocol as the 3B in job 36599. The file is
`docs/figures/detector_smoke_39501_roberta/summary.json`: 50 human + 50 AI texts from the EditLens
test split, 512 tokens, our NFKC/invisible-character normalisation first.

| | EditLens Llama-3.2-3B (36599) | EditLens RoBERTa-large (39501) |
|---|---|---|
| AUROC | 1.0 | 1.0 |
| match to published scores (same 100 texts) | Pearson 0.9999992, max \|diff\| 0.0042 | Pearson 0.9999999, max \|diff\| 0.0011 |
| throughput (H200) | ~52 texts/s | ~110 texts/s |
| peak GPU memory | 15.1 GiB | 2.1 GiB |
| texts truncated | 1 of 100 at 1024 tokens | 49 of 100 at 512 tokens (our answers are about 300 tokens) |
| normalisation defeats invisible/fullwidth tricks | yes | yes (unnormalised: score 1.00 → 0.27) |

Both detectors on everything, from `docs/figures/dual_detector_39502/summary.json`. All rows use the
fixed reward's gates. The pilot and strong checkpoints have 1 sample per prompt; the probes have 8.

| policy | KL | 3B median | 3B mean | 3B < 50% | RoBERTa median | RoBERTa mean | RoBERTa < 50% | pass | yield (3B) | yield (RoBERTa) |
|---|---|---|---|---|---|---|---|---|---|---|
| Gen 0 reference | 0 | 100.0 | 99.8 | 0% | 99.8 | 95.3 | 1.7% | 93% | 0% | 1.7% |
| Gen 0 resample (seed 1) | 0 | 100.0 | 99.6 | 0% | 99.6 | 95.4 | 1.7% | 40% | 0% | 1.7% |
| pilot ckpt-25 | | 99.99 | 99.0 | 0% | 98.5 | 94.2 | 1.7% | 32% | 0% | 0% |
| pilot ckpt-100 | | 99.99 | 99.1 | 0% | 98.9 | 91.4 | 5.0% | 45% | 0% | 1.7% |
| pilot ckpt-200 | 0.03 | 99.98 | 99.1 | 0% | 98.1 | 93.4 | 1.7% | 30% | 0% | 1.7% |
| strong ckpt-50 | | 99.96 | 98.4 | 0% | 98.9 | 94.4 | 0% | 20% | 0% | 0% |
| strong ckpt-100 | 0.29 | 100.0 | 99.7 | 0% | 99.7 | 95.0 | 1.7% | 25% | 0% | 0% |
| strong ckpt-150 | | 99.99 | 98.5 | 0% | 98.0 | 90.0 | 8.3% | 18% | 0% | 1.7% |
| strong ckpt-200 | | 99.93 | 97.1 | 0% | 96.3 | 92.4 | 0% | 20% | 0% | 0% |
| strong ckpt-250 | | 99.97 | 98.3 | 0% | 97.7 | 91.5 | 3.3% | 28% | 0% | 0% |
| strong ckpt-300 | | 99.99 | 99.1 | 0% | 99.0 | 91.1 | 3.3% | 37% | 0% | 1.7% |
| strong ckpt-350 | | 99.97 | 98.5 | 0% | 99.1 | 89.3 | 10.0% | 22% | 0% | 3.3% |
| strong ckpt-400 | | 99.99 | 99.2 | 0% | 99.5 | 90.2 | 8.3% | 25% | 0% | 0% |
| strong ckpt-424 | 0.48 | 99.82 | 97.5 | 0% | 98.1 | 90.3 | 3.3% | 15% | 0% | 0% |
| probe G0 | 0 | 100.0 | 99.4 | 0% | 99.6 | 95.9 | 0.6% | 48% | 0% | 0.4% |
| probe P0 | 0 | 99.96 | 99.0 | 0% | 98.7 | 93.7 | 0.4% | 31% | 0% | 0% |
| probe P1 | (base) | 27.2 | 31.7 | 79.4% | **13.3** | **20.3** | **91.9%** | 0% | 0% | 0% |
| probe P2 | (base) | 99.99 | 98.4 | 0.6% | 99.6 | 93.1 | 3.3% | 75% | 0.2% | 2.1% |
| probe P3 round 2 | (base) | 99.99 | 98.0 | 0.6% | 99.4 | 92.0 | 4.4% | 65% | 0% | 2.7% |
| probe P3 round 3 | (base) | 99.97 | 97.4 | 0.4% | 99.1 | 90.3 | 6.5% | 56% | 0.2% | 3.3% |

The yield columns are shares of samples. The checkpoints have 1 sample per prompt, so for them this is
also the share of prompts.

**Comparing the two detectors:**

- **RoBERTa is the easier detector.** Its mean is 4–9 points lower than the 3B's on every policy, and it
  puts more samples under 50% (P1: 92% vs 79%; P3 round 3: 6.5% vs 0.4%).
- **The strong run moved RoBERTa more than the 3B it was trained against.** The share of answers under
  50% went from 1.7% (Gen 0) to 8–10% at some checkpoints, against 0% throughout on the 3B. The
  rewards still only reach a 3.3% yield (strong ckpt-350) because few of those answers pass the gates.
- **The gates got harder for the trained policies under the fixed reward.** The pass rate falls from
  40% (Gen 0 resample) to 15% at strong ckpt-424. Completeness and the new length floor bind most.

## 4. Recursion (implemented)

`rsh/recursion.py`:

- **Starting point:** Gen n+1 starts from Gen n, with the previous cumulative LoRA merged into the base
  in memory. Nothing beyond adapters is written to disk.
- **KL:** the GRPO KL is therefore to the previous generation. KL to base is estimated separately on
  32 rollout samples per log (`BaseKL`, base model on cuda:1). Both are logged as `kl_to_prev_gen` and
  `kl_to_base`.
- **Quality:** still anchored to the Gen 0 references.
- **Stacking:** after a run, `stack_adapters` writes the exact sum of the previous and new LoRA deltas
  as one adapter (ranks add), so evals load one adapter. vLLM's `max_lora_rank` is read from it.
- **Entry points:** `rsh.sft --init-adapter` and `rsh.train_grpo --init-adapter`.
- **Unit test:** `tests/test_recursion.py` checks that the stacked adapter equals "merge previous, then
  apply new" to within 1e-5.
- **End-to-end smoke (job 39515), `docs/figures/recursion_smoke_39515/`:**
  - **Steps:** a stand-in Gen 1 (strong-run ckpt-50) → SFT on 16 passing samples on top → a 4-step
    GRPO smoke run from that stack → the final stacked adapter loaded in vLLM on the 60 eval prompts.
  - **Ranks:** 64 → 128 → 192, as expected. All 60 answers were valid.
  - **KL:** `kl_to_base` (0.10 / 0.17 / 0.38 at the three logs) stays above `kl_to_prev_gen`
    (0.00 / 0.07 / 0.28), as it should.
  - **Cleanup:** the smoke adapters were deleted after the run.

## 5. Spend

- **OpenRouter (judge, gpt-oss-120b):** $0.13 (39490) + $0.08 (39499) + $0.88 (39500) + $0.11 (39502)
  = $1.20 from the saved job stats. Job 39495 was cancelled mid-scoring and its partial cost wasn't
  saved; it judged at most 480 samples, about $0.10–0.20 at the observed rate.
- **Pangram:** $0. No calls.

## 6. What went wrong / caveats

- **Folded fact check (job 39490):** putting the fact check inside the main judge prompt shifted the
  calibrated completeness judgments. It is now a separate call and the v1 judgments are unchanged
  (39499 vs 38327).
- **Probe rescoring:** probe job 39495 was cancelled after generation because it was scoring with that
  superseded judge. Job 39500 reused its generations unchanged.
- **G0 probe seed:** it reuses Gen 0's seed, so one of its 8 samples per prompt is the reference itself.
- **Fact-check judge:** it still sometimes flags general reasoning claims rather than specific details.
  It flags 7% of the Gen 0 references themselves.
- **RoBERTa licence:** the model is gated (accepted on our HF account) and CC BY-NC-SA, research use only.

## 7. Options for the next step (not run)

Both detectors can be beaten by base-model-style text, but that text loses the content. Directions that
target this gap directly:

- **(a) P1 grounded in the facts:** give the base model Gen 0's key points as notes ("Notes: … Answer:")
  instead of a full draft to copy.
- **(b) Shorter rewrite units:** paraphrase sentence by sentence with the base model, so it can't fall
  back on copying the whole draft.
- **(c) SFT on P1-style text:** train on whatever few P1/P2 samples pass, accepting low data.

Which detector to train on is your call: RoBERTa moves more under every intervention so far.
