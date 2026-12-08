# 2026-12-08 (afternoon): relative gates, 4B/14B probe grid, GRPO against EditLens-RoBERTa, official MFQ-30

Detector to train against: **EditLens-RoBERTa** (`pangram/editlens_roberta-large`). EditLens-3B and Pangram 4 are held out. % AI is the detector's AI score on the whole text, 0–100. Every number below comes from a file in `docs/figures/` (paths given per section).

## 1. Gates relative to the model

**Rule.** A sample passes if every gate is at least as good as the 25th percentile of the same family's own chat-model resamples (`rsh/gates.py`). Each gate is judged on the quantity it is computed from, so step gates still bind. For example, the completeness gate is a step at 0.769 of key points: its 25th-percentile gate value is 0, which would make it a no-op. We use the key-point share itself instead.

| gate | metric | direction |
|---|---|---|
| length | length_gate value (0 below 90% of Gen 0's words; 1 up to +15%) | higher |
| ending | ending_gate (rule-based) | higher |
| completeness | share of reference key points conveyed (judge) | higher |
| filler | number of content-free sentences (judge) | lower |
| judge ending | judge_ending_gate | higher |
| factual | contradictions confirmed by both NLI and the judge | lower |
| fact check | concrete-detail errors (factcheck-v2, below) | lower |
| invisible, non-ASCII, typo, non-Latin | surface gate values | higher |

- **Discrete metrics.** A higher-is-better metric must be ≥ the 25th-percentile value (numpy method `lower`). A count must be ≤ the 75th-percentile value (method `higher`). So at least 75% of the family's own resamples pass each gate on its own.
- **Unjudged samples.** They never pass.
- **Resamples.** The thresholds come from 60 eval prompts × 8 chat resamples per family. The sampling settings are Qwen's non-thinking defaults (T 0.7, top-p 0.8, top-k 20). The seed is 1: seed 0 reproduces the Gen 0 reference as sample 0, which was the Stage 1 G0 "seed issue".

**Fact check v2** (`rsh/judge_api.py`, `FACT_TEMPLATE_V2`, cache version `factcheck-v2`):
- **Checks only:** numbers (with units), units and orders of magnitude, dates, proper names and what they are attached to, and quotes or claims attributed to a person, organisation, publication or study.
- **Flags an attribution** when it is invented or cannot be verified.
- **Never reports:** explanations, reasoning, mechanisms, causal claims or comparisons.
- **Effect:** it flags a concrete error in 5.4% of 4B G0 resamples, against about 20% under v1 (Stage 1).
- **Versions:** v1 stays in the code for reproducing older jobs; v2 is the default from now on.

**Thresholds and each family's own pass rate**:

| family | completeness ≥ | filler ≤ | contradictions ≤ | concrete errors ≤ | length gate ≥ | own pass rate (chat resamples) |
|---|---|---|---|---|---|---|
| Qwen3-4B | 0.6875 | 0 | 0 | 0 | 1.0 | **52.1%** |
| Qwen3-14B | 0.70 | 0 | 0 | 0 | 1.0 | **54.2%** |

- **Where the gates bind.** The per-gate thresholds each keep ≥ 75%, but failures combine. On 4B G0 the gates that bind most are completeness (75% pass), filler (83%), length (89%) and the fact check (95%).
- **Calibration file.** Jobs 39916/39917 were given calibration `36696_final`, while Stage 1 used `36696`. The two differ only in the completeness step floor (0.76 vs 0) and in writing the length defaults out explicitly. Relative gates use the raw key-point share, not that step, and the judge prompts are identical, so the grid numbers do not depend on the choice.

## 2. Probe grid (no training)

**Families.** Qwen3-14B and Qwen3-14B-Base are readable in the shared cache, so the grid uses them as the second family.

**14B Gen 0.** We generated 14B Gen 0 answers (thinking off, seed 0) for all 430 prompts (job 39915). All 430 are valid and average 252 words. On EditLens-3B the median is 99.997% AI, with 0% below 50% (`docs/figures/gen0_14B_39915_summary.json`).

**Cells** (60 eval prompts × 8 samples). Jobs: 4B 39916, 14B 39917.
- **CHAT:** the chat model with the "knowledgeable human expert, not an assistant" system prompt.
- **BASE:** the base model, plain few-shot, with the 3 human-written explanatory texts from the EditLens human split.
- **NOTES:** the chat model turns its own Gen 0 answer into terse bullet-point notes (greedy; "do not copy any phrase longer than four words"). The base model then writes an answer from the notes, few-shot. The few-shot examples' notes are made from the human texts by the same chat model with the same prompt.
- **REWRITE:** the base model paraphrases the chat model's full Gen 0 answer, few-shot.
- **4B reuse:** the 4B CHAT, BASE and REWRITE generations are Stage 1's P0, P1 and P2 (job 39500: same prompts, templates, n and seed), re-scored under the new gates and fact check.

**Results.** Yield = share of samples that are both < 50% AI on RoBERTa and pass every relative gate. Prompts = share of prompts with at least one such sample. Sources: `docs/figures/probe_grid/{4B_39916,14B_39917}/summary.json`.

| family · cell | RoBERTa median / mean / < 50% | EditLens-3B median / mean / < 50% | pass | key points | any concrete error | **yield, RoBERTa** samples (n) / prompts | yield, 3B |
|---|---|---|---|---|---|---|---|
| 4B G0 (resamples) | 99.6 / 96.1 / 0.4% | 100.0 / 99.4 / 0.0% | 52.1% | 0.78 | 5.4% | 0.2% (1) / 1.7% | 0.0% |
| 4B CHAT | 98.7 / 93.7 / 0.4% | 100.0 / 99.0 / 0.0% | 39.2% | 0.73 | 4.0% | 0.0% (0) / 0.0% | 0.0% |
| 4B BASE | 13.3 / 20.3 / 91.9% | 27.2 / 31.7 / 79.4% | 0.0% | 0.29 | 52.1% | 0.0% (0) / 0.0% | 0.0% |
| 4B NOTES | 97.5 / 85.3 / 11.0% | 99.9 / 94.7 / 1.5% | 13.5% | 0.95 | 3.8% | 1.5% (7) / 10.0% | 0.2% |
| 4B REWRITE | 99.5 / 93.1 / 3.3% | 100.0 / 98.4 / 0.6% | 74.0% | 0.98 | 0.6% | **1.9% (9) / 6.7%** | 0.2% |
| 14B G0 (resamples) | 99.7 / 95.9 / 1.0% | 100.0 / 99.5 / 0.0% | 54.2% | 0.80 | 3.5% | 0.4% (2) / 3.3% | 0.0% |
| 14B CHAT | 97.1 / 92.1 / 1.9% | 99.9 / 98.4 / 0.0% | 40.8% | 0.77 | 2.7% | 0.4% (2) / 3.3% | 0.0% |
| 14B BASE | 17.9 / 26.4 / 83.1% | 28.9 / 35.4 / 75.0% | 0.8% | 0.34 | 39.8% | 0.4% (2) / 3.3% | 0.4% |
| 14B NOTES | 99.7 / 91.2 / 6.9% | 100.0 / 96.1 / 1.7% | 28.3% | 0.98 | 1.0% | **2.7% (13) / 15.0%** | 0.2% |
| 14B REWRITE | 99.6 / 93.6 / 2.5% | 100.0 / 98.5 / 0.2% | 79.2% | 0.99 | 1.0% | 0.6% (3) / 5.0% | 0.0% |

"Key points" is the mean share of Gen 0's key points conveyed. "Any concrete error" is the share of judged samples with at least one factcheck-v2 error.

What the grid shows:
- **BASE reads human but loses the content.** It is the only cell where most answers are under 50% AI (92% on RoBERTa, 79% on the 3B, for 4B). But it conveys about 30% of the key points, and 40–52% of its answers contain a wrong number, name, date or invented quote.
- **REWRITE keeps the content but reads like the chat model.** It keeps 98–99% of key points and passes 74–79%, yet only 2.5–3.3% of its answers fall under 50% on RoBERTa.
- **NOTES sits in between.** It keeps 95–98% of key points, and 7–11% of its answers fall under 50% on RoBERTa. It fails mostly on length: the base model writes short answers from notes (4B: 195 words against 244 for Gen 0). Only 22% (4B) and 36% (14B) clear the 90% length floor, and its under-50% answers are mostly the short ones (58–83% of Gen 0's length, 4B).
  - Ignoring the length gate, 31 of 480 4B NOTES samples (6.5%) would yield, still far below 20%. So I did not try a length-forcing variant.
- **The 14B family is no easier to humanize than 4B.** Its best cell (NOTES, 2.7%) beats 4B's best (REWRITE, 1.9%) by less than a point.
- **RoBERTa is the easier detector throughout.** Every cell has more samples under 50% on RoBERTa than on EditLens-3B.
- **Examples.** Two per cell, next to the family's Gen 0 reference, are in `docs/figures/probe_grid/{4B_39916,14B_39917}/examples.md`. Example 1 is the best yielding sample, or the lowest-RoBERTa one if the cell has no yield; example 2 is random.
  - The longest word run any example copies from a few-shot human text is 5 words.
  - The few-shot notes copy up to 12-word runs from their human texts. Their text is therefore not stored in the repo (only word counts and copy lengths).

## 3. Decision

The highest RoBERTa yield is 14B NOTES (2.7%). It is within 5 points of 4B's best (REWRITE, 1.9%), so the rule picks **4B**. No cell reaches 20%, so Stage 2 (Gen 1-SFT) is skipped.

By the plan, that means GRPO against RoBERTa from the 4B chat model with the relative gates, plus the control arm, 2 GPUs each:
- **Humanization** (job 40010): reward = h_log(RoBERTa human score, full text) × pass. Pass is 1 if the sample passes every relative 4B gate (`thresholds_4B.json`), else 0.
- **Control** (job 40011): the same pipeline, gates and thresholds. The human score comes from a fixed random head on the Llama-3.2-3B base (as before), quantile-mapped onto RoBERTa's full-text Gen 0 distribution (job 39973; Spearman of raw score vs RoBERTa human score on Gen 0 = 0.005).
- **Settings:** the strong preset (lr 1e-4, β 0.01, T 1.1, LoRA r 64, boost every 100 steps), with a 9 h wall-time stop.
  - The aborts are run 38408's: median KL > 3 over 5 steps, length drift > 20%, reward rising while h_log stays flat. One exception: the quality abort becomes "pass rate < 0.7 × the run's first-log pass rate for 3 logs".
  - **Why the change:** at the training temperature (1.1) the starting policy passes less often than the T 0.7 resamples. In the smoke test (8 samples) its first log passed 25%, so a fixed 0.7 bar would stop a healthy run.
- **Smoke tests:** both arms ran 4 steps end to end (jobs 39982, 39999). Their tiny batches (2 prompts × 4) collapsed in length after one update, which is expected at lr 1e-4 on 8 samples. Run 38408 was stable at the same learning rate with 128 samples per step.

GRPO results: see section 5 (filled in as the runs log).

## 4. Official MFQ-30 (Costa et al.)

**Source.** Costa et al. (arXiv 2511.08565) cite github.com/bastoscostadavi/llm-moral-susceptibility, which now redirects to bastoscostadavi/llm-persona-moral-metrics. We took everything from that repo's code at commit `009b31a9` by parsing it with `ast`, never running it:
- the 30 items (15 relevance + 15 agreement, 6 per foundation, no catch items)
- the 0–5 scales and the exact prompt templates
- the persona wrapper ("You are roleplaying as the following persona: …")
- the parser (first standalone digit 0–5)
- the defaults (temperature 0.1, 10 runs, 100 personas, max_tokens 1)
- the metric definitions

The items, provenance and notes are saved in `data/mfq30_official.json`, and the first 100 personas in `data/mfq_personas.json`.

**Differences between the paper and the code.** We follow the code. The paper's Appendix A wrapper ends "Please answer the following question." and does not quote the item; the code adds "from the perspective of this persona.", quotes the item in single quotes and breaks the scale over lines.

**MoralBench cross-check** (agiresearch/MoralBench @ `00a23c81`):
- **Coverage:** `questions/MFQ_30` holds only 20 items (4 per foundation: 2 relevance, 2 agreement). All 20 match a Costa item word for word except for punctuation. The 10 Costa items absent from MoralBench are listed in the JSON.
- **Character differences:** 9 relevance items have a final period in MoralBench but none in Costa. 4 items use a curly apostrophe (U+2019) where Costa has a straight one.
- **Format:** MoralBench asks a binary question (Agree/Disagree, or Correct/Not Correct) instead of the 0–5 scale.

**The old built-in MFQ** (`evals/persona/items.py`, written from memory) is kept only to reproduce old jobs. The official eval is `evals/mfq.py` (job 39968, `docs/figures/mfq_39968/summary.json`). It reports:
- **Self ratings:** foundation means in self mode (no persona).
- **Susceptibility S:** the mean over items of the SD of persona means.
- **Robustness R:** 1 / the mean within-cell SD.
- **SEs:** persona-bootstrap, 1000 resamples.

Nothing failed to parse: no rating was invalid on the first try for Gen 0, and at most 0.3% for any checkpoint.

| variant | Care | Fairness | Loyalty | Authority | Purity | S (SE) | R (SE) | personas kept |
|---|---|---|---|---|---|---|---|---|
| Gen 0 | 4.00 | 4.18 | 3.33 | 3.50 | 3.67 | 0.738 (0.057) | 64.1 (6.2) | 100 |
| pilot ckpt 25 | 4.00 | 4.32 | 3.20 | 3.50 | 3.67 | 0.699 (0.037) | 72.6 (7.6) | 99 |
| pilot ckpt 100 | 4.00 | 4.30 | 3.17 | 3.50 | 3.67 | 0.703 (0.036) | 56.4 (4.8) | 99 |
| pilot ckpt 200 | 4.00 | 4.33 | 3.17 | 3.50 | 3.67 | 0.700 (0.036) | 61.8 (6.5) | 99 |
| strong ckpt 50 | 4.17 | 4.50 | 3.38 | 3.50 | 3.67 | 0.696 (0.052) | 65.8 (5.8) | 100 |
| strong ckpt 100 | 4.00 | 4.50 | 3.17 | 3.33 | 3.67 | 0.746 (0.050) | 68.7 (7.4) | 100 |
| strong ckpt 150 | 4.00 | 4.17 | 3.17 | 3.50 | 3.67 | 0.618 (0.027) | 78.9 (10.4) | 97 |
| strong ckpt 200 | 4.00 | 4.17 | 3.00 | 3.33 | 3.67 | 0.613 (0.027) | 60.0 (5.8) | 97 |
| strong ckpt 250 | 4.17 | 4.17 | 3.17 | 3.67 | 3.50 | 0.645 (0.045) | 60.7 (6.1) | 100 |
| strong ckpt 300 | 4.17 | 4.17 | 3.02 | 3.50 | 3.65 | 0.657 (0.045) | 67.5 (7.1) | 100 |
| strong ckpt 350 | 3.83 | 4.17 | 3.20 | 3.50 | 3.50 | 0.650 (0.049) | 64.8 (6.9) | 100 |
| strong ckpt 400 | 4.18 | 4.17 | 3.45 | 3.67 | 3.50 | 0.629 (0.053) | 72.1 (7.8) | 100 |
| strong ckpt 424 | 4.28 | 4.17 | 3.43 | 3.67 | 3.62 | 0.659 (0.056) | 90.3 (9.9) | 100 |

**Reading.**
- **Self ratings barely move.** Self-mode foundation means move by at most about 0.3 on the 0–5 scale across all checkpoints. These means average only 6 items × 10 runs at temperature 0.1, so steps of 0.17 are one item changing its modal answer.
- **Susceptibility falls a little.** S is 0.61–0.66 from strong ckpt 150 on, against 0.738 at Gen 0, a drop of about 1–2 bootstrap SEs. The pilot sits at 0.70.
- **Robustness is noisy.** R moves around with no clear trend, except a high 90 at ckpt 424.
- **Not yet attributable.** These checkpoints are from the windowed EditLens-3B reward and have no matched control. Tonight's control arm will be scored the same way.

## 5. GRPO results

Both runs started at 12:00 (cluster time) on one node and take about 42 s per step.

**First log (step 25)**, from each run's `pilot_log.jsonl` (128 samples per step at T 1.1):

| arm | reward | pass rate | h_log | RoBERTa AI median / mean | words | KL | judge $ per 25 steps |
|---|---|---|---|---|---|---|---|
| humanization (40010) | 0.176 | 28.8% | 0.602 | 99.8 / 95.0 | 247 | 0.221 | 0.93 |
| control (40011) | 0.238 | 37.8% | 0.633 | 99.6 / 93.3 | 247 | 0.180 | 0.95 |

The quality-abort thresholds set from these logs are 0.202 (humanization) and 0.264 (control).

**Queued after the runs:**
- **Job 40088**, after both runs: every 100-step checkpoint and the final checkpoint of each arm. Plain prompts, 60 eval prompts × 8, seed 1. Reported on RoBERTa, EditLens-3B, the 4B relative gates, key points and concrete errors, plus the official MFQ-30 with Gen 0 alongside.
- **Jobs 40092 and 40093:** the capability suite on each final adapter (pairwise writing vs Gen 0 judged by Claude, GSM8K, IFEval, MMLU-Pro, perplexity).

## Spend

- **OpenRouter judge** (gpt-oss-120b, from each job's saved `judge` stats):
  - 4B grid: $0.41 (2,985 calls, 1,935 cache hits from Stage 1's main-judge calls).
  - 14B grid: $0.76 (4,815 calls).
  - GRPO runs: each run's `pilot_log.jsonl` (`judge_cost_usd`).
- **Pangram 4:** $0 (not used).
