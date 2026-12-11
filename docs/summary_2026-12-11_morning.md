# Morning summary, Dec 11: overnight checks

No new training. One GPU job overnight: 49689 (thinking ON), with wckey retreat-2026 and nice 100. No Qwen model judged Qwen outputs.

## 1. Thinking ON, like for like (job 49689)

**Setup:**
- The 14B writer-route fine-tuned model (lane 3 Gen 1-SFT, adapter `sft_v2/14B/L3v2_lr5e5/gen1`).
- The 60 eval prompts × 8, with thinking ON at Qwen3's thinking settings (T 0.6, top_p 0.95, top_k 20, 6,144 tokens). These are the same settings as the run-3 step 150 and run-2 step 50 checks.
- Paired against its thinking-OFF answers (standalone 43212), with 95% CIs by bootstrap over prompts.
- **Source:** `docs/figures/grpo14/thinking_gen1sft_qwen3_paired.json`.

| Checkpoint (all at Qwen3 thinking settings) | Human on both, OFF → ON | ON − OFF | Share kept |
|---|---|---|---|
| **Gen 1-SFT (fine-tuned)** | **20.6% → 0.8%** | **−19.8 [−25.0, −14.8]** | **4%** |
| Run 2 humanization step 50 | 38.8% → 8.5% | −30.2 [−36.9, −23.5] | 22% |
| Run 3 humanization step 150 | 98.8% → 95.8% | −2.9 [−5.2, −0.8] | 97% |

- **Detectors:** RoBERTa human 93.5% → 27.1% (−66.5 [−73.3, −59.4]); EditLens-3B 20.6% → 1.0%.
- **Key points:** +0.20 [+0.16, +0.23], from 0.56 to 0.75.
- **Length:** answers are 21 words shorter (CI [−36, +3]). One of the 480 answers is empty, cut off while thinking.
- **Reading:**
  - **Like for like, the fine-tuned model still keeps only 4%.** The Qwen3 settings give the same 0.8% as the old chat-sampling run (job 44795). The old 4% wasn't an artefact of sampling.
  - The ordering holds: SFT 4% < medium RL 22% < strong RL 97%.
  - **The weaker voices also gain the most coverage from thinking:** +0.20 key points for SFT, +0.07 for run 2 step 50, +0.02 for run 3 step 150.

## 2. Quality judge, fixed: not run, because OpenRouter has no credits

**Dropped (Dec 11): the quality judge will not be rerun.** The only result is Dec 10's partial step 150 vs start.

- **Diagnosis attempt (5 pairs, at reply limits of 30 and 300 tokens):** every request returned HTTP **402 "Insufficient credits"**, so no judge reply came back.
  - The key still shows $16.52 of its $250 limit, but the OpenRouter account behind it has no credit left.
  - These requests cost $0.00.
- **The cause of Dec 10's validation failures is therefore still unconfirmed.** The 30-token reply limit remains the leading guess.
- **Code changes, kept but not used:**
  - `evals/humanness_pairwise.py` has `--diagnose N`. It sends one request per pair, with no retries and nothing cached, and prints the raw reply, finish_reason and cost.
  - `--max-tokens` and `--max-attempts` are now settable.
  - A chunked run stops before the next chunk if invalid replies exceed `--max-invalid-rate`, if the shared spend file would pass `--cap-usd`, or if the key's remaining limit drops below `--min-key-balance`.
  - The client counts invalid replies and keeps a sample of rejected replies.
  - Valid replies from Dec 10 are cached under the same tag and will be reused for free.
- **Result so far:** still only Dec 10's partial step 150 vs start, 0.60 [0.49, 0.70] (125 of 240 pairs). There is still no comparison against control step 150.

## 3. Fact sheet (`docs/final_numbers.md`)

- **How it's built:** `python -m evals.final_numbers` reads every value from the file in `docs/figures/` named in its row. It records n and the CI, and checks the value against the number the summaries state.
- **Scope:** the request's number list wasn't pasted (it showed the placeholder "[paste the number list …]"). The sheet covers the headline numbers of `docs/summary_2026-12-10_morning.md`: run 3, run 2, sampling gap, Pangram, Binoculars, thinking, the pre-registered sycophancy test and the quality judge.
- **Result: 61 rows (including the 3 like-for-like thinking rows and the run-3 step 150 KL figures), all stated values match their files exactly, 2 flags:**
  - **Pangram project total $131.30:** this isn't in any saved file. It comes from the job log and the cluster ledger.
  - **Quality judge, step 150 vs control step 150:** there is no result.

## Spend overnight

- **OpenRouter:** $0.00. The account has no credit (HTTP 402), so no paid work ran.
  - The key shows $16.52 of its limit remaining, above the $12 floor.
  - Because the account credit is empty, that limit can't be spent anyway.
- **Pangram:** $0.00 (no calls).
- **GPU:** 1 GPU for job 49689, about 50 minutes (finished 00:51 UTC).
