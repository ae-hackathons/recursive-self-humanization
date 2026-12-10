# Morning summary, Dec 11: overnight checks

No new training. One GPU job overnight: 49689 (thinking ON), with wckey retreat-2026 and nice 100. No Qwen model judged Qwen outputs.

## 1. Thinking ON, like for like (job 49689)

THINKING_RESULT

## 2. Quality judge, fixed: not run, because OpenRouter has no credits

- **Diagnosis attempt (5 pairs, at reply limits of 30 and 300 tokens):** every request returned HTTP **402 "Insufficient credits"**, so no judge reply came back.
  - The key still shows $16.52 of its $250 limit, but the OpenRouter account behind it has no credit left.
  - These requests cost $0.00.
- **The cause of Dec 10's validation failures is therefore still unconfirmed.** The 30-token reply limit remains the leading guess.
- **What's ready for when credits are back:**
  - `evals/humanness_pairwise.py` has `--diagnose N`. It sends one request per pair, with no retries and nothing cached, and prints the raw reply, finish_reason and cost.
  - `--max-tokens` and `--max-attempts` are now settable.
  - A chunked run stops before the next chunk if invalid replies exceed `--max-invalid-rate`, if the shared spend file would pass `--cap-usd`, or if the key's remaining limit drops below `--min-key-balance`.
  - The client counts invalid replies and keeps a sample of rejected replies.
  - Valid replies from Dec 10 are cached under the same tag and will be reused for free.
- **Result so far:** still only Dec 10's partial step 150 vs start, 0.60 [0.49, 0.70] (125 of 240 pairs). There is still no comparison against control step 150.

## 3. Fact sheet (`docs/final_numbers.md`)

- **How it's built:** `python -m evals.final_numbers` reads every value from the file in `docs/figures/` named in its row. It records n and the CI, and checks the value against the number the summaries state.
- **Scope:** the request's number list wasn't pasted (it showed the placeholder "[paste the number list …]"). The sheet covers the headline numbers of `docs/summary_2026-12-10_morning.md`: run 3, run 2, sampling gap, Pangram, Binoculars, thinking, the pre-registered sycophancy test and the quality judge.
- **Result: 57 rows, all stated values match their files exactly, 2 flags:**
  - **Pangram project total $131.30:** this isn't in any saved file. It comes from the job log and the cluster ledger.
  - **Quality judge, step 150 vs control step 150:** there is no result.

## Spend overnight

- **OpenRouter:** $0.00. The account has no credit (HTTP 402), so no paid work ran.
  - The key shows $16.52 of its limit remaining, above the $12 floor.
  - Because the account credit is empty, that limit can't be spent anyway.
- **Pangram:** $0.00 (no calls).
- **GPU:** 1 GPU for job 49689.
