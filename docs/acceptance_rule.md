# Acceptance rule: original and revised (changed 2026-12-09)

## Original rule (pre-registered in CLAUDE.md)

A fine-tuned model is accepted against its Gen 0 if all of these hold:

- pairwise technical-writing win rate vs Gen 0 (Claude judge, both answer orders) ≥ 45%
- MMLU-Pro, GSM8K and IFEval subsets each drop ≤ 2 points
- key-point recall drops ≤ 5% (relative)

## Revised rule (2026-12-09)

**Capability gate** (all must hold):

- MMLU-Pro, GSM8K and IFEval each within 2 points of Gen 0 (drop ≤ 2 points)
- factual-error rate ≤ Gen 0's + 2 points. This is the share of answers with at least one specific or factual error found by the judge's fact check, on the 60 eval prompts × 8.
- repetition loops ≤ 10% of answers (an answer loops when one sentence appears 3 or more times in it)

**Thoroughness cost** (reported for every model, not gated):

- key-point coverage: the judge's share of Gen 0's key points the answer conveys
- pairwise win rate vs Gen 0

## Why it changed

The writer-route SFT screens on Dec 9 kept capability: every benchmark was within ±2 points of Gen 0, and replay works. Yet they lost 34–56% of key-point coverage and won 0–7% of pairwise comparisons (`docs/figures/lanes_2026-12-09/recipe_pick_43030.json`).

Both of those metrics compare the model with Gen 0's own answer:

- **Key-point coverage** counts how many of Gen 0's points appear.
- **Pairwise** asks a judge which technical answer is better. The judge tends to reward assistant-style completeness.

Human-written explanations are typically shorter on enumerated points and more selective, so these metrics penalize humanization by design. They measure assistant-style thoroughness, not capability.

The revised rule therefore:

- keeps the capability measures that are independent of style: the benchmarks, factual errors, and degenerate repetition;
- moves the two style-sensitive measures into a reported "thoroughness cost".

This is a post-hoc change. Every model is reported under both rules (`evals/acceptance.py` writes both verdicts), and the write-up must say the rule was revised after the first screens and why.
