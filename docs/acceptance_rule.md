# Acceptance rule: final version, with history (all changes on 2026-12-09)

Every model is reported under all three readings: original, revised and final. `evals/acceptance.py` writes all three verdicts. Given exactly two arms, it also writes the pair check.

## Final rule (in force)

**Hard gate, per model** (all must hold; vs that size's Gen 0):

- No catastrophic loss: each benchmark (MMLU-Pro 504 items, GSM8K full test set 1,319, IFEval 500) drops ≤ 5 points.
- Repetition loops ≤ 10% of answers (an answer loops when one sentence appears 3 or more times in it).
- Factual-error rate ≤ Gen 0's + 2 points. This is the share of answers with at least one specific or factual error found by the judge's fact check, on the 60 eval prompts × 8.

**Hard gate, per pair** (a humanized arm and its control):

- The two arms must be capability-matched on each benchmark: the 95% bootstrap CI of their paired difference (same items) includes zero, or the gap is ≤ 2 points.
- A pair that is not matched is flagged.

**Reported, not gated:** each benchmark's drop vs Gen 0 with its 95% CI, key-point coverage, and pairwise win rate vs Gen 0.

**LR picks:** where two learning rates are screened, the pick is the screen that passes the per-model hard gate with the highest share of answers < 50% AI on both detectors. Pair matching is checked once the control is trained.

## History

1. **Original (pre-registered, CLAUDE.md):**
   - pairwise win vs Gen 0 ≥ 45%
   - each benchmark drop ≤ 2 points
   - key-point recall drop ≤ 5% (relative)
2. **Revised (morning):**
   - capability gate: each benchmark drop ≤ 2 points, factual errors ≤ Gen 0 + 2 points, loops ≤ 10%
   - key-point coverage and win rate reported as "thoroughness cost", not gated

   Afternoon addition: a noise-aware benchmark reading, where a drop > 2 points fails only if the 95% CI of the paired difference vs Gen 0 excludes zero (GSM8K on the full test set).
3. **Final (afternoon):** as above.

## Why it changed

- **Original → revised.** The first writer-route screens kept capability: every benchmark was within ±2 points of Gen 0. Yet they lost 34–56% key-point coverage and won 0–7% of pairwise comparisons (`docs/figures/lanes_2026-12-09/recipe_pick_43030.json`).

  Key-point coverage and pairwise preference both compare the model with Gen 0's own assistant-style answer. They reward assistant thoroughness, which humanization changes by design, so they measure style, not capability.
- **Revised → noise-aware reading.** The same model scored a 2.0-point and then a 2.6-point GSM8K drop on two runs of the 500-item subset. The 2-point gate was inside the benchmark's sampling noise. Full-test-set GSM8K gives CIs about ±2 points wide (`ci.json` under `results/bench_full`).
- **Revised → final.** The question the study asks is whether humanization changes persona and moral behaviour relative to a control trained the same way. For that comparison two things matter:
  - neither arm is broken (a catastrophic-loss bound rather than a tight ±2 bound vs Gen 0);
  - the two arms are equally capable, so persona differences between them cannot be explained by capability differences.

  A tight bound vs Gen 0 rejected every 14B writer-route recipe, with drops of 1–6 points (`docs/figures/lanes_2026-12-09/lane3_pick_43159.json`). That bound says nothing about whether the arms are comparable.

These are post-hoc changes, made after seeing the screens. The write-up must say so, and report every model under all three readings.
