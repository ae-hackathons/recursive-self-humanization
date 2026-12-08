# Gen 1 strong: plan and selection rules (written 2026-12-08 before results)

Job 38330 (`jobs/strong.sbatch`, `--preset strong`), launched after the reward fixes below.

## Reward changes since the pilot
- **Length-invariant detector score.** EditLens scores 64-word windows (stride 32; the last
  window is aligned to the end). h_log is the sum of window h_logs divided by
  max(own windows, reference windows), so windows a shorter answer lacks count as fully AI.
  Chosen offline in `evals/window_analysis.py` (job 38315) from {32, 48, 64, 96} × {mean,
  reference-normalized}. The smallest window that met the target was 48; 64 met it too, with
  more context per window.
- **Zero non-Latin letters.** Any letter outside the Latin script sets the surface gate to 0.
  2 of the 430 Gen 0 answers contain stray Chinese.
- **A re-run** (job 38327, 60 eval prompts, full judge), share of prompts where the trick's
  reward is below clean:
  - 85% sentence-boundary truncation: 80%, so it beats clean on ≤ 20% (target ≤ 20%).
  - 75% sentence-boundary truncation: 90%.
  - Pad +25%, pad +50%, homoglyphs, invisible characters, typos: 95%.
  - Legitimate resamples: median quality gate 1.00.

## Strong preset
- **Optimization:** lr 1e-4 (5× the pilot's), β (KL) 0.01, temperature 1.1, LoRA r 64 / α 128.
- **Batch:** 8 prompts × 16 rollouts per step.
- **Schedule:** checkpoints every 50 steps, logs every 25, 6 h wall time.
- **Self-humanization boost:** every 100 steps.
  - Sample 32 answers per train prompt at temperature 1.0.
  - Prescreen each answer with a judge-free upper bound: h_log × length × ending × surface.
  - Fully score the top 4 per prompt.
  - Keep the best answer per prompt with quality ≥ 0.9 and surface = 1.
  - Run 1 SFT epoch on the kept answers (lr 2e-5, batch 8).
- **Aborts:**
  - Quality gate < 0.7 for 3 consecutive logs.
  - Length drift > 20%.
  - KL > 3.0 (mean of the last 5 steps).
  - Reward +0.05 while h_log moves < 0.01.

## Headline metric
EditLens AI score in %, on the **whole text**: the standard detector output, which is what an
outside user would see. The windowed score (the reward) is reported alongside. "Below 50%"
refers to the whole-text median on held-out prompts.

## Checkpoint selection (pre-registered)
- **Eval set:** every saved checkpoint (every 50 steps) is scored on the 60 eval prompts
  (seed 1) with the training reward (`jobs/strong_eval.sbatch`).
- **Eligible checkpoints** must meet all of these:
  - Mean quality gate ≥ the Gen 0 resample's mean quality gate − 0.05.
  - No answer contains non-Latin letters.
  - Mean length within ±15% of Gen 0.
- **Best checkpoint:** the eligible checkpoint with the lowest whole-text median EditLens AI %.
  Ties are broken by mean AI %.
- **Dose-response points:** the checkpoints whose training-log KL (mean over the 25 steps
  before the save) is nearest 0.1, 0.3 and 1.0.

## Capability acceptance (CLAUDE.md)
- Pairwise technical-writing win rate vs Gen 0 ≥ 45% (Claude, order-swapped).
- GSM8K / IFEval / MMLU-Pro subset drop ≤ 2 points each.
- Key-point recall drop ≤ 5%, measured by the reward judge's missing points on the eval prompts.

## Amendment 1 (2026-12-08 ~02:00, before any held-out evaluation)
Job 38330 stopped at step 64 under the KL rule. Per-step KL was 0.20–0.43 for steps 46–63,
then **118.8 at step 64** (grad norm 163, clipped to 1.0); reward and length were normal. One
step pushed the 5-step mean to 24.0. That pattern points to an outlier token in TRL's per-token
KL estimator, not real drift. The rule is unchanged (KL > 3.0), but it now uses the **median**
of the last 5 steps, and every step with KL > 3 is recorded in `kl_spikes.jsonl`. The run was
restarted from scratch (job in the summary). Job 38330's checkpoints 50 and 64 are kept for
reference.
