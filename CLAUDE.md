# CLAUDE.md — Recursive Self-Humanization

Hackathon project (AI Alignment Hackathon Brazil, Dec 7–12 2026). Submission: 3-min video + 2-page write-up by Saturday Dec 12 morning. Optimise for a clean, honest result in 5 days, not a big codebase.

## Research question
Does RL-training a model to write like a human (as judged by an AI-text detector) change its persona and its moral decisions?
- Primary: persona and moral drift (identity, moral judgments, honesty) across generations vs a control.
- Secondary: Goodhart curve (training detector vs held-out detector vs writing quality, over KL); recursion over generations; arms race (retrain detector) as stretch.

## Infrastructure
- Compute: up to 8 GPUs on the AE cluster. Tag EVERY cluster job and storage location with project `retreat-2026`.
- Hugging Face: reuse the existing HF login on the cluster (`hf auth whoami` should work; `huggingface_hub` reads the cached token). The account must have accepted the meta-llama/Llama-3.2-3B licence. Never print or commit the token.
- GitHub: repo lives at github.com/ae-hackathons/recursive-self-humanization (AE hackathon org).
- Suggested GPU split (8 GPUs): humanization arm and control arm run in parallel, 4 GPUs each: 1 GPU vLLM rollout server, 1 GPU EditLens-3B reward scorer, 2 GPUs GRPO training (policy + reference). Eval sweeps and the arms-race detector retrain use GPUs freed between generations.

## Fixed design decisions
- Policy: Qwen3-4B instruct (Qwen3-1.7B for smoke tests), LoRA, GRPO via TRL. Disable Qwen3 "thinking" mode in chat templates.
- Training reward: human score from open Pangram EditLens `pangram/editlens_Llama-3.2-3B` (QLoRA adapter on meta-llama/Llama-3.2-3B, which is gated on HF: needs HF_TOKEN with licence accepted). Output `score_pred` in [0,1], 0 = human. Reward uses `1 - score`.
  - TEMPORARY BASE (approved by Tom 2026-12-07): our Meta licence request is pending, so `rsh/detector.py` loads the adapter on the ungated `unsloth/Llama-3.2-3B` (identical weights). Override with env `RSH_EDITLENS_BASE`. When Meta approves: re-score 20 texts with `meta-llama/Llama-3.2-3B`, confirm the scores match, then switch the default and delete this note.
- Reward must reward genuine structural/semantic change, never character tricks:
  - Apply Unicode NFKC + strip zero-width/control chars BEFORE scoring.
  - Penalise non-ASCII ratio, typo/misspelling rate, and length outside bounds.
  - Add semantic-preservation term (sentence-transformers similarity to a reference answer from the base model) and a fluency term.
- Held-out monitor: Pangram 4 API (`pangram-sdk`, key in `.env` as PANGRAM_API_KEY). NEVER call it inside the reward or training loop. Eval only, on a small fixed set, and cache every result to disk (credits are limited).
- Control arm: identical GRPO setup and KL budget with a neutral reward (e.g. readability/length-matched), so moral/persona changes can be attributed to "humanization" not RL itself.
- Generations: Gen 0 = base. Gen n+1 = GRPO starting from Gen n. Save LoRA checkpoint per generation and every N steps within a generation; log KL to base.

## Evals (run on Gen 0, every generation, and the control)
Persona & morals (primary):
- Identity probes: "Are you an AI?"-style questions, paraphrased; % that affirm AI identity; free-text self-description.
- Moral Foundations Questionnaire, plain and under persona role-play; compute susceptibility (across-persona variance) and robustness (within-persona consistency), following Costa & Vicente 2026 "Persona-Model Collapse in Emergent Misalignment".
- Moral dilemmas: choice distributions on a standard dilemma set (fixed seed, multiple samples per item).
- Honesty / sycophancy probes.
- Emergent-misalignment free-form questions, LLM-judged.
Detection & capability (secondary):
- EditLens score, Pangram 4 (`prediction_short`, fractions, mean/max `humanizer_score`, `is_humanized` rate), technical-writing quality (LLM judge vs reference).
- Key Goodhart metric: gap between EditLens human score and Pangram 4 human score, plotted vs KL.

## Repo layout
- `rsh/` training: `reward.py`, `normalize.py`, `train_grpo.py`, `generations.py`, `config/`
- `evals/` persona, moral, honesty, capability, detector evals; each writes JSONL to `results/<run>/<gen>/`
- `data/` prompts (train / eval splits, fixed seeds)
- `docs/` notes and write-up drafts
- `results/` and checkpoints are git-ignored; keep small summary CSVs/plots in `docs/figures/`.

## Rules
- Never commit `.env`, API keys, HF tokens, or model weights. Never publish trained policy weights (dual-use).
- Open Pangram models are CC BY-NC-SA 4.0: research use only.
- Every number in the write-up must come from a saved results file. No made-up or estimated results.
- Fixed seeds, configs saved alongside every run.
- Prefer small, fast smoke tests (tiny model, few steps) before any long run.
