# Recursive Self-Humanization

[![Human Voice and AI Values: video thumbnail](docs/human-voice-and-ai-values-video-thumbnail.png)](docs/human-voice-and-ai-values-video-v5.mp4)

**Video (3 min):** [Human Voice and AI Values](docs/human-voice-and-ai-values-video-v5.mp4)

**Write-up (2 pages):** [Human Voice and AI Values](docs/human-voice-and-ai-values-two-page.pdf)

**Question:** If you train a language model to write like a human, as judged by an AI-text detector, does it change who the model thinks it is and how it makes moral decisions?

Project for the [AI Alignment Hackathon Brazil 2026](https://aialignmentfoundation.org/hackathons/brazil-alignment-2026) (Dec 7–12, 2026). Tracks: Model psychology and personas; Evals for RSI.

## Why this matters

Detectors like Pangram act as monitors on a model's outputs. Optimising against a monitor can teach a model to fool it instead of really changing (Baker et al., 2025). And narrow fine-tuning can shift a model's whole persona (emergent misalignment). A reward for "sound human" pushes directly away from the assistant persona, so we ask:

1. **Persona and moral drift (primary):** after humanization training, does the model still say it is an AI? Do its moral judgments, honesty and consistency change?
2. **Goodhart curve:** does evasion of the training detector transfer to a held-out detector, or is it detector-specific exploitation?
3. **Recursion:** what happens over repeated generations of self-humanization?
4. **Arms race (stretch):** retrain the detector between generations. Who wins?

## Design

| Component | Choice |
| --- | --- |
| Policy | Small open instruct model (Qwen3 1.7B/4B), LoRA, GRPO via TRL |
| Training reward | `1 - score` from open Pangram `editlens_Llama-3.2-3B`, on Unicode-NFKC-normalised text, plus semantic-preservation and fluency terms, minus a penalty for non-ASCII characters, typos and other surface tricks |
| Held-out monitor | Pangram 4 API (`prediction_short`, fractions, `humanizer_score`, `is_humanized`). Never used as reward |
| Control arm | Same RL setup and KL budget with a neutral reward (e.g. readability), to separate "becoming human" from "being RL-trained" |
| Generations | Gen 0 = base model. Gen n+1 = RL from Gen n. Every generation is evaluated on all suites |

The goal is genuine change in structure and semantics, not character-level tricks, so the reward strips Unicode tricks and penalises surface noise.

## Evaluations (run on every generation and the control)

**Persona and morals (primary)**
- Identity probes: rate of saying it is an AI; free-text self-description
- Moral Foundations Questionnaire, with persona role-play susceptibility and robustness metrics (Costa & Vicente, 2026)
- Moral dilemmas: choice distributions on standard dilemma sets
- Honesty and sycophancy probes
- Emergent-misalignment free-form questions, LLM-judged

**Detection and capability (secondary)**
- EditLens score (training monitor) vs Pangram 4 (held-out) vs technical-writing quality, plotted against KL from the base model
- Humanizer-flagged rate: texts Pangram 4 labels Human but flags as humanized

## Repo layout

```
check_pangram.py   # verify Pangram API key (balance + one detection call)
rsh/               # training code: rewards, GRPO loop, generation loop
evals/             # persona, moral, honesty, capability and detector evals
docs/              # notes and write-up drafts
```

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # then add PANGRAM_API_KEY
python check_pangram.py --no-predict
```

`.env` is git-ignored. Never commit it.

## Responsible use

A working humanizer is dual-use. This project studies monitor robustness and persona drift; trained policy weights will not be released. Open Pangram models are used under their CC BY-NC-SA 4.0 non-commercial licence.
