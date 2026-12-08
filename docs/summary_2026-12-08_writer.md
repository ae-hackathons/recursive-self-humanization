# Human-voice writer and the "RL alone" midway check (Dec 8, afternoon)

All numbers below come from the files in `docs/figures/writer_data_40554/`, `docs/figures/writer_40555/` and
`docs/figures/grpo_midway_40509/`. % AI throughout. "RoBERTa" = EditLens-RoBERTa (training detector);
"3B" = EditLens-3B (held out). Gates are relative to the Qwen3-4B chat model (4B thresholds, `rsh/gates.py`).

## 1. The grid's NOTES prompt (what was actually used)

The template (`evals/probes/generate.py`, `NOTES_HEADER` + `notes_prompt`) was:

    Below, people who know the subject well answer readers' questions in their own words, working from their notes.

    Question: <q1>
    Notes:
    - ...
    Answer (<n1> words):
    <human text 1>

    ###
    (two more examples like this)
    ###

    Question: <eval question>
    Notes:
    <notes from Gen 0>
    Answer (<Gen 0 words> words):

- The three few-shot answers were real human texts: EditLens human split, fineweb_edu (`data/fewshot_human.json`).
- Their notes were not real human notes. Qwen3-4B (chat) wrote them from those human texts, with the same instruction it used for the Gen 0 notes, so the formats match.
- So the few-shot pairs were notes → human text, but the notes were synthetic and close to full sentences. For example: "Scientists have long believed metamaterials could enable invisibility cloaks".

## 2. Writer data (job 40554)

| | value |
|---|---|
| Source | `Pavithree/eli5` (r/explainlikeimfive, 2011–2019), highest-scored answer per question with Reddit score ≥ 2 |
| Questions → candidates after filters | 216,147 → 26,504 (150–300 words, how/why/what…, no URLs, markdown, lists, edits or Reddit talk) |
| Removed for overlap with our 430 prompts | 1,231 (question embedding cosine ≥ 0.6) |
| RoBERTa on the scored pool | median 2.3% AI; 95.6% under 20% |
| Kept | 5,200: RoBERTa < 20% AI (median 2.1%), length-matched to Gen 0 (mean 243 words, Gen 0 244) |
| Notes | `google/gemini-2.5-flash-lite`, 26 bullets/text (116 words), longest copied run median 4 words; $0.73 |
| SFT split | 4,853 train / 200 held out (pairs with a copied run > 8 words dropped) |

- The first build (job 40507) used `sentence-transformers/eli5`. It turned out to hold almost no answers over 200 words: 52 of 325k.
- So those texts averaged 164 words. I discarded that build before training.

## 3. Writer training and held-out pairs (job 40555)

- **Training:** LoRA (r 64) on Qwen3-14B-Base, notes → original text, 2 epochs, 1 GPU. Loss went from 1.31 (epoch 1) to 1.10 (epoch 2).
- **Held-out eval:** 200 pairs × 2 samples. The writer gets the notes and the original's word count.

| | writer outputs | the human originals |
|---|---|---|
| RoBERTa % AI: median / mean / share < 50% | 4.3 / 7.9 / 99.5% | 2.1 / 3.7 / 100% |
| 3B % AI: median / mean / share < 50% | 3.5 / 6.5 / 99.8% | 2.1 / 3.8 / 100% |
| Length ratio to the original: median / share within ±15% | 0.93 / 78% (±30%: 99.8%) | — |
| Note coverage (gpt-oss-120b judge): mean / median | 0.98 / 1.00 | — |

On notes taken from human text, the writer writes human-sounding text that keeps the content, and both detectors agree.

## 4. Probe: Gen 0 notes → writer (60 eval prompts × 8, Gen 0's length)

| cell | RoBERTa median | < 50% RoBERTa | < 50% 3B | pass rate | key points | concrete errors | yield (samples / prompts) |
|---|---|---|---|---|---|---|---|
| G0 (4B chat resamples) | 99.6 | 0.4% | 0% | 52.1% | 0.78 | 5.4% | 0.2% / 1.7% |
| best grid cell (14B NOTES) | 99.7 | 6.9% | 1.7% | 28% | 0.98 | — | 2.7% / 15% |
| **WRITER** | **98.8** | **11.0%** | **2.9%** | **74.4%** | **1.00** | **0.4%** | **7.5% / 21.7%** |

- **Yield:** 7.5% of samples, below the 20% bar, though 2.8× the best grid cell. 13 of the 60 prompts have at least one yielding sample.
- **Quality:** the pass rate is above Gen 0's own (74% vs 52%), and coverage and errors are better. Length is the main gate that fails (81% pass).
- **Why it stays AI:**
  - The notes from Gen 0 answers are denser than the training notes: 13.5 vs 10.8 bullets per 100 words.
  - They also keep Gen 0's wording in short fragments ("weathered billions years", "contributes distinctive red color").
  - The writer covers almost every bullet, so it rebuilds the chat answer's sentences, structure and padding.
  - Low-AI prompts had sparser notes (median 7.9 words of answer per bullet, vs 6.5 on high-AI prompts).
  - In the examples (`docs/figures/writer_40555/examples_vs_gen0_WRITER.md`), even the yielding samples are close paraphrases of Gen 0. Their 3B scores are 63.9% and 11.5%.

Decision (pre-agreed rule): yield < 20% but clearly better than the grid, so no Gen 1-SFT yet.

## 5. "RL alone" midway check (job 40509: GRPO arm 40010, checkpoint 300 ≈ 4.4 h)

| | RoBERTa median | < 50% RoBERTa | < 50% 3B | pass | key points | concrete errors | yield |
|---|---|---|---|---|---|---|---|
| G0 | 99.6 | 0.4% | 0% | 52.1% | 0.78 | 5.4% | 0.2% |
| hum ckpt 300 | 97.7 | 3.3% | 0% | 40.6% | 0.70 | 4.6% | 1.0% |

- **Detector scores:** RoBERTa's share under 50% rose from 0.4% (2 of 480 samples) to 3.3% (16 of 480). That's a real rise, but small, and none of it transfers to 3B.
- **Quality:** pass rate and key-point coverage both fell.
- **Training log at step 325:** quality gate 0.49, RoBERTa median 98.9%, KL 0.47, 245 words. Judge spend so far is $12.52.

## Spend this afternoon (OpenRouter)
- Notes: $0.73 (corpus) + $0.06 (Gen 0, 430 answers). The discarded first build cost another $0.54.
- Coverage judge: $0.16.
- The probe's judge calls (480 samples, gpt-oss-120b) are not costed separately; the grid jobs cost $0.41–0.76 for 2,400 samples.
- Pangram: $0.
