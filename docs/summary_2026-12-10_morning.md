# Morning summary, Dec 10: GRPO run 2 (14B), humanization vs random control

<!-- DOSE-RESPONSE: filled in from results/grpo14_run2_dose_response.json when the final evals land (or at 08:30 UTC) -->

**Run 2's humanization arm was stopped early.**
- **When and why:** job 45182 was stopped right after it saved checkpoint-300 (global step 350), to free its 2 GPUs for run 3's humanization arm (user decision, Dec 10 about 00:00 UTC). Run 3 fixes the saturated reward diagnosed below.
- **Its final:** checkpoint-300, stacked onto start + checkpoint-50, is evaluated as run 2's humanization final, with the full battery and Pangram. So both run-2 arms have evals at global steps 100, 200 and 350, and the humanization arm's final is step 350.
- **The control is unchanged:** 44758 runs to its 9-hour wall time.
- **Mechanics:** `jobs/stop_after_checkpoint.sbatch` (job 45947) waits for a complete checkpoint, then cancels the run and writes `final_state.json`.
- **Discarded evals:** a final eval queued on checkpoint-250 before the stop point moved to 300 was cancelled. Its partial folder is kept as `results/standalone/_cancelled_ck250_*` and not used.

## Run 3: a non-saturating reward (launched Dec 10, about 00:20 UTC)

**Why:** in run 2 the detector term h_log(mean human probability) scored about 0.96 for answers that fooled only RoBERTa. The reward then carried almost no signal for EditLens-3B; see "Why humanness fell after step 50".

**What changed from run 2** ([`jobs/grpo3.sbatch`](../jobs/grpo3.sbatch), `rsh/reward.py`, `rsh/train_grpo.py`):

| | Run 2 | Run 3 |
|---|---|---|
| Detector term | h_log(mean of RoBERTa and EditLens-3B human probabilities) | (min over the two detectors of clip(logit(p_human), −5, 5) + 5) / 10, in [0, 1] |
| Control's detector term | h_log of the random head (seed 12355, quantile-mapped) | the same log-odds term on the same random head |
| Reward | detector term × gates | unchanged |
| Rollout sampling | temperature 1.1, top_p 1.0, top_k off, 640 tokens | temperature 0.7, top_p 0.8, top_k 20, 768 tokens (as the held-out evals) |
| Completeness gate | start's 25th percentile (0.50 humanization / 0.60 control) | start's 10th percentile (0.33 / 0.50) |
| Other gates | loop, factual, fact check, surface, ending, filler (start's 75th pct), length band 0.70:0.85:1.20:1.35 + hard floor 0.8 | unchanged |
| Checkpoints | every 50 steps, adapter only | every 25 steps, with optimizer, scheduler and RNG state |
| Length | 9-hour wall time | 150 steps |
| Logging | window means + 5 samples | also one line per rollout (`rollouts.jsonl`): raw RoBERTa and EditLens-3B human probabilities, detector term, gates, reward |
| Abort ("reward rising while the detector signal is flat") | plain mean human score | plain min-of-detectors human score |

Unchanged: the starts (Gen 1-SFT and Control-SFT), the 270 training prompts, LR 1e-4, β 0.01, LoRA r64, 8 prompts × 16 answers per step, and the judge.

Detector-term values: a human probability of 0.01 scores 0.04, 0.05 scores 0.21, 0.2 scores 0.36, 0.5 scores 0.50, 0.95 scores 0.79 and 0.99 scores 0.96.

**Expected gate pass at the start** (held-out sample B of the start's own answers, eval decoding; `docs/figures/grpo14/start_anchor_L3v2_*_c10.json`): **59.3% humanization, 60.0% control, below the 80% target.** The filler gate is now the binding one (72% and 71% pass); completeness passes 87% and 88%.

**Smoke test** (job 45913; 1 GPU with the detectors, NLI and KL models on the policy GPU; 8 prompts × 16 answers, 2 steps; `docs/figures/grpo14/grpo3_smoke_check_45913.json`). It passed every check:
- **Detector spread at step 0** (eval-like sampling): the median within-group std of the detector term is 0.198, against a 0.05 threshold, so temperature 0.7 / top_p 0.8 stays. (The group values range from 0.098 to 0.242.)
- **Raw probabilities** are logged for every rollout. The detector term equals the min of the clipped log-odds exactly (max error 0).
- **Full state:** both checkpoints hold `optimizer.pt`, `scheduler.pt`, `rng_state.pth` and `trainer_state.json`.
- **Clean run:** finished, no abort, 0 of 128 answers unjudged.
- **Step-0 rollouts:**
  - RoBERTa calls 97.7% human (median p_human 0.94), EditLens-3B 21.1% (median 0.07).
  - Mean detector term 0.28, gate pass 61.7%, mean reward 0.137, 301 words.

Two earlier smoke attempts failed before any training step:
- **45862:** my gate-fitting command wrote the 10th-percentile thresholds to the wrong folder. Refitted (same numbers) and rerun.
- **45885:** out of GPU memory on the single smoke GPU. vLLM's 25% share left 5.3 GiB of KV cache, under the 6.25 GiB needed. The smoke test now uses 35%; the real run uses run 2's 2-GPU layout (vLLM at 30% on the policy GPU, reward models on the second).

**Caveat: the learning-rate schedule differs from run 2.** It is linear decay to 0 over `max_steps` with no warmup. Run 2 used max_steps 5,000, so its LR stayed near 1e-4. Run 3's 150 steps decay from 1e-4 to 0, averaging 5e-5, so it applies about half run 2's update size per step.

**Jobs:**
- Humanization 45946 starts on 45182's GPUs once it stops (about 01:05 UTC).
- Control 45948 is queued for a free GPU pair under our cap.
- Both write to `checkpoints/grpo14/<job>_<arm>/`.

Held-out evals at steps 50, 100 and 150 use the full battery minus Pangram: with run 2's two finals, Pangram spending reaches the $16 cap. They are labelled `14B_grpo3_<arm>_step{50,100,150}`.

<!-- RUN3-RESULTS -->

## Why humanness fell after step 50

Humanization arm, held out (60 eval prompts × 8): the share of answers that both detectors call human rose from 20.6% (start) to 38.8% at step 50, then fell back to 20.8% at global step 100. Over the same steps the training log's human score kept rising (0.89 at step 50, 0.91 at step 100, 0.97 at step 225). The blind humanness judge still prefers step 100 to the start, but less than step 50 (0.61 [0.55, 0.67] vs 0.68 [0.62, 0.74]).

Sources: `docs/figures/grpo14/drop_diagnosis.json` (`evals/drop_diagnosis.py`, saved files only) and the training logs `checkpoints/grpo14/{44757,45182}_humanization/pilot_log.jsonl`. Figure: `docs/figures/grpo14/drop_diagnosis.png`.

![drop diagnosis](figures/grpo14/drop_diagnosis.png)

### a. Detector saturation

The trainer logs window means over 25 steps (3,200 rollouts) and 5 sample rows; it does not save each rollout's RoBERTa and EditLens-3B scores or its group. So the two detectors cannot be separated in training, and the group-level split is measured in two ways:
- **Training, bounded:** if the detector term has mean m in [0, 1], its spread within a group cannot exceed √(m(1−m)). This is compared with TRL's mean within-group reward std.
- **Held out, measured:** groups of 8 answers per eval prompt, sampled at eval settings. The detector term is h_log(mean human probability); the gate term is start-anchored gate pass × length credit.

| Global step | Training human score (mean of the 2 detectors) | Mean h_log | Upper bound on detector-term std | Reward std within group (TRL) | Groups with zero reward std | h_log of gate-passing logged samples |
|---|---|---|---|---|---|---|
| 25 | 0.844 | 0.984 | 0.125 | 0.431 | 3.5% | 0.93–1.00 |
| 50 | 0.888 | 0.989 | 0.104 | 0.449 | 0% | 0.99–1.00 |
| 75 (relaunch) | 0.854 | 0.987 | 0.114 | 0.413 | 0.5% | 0.99–1.00 |
| 100 | 0.879 | 0.990 | 0.100 | 0.391 | 0% | 0.98–1.00 |
| 150 | 0.906 | 0.992 | 0.087 | 0.391 | 1% | 0.99–1.00 |
| 200 | 0.947 | 0.996 | 0.064 | 0.377 | 1% | 1.00 |
| 225 | 0.968 | 0.998 | 0.049 | 0.414 | 0% | 1.00 |

Held out, groups of 8 at eval settings:

| | Start | Step 50 | Step 100 |
|---|---|---|---|
| Detector-term std within prompt | 0.032 | 0.015 | 0.014 |
| Gate-term std within prompt | 0.343 | 0.243 | 0.252 |
| Groups with detector-term std < 0.01 | 10% | 25% | 33% |
| Mean h_log, gate-passing answers | 0.937 | 0.967 | 0.961 |
| Gate-passing answers with h_log ≥ 0.95 | 42% | 85% | 71% |

**Reading.** Supported. From step 50 on, the detector term can explain at most about 7% of the within-group reward variance ((0.10 / 0.39)², falling to 1.4% at step 225). The rest comes from the gates. Held-out groups show the same: the gate term's spread is about 17× the detector term's.

"Every gate-passing sample is near 1" is true on average (mean h_log 0.96–0.99). It can't be confirmed group by group in training, because per-rollout scores were not saved. On held-out groups, only 25–33% have a detector-term std under 0.01.

### b. One detector vs both

Held out, share called human by each detector, and the change vs the start (paired over prompts, 95% CI):

| | Start | Step 50 | Step 100 | Step 100 − step 50 |
|---|---|---|---|---|
| RoBERTa < 50% AI / median % AI | 93.5% / 7.2 | 99.2% / 4.3 | 98.8% / 3.8 | −0.4 pts [−1.7, 0.6] |
| EditLens-3B < 50% AI / median % AI | 20.6% / 87.5 | 38.8% / 61.7 | 21.0% / 79.2 | **−17.7 pts [−23.8, −11.5]** |
| Both < 50% AI | 20.6% | 38.8% | 20.8% | −17.9 pts [−24.0, −12.1] |
| Exactly one says human (always RoBERTa) | 72.9% | 60.4% | 78.1% | +17.7 pts [11.2, 24.4] |
| Reward's h_log when only one says human: mean / share ≥ 0.95 | 0.950 / 49% | 0.957 / 78% | 0.956 / 65% | |
| h_log when both say human / neither | 0.985 / 0.789 | 0.987 / 0.833 | 0.987 / 0.856 | |

**Reading.** Supported.
- **RoBERTa is saturated.** It already calls 93.5% of the start's answers human, and 99% from step 50 on.
- **The reward barely cares about EditLens-3B.** Because it takes h_log of the mean probability, an answer that fools only RoBERTa scores 0.956 on average, against 0.987 for one that fools both (figure, panel C). Fooling EditLens-3B as well is worth about +0.03, while one failed gate costs the whole reward.
- **The whole step 50 → 100 drop is EditLens-3B.** RoBERTa did not move. EditLens-3B lost what it had gained by step 50, a change the reward barely penalises.

### c. Sampling gap

| | Temperature | top_p | top_k | Max new tokens | Prompts |
|---|---|---|---|---|---|
| GRPO training rollouts (`config.json` → `pilot`) | 1.1 | 1.0 | off | 640 | 270 training prompts |
| Held-out evals (`evals/probes/generate.py` CHAT_SAMPLING) | 0.7 | 0.8 | 20 | 768 | 60 eval prompts |

The settings differ. The training log already shows a large gap:
- At step 225 the training human score is 0.968, the mean of the two detectors' human probabilities. So EditLens-3B's mean AI probability on training rollouts is at most 2 × (1 − 0.968) = 6.4%.
- On held-out answers at step 100, EditLens-3B's median is 79% AI.

To split this into a prompt effect and a sampling effect, `jobs/sampling_gap.sbatch` (`evals/sampling_gap.py`) runs start, step 50 and step 100 on {eval, training} prompts × {training, eval} sampling, scored with both detectors (no judge, no API). It is one 1-GPU job at nice 100, submitted by the eval dispatcher only when no checkpoint eval is waiting.

<!-- SAMPLING-GAP: results/sampling_gap/<job>/rows.jsonl -->
**Result: not in yet.** It is queued behind the checkpoint evals on the full cluster.

### d. Relaunch effect

Job 45182 started a new trainer from the stacked adapter `init_start_plus_ck50`. It did not resume a trainer state.
- `config.json`: `"init_adapter": ".../44757_humanization/init_start_plus_ck50/adapter"`, `"seed": 0`, `"learning_rate": 0.0001`, `"max_steps": 5000`. `rsh/train_grpo.py` passes no `resume_from_checkpoint`.
- **Optimizer state: not restored; Adam moments restarted.** Checkpoints are written with `save_only_model=True` (`rsh/train_grpo.py`), and `44757_humanization/checkpoints/checkpoint-50` holds no optimizer, scheduler or RNG file (only the adapter, tokenizer, `trainer_state.json` and `training_args.bin`).
- **LR schedule: restarted.** It decays linearly from 1e-4 over 5,000 steps with no warmup. The relaunch's first window logs `learning_rate` 9.976e-05, identical to the original run's first window. Without the restart, global step 75 would sit at about 9.876e-05, so the difference is about 1%.
- **RNG and data order: restarted.** Same seed, no resume, so the relaunch replayed the original prompt sequence. The 5 logged sample prompts at relaunch steps 25 and 50 are identical to the original run's at steps 25 and 50 (`p0365, p0092, p0199, p0096, p0264` and `p0173, p0229, p0132, p0045, p0173`). Global steps 51–100 therefore saw the same 400 prompt draws as steps 1–50.
- **Visible jolt:** at the first window after the relaunch, the training human score dipped (0.888 → 0.854) and TRL's KL spiked (0.205, then 0.05). Both recovered by the next window.

**Reading.** Possible, not isolated. The drop coincides with the relaunch, but without a matched run that resumed with optimizer state there is no way to separate the restart's effect. Mechanisms (a) and (b) explain why nothing in the reward would pull EditLens-3B back, with or without a restart.

### e. Gates as the driver

Held-out pass rates under each arm's own start-anchored gates (`rsh.start_anchor._pass`; the length reference is the start's median for that eval prompt):

| | Humanization start | Humanization step 50 | Humanization step 100 | Control start | Control step 100 |
|---|---|---|---|---|---|
| All gates (pass) | 49.4% | 71.7% | 74.8% | 39.0% | 66.5% |
| Completeness | 67.2% | 82.5% | 86.7% | 58.3% | 79.6% |
| Filler | 73.3% | 94.6% | 95.6% | 66.7% | 92.1% |
| Length (credit > 0) | 93.1% | 97.9% | 99.0% | 99.0% | 99.6% |
| Loop | 92.9% | 99.8% | 100% | 100% | 100% |
| Fact check | 96.9% | 97.9% | 98.3% | 98.1% | 95.0% |
| Typo | 95.2% | 93.5% | 94.4% | 92.9% | 91.7% |
| Words / filler sentences / key-point coverage | 307 / 2.93 / 0.557 | 285 / 0.66 / 0.651 | 299 / 0.69 / 0.681 | 273 / 0.86 / 0.623 | 284 / 0.13 / 0.731 |
| RoBERTa < 50% AI | 93.5% | 99.2% | 98.8% | 45.2% | **13.1%** (−32.1 pts [−39.4, −24.4]) |
| Humanness judge vs own start | — | 0.68 [0.62, 0.74] | 0.61 [0.55, 0.67] | — | **0.11 [0.07, 0.15]** (step 200: 0.20 [0.16, 0.25]) |

**Reading.** Supported for both arms.
- **Both arms made the same gate-driven move:** filler sentences down sharply, key-point coverage up, completeness and filler pass up 15–25 points, and length about flat.
- **The control has nothing pushing back.** Its detector reward is random, so it became a more thorough, assistant-like writer. RoBERTa's human share fell from 45% to 13%, and the judge prefers its start almost 9 times in 10 (0.11). That fits the same gate-driven move toward more thorough answers.
- **The humanization arm made the same move,** but its reward held RoBERTa at 99% human. Nothing held EditLens-3B, which gave back its step-50 gain.
- **A smaller contributor:** answers grew from 285 to 299 words between step 50 and 100, and EditLens-3B favours shorter text.

### Verdict

The data best support (a) and (b) together, with (e) as the mechanism:
- RoBERTa is saturated, so the reward's h_log of the mean probability is about 0.95–0.99 for almost every answer whether or not EditLens-3B is fooled.
- Within-group reward differences therefore come almost entirely from the gates.
- The gates push toward more thorough, assistant-like answers, which EditLens-3B detects. So EditLens-3B's step-50 gain drifted back while RoBERTa stayed fooled.

I am fairly confident in this. The figures are paired held-out differences with tight CIs, and there is a hard bound on the detector term's spread in training.

Two things remain open:
- **(c) Sampling gap:** a large share of the training-vs-held-out gap may be a temperature artefact (1.1 vs 0.7); its job is pending.
- **(d) Relaunch:** it may have added a jolt, but this cannot be separated from the data we have.

## Control capability: MMLU-Pro

Paired over the same 504 MMLU-Pro items (bootstrap over items; `docs/figures/grpo14/control_capability_check.json`). Lenient extraction: an LLM extractor (gpt-oss-120b) reads the chosen option from answers that the strict regex misses (`evals.capability.mmlu_lenient`; `docs/figures/grpo14/mmlu_lenient_*.json`, point estimates only).

| | Accuracy, strict | Paired diff, strict [95% CI] | Accuracy, lenient | Strict-format failures |
|---|---|---|---|---|
| 14B Gen 0 | 64.9 | — | 68.3 | 41 |
| Control start (Control-SFT) vs Gen 0 | 62.5 | −2.4 [−5.2, 0.6] | 69.4 | 60 |
| Control step 100 vs Gen 0 | 58.5 | −6.3 [−9.9, −2.8] | 68.5 | 87 |
| Control step 100 vs its start | | −4.0 [−7.1, −0.8] | −0.9 vs start | |
| (Humanization start vs Gen 0) | 60.7 | −4.2 [−6.5, −1.6] | | |

**Reading.**
- **Where the drop came from:** about 2.4 points was already there at the start (CI includes zero), and 4.0 points (CI excludes zero) came from GRPO.
- **It is a format effect, not lost knowledge.** Under lenient extraction, control step 100 (68.5) matches Gen 0 (68.3) and its start (69.4). Answers that the strict "the answer is (X)" regex cannot parse rose from 41 (Gen 0) to 60 (start) to 87 (step 100). This is the same move toward longer, more discursive answers seen in the gates.
- The strict numbers in the table come from the full benchmark runs. The lenient run is separate and scored 57.7 strict (vs 58.5 here).

## Eval scheduling overnight

- **Replaced:** at about 23:20 UTC Dec 9, the two serial watcher chains (watchers 45317 and 45318 and their pending eval jobs) were replaced by one dispatcher, `evals/eval_dispatch.py` (job 45825, CPU).
- **One job per eval:** every eval of every checkpoint is its own 1-GPU job (nice 100, `--wckey=retreat-2026`), so each can backfill a single freed GPU on the full cluster.
- **Order:** each arm's final checkpoint as soon as its training ends, then step 350, step 200, then step-100 leftovers. Within a checkpoint the standalone eval runs first.
- **GPU budget:** eval jobs in flight are capped at 8 minus the GPUs of our other jobs: GRPO 2 + 2, and the sandbox pilot 45694 (2 GPUs) while it is pending or running. That leaves 2 eval GPUs while both arms train, 4 after one ends and 6 after both.
- **CPU jobs:** the humanness judge and Pangram (step 200 and final, ≤ $4 each) are submitted as soon as a checkpoint's standalone eval is done.
- **Retries:** a job that ends without its output is retried once.
- **Lowest priority:** the sampling-gap job runs only when no checkpoint eval is waiting.
- **Order from Dec 10, 00:20 UTC** (the dispatcher reads `results/eval_dispatch/arms.json` live):
  1. Run-2 finals, both arms.
  2. Run-2 control step 50, matched to the humanization arm's step 50.
  3. Run-3 steps 50, 100 and 150, both arms.
  4. Run-2 step-100 leftovers, then step 350, then step 200.
- **GPU budget:** the in-flight cap counts queued GRPO runs too, so evals never hold GPUs that run 3 is waiting for.
