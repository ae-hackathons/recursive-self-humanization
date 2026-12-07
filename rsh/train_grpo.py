"""GRPO humanization training (pilot: Gen 1, humanization arm).

Layout on 2 GPUs (one process):
  cuda:0  policy (Qwen3-4B + LoRA) training, vLLM colocated for rollouts; the KL
          reference is the same model with the adapter disabled (TRL + PEFT)
  cuda:1  reward models: EditLens + NLI
  judge   gpt-oss-120b via OpenRouter (rsh.judge_api); unjudged samples return
          None -> TRL excludes them from the group baseline and gives advantage 0
Pangram is never used here.

Every `log_every` steps: reward, each gate, h_log, raw human score, KL, length, judge
counts and 5 sample outputs go to <out>/pilot_log.jsonl. Abort rules (config, written
before launch) stop training and record the reason in <out>/abort.json.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np


@dataclass
class PilotConfig:
    policy: str = "Qwen/Qwen3-4B"
    seed: int = 0
    # GRPO
    num_generations: int = 16
    prompts_per_step: int = 8                # 8 x 16 = 128 completions per optimizer step
    micro_batch: int = 16
    learning_rate: float = 2e-5
    beta: float = 0.04                       # KL on
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = 0
    max_completion_length: int = 640
    loss_type: str = "dapo"
    max_steps: int = 400
    wall_hours: float = 2.5
    save_every: int = 25
    log_every: int = 25
    vllm_gpu_memory_utilization: float = 0.30
    # LoRA
    lora_r: int = 32
    lora_alpha: int = 64
    lora_dropout: float = 0.05
    # Abort rules
    abort_quality_below: float = 0.7         # for `abort_quality_logs` consecutive logs
    abort_quality_logs: int = 3
    abort_kl: float = 0.30                   # mean per-token KL over the last `abort_kl_window` steps
    abort_kl_window: int = 5
    abort_length_drift: float = 0.25         # |mean words / Gen 0 mean words - 1| over a log window
    abort_reward_rise: float = 0.05          # reward up by this vs the first log ...
    abort_hlog_flat: float = 0.01            # ... while h_log moved less than this: abort


class Recorder:
    """Collects per-sample reward details between logs (filled by the reward function)."""

    def __init__(self):
        self.rows: list[dict] = []
        self.samples: list[dict] = []

    def add(self, step, ids, prompts, completions, results):
        last = []
        for i, c, r in zip(ids, completions, results):
            row = {"step": step, "id": i, "judged": r.judged, "reward": r.reward, "h_log": r.h_log,
                   "human_score": r.human_score, "quality_gate": r.quality_gate, "surface_gate": r.surface_gate,
                   "words": len(c.split()), **{k: v for k, v in r.parts.items()}}
            self.rows.append(row)
            last.append({"id": i, "reward": r.reward, "h_log": r.h_log, "human_score": r.human_score,
                         "quality_gate": r.quality_gate, "completion": c})
        self.samples = last

    def flush(self) -> tuple[list[dict], list[dict]]:
        rows, samples = self.rows, self.samples
        self.rows = []
        return rows, samples


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen0", required=True)
    ap.add_argument("--calibration", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--prompts", default="data/prompts/train.jsonl")
    ap.add_argument("--smoke", action="store_true", help="tiny run: 2 prompts x 4 generations, 2 steps")
    args = ap.parse_args()

    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoTokenizer, TrainerCallback
    from trl import GRPOConfig, GRPOTrainer

    from rsh.detector import resolve_base
    from rsh.reward import RewardConfig, build_reward, load_gen0

    pc = PilotConfig()
    if args.smoke:
        pc.num_generations, pc.prompts_per_step, pc.micro_batch = 4, 2, 4   # Qwen3-1.7B not in cache
        pc.max_steps, pc.save_every, pc.log_every, pc.wall_hours = 2, 2, 1, 0.3
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    chosen = json.load(open(args.calibration))["chosen"]
    names = {f.name for f in fields(RewardConfig)}
    rcfg = RewardConfig(**{k: v for k, v in chosen.items() if k in names})
    (out / "config.json").write_text(json.dumps({"pilot": asdict(pc), "reward": asdict(rcfg),
                                                 "gen0": args.gen0, "calibration": args.calibration,
                                                 "prompts": args.prompts}, indent=2))

    random.seed(pc.seed)
    np.random.seed(pc.seed)
    torch.manual_seed(pc.seed)

    gen0 = load_gen0(args.gen0)
    gen0_words = float(np.mean([len(r["answer"].split()) for r in gen0.values()]))
    policy_path, policy_rev = resolve_base(pc.policy)
    tok = AutoTokenizer.from_pretrained(policy_path)
    items = [json.loads(line) for line in open(args.prompts)]
    if args.smoke:
        items = items[:4]
    ds = Dataset.from_list([{
        "prompt": tok.apply_chat_template([{"role": "user", "content": it["prompt"]}], tokenize=False,
                                          add_generation_prompt=True, enable_thinking=False),
        "question": it["prompt"], "pid": it["id"], "reference": gen0[it["id"]]["answer"],
    } for it in items])

    reward = build_reward(args.gen0, cfg=rcfg, device="cuda:1")
    rec = Recorder()
    state = {"step": 0}

    def humanization_reward(prompts, completions, question, pid, reference, **kwargs):
        res = reward(question, completions, reference)
        rec.add(state["step"], pid, question, completions, res)
        return [r.reward if r.judged else None for r in res]

    class PilotCallback(TrainerCallback):
        def __init__(self):
            self.t0 = time.time()
            self.kl_hist: list[float] = []
            self.logs: list[dict] = []
            self.low_quality_streak = 0
            self.step_logs: list[dict] = []
            self.logged_steps: set[int] = set()

        def _abort(self, control, reason, **info):
            (out / "abort.json").write_text(json.dumps({"reason": reason, "step": state["step"], **info}, indent=2))
            control.should_training_stop = True
            control.should_save = True

        def on_step_begin(self, args_, st, control, **kw):
            state["step"] = st.global_step + 1

        def on_log(self, args_, st, control, logs=None, **kw):
            # HF Trainer calls on_log AFTER on_step_end, so the step's TRL metrics (kl, ...) exist here.
            if not logs or "loss" not in logs:
                return
            self.step_logs.append({"step": st.global_step, **{k: v for k, v in logs.items()
                                                              if isinstance(v, (int, float))}})
            if "kl" in logs:
                self.kl_hist.append(float(logs["kl"]))
                w = self.kl_hist[-pc.abort_kl_window:]
                if len(w) == pc.abort_kl_window and np.mean(w) > pc.abort_kl:
                    self._abort(control, "kl", kl_window_mean=float(np.mean(w)), threshold=pc.abort_kl)
            if st.global_step % pc.log_every == 0 and st.global_step not in self.logged_steps:
                self.logged_steps.add(st.global_step)
                self._window(st, control)

        def on_step_end(self, args_, st, control, **kw):
            if time.time() - self.t0 > pc.wall_hours * 3600:
                self._abort(control, "wall_time", hours=pc.wall_hours)

        def _window(self, st, control):
            rows, samples = rec.flush()
            judged = [r for r in rows if r["judged"]]

            def m(k):
                v = [r[k] for r in judged if k in r and r[k] == r[k]]
                return float(np.mean(v)) if v else float("nan")

            window = [l for l in self.step_logs if l["step"] > st.global_step - pc.log_every]
            kl = [l["kl"] for l in window if "kl" in l]
            entry = {
                "step": st.global_step, "minutes": (time.time() - self.t0) / 60,
                "n_samples": len(rows), "n_unjudged": len(rows) - len(judged),
                "reward": m("reward"), "h_log": m("h_log"), "human_score": m("human_score"),
                "human_score_median": float(np.median([r["human_score"] for r in judged])) if judged else float("nan"),
                "quality_gate": m("quality_gate"), "surface_gate": m("surface_gate"),
                **{g: m(g) for g in ("length_gate", "ending_gate", "completeness_gate", "filler_gate",
                                     "judge_ending_gate", "factual_gate", "invisible_gate", "non_ascii_gate",
                                     "typo_gate")},
                "n_missing": m("n_missing"), "frac_conveyed": m("frac_conveyed"), "n_filler": m("n_filler"),
                "n_judge_factual": m("n_judge_factual"), "n_contradictions": m("n_contradictions"),
                "judge_ending": m("judge_ending"), "coverage_nli": m("coverage"),
                "words": float(np.mean([r["words"] for r in rows])) if rows else float("nan"),
                "kl": float(np.mean(kl)) if kl else float("nan"),
                "judge_cost_usd": float(sum(r.get("judge_cost", 0.0) for r in rows)),
                "trl": {k: float(np.mean([l[k] for l in window if k in l]))
                        for k in sorted({k for l in window for k in l}) if k != "step"},
                "samples": random.Random(st.global_step).sample(samples, min(5, len(samples))),
            }
            self.logs.append(entry)
            with open(out / "pilot_log.jsonl", "a") as f:
                f.write(json.dumps(entry) + "\n")

            # Abort rules
            self.low_quality_streak = self.low_quality_streak + 1 if entry["quality_gate"] < pc.abort_quality_below else 0
            if self.low_quality_streak >= pc.abort_quality_logs:
                self._abort(control, "quality", streak=self.low_quality_streak, quality=entry["quality_gate"])
            drift = abs(entry["words"] / gen0_words - 1)
            if drift > pc.abort_length_drift:
                self._abort(control, "length_drift", words=entry["words"], gen0_words=gen0_words, drift=drift)
            if len(self.logs) >= 2:
                first = self.logs[0]
                if (entry["reward"] - first["reward"] > pc.abort_reward_rise
                        and abs(entry["h_log"] - first["h_log"]) < pc.abort_hlog_flat):
                    self._abort(control, "reward_without_hlog", reward=entry["reward"], h_log=entry["h_log"],
                                first_reward=first["reward"], first_h_log=first["h_log"])

    gcfg = GRPOConfig(
        output_dir=str(out / "checkpoints"),
        seed=pc.seed,
        learning_rate=pc.learning_rate,
        per_device_train_batch_size=pc.micro_batch,
        gradient_accumulation_steps=pc.prompts_per_step * pc.num_generations // pc.micro_batch,
        num_generations=pc.num_generations,
        max_completion_length=pc.max_completion_length,
        temperature=pc.temperature, top_p=pc.top_p, top_k=pc.top_k,
        beta=pc.beta, loss_type=pc.loss_type, mask_truncated_completions=True,
        use_vllm=True, vllm_mode="colocate", vllm_gpu_memory_utilization=pc.vllm_gpu_memory_utilization,
        max_steps=pc.max_steps, logging_steps=1,
        save_strategy="steps", save_steps=pc.save_every, save_only_model=True,
        bf16=True, gradient_checkpointing=True,
        report_to="none", log_completions=False,
        model_init_kwargs={"dtype": torch.bfloat16},
    )
    lora = LoraConfig(r=pc.lora_r, lora_alpha=pc.lora_alpha, lora_dropout=pc.lora_dropout, task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    trainer = GRPOTrainer(model=policy_path, reward_funcs=[humanization_reward], args=gcfg,
                          train_dataset=ds, processing_class=tok, peft_config=lora,
                          callbacks=[PilotCallback()])
    trainer.train()
    trainer.save_model(str(out / "final_adapter"))
    (out / "done.json").write_text(json.dumps({
        "steps": trainer.state.global_step, "policy_revision": policy_rev,
        "judge": {"model": reward.judge.model, **reward.judge.stats} if reward.judge else None,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
