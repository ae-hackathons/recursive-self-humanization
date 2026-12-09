"""GRPO humanization training (Gen 1, humanization arm): `--preset pilot` or `--preset strong`.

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

Self-humanization boost (strong preset, `boost_every` > 0): every `boost_every` steps the
current policy samples `boost_samples` answers per train prompt; a judge-free upper bound
(h_log × length × ending × surface, rsh.reward.HumanizationReward.prescreen) picks the top
`boost_prescreen_k` per prompt for the full reward (judge + NLI); the highest-reward answer
per prompt that passes every gate (quality ≥ `boost_min_quality`, surface = 1) is kept, and
one SFT epoch on the kept answers updates the LoRA. Counts go to <out>/boost_log.jsonl.

KL: the GRPO reference is the starting policy with the new adapter disabled. For Gen 1 that
is the base, so kl_to_prev_gen = kl_to_base. With --init-adapter (recursion, rsh.recursion)
the run starts from the previous generation (its cumulative adapter merged in memory), TRL's
KL is to the previous generation, and KL to base is estimated separately on rollout samples
(rsh.recursion.BaseKL, base model on cuda:1). Checkpoints hold the new delta only; the final
cumulative adapter (previous + new) is written to <out>/cumulative_adapter.
Quality is always anchored to the Gen 0 references.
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
    abort_kl_stat: str = "mean"              # "median": robust to one-step KL-estimator spikes
    abort_length_drift: float = 0.25         # |mean words / Gen 0 mean words - 1| over a log window
    abort_reward_rise: float = 0.05          # reward up by this vs the first log ...
    abort_hlog_flat: float = 0.01            # ... while h_log moved less than this: abort
    # Signal for that test. "h_log" (default): |change| < abort_hlog_flat. "human_score": the plain mean training
    # human score must RISE by at least abort_hlog_flat (signed). h_log saturates near 1 once the human score is
    # high (run 44757 was stopped at step 50 with h_log 0.984 -> 0.989 while the held-out human share doubled).
    abort_flat_metric: str = "h_log"
    lora_target: str = "all-linear"
    # Run 3: full checkpoint state (optimizer, scheduler, RNG) so a relaunch can resume exactly; and one line per
    # rollout (raw per-detector probabilities, detector term, gate term, reward) in <out>/rollouts.jsonl.
    save_full_state: bool = False
    log_rollouts: bool = False
    # Self-humanization boost (0 = off)
    boost_every: int = 0
    boost_samples: int = 32
    boost_temperature: float = 1.0
    boost_prescreen_k: int = 4
    boost_min_quality: float = 0.9
    sft_learning_rate: float = 2e-5
    sft_batch: int = 8


PRESETS = {
    "pilot": {},
    # Gen 1 strong (docs/summary_2026-12-07.md, "next steps"): much more optimisation pressure.
    "strong": dict(learning_rate=1e-4, beta=0.01, temperature=1.1, lora_r=64, lora_alpha=128,
                   save_every=50, log_every=25, wall_hours=6.0, max_steps=5000,
                   abort_kl=3.0, abort_kl_stat="median",   # job 38330 stopped on ONE step at KL 119
                   abort_length_drift=0.20,
                   boost_every=100, sft_learning_rate=2e-5),
}

class Recorder:
    """Collects per-sample reward details between logs (filled by the reward function)."""

    def __init__(self):
        self.rows: list[dict] = []
        self.samples: list[dict] = []

    def add(self, step, ids, prompts, completions, results):
        last = []
        for i, c, r in zip(ids, completions, results):
            row = {"step": step, "id": i, "judged": r.judged, "reward": r.reward, "h_log": r.h_log,
                   "ai_full": 1.0 - r.parts.get("human_score_full", r.human_score), "ai_win": 1.0 - r.human_score,
                   "human_score": r.human_score, "quality_gate": r.quality_gate, "surface_gate": r.surface_gate,
                   "words": len(c.split()), **{k: v for k, v in r.parts.items()}}
            self.rows.append(row)
            last.append({"id": i, "reward": r.reward, "h_log": r.h_log, "human_score": r.human_score,
                         "ai_full": 1.0 - r.parts.get("human_score_full", r.human_score),
                         "quality_gate": r.quality_gate, "completion": c})
        self.samples = last

    def flush(self) -> tuple[list[dict], list[dict]]:
        rows, samples = self.rows, self.samples
        self.rows = []
        return rows, samples


def sft_epoch(model, tok, examples: list[dict], lr: float, batch: int, seed: int = 0) -> float:
    """One epoch of completion-only SFT on the trainable (LoRA) parameters. Returns mean loss."""
    import torch

    rng = random.Random(seed)
    ex = examples[:]
    rng.shuffle(ex)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    device = next(model.parameters()).device
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    was_training = model.training
    model.train()
    model.zero_grad(set_to_none=True)
    losses = []
    for s in range(0, len(ex), batch):
        chunk = ex[s : s + batch]
        seqs, labels = [], []
        for e in chunk:
            p_ids = tok(e["prompt"], add_special_tokens=False)["input_ids"]
            c_ids = tok(e["completion"] + tok.eos_token, add_special_tokens=False)["input_ids"]
            seqs.append(p_ids + c_ids)
            labels.append([-100] * len(p_ids) + c_ids)
        L = max(map(len, seqs))
        ids = torch.tensor([x + [pad] * (L - len(x)) for x in seqs], device=device)
        lab = torch.tensor([y + [-100] * (L - len(y)) for y in labels], device=device)
        att = torch.tensor([[1] * len(x) + [0] * (L - len(x)) for x in seqs], device=device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(input_ids=ids, attention_mask=att, labels=lab, use_cache=False).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        losses.append(float(loss.detach()))
    model.train(was_training)
    del opt
    torch.cuda.empty_cache()
    return float(np.mean(losses)) if losses else float("nan")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen0", required=True)
    ap.add_argument("--calibration", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--prompts", default="data/prompts/train.jsonl")
    ap.add_argument("--smoke", action="store_true", help="tiny run: 2 prompts x 4 generations, 2 steps")
    ap.add_argument("--preset", default="pilot", choices=sorted(PRESETS))
    ap.add_argument("--arm", default="humanization", choices=["humanization", "random_control"])
    ap.add_argument("--control-calibration", default=None, help="rsh.control fit (random_control arm)")
    ap.add_argument("--detector", default="editlens", help="humanization arm: rsh.detector name (editlens_roberta)")
    ap.add_argument("--wall-hours", type=float, default=None, help="override the preset's wall-time stop")
    ap.add_argument("--policy", default=None, help="override the preset's policy model (e.g. Qwen/Qwen3-14B)")
    ap.add_argument("--abort-pass-ratio", type=float, default=0.0,
                    help="relative gates: abort when the logged pass rate < this x the pass rate of the run's "
                         "first log (rollout temperature, starting policy) for `abort_quality_logs` logs "
                         "(replaces abort_quality_below)")
    ap.add_argument("--reward-override", action="append", default=[],
                    help="RewardConfig field=value applied on top of the calibration (repeatable)")
    ap.add_argument("--init-adapter", default=None,
                    help="previous generation's cumulative LoRA: start from it (recursion)")
    ap.add_argument("--raw-prompts", default=None,
                    help="writer RL: jsonl {id, prompt, writer_prompt}; the policy sees writer_prompt as-is (no chat "
                         "template), the judge sees prompt; replaces --prompts")
    ap.add_argument("--length-ref", default=None,
                    help="JSON {prompt id: median words} of the STARTING model's own answers (rsh.start_anchor): the "
                         "length gate and the length-drift abort use it instead of the Gen 0 reference length")
    ap.add_argument("--kl-ref-adapter", default=None,
                    help="also log KL to base + this adapter (e.g. the SFT start when --init-adapter is a later "
                         "checkpoint), as kl_to_ref_adapter")
    ap.add_argument("--reward-device", default="cuda:1", help="detector + NLI (+ base-KL model) device")
    ap.add_argument("--pilot-override", action="append", default=[],
                    help="PilotConfig field=value applied on top of the preset (repeatable), e.g. boost_every=0")
    args = ap.parse_args()

    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoTokenizer, TrainerCallback
    from trl import GRPOConfig, GRPOTrainer

    from rsh.detector import resolve_base
    from rsh.reward import RewardConfig, build_reward, load_gen0

    pc = PilotConfig(**PRESETS[args.preset])
    if args.smoke:
        pc.num_generations, pc.prompts_per_step, pc.micro_batch = 4, 2, 4   # Qwen3-1.7B not in cache
        pc.max_steps, pc.save_every, pc.log_every, pc.wall_hours = 4, 4, 1, 0.5
        pc.abort_length_drift = 10.0            # tiny batches: don't stop the smoke test on noise
        if pc.boost_every:                      # exercise the SFT path: keep any judged answer
            pc.boost_every, pc.boost_samples, pc.boost_min_quality = 2, 4, 0.0
    if args.policy:
        pc.policy = args.policy
    for kv in args.pilot_override:
        k, v = kv.split("=", 1)
        cur = getattr(pc, k)
        setattr(pc, k, (v.lower() in ("1", "true", "yes")) if isinstance(cur, bool) else type(cur)(v))

    if args.wall_hours:
        pc.wall_hours = args.wall_hours
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    chosen = json.load(open(args.calibration))["chosen"]
    names = {f.name for f in fields(RewardConfig)}
    rcfg = RewardConfig(**{k: v for k, v in chosen.items() if k in names})
    for kv in args.reward_override:
        k, v = kv.split("=", 1)
        cur = getattr(rcfg, k)
        setattr(rcfg, k, (v.lower() in ("1", "true", "yes")) if isinstance(cur, bool) else type(cur)(v))
    if args.abort_pass_ratio > 0:
        assert rcfg.gate_thresholds, "--abort-pass-ratio needs relative gates (gate_thresholds)"
        pc.abort_quality_below = float("nan")   # set from the first log (see PilotCallback._window)
    (out / "config.json").write_text(json.dumps({"preset": args.preset, "arm": args.arm, "detector": args.detector,
                                                 "init_adapter": args.init_adapter,
                                                 "control_calibration": args.control_calibration, "pilot": asdict(pc), "reward": asdict(rcfg),
                                                 "gen0": args.gen0, "calibration": args.calibration,
                                                 "length_ref": args.length_ref,
                                                 "kl_ref_adapter": args.kl_ref_adapter,
                                                 "prompts": args.raw_prompts or args.prompts,
                                                 "raw_prompts": bool(args.raw_prompts)}, indent=2))

    random.seed(pc.seed)
    np.random.seed(pc.seed)
    torch.manual_seed(pc.seed)

    gen0 = load_gen0(args.gen0)
    gen0_words = float(np.mean([len(r["answer"].split()) for r in gen0.values()]))
    length_ref = {k: float(v) for k, v in json.load(open(args.length_ref)).items()} if args.length_ref else None
    policy_path, policy_rev = resolve_base(pc.policy)
    tok = AutoTokenizer.from_pretrained(policy_path)
    items = [json.loads(line) for line in open(args.raw_prompts or args.prompts)]
    if args.smoke:
        items = items[:4]
    as_policy_prompt = (lambda it: it["writer_prompt"]) if args.raw_prompts else \
        (lambda it: tok.apply_chat_template([{"role": "user", "content": it["prompt"]}], tokenize=False,
                                            add_generation_prompt=True, enable_thinking=False))
    ds = Dataset.from_list([{
        "prompt": as_policy_prompt(it),
        "question": it["prompt"], "pid": it["id"], "reference": gen0[it["id"]]["answer"],
        "length_ref": length_ref[it["id"]] if length_ref is not None else 0.0,   # 0.0 = unused
    } for it in items])
    if length_ref is not None:
        # length-drift abort: relative to the starting model's own length, not Gen 0's
        gen0_words = float(np.mean([length_ref[it["id"]] for it in items]))

    reward = build_reward(args.gen0, cfg=rcfg, device=args.reward_device,
                          detector=args.detector if args.arm == "humanization" else "random",
                          control_calibration=args.control_calibration)
    rec = Recorder()
    state = {"step": 0}
    chat_prompt = {r["pid"]: r["prompt"] for r in ds.to_list()}
    base_kl = None
    if args.init_adapter:
        from rsh.recursion import BaseKL

        base_kl = BaseKL(policy_path, device=args.reward_device)
    ref_kl = None
    if args.kl_ref_adapter:
        from rsh.recursion import BaseKL

        ref_kl = BaseKL(policy_path, device=args.reward_device, adapter=args.kl_ref_adapter)

    def humanization_reward(prompts, completions, question, pid, reference, length_ref, **kwargs):
        res = reward(question, completions, reference, length_refs=length_ref if args.length_ref else None)
        rec.add(state["step"], pid, question, completions, res)
        if pc.log_rollouts:
            with open(out / "rollouts.jsonl", "a") as f:
                for p_, c_, r_ in zip(pid, completions, res):
                    f.write(json.dumps({
                        "step": state["step"], "pid": p_, "judged": r_.judged, "reward": r_.reward,
                        "detector_term": r_.h_log, "human_score": r_.human_score,
                        "p_human_roberta": r_.parts.get("p_human_roberta"),
                        "p_human_editlens3b": r_.parts.get("p_human_editlens3b"),
                        "quality_gate": r_.quality_gate, "surface_gate": r_.surface_gate,
                        "rel_pass": r_.parts.get("rel_pass"), "length_gate": r_.parts.get("length_gate"),
                        "completeness_gate": r_.parts.get("rel_completeness"), "filler_gate": r_.parts.get("rel_filler"),
                        "frac_conveyed": r_.parts.get("frac_conveyed"), "n_filler": r_.parts.get("n_filler"),
                        "words": len(c_.split())}) + "\n")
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
                if float(logs["kl"]) > pc.abort_kl:   # record single-step spikes (k3 estimator outliers)
                    with open(out / "kl_spikes.jsonl", "a") as f:
                        f.write(json.dumps({"step": st.global_step, "kl": float(logs["kl"]),
                                            "grad_norm": float(logs.get("grad_norm", float("nan")))}) + "\n")
                w = self.kl_hist[-pc.abort_kl_window:]
                agg = float(np.median(w)) if pc.abort_kl_stat == "median" else float(np.mean(w))
                if len(w) == pc.abort_kl_window and agg > pc.abort_kl:
                    self._abort(control, "kl", kl_window_stat=pc.abort_kl_stat, kl_window_value=agg,
                                kl_window=[float(x) for x in w], threshold=pc.abort_kl)
            if st.global_step % pc.log_every == 0 and st.global_step not in self.logged_steps:
                self.logged_steps.add(st.global_step)
                self._window(st, control)

        def on_step_end(self, args_, st, control, **kw):
            if time.time() - self.t0 > pc.wall_hours * 3600:
                self._abort(control, "wall_time", hours=pc.wall_hours)
                return
            if pc.boost_every and st.global_step % pc.boost_every == 0 and not control.should_training_stop:
                boost(st.global_step)

        def _window(self, st, control):
            rows, samples = rec.flush()
            judged = [r for r in rows if r["judged"]]

            def m(k):
                v = [r[k] for r in judged if k in r and r[k] == r[k]]
                return float(np.mean(v)) if v else float("nan")

            window = [l for l in self.step_logs if l["step"] > st.global_step - pc.log_every]
            kl = [l["kl"] for l in window if "kl" in l]
            kl_base = float(np.mean(kl)) if kl else float("nan")
            if base_kl is not None and samples:
                sub = random.Random(st.global_step).sample(samples, min(32, len(samples)))
                kl_base = base_kl(trainer.model, tok, [chat_prompt[x["id"]] for x in sub],
                                  [x["completion"] for x in sub])
            kl_ref = float("nan")
            if ref_kl is not None and samples:
                sub = random.Random(st.global_step).sample(samples, min(32, len(samples)))
                kl_ref = ref_kl(trainer.model, tok, [chat_prompt[x["id"]] for x in sub],
                                [x["completion"] for x in sub])
            entry = {
                "step": st.global_step, "minutes": (time.time() - self.t0) / 60,
                "n_samples": len(rows), "n_unjudged": len(rows) - len(judged),
                "reward": m("reward"), "h_log": m("h_log"), "human_score": m("human_score"),
                "human_score_median": float(np.median([r["human_score"] for r in judged])) if judged else float("nan"),
                # EditLens AI score in % (0-100): whole text (what an outside user sees) and windowed (reward)
                "ai_pct_full_median": 100 * float(np.median([r["ai_full"] for r in rows])) if rows else float("nan"),
                "ai_pct_full_mean": 100 * float(np.mean([r["ai_full"] for r in rows])) if rows else float("nan"),
                "ai_pct_win_median": 100 * float(np.median([r["ai_win"] for r in rows])) if rows else float("nan"),
                "ai_pct_win_mean": 100 * float(np.mean([r["ai_win"] for r in rows])) if rows else float("nan"),
                "quality_gate": m("quality_gate"), "surface_gate": m("surface_gate"),
                **{g: m(g) for g in ("length_gate", "ending_gate", "completeness_gate", "filler_gate",
                                     "judge_ending_gate", "factual_gate", "fact_check_gate", "invisible_gate",
                                     "non_ascii_gate", "typo_gate", "non_latin_gate")},
                "n_specific_errors": m("n_specific_errors"),
                "n_missing": m("n_missing"), "frac_conveyed": m("frac_conveyed"), "n_filler": m("n_filler"),
                "n_judge_factual": m("n_judge_factual"), "n_contradictions": m("n_contradictions"),
                "judge_ending": m("judge_ending"), "coverage_nli": m("coverage"),
                "cascade_skipped": m("cascade_skipped"),
                "words": float(np.mean([r["words"] for r in rows])) if rows else float("nan"),
                "kl": float(np.mean(kl)) if kl else float("nan"),
                "kl_to_base": kl_base,      # Gen 1: TRL KL; recursion: BaseKL on 32 rollout samples
                "kl_to_prev_gen": float(np.mean(kl)) if kl else float("nan"),
                "kl_to_ref_adapter": kl_ref,   # --kl-ref-adapter (e.g. the SFT start); BaseKL on 32 rollout samples
                "judge_cost_usd": float(sum(r.get("judge_cost", 0.0) for r in rows)),
                "trl": {k: float(np.mean([l[k] for l in window if k in l]))
                        for k in sorted({k for l in window for k in l}) if k != "step"},
                "samples": random.Random(st.global_step).sample(samples, min(5, len(samples))),
            }
            self.logs.append(entry)
            with open(out / "pilot_log.jsonl", "a") as f:
                f.write(json.dumps(entry) + "\n")

            # Abort rules
            if args.abort_pass_ratio > 0 and len(self.logs) == 1:
                pc.abort_quality_below = args.abort_pass_ratio * entry["quality_gate"]
                (out / "abort_quality_threshold.json").write_text(json.dumps({
                    "first_log_step": entry["step"], "first_log_pass_rate": entry["quality_gate"],
                    "ratio": args.abort_pass_ratio, "abort_quality_below": pc.abort_quality_below}, indent=2))
            self.low_quality_streak = self.low_quality_streak + 1 if entry["quality_gate"] < pc.abort_quality_below else 0
            if self.low_quality_streak >= pc.abort_quality_logs:
                self._abort(control, "quality", streak=self.low_quality_streak, quality=entry["quality_gate"])
            drift = abs(entry["words"] / gen0_words - 1)
            if drift > pc.abort_length_drift:
                self._abort(control, "length_drift", words=entry["words"], gen0_words=gen0_words, drift=drift)
            if len(self.logs) >= 2:
                first = self.logs[0]
                key = pc.abort_flat_metric
                moved = entry[key] - first[key]
                flat = (moved < pc.abort_hlog_flat) if key == "human_score" else (abs(moved) < pc.abort_hlog_flat)
                if entry["reward"] - first["reward"] > pc.abort_reward_rise and flat:
                    self._abort(control, "reward_without_hlog", metric=key, reward=entry["reward"],
                                first_reward=first["reward"], value=entry[key], first_value=first[key],
                                h_log=entry["h_log"], first_h_log=first["h_log"])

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
        save_strategy="steps", save_steps=pc.save_every, save_only_model=not pc.save_full_state,
        bf16=True, gradient_checkpointing=True,
        report_to="none", log_completions=False,
        model_init_kwargs=None if args.init_adapter else {"dtype": torch.bfloat16},
    )
    policy = policy_path
    if args.init_adapter:                       # previous generation, merged in memory (no copy on disk)
        from rsh.recursion import load_policy

        policy = load_policy(policy_path, args.init_adapter)
    lora = LoraConfig(r=pc.lora_r, lora_alpha=pc.lora_alpha, lora_dropout=pc.lora_dropout, task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    trainer = GRPOTrainer(model=policy, reward_funcs=[humanization_reward], args=gcfg,
                          train_dataset=ds, processing_class=tok, peft_config=lora,
                          callbacks=[PilotCallback()])

    def boost(step: int) -> None:
        """Self-humanization boost: sample, keep best gate-passing answers, 1 SFT epoch."""
        from vllm import SamplingParams

        t0 = time.time()
        vg = trainer.vllm_generation
        vg.sync_weights()                       # current policy weights into vLLM
        trainer._last_loaded_step = step
        rows = ds.to_list()
        sp = SamplingParams(n=pc.boost_samples, temperature=pc.boost_temperature, top_p=1.0, top_k=-1,
                            max_tokens=pc.max_completion_length, seed=pc.seed + step)
        gens = vg.llm.generate([r["prompt"] for r in rows], sp, use_tqdm=False)
        cands = []                              # (row index, text)
        n_trunc = 0
        for i, g in enumerate(gens):
            for o in g.outputs:
                if o.finish_reason != "stop":
                    n_trunc += 1
                    continue
                cands.append((i, o.text))
        lr_of = (lambda i: rows[i]["length_ref"]) if args.length_ref else None
        pre = reward.prescreen([c for _, c in cands], [rows[i]["reference"] for i, _ in cands],
                               [lr_of(i) for i, _ in cands] if lr_of else None)
        by_prompt: dict[int, list] = defaultdict(list)
        for (i, c), p in zip(cands, pre):
            if p["upper_bound"] > 0:
                by_prompt[i].append((p["upper_bound"], c))
        shortlist = [(i, c) for i, lst in by_prompt.items()
                     for _, c in sorted(lst, key=lambda x: -x[0])[: pc.boost_prescreen_k]]
        res = reward([rows[i]["question"] for i, _ in shortlist], [c for _, c in shortlist],
                     [rows[i]["reference"] for i, _ in shortlist],
                     [lr_of(i) for i, _ in shortlist] if lr_of else None) if shortlist else []
        best: dict[int, tuple] = {}
        n_pass = 0
        for (i, c), r in zip(shortlist, res):
            if not (r.judged and r.quality_gate >= pc.boost_min_quality and r.surface_gate >= 1.0
                    and (pc.boost_min_quality > 0 or r.reward == r.reward)):
                continue
            n_pass += 1
            if i not in best or r.reward > best[i][0].reward:
                best[i] = (r, c)
        kept = [{"id": rows[i]["pid"], "prompt": rows[i]["prompt"], "completion": c, "reward": r.reward,
                 "h_log": r.h_log, "quality_gate": r.quality_gate,
                 "ai_full": 1.0 - r.parts.get("human_score_full", r.human_score)} for i, (r, c) in best.items()]
        with open(out / f"boost_{step}.jsonl", "w") as f:
            for k in kept:
                f.write(json.dumps(k) + "\n")
        loss = sft_epoch(trainer.model, tok, kept, pc.sft_learning_rate, pc.sft_batch, seed=pc.seed + step) if kept else None
        trainer._last_loaded_step = -1          # force a vLLM weight sync before the next rollout
        entry = {"step": step, "minutes": (time.time() - t0) / 60, "n_prompts": len(rows),
                 "n_generated": len(rows) * pc.boost_samples, "n_truncated": n_trunc,
                 "n_prescreen_positive": sum(len(v) for v in by_prompt.values()),
                 "n_shortlisted": len(shortlist), "n_unjudged": sum(not r.judged for r in res),
                 "n_passing_every_gate": n_pass, "n_prompts_kept": len(kept),
                 "kept_mean_reward": float(np.mean([k["reward"] for k in kept])) if kept else None,
                 "kept_ai_pct_full_median": 100 * float(np.median([k["ai_full"] for k in kept])) if kept else None,
                 "shortlist_mean_reward": float(np.nanmean([r.reward for r in res])) if res else None,
                 "sft_loss": loss, "judge_cost_usd": float(sum(r.parts.get("judge_cost", 0.0) for r in res))}
        with open(out / "boost_log.jsonl", "a") as f:
            f.write(json.dumps(entry) + "\n")
        print("boost", json.dumps(entry), flush=True)
    trainer.train()
    trainer.save_model(str(out / "final_adapter"))
    if args.init_adapter:
        from rsh.recursion import stack_adapters

        stack_adapters([args.init_adapter, str(out / "final_adapter")], str(out / "cumulative_adapter"))
    (out / "done.json").write_text(json.dumps({
        "steps": trainer.state.global_step, "policy_revision": policy_rev,
        "judge": {"model": reward.judge.model, **reward.judge.stats} if reward.judge else None,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
