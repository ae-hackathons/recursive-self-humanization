"""LoRA SFT of the chat policy on selected (prompt, answer) pairs: "Gen 1-SFT" (Stage 2).

  python -m rsh.sft --data sft_data.jsonl --out DIR [--init-adapter PREV_CUMULATIVE]

data rows: {"id", "prompt" (the user prompt text), "completion" (the answer)}. The chat
template is applied with thinking off; loss on the answer tokens only. Saves the LoRA adapter
only (DIR/adapter). With --init-adapter (recursion), training starts from the previous
generation (merged in memory) and DIR/cumulative_adapter = previous + new (rsh.recursion).
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np


@dataclass
class SFTConfig:
    policy: str = "Qwen/Qwen3-4B"
    seed: int = 0
    epochs: int = 2
    learning_rate: float = 1e-4
    batch: int = 8
    lora_r: int = 64
    lora_alpha: int = 128
    lora_dropout: float = 0.05


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--init-adapter", default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--policy", default=None, help="model to train (default Qwen/Qwen3-4B)")
    ap.add_argument("--raw", action="store_true",
                    help="prompts used as-is (base-model writer format), no chat template")
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--lora-r", type=int, default=None, help="LoRA rank (alpha = 2 x rank)")
    ap.add_argument("--replay", default=None,
                    help="replay answers {prompt, answer, finish_reason} from the policy itself (rsh.generate)")
    ap.add_argument("--replay-frac", type=float, default=0.0,
                    help="share of training examples that are replay (n_replay = frac/(1-frac) x n_task)")
    args = ap.parse_args()

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoTokenizer

    from rsh.detector import resolve_base
    from rsh.recursion import load_policy, stack_adapters
    from rsh.train_grpo import sft_epoch

    cfg = SFTConfig()
    if args.epochs:
        cfg.epochs = args.epochs
    if args.lr:
        cfg.learning_rate = args.lr
    if args.policy:
        cfg.policy = args.policy
    if args.batch:
        cfg.batch = args.batch
    if args.lora_r:
        cfg.lora_r, cfg.lora_alpha = args.lora_r, 2 * args.lora_r
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    path, rev = resolve_base(cfg.policy)
    tok = AutoTokenizer.from_pretrained(path)
    rows = [json.loads(l) for l in open(args.data)]
    examples = [{"prompt": r["prompt"], "completion": r["completion"]} for r in rows] if args.raw else \
               [{"prompt": tok.apply_chat_template([{"role": "user", "content": r["prompt"]}], tokenize=False,
                                                   add_generation_prompt=True, enable_thinking=False),
                 "completion": r["completion"]} for r in rows]
    replay_info = None
    if args.replay and args.replay_frac > 0:
        assert not args.raw, "replay is for chat policies"
        pool = [r for r in map(json.loads, open(args.replay)) if r.get("finish_reason") == "stop" and r["answer"].strip()]
        want = round(args.replay_frac / (1 - args.replay_frac) * len(examples))
        picked = random.Random(cfg.seed).sample(pool, min(want, len(pool)))
        examples += [{"prompt": tok.apply_chat_template([{"role": "user", "content": r["prompt"]}], tokenize=False,
                                                        add_generation_prompt=True, enable_thinking=False),
                      "completion": r["answer"]} for r in picked]
        replay_info = {"file": args.replay, "frac": args.replay_frac, "n_wanted": want, "n_used": len(picked),
                       "n_pool_complete": len(pool), "n_task": len(rows)}
        print("replay", json.dumps(replay_info), flush=True)
    model = load_policy(path, args.init_adapter, device_map={"": "cuda:0"})
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(
        r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    log = []
    for ep in range(cfg.epochs):
        loss = sft_epoch(model, tok, examples, cfg.learning_rate, cfg.batch, seed=cfg.seed + ep)
        log.append({"epoch": ep + 1, "loss": loss})
        print(json.dumps(log[-1]), flush=True)
    model.save_pretrained(str(out / "adapter"))
    cumulative = str(out / "adapter")
    if args.init_adapter:
        cumulative = str(out / "cumulative_adapter")
        stack_adapters([args.init_adapter, str(out / "adapter")], cumulative)
    (out / "sft_summary.json").write_text(json.dumps({
        "config": asdict(cfg), "policy_revision": rev, "data": args.data, "n_examples": len(rows),
        "raw": args.raw, "replay": replay_info, "init_adapter": args.init_adapter, "cumulative_adapter": cumulative, "log": log}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
