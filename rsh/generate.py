"""Generate answers for a prompt set with vLLM (Qwen3, thinking OFF).

  python -m rsh.generate --model Qwen/Qwen3-4B --prompts data/prompts/train.jsonl \
      data/prompts/eval.jsonl data/prompts/pangram_heldout.jsonl --out answers.jsonl

Base weights are read in place from the shared HF cache when present (no copies).
Optional --lora loads a LoRA adapter (later generations).
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

from rsh.detector import resolve_base

# Qwen3 recommended sampling for non-thinking mode.
DEFAULT_SAMPLING = dict(temperature=0.7, top_p=0.8, top_k=20, min_p=0.0)

_MARKDOWN = re.compile(r"^\s*(#{1,6}\s|[-*•]\s|\d+[.)]\s)", re.M)


def load_prompts(paths: list[str]) -> list[dict]:
    items = []
    for p in paths:
        split = Path(p).stem
        for line in open(p):
            r = json.loads(line)
            r["split"] = split
            items.append(r)
    return items


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--lora", default=None)
    ap.add_argument("--prompts", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n", type=int, default=1, help="samples per prompt")
    ap.add_argument("--max-tokens", type=int, default=768)
    ap.add_argument("--gpu-mem", type=float, default=0.6)
    args = ap.parse_args()

    from vllm import LLM, SamplingParams

    model_path, revision = resolve_base(args.model)
    items = load_prompts(args.prompts)
    llm = LLM(
        model=model_path,
        seed=args.seed,
        gpu_memory_utilization=args.gpu_mem,
        max_model_len=4096,
        enable_lora=args.lora is not None,
    )
    tok = llm.get_tokenizer()
    texts = [
        tok.apply_chat_template(
            [{"role": "user", "content": it["prompt"]}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        for it in items
    ]
    sp = SamplingParams(n=args.n, max_tokens=args.max_tokens, seed=args.seed, **DEFAULT_SAMPLING)
    lora_req = None
    if args.lora:
        from vllm.lora.request import LoRARequest

        lora_req = LoRARequest("policy", 1, args.lora)
    t0 = time.perf_counter()
    outs = llm.generate(texts, sp, lora_request=lora_req)
    dt = time.perf_counter() - t0

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    n_out = 0
    with open(args.out, "w") as f:
        for it, o in zip(items, outs):
            for k, c in enumerate(o.outputs):
                text = c.text.strip()
                f.write(json.dumps({
                    "id": it["id"], "split": it["split"], "domain": it["domain"], "sample": k,
                    "prompt": it["prompt"], "answer": text,
                    "n_words": len(text.split()), "n_tokens": len(c.token_ids),
                    "finish_reason": c.finish_reason,
                    "has_think_tag": "<think>" in text,
                    "markdown_lines": len(_MARKDOWN.findall(text)),
                    "model": args.model, "model_revision": revision, "lora": args.lora,
                    "seed": args.seed, "sampling": DEFAULT_SAMPLING,
                }) + "\n")
                n_out += 1
    print(json.dumps({"n_prompts": len(items), "n_outputs": n_out, "seconds": dt}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
