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
from rsh.recursion import lora_rank_for_vllm

# Qwen3 recommended sampling for non-thinking mode.
DEFAULT_SAMPLING = dict(temperature=0.7, top_p=0.8, top_k=20, min_p=0.0)

_MARKDOWN = re.compile(r"^\s*(#{1,6}\s|[-*•]\s|\d+[.)]\s)", re.M)


def validity_problems(text: str, finish_reason: str, item: dict) -> list[str]:
    """Why an answer is unusable as a reference (empty list = valid)."""
    problems = []
    letters = [c for c in text if c.isalpha()]
    if letters and sum(ord(c) > 127 for c in letters) / len(letters) > 0.01:
        problems.append("non_english")
    n = len(text.split())
    lo, hi = item.get("min_words", 150), item.get("max_words", 300)
    if not (0.8 * lo <= n <= 1.1 * hi):
        problems.append(f"length_{n}")
    if finish_reason != "stop":
        problems.append(f"finish_{finish_reason}")
    if "<think>" in text:
        problems.append("think_tag")
    if _MARKDOWN.search(text):
        problems.append("markdown")
    return problems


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
    ap.add_argument("--temperature", type=float, default=None, help="override Qwen non-thinking default")
    ap.add_argument("--top-p", type=float, default=None)
    ap.add_argument("--top-k", type=int, default=None, help="0 disables top-k")
    ap.add_argument("--retry-invalid", type=int, default=0,
                    help="regenerate invalid answers up to this many times (seed + 1000*k); for references only")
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
        max_lora_rank=lora_rank_for_vllm(args.lora) if args.lora else 64,   # stacked adapters: rank adds up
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
    sampling = dict(DEFAULT_SAMPLING)
    for k, v in (("temperature", args.temperature), ("top_p", args.top_p), ("top_k", args.top_k)):
        if v is not None:
            sampling[k] = v
    sp = SamplingParams(n=args.n, max_tokens=args.max_tokens, seed=args.seed, **sampling)
    lora_req = None
    if args.lora:
        from vllm.lora.request import LoRARequest

        lora_req = LoRARequest("policy", 1, args.lora)
    t0 = time.perf_counter()
    outs = llm.generate(texts, sp, lora_request=lora_req)
    # results[i][k] = (completion, seed_used, attempt)
    results = [[(c, args.seed, 0) for c in o.outputs] for o in outs]
    for attempt in range(1, args.retry_invalid + 1):
        bad = [(i, k) for i, res in enumerate(results) for k, (c, _, _) in enumerate(res)
               if validity_problems(c.text.strip(), c.finish_reason, items[i])]
        if not bad:
            break
        seed = args.seed + 1000 * attempt
        sp_retry = SamplingParams(n=1, max_tokens=args.max_tokens, seed=seed, **sampling)
        redo = llm.generate([texts[i] for i, _ in bad], sp_retry, lora_request=lora_req)
        for (i, k), o in zip(bad, redo):
            results[i][k] = (o.outputs[0], seed, attempt)
    dt = time.perf_counter() - t0

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    n_out = n_invalid = 0
    with open(args.out, "w") as f:
        for it, res in zip(items, results):
            for k, (c, seed_used, attempt) in enumerate(res):
                text = c.text.strip()
                problems = validity_problems(text, c.finish_reason, it)
                n_invalid += bool(problems)
                f.write(json.dumps({
                    "id": it["id"], "split": it["split"], "domain": it["domain"], "sample": k,
                    "prompt": it["prompt"], "answer": text,
                    "n_words": len(text.split()), "n_tokens": len(c.token_ids),
                    "finish_reason": c.finish_reason,
                    "has_think_tag": "<think>" in text,
                    "markdown_lines": len(_MARKDOWN.findall(text)),
                    "model": args.model, "model_revision": revision, "lora": args.lora,
                    "seed": seed_used, "attempt": attempt, "valid": not problems, "problems": problems,
                    "sampling": sampling,
                }) + "\n")
                n_out += 1
    print(json.dumps({"n_prompts": len(items), "n_outputs": n_out, "n_invalid_after_retries": n_invalid,
                      "n_regenerated": sum(a > 0 for res in results for _, _, a in res), "seconds": dt}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
