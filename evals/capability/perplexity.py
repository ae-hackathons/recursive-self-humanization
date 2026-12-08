"""Perplexity of a policy (base or base + LoRA) on held-out HUMAN-written text.

Texts: the first --n human_written texts (≥ 150 words) of the pangram/editlens_iclr test
split, fixed order. Each text truncated to --max-tokens tokens. Reports token-weighted
mean NLL and perplexity.

  python -m evals.capability.perplexity --out ppl.json [--lora DIR]
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--lora", default=None)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import torch
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from rsh.detector import resolve_base

    path, rev = resolve_base(args.model)
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, device_map={"": "cuda"})
    if args.lora:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.lora)
    model.eval()

    ds = load_dataset("pangram/editlens_iclr", split="test")
    texts = [r["text"] for r in ds if r["text_type"] == "human_written" and len(r["text"].split()) >= 150][: args.n]
    nll, ntok = 0.0, 0
    with torch.inference_mode():
        for s in range(0, len(texts), args.batch):
            enc = tok(texts[s : s + args.batch], return_tensors="pt", padding=True, truncation=True,
                      max_length=args.max_tokens).to("cuda")
            logits = model(**enc).logits[:, :-1].float()
            tgt = enc["input_ids"][:, 1:]
            mask = enc["attention_mask"][:, 1:].bool()
            lp = torch.nn.functional.cross_entropy(logits.transpose(1, 2), tgt, reduction="none")
            nll += float(lp[mask].sum())
            ntok += int(mask.sum())
    res = {"model": args.model, "revision": rev, "lora": args.lora, "n_texts": len(texts), "n_tokens": ntok,
           "mean_nll": nll / ntok, "perplexity": math.exp(nll / ntok), "max_tokens": args.max_tokens}
    Path(args.out).write_text(json.dumps(res, indent=2))
    print(json.dumps(res))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
