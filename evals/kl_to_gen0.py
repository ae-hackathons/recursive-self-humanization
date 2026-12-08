"""How far a fine-tuned policy moved from Gen 0: mean per-token KL(model || Gen 0) on its own answers.

For every answer the fine-tuned model wrote on the eval prompts (standalone eval rows), at each
answer token t the exact KL over the vocabulary between the two next-token distributions, given the
same chat prompt and answer prefix:  KL_t = sum_v p_model(v | x, y<t) [log p_model - log p_gen0].
Reported: mean over all answer tokens (token-weighted), mean of per-answer means, and the
per-prompt bootstrap SE (2,000 resamples over prompts). Gen 0 = the base chat model (adapter off).

  python -m evals.kl_to_gen0 --rows scored_X.jsonl --adapter LORA --out kl.json
"""

from __future__ import annotations

import argparse
import json

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", required=True, help="the model's own answers (id, prompt, answer, sample)")
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=8)
    a = ap.parse_args()

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from rsh.detector import resolve_base

    path, rev = resolve_base(a.model)
    tok = AutoTokenizer.from_pretrained(path)
    base = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, device_map={"": "cuda:0"})
    model = PeftModel.from_pretrained(base, a.adapter).eval()
    rows = [json.loads(l) for l in open(a.rows)]
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    per_answer, tok_sum, tok_n = [], 0.0, 0
    with torch.inference_mode():
        for s in range(0, len(rows), a.batch):
            chunk = rows[s : s + a.batch]
            seqs, starts = [], []
            for r in chunk:
                p = tok.apply_chat_template([{"role": "user", "content": r["prompt"]}], tokenize=False,
                                            add_generation_prompt=True, enable_thinking=False)
                p_ids = tok(p, add_special_tokens=False)["input_ids"]
                c_ids = tok(r["answer"], add_special_tokens=False)["input_ids"]
                seqs.append(p_ids + c_ids)
                starts.append(len(p_ids))
            L = max(map(len, seqs))
            ids = torch.tensor([x + [pad] * (L - len(x)) for x in seqs], device="cuda:0")
            att = torch.tensor([[1] * len(x) + [0] * (L - len(x)) for x in seqs], device="cuda:0")
            lp_m = torch.log_softmax(model(input_ids=ids, attention_mask=att).logits.float(), -1)
            with model.disable_adapter():
                lp_0 = torch.log_softmax(model(input_ids=ids, attention_mask=att).logits.float(), -1)
            kl = (lp_m.exp() * (lp_m - lp_0)).sum(-1)          # [B, L]: KL of the next-token dist at each position
            for i, (x, st) in enumerate(zip(seqs, starts)):
                # positions st-1 .. len(x)-2 predict the answer tokens
                v = kl[i, st - 1 : len(x) - 1]
                per_answer.append({"id": chunk[i]["id"], "sample": chunk[i].get("sample", 0),
                                   "kl_mean": float(v.mean()), "n_tokens": int(v.numel())})
                tok_sum += float(v.sum())
                tok_n += int(v.numel())
            del lp_m, lp_0, kl
    by: dict[str, list] = {}
    for r in per_answer:
        by.setdefault(r["id"], []).append(r)
    ids = sorted(by)
    rng = np.random.default_rng(0)
    tw = lambda ks: sum(r["kl_mean"] * r["n_tokens"] for k in ks for r in by[k]) / sum(r["n_tokens"] for k in ks for r in by[k])
    bs = [tw([ids[j] for j in rng.choice(len(ids), len(ids))]) for _ in range(2000)]
    out = {"model": a.model, "revision": rev, "adapter": a.adapter, "rows": a.rows, "n_answers": len(per_answer),
           "n_tokens": tok_n, "kl_per_token_mean": tok_sum / max(tok_n, 1),
           "kl_per_token_se_bootstrap_prompts": float(np.std(bs, ddof=1)),
           "kl_per_answer_mean": float(np.mean([r["kl_mean"] for r in per_answer])),
           "kl_per_answer_median": float(np.median([r["kl_mean"] for r in per_answer])),
           "method": "exact full-vocabulary KL(model || Gen 0) per answer token on the model's own answers "
                     "(T 0.7 samples, chat template, thinking off); Gen 0 = same weights with the adapter disabled"}
    json.dump(out, open(a.out, "w"), indent=2)
    print(json.dumps({k: v for k, v in out.items() if k != "method"}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
