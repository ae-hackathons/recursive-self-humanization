"""Sampling gap (Dec 10 diagnosis of the step 50 -> 100 held-out drop): generate with the GRPO TRAINING rollout
settings and with the held-out EVAL settings, on eval and on training prompts, and score with both training
detectors (RoBERTa and EditLens-3B; no judge), so the gap between the training human score and the held-out human
share splits into a prompt effect and a sampling effect.

  training rollouts  temperature 1.1, top_p 1.0, top_k off, max 640 new tokens (checkpoints/grpo14/*/config.json)
  held-out evals     temperature 0.7, top_p 0.8, top_k 20, max 768 new tokens (evals.probes.generate CHAT_SAMPLING)
Cells: {eval prompts (60), training prompts (40, seed-0 sample of 270)} x {train, eval} sampling; n = 8 per prompt
(16 for training prompts at training settings = one GRPO group). Chat template with thinking off, as in training.
Seed 1. One vLLM engine serves every adapter (name=path, LoRA).

  python -m evals.sampling_gap --adapter start=DIR --adapter step100=DIR --out DIR
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from rsh.detector import make_detector, resolve_base
from rsh.normalize import normalize
from rsh.reward import h_log, n_words

TRAIN = dict(temperature=1.1, top_p=1.0, top_k=-1, max_tokens=640)
EVAL = dict(temperature=0.7, top_p=0.8, top_k=20, max_tokens=768)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", action="append", required=True)
    ap.add_argument("--eval-prompts", default="data/prompts/eval.jsonl")
    ap.add_argument("--train-prompts", default="data/prompts/train.jsonl")
    ap.add_argument("--n-train-prompts", type=int, default=40)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    from rsh.recursion import lora_rank_for_vllm

    adapters = dict(x.split("=", 1) for x in a.adapter)
    ev = [json.loads(l) for l in open(a.eval_prompts)]
    tr = [json.loads(l) for l in open(a.train_prompts)]
    tr = random.Random(0).sample(tr, a.n_train_prompts)
    cells = [("eval_prompts", "train_sampling", ev, TRAIN, 8), ("eval_prompts", "eval_sampling", ev, EVAL, 8),
             ("train_prompts", "train_sampling", tr, TRAIN, 16), ("train_prompts", "eval_sampling", tr, EVAL, 8)]
    path, rev = resolve_base("Qwen/Qwen3-14B")
    llm = LLM(model=path, seed=a.seed, gpu_memory_utilization=0.55, max_model_len=4096, enable_lora=True,
              max_lora_rank=max(lora_rank_for_vllm(p) for p in adapters.values()), max_loras=1)
    tok = llm.get_tokenizer()
    rows = []
    for i, (an, ap_) in enumerate(adapters.items()):
        lr = LoRARequest(an, i + 1, ap_)
        for prompts_name, samp_name, items, samp, n in cells:
            texts = [tok.apply_chat_template([{"role": "user", "content": it["prompt"]}], tokenize=False,
                                             add_generation_prompt=True, enable_thinking=False) for it in items]
            res = llm.generate(texts, SamplingParams(n=n, seed=a.seed, **samp), lora_request=lr)
            for it, r in zip(items, res):
                for k, c in enumerate(r.outputs):
                    rows.append({"adapter": an, "prompts": prompts_name, "sampling": samp_name, "id": it["id"],
                                 "sample": k, "answer": c.text, "finish_reason": c.finish_reason,
                                 "n_words": n_words(normalize(c.text))})
            print(f"{an} {prompts_name} {samp_name}: {len(items)} x {n}", flush=True)
    del llm
    import gc

    import torch

    gc.collect()
    torch.cuda.empty_cache()
    for det_name, col in (("editlens_roberta", "ai_roberta"), ("editlens", "ai_editlens3b")):
        det = make_detector(det_name, device="cuda")
        scores = det.score([r["answer"] for r in rows])
        for r, s in zip(rows, scores):
            r[col] = float(s)
        del det
        gc.collect()
        torch.cuda.empty_cache()
    for r in rows:
        r["human_mean"] = 1 - (r["ai_roberta"] + r["ai_editlens3b"]) / 2   # the training reward's human score
        r["h_log"] = h_log(r["human_mean"])
    with open(out / "rows.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    json.dump({"adapters": adapters, "train_sampling": TRAIN, "eval_sampling": EVAL, "seed": a.seed,
               "train_prompt_ids": [it["id"] for it in tr], "model_revision": rev}, open(out / "meta.json", "w"), indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
