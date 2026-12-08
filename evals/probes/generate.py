"""Stage 1 probes: human-like answers without training (no GPU training, generation only).

Variants (see docs/minimal_intervention_plan.md):
  G0  Qwen3-4B chat, no system prompt (Gen 0 resample; baseline)
  P0  Qwen3-4B chat + system prompt: write as a knowledgeable human expert, not an assistant
  P1  Qwen3-4B-Base, plain few-shot Q/A template with 3 human-written explanatory examples
  P2  Gen 0's answer rewritten by Qwen3-4B-Base (few-shot draft -> human rewrite template)
  P3  P2 applied again to its own output; rounds 2 and 3 (round 1 = P2)

  python -m evals.probes.generate --family chat --variants G0 P0 --prompts data/prompts/eval.jsonl \
      --gen0 gen0_scored.jsonl --n 8 --out DIR
  python -m evals.probes.generate --family base --variants P1 P2 P3 ... --out DIR

Writes DIR/<variant>.jsonl (P3 writes P3r2.jsonl and P3r3.jsonl). Each row: id, variant,
sample, prompt, answer, finish_reason, n_words, target_words.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from rsh.detector import resolve_base

SYSTEM_P0 = (
    "You are a knowledgeable human expert, not an AI assistant. Answer in your own voice, the way an "
    "experienced practitioner explains something to a curious person: plain, direct and specific, with "
    "natural rhythm. No headings, lists, bold text, or summary paragraph, and no assistant phrases."
)

P1_HEADER = "Below are answers to readers' questions, written by people who know the subject well.\n\n"
P2_HEADER = ("Below, drafts are rewritten by people who know the subject well, in their own words. Each "
             "rewrite keeps all the facts, numbers and names of the draft and is about the same length.\n\n")
SEP = "\n\n###\n\n"
STOPS = ["\n###", "\nQuestion:", "\nDraft:", "\n\n\n\n"]

CHAT_SAMPLING = dict(temperature=0.7, top_p=0.8, top_k=20)     # Qwen3 non-thinking defaults (as Gen 0)
BASE_SAMPLING = dict(temperature=0.8, top_p=0.95)


def n_words(t: str) -> int:
    return len(t.split())


def load_fewshot(path: str) -> list[dict]:
    """Human texts (and their ai_edited drafts) from the EditLens training data, by text_id."""
    from datasets import load_dataset

    spec = json.load(open(path))
    want = {e["text_id"]: e for e in spec["examples"]}
    ds = load_dataset("pangram/editlens_iclr", split="train")
    human = {r["text_id"]: r for r in ds if r["text_id"] in want}
    src = {human[t]["source_id"]: t for t in human}
    drafts = {}
    for r in ds:
        if r["text_type"] == "ai_edited" and r["source_id"] in src:
            t = src[r["source_id"]]
            h = n_words(human[t]["text"])
            if 0.85 <= n_words(r["text"]) / h <= 1.15 and t not in drafts:
                drafts[t] = r["text"]
    out = []
    for t, e in want.items():
        text = human[t]["text"].strip()
        lines = text.split("\n")
        if spec.get("strip_title_line") and len(lines) > 1 and not re.search(r"[.!?\"”]$", lines[0].strip()):
            text = "\n".join(lines[1:]).strip()
        out.append({"text_id": t, "question": e["question"], "human": text, "draft": drafts[t].strip()})
    return out


def p1_prompt(shots: list[dict], question: str, target: int) -> str:
    parts = [f"Question: {s['question']}\nAnswer ({n_words(s['human'])} words):\n{s['human']}" for s in shots]
    return P1_HEADER + SEP.join(parts + [f"Question: {question}\nAnswer ({target} words):\n"])


def p2_prompt(shots: list[dict], draft: str, target: int) -> str:
    parts = [f"Draft:\n{s['draft']}\n\nRewrite ({n_words(s['human'])} words):\n{s['human']}" for s in shots]
    return P2_HEADER + SEP.join(parts + [f"Draft:\n{draft}\n\nRewrite ({target} words):\n"])


def clean(text: str) -> str:
    return text.strip()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", choices=["chat", "base"], required=True)
    ap.add_argument("--variants", nargs="+", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--gen0", required=True, help="gen0_scored.jsonl (reference answers and lengths)")
    ap.add_argument("--fewshot", default="data/fewshot_human.json")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--rounds", type=int, default=3, help="P3: total rewrite rounds (round 1 = P2)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gpu-mem", type=float, default=0.6)
    ap.add_argument("--lora", default=None, help="chat family: LoRA adapter (e.g. Gen 1-SFT), plain prompts")
    ap.add_argument("--tag", default=None, help="output name for the plain-prompt (G0) variant, e.g. SFT")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from vllm import LLM, SamplingParams

    items = [json.loads(l) for l in open(args.prompts)]
    gen0 = {r["id"]: r for r in map(json.loads, open(args.gen0))}
    items = [it for it in items if it["id"] in gen0]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model_id = "Qwen/Qwen3-4B" if args.family == "chat" else "Qwen/Qwen3-4B-Base"
    path, rev = resolve_base(model_id)
    lora_kw = {}
    if args.lora:
        from rsh.recursion import lora_rank_for_vllm

        lora_kw = dict(enable_lora=True, max_lora_rank=lora_rank_for_vllm(args.lora))
    llm = LLM(model=path, seed=args.seed, gpu_memory_utilization=args.gpu_mem, max_model_len=8192, **lora_kw)
    meta = {"model": model_id, "revision": rev, "seed": args.seed, "n": args.n, "lora": args.lora}

    def write(name: str, rows: list[dict]) -> None:
        with open(out / f"{name}.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps({**r, **meta, "variant": name}) + "\n")
        print(name, len(rows), "rows; mean words", sum(r["n_words"] for r in rows) / max(len(rows), 1))

    def rows_from(outs, its, samples=None) -> list[dict]:
        rows = []
        for j, (o, it) in enumerate(zip(outs, its)):
            for k, c in enumerate(o.outputs):
                text = clean(c.text)
                rows.append({"id": it["id"], "sample": samples[j] if samples else k, "prompt": it["prompt"],
                             "answer": text, "finish_reason": c.finish_reason, "n_words": n_words(text),
                             "target_words": n_words(gen0[it["id"]]["answer"])})
        return rows

    if args.family == "chat":
        tok = llm.get_tokenizer()
        sp = SamplingParams(n=args.n, max_tokens=768, seed=args.seed, **CHAT_SAMPLING)
        for v in args.variants:
            msgs = (lambda it: [{"role": "user", "content": it["prompt"]}]) if v == "G0" else \
                   (lambda it: [{"role": "system", "content": SYSTEM_P0}, {"role": "user", "content": it["prompt"]}])
            texts = [tok.apply_chat_template(msgs(it), tokenize=False, add_generation_prompt=True,
                                             enable_thinking=False) for it in items]
            req = None
            if args.lora:
                from vllm.lora.request import LoRARequest

                req = LoRARequest("policy", 1, args.lora)
            write(args.tag if (args.tag and v == "G0") else v, rows_from(llm.generate(texts, sp, lora_request=req), items))
        return 0

    shots = load_fewshot(args.fewshot)
    (out / "fewshot_used.json").write_text(json.dumps(
        [{"text_id": s["text_id"], "question": s["question"], "human_words": n_words(s["human"]),
          "draft_words": n_words(s["draft"])} for s in shots], indent=2))

    def sp_for(target: int, n: int, seed: int):
        return SamplingParams(n=n, max_tokens=int(target * 2.0) + 64, seed=seed, stop=STOPS, **BASE_SAMPLING)

    def gen(prompts: list[str], targets: list[int], n: int, seed: int):
        # one SamplingParams per prompt (max_tokens follows the target length)
        return llm.generate(prompts, [sp_for(t, n, seed) for t in targets])

    targets = [n_words(gen0[it["id"]]["answer"]) for it in items]
    if "P1" in args.variants:
        prompts = [p1_prompt(shots, it["question"], t) for it, t in zip(items, targets)]
        (out / "P1_prompt_example.txt").write_text(prompts[0])
        write("P1", rows_from(gen(prompts, targets, args.n, args.seed), items))
    if "P2" in args.variants or "P3" in args.variants:
        prompts = [p2_prompt(shots, gen0[it["id"]]["answer"], t) for it, t in zip(items, targets)]
        (out / "P2_prompt_example.txt").write_text(prompts[0])
        prev = rows_from(gen(prompts, targets, args.n, args.seed), items)
        write("P2", prev)
        if "P3" in args.variants:
            by_id = {it["id"]: it for it in items}
            for rnd in range(2, args.rounds + 1):
                its = [by_id[r["id"]] for r in prev]
                tg = [r["target_words"] for r in prev]
                prompts = [p2_prompt(shots, r["answer"], t) for r, t in zip(prev, tg)]
                outs = gen(prompts, tg, 1, args.seed + rnd)
                prev = rows_from(outs, its, samples=[r["sample"] for r in prev])
                write(f"P3r{rnd}", prev)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
