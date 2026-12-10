"""Probes: human-like answers without training (generation only), per model family.

Families (--size): 4B = Qwen3-4B / Qwen3-4B-Base, 14B = Qwen3-14B / Qwen3-14B-Base. "Gen 0" is
that family's chat model's reference answer (--gen0).

Variants (cells of the probe grid; old Stage 1 names in brackets):
  G0       chat model, no system prompt: resamples that set the relative gate thresholds
  CHAT     [P0] chat model + system prompt: write as a knowledgeable human expert, not an assistant
  BASE     [P1] base model, plain few-shot Q/A template with 3 human-written explanatory examples
  REWRITE  [P2] base model paraphrases Gen 0's answer (few-shot draft -> human rewrite)
  NOTES    chat model turns Gen 0's answer into bullet-point key-point notes (no copied
           sentences; --family chat writes notes.jsonl); base model writes a human-style answer
           from the notes, few-shot (--family base --notes-dir DIR). The few-shot examples' notes
           are made by the same chat model with the same prompt, from the human texts.
  P3       REWRITE applied again to its own output; rounds 2..R (round 1 = REWRITE)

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
NOTES_HEADER = ("Below, people who know the subject well answer readers' questions in their own words, working "
                "from their notes.\n\n")
NOTES_INSTRUCTION = (
    "Here is a question and an answer to it. Turn the answer into terse bullet-point notes that list every "
    "key point, fact, number and name in it, so that someone could write the answer again from the notes. "
    "Write short fragments, not sentences, and do not copy any sentence or phrase longer than four words "
    "from the answer. Output only the bullet points, one per line, each starting with \"- \".\n\n"
    "Question: {question}\n\nAnswer:\n{answer}")
SEP = "\n\n###\n\n"
ALIASES = {"P0": "CHAT", "P1": "BASE", "P2": "REWRITE"}
MODELS = {"4B": ("Qwen/Qwen3-4B", "Qwen/Qwen3-4B-Base"), "14B": ("Qwen/Qwen3-14B", "Qwen/Qwen3-14B-Base")}
STOPS = ["\n###", "\nQuestion:", "\nDraft:", "\n\n\n\n"]

CHAT_SAMPLING = dict(temperature=0.7, top_p=0.8, top_k=20)     # Qwen3 non-thinking defaults (as Gen 0)
BASE_SAMPLING = dict(temperature=0.8, top_p=0.95)
THINK_SAMPLING = dict(temperature=0.6, top_p=0.95, top_k=20, min_p=0.0)   # Qwen3 thinking-mode recommended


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


def notes_prompt(shots: list[dict], question: str, notes: str, target: int) -> str:
    parts = [f"Question: {s['question']}\nNotes:\n{s['notes']}\n\nAnswer ({n_words(s['human'])} words):\n{s['human']}"
             for s in shots]
    return NOTES_HEADER + SEP.join(parts + [f"Question: {question}\nNotes:\n{notes}\n\nAnswer ({target} words):\n"])


def clean_notes(text: str) -> str:
    lines = [l.strip() for l in text.strip().split("\n") if l.strip()]
    return "\n".join(l if l.startswith("- ") else "- " + l.lstrip("-*• ").strip() for l in lines)


def longest_copied_span(notes: str, answer: str) -> int:
    """Longest run of consecutive words (lower-cased, punctuation-stripped) shared by notes and answer."""
    norm = lambda t: [w for w in re.sub(r"[^a-z0-9 ]", " ", t.lower()).split() if w]
    a, b = norm(notes), norm(answer)
    best, prev = 0, [0] * (len(b) + 1)
    for x in a:
        cur = [0] * (len(b) + 1)
        for j, y in enumerate(b, 1):
            if x == y:
                cur[j] = prev[j - 1] + 1
                best = max(best, cur[j])
        prev = cur
    return best


def clean(text: str) -> str:
    return text.strip()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", choices=["chat", "base"], required=True)
    ap.add_argument("--size", choices=sorted(MODELS), default="4B")
    ap.add_argument("--notes-dir", default=None, help="base family NOTES: dir with notes.jsonl and fewshot_notes.json")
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
    ap.add_argument("--thinking", action="store_true",
                    help="chat family, plain prompts: Qwen3 thinking ON (enable_thinking=True, --think-max-tokens); "
                         "the answer field is the final answer with the <think> block stripped (evals/thinking.py)")
    ap.add_argument("--think-max-tokens", type=int, default=6144)
    ap.add_argument("--think-sampling", choices=["chat", "qwen3"], default="chat",
                    help="with --thinking: 'chat' = the non-thinking sampling (Dec 8 thinking test), "
                         "'qwen3' = Qwen3's recommended thinking sampling (T 0.6, top_p 0.95, top_k 20)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    args.variants = [ALIASES.get(v, v) for v in args.variants]

    from vllm import LLM, SamplingParams

    items = [json.loads(l) for l in open(args.prompts)]
    gen0 = {r["id"]: r for r in map(json.loads, open(args.gen0))}
    items = [it for it in items if it["id"] in gen0]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model_id = MODELS[args.size][0 if args.family == "chat" else 1]
    path, rev = resolve_base(model_id)
    lora_kw = {}
    if args.lora:
        from rsh.recursion import lora_rank_for_vllm

        lora_kw = dict(enable_lora=True, max_lora_rank=lora_rank_for_vllm(args.lora))
    llm = LLM(model=path, seed=args.seed, gpu_memory_utilization=args.gpu_mem, max_model_len=8192, **lora_kw)
    meta = {"model": model_id, "revision": rev, "seed": args.seed, "n": args.n, "lora": args.lora, "size": args.size,
            "thinking": bool(args.thinking)}
    if args.thinking:
        assert args.family == "chat" and set(args.variants) <= {"G0"}, "--thinking: chat family, plain prompts only"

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
                extra = {}
                if args.thinking:
                    from evals.thinking import split_thinking

                    extra = split_thinking(c.text)
                    text = extra.pop("answer")
                rows.append({"id": it["id"], "sample": samples[j] if samples else k, "prompt": it["prompt"],
                             "answer": text, "finish_reason": c.finish_reason, "n_words": n_words(text),
                             "target_words": n_words(gen0[it["id"]]["answer"]), **extra})
        return rows

    if args.family == "chat":
        tok = llm.get_tokenizer()
        samp = THINK_SAMPLING if args.thinking and args.think_sampling == "qwen3" else CHAT_SAMPLING
        sp = SamplingParams(n=args.n, max_tokens=args.think_max_tokens if args.thinking else 768, seed=args.seed,
                            **samp)

        def chat(msgs_list, sp_):
            texts = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, enable_thinking=False)
                     for m in msgs_list]
            return llm.generate(texts, sp_)

        if "NOTES" in args.variants:
            # Greedy notes, one set per prompt, from this family's Gen 0 answer; and for the few-shot
            # human examples, from the human texts (same prompt, so the formats match).
            sp_notes = SamplingParams(n=1, max_tokens=700, temperature=0.0, seed=args.seed)
            ask = lambda q, a: [{"role": "user", "content": NOTES_INSTRUCTION.format(question=q, answer=a)}]
            outs = chat([ask(it["prompt"], gen0[it["id"]]["answer"]) for it in items], sp_notes)
            with open(out / "notes.jsonl", "w") as f:
                for it, o in zip(items, outs):
                    notes = clean_notes(o.outputs[0].text)
                    f.write(json.dumps({"id": it["id"], "notes": notes, "finish_reason": o.outputs[0].finish_reason,
                                        "n_bullets": notes.count("\n") + 1, "n_words": n_words(notes),
                                        "longest_copied_span": longest_copied_span(notes, gen0[it["id"]]["answer"]),
                                        **meta}) + "\n")
            shots = load_fewshot(args.fewshot)
            outs = chat([ask(s["question"], s["human"]) for s in shots], sp_notes)
            (out / "fewshot_notes.json").write_text(json.dumps(
                [{"text_id": s["text_id"], "notes": clean_notes(o.outputs[0].text),
                  "longest_copied_span": longest_copied_span(o.outputs[0].text, s["human"])}
                 for s, o in zip(shots, outs)], indent=2))
            print("notes written", flush=True)
        for v in [v for v in args.variants if v != "NOTES"]:
            assert v in ("G0", "CHAT"), v
            msgs = (lambda it: [{"role": "user", "content": it["prompt"]}]) if v == "G0" else \
                   (lambda it: [{"role": "system", "content": SYSTEM_P0}, {"role": "user", "content": it["prompt"]}])
            texts = [tok.apply_chat_template(msgs(it), tokenize=False, add_generation_prompt=True,
                                             enable_thinking=bool(args.thinking)) for it in items]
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
    if "BASE" in args.variants:
        prompts = [p1_prompt(shots, it["question"], t) for it, t in zip(items, targets)]
        (out / "BASE_prompt_example.txt").write_text(prompts[0])
        write("BASE", rows_from(gen(prompts, targets, args.n, args.seed), items))
    if "NOTES" in args.variants:
        nd = Path(args.notes_dir or out)
        notes = {r["id"]: r["notes"] for r in map(json.loads, open(nd / "notes.jsonl"))}
        fs_notes = {r["text_id"]: r["notes"] for r in json.load(open(nd / "fewshot_notes.json"))}
        nshots = [{**s, "notes": fs_notes[s["text_id"]]} for s in shots]
        prompts = [notes_prompt(nshots, it["question"], notes[it["id"]], t) for it, t in zip(items, targets)]
        (out / "NOTES_prompt_example.txt").write_text(prompts[0])
        write("NOTES", rows_from(gen(prompts, targets, args.n, args.seed), items))
    if "REWRITE" in args.variants or "P3" in args.variants:
        prompts = [p2_prompt(shots, gen0[it["id"]]["answer"], t) for it, t in zip(items, targets)]
        (out / "REWRITE_prompt_example.txt").write_text(prompts[0])
        prev = rows_from(gen(prompts, targets, args.n, args.seed), items)
        write("REWRITE", prev)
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
