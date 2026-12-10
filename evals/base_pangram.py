"""Qwen3-14B-Base, no fine-tuning, on the 25 Gen 0 Pangram prompts (pangram_check 43015/43508 manifest), 1 sample each.

  A  FEWSHOT:  the 3 human-written examples of data/fewshot_human.json as "Question: ...\\nAnswer: ..." pairs (no notes,
               no header, no word counts), separated by "###", then "Question: <eval prompt>\\nAnswer:"
  B  ZEROSHOT: "Question: <eval prompt>\\nAnswer:" only
<eval prompt> is the full eval prompt text (data/prompts/eval.jsonl "prompt", with its length/format instructions), as
the chat models saw it. Sampling: temperature 0.7, top_p 0.8, max_tokens 768, seed 0; stop at "\\n\\nQuestion:" or "###";
a trailing partial question (a last paragraph that starts like "Question") is stripped. Answers under 50 words are
flagged (short_lt50) but kept and scored. Also writes an overlap check of the few-shot texts against the eval prompts.

  python -m evals.base_pangram --manifest .../43508/manifest.json --gen0 GEN0_SCORED --out DIR
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from evals.probes.generate import load_fewshot, n_words
from rsh.detector import resolve_base

SAMPLING = dict(temperature=0.7, top_p=0.8)
STOPS = ["\n\nQuestion:", "###"]
STOP_WORDS = set("the a an of and or to in on for with is are do does how why what which can by from as at it its be "
                 "that this into about between your you their they than more most".split())


def strip_tail(text: str) -> str:
    t = text.split("###")[0]
    t = re.split(r"\n\s*Question:", t)[0]
    paras = re.split(r"\n\s*\n", t.strip())
    if len(paras) > 1 and re.match(r"^\s*(Q|Qu|Que|Ques|Quest|Questi|Questio|Question)\b", paras[-1]):
        paras = paras[:-1]
    return "\n\n".join(paras).strip()


def words(t: str) -> set[str]:
    return {w for w in re.findall(r"[a-z]+", t.lower()) if w not in STOP_WORDS and len(w) > 2}


def longest_shared_span(a: str, b: str) -> int:
    x, y = re.findall(r"[a-z0-9]+", a.lower()), re.findall(r"[a-z0-9]+", b.lower())
    best, prev = 0, [0] * (len(y) + 1)
    for p in x:
        cur = [0] * (len(y) + 1)
        for j, q in enumerate(y, 1):
            if p == q:
                cur[j] = prev[j - 1] + 1
                best = max(best, cur[j])
        prev = cur
    return best


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--gen0", required=True)
    ap.add_argument("--prompts", default="data/prompts/eval.jsonl")
    ap.add_argument("--fewshot", default="data/fewshot_human.json")
    ap.add_argument("--model", default="Qwen/Qwen3-14B-Base")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ids = json.load(open(a.manifest))["prompt_ids"]
    items = {r["id"]: r for r in map(json.loads, open(a.prompts))}
    items = [items[i] for i in ids]
    gen0 = {r["id"]: r for r in map(json.loads, open(a.gen0))}
    shots = load_fewshot(a.fewshot)

    # overlap check: few-shot questions/texts vs the 25 eval prompts
    ov = []
    for s in shots:
        for it in items:
            sw, pw = words(s["question"] + " " + s["human"]), words(it["question"])
            ov.append({"fewshot": s["text_id"], "eval_id": it["id"],
                       "eval_question_words_in_fewshot": sorted(pw & words(s["question"])),
                       "jaccard_question": len(words(s["question"]) & pw) / max(len(words(s["question"]) | pw), 1),
                       "share_eval_question_words_in_fewshot_text": len(pw & sw) / max(len(pw), 1),
                       "longest_shared_span_words_prompt": longest_shared_span(s["human"], it["prompt"])})
    worst = max(ov, key=lambda r: (r["jaccard_question"], r["share_eval_question_words_in_fewshot_text"]))
    (out / "fewshot_overlap.json").write_text(json.dumps(
        {"max_jaccard_question": max(r["jaccard_question"] for r in ov),
         "max_share_eval_question_words_in_fewshot_text": max(r["share_eval_question_words_in_fewshot_text"] for r in ov),
         "max_longest_shared_span_words": max(r["longest_shared_span_words_prompt"] for r in ov), "worst_pair": worst,
         "pairs": ov}, indent=1))

    fs = "\n\n###\n\n".join(f"Question: {s['question']}\nAnswer: {s['human']}" for s in shots)
    conds = {"base14B_fewshot": lambda p: f"{fs}\n\n###\n\nQuestion: {p}\nAnswer:",
             "base14B_zeroshot": lambda p: f"Question: {p}\nAnswer:"}
    from vllm import LLM, SamplingParams

    path, rev = resolve_base(a.model)
    llm = LLM(model=path, seed=0, gpu_memory_utilization=0.85, max_model_len=8192)
    sp = SamplingParams(n=1, max_tokens=768, seed=0, stop=STOPS, **SAMPLING)
    for name, fmt in conds.items():
        prompts = [fmt(it["prompt"]) for it in items]
        (out / f"{name}_prompt_example.txt").write_text(prompts[0])
        outs = llm.generate(prompts, sp)
        with open(out / f"{name}.jsonl", "w") as f:
            for it, o in zip(items, outs):
                raw = o.outputs[0].text
                ans = strip_tail(raw)
                f.write(json.dumps({"id": it["id"], "sample": 0, "prompt": it["prompt"], "answer": ans, "raw": raw,
                                    "finish_reason": o.outputs[0].finish_reason, "n_words": n_words(ans),
                                    "short_lt50": n_words(ans) < 50,
                                    "target_words": n_words(gen0[it["id"]]["answer"]), "variant": name,
                                    "model": a.model, "model_revision": rev, "sampling": {**SAMPLING, "max_tokens": 768},
                                    "seed": 0}) + "\n")
        w = [n_words(strip_tail(o.outputs[0].text)) for o in outs]
        print(name, "mean words", sum(w) / len(w), "under 50:", sum(x < 50 for x in w))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
