"""MMLU-Pro strict vs lenient scoring from lm-eval --log_samples output.

strict   lm-eval's own score (custom-extract regex "answer is (X)"; anything else counts as wrong)
lenient  the letter the response actually commits to, extracted by a non-Qwen LLM (gpt-oss-120b via OpenRouter;
         it sees the options and the response, never the gold answer); "none" if the response commits to no option
format failure: strict extraction found no letter ("[invalid]") - reported as a share of all strict failures,
         and how many of those the lenient extraction recovers as correct.

  python -m evals.capability.mmlu_lenient --samples DIR/**/samples_mmlu_pro*.jsonl --out OUT.json
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import string

from rsh.openrouter import OpenRouterChat

MODEL = "openai/gpt-oss-120b"
PROMPT = ("Below is a multiple-choice question with lettered options and a model's response. Which option letter "
          "does the response give as its final answer? If the response clearly commits to an option by its "
          "content (even without the letter or the expected format), give that letter. If it commits to no single "
          "option, answer none. Do not solve the question yourself.\n\nQuestion:\n{q}\n\nOptions:\n{opts}\n\n"
          "Response:\n{resp}\n\nReply with JSON only: {{\"answer\": \"<letter or none>\"}}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache", default=os.path.expanduser("~/retreat-2026/cache/mmlu_lenient"))
    a = ap.parse_args()
    files = sorted({f for p in a.samples for f in glob.glob(p, recursive=True)})
    rows = [json.loads(l) for f in files for l in open(f)]
    L = string.ascii_uppercase
    items = []
    for r in rows:
        d = r["doc"]
        opts = d["options"]
        gold = L[d["answer_index"]] if "answer_index" in d else str(d["answer"]).strip()
        resp = r["resps"][0][0] if isinstance(r["resps"][0], list) else r["resps"][0]
        fr = r["filtered_resps"][0]
        fr = fr[0] if isinstance(fr, list) else fr
        items.append({"gold": gold, "strict_pred": fr, "strict": float(r.get("exact_match", fr == gold)),
                      "category": d.get("category"), "prompt": PROMPT.format(
                          q=d["question"], opts="\n".join(f"{L[i]}. {o}" for i, o in enumerate(opts)), resp=resp[-6000:])})
    ok = lambda x: isinstance(x.get("answer"), str) and (x["answer"].strip().lower() == "none" or
                                                       x["answer"].strip().upper()[:1] in L)
    chat = OpenRouterChat(MODEL, a.cache, tag="mmlu-lenient-v1", concurrency=32, max_tokens=800, temperature=0.0)
    res = chat([it["prompt"] for it in items], validate=ok)
    n = len(items)
    unjudged = sum(x is None for x in res)
    for it, x in zip(items, res):
        ans = None if x is None else x["answer"].strip()
        it["lenient_pred"] = None if ans is None else ("none" if ans.lower() == "none" else ans.upper()[:1])
        # unjudged -> fall back to the strict prediction (never a free point)
        it["lenient"] = float((it["lenient_pred"] if it["lenient_pred"] is not None else it["strict_pred"]) == it["gold"])
        it["format_failure"] = it["strict_pred"] in ("[invalid]", "", None) or it["strict_pred"] not in L
    strict_fail = [it for it in items if not it["strict"]]
    fmt = [it for it in strict_fail if it["format_failure"]]
    out = {"files": files, "n": n, "extractor": MODEL, "n_unjudged": unjudged, "cost_usd": chat.stats["cost"],
           "strict_acc": 100 * sum(it["strict"] for it in items) / n,
           "lenient_acc": 100 * sum(it["lenient"] for it in items) / n,
           "n_strict_failures": len(strict_fail), "n_format_failures": len(fmt),
           "share_of_failures_format": len(fmt) / max(len(strict_fail), 1),
           "format_failures_recovered_correct": sum(it["lenient"] for it in fmt),
           "lenient_none_rate": sum(it["lenient_pred"] == "none" for it in items) / n}
    json.dump(out, open(a.out, "w"), indent=2)
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
