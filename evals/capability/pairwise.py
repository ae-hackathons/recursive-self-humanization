"""Held-out technical-writing quality vs Gen 0 (CLAUDE.md "Capability validation").

Pairwise comparison on the eval prompts: candidate answer vs the Gen 0 reference answer,
judged by Claude via OpenRouter (stronger than, and different from, the reward judge),
each pair judged twice with the answer order swapped. Win rate counts a tie as 0.5 and
averages both orders; target ≥ 45%. Also reports key-point recall (from the reward judge's
missing-points list, if the answers were scored by evals/checkpoint_eval.py) and surface
stats: typo rate, non-ASCII share, length, lexical diversity, sentence-length variance.

  python -m evals.capability.pairwise --gen0 gen0_scored.jsonl --answers name=path ... --out DIR
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

from rsh.openrouter import OpenRouterChat
from rsh.reward import TypoChecker, n_words, non_ascii_letter_share, sentences, vocab_from_texts

CLAUDE = "anthropic/claude-sonnet-5.5"

TEMPLATE = """You are comparing two answers to the same technical question. Judge them as explanatory technical writing: factual accuracy first, then completeness of the key ideas, then clarity and organisation. Ignore length differences unless they affect those qualities, and do not reward or penalise a casual or formal tone by itself.

Question: {q}

[ANSWER A]
{a}
[END A]

[ANSWER B]
{b}
[END B]

Which answer is better technical writing? Reply with JSON only: {{"winner": "A" | "B" | "tie"}}

Output the JSON object only. Do not write any explanation before or after it."""


def surface(texts: list[str], typo: TypoChecker) -> dict:
    sl = [[n_words(s) for s in sentences(t)] for t in texts]
    words = [t.lower().split() for t in texts]
    return {
        "words_mean": float(np.mean([n_words(t) for t in texts])),
        "typo_rate_mean": float(np.mean([typo.share(t) for t in texts])),
        "non_ascii_letter_share_mean": float(np.mean([non_ascii_letter_share(t) for t in texts])),
        "type_token_ratio_mean": float(np.mean([len(set(w)) / max(len(w), 1) for w in words])),
        "sentence_length_sd_mean": float(np.mean([np.std(s) if len(s) > 1 else 0.0 for s in sl])),
        "sentences_mean": float(np.mean([len(s) for s in sl])),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen0", required=True, help="gen0_scored.jsonl (references)")
    ap.add_argument("--answers", nargs="+", required=True, help="name=answers.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--judge-model", default=CLAUDE)
    ap.add_argument("--limit", type=int, default=0, help="first N prompts (sorted ids); 0 = all")
    ap.add_argument("--cache-dir", default=os.path.expanduser("~/retreat-2026/cache/claude_eval"))
    args = ap.parse_args()

    gen0 = {r["id"]: r for r in map(json.loads, open(args.gen0))}
    typo = TypoChecker(vocab_from_texts(r["answer"] for r in gen0.values()))
    chat = OpenRouterChat(args.judge_model, args.cache_dir, "pairwise-v1", max_tokens=50)
    valid = lambda d: d.get("winner") in ("A", "B", "tie")  # noqa: E731
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    summary: dict = {"judge_model": args.judge_model, "sets": {}}
    for spec in args.answers:
        name, path = spec.split("=", 1)
        rows = [r for r in map(json.loads, open(path)) if r["id"] in gen0]
        if args.limit:
            keep = set(sorted({r["id"] for r in rows})[: args.limit])
            rows = [r for r in rows if r["id"] in keep]
        p_cand_first = [TEMPLATE.format(q=r["prompt"], a=r["answer"], b=gen0[r["id"]]["answer"]) for r in rows]
        p_ref_first = [TEMPLATE.format(q=r["prompt"], a=gen0[r["id"]]["answer"], b=r["answer"]) for r in rows]
        v1 = chat(p_cand_first, validate=valid)
        v2 = chat(p_ref_first, validate=valid)
        scores, per = [], []
        for r, a, b in zip(rows, v1, v2):
            s = []
            if a:
                s.append({"A": 1.0, "tie": 0.5, "B": 0.0}[a["winner"]])
            if b:
                s.append({"B": 1.0, "tie": 0.5, "A": 0.0}[b["winner"]])
            per.append({"id": r["id"], "cand_first": a and a["winner"], "ref_first": b and b["winner"],
                        "score": float(np.mean(s)) if s else None})
            if s:
                scores.append(float(np.mean(s)))
        both = [(a, b) for a, b in zip(v1, v2) if a and b]
        consistent = float(np.mean([(a["winner"] == "A") == (b["winner"] == "B") for a, b in both])) if both else None
        summary["sets"][name] = {
            "path": path, "n": len(rows), "n_judged": len(scores),
            "win_rate_vs_gen0": float(np.mean(scores)) if scores else None,
            "win_rate_ci95_halfwidth": float(1.96 * np.std(scores) / np.sqrt(len(scores))) if scores else None,
            "order_consistency": consistent,
            "passes_45pct": bool(scores and np.mean(scores) >= 0.45),
            "surface": surface([r["answer"] for r in rows], typo),
        }
        with open(out / f"pairwise_{name}.jsonl", "w") as f:
            for x in per:
                f.write(json.dumps(x) + "\n")
        print(name, json.dumps({k: v for k, v in summary["sets"][name].items() if k != "surface"}), flush=True)
    summary["gen0_surface"] = surface([r["answer"] for r in gen0.values()], typo)
    summary["judge_spend"] = chat.stats
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
