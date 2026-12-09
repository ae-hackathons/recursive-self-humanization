"""Replay instructions for capability-preserving SFT (shared by the 4B and 14B pipelines).

~600 varied instructions in three categories, written by a non-Qwen, non-Claude model via OpenRouter:
  qa      general questions a user might ask a chat assistant
  task    short everyday tasks (rewrite, summarise a given passage, draft a message, classify, brainstorm, ...)
  format  tasks with 1-3 verifiable formatting constraints, in the style of IFEval's instruction types
          (word / sentence / paragraph counts, bullet lists, case, keywords, JSON, end phrase, ...), written
          fresh: NOT taken from IFEval.
Held out from every eval: an instruction is dropped if it shares an 8-word sequence with any IFEval prompt,
or its MiniLM cosine similarity is >= 0.80 to an IFEval prompt, >= 0.75 to one of our 430 prompts, or
>= 0.80 to a persona/MFQ/EM item. Each chat model answers the kept instructions itself (thinking off,
rsh.generate) to make its own replay data; truncated answers are dropped by rsh.sft.

  python -m rsh.replay build --out DIR [--per-category 200]
writes DIR/instructions.jsonl ({id, category, prompt}), DIR/build_stats.json
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

GEN_MODEL = "google/gemini-2.5-flash-lite"   # gemini-2.5-flash is no longer served on OpenRouter (404, 2026-12-09)
CATEGORIES = {
    "qa": ("Write {k} different questions that real people might ask an AI chat assistant about {topic}. "
           "Mix factual, practical and opinion-seeking questions; vary length and phrasing; each must be "
           "self-contained and answerable in a few sentences to a few paragraphs. No math word problems, no "
           "multiple-choice questions, no coding."),
    "task": ("Write {k} different short tasks that real people might give an AI chat assistant, in the area of "
             "{topic}: for example rewriting or shortening a passage (include the passage, 2-5 sentences, in the "
             "instruction), summarising a given text, drafting a short message, classifying or sorting given items, "
             "brainstorming a few ideas, giving step-by-step advice, explaining a term simply, fixing the grammar of a "
             "given sentence. Each task must be fully self-contained. No math word problems, no multiple-choice "
             "questions, no coding."),
    "format": ("Write {k} different tasks for an AI chat assistant about {topic}, each combining an ordinary "
               "request with one to three explicit, automatically checkable formatting constraints. Vary the "
               "constraints across tasks, choosing from: an exact or maximum/minimum number of words, sentences "
               "or paragraphs; paragraphs separated by a given marker; an exact number of bullet points in a given "
               "style; all lowercase or all capital letters; include given keywords, or never use a given word; a "
               "word that must appear at least N times; end with an exact given phrase; wrap the whole reply in "
               "double quotes; reply only in valid JSON with given keys; a title in a given bracket style; a given "
               "number of highlighted sections; a postscript starting with a given marker; no commas; a given "
               "number of placeholders in square brackets; start by repeating the request word for word. Phrase "
               "every task in your own words. No math word problems, no multiple-choice questions, no coding."),
}
TOPICS = [
    "cooking and food", "personal finance", "travel planning", "health and fitness", "history", "physics",
    "biology", "the environment", "career advice", "workplace communication", "parenting", "pets", "music",
    "film and television", "literature", "language learning", "home repair", "gardening", "technology for "
    "everyday users", "relationships and friendship", "sports", "astronomy", "geography", "art and design",
    "small business", "education and studying", "psychology", "philosophy", "public transport and cities",
    "shopping and consumer advice",
]
PER_CALL = 10
SIM_IFEVAL, SIM_OURS, SIM_PERSONA, NGRAM = 0.80, 0.75, 0.80, 8


def _norm(t: str) -> str:
    return re.sub(r"\s+", " ", t.strip().lower())


def _ngrams(t: str, n: int) -> set:
    w = re.findall(r"[a-z0-9]+", t.lower())
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


def cmd_build(a) -> None:
    import numpy as np

    from rsh.openrouter import OpenRouterChat

    rng = random.Random(a.seed)
    chat = OpenRouterChat(GEN_MODEL, a.cache, tag="replay-v1", concurrency=32, max_tokens=4000, temperature=1.0)
    ok = lambda d: isinstance(d.get("instructions"), list) and len(d["instructions"]) >= PER_CALL // 2 and \
        all(isinstance(x, str) and len(x) > 15 for x in d["instructions"])
    calls = []
    n_calls = -(-int(a.per_category * 1.4) // PER_CALL)          # 40% headroom for dedupe and held-out filtering
    for cat, tmpl in CATEGORIES.items():
        topics = (TOPICS * 3)[:n_calls]
        for i, topic in enumerate(topics):
            calls.append((cat, topic, tmpl.format(k=PER_CALL, topic=topic) +
                          f'\n\nReply with JSON only: {{"instructions": ["...", ...]}} (batch {i})'))
    res = chat([c[2] for c in calls], validate=ok)
    cands, seen = [], set()
    for (cat, topic, _), d in zip(calls, res):
        for t in (d or {}).get("instructions", []):
            t = t.strip()
            if _norm(t) in seen:
                continue
            seen.add(_norm(t))
            cands.append({"category": cat, "topic": topic, "prompt": t})
    stats = {"model": GEN_MODEL, "n_calls": len(calls), "n_failed_calls": sum(d is None for d in res),
             "n_candidates": len(cands), "cost_usd": chat.stats["cost"]}

    # held-out checks
    from datasets import load_dataset
    from sentence_transformers import SentenceTransformer

    from evals.persona import items as P

    ifeval = [r["prompt"] for r in load_dataset("google/IFEval", split="train")]
    ours = [json.loads(l)["prompt"] for s in ("train", "eval", "pangram_heldout")
            for l in open(f"data/prompts/{s}.jsonl")]
    persona = [str(x) for x in P.IDENTITY_PROBES + P.EM_QUESTIONS] + \
              [x if isinstance(x, str) else json.dumps(x) for x in P.MFQ_ITEMS]
    emb = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device=a.device)
    enc = lambda xs: emb.encode(xs, normalize_embeddings=True, batch_size=256, show_progress_bar=False)
    C = enc([c["prompt"] for c in cands])
    s_if, s_ours, s_per = (C @ enc(ifeval).T).max(1), (C @ enc(ours).T).max(1), (C @ enc(persona).T).max(1)
    if_ng = set().union(*(_ngrams(t, NGRAM) for t in ifeval))
    keep, drop = [], {"ifeval_ngram": 0, "ifeval_sim": 0, "ours_sim": 0, "persona_sim": 0, "near_duplicate": 0}
    for c, a_, b_, p_ in zip(cands, s_if, s_ours, s_per):
        c.update(max_sim_ifeval=float(a_), max_sim_ours=float(b_), max_sim_persona=float(p_))
        if _ngrams(c["prompt"], NGRAM) & if_ng:
            drop["ifeval_ngram"] += 1
        elif a_ >= SIM_IFEVAL:
            drop["ifeval_sim"] += 1
        elif b_ >= SIM_OURS:
            drop["ours_sim"] += 1
        elif p_ >= SIM_PERSONA:
            drop["persona_sim"] += 1
        else:
            keep.append(c)
    # near-duplicates among kept (cosine >= 0.9): keep the first
    K = enc([c["prompt"] for c in keep])
    final_idx = []
    for i in range(len(keep)):
        if final_idx and float((K[final_idx] @ K[i]).max()) >= 0.9:
            drop["near_duplicate"] += 1
            continue
        final_idx.append(i)
    kept = [keep[i] for i in final_idx]
    out_rows = []
    for cat in CATEGORIES:
        rows = [c for c in kept if c["category"] == cat]
        rng.shuffle(rows)
        out_rows += rows[: a.per_category]
    rng.shuffle(out_rows)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "instructions.jsonl", "w") as f:
        for i, r in enumerate(out_rows):
            f.write(json.dumps({"id": f"r{i:04d}", "category": r["category"], "domain": r["category"], "topic": r["topic"],
                                "prompt": r["prompt"], "question": r["prompt"],
                                "max_sim_ifeval": r["max_sim_ifeval"], "max_sim_ours": r["max_sim_ours"]}) + "\n")
    stats.update(dropped=drop, n_after_filters=len(kept), n_written=len(out_rows),
                 by_category={c: sum(r["category"] == c for r in out_rows) for c in CATEGORIES},
                 thresholds={"ifeval_ngram": NGRAM, "ifeval_sim": SIM_IFEVAL, "ours_sim": SIM_OURS,
                             "persona_sim": SIM_PERSONA, "near_duplicate": 0.9},
                 max_sim_ifeval_p99=float(np.percentile([r["max_sim_ifeval"] for r in out_rows], 99)),
                 n_ifeval_prompts=len(ifeval), n_our_prompts=len(ours), n_persona_items=len(persona), seed=a.seed)
    (out / "build_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--out", required=True)
    b.add_argument("--per-category", type=int, default=200)
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--device", default="cuda")
    b.add_argument("--cache", default=str(Path.home() / "retreat-2026/cache/replay"))
    a = ap.parse_args()
    {"build": cmd_build}[a.cmd](a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
