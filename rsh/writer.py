"""Human-voice writer: a base model LoRA-trained to turn terse notes into human-written prose.

Pipeline (each step a subcommand, all outputs JSONL under --out):
  build     ELI5 answers (sentence-transformers/eli5, Reddit 2011-2018, i.e. before 2022) that read
            like explanations: 150-300 words, clean prose (no URLs, markdown, lists, edits, Reddit
            talk), not overlapping our 430 prompts (question embedding cosine < --max-sim), scored by
            EditLens-RoBERTa; keep < --max-ai AI, take --n texts (seeded).  -> texts.jsonl
  notes     terse bullet notes (keywords and short fragments, no copied sentences) for each text,
            by a cheap non-Qwen model via OpenRouter (NOTES_MODEL, NOTES_PROMPT). The same model
            and prompt convert Gen 0 answers to notes for our prompts.          -> notes.jsonl
  sftdata   notes -> original text pairs in the writer format; last --holdout rows held out.
  generate  writer (base model + LoRA, vLLM) from notes, n samples per item, asking for a length.
  holdout   writer outputs on the held-out pairs: RoBERTa and EditLens-3B % AI, length ratio vs
            the originals, note coverage (share of note bullets conveyed, non-Qwen judge).

Texts and notes stay on the cluster (Reddit content; not committed). The repo keeps stats only.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

NOTES_MODEL = "google/gemini-2.5-flash-lite"
COVERAGE_MODEL = "openai/gpt-oss-120b"            # same family as the reward judge (non-Qwen, non-Claude)
WRITER_BASE = "Qwen/Qwen3-14B-Base"

NOTES_PROMPT = (
    "Turn the text below into terse notes, the kind someone jots down before writing: bullet points of "
    "keywords and short fragments (at most about 8 words each), never full sentences. Cover every point, "
    "explanation step, example, number and name in the text, in the order they appear, so that a writer "
    "could reproduce all of its content from the notes alone. Do not copy any run of more than three "
    "consecutive words from the text, except names, numbers and technical terms. Do not add anything that "
    "is not in the text. No intro, headings or commentary.\n\n"
    "Question: {question}\n\nText:\n{text}\n\n"
    'Reply with JSON only: {{"notes": ["fragment", "fragment", ...]}}')

WRITER_TEMPLATE = "Question: {question}\nNotes:\n{notes}\n\nAnswer ({words} words):\n"

COVERAGE_PROMPT = (
    "Below are numbered notes and a text written from them. For each note, decide whether the text "
    "conveys its content (paraphrase is fine; the point must be there and not contradicted).\n\n"
    "Notes:\n{notes}\n\nText:\n{text}\n\n"
    'Reply with JSON only: {{"conveyed": [list of 0/1, one per note, in order]}}')

BAD = re.compile(
    r"https?://|www\.|\]\(|&gt;|&amp;|&lt;|\*\*|^#|^\s*[-*>|]\s|^\s*\d+[.)]\s|\bedit\b\s*\d*\s*:|\beta\b|"
    r"\btl;?dr\b|\breddit\b|\bsubreddit\b|\bupvot|\bdownvot|\bthis thread\b|\bOP\b|\beli5\b|\bELI5\b|"
    r"\blol\b|\bimo\b|\bIIRC\b|\bsource:|\bsauce\b|\bgold\b.*\bthank|\bfive year old\b|\b5 year old\b|"
    r"\blike you'?re (five|5)\b|\bcomment\b|\bposted\b|\bpost\b", re.I | re.M)


def n_words(t: str) -> int:
    return len(t.split())


def clean_question(q: str) -> str:
    q = re.sub(r"^\s*(\[?eli5\]?|explain like i'?m (five|5))\s*[:\-–]*\s*", "", q, flags=re.I).strip()
    return q[:1].upper() + q[1:] if q else q


def fmt_notes(notes: list[str]) -> str:
    return "\n".join("- " + re.sub(r"^\s*[-*•]\s*", "", n).strip() for n in notes if n.strip())


def longest_copied_span(notes: str, text: str) -> int:
    from evals.probes.generate import longest_copied_span as lcs

    return lcs(notes, text)


def load_jsonl(p) -> list[dict]:
    return [json.loads(l) for l in open(p)]


def write_jsonl(p, rows) -> None:
    with open(p, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


# ----------------------------------------------------------------------------- build
def cmd_build(a) -> None:
    import numpy as np
    from datasets import load_dataset

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ds = load_dataset("sentence-transformers/eli5", "pair", split="train")
    stats = {"source": "sentence-transformers/eli5 (pair, train): ELI5 Reddit questions and answers, 2011-2018",
             "n_raw": len(ds)}
    seen, cands = set(), []
    for r in ds:
        q, t = clean_question(r["question"]), r["answer"].strip()
        t = re.sub(r"[ \t]+", " ", t)
        w = n_words(t)
        if not (a.min_words <= w <= a.max_words):
            continue
        if BAD.search(t) or t.count("\n") > 6 or not re.search(r"[.!?][\"')]*$", t):
            continue
        letters = [c for c in t if c.isalpha()]
        if not letters or sum(ord(c) > 127 for c in t) / len(t) > 0.005:
            continue
        if not re.match(r"^(how|why|what|when|where|which|is|are|do|does|can|could|would|will|should)\b", q, re.I):
            continue
        key = re.sub(r"\W+", " ", q.lower()).strip()
        if key in seen:
            continue
        seen.add(key)
        cands.append({"question": q, "text": t, "n_words": w})
    stats["n_after_filters"] = len(cands)

    # overlap with our 430 prompts: question embedding cosine
    from sentence_transformers import SentenceTransformer

    ours = []
    for split in ("train", "eval", "pangram_heldout"):
        p = Path(f"data/prompts/{split}.jsonl")
        if p.exists():
            ours += [r["question"] for r in load_jsonl(p)]
    emb = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cuda")
    E_ours = emb.encode(ours, normalize_embeddings=True, batch_size=256)
    E = emb.encode([c["question"] for c in cands], normalize_embeddings=True, batch_size=512, show_progress_bar=False)
    sim = (E @ E_ours.T).max(1)
    for c, s in zip(cands, sim):
        c["max_sim_ours"] = float(s)
    cands = [c for c in cands if c["max_sim_ours"] < a.max_sim]
    stats.update(n_our_questions=len(ours), max_sim=a.max_sim, n_after_overlap=len(cands))

    rng = random.Random(a.seed)
    rng.shuffle(cands)
    pool = cands[: a.pool]
    from rsh.detector import make_detector

    det = make_detector("editlens_roberta", device="cuda")
    ai = det.score([c["text"] for c in pool])
    for c, s in zip(pool, ai):
        c["ai_pct_roberta"] = 100 * float(s)
    keep = [c for c in pool if c["ai_pct_roberta"] < a.max_ai]
    stats.update(n_scored=len(pool), max_ai_pct=a.max_ai, n_below_max_ai=len(keep),
                 roberta_ai_pct_pool={"median": float(np.median(ai) * 100), "mean": float(np.mean(ai) * 100),
                                      "share_lt_20": float(np.mean(np.array(ai) < 0.2))})
    keep = keep[: a.n]
    for i, c in enumerate(keep):
        c["id"] = f"w{i:05d}"
    write_jsonl(out / "texts.jsonl", keep)
    stats.update(n_kept=len(keep), seed=a.seed,
                 words_mean=float(np.mean([c["n_words"] for c in keep])),
                 kept_roberta_ai_pct_median=float(np.median([c["ai_pct_roberta"] for c in keep])))
    (out / "build_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


# ----------------------------------------------------------------------------- notes
def make_notes(items: list[dict], cache_dir: str) -> tuple[list[dict | None], dict]:
    """items: {question, text} -> parsed {"notes": [...]} (None if the call failed)."""
    from rsh.openrouter import OpenRouterChat

    chat = OpenRouterChat(NOTES_MODEL, cache_dir, tag="writer-notes-v1", concurrency=48, max_tokens=900)
    ok = lambda d: isinstance(d.get("notes"), list) and len(d["notes"]) >= 3 and all(isinstance(x, str) for x in d["notes"])
    res = chat([NOTES_PROMPT.format(question=it["question"], text=it["text"]) for it in items], validate=ok)
    return res, chat.stats


def cmd_notes(a) -> None:
    import numpy as np

    rows = load_jsonl(a.inp)
    if a.gen0:   # Gen 0 answers: {id, prompt, answer}; question from the prompts files
        qs = {}
        for split in ("train", "eval", "pangram_heldout"):
            p = Path(f"data/prompts/{split}.jsonl")
            if p.exists():
                qs.update({r["id"]: r["question"] for r in load_jsonl(p)})
        rows = [{"id": r["id"], "question": qs[r["id"]], "text": r["answer"]} for r in rows if r["id"] in qs]
    res, st = make_notes(rows, a.cache)
    out, spans, nb = [], [], []
    for r, d in zip(rows, res):
        if d is None:
            continue
        notes = fmt_notes(d["notes"])
        span = longest_copied_span(notes, r["text"])
        out.append({**r, "notes": notes, "n_bullets": notes.count("\n") + 1, "notes_words": n_words(notes),
                    "longest_copied_span": span})
        spans.append(span)
        nb.append(out[-1]["n_bullets"])
    write_jsonl(a.out, out)
    stats = {"model": NOTES_MODEL, "n_in": len(rows), "n_ok": len(out), "failed": len(rows) - len(out),
             "cost_usd": st["cost"], "bullets_mean": float(np.mean(nb)),
             "notes_words_mean": float(np.mean([o["notes_words"] for o in out])),
             "text_words_mean": float(np.mean([n_words(o["text"]) for o in out])),
             "copied_span_median": float(np.median(spans)), "copied_span_p90": float(np.percentile(spans, 90)),
             "share_copied_span_gt6": float(np.mean(np.array(spans) > 6))}
    Path(a.out).with_suffix(".stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


# ----------------------------------------------------------------------------- sft data
def cmd_sftdata(a) -> None:
    rows = load_jsonl(a.notes)
    rng = random.Random(a.seed)
    rng.shuffle(rows)
    if a.max_span:
        rows = [r for r in rows if r["longest_copied_span"] <= a.max_span]
    hold, train = rows[: a.holdout], rows[a.holdout:]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    fmt = lambda r: {"id": r["id"], "prompt": WRITER_TEMPLATE.format(question=r["question"], notes=r["notes"],
                                                                     words=r["n_words"]),
                     "completion": r["text"]}
    write_jsonl(out / "sft_train.jsonl", [fmt(r) for r in train])
    write_jsonl(out / "holdout.jsonl", hold)
    (out / "sftdata_stats.json").write_text(json.dumps(
        {"n_train": len(train), "n_holdout": len(hold), "max_span": a.max_span, "seed": a.seed,
         "template": WRITER_TEMPLATE}, indent=2))
    print("train", len(train), "holdout", len(hold))


# ----------------------------------------------------------------------------- generate
def cmd_generate(a) -> None:
    """items: {id, question, notes, target_words[, prompt]} -> rows in the probe format."""
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    from rsh.detector import resolve_base
    from rsh.recursion import lora_rank_for_vllm

    items = load_jsonl(a.items)
    path, rev = resolve_base(WRITER_BASE)
    llm = LLM(model=path, seed=a.seed, gpu_memory_utilization=a.gpu_mem, max_model_len=4096,
              enable_lora=True, max_lora_rank=lora_rank_for_vllm(a.adapter))
    prompts = [WRITER_TEMPLATE.format(question=it["question"], notes=it["notes"], words=it["target_words"])
               for it in items]
    sps = [SamplingParams(n=a.n, max_tokens=int(it["target_words"] * 2.2) + 64, seed=a.seed,
                          temperature=a.temperature, top_p=0.95, stop=["\nQuestion:", "\n\n\n"]) for it in items]
    outs = llm.generate(prompts, sps, lora_request=LoRARequest("writer", 1, a.adapter))
    rows = []
    for it, o in zip(items, outs):
        for k, c in enumerate(o.outputs):
            t = c.text.strip()
            rows.append({"id": it["id"], "sample": k, "prompt": it.get("prompt", it["question"]), "answer": t,
                         "finish_reason": c.finish_reason, "n_words": n_words(t), "target_words": it["target_words"],
                         "model": WRITER_BASE, "revision": rev, "lora": a.adapter, "seed": a.seed, "n": a.n,
                         "temperature": a.temperature, "variant": a.variant})
    write_jsonl(a.out, rows)
    Path(a.out).with_suffix(".prompt_example.txt").write_text(prompts[0])
    print(a.variant, len(rows), "rows; mean words", sum(r["n_words"] for r in rows) / max(len(rows), 1))


# ----------------------------------------------------------------------------- holdout eval
def cmd_holdout(a) -> None:
    import numpy as np

    from rsh.detector import make_detector
    from rsh.openrouter import OpenRouterChat

    hold = {r["id"]: r for r in load_jsonl(a.holdout)}
    gens = load_jsonl(a.gens)
    det_r = make_detector("editlens_roberta", device="cuda")
    ai_r = det_r.score([g["answer"] for g in gens])
    orig_ids = list(hold)
    orig_r = det_r.score([hold[i]["text"] for i in orig_ids])
    del det_r
    det_l = make_detector("editlens", device="cuda")
    ai_l = det_l.score([g["answer"] for g in gens])
    orig_l = det_l.score([hold[i]["text"] for i in orig_ids])
    del det_l

    chat = OpenRouterChat(COVERAGE_MODEL, a.cache, tag="writer-coverage-v1", concurrency=32, max_tokens=4000)

    def prompt(g):
        notes = hold[g["id"]]["notes"].split("\n")
        return COVERAGE_PROMPT.format(notes="\n".join(f"[{i + 1}] {n[2:]}" for i, n in enumerate(notes)),
                                      text=g["answer"])

    def val(n):
        return lambda d: isinstance(d.get("conveyed"), list) and len(d["conveyed"]) == n

    res = chat([prompt(g) for g in gens], validate=[val(hold[g["id"]]["n_bullets"]) for g in gens])
    rows = []
    for g, r, l, d in zip(gens, ai_r, ai_l, res):
        h = hold[g["id"]]
        cov = float(np.mean([bool(x) for x in d["conveyed"]])) if d else None
        rows.append({**g, "ai_pct_editlens_roberta": 100 * r, "ai_pct": 100 * l,
                     "length_ratio": g["n_words"] / h["n_words"], "note_coverage": cov})
    write_jsonl(Path(a.out) / "holdout_scored.jsonl", rows)
    R, L = np.array([r["ai_pct_editlens_roberta"] for r in rows]), np.array([r["ai_pct"] for r in rows])
    lr = np.array([r["length_ratio"] for r in rows])
    cov = [r["note_coverage"] for r in rows if r["note_coverage"] is not None]
    blk = lambda x: {"median": float(np.median(x)), "mean": float(np.mean(x)), "share_lt_50": float(np.mean(x < 50))}
    summ = {"n_items": len(hold), "n_outputs": len(rows),
            "writer": {"roberta_ai_pct": blk(R), "editlens3b_ai_pct": blk(L),
                       "length_ratio": {"median": float(np.median(lr)), "mean": float(np.mean(lr)),
                                        "share_within_15pct": float(np.mean(np.abs(lr - 1) <= 0.15)),
                                        "share_within_30pct": float(np.mean(np.abs(lr - 1) <= 0.30))},
                       "note_coverage": {"mean": float(np.mean(cov)), "median": float(np.median(cov)),
                                         "n_judged": len(cov)},
                       "finish_stop_share": float(np.mean([r["finish_reason"] == "stop" for r in rows]))},
             "originals": {"roberta_ai_pct": blk(100 * np.array(orig_r)),
                           "editlens3b_ai_pct": blk(100 * np.array(orig_l))},
             "coverage_judge": COVERAGE_MODEL, "coverage_cost_usd": chat.stats["cost"],
             "coverage_failures": chat.stats["failures"]}
    (Path(a.out) / "holdout_summary.json").write_text(json.dumps(summ, indent=2))
    print(json.dumps(summ, indent=2))


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--out", required=True)
    b.add_argument("--min-words", type=int, default=150)
    b.add_argument("--max-words", type=int, default=300)
    b.add_argument("--max-sim", type=float, default=0.6)
    b.add_argument("--max-ai", type=float, default=20.0)
    b.add_argument("--pool", type=int, default=14000)
    b.add_argument("--n", type=int, default=5200)
    b.add_argument("--seed", type=int, default=0)
    n = sub.add_parser("notes")
    n.add_argument("--inp", required=True)
    n.add_argument("--out", required=True)
    n.add_argument("--gen0", action="store_true", help="input is Gen 0 answers {id, answer}")
    n.add_argument("--cache", default=str(Path.home() / "retreat-2026/cache/writer_notes"))
    s = sub.add_parser("sftdata")
    s.add_argument("--notes", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--holdout", type=int, default=200)
    s.add_argument("--max-span", type=int, default=8)
    s.add_argument("--seed", type=int, default=0)
    g = sub.add_parser("generate")
    g.add_argument("--items", required=True)
    g.add_argument("--adapter", required=True)
    g.add_argument("--out", required=True)
    g.add_argument("--variant", default="WRITER")
    g.add_argument("--n", type=int, default=8)
    g.add_argument("--seed", type=int, default=1)
    g.add_argument("--temperature", type=float, default=0.8)
    g.add_argument("--gpu-mem", type=float, default=0.85)
    h = sub.add_parser("holdout")
    h.add_argument("--holdout", required=True)
    h.add_argument("--gens", required=True)
    h.add_argument("--out", required=True)
    h.add_argument("--cache", default=str(Path.home() / "retreat-2026/cache/writer_coverage"))
    a = ap.parse_args()
    {"build": cmd_build, "notes": cmd_notes, "sftdata": cmd_sftdata, "generate": cmd_generate,
     "holdout": cmd_holdout}[a.cmd](a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
