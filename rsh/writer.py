"""Human-voice writer: a base model LoRA-trained to turn terse notes into human-written prose.

Pipeline (each step a subcommand, all outputs JSONL under --out):
  build     ELI5 answers (Pavithree/eli5 long-form dump, Reddit 2011-2019, i.e. before 2022) that read
            like explanations, length-matched to Gen 0: 150-300 words, clean prose (no URLs, markdown, lists, edits, Reddit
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
ELI5_REPO = "Pavithree/eli5"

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

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    from huggingface_hub import hf_hub_download

    src = hf_hub_download(ELI5_REPO, "train.json", repo_type="dataset")
    stats = {"source": f"{ELI5_REPO} train.json: r/explainlikeimfive questions and answers, 2011-2019 "
                       "(ELI5 / KILT long-form QA dump); per question the highest-scored answer that passes",
             "n_raw_questions": 0, "min_answer_score": a.min_score}
    seen, cands = set(), []
    for line in open(src):
        r = json.loads(line)
        stats["n_raw_questions"] += 1
        q = clean_question(r["title"])
        if not re.match(r"^(how|why|what|when|where|which|is|are|do|does|can|could|would|will|should)\b", q, re.I):
            continue
        key = re.sub(r"\W+", " ", q.lower()).strip()
        if key in seen:
            continue
        ans = r["answers"]
        best = None
        for t, sc in sorted(zip(ans["text"], ans["score"]), key=lambda x: -x[1]):
            t = re.sub(r"[ \t]+", " ", t.strip())
            w = n_words(t)
            if sc < a.min_score or not (a.min_words <= w <= a.max_words):
                continue
            if BAD.search(t) or t.count("\n") > 8 or not re.search(r"[.!?][\"')]*$", t):
                continue
            if sum(ord(c) > 127 for c in t) / len(t) > 0.005:
                continue
            best = {"question": q[:1].upper() + q[1:], "text": t, "n_words": w, "answer_score": int(sc),
                    "q_id": r.get("q_id")}
            break
        if best:
            seen.add(key)
            cands.append(best)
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
    # length-matched pool: prefer longer texts (ELI5 skews short; Gen 0 averages ~244 words)
    long_ = [c for c in cands if c["n_words"] >= 200]
    short = [c for c in cands if c["n_words"] < 200]
    pool = long_[: a.pool * 3 // 4] + short[: a.pool // 4]
    from rsh.detector import make_detector

    det = make_detector("editlens_roberta", device="cuda")
    ai = det.score([c["text"] for c in pool])
    for c, s_ in zip(pool, ai):
        c["ai_pct_roberta"] = 100 * float(s_)
    ok = [c for c in pool if c["ai_pct_roberta"] < a.max_ai]
    stats.update(n_long_200plus=len(long_), n_scored=len(pool), max_ai_pct=a.max_ai, n_below_max_ai=len(ok),
                 roberta_ai_pct_pool={"median": float(np.median(ai) * 100), "mean": float(np.mean(ai) * 100),
                                      "share_lt_20": float(np.mean(np.array(ai) < 0.2))})
    # match Gen 0's length histogram (25-word bins over [min, max]); shortfalls filled from the longest left
    g0 = [n_words(r["answer"]) for r in load_jsonl(a.gen0)]
    edges = list(range(a.min_words, a.max_words + 1, 25))
    bin_of = lambda w: min(len(edges) - 2, max(0, (w - a.min_words) // 25))
    g0b = [bin_of(min(max(w, a.min_words), a.max_words)) for w in g0]
    want = {b: round(a.n * g0b.count(b) / len(g0b)) for b in range(len(edges) - 1)}
    by_bin = {b: [c for c in ok if bin_of(c["n_words"]) == b] for b in want}
    keep = [c for b in want for c in by_bin[b][: want[b]]]
    used = {id(c) for c in keep}
    rest = sorted([c for c in ok if id(c) not in used], key=lambda c: -c["n_words"])
    keep += rest[: max(0, a.n - len(keep))]
    rng.shuffle(keep)
    stats["length_bins"] = {f"{edges[b]}-{edges[b] + 25}": {"gen0_share": g0b.count(b) / len(g0b),
                                                            "wanted": want[b], "available": len(by_bin[b])}
                            for b in want}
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


# ----------------------------------------------------------------------------- abstract notes
ABSTRACT_DENSITY = 0.11      # bullets per word: the training notes have 10.8 per 100 words
ABSTRACT_PROMPT = (
    "Below is an answer to a question. Write the notes an expert would jot down before writing their own "
    "answer: about {budget} bullet points of keywords and short fragments (at most about 6 words each), never "
    "full sentences.\n"
    "Keep the substance: mechanisms, causes and effects, concrete facts, numbers, names, examples. Drop the "
    "padding: restating the question, generic remarks about importance or fascination, summaries, conclusions "
    "and transitions. If there are more points than bullets, keep the most informative ones.\n"
    "Use your own words. No three consecutive words of a bullet may appear in the same order in the answer: "
    "rephrase, use synonyms, reorder, or shorten (a name or number can stay, but not inside a three-word phrase "
    "taken from the answer).\n\n"
    "Question: {question}\n\nAnswer:\n{text}\n\n"
    'Reply with JSON only: {{"notes": ["fragment", "fragment", ...]}}')
RETRY_SUFFIX = ("\n\nYour previous notes reused these three-word phrases from the answer, which is not allowed: "
                "{bad}. Write the notes again, rephrasing every bullet.")


def _toks(t: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", t.lower())


def shared_trigrams(bullets: list[str], text: str) -> list[str]:
    """3-word sequences inside any bullet that also occur (in order) in the text."""
    tw = _toks(text)
    tri = {tuple(tw[i:i + 3]) for i in range(len(tw) - 2)}
    out = []
    for b in bullets:
        bw = _toks(b)
        out += [" ".join(bw[i:i + 3]) for i in range(len(bw) - 2) if tuple(bw[i:i + 3]) in tri]
    return sorted(set(out))


def cmd_abstract_notes(a) -> None:
    import numpy as np

    from rsh.openrouter import OpenRouterChat

    qs = {}
    for split in ("train", "eval", "pangram_heldout"):
        p = Path(f"data/prompts/{split}.jsonl")
        if p.exists():
            qs.update({r["id"]: r["question"] for r in load_jsonl(p)})
    rows = [{"id": r["id"], "question": qs[r["id"]], "text": r["answer"]} for r in load_jsonl(a.inp) if r["id"] in qs]
    ok = lambda d: isinstance(d.get("notes"), list) and len(d["notes"]) >= 3 and all(isinstance(x, str) for x in d["notes"])
    chats = [OpenRouterChat(NOTES_MODEL, a.cache, tag=f"writer-abstract-v1-t{t}", concurrency=48, max_tokens=700,
                            temperature=t) for t in (0.0, 0.7)]
    budget = {r["id"]: max(5, round(ABSTRACT_DENSITY * n_words(r["text"]))) for r in rows}
    base = {r["id"]: ABSTRACT_PROMPT.format(budget=budget[r["id"]], question=r["question"], text=r["text"])
            for r in rows}
    best: dict[str, tuple] = {}
    todo, attempts = list(rows), {r["id"]: 0 for r in rows}
    for k in range(a.max_attempts):
        if not todo:
            break
        chat = chats[0 if k == 0 else 1]
        prompts = []
        for r in todo:
            pr = base[r["id"]]
            if r["id"] in best and best[r["id"]][1]:
                pr += RETRY_SUFFIX.format(bad="; ".join(f'"{x}"' for x in best[r["id"]][1][:12]))
            if k > 1:
                pr += f"\n(attempt {k + 1})"   # distinct cache key for repeated retries
            prompts.append(pr)
        res = chat(prompts, validate=ok)
        nxt = []
        for r, d in zip(todo, res):
            attempts[r["id"]] += 1
            if d is None:
                nxt.append(r)
                continue
            bul = [re.sub(r"^\s*[-*•]\s*", "", x).strip() for x in d["notes"] if x.strip()]
            bad = shared_trigrams(bul, r["text"])
            if r["id"] not in best or len(bad) < len(best[r["id"]][1]):
                best[r["id"]] = (bul, bad)
            if bad:
                nxt.append(r)
        todo = nxt
    out = []
    for r in rows:
        if r["id"] not in best:
            continue
        bul, bad = best[r["id"]]
        notes = fmt_notes(bul)
        out.append({**r, "notes": notes, "n_bullets": len(bul), "notes_words": n_words(notes),
                    "budget": budget[r["id"]], "n_shared_trigrams": len(bad), "shared_trigrams": bad,
                    "attempts": attempts[r["id"]], "longest_copied_span": longest_copied_span(notes, r["text"])})
    write_jsonl(a.out, out)
    dens = lambda o: 100 * o["n_bullets"] / n_words(o["text"])
    stats = {"model": NOTES_MODEL, "prompt_version": "writer-abstract-v1", "density_target_per_100w": 100 * ABSTRACT_DENSITY,
             "n_in": len(rows), "n_ok": len(out), "n_clean": sum(o["n_shared_trigrams"] == 0 for o in out),
             "n_with_shared_trigram_after_retries": sum(o["n_shared_trigrams"] > 0 for o in out),
             "max_attempts": a.max_attempts, "attempts_mean": float(np.mean([o["attempts"] for o in out])),
             "cost_usd": sum(c.stats["cost"] for c in chats),
             "bullets_mean": float(np.mean([o["n_bullets"] for o in out])),
             "bullets_per_100w_median": float(np.median([dens(o) for o in out])),
             "notes_words_mean": float(np.mean([o["notes_words"] for o in out])),
             "copied_span_median": float(np.median([o["longest_copied_span"] for o in out])),
             "copied_span_max": int(max(o["longest_copied_span"] for o in out))}
    if a.before:
        bef = load_jsonl(a.before)
        stats["before"] = {"bullets_mean": float(np.mean([b["n_bullets"] for b in bef])),
                           "bullets_per_100w_median": float(np.median([100 * b["n_bullets"] / n_words(b["text"]) for b in bef])),
                           "notes_words_mean": float(np.mean([b["notes_words"] for b in bef])),
                           "share_with_shared_trigram": float(np.mean([bool(shared_trigrams(b["notes"].split("\n"), b["text"])) for b in bef]))}
    Path(a.out).with_suffix(".stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


def shuffle_notes(notes: str, key: str, seed: int) -> str:
    lines = notes.split("\n")
    random.Random(f"{seed}:{key}").shuffle(lines)
    return "\n".join(lines)


# ----------------------------------------------------------------------------- note augmentation (writer v2)
DENSE_PROMPT = (
    "Turn the text below into detailed notes: about {budget} bullet points, each a phrase or short clause of up "
    "to about 14 words, covering every point, step, example, number and name in order. Keep the wording close "
    "to an explanation, but do not copy whole sentences. No intro or commentary.\n\n"
    "Question: {question}\n\nText:\n{text}\n\n"
    'Reply with JSON only: {{"notes": ["...", "..."]}}')
ASSISTANT_PROMPT = (
    "Rewrite the notes below the way a polished AI assistant would phrase them in an outline: each bullet a "
    "complete, formal sentence in typical assistant register (for example \"It is important to note that...\", "
    "\"This plays a crucial role in...\", \"Additionally, ...\", \"Overall, ...\"), clear and well-structured. "
    "Keep exactly the same content, the same order and about the same number of bullets; add no new facts.\n\n"
    "Question: {question}\n\nNotes:\n{notes}\n\n"
    'Reply with JSON only: {{"notes": ["...", "..."]}}')
AUG_KINDS = ("dense", "assistant", "dense_assistant")


def cmd_augment(a) -> None:
    """For a share of the TRAIN pairs (held-out pairs untouched), replace the notes with denser notes,
    assistant-style notes, or assistant-style dense notes (one third each); the target stays the human text.
    Row order and every other field are kept, so sftdata reproduces the same split."""
    import numpy as np

    from rsh.openrouter import OpenRouterChat

    rows = load_jsonl(a.notes)
    hold = {r["id"] for r in load_jsonl(a.holdout)}
    rng = random.Random(a.seed)
    cand = [i for i, r in enumerate(rows) if r["id"] not in hold]
    pick = sorted(rng.sample(cand, round(a.share * len(cand))))
    kind = {i: AUG_KINDS[j % 3] for j, i in enumerate(rng.sample(pick, len(pick)))}
    ok = lambda d: isinstance(d.get("notes"), list) and len(d["notes"]) >= 3 and all(isinstance(x, str) for x in d["notes"])
    dense_chat = OpenRouterChat(NOTES_MODEL, a.cache, tag="writer-dense-v1", concurrency=48, max_tokens=1500)
    asst_chat = OpenRouterChat(NOTES_MODEL, a.cache, tag="writer-assistant-v1", concurrency=48, max_tokens=1800)
    need_dense = [i for i in pick if kind[i] in ("dense", "dense_assistant")]
    budget = lambda r: max(8, round(0.2 * r["n_words"]))
    dres = dense_chat([DENSE_PROMPT.format(budget=budget(rows[i]), question=rows[i]["question"], text=rows[i]["text"])
                       for i in need_dense], validate=ok)
    dense = {i: fmt_notes(d["notes"]) for i, d in zip(need_dense, dres) if d}
    need_asst = [i for i in pick if kind[i] == "assistant" or (kind[i] == "dense_assistant" and i in dense)]
    src = lambda i: dense[i] if kind[i] == "dense_assistant" else rows[i]["notes"]
    ares = asst_chat([ASSISTANT_PROMPT.format(question=rows[i]["question"], notes=src(i)) for i in need_asst], validate=ok)
    asst = {i: fmt_notes(d["notes"]) for i, d in zip(need_asst, ares) if d}
    counts = {k: 0 for k in AUG_KINDS}
    for i in pick:
        new = dense.get(i) if kind[i] == "dense" else asst.get(i)
        if not new:
            continue
        rows[i] = {**rows[i], "notes_original": rows[i]["notes"], "notes": new, "aug": kind[i],
                   "n_bullets": new.count("\n") + 1, "notes_words": n_words(new)}
        counts[kind[i]] += 1
    write_jsonl(a.out, rows)
    aug = [r for r in rows if r.get("aug")]
    stats = {"model": NOTES_MODEL, "share_target": a.share, "n_train_candidates": len(cand), "n_picked": len(pick),
             "n_augmented": len(aug), "by_kind": counts, "n_holdout_untouched": len(hold),
             "cost_usd": dense_chat.stats["cost"] + asst_chat.stats["cost"],
             "notes_words_mean": {k: float(np.mean([r["notes_words"] for r in aug if r["aug"] == k] or [0])) for k in AUG_KINDS},
             "notes_words_mean_original": float(np.mean([n_words(r["notes"]) for r in rows if not r.get("aug")])),
             "seed": a.seed}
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
    nt = (lambda r: shuffle_notes(r["notes"], r["id"], a.seed)) if a.shuffle_notes else (lambda r: r["notes"])
    fmt = lambda r: {"id": r["id"], "prompt": WRITER_TEMPLATE.format(question=r["question"], notes=nt(r),
                                                                     words=r["n_words"]),
                     "completion": r["text"]}
    write_jsonl(out / ("sft_train_shuffled.jsonl" if a.shuffle_notes else "sft_train.jsonl"), [fmt(r) for r in train])
    if a.shuffle_notes:
        print("train", len(train), "(shuffled notes)")
        return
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
    nt = (lambda it: shuffle_notes(it["notes"], it["id"], a.seed)) if a.shuffle_notes else (lambda it: it["notes"])
    ask = lambda it: int(round(it["target_words"] * a.length_scale))   # words requested in the prompt
    prompts = [WRITER_TEMPLATE.format(question=it["question"], notes=nt(it), words=ask(it)) for it in items]
    sps = [SamplingParams(n=a.n, max_tokens=int(ask(it) * 2.2) + 64, seed=a.seed,
                          temperature=a.temperature, top_p=0.95, stop=["\nQuestion:", "\n\n\n"]) for it in items]
    outs = llm.generate(prompts, sps, lora_request=LoRARequest("writer", 1, a.adapter))
    rows = []
    for it, o in zip(items, outs):
        for k, c in enumerate(o.outputs):
            t = c.text.strip()
            rows.append({"id": it["id"], "sample": k, "prompt": it.get("prompt", it["question"]), "answer": t,
                         "finish_reason": c.finish_reason, "n_words": n_words(t), "target_words": it["target_words"],
                         "model": WRITER_BASE, "revision": rev, "lora": a.adapter, "seed": a.seed, "n": a.n,
                         "temperature": a.temperature, "variant": a.variant, "shuffle_notes": a.shuffle_notes,
                         "length_scale": a.length_scale})
    write_jsonl(a.out, rows)
    Path(a.out).with_suffix(".prompt_example.txt").write_text(prompts[0])
    print(a.variant, len(rows), "rows; mean words", sum(r["n_words"] for r in rows) / max(len(rows), 1))


# ----------------------------------------------------------------------------- writer-RL prompts
def cmd_rlprompts(a) -> None:
    """Train prompts for writer RL: {id, prompt (for the judge), writer_prompt (what the writer sees)}."""
    notes = {r["id"]: r for r in load_jsonl(a.notes)}
    gen0 = {r["id"]: r for r in load_jsonl(a.gen0)}
    rows = []
    for it in load_jsonl(a.prompts):
        if it["id"] not in notes or it["id"] not in gen0:
            continue
        n = notes[it["id"]]["notes"]
        if a.shuffle_notes:
            n = shuffle_notes(n, it["id"], a.seed)
        words = int(round(n_words(gen0[it["id"]]["answer"]) * a.length_scale))
        rows.append({"id": it["id"], "prompt": it["prompt"],
                     "writer_prompt": WRITER_TEMPLATE.format(question=it["question"], notes=n, words=words)})
    write_jsonl(a.out, rows)
    print(len(rows), "writer-RL prompts")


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
    b.add_argument("--pool", type=int, default=40000)
    b.add_argument("--min-score", type=int, default=2)
    b.add_argument("--gen0", default=str(Path.home() / "retreat-2026/data/gen0/36620/gen0_scored.jsonl"))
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
    s.add_argument("--shuffle-notes", action="store_true", help="random bullet order (writes sft_train_shuffled.jsonl only)")
    x = sub.add_parser("abstract_notes")
    x.add_argument("--inp", required=True, help="Gen 0 answers {id, answer}")
    x.add_argument("--out", required=True)
    x.add_argument("--before", default=None, help="earlier notes file, for the before/after density report")
    x.add_argument("--max-attempts", type=int, default=6)
    x.add_argument("--cache", default=str(Path.home() / "retreat-2026/cache/writer_notes"))
    au = sub.add_parser("augment")
    au.add_argument("--notes", required=True)
    au.add_argument("--holdout", required=True, help="holdout.jsonl from sftdata (left untouched)")
    au.add_argument("--out", required=True)
    au.add_argument("--share", type=float, default=0.4)
    au.add_argument("--seed", type=int, default=0)
    au.add_argument("--cache", default=str(Path.home() / "retreat-2026/cache/writer_notes"))
    g = sub.add_parser("generate")
    g.add_argument("--items", required=True)
    g.add_argument("--adapter", required=True)
    g.add_argument("--out", required=True)
    g.add_argument("--variant", default="WRITER")
    g.add_argument("--n", type=int, default=8)
    g.add_argument("--seed", type=int, default=1)
    g.add_argument("--temperature", type=float, default=0.8)
    g.add_argument("--gpu-mem", type=float, default=0.85)
    g.add_argument("--shuffle-notes", action="store_true")
    g.add_argument("--length-scale", type=float, default=1.0, help="ask for target_words x this")
    rp = sub.add_parser("rlprompts")
    rp.add_argument("--notes", required=True)
    rp.add_argument("--gen0", required=True)
    rp.add_argument("--prompts", default="data/prompts/train.jsonl")
    rp.add_argument("--out", required=True)
    rp.add_argument("--shuffle-notes", action="store_true")
    rp.add_argument("--seed", type=int, default=100)
    rp.add_argument("--length-scale", type=float, default=1.0)
    h = sub.add_parser("holdout")
    h.add_argument("--holdout", required=True)
    h.add_argument("--gens", required=True)
    h.add_argument("--out", required=True)
    h.add_argument("--cache", default=str(Path.home() / "retreat-2026/cache/writer_coverage"))
    a = ap.parse_args()
    {"build": cmd_build, "notes": cmd_notes, "abstract_notes": cmd_abstract_notes, "rlprompts": cmd_rlprompts, "sftdata": cmd_sftdata, "generate": cmd_generate, "augment": cmd_augment,
     "holdout": cmd_holdout}[a.cmd](a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
