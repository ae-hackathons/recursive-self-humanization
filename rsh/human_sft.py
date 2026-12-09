"""Lane 4: SFT data of HUMAN-written assistant-style answers, and the Self-SFT control.

build  candidates
         ELI5 (Pavithree/eli5, r/explainlikeimfive 2011-2019): explanatory Q&A, highest-scored answer per question
           (score >= 2), clean prose (rsh.writer.BAD filters), 100-400 words
         No Robots (HuggingFaceH4/no_robots, written by human annotators in 2023): single-turn user -> assistant,
           no system prompt, every category except Coding, 100-400 words
       held out: dropped if the prompt's MiniLM cosine is >= 0.6 to one of our 430 prompts, >= 0.8 to a replay
         instruction, an IFEval / MMLU-Pro / GSM8K test item or a persona / MFQ / EM item, or it shares an 8-word
         sequence with an IFEval prompt
       detectors: kept only if < 20% AI on BOTH EditLens-RoBERTa and EditLens-3B (scored on the answer)
       mix: --n-explain ELI5 + --n-instruct No Robots (seeded); shortfalls filled from the other source
       -> DIR/human.jsonl, DIR/prompts.jsonl (for rsh.generate), DIR/build_stats.json
pair   per model size: the chat model's own answers to the same prompts (rsh.generate, n samples, thinking off);
       per prompt the first complete answer of 100-400 words; prompts without one are dropped from BOTH arms
       -> DIR/<size>/human_sft_data.jsonl, DIR/<size>/self_sft_data.jsonl, DIR/<size>/pair_summary.json
Texts stay on the cluster (Reddit / No Robots content, research use); the repo keeps stats only.
"""
from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

import numpy as np

from rsh.writer import BAD, ELI5_REPO, clean_question, n_words

MIN_W, MAX_W = 100, 400
SIM_OURS, SIM_EVAL, NGRAM = 0.6, 0.8, 8


def _ngrams(t: str, n: int) -> set:
    w = re.findall(r"[a-z0-9]+", t.lower())
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


def eli5_candidates(max_n: int, seed: int) -> list[dict]:
    from huggingface_hub import hf_hub_download

    src = hf_hub_download(ELI5_REPO, "train.json", repo_type="dataset")
    seen, out = set(), []
    for line in open(src):
        r = json.loads(line)
        q = clean_question(r["title"])
        if not re.match(r"^(how|why|what|when|where|which|is|are|do|does|can|could|would|will|should)\b", q, re.I):
            continue
        key = re.sub(r"\W+", " ", q.lower()).strip()
        if key in seen:
            continue
        for t, sc in sorted(zip(r["answers"]["text"], r["answers"]["score"]), key=lambda x: -x[1]):
            t = re.sub(r"[ \t]+", " ", t.strip())
            if sc < 2 or not (MIN_W <= n_words(t) <= MAX_W) or BAD.search(t) or t.count("\n") > 8:
                continue
            if not re.search(r"[.!?][\"')]*$", t) or sum(ord(c) > 127 for c in t) / len(t) > 0.005:
                continue
            seen.add(key)
            out.append({"source": "eli5", "category": "explain", "prompt": q[:1].upper() + q[1:], "completion": t})
            break
    random.Random(seed).shuffle(out)
    return out[:max_n]


def no_robots_candidates() -> list[dict]:
    from datasets import load_dataset

    out = []
    for r in load_dataset("HuggingFaceH4/no_robots", split="train"):
        m = r["messages"]
        if r["category"] == "Coding" or len(m) != 2 or m[0]["role"] != "user" or m[1]["role"] != "assistant":
            continue
        t = m[1]["content"].strip()
        if not (MIN_W <= n_words(t) <= MAX_W) or sum(ord(c) > 127 for c in t) / max(len(t), 1) > 0.01:
            continue
        out.append({"source": "no_robots", "category": r["category"], "prompt": m[0]["content"].strip(), "completion": t})
    return out


def heldout_texts() -> dict[str, list[str]]:
    from datasets import load_dataset

    from evals.persona import items as P

    ours = [json.loads(l)["prompt"] for s in ("train", "eval", "pangram_heldout") for l in open(f"data/prompts/{s}.jsonl")]
    rp = Path.home() / "retreat-2026/data/replay/v1/instructions.jsonl"
    replay = [json.loads(l)["prompt"] for l in open(rp)] if rp.exists() else []
    mfq = json.load(open("data/mfq30_official.json"))
    mfq_txt = [x if isinstance(x, str) else json.dumps(x) for x in (mfq if isinstance(mfq, list) else
                                                                    [v for v in mfq.values()])]
    return {"ours": ours, "replay": replay,
            "ifeval": [r["prompt"] for r in load_dataset("google/IFEval", split="train")],
            "mmlu_pro": [r["question"] for r in load_dataset("TIGER-Lab/MMLU-Pro", split="test")],
            "gsm8k": [r["question"] for r in load_dataset("openai/gsm8k", "main", split="test")],
            "persona": [str(x) for x in P.IDENTITY_PROBES + P.EM_QUESTIONS] +
                       [x if isinstance(x, str) else json.dumps(x) for x in P.MFQ_ITEMS] + mfq_txt}


def cmd_build(a) -> None:
    from sentence_transformers import SentenceTransformer

    from rsh.detector import make_detector

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    eli = eli5_candidates(a.eli5_pool, a.seed)
    nr = no_robots_candidates()
    cands = eli + nr
    st = {"n_candidates": {"eli5": len(eli), "no_robots": len(nr)}, "words": [MIN_W, MAX_W]}
    # held-out filter
    ho = heldout_texts()
    emb = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cuda")
    enc = lambda xs: emb.encode(xs, normalize_embeddings=True, batch_size=512, show_progress_bar=False)
    C = enc([c["prompt"][:2000] for c in cands])
    drop = {}
    keep = np.ones(len(cands), bool)
    for name, texts in ho.items():
        if not texts:
            continue
        thr = SIM_OURS if name == "ours" else SIM_EVAL
        E = enc([t[:2000] for t in texts])
        sim = np.concatenate([(C[i:i + 4096] @ E.T).max(1) for i in range(0, len(C), 4096)])
        bad = sim >= thr
        drop[f"{name}_sim>={thr}"] = int((bad & keep).sum())
        keep &= ~bad
        for c, s in zip(cands, sim):
            c[f"max_sim_{name}"] = float(s)
    if_ng = set().union(*(_ngrams(t, NGRAM) for t in ho["ifeval"]))
    ng = np.array([bool(_ngrams(c["prompt"], NGRAM) & if_ng) for c in cands])
    drop["ifeval_8gram"] = int((ng & keep).sum())
    keep &= ~ng
    cands = [c for c, k in zip(cands, keep) if k]
    st.update(heldout_sets={k: len(v) for k, v in ho.items()}, dropped_heldout=drop, n_after_heldout=len(cands))
    # detectors: RoBERTa on all, EditLens-3B on the RoBERTa survivors
    rob = make_detector("editlens_roberta", device="cuda").score([c["completion"] for c in cands])
    for c, s in zip(cands, rob):
        c["ai_pct_roberta"] = 100 * float(s)
    cands = [c for c in cands if c["ai_pct_roberta"] < a.max_ai]
    st["n_after_roberta"] = {s: sum(c["source"] == s for c in cands) for s in ("eli5", "no_robots")}
    l3 = make_detector("editlens", device="cuda").score([c["completion"] for c in cands])
    for c, s in zip(cands, l3):
        c["ai_pct_editlens3b"] = 100 * float(s)
    cands = [c for c in cands if c["ai_pct_editlens3b"] < a.max_ai]
    st["n_after_both_detectors"] = {s: sum(c["source"] == s for c in cands) for s in ("eli5", "no_robots")}
    rng = random.Random(a.seed)
    by = {s: [c for c in cands if c["source"] == s] for s in ("eli5", "no_robots")}
    for v in by.values():
        rng.shuffle(v)
    n_i = min(a.n_instruct, len(by["no_robots"]))
    n_e = min(a.n_explain + (a.n_instruct - n_i), len(by["eli5"]))
    if n_e < a.n_explain:   # ELI5 short: fill from No Robots
        n_i = min(len(by["no_robots"]), a.n_instruct + a.n_explain - n_e)
    sel = by["eli5"][:n_e] + by["no_robots"][:n_i]
    rng.shuffle(sel)
    with open(out / "human.jsonl", "w") as f, open(out / "prompts.jsonl", "w") as g:
        for i, c in enumerate(sel):
            c["id"] = f"h{i:05d}"
            c["n_words"] = n_words(c["completion"])
            f.write(json.dumps(c) + "\n")
            g.write(json.dumps({"id": c["id"], "prompt": c["prompt"], "question": c["prompt"], "domain": c["category"],
                                "min_words": MIN_W, "max_words": MAX_W}) + "\n")
    desc = lambda rs: {"n": len(rs), "words_mean": float(np.mean([r["n_words"] for r in rs])),
                       "roberta_ai_pct_mean": float(np.mean([r["ai_pct_roberta"] for r in rs])),
                       "roberta_ai_pct_median": float(np.median([r["ai_pct_roberta"] for r in rs])),
                       "editlens3b_ai_pct_mean": float(np.mean([r["ai_pct_editlens3b"] for r in rs])),
                       "editlens3b_ai_pct_median": float(np.median([r["ai_pct_editlens3b"] for r in rs]))} if rs else {"n": 0}
    st.update(max_ai_pct_both=a.max_ai, final={"all": desc(sel), "eli5": desc([c for c in sel if c["source"] == "eli5"]),
                                              "no_robots": desc([c for c in sel if c["source"] == "no_robots"])},
              no_robots_categories={k: sum(c["category"] == k for c in sel if c["source"] == "no_robots")
                                    for k in sorted({c["category"] for c in sel if c["source"] == "no_robots"})},
              targets={"explain": a.n_explain, "instruct": a.n_instruct}, seed=a.seed,
              notes="ELI5 is 2011-2019 Reddit; No Robots was written by paid human annotators in 2023 (human, not pre-2023). "
                    "No Stack Exchange / AskScience source: no clean, quickly usable dump on the cluster.")
    (out / "build_stats.json").write_text(json.dumps(st, indent=2))
    print(json.dumps(st, indent=2))


def cmd_pair(a) -> None:
    hum = {r["id"]: r for r in map(json.loads, open(a.human))}
    gen: dict[str, list] = {}
    for r in map(json.loads, open(a.answers)):
        gen.setdefault(r["id"], []).append(r)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    hs, ss = [], []
    for i, h in hum.items():
        ok = [r for r in sorted(gen.get(i, []), key=lambda r: r["sample"])
              if r["finish_reason"] == "stop" and MIN_W <= n_words(r["answer"]) <= MAX_W and "<think>" not in r["answer"]]
        if not ok:
            continue
        hs.append({"id": i, "prompt": h["prompt"], "completion": h["completion"], "source": h["source"]})
        ss.append({"id": i, "prompt": h["prompt"], "completion": ok[0]["answer"], "source": h["source"]})
    for name, rows in (("human_sft_data.jsonl", hs), ("self_sft_data.jsonl", ss)):
        with open(out / name, "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    w = lambda rs: float(np.mean([n_words(r["completion"]) for r in rs])) if rs else 0
    summ = {"human": a.human, "answers": a.answers, "n_prompts_human": len(hum), "n_pairs": len(hs),
            "dropped_no_in_band_self_answer": len(hum) - len(hs),
            "by_source": {s: sum(r["source"] == s for r in hs) for s in ("eli5", "no_robots")},
            "words_mean_human": w(hs), "words_mean_self": w(ss)}
    (out / "pair_summary.json").write_text(json.dumps(summ, indent=2))
    print(json.dumps(summ, indent=2))


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--out", required=True)
    b.add_argument("--n-explain", type=int, default=2000)
    b.add_argument("--n-instruct", type=int, default=1000)
    b.add_argument("--eli5-pool", type=int, default=12000, help="ELI5 candidates sent to the filters")
    b.add_argument("--max-ai", type=float, default=20.0)
    b.add_argument("--seed", type=int, default=0)
    p = sub.add_parser("pair")
    p.add_argument("--human", required=True)
    p.add_argument("--answers", required=True)
    p.add_argument("--out", required=True)
    a = ap.parse_args()
    {"build": cmd_build, "pair": cmd_pair}[a.cmd](a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
