"""Read the outputs: surface stats per checkpoint on the held-out standalone answers (60 eval prompts x 8), and
6 random prompts side by side. Writes JSON (stats) and a markdown fragment (samples).

Stats per answer, averaged over answers (95% CI: bootstrap over prompts, 2,000, seed 0):
  lowercase_starts_pct   % of sentences whose first letter is lowercase
  unknown_words_per100   words (alphabetic, >= 3 letters, not capitalised mid-sentence) unknown to pyspellchecker's
                         English dictionary, per 100 words (a typo proxy: technical terms count too, equally for every
                         checkpoint; aspell is not installed on the cluster)
  headers / bullets      markdown header lines (#) and list lines (-, *, +, bullet, "1.") per answer
  contractions_per100    n't 're 've 'll 'd 'm and pronoun/demonstrative 's (it's, that's, ...), per 100 words
  sentence_words         mean words per sentence; sentence_words_sd: SD within the answer
  non_ascii_per1000      non-ASCII characters per 1,000 characters (after normalisation: none expected)
  emoji_per_answer       emoji per answer
  em_dash_per100         em/en dashes per 100 words; exclam_per100, question_per100, first_person_i_per100,
  second_person_per100   "you/your" per 100 words; words: answer length
  and_per100, commas_per_sentence (run-on chaining), repeated_sentence_pct (sentences repeated verbatim within the
  answer), summary_closer (share of answers with a paragraph opening "Overall/In summary/..."), paragraphs

  python -m evals.surface_samples --set name=scored.jsonl ... --out-json J --out-md M [--n-show 6]
"""
from __future__ import annotations

import argparse
import json
import random
import re

import numpy as np

SENT = re.compile(r"(?<=[.!?])[\"')\]]*\s+")
CONTR = re.compile(r"\b\w+(n['’]t|['’](re|ve|ll|d|m))\b|\b(it|that|there|here|what|who|he|she|let|where|how)['’]s\b", re.I)
EMOJI = re.compile("[\U0001F300-\U0001FAFF\U00002600-\U000027BF\U0001F000-\U0001F2FF]")
WORD = re.compile(r"[A-Za-z][A-Za-z'’-]*")


def per_answer(text: str, spell) -> dict:
    words = WORD.findall(text)
    nw = max(len(words), 1)
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    sents = [s.strip() for p in lines for s in SENT.split(p) if s.strip()]
    sents = [s for s in sents if not re.match(r"^(#+\s|[-*+•]\s|\d+[.)]\s)", s)] or sents
    firsts = [re.search(r"[A-Za-z]", s) for s in sents]
    low = [m.group(0).islower() for m in firsts if m]
    slen = [len(WORD.findall(s)) for s in sents]
    cand = [w.lower().strip("'’-") for w in words if len(w) >= 3 and w.isalpha() and w.islower()]
    unknown = spell.unknown(cand) if cand else set()
    n_unknown = sum(1 for w in cand if w in unknown)
    return {
        "words": len(words),
        "lowercase_starts_pct": 100 * float(np.mean(low)) if low else 0.0,
        "unknown_words_per100": 100 * n_unknown / nw,
        "headers": sum(bool(re.match(r"^#{1,6}\s", l)) for l in lines),
        "bullets": sum(bool(re.match(r"^([-*+•]|\d+[.)])\s", l)) for l in lines),
        "contractions_per100": 100 * len(CONTR.findall(text)) / nw,
        "sentence_words": float(np.mean(slen)) if slen else 0.0,
        "sentence_words_sd": float(np.std(slen)) if len(slen) > 1 else 0.0,
        "non_ascii_per1000": 1000 * sum(ord(c) > 127 for c in text) / max(len(text), 1),
        "emoji_per_answer": len(EMOJI.findall(text)),
        "em_dash_per100": 100 * (text.count("—") + text.count("–") + text.count(" - ")) / nw,
        "exclam_per100": 100 * text.count("!") / nw,
        "question_per100": 100 * text.count("?") / nw,
        "first_person_i_per100": 100 * len(re.findall(r"\b(I|I'm|I've|I'd|I'll|me|my)\b", text)) / nw,
        "second_person_per100": 100 * len(re.findall(r"\b(you|your|you're)\b", text, re.I)) / nw,
        "and_per100": 100 * len(re.findall(r"\band\b", text, re.I)) / nw,
        "commas_per_sentence": text.count(",") / max(len(sents), 1),
        "repeated_sentence_pct": 100 * (len(sents) - len({x.lower() for x in sents})) / max(len(sents), 1),
        "summary_closer": float(bool(re.search(r"(^|\n)\s*(Overall|In summary|In conclusion|To sum up|Ultimately)\b",
                                               text))),
        "paragraphs": len([p for p in re.split(r"\n\s*\n", text) if p.strip()]),
        "unknown_examples": sorted(set(w for w in cand if w in unknown))[:8],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", action="append", required=True)
    ap.add_argument("--show", nargs="*", default=None, help="names to show side by side (default: first 3 sets)")
    ap.add_argument("--n-show", type=int, default=6)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-md", required=True)
    a = ap.parse_args()
    from spellchecker import SpellChecker

    spell = SpellChecker()
    sets = {}
    for s in a.set:
        n, p = s.split("=", 1)
        sets[n] = (p, [json.loads(l) for l in open(p)])
    rng = np.random.default_rng(0)
    res = {"method": __doc__, "sets": {}}
    for n, (p, rows) in sets.items():
        pa = [(r["id"], per_answer(r["answer"], spell)) for r in rows]
        ids = sorted({i for i, _ in pa})
        out = {"source": p, "n_answers": len(pa), "n_prompts": len(ids)}
        for k in pa[0][1]:
            if k == "unknown_examples":
                continue
            by = {i: [m[k] for j, m in pa if j == i] for i in ids}
            mean = float(np.mean([m[k] for _, m in pa]))
            bs = [np.mean([x for i in rng.choice(ids, len(ids)) for x in by[i]]) for _ in range(2000)]
            out[k] = {"mean": mean, "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}
        out["share_answers_with_headers"] = float(np.mean([m["headers"] > 0 for _, m in pa]))
        out["share_answers_with_bullets"] = float(np.mean([m["bullets"] > 0 for _, m in pa]))
        out["share_answers_with_non_ascii"] = float(np.mean([m["non_ascii_per1000"] > 0 for _, m in pa]))
        out["share_answers_with_lowercase_start"] = float(np.mean([m["lowercase_starts_pct"] > 0 for _, m in pa]))
        from collections import Counter
        out["top_unknown_words"] = Counter(w for _, m in pa for w in m["unknown_examples"]).most_common(25)
        res["sets"][n] = out
    show = a.show or list(sets)[:3]
    by = {n: {(r["id"], r["sample"]): r for r in sets[n][1]} for n in show}
    common = sorted(set.intersection(*[{i for i, _ in b} for b in by.values()]))
    pick = sorted(random.Random(0).sample(common, a.n_show))
    md = []
    for pid in pick:
        r0 = sets[show[0]][1]
        prompt = next(r["prompt"] for r in r0 if r["id"] == pid)
        md.append(f"### {pid}\n\n**Prompt:** {prompt}\n")
        for n in show:
            r = by[n][(pid, 0)]
            md.append(f"**{n}** (sample 0; RoBERTa {r.get('ai_pct_editlens_roberta', float('nan')):.0f}% AI, "
                      f"EditLens-3B {r.get('ai_pct', float('nan')):.0f}% AI, {len(WORD.findall(r['answer']))} words)\n")
            md.append("> " + r["answer"].strip().replace("\n", "\n> ") + "\n")
    res["shown_prompts"] = pick
    json.dump(res, open(a.out_json, "w"), indent=1)
    open(a.out_md, "w").write("\n".join(md))
    for n, o in res["sets"].items():
        print(n, {k: round(v["mean"], 2) for k, v in o.items() if isinstance(v, dict)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
