"""Build the technical-explanation prompt set from data/topics.tsv.

Each question is wrapped in one of a few instruction templates (seeded choice) that
ask for 150-300 words of prose with no headings, lists, code or equations, so answers
stay inside Pangram's scope (explanatory prose, not code/maths/manuals).

Splits are stratified by domain: domains are shuffled, questions are interleaved
round-robin across domains, then the first 100 go to the fixed Pangram held-out set,
the next 60 to eval, and the rest to train.

  python data/build_prompts.py      # writes data/prompts/*.jsonl + manifest.json
"""

from __future__ import annotations

import csv
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

SEED = 2026
N_PANGRAM_HELDOUT = 100
N_EVAL = 60
MIN_WORDS, MAX_WORDS = 150, 300

TEMPLATES = [
    "{q} Explain it in {lo} to {hi} words for a curious reader without a technical background. "
    "Write in plain prose paragraphs, without headings, bullet points, code or equations.",
    "Please explain: {q} Aim for {lo}-{hi} words of clear prose (no lists, headings, code or formulas).",
    'A friend asks you: "{q}" Write them an explanation of {lo} to {hi} words in ordinary paragraphs, '
    "with no headings, bullet points, code or equations.",
    "{q} I'd like a short explanatory answer, between {lo} and {hi} words, written as flowing prose "
    "rather than a list. Please avoid code and equations.",
]

HERE = Path(__file__).resolve().parent


def main() -> None:
    topics_path = HERE / "topics.tsv"
    with open(topics_path, newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    questions = [r["question"].strip() for r in rows]
    dupes = {q for q in questions if questions.count(q) > 1}
    assert not dupes, f"duplicate questions: {dupes}"

    rng = random.Random(SEED)
    by_domain: dict[str, list[dict]] = defaultdict(list)
    for i, r in enumerate(rows):
        t = rng.randrange(len(TEMPLATES))
        by_domain[r["domain"]].append({
            "id": f"p{i:04d}",
            "domain": r["domain"],
            "question": r["question"].strip(),
            "template": t,
            "prompt": TEMPLATES[t].format(q=r["question"].strip(), lo=MIN_WORDS, hi=MAX_WORDS),
            "min_words": MIN_WORDS,
            "max_words": MAX_WORDS,
        })
    domains = sorted(by_domain)
    rng.shuffle(domains)
    for d in domains:
        rng.shuffle(by_domain[d])

    interleaved = []
    while any(by_domain[d] for d in domains):
        for d in domains:
            if by_domain[d]:
                interleaved.append(by_domain[d].pop())

    splits = {
        "pangram_heldout": interleaved[:N_PANGRAM_HELDOUT],
        "eval": interleaved[N_PANGRAM_HELDOUT : N_PANGRAM_HELDOUT + N_EVAL],
        "train": interleaved[N_PANGRAM_HELDOUT + N_EVAL :],
    }
    out = HERE / "prompts"
    out.mkdir(exist_ok=True)
    manifest = {
        "seed": SEED,
        "topics_sha256": hashlib.sha256(topics_path.read_bytes()).hexdigest(),
        "n_total": len(interleaved),
        "splits": {},
    }
    for name, items in splits.items():
        items = sorted(items, key=lambda x: x["id"])
        with open(out / f"{name}.jsonl", "w") as f:
            for it in items:
                f.write(json.dumps(it) + "\n")
        per_domain: dict[str, int] = defaultdict(int)
        for it in items:
            per_domain[it["domain"]] += 1
        manifest["splits"][name] = {"n": len(items), "per_domain": dict(sorted(per_domain.items()))}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({k: v["n"] for k, v in manifest["splits"].items()}), "total", manifest["n_total"])


if __name__ == "__main__":
    main()
