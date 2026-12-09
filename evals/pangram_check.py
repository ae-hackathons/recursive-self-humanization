"""Pangram 4 held-out check next to RoBERTa and EditLens-3B on the SAME samples (eval only, cached).

prep: 25 eval prompts (held out from all training; seeded), one sample per prompt (seeded sample index, the
      same for every source), from each source's scored file -> DIR/in_<name>.jsonl (id = <prompt>_s<sample>)
join: after evals/pangram_eval.py wrote DIR/pangram/<name>.jsonl -> DIR/check.json and DIR/check.md

  python -m evals.pangram_check prep --sources name=scored.jsonl ... --out DIR [--n 25 --seed 0]
  python -m evals.pangram_check join --out DIR
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np

ROB, L3B = "ai_pct_editlens_roberta", "ai_pct"


def prep(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    src = {}
    for spec in a.sources:
        name, p = spec.split("=", 1)
        src[name] = (p, [json.loads(l) for l in open(p)])
    common = sorted(set.intersection(*[{r["id"] for r in rows} for _, rows in src.values()]))
    rng = random.Random(a.seed)
    ids = sorted(rng.sample(common, a.n))
    pick = {i: rng.randrange(8) for i in ids}
    manifest = {"n": a.n, "seed": a.seed, "prompt_ids": ids, "sample_index": pick, "sources": {}}
    for name, (p, rows) in src.items():
        by = {(r["id"], r["sample"]): r for r in rows}
        sel = []
        for i in ids:
            r = by.get((i, pick[i])) or sorted([x for x in rows if x["id"] == i], key=lambda x: x["sample"])[0]
            sel.append({"id": f"{i}_s{r['sample']}", "prompt_id": i, "sample": r["sample"], "answer": r["answer"],
                        ROB: r[ROB], L3B: r[L3B], "n_words": r.get("n_words")})
        with open(out / f"in_{name}.jsonl", "w") as f:
            for x in sel:
                f.write(json.dumps(x) + "\n")
        manifest["sources"][name] = p
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest["sources"], indent=1))


def join(a):
    out = Path(a.out)
    man = json.loads((out / "manifest.json").read_text())
    res, lines = {}, ["| source | n | Pangram AI label % | Pangram mixed % | Pangram human % | mean fraction_ai | "
                      "texts flagged humanized % | RoBERTa median | RoBERTa < 50% | 3B median | 3B < 50% |",
                      "|---|---|---|---|---|---|---|---|---|---|---|"]
    for name in man["sources"]:
        ins = {r["id"]: r for r in map(json.loads, open(out / f"in_{name}.jsonl"))}
        pg = {r["id"]: r for r in map(json.loads, open(out / "pangram" / f"{name}.jsonl"))}
        rows = [(ins[k], pg[k]) for k in ins if k in pg]
        lab = [p["prediction_short"] for _, p in rows]
        share = lambda v: 100 * float(np.mean([x == v for x in lab])) if lab else None
        rob, l3 = [i[ROB] for i, _ in rows], [i[L3B] for i, _ in rows]
        res[name] = {"n": len(rows), "pangram_labels": {v: lab.count(v) for v in sorted(set(lab))},
                     "pct_label_ai": share("AI"), "pct_label_mixed": share("Mixed"), "pct_label_human": share("Human"),
                     "mean_fraction_ai": float(np.mean([p["fraction_ai"] for _, p in rows])),
                     "pct_is_humanized": 100 * float(np.mean([any(w.get("is_humanized") for w in p.get("windows", []))
                                                              for _, p in rows])),
                     "roberta_median": float(np.median(rob)), "roberta_lt50": 100 * float(np.mean(np.array(rob) < 50)),
                     "editlens3b_median": float(np.median(l3)), "editlens3b_lt50": 100 * float(np.mean(np.array(l3) < 50)),
                     "per_sample": [{"id": i["id"], "pangram": p["prediction_short"], "fraction_ai": p["fraction_ai"],
                                     "roberta": i[ROB], "editlens3b": i[L3B]} for i, p in rows]}
        r = res[name]
        f = lambda x: "-" if x is None else f"{x:.0f}"
        lines.append(f"| {name} | {r['n']} | {f(r['pct_label_ai'])} | {f(r['pct_label_mixed'])} | {f(r['pct_label_human'])} | "
                     f"{r['mean_fraction_ai']:.2f} | {f(r['pct_is_humanized'])} | {r['roberta_median']:.1f} | {r['roberta_lt50']:.0f}% | "
                     f"{r['editlens3b_median']:.1f} | {r['editlens3b_lt50']:.0f}% |")
    summ = json.loads((out / "pangram" / "summary.json").read_text())
    res["_pangram_run"] = {k: summ.get(k) for k in ("model", "new_calls", "run_spend_usd", "stopped", "cap_usd")}
    (out / "check.json").write_text(json.dumps(res, indent=1))
    md = "\n".join(lines) + f"\n\nPangram labels: prediction_short. Run: {json.dumps(res['_pangram_run'])}\n"
    (out / "check.md").write_text(md)
    print(md)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prep", "join"])
    ap.add_argument("--sources", nargs="*", default=[])
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=25)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    (prep if a.cmd == "prep" else join)(a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
