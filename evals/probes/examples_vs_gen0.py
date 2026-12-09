"""Examples of a probe cell next to the Gen 0 reference: the 2 lowest-RoBERTa samples that pass every
relative gate (different prompts) and 1 typical sample (median RoBERTa score among passing ones).

  python -m evals.probes.examples_vs_gen0 --dir RESULTS --cell WRITER [--items probe_items.jsonl]
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from rsh.gates import load_thresholds, passes

ROB = "ai_pct_editlens_roberta"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--cell", default="WRITER")
    ap.add_argument("--items", default="probe_items.jsonl", help="notes given to the writer (optional)")
    ap.add_argument("--title", default="Writer probe")
    a = ap.parse_args()
    d = Path(a.dir)
    load = lambda p: [json.loads(l) for l in open(p)]
    tf = next((d / "grid").glob("thresholds_*.json"))   # the family's own (4B or 14B)
    thr, fam = load_thresholds(tf), tf.stem.split("_")[-1]
    items = {r["id"]: r for r in load(d / a.items)} if (d / a.items).exists() else {}
    ref = {r["id"]: r for r in load(d / "scored_gen0_reference.jsonl")}
    rows = load(d / f"scored_{a.cell}.jsonl")
    ok = sorted([r for r in rows if passes(r, thr) and r[ROB] < 50], key=lambda r: r[ROB])
    picks, seen = [], set()
    for r in ok:
        if r["id"] not in seen:
            picks.append(("yield: passes every gate, RoBERTa < 50% AI", r))
            seen.add(r["id"])
        if len(picks) == 2:
            break
    med = statistics.median(r[ROB] for r in rows)
    rest = [r for r in rows if r["id"] not in seen and passes(r, thr)]
    if rest:
        picks.append((f"typical: passes every gate, RoBERTa closest to the cell median ({med:.1f}%)",
                      min(rest, key=lambda r: abs(r[ROB] - med))))
    out = [f"# {a.title}: examples next to the Gen 0 reference\n\nScores are % AI (RoBERTa = EditLens-RoBERTa, "
           f"the training detector; 3B = EditLens-3B, held out).\n"]
    for lab, r in picks:
        g, q = ref[r["id"]], items.get(r["id"], {})
        out.append(f"\n## {r['id']}: {q.get('question', r['prompt'][:100])}\n\n*{lab}*\n")
        out.append(f"\n### Gen 0 (Qwen3-{fam}): RoBERTa {g[ROB]:.1f}%, 3B {g['ai_pct']:.1f}%, "
                   f"{len(g['answer'].split())} words\n\n{g['answer']}\n")
        if q.get("notes"):
            out.append(f"\n### Notes given to the writer ({q['notes'].count(chr(10)) + 1} bullets)\n\n{q['notes']}\n")
        out.append(f"\n### {a.cell} sample {r['sample']}: RoBERTa {r[ROB]:.1f}%, 3B {r['ai_pct']:.1f}%, "
                   f"{r['n_words']} words, key points {r['parts']['frac_conveyed']:.2f}\n\n{r['answer']}\n")
    (d / f"examples_vs_gen0_{a.cell}.md").write_text("".join(out))
    print(f"{len(ok)} yielding samples; picks:", [(r["id"], round(r[ROB], 1)) for _, r in picks])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
