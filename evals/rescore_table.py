"""One comparison table of every result that goes in the write-up, in the Dec 8 evening format.

Per row (a scored cell: one sample set on the 60 eval prompts):
  % AI on RoBERTa and EditLens-3B, full length and length-matched to the family's Gen 0 reference
  (median, mean, share < 50%, share < 20%); gate pass rate under the family's relative gates, with
  the hard 90-115% length gate and with the loose -30%/+30% band; per-prompt yield on RoBERTa
  (>= 1 sample < 50% AI passing every gate, loose band) and on both detectors; source file.

  python -m evals.rescore_table --spec spec.json --out DIR
spec: [{"name", "family", "scored", "thresholds", "length_matched": "<length_matched.json>", "lm_cell"}]
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from rsh.gates import LENGTH_BAND_LOOSE, load_thresholds, passes

ROB, L3B = "ai_pct_editlens_roberta", "ai_pct"


def dist(x) -> dict:
    x = np.asarray(x, float)
    return {"median": float(np.median(x)), "mean": float(np.mean(x)), "lt50": float(np.mean(x < 50)),
            "lt20": float(np.mean(x < 20))}


def row_for(spec: dict) -> dict:
    rows = [json.loads(l) for l in open(spec["scored"])]
    thr = load_thresholds(spec["thresholds"])
    for r in rows:
        r.setdefault("target_words", r.get("target_words") or 0)
    ids = sorted({r["id"] for r in rows})
    ok_l = [r for r in rows if passes(r, thr, LENGTH_BAND_LOOSE)]
    yr = {r["id"] for r in ok_l if r[ROB] < 50}
    yb = {r["id"] for r in ok_l if r[ROB] < 50 and r[L3B] < 50}
    out = {"name": spec["name"], "family": spec["family"], "n": len(rows), "n_prompts": len(ids),
           "samples_per_prompt": len(rows) / max(len(ids), 1),
           "n_unjudged": sum(not r["judged"] for r in rows),
           "roberta_full": dist([r[ROB] for r in rows]), "editlens3b_full": dist([r[L3B] for r in rows]),
           "pass_strict_length": float(np.mean([passes(r, thr) for r in rows])),
           "pass_loose_length": len(ok_l) / len(rows),
           "yield_roberta_prompts_loose": len(yr) / len(ids), "yield_both_prompts_loose": len(yb) / len(ids),
           "words_mean": float(np.mean([r["n_words"] for r in rows])),
           "source": spec["scored"]}
    lm = spec.get("length_matched")
    if lm and Path(lm).exists():
        c = json.load(open(lm))["cells"].get(spec.get("lm_cell", spec["name"]))
        if c:
            out["roberta_length_matched"] = {k: c["roberta"]["length_matched"][k] for k in ("median", "mean", "share_lt_50")} \
                | ({"lt20": c["roberta"]["length_matched"]["share_lt_20"]} if "share_lt_20" in c["roberta"]["length_matched"] else {})
            out["editlens3b_length_matched"] = {k: c["editlens3b"]["length_matched"][k] for k in ("median", "mean", "share_lt_50")} \
                | ({"lt20": c["editlens3b"]["length_matched"]["share_lt_20"]} if "share_lt_20" in c["editlens3b"]["length_matched"] else {})
            out["length_matched_source"] = lm
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    specs = json.load(open(a.spec))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    table = []
    for s in specs:
        if not Path(s["scored"]).exists():
            print("missing", s["scored"])
            continue
        table.append(row_for(s))
    (out / "comparison_table.json").write_text(json.dumps(table, indent=2))
    pct = lambda v: "" if v is None else f"{100 * v:.1f}"
    num = lambda v: "" if v is None else f"{v:.1f}"
    cols = ["name", "family", "n", "RoBERTa median", "RoBERTa <50%", "RoBERTa <50% (LM)", "RoBERTa median (LM)",
            "3B median", "3B <50%", "3B <50% (LM)", "pass (90-115%)", "pass (±30%)", "yield RoBERTa/prompt",
            "yield both/prompt", "words", "source"]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    with open(out / "comparison_table.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for t in table:
            rl, ll = t.get("roberta_length_matched", {}), t.get("editlens3b_length_matched", {})
            vals = [t["name"], t["family"], t["n"], num(t["roberta_full"]["median"]), pct(t["roberta_full"]["lt50"]),
                    pct(rl.get("share_lt_50")), num(rl.get("median")), num(t["editlens3b_full"]["median"]),
                    pct(t["editlens3b_full"]["lt50"]), pct(ll.get("share_lt_50")), pct(t["pass_strict_length"]),
                    pct(t["pass_loose_length"]), pct(t["yield_roberta_prompts_loose"]), pct(t["yield_both_prompts_loose"]),
                    num(t["words_mean"]), t["source"]]
            w.writerow(vals)
            lines.append("| " + " | ".join(str(v) for v in vals) + " |")
    (out / "comparison_table.md").write_text(
        "# Comparison table (all results, Dec 8 evening format)\n\n% AI; LM = length-matched to the family's Gen 0 "
        "reference; pass and yield under the family's relative gates; yield = share of prompts with >= 1 sample < 50% AI "
        "(RoBERTa, or both detectors) passing every gate with the ±30% length band.\n\n" + "\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
