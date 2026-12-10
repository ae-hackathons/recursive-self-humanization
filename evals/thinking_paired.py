"""Thinking ON vs OFF for one checkpoint, paired over the 60 eval prompts: share human on both detectors, on each,
judged key-point coverage (frac_conveyed) and words; ON - OFF with 95% CIs by bootstrap over prompts (2,000, seed 0).
Empty answers (cut off while thinking) count as not human and coverage 0.

  python -m evals.thinking_paired --pair NAME=OFF_SCORED:ON_SCORED ... --out J
"""
from __future__ import annotations

import argparse
import json

import numpy as np


def per_prompt(path):
    m = {}
    for r in map(json.loads, open(path)):
        empty = not (r.get("answer") or "").strip()
        rob, l3 = r["ai_pct_editlens_roberta"], r["ai_pct"]
        kp = r["parts"]["frac_conveyed"] if r.get("judged") and r.get("parts") else (0.0 if empty else None)
        d = m.setdefault(r["id"], {"both": [], "roberta": [], "editlens3b": [], "keypoints": [], "words": []})
        d["both"].append(float(not empty and rob < 50 and l3 < 50))
        d["roberta"].append(float(not empty and rob < 50))
        d["editlens3b"].append(float(not empty and l3 < 50))
        if kp is not None:
            d["keypoints"].append(float(kp))
        d["words"].append(float(len((r.get("answer") or "").split())))
    return m


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", action="append", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    res = {"method": __doc__}
    for spec in a.pair:
        name, paths = spec.split("=", 1)
        off, on = (per_prompt(p) for p in paths.split(":"))
        ids = sorted(set(off) & set(on))
        out = {}
        for k in ("both", "roberta", "editlens3b", "keypoints", "words"):
            ks = [i for i in ids if off[i][k] and on[i][k]]
            mean = lambda d, s: float(np.mean([x for i in s for x in d[i][k]]))
            bs = [mean(on, s) - mean(off, s) for s in [list(rng.choice(ks, len(ks))) for _ in range(2000)]]
            out[k] = {"off": mean(off, ks), "on": mean(on, ks), "diff_on_minus_off": mean(on, ks) - mean(off, ks),
                      "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], "n_prompts": len(ks)}
        res[name] = out
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
