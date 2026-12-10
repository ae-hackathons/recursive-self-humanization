"""Summarise results/binoculars/own_cache/*.json: share above the calibrated threshold ("human") and median score,
95% CIs by bootstrap over prompts (2,000, seed 0); paired mean-score differences vs each arm's start.

  python -m evals.binoculars_summary --dir results/binoculars/own_cache --out J
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np

PAIRS = [("14B_grpo3_humanization_step50", "14B_L3v2_lr5e5_gen1"), ("14B_grpo3_humanization_step150", "14B_L3v2_lr5e5_gen1"),
         ("14B_grpo3_random_control_step150", "14B_L3v2_lr5e5_control"),
         ("14B_grpo2_humanization_step50", "14B_L3v2_lr5e5_gen1"), ("14B_grpo2_humanization_final", "14B_L3v2_lr5e5_gen1"),
         ("14B_L3v2_lr5e5_gen1", "14B_gen0")]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    S, res = {}, {"sets": {}, "paired_mean_diff": {}}
    for f in sorted(glob.glob(f"{a.dir}/*.json")):
        n = os.path.basename(f)[:-5]
        if n == "summary":
            continue
        d = json.load(open(f))
        t = d["threshold"]
        by = {}
        for r in d["per_sample"]:
            by.setdefault(r["id"], []).append(r["binoculars"])
        S[n] = by
        ids = sorted(by)
        fn = lambda ks: (np.mean([x > t for k in ks for x in by[k]]), np.median([x for k in ks for x in by[k]]))
        bs = np.array([fn(rng.choice(ids, len(ids))) for _ in range(2000)])
        res["sets"][n] = {"n": d["n"], "threshold": t, "share_human": float(fn(ids)[0]),
                          "share_human_ci95": [float(np.percentile(bs[:, 0], q)) for q in (2.5, 97.5)],
                          "median": float(fn(ids)[1]), "median_ci95": [float(np.percentile(bs[:, 1], q)) for q in (2.5, 97.5)]}
    for x, y in PAIRS:
        if x in S and y in S:
            ids = sorted(set(S[x]) & set(S[y]))
            m = lambda n, ks: np.mean([v for k in ks for v in S[n][k]])
            bs = [m(x, k) - m(y, k) for k in [rng.choice(ids, len(ids)) for _ in range(2000)]]
            res["paired_mean_diff"][f"{x} - {y}"] = {"diff": float(m(x, ids) - m(y, ids)),
                                                     "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
