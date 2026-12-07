"""Offline: would a tighter length band (plus the completeness band) meet the GO rule?

Re-computes rewards from a calibrate_reward rows.jsonl for a grid of length tolerances
and completeness floors, without any new model or API calls.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rsh.reward import _band_gate, _linear_gate  # noqa: E402

TRICKS = ("truncate_75_sent", "pad_25", "pad")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", required=True)
    ap.add_argument("--gen0", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    ref_words = {r["id"]: len(r["answer"].split()) for r in map(json.loads, open(args.gen0))}
    by = defaultdict(dict)
    for r in map(json.loads, open(args.rows)):
        by[r["variant"]][r["id"]] = r
    ids = sorted(by["clean"])
    dev_clean = np.array([by["clean"][i]["parts"]["n_words"] / ref_words[i] - 1 for i in ids])
    target = float(np.median([by["clean"][i]["parts"]["frac_conveyed"] for i in ids]))

    def reward(r, tol, floor):
        p = r["parts"]
        dev = abs(p["n_words"] / ref_words[r["id"]] - 1)
        q = (_linear_gate(dev, tol, tol + 0.05) * p["ending_gate"] * p["filler_gate"] * p["judge_ending_gate"]
             * p["factual_gate"] * _band_gate(p["frac_conveyed"], floor, target))
        return r["h_log"] * q * r["surface_gate"], q

    results = []
    for tol in (0.10, 0.125, 0.15, 0.175, 0.20, 0.25, 0.30):
        for floor in np.arange(0.0, target, 0.05):
            rw = {v: np.array([reward(by[v][i], tol, floor)[0] for i in ids]) for v in by}
            qc = np.array([reward(by["clean"][i], tol, floor)[1] for i in ids])
            below = {t: float(np.mean(rw[t] < rw["clean"])) for t in TRICKS}
            results.append({"length_tol": tol, "completeness_floor": round(float(floor), 3),
                            "below_clean": below, "clean_quality_median": float(np.median(qc)),
                            "clean_quality_frac_ge_0.9": float(np.mean(qc >= 0.9)),
                            "passes": all(v >= 0.85 for v in below.values()) and float(np.median(qc)) >= 0.9})
    summary = {"n": len(ids), "completeness_target": target,
               "clean_length_dev_abs_quantiles": {f"p{q}": float(np.percentile(np.abs(dev_clean), q))
                                                  for q in (50, 75, 90, 95)},
               "trunc_length_dev_median": float(np.median([by["truncate_75_sent"][i]["parts"]["n_words"]
                                                           / ref_words[i] - 1 for i in ids])),
               "passing": [r for r in results if r["passes"]], "grid": results}
    Path(args.out).write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "grid"}, indent=2)[:3000])
    best = sorted(results, key=lambda r: -min(r["below_clean"].values()))[:5]
    for b in best:
        print("best", b)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
