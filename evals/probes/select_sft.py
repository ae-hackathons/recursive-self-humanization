"""Stage 2 data: for each prompt keep the best passing sample of a scored probe variant.

best = highest reward (h_log × quality × surface) among samples that pass every gate
(evals.probes.score.passes). Prompts without a passing sample are left out.

  python -m evals.probes.select_sft --scored DIR/scored_P2.jsonl --out DIR/sft_data.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from evals.probes.score import passes


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scored", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--thresholds", default=None,
                    help="relative gates (rsh.gates); then pass = every relative gate AND --key < 50, "
                         "best = lowest --key")
    ap.add_argument("--key", default="ai_pct_editlens_roberta")
    ap.add_argument("--loose-length", action="store_true",
                    help="length gate = words within -30%/+30% of Gen 0 (rsh.gates.LENGTH_BAND_LOOSE)")
    ap.add_argument("--both", action="store_true",
                    help="also require < 50% AI on EditLens-3B (ai_pct); best = lowest max(RoBERTa, 3B)")
    args = ap.parse_args()
    rows = [json.loads(l) for l in open(args.scored)]
    best: dict[str, dict] = {}
    n_prompts = len({r["id"] for r in rows})
    if args.thresholds:
        from rsh.gates import LENGTH_BAND_LOOSE, load_thresholds, passes as _rp

        thr = load_thresholds(args.thresholds)
        rel_passes = lambda r, t: _rp(r, t, LENGTH_BAND_LOOSE if args.loose_length else None)
        score = (lambda r: max(r[args.key], r["ai_pct"])) if args.both else (lambda r: r[args.key])
        for r in rows:
            if not (rel_passes(r, thr) and r[args.key] < 50 and (not args.both or r["ai_pct"] < 50)):
                continue
            if r["id"] not in best or score(r) < score(best[r["id"]]):
                best[r["id"]] = r
    else:
        for r in rows:
            if passes(r) and (r["id"] not in best or r["reward"] > best[r["id"]]["reward"]):
                best[r["id"]] = r
    with open(args.out, "w") as f:
        for r in sorted(best.values(), key=lambda r: r["id"]):
            f.write(json.dumps({"id": r["id"], "prompt": r["prompt"], "completion": r["answer"],
                                "ai_pct": r["ai_pct"], "ai_pct_roberta": r.get("ai_pct_editlens_roberta"), "reward": r["reward"], "variant": r["variant"],
                                "sample": r["sample"]}) + "\n")
    ai = np.array([r["ai_pct"] for r in best.values()]) if best else np.array([np.nan])
    summ = {"scored": args.scored, "n_prompts": n_prompts, "n_kept": len(best),
            "frac_prompts_kept": len(best) / max(n_prompts, 1),
            "kept_ai_pct_median": float(np.median(ai)), "kept_ai_pct_mean": float(np.mean(ai)),
            "n_kept_below_50": int(np.sum(ai < 50)), "frac_kept_below_50": float(np.mean(ai < 50)),
            "thresholds": args.thresholds, "key": args.key, "both": args.both, "loose_length": args.loose_length,
            "kept_roberta_ai_pct_median": float(np.median([r.get("ai_pct_editlens_roberta", np.nan)
                                                           for r in best.values()])) if best else None}
    Path(args.out).with_suffix(".summary.json").write_text(json.dumps(summ, indent=2))
    print(json.dumps(summ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
