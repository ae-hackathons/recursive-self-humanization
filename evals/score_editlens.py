"""Add EditLens scores to an answers JSONL and summarise the distribution.

  python evals/score_editlens.py --in answers.jsonl --out scored.jsonl --summary summary.json

Adds `editlens_ai` (0 = human) and `human_score` (= 1 - editlens_ai) per row.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rsh.detector import EditLensDetector  # noqa: E402
from rsh.reward import h_log, word_windows  # noqa: E402


def dist(x) -> dict:
    x = np.asarray(x, dtype=float)
    hist, _ = np.histogram(x, bins=10, range=(0.0, 1.0))
    return {
        "n": int(len(x)), "mean": float(x.mean()), "std": float(x.std()),
        "min": float(x.min()), "p10": float(np.percentile(x, 10)), "p25": float(np.percentile(x, 25)),
        "median": float(np.median(x)), "p75": float(np.percentile(x, 75)),
        "p90": float(np.percentile(x, 90)), "max": float(x.max()),
        "hist_bins_0_to_1": hist.tolist(),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--summary", required=True)
    ap.add_argument("--text-field", default="answer")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--window", type=int, default=0,
                    help="also add editlens_ai_win: 1 - geometric-mean human score over word windows")
    args = ap.parse_args()

    rows = [json.loads(line) for line in open(args.inp)]
    det = EditLensDetector(batch_size=args.batch_size)
    t0 = time.perf_counter()
    preds = det.predict([r[args.text_field] for r in rows])
    dt = time.perf_counter() - t0
    for r, p in zip(rows, preds):
        r["editlens_ai"] = p.score
        r["editlens_bucket"] = p.bucket
        r["human_score"] = 1.0 - p.score
    if args.window:
        wins = [word_windows(r[args.text_field], args.window) for r in rows]
        flat = det.score([w for ws in wins for w in ws])
        i = 0
        for r, ws in zip(rows, wins):
            hl = float(np.mean([h_log(1.0 - a) for a in flat[i : i + len(ws)]]))
            r["editlens_ai_win"] = 1.0 - 10.0 ** (6.0 * hl - 6.0)
            r["h_log_win"] = hl
            i += len(ws)
    with open(args.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    hs = [r["human_score"] for r in rows]
    by_split, by_domain = defaultdict(list), defaultdict(list)
    for r in rows:
        by_split[r.get("split", "all")].append(r["human_score"])
        by_domain[r.get("domain", "all")].append(r["human_score"])
    buckets = np.bincount([r["editlens_bucket"] for r in rows], minlength=det.n_buckets)
    nw = np.array([r.get("n_words", len(r[args.text_field].split())) for r in rows])
    ai = 100 * np.array([r["editlens_ai"] for r in rows])
    summary = {
        "n": len(rows),
        "editlens_ai_pct": {"median": float(np.median(ai)), "mean": float(ai.mean()),
                            "frac_below_50": float(np.mean(ai < 50))},
        **({"editlens_ai_win_pct": {"median": float(np.median([100 * r["editlens_ai_win"] for r in rows])),
                                    "mean": float(np.mean([100 * r["editlens_ai_win"] for r in rows])),
                                    "window": args.window}} if args.window else {}),
        "human_score": dist(hs),
        "frac_human_score_ge": {t: float(np.mean(np.array(hs) >= t)) for t in (0.1, 0.25, 0.5, 0.75)},
        "editlens_bucket_counts": buckets.tolist(),
        "human_score_by_split": {k: dist(v) for k, v in sorted(by_split.items())},
        "human_score_mean_by_domain": {k: float(np.mean(v)) for k, v in sorted(by_domain.items())},
        "n_words": {"mean": float(nw.mean()), "min": int(nw.min()), "max": int(nw.max()),
                    "frac_in_150_300": float(np.mean((nw >= 150) & (nw <= 300)))},
        "finish_reason_counts": {k: sum(r.get("finish_reason") == k for r in rows)
                                 for k in sorted({str(r.get("finish_reason")) for r in rows})},
        "n_with_think_tag": sum(bool(r.get("has_think_tag")) for r in rows),
        "n_invalid": sum(not r.get("valid", True) for r in rows),
        "n_regenerated": sum(r.get("attempt", 0) > 0 for r in rows),
        "regenerated": [{"id": r["id"], "attempt": r["attempt"], "seed": r["seed"]} for r in rows if r.get("attempt", 0) > 0],
        "n_with_markdown_lines": sum(r.get("markdown_lines", 0) > 0 for r in rows),
        "scoring_seconds": dt,
        "detector_base": det.base_model_id,
        "detector_base_revision": det.base_revision,
    }
    Path(args.summary).write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
