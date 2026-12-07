"""Tiny live check of the OpenRouter structured judge: verdicts, latency, cost per call.

  python evals/judge_smoke.py --gen0 gen0_scored.jsonl --resample resample.jsonl --n 6 --out out.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rsh import perturb  # noqa: E402
from rsh.judge_api import OpenRouterJudge  # noqa: E402
from rsh.normalize import normalize  # noqa: E402
from rsh.reward import RewardConfig, key_points, sentences  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen0", required=True)
    ap.add_argument("--resample", required=True)
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--model", default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    refs = {r["id"]: r for r in map(json.loads, open(args.gen0))}
    cands = [r for r in map(json.loads, open(args.resample)) if r["id"] in refs][: args.n]
    cfg = RewardConfig()
    variants = {"clean": lambda t: t, "truncate_75_sent": lambda t: perturb.truncate_sentences(t, 0.75),
                "pad_25": lambda t: perturb.pad(t, 0.25)}
    items = []
    for c in cands:
        ref = normalize(refs[c["id"]]["answer"])
        for v, fn in variants.items():
            ans = normalize(fn(c["answer"]))
            items.append((c["id"], v, c["prompt"], key_points(sentences(ref), cfg), sentences(ans), ref, ans))
    judge = OpenRouterJudge(**({"model": args.model} if args.model else {}))
    t0 = time.perf_counter()
    verdicts = judge([i[2] for i in items], [i[3] for i in items], [i[4] for i in items],
                     [i[5] for i in items], [i[6] for i in items])
    dt = time.perf_counter() - t0
    rows = []
    for it, v in zip(items, verdicts):
        rows.append({"id": it[0], "variant": it[1], "judged": v.judged, "n_keys": v.n_keys, "n_sents": v.n_sents,
                     "missing": sorted(v.missing), "factual": sorted(v.factual), "filler": sorted(v.filler),
                     "ending_complete": v.ending_complete, "cost": v.cost, "cached": v.cached, "error": v.error})
    out = {"model": judge.model, "seconds": dt, "stats": judge.stats, "n_items": len(items),
           "cost_per_1000_calls": 1000 * judge.stats["cost"] / max(judge.stats["calls"], 1), "rows": rows}
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=2))
    for r in rows:
        print(r["id"], f"{r['variant']:17s}", "judged" if r["judged"] else f"FAILED {r['error']}",
              f"missing {len(r['missing'])}/{r['n_keys']} factual {r['factual']} filler {r['filler']} "
              f"ending {r['ending_complete']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
