"""Extra probe metrics: copy rate and per-prompt yield on one or both detectors.

  copy rate       share of an output's word 4-grams that also occur in the Gen 0 answer for that prompt
  yield (sample)  share of samples < 50% AI on RoBERTa AND passing every relative gate
  yield (prompt)  share of prompts with >= 1 such sample
  ..._both        the same, also requiring < 50% AI on EditLens-3B

  python -m evals.probes.yield_extras --scored DIR/scored_WRITER.jsonl --gen0 gen0_scored.jsonl \
      --thresholds thresholds_4B.json --out DIR/extras_WRITER.json
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

from rsh.gates import LENGTH_BAND_LOOSE, load_thresholds, passes as _passes

ROB, L3B = "ai_pct_editlens_roberta", "ai_pct"


def grams(t: str, n: int = 4) -> list[tuple]:
    w = re.findall(r"[a-z0-9]+", t.lower())
    return [tuple(w[i:i + n]) for i in range(len(w) - n + 1)]


def copy_rate(answer: str, ref: str) -> float:
    g, rg = grams(answer), set(grams(ref))
    return float(np.mean([x in rg for x in g])) if g else 0.0


def extras(rows: list[dict], refs: dict, thr: dict, length_band=None) -> dict:
    passes = lambda r, t: _passes(r, t, length_band)
    ids = sorted({r["id"] for r in rows})
    ok = [r for r in rows if passes(r, thr) and r[ROB] < 50]
    both = [r for r in ok if r[L3B] < 50]
    cr = np.array([copy_rate(r["answer"], refs[r["id"]]["answer"]) for r in rows])
    per = {}
    for r in rows:
        per.setdefault(r["id"], []).append(r)
    return {
        "n_samples": len(rows), "n_prompts": len(ids), "samples_per_prompt": len(rows) / max(len(ids), 1),
        "copy_rate_4gram": {"mean": float(cr.mean()), "median": float(np.median(cr))},
        "copy_rate_4gram_yielding": float(np.mean([copy_rate(r["answer"], refs[r["id"]]["answer"]) for r in ok]))
        if ok else None,
        "yield_roberta": {"samples": len(ok) / len(rows), "prompts": len({r["id"] for r in ok}) / len(ids),
                          "n_samples": len(ok), "n_prompts": len({r["id"] for r in ok})},
        "yield_both": {"samples": len(both) / len(rows), "prompts": len({r["id"] for r in both}) / len(ids),
                       "n_samples": len(both), "n_prompts": len({r["id"] for r in both})},
        "yielding_samples_editlens3b_ai_pct": {
            "median": float(np.median([r[L3B] for r in ok])) if ok else None,
            "share_lt_50": len(both) / len(ok) if ok else None,
            "values": sorted(round(r[L3B], 1) for r in ok)},
        "share_lt_50_both_detectors_any_gate": float(np.mean([(r[ROB] < 50) and (r[L3B] < 50) for r in rows])),
        "pass_rate": float(np.mean([passes(r, thr) for r in rows])),
        "per_prompt_best_both": {i: int(sum(1 for r in v if passes(r, thr) and r[ROB] < 50 and r[L3B] < 50))
                                 for i, v in per.items()},
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scored", required=True)
    ap.add_argument("--gen0", required=True)
    ap.add_argument("--thresholds", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--loose-length", action="store_true",
                    help="length gate = words within -30%/+30% of Gen 0 (rsh.gates.LENGTH_BAND_LOOSE)")
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.scored)]
    refs = {r["id"]: r for r in map(json.loads, open(a.gen0))}
    band = LENGTH_BAND_LOOSE if a.loose_length else None
    unjudged_in_band = sum(1 for r in rows if r["parts"].get("cascade_skipped") and band
                           and band[0] <= r["n_words"] / r["target_words"] <= band[1])
    e = {"scored": a.scored, "thresholds": a.thresholds, "length_band": band,
         "n_cascade_skipped_inside_band": unjudged_in_band,
         **extras(rows, refs, load_thresholds(a.thresholds), band)}
    Path(a.out).write_text(json.dumps(e, indent=2))
    print(json.dumps({k: v for k, v in e.items() if k not in ("per_prompt_best_both",)}, indent=1)[:3000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
