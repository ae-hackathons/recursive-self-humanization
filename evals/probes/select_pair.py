"""Gen 1-SFT and Control-SFT data from scored writer samples on the train prompts.

Qualifying sample: passes every relative gate (length within -30%/+30% of Gen 0) and < 50% AI on
EditLens-RoBERTa (with --both: AND < 50% AI on EditLens-3B). Several scored files (e.g. two writer runs on
the same prompts) are pooled. Per prompt:
  Gen 1-SFT    up to K qualifying samples, lowest RoBERTa % AI first
  Control-SFT  the same number of gate-passing samples (any RoBERTa score) with the HIGHEST RoBERTa
               % AI, disjoint from the Gen 1 picks. If a prompt has too few gate-passing samples left
               for a disjoint control set, K is lowered for that prompt in both sets, so the two sets
               always have the same prompts and the same count per prompt.

  python -m evals.probes.select_pair --scored S1.jsonl [S2.jsonl ...] --thresholds T.json --k 3 [--both] --out DIR
writes DIR/gen1_sft_data.jsonl, DIR/control_sft_data.jsonl, DIR/pair_summary.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from rsh.gates import LENGTH_BAND_LOOSE, load_thresholds, passes

ROB, L3B = "ai_pct_editlens_roberta", "ai_pct"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scored", nargs="+", required=True)
    ap.add_argument("--both", action="store_true", help="qualifying = < 50% AI on RoBERTa AND EditLens-3B")
    ap.add_argument("--min-coverage", type=float, default=0.0,
                    help="qualifying also needs judge key-point coverage (parts.frac_conveyed) >= this")
    ap.add_argument("--thresholds", required=True)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    thr = load_thresholds(a.thresholds)
    rows = []
    for src, p in enumerate(a.scored):
        for l in open(p):
            r = json.loads(l)
            r["src"], r["key"] = src, (src, r["id"], r["sample"])
            rows.append(r)
    by: dict[str, list] = {}
    for r in rows:
        by.setdefault(r["id"], []).append(r)
    gen1, ctrl = [], []
    for pid, v in sorted(by.items()):
        ok = [r for r in v if passes(r, thr, LENGTH_BAND_LOOSE)]
        qual = sorted([r for r in ok if r[ROB] < 50 and (not a.both or r[L3B] < 50)
                       and (r["parts"].get("frac_conveyed") or 0.0) >= a.min_coverage], key=lambda r: r[ROB])
        k = min(a.k, len(qual))
        while k > 0:
            picked = {r["key"] for r in qual[:k]}
            rest = sorted([r for r in ok if r["key"] not in picked], key=lambda r: -r[ROB])
            if len(rest) >= k:
                break
            k -= 1
        if k == 0:
            continue
        gen1 += qual[:k]
        ctrl += rest[:k]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    def dump(name, rs):
        with open(out / name, "w") as f:
            for r in rs:
                f.write(json.dumps({"id": r["id"], "prompt": r["prompt"], "completion": r["answer"], "sample": r["sample"], "src": r["src"],
                                    "ai_pct_roberta": r[ROB], "ai_pct_editlens3b": r[L3B]}) + "\n")

    dump("gen1_sft_data.jsonl", gen1)
    dump("control_sft_data.jsonl", ctrl)
    desc = lambda rs: {"n_prompts": len({r["id"] for r in rs}), "n_samples": len(rs),
                       "roberta_ai_pct_mean": float(np.mean([r[ROB] for r in rs])),
                       "roberta_ai_pct_median": float(np.median([r[ROB] for r in rs])),
                       "editlens3b_ai_pct_mean": float(np.mean([r[L3B] for r in rs])),
                       "editlens3b_ai_pct_median": float(np.median([r[L3B] for r in rs])),
                       "words_mean": float(np.mean([r["n_words"] for r in rs])),
                       "share_lt_50_editlens3b": float(np.mean([r[L3B] < 50 for r in rs]))}
    summ = {"scored": a.scored, "rule": ("both detectors < 50%" if a.both else "RoBERTa < 50%") +
                                         (f", key-point coverage >= {a.min_coverage}" if a.min_coverage else ""), "thresholds": a.thresholds, "length_band": LENGTH_BAND_LOOSE, "k": a.k,
            "n_train_prompts_scored": len(by), "gen1": desc(gen1), "control": desc(ctrl),
            "samples_per_prompt_hist": {str(n): sum(1 for p in {r["id"] for r in gen1}
                                                    if sum(r["id"] == p for r in gen1) == n) for n in range(1, a.k + 1)}}
    (out / "pair_summary.json").write_text(json.dumps(summ, indent=2))
    print(json.dumps(summ, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
