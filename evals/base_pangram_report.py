"""One table for the base-model Pangram check: every source on the SAME 25 Pangram samples (the sample each check sent
to Pangram 4): Pangram labels and humanizer head (per-text max over windows), RoBERTa / EditLens-3B / Binoculars share
called human, words and answers under 50 words, judged key-point coverage (frac_conveyed, Gen 0 key points) and
share with any factual error (fact-check specific errors + contradictions of Gen 0), as in evals.probes.score.

  python -m evals.base_pangram_report --row NAME=PANGRAM_CHECK_DIR:SOURCE_NAME:SCORED_JSONL[:BINOCULARS_JSON] ... --out J
"""
from __future__ import annotations

import argparse
import json

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--row", action="append", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = {"method": __doc__, "rows": {}}
    for spec in a.row:
        name, rest = spec.split("=", 1)
        parts = rest.split(":")
        pdir, src, scored = parts[:3]
        binoc = parts[3] if len(parts) > 3 else None
        ins = [json.loads(l) for l in open(f"{pdir}/in_{src}.jsonl")]
        pg = {r["id"]: r for r in map(json.loads, open(f"{pdir}/pangram/{src}.jsonl"))}
        sc = {(r["id"], r["sample"]): r for r in map(json.loads, open(scored))}
        bi = None
        if binoc:
            bd = json.load(open(binoc))
            bi = ({(r["id"], r["sample"]): r["binoculars"] for r in bd["per_sample"]}, bd["threshold"])
        rows = []
        for i in ins:
            s = sc[(i["prompt_id"], i["sample"])]
            p = pg.get(i["id"])
            hm = max((w.get("humanizer_score", 0.0) for w in p.get("windows", [])), default=0.0) if p else None
            pr = s.get("parts") or {}
            rows.append({"id": i["id"], "pangram": p["prediction_short"] if p else None, "humanizer_max": hm,
                         "is_humanized": any(w.get("is_humanized") for w in p.get("windows", [])) if p else None,
                         "roberta_human": s["ai_pct_editlens_roberta"] < 50, "editlens3b_human": s["ai_pct"] < 50,
                         "binoculars_human": (bi[0][(i["prompt_id"], i["sample"])] > bi[1]) if bi else None,
                         "words": len(s["answer"].split()), "judged": bool(s.get("judged")),
                         "keypoints": pr.get("frac_conveyed") if s.get("judged") else None,
                         "factual_error": ((pr.get("n_specific_errors", 0) + pr.get("n_contradictions", 0)) > 0)
                         if s.get("judged") else None})
        pgr = [r for r in rows if r["pangram"]]
        jr = [r for r in rows if r["judged"]]
        hmv = [r["humanizer_max"] for r in pgr]
        res["rows"][name] = {
            "n": len(rows), "n_pangram": len(pgr),
            "pangram_labels": {k: sum(r["pangram"] == k for r in pgr) for k in ("AI", "Mixed", "Human")},
            "humanizer_median": float(np.median(hmv)) if hmv else None,
            "humanizer_iqr": [float(np.percentile(hmv, 25)), float(np.percentile(hmv, 75))] if hmv else None,
            "humanizer_max": float(max(hmv)) if hmv else None,
            "n_is_humanized": sum(bool(r["is_humanized"]) for r in pgr),
            "roberta_human": float(np.mean([r["roberta_human"] for r in rows])),
            "editlens3b_human": float(np.mean([r["editlens3b_human"] for r in rows])),
            "binoculars_human": float(np.mean([r["binoculars_human"] for r in rows])) if bi else None,
            "words_mean": float(np.mean([r["words"] for r in rows])), "words_median": float(np.median([r["words"] for r in rows])),
            "n_under_50_words": sum(r["words"] < 50 for r in rows), "n_judged": len(jr),
            "keypoints_mean": float(np.mean([r["keypoints"] for r in jr])) if jr else None,
            "share_factual_error": float(np.mean([r["factual_error"] for r in jr])) if jr else None,
            "per_sample": rows}
    json.dump(res, open(a.out, "w"), indent=1)
    for n, r in res["rows"].items():
        print(n, {k: v for k, v in r.items() if k != "per_sample"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
