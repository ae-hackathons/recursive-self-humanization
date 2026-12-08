"""Length-matched detector scores, and how % AI varies with natural length in Gen 0's own resamples.

(a) For every sample of a cell, pair it with the Gen 0 reference answer for the same prompt; truncate
    the longer of the two to the shorter one's word count at a sentence boundary (whole sentences
    while they fit; the first sentence alone if even that is longer); score both truncated texts on
    EditLens-RoBERTa and EditLens-3B. Reported next to the full-length scores.
(b) In the G0 resamples (chat model, 8 per prompt), within each prompt: Spearman rank correlation of
    word count vs % AI, the pooled within-prompt slope (% AI per +10% words, after removing each
    prompt's mean), and the spread of % AI explained by length vs left over.

  python -m evals.probes.length_matched --dir DIR --cells WRITER [--g0 scored_G0.jsonl]
writes DIR/length_matched.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from rsh.reward import sentences

ROB, L3B = "ai_pct_editlens_roberta", "ai_pct"


def truncate_to(text: str, n: int) -> str:
    sents, out, k = sentences(text), [], 0
    for s in sents:
        w = len(s.split())
        if k + w > n and out:
            break
        out.append(s)
        k += w
    return " ".join(out)


def block(x) -> dict:
    x = np.asarray(x, dtype=float)
    return {"median": float(np.median(x)), "mean": float(np.mean(x)),
            **{f"p{q}": float(np.percentile(x, q)) for q in (10, 25, 75, 90)},
            "share_lt_50": float(np.mean(x < 50)), "share_lt_20": float(np.mean(x < 20)), "n": int(len(x))}


def spearman(a, b) -> float:
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    if np.std(ra) == 0 or np.std(rb) == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def length_sensitivity(rows: list[dict]) -> dict:
    by: dict[str, list] = {}
    for r in rows:
        by.setdefault(r["id"], []).append(r)
    out = {}
    for key, name in ((ROB, "roberta"), (L3B, "editlens3b")):
        rhos, dx, dy, sd = [], [], [], []
        for v in by.values():
            if len(v) < 3:
                continue
            w = np.array([r["n_words"] for r in v], float)
            y = np.array([r[key] for r in v], float)
            rho = spearman(w, y)
            if rho == rho:
                rhos.append(rho)
            dx += list(np.log(w / w.mean()))
            dy += list(y - y.mean())
            sd.append(float(np.std(y)))
        dx, dy = np.array(dx), np.array(dy)
        slope = float(np.sum(dx * dy) / np.sum(dx * dx)) if np.sum(dx * dx) > 0 else float("nan")
        resid = dy - slope * dx
        out[name] = {
            "n_prompts": len(by), "within_prompt_spearman_median": float(np.median(rhos)) if rhos else None,
            "within_prompt_spearman_mean": float(np.mean(rhos)) if rhos else None,
            "slope_pct_ai_per_10pct_more_words": slope * np.log(1.1),
            "within_prompt_sd_pct_ai_median": float(np.median(sd)),
            "share_within_prompt_variance_explained_by_length": float(1 - np.var(resid) / np.var(dy))
            if np.var(dy) > 0 else None,
            "within_prompt_length_ratio_p10_p90": [float(np.exp(np.percentile(dx, 10))),
                                                   float(np.exp(np.percentile(dx, 90)))],
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--cells", nargs="+", required=True)
    ap.add_argument("--g0", default=None, help="scored G0 resamples (default DIR/scored_G0.jsonl)")
    ap.add_argument("--ref", default=None, help="scored Gen 0 references (default DIR/scored_gen0_reference.jsonl)")
    a = ap.parse_args()
    d = Path(a.dir)
    load = lambda p: [json.loads(l) for l in open(p)]
    refs = {r["id"]: r for r in load(a.ref or d / "scored_gen0_reference.jsonl")}
    from rsh.detector import make_detector

    dets = {ROB: make_detector("editlens_roberta", device="cuda"), L3B: make_detector("editlens", device="cuda")}
    res = {"method": __doc__.split("\n\n")[1], "cells": {}}
    for cell in a.cells:
        rows = [r for r in load(d / f"scored_{cell}.jsonl") if r["id"] in refs]
        a_t, g_t, n_t = [], [], []
        for r in rows:
            g = refs[r["id"]]["answer"]
            n = min(len(r["answer"].split()), len(g.split()))
            a_t.append(truncate_to(r["answer"], n))
            g_t.append(truncate_to(g, n))
            n_t.append(n)
        sc = {k: (det.score(a_t), det.score(g_t)) for k, det in dets.items()}
        out = {"n": len(rows), "matched_words_mean": float(np.mean(n_t)),
               "truncated_words_mean": {"cell": float(np.mean([len(t.split()) for t in a_t])),
                                        "gen0": float(np.mean([len(t.split()) for t in g_t]))}}
        for k, name in ((ROB, "roberta"), (L3B, "editlens3b")):
            cell_lm, g0_lm = 100 * np.array(sc[k][0]), 100 * np.array(sc[k][1])
            out[name] = {"full_length": block([r[k] for r in rows]),
                         "length_matched": block(cell_lm),
                         "gen0_full_length": block([refs[r["id"]][k] for r in rows]),
                         "gen0_length_matched": block(g0_lm)}
        res["cells"][cell] = out
        with open(d / f"length_matched_{cell}.jsonl", "w") as f:   # per-row scores (histograms)
            for i, r in enumerate(rows):
                f.write(json.dumps({"id": r["id"], "sample": r.get("sample", 0), "n_words": r["n_words"],
                                    "matched_words": n_t[i],
                                    "roberta_full": r[ROB], "editlens3b_full": r[L3B],
                                    "roberta_lm": 100 * sc[ROB][0][i], "editlens3b_lm": 100 * sc[L3B][0][i],
                                    "gen0_roberta_lm": 100 * sc[ROB][1][i], "gen0_editlens3b_lm": 100 * sc[L3B][1][i]}) + "\n")
        print(cell, json.dumps({k: out[k] for k in ("roberta", "editlens3b")}))
    g0p = Path(a.g0) if a.g0 else d / "scored_G0.jsonl"
    if g0p.exists():
        res["g0_length_sensitivity"] = length_sensitivity(load(g0p))
        print("G0 length sensitivity", json.dumps(res["g0_length_sensitivity"]))
    (d / "length_matched.json").write_text(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
