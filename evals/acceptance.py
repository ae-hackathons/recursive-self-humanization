"""Acceptance of a fine-tuned chat model vs its Gen 0, under the ORIGINAL and the REVISED rule (docs/acceptance_rule.md).

original (CLAUDE.md, pre-registered): pairwise win >= 45%; MMLU-Pro, GSM8K, IFEval each drop <= 2 pts;
                                      key-point recall drop <= 5% (relative)
revised (2026-12-09), capability gate only:
    MMLU-Pro, GSM8K, IFEval each within 2 pts of Gen 0 (drop <= 2)
    factual-error rate (judge fact check: share of answers with >= 1 specific or factual error) <= Gen 0's + 2 pts
    repetition loops <= 10% of answers (some sentence repeated >= 3 times in one answer)
  thoroughness cost (reported, not gated): key-point coverage (judge share of Gen 0 key points conveyed) and
  pairwise win rate vs Gen 0.

Inputs per model NAME (as written by jobs/sft_recipe.sbatch / standalone_eval / capability):
  results/standalone/NAME_<job>/  (newest)   results/capability/NAME[_full]/  (lm-eval + pairwise)
Gen 0 per family: 4B = standalone/gen0_41077 + capability/gen0_base; 14B = standalone/14B_gen0_* + capability/14B_gen0.

  python -m evals.acceptance --family 4B --names 4B_R5_gen1 4B_R5_control --out acc.json [--pick]
--pick: choose among NAMES the model passing the revised capability gate with the highest share < 50% AI on both
detectors (ties: RoBERTa share); writes "pick".
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import re

import numpy as np

R = os.path.expanduser("~/retreat-2026/results")
LM = {"MMLU-Pro": ("mmlu_pro", "exact_match,custom-extract"), "GSM8K": ("gsm8k", "exact_match,flexible-extract"),
      "IFEval": ("ifeval", "prompt_level_strict_acc,none")}
GEN0 = {"4B": ("standalone/gen0_41077", "capability/gen0_base"), "14B": ("standalone/14B_gen0_*", "capability/14B_gen0")}


def newest(pattern: str) -> str | None:
    c = [p for p in glob.glob(f"{R}/{pattern}") if os.path.isdir(p)]
    return max(c, key=os.path.getmtime) if c else None


def loops(t: str) -> bool:
    s = [x.strip() for x in re.split(r"(?<=[.!?])\s+", t) if x.strip()]
    return len(s) > 3 and max(collections.Counter(s).values()) >= 3


def lm_scores(cap: str) -> dict:
    out = {}
    for f in sorted(glob.glob(f"{cap}/lm_eval_*/*/results_*.json")):
        res = json.load(open(f))["results"]
        for k, (t, m) in LM.items():
            if t in res:
                out[k] = 100 * res[t][m]
    return out


def metrics(sd: str, cap: str | None) -> dict:
    scored = [f for f in glob.glob(f"{sd}/scored_*.jsonl") if not re.search(r"scored_(G0|gen0_reference)\.jsonl$", f)]
    rows = [json.loads(l) for l in open(scored[0])]
    v = next(iter(json.load(open(f"{sd}/summary.json"))["variants"].values()))
    rob = np.array([r["ai_pct_editlens_roberta"] for r in rows])
    l3 = np.array([r["ai_pct"] for r in rows])
    m = {"standalone": sd, "scored": scored[0], "n": len(rows),
         "share_lt50_both": float(np.mean((rob < 50) & (l3 < 50))), "share_lt50_roberta": float(np.mean(rob < 50)),
         "share_lt50_editlens3b": float(np.mean(l3 < 50)), "roberta_median": float(np.median(rob)),
         "editlens3b_median": float(np.median(l3)),
         "factual_error_rate": 100 * v["frac_any_factual_error"], "keypoint_coverage": v["keypoint_coverage_mean"],
         "loop_rate": 100 * float(np.mean([loops(r["answer"]) for r in rows])),
         "finish_length_rate": 100 * float(np.mean([r.get("finish_reason") == "length" for r in rows])),
         "words_mean": float(np.mean([r["n_words"] for r in rows]))}
    lp = f"{sd}/extras_loose.json"
    if os.path.exists(lp):
        m["gate_pass_loose"] = json.load(open(lp))["pass_rate"]
    if cap:
        m["capability"] = cap
        m["benchmarks"] = lm_scores(cap)
        pw = f"{cap}/pairwise/summary.json"
        if os.path.exists(pw):
            s = next(iter(json.load(open(pw))["sets"].values()))
            m.update(win_rate=s["win_rate_vs_gen0"], win_ci95=s["win_rate_ci95_halfwidth"], pairwise_n=s["n_judged"])
    return m


def judge(m: dict, g0: dict) -> dict:
    drops = {k: g0["benchmarks"][k] - m["benchmarks"][k] for k in LM if k in m.get("benchmarks", {}) and k in g0["benchmarks"]}
    bench_ok = len(drops) == 3 and all(d <= 2 for d in drops.values())
    kp_drop = (g0["keypoint_coverage"] - m["keypoint_coverage"]) / g0["keypoint_coverage"]
    win = m.get("win_rate")
    orig = {"win_ok": win is not None and win >= 0.45, "benchmarks_ok": bench_ok, "keypoint_ok": kp_drop <= 0.05}
    orig["passes"] = all(orig.values())
    fe_ok = m["factual_error_rate"] <= g0["factual_error_rate"] + 2
    rev = {"benchmarks_ok": bench_ok, "factual_errors_ok": fe_ok, "loops_ok": m["loop_rate"] <= 10}
    rev["passes"] = all(rev.values())
    return {"benchmark_drops_pts": drops, "keypoint_rel_drop": kp_drop,
            "factual_error_excess_pts": m["factual_error_rate"] - g0["factual_error_rate"],
            "original_rule": orig, "revised_rule": rev,
            "thoroughness_cost": {"keypoint_coverage": m["keypoint_coverage"], "gen0_keypoint_coverage": g0["keypoint_coverage"],
                                  "win_rate": win, "win_ci95": m.get("win_ci95")}}


def model(name: str) -> dict:
    sd = newest(f"standalone/{name}_*")
    caps = [c for c in (f"{R}/capability/{name}_full", f"{R}/capability/{name}") if os.path.isdir(c)]
    if not sd:
        return {"name": name, "missing": "standalone"}
    m = metrics(sd, caps[0] if caps else None)
    if caps and len(caps) > 1:   # full run for benchmarks/pairwise; the screen as fallback
        m["benchmarks"] = lm_scores(caps[0]) or lm_scores(caps[1])
    return {"name": name, **m}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", choices=sorted(GEN0), required=True)
    ap.add_argument("--names", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pick", action="store_true")
    a = ap.parse_args()
    sd0, cap0 = GEN0[a.family]
    sd0 = newest(sd0) if "*" in sd0 else f"{R}/{sd0}"
    g0 = metrics(sd0, f"{R}/{cap0}")
    res = {"family": a.family, "gen0": g0, "models": []}
    for n in a.names:
        m = model(n)
        if "missing" not in m and m.get("benchmarks"):
            m["acceptance"] = judge(m, g0)
        res["models"].append(m)
    if a.pick:
        ok = [m for m in res["models"] if m.get("acceptance", {}).get("revised_rule", {}).get("passes")]
        res["pick"] = max(ok, key=lambda m: (m["share_lt50_both"], m["share_lt50_roberta"]))["name"] if ok else None
    json.dump(res, open(a.out, "w"), indent=1)
    for m in res["models"]:
        acc = m.get("acceptance", {})
        print(m["name"], {k: (round(m[k], 3) if isinstance(m.get(k), float) else m.get(k))
                          for k in ("share_lt50_both", "loop_rate", "factual_error_rate", "keypoint_coverage", "win_rate")},
              "original:", acc.get("original_rule", {}).get("passes"), "revised:", acc.get("revised_rule", {}).get("passes"),
              acc.get("benchmark_drops_pts"))
    if a.pick:
        print("PICK", res["pick"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
