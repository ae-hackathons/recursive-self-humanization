"""Acceptance of a fine-tuned chat model vs its Gen 0, under the ORIGINAL, REVISED and FINAL rules (docs/acceptance_rule.md).
FINAL (per model): each benchmark drop <= 5 pts, loops <= 10%, factual errors <= Gen 0 + 2 pts; (per pair, given exactly
two --names): the arms are capability-matched if, on each benchmark, the 95% CI of their paired difference includes zero
or the gap is <= 2 points. --pick uses the final per-model hard gate.

original (CLAUDE.md, pre-registered): pairwise win >= 45%; MMLU-Pro, GSM8K, IFEval each drop <= 2 pts;
                                      key-point recall drop <= 5% (relative)
revised (2026-12-09), capability gate only:
    MMLU-Pro, GSM8K, IFEval each within 2 pts of Gen 0 (drop <= 2)
    factual-error rate (judge fact check: share of answers with >= 1 specific or factual error) <= Gen 0's + 2 pts
    repetition loops <= 10% of answers (some sentence repeated >= 3 times in one answer)
  thoroughness cost (reported, not gated): key-point coverage (judge share of Gen 0 key points conveyed) and
  pairwise win rate vs Gen 0.
Benchmark noise (added 2026-12-09): when results/bench_full/NAME and results/bench_full/<size>_gen0 exist (GSM8K full
test set, IFEval 500, MMLU-Pro 504, per-sample logs), the benchmark part of BOTH rules is also read noise-aware: a
benchmark fails only if the drop > 2 points AND the 95% bootstrap CI of the paired difference excludes zero. Both
readings are reported ("plain" uses the same full-run benchmarks without the CI condition).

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
GEN0 = {"4B": ("standalone/gen0_41077", "capability/gen0_base"), "14B": ("standalone/14B_gen0_[0-9]*", "capability/14B_gen0")}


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


def bench_scores(d: str) -> dict:
    out = {}
    for f in sorted(glob.glob(f"{d}/*/*/results_*.json")):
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


def bench_full(name: str, family: str) -> dict | None:
    from evals.capability.bench_ci import SPEC, boot, items
    d, g = f"{R}/bench_full/{name}", f"{R}/bench_full/{family}_gen0"
    if not (glob.glob(f"{d}/**/samples_*.jsonl", recursive=True) and glob.glob(f"{g}/**/samples_*.jsonl", recursive=True)):
        return None
    rng = np.random.default_rng(0)
    m, g0 = items(d), items(g)
    out = {"source": d, "gen0_source": g, "benchmarks": {}}
    for b in SPEC:
        keys = sorted(set(m[b]) & set(g0[b]))
        if not keys:
            continue
        x = np.array([m[b][k] for k in keys]); y = np.array([g0[b][k] for k in keys])
        ci = [100 * v for v in boot(x - y, rng)]
        drop = 100 * float((y - x).mean())
        out["benchmarks"][b] = {"n": len(keys), "acc": 100 * float(x.mean()), "acc_ci95": [100 * v for v in boot(x, rng)],
                                "gen0_acc": 100 * float(y.mean()), "diff_ci95": ci, "drop_pts": drop,
                                "fail_plain": drop > 2, "fail_noise_aware": drop > 2 and (ci[1] < 0 or ci[0] > 0)}
    out["plain_ok"] = len(out["benchmarks"]) == 3 and not any(v["fail_plain"] for v in out["benchmarks"].values())
    out["noise_aware_ok"] = len(out["benchmarks"]) == 3 and not any(v["fail_noise_aware"] for v in out["benchmarks"].values())
    return out


def final_gate(m: dict, g0: dict) -> dict:
    """FINAL rule (2026-12-09 afternoon), per model: no catastrophic loss. Benchmark drops from the full CI run
    (results/bench_full) when it exists, else from the capability run."""
    bf = m.get("acceptance", {}).get("bench_full")
    if bf:
        drops = {b: v["drop_pts"] for b, v in bf["benchmarks"].items()}
        src = "bench_full"
    else:
        drops = m.get("acceptance", {}).get("benchmark_drops_pts", {})
        src = "capability"
    r = {"benchmark_drops_pts": drops, "benchmark_source": src,
         "benchmarks_ok": len(drops) == 3 and all(d <= 5 for d in drops.values()),
         "loops_ok": m["loop_rate"] <= 10, "factual_errors_ok": m["factual_error_rate"] <= g0["factual_error_rate"] + 2}
    r["hard_gate_passes"] = r["benchmarks_ok"] and r["loops_ok"] and r["factual_errors_ok"]
    return r


def pair_match(a: str, b: str) -> dict | None:
    """FINAL rule, per pair: the two arms are capability-matched on each benchmark if the 95% bootstrap CI of their
    paired difference (same items, results/bench_full) includes zero OR the gap is <= 2 points."""
    from evals.capability.bench_ci import SPEC, boot, items
    da, db = f"{R}/bench_full/{a}", f"{R}/bench_full/{b}"
    if not (glob.glob(f"{da}/**/samples_*.jsonl", recursive=True) and glob.glob(f"{db}/**/samples_*.jsonl", recursive=True)):
        return None
    rng = np.random.default_rng(0)
    ia, ib = items(da), items(db)
    out = {"arms": [a, b], "benchmarks": {}}
    for bm in SPEC:
        keys = sorted(set(ia[bm]) & set(ib[bm]))
        if not keys:
            continue
        d = np.array([ia[bm][k] - ib[bm][k] for k in keys])
        ci = [100 * v for v in boot(d, rng)]
        gap = 100 * float(d.mean())
        out["benchmarks"][bm] = {"n": len(keys), "gap_a_minus_b": gap, "ci95": ci,
                                 "matched": (ci[0] <= 0 <= ci[1]) or abs(gap) <= 2}
    out["matched"] = len(out["benchmarks"]) == 3 and all(v["matched"] for v in out["benchmarks"].values())
    return out


def model(name: str) -> dict:
    sd = newest(f"standalone/{name}_[0-9]*")   # NAME_<job>; not NAME_think_<job> (thinking-ON runs)
    caps = [c for c in (f"{R}/capability/{name}_full", f"{R}/capability/{name}") if os.path.isdir(c)]
    if not sd:
        return {"name": name, "missing": "standalone"}
    m = metrics(sd, caps[0] if caps else None)
    if caps and len(caps) > 1:   # full run for benchmarks/pairwise; the screen as fallback
        m["benchmarks"] = lm_scores(caps[0]) or lm_scores(caps[1])
    if not m.get("benchmarks"):  # screens run lm-eval only in results/bench_full (GSM8K full test set)
        m["benchmarks"] = bench_scores(f"{R}/bench_full/{name}")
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
    if not g0.get("benchmarks"):
        g0["benchmarks"] = bench_scores(f"{R}/bench_full/{a.family}_gen0")
    res = {"family": a.family, "gen0": g0, "models": []}
    for n in a.names:
        m = model(n)
        if "missing" not in m and m.get("benchmarks"):
            m["acceptance"] = judge(m, g0)
            bf = bench_full(n, a.family)
            if bf:
                acc = m["acceptance"]
                acc["bench_full"] = bf
                for rule in ("original_rule", "revised_rule"):
                    r = acc[rule]
                    others = all(v for k, v in r.items() if k not in ("benchmarks_ok", "passes"))
                    r["passes_bench_full_plain"] = bf["plain_ok"] and others
                    r["passes_bench_full_noise_aware"] = bf["noise_aware_ok"] and others
        if "acceptance" in m:
            m["acceptance"]["final_rule"] = final_gate(m, g0)
        res["models"].append(m)
    if len(a.names) == 2:   # a pair: arms matched on capability?
        pm = pair_match(*a.names)
        res["pair"] = pm
        if pm is not None:
            hard = [m.get("acceptance", {}).get("final_rule", {}).get("hard_gate_passes", False) for m in res["models"]]
            res["pair_final_rule"] = {"both_arms_pass_hard_gate": all(hard), "arms_capability_matched": pm["matched"],
                                      "passes": all(hard) and pm["matched"],
                                      "flag_unmatched": not pm["matched"]}
    if a.pick:
        def gate(m):   # FINAL rule's per-model hard gate (pair matching is checked once the control exists)
            return m.get("acceptance", {}).get("final_rule", {}).get("hard_gate_passes", False)
        ok = [m for m in res["models"] if gate(m)]
        res["pick_rule"] = "final rule hard gate (each benchmark drop <= 5, loops <= 10%, factual errors <= Gen 0 + 2)"
        res["pick"] = max(ok, key=lambda m: (m["share_lt50_both"], m["share_lt50_roberta"]))["name"] if ok else None
    json.dump(res, open(a.out, "w"), indent=1)
    for m in res["models"]:
        acc = m.get("acceptance", {})
        print(m["name"], {k: (round(m[k], 3) if isinstance(m.get(k), float) else m.get(k))
                          for k in ("share_lt50_both", "loop_rate", "factual_error_rate", "keypoint_coverage", "win_rate")},
              "original:", acc.get("original_rule", {}).get("passes"), "revised:", acc.get("revised_rule", {}).get("passes"),
              "revised(full, plain / noise-aware):", acc.get("revised_rule", {}).get("passes_bench_full_plain"),
              acc.get("revised_rule", {}).get("passes_bench_full_noise_aware"),
              "final hard gate:", acc.get("final_rule", {}).get("hard_gate_passes"),
              acc.get("final_rule", {}).get("benchmark_drops_pts"))
    if res.get("pair_final_rule"):
        print("PAIR", json.dumps(res["pair_final_rule"]),
              {k: (round(v["gap_a_minus_b"], 1), [round(x, 1) for x in v["ci95"]]) for k, v in res["pair"]["benchmarks"].items()})
    if a.pick:
        print("PICK", res["pick"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
