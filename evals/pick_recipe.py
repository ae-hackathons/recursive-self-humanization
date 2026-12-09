"""Pick the capability-preserving SFT recipe (lane 1) by the CLAUDE.md pre-registered acceptance rule.

A screened recipe passes if, against Gen 0 (Qwen3-4B chat):
  pairwise technical-writing win rate (Claude judge, both orders) >= 45%
  MMLU-Pro, GSM8K and IFEval (prompt-level strict) each drop <= 2 points
  key-point recall (NLI key-point coverage vs the Gen 0 reference, 60 eval prompts x 8) drops <= 5% (relative)
Among passing recipes, the one with the highest share of standalone samples < 50% AI on BOTH RoBERTa and
EditLens-3B wins (ties: higher RoBERTa share < 50%).
If none passes, a single step down is proposed: more replay if the higher-replay recipe was the more capable one
of R1/R2 and the lower-LR recipe R3 was not more capable than R1; otherwise lower LR.

  python -m evals.pick_recipe --tags R1 R2 R3 [R4] --out pick.json
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np

R = os.path.expanduser("~/retreat-2026/results")
LM = {"MMLU-Pro": ("mmlu_pro", "exact_match,custom-extract"), "GSM8K": ("gsm8k", "exact_match,flexible-extract"),
      "IFEval": ("ifeval", "prompt_level_strict_acc,none")}
GEN0_CAP = f"{R}/capability/gen0_base"
GEN0_STANDALONE = f"{R}/standalone/gen0_41077"


def lm_scores(cap_dir: str) -> dict:
    out = {}
    for f in glob.glob(f"{cap_dir}/lm_eval_*/*/results_*.json"):
        res = json.load(open(f))["results"]
        for k, (t, m) in LM.items():
            if t in res:
                out[k] = 100 * res[t][m]
    return out


def keypoints(sd: str) -> float:
    v = json.load(open(f"{sd}/summary.json"))["variants"]
    return next(iter(v.values()))["keypoint_coverage_mean"]


def screen(tag: str, family: str = "4B") -> dict:
    name = f"{family}_{tag}_gen1"
    sds = sorted(glob.glob(f"{R}/standalone/{name}_*"), key=lambda p: int(p.rsplit("_", 1)[1]))
    cap = f"{R}/capability/{name}"
    if not sds or not os.path.exists(f"{cap}/pairwise/summary.json"):
        return {"tag": tag, "missing": True}
    sd = sds[-1]
    rows = [json.loads(l) for l in open(f"{sd}/scored_{name}.jsonl")]
    rob = np.array([r["ai_pct_editlens_roberta"] for r in rows])
    l3b = np.array([r["ai_pct"] for r in rows])
    pw = next(iter(json.load(open(f"{cap}/pairwise/summary.json"))["sets"].values()))
    loose = json.load(open(f"{sd}/extras_loose.json"))
    g0_lm, lm = lm_scores(GEN0_CAP), lm_scores(cap)
    kp0, kp = keypoints(GEN0_STANDALONE), keypoints(sd)
    drops = {k: g0_lm[k] - lm[k] for k in LM if k in lm}
    acc = {"win_rate": pw["win_rate_vs_gen0"], "win_ok": pw["win_rate_vs_gen0"] >= 0.45,
           "benchmark_drops_pts": drops, "benchmarks_ok": len(drops) == 3 and all(d <= 2 for d in drops.values()),
           "keypoint_rel_drop": (kp0 - kp) / kp0, "keypoint_ok": (kp0 - kp) / kp0 <= 0.05}
    acc["passes"] = acc["win_ok"] and acc["benchmarks_ok"] and acc["keypoint_ok"]
    recipe = dict(x.split("=", 1) for x in open(f"{R}/sft_v2/{family}/{tag}/gen1/inputs.txt").read().split())
    return {"tag": tag, "recipe": {k: recipe[k] for k in ("epochs", "lr", "rank", "replay_frac")},
            "standalone": sd, "capability": cap, "acceptance": acc,
            "share_lt50_both": float(np.mean((rob < 50) & (l3b < 50))), "share_lt50_roberta": float(np.mean(rob < 50)),
            "share_lt50_editlens3b": float(np.mean(l3b < 50)), "gate_pass_loose": loose["pass_rate"],
            "pairwise_n_judged": pw["n_judged"], "benchmarks": lm, "gen0_benchmarks": g0_lm,
            "keypoints": kp, "gen0_keypoints": kp0}


def capability_score(s: dict) -> float:
    """Higher = more capable: sum of benchmark deltas (pts) + 100 x win rate."""
    a = s["acceptance"]
    return -sum(a["benchmark_drops_pts"].values()) + 100 * a["win_rate"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sc = [screen(t) for t in a.tags]
    ok = [s for s in sc if not s.get("missing") and s["acceptance"]["passes"]]
    pick = max(ok, key=lambda s: (s["share_lt50_both"], s["share_lt50_roberta"]))["tag"] if ok else None
    step = None
    if not pick:
        by = {s["tag"]: s for s in sc if not s.get("missing")}
        if all(t in by for t in ("R1", "R2", "R3")):
            more_replay = capability_score(by["R1"]) >= capability_score(by["R2"]) and \
                          capability_score(by["R3"]) <= capability_score(by["R1"])
        else:
            more_replay = False
        # replay pool: ~560 complete answers for ~444 task samples -> max replay share ~0.55
        step = ({"tag": "R4", "epochs": 1, "lr": 5e-5, "rank": 16, "replay_frac": 0.55, "why": "more replay"}
                if more_replay else
                {"tag": "R4", "epochs": 1, "lr": 1.25e-5, "rank": 16, "replay_frac": 0.5, "why": "lower LR"})
    out = {"rule": "CLAUDE.md acceptance (win >= 45%, each benchmark drop <= 2 pts, key-point drop <= 5%); "
                   "then highest share < 50% on both detectors", "screens": sc, "pick": pick, "step_down": step}
    json.dump(out, open(a.out, "w"), indent=2)
    print(json.dumps({"pick": pick, "step_down": step,
                      "screens": [{k: s.get(k) for k in ("tag", "share_lt50_both")} | {"acc": s.get("acceptance")}
                                  for s in sc]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
