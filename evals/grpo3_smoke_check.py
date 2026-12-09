"""Pass/fail checks for the GRPO run-3 smoke test (jobs/grpo3.sbatch with SMOKE=1: 8 prompts x 16, 2 steps).

  1 rollouts.jsonl has per-rollout raw RoBERTa and EditLens-3B human probabilities, the detector term and gates
  2 step-0 detector spread: median over the 8 groups of the within-group std of the detector term; < 0.05 means the
    eval-like sampling (T 0.7 / top_p 0.8) gives too little signal -> use T 0.9 / top_p 0.95
  3 the detector term equals the min of the two clipped log-odds (recomputed from the raw probabilities)
  4 every checkpoint holds the adapter plus optimizer, scheduler and RNG state
  5 the run finished (final_adapter, done.json), no abort, judge failures counted
Also reports gate pass, reward, words at step 0.

  python -m evals.grpo3_smoke_check --run DIR --out DIR/smoke_check.json
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
from collections import defaultdict

import numpy as np


def lo(p, c=5.0):
    p = min(max(p, 1e-12), 1 - 1e-12)
    return (min(c, max(-c, math.log(p / (1 - p)))) + c) / (2 * c)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(f"{a.run}/rollouts.jsonl")]
    first = min(r["step"] for r in rows)
    s0 = [r for r in rows if r["step"] == first]
    g = defaultdict(list)
    for r in s0:
        if r["judged"]:
            g[r["pid"]].append(r)
    sd = [float(np.std([x["detector_term"] for x in v])) for v in g.values()]
    raw_ok = all(r["p_human_roberta"] is not None and r["p_human_editlens3b"] is not None for r in rows)
    term_err = max(abs(r["detector_term"] - min(lo(r["p_human_roberta"]), lo(r["p_human_editlens3b"]))) for r in rows) \
        if raw_ok else None
    cks = sorted(glob.glob(f"{a.run}/checkpoints/checkpoint-*"))
    need = ["adapter_model.safetensors", "optimizer.pt", "scheduler.pt", "trainer_state.json"]
    ck = {os.path.basename(c): {"files": sorted(os.listdir(c)),
                                "has_all": all(os.path.exists(f"{c}/{f}") for f in need)
                                and bool(glob.glob(f"{c}/rng_state*.pth"))} for c in cks}
    med = float(np.median(sd)) if sd else float("nan")
    res = {
        "run": a.run, "n_rollouts": len(rows), "steps_logged": sorted({r["step"] for r in rows}),
        "step0": {"n": len(s0), "n_groups": len(g), "n_unjudged": sum(not r["judged"] for r in s0),
                  "detector_term_sd_within_group": sd, "detector_term_sd_median": med,
                  "detector_term_mean": float(np.mean([r["detector_term"] for r in s0 if r["judged"]])),
                  "p_human_roberta_median": float(np.median([r["p_human_roberta"] for r in s0])) if raw_ok else None,
                  "p_human_editlens3b_median": float(np.median([r["p_human_editlens3b"] for r in s0])) if raw_ok else None,
                  "share_roberta_human": float(np.mean([r["p_human_roberta"] > 0.5 for r in s0])) if raw_ok else None,
                  "share_editlens3b_human": float(np.mean([r["p_human_editlens3b"] > 0.5 for r in s0])) if raw_ok else None,
                  "gate_pass": float(np.mean([(r["rel_pass"] or 0) > 0 for r in s0 if r["judged"]])),
                  "reward_mean": float(np.nanmean([r["reward"] for r in s0 if r["judged"]])),
                  "words_mean": float(np.mean([r["words"] for r in s0]))},
        "checks": {
            "raw_probabilities_logged": raw_ok,
            "detector_term_is_min_logodds_max_abs_err": term_err,
            "detector_term_matches": term_err is not None and term_err < 1e-6,
            "checkpoints": ck,
            "full_state_in_every_checkpoint": bool(ck) and all(v["has_all"] for v in ck.values()),
            "finished": os.path.exists(f"{a.run}/done.json") and os.path.exists(f"{a.run}/final_adapter/adapter_config.json"),
            "aborted": os.path.exists(f"{a.run}/abort.json"),
            "spread_ok_at_eval_sampling": med >= 0.05,
        },
    }
    c = res["checks"]
    res["pass"] = bool(c["raw_probabilities_logged"] and c["detector_term_matches"] and c["full_state_in_every_checkpoint"]
                       and c["finished"] and not c["aborted"] and res["step0"]["n_unjudged"] <= 0.1 * len(s0))
    res["sampling_decision"] = ("keep T 0.7 / top_p 0.8" if c["spread_ok_at_eval_sampling"]
                                else "median within-group std < 0.05: use T 0.9 / top_p 0.95")
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "checks"} | {"checks": {k: v for k, v in c.items() if k != "checkpoints"}}, indent=1))
    for k, v in ck.items():
        print(k, v["has_all"], v["files"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
