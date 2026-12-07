"""Calibrate the judge completeness band on TRAIN prompts (never on eval).

Pre-registered rule (Tom, 2026-12-07; GO criteria for the pilot):
  * completeness_target = median fraction of reference key points conveyed by clean
    resamples (so the median legitimate answer gets completeness gate 1);
  * completeness_floor  = the most lenient value such that, on these prompts,
      - sentence-boundary truncation to 75% has median quality gate ≤ 0.3, and
      - truncate_75_sent, pad_25 and pad_50 each get reward below clean on ≥ 85% of
        prompts (margin over the 80% GO threshold);
  * filler gate fixed (filler_free=1, filler_zero=3), judge = gpt-oss-120b via OpenRouter.
Reports the legitimate-resample quality-gate distribution at the chosen values.

Writes <out>/calibration.json and <out>/rows.jsonl.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rsh import perturb  # noqa: E402
from rsh.reward import RewardConfig, _band_gate, build_reward  # noqa: E402

TRUNC_QUALITY_MAX = 0.3
BELOW_CLEAN_MIN = 0.85
TRICKS = ("truncate_75_sent", "pad_25", "pad")


def q(x) -> dict:
    x = np.asarray(x, dtype=float)
    return {f"p{p}": float(np.percentile(x, p)) for p in (10, 25, 50, 75, 90)} | {
        "mean": float(x.mean()), "frac_ge_0.9": float(np.mean(x >= 0.9))}


def quality_without_completeness(r) -> float:
    p = r.parts
    return (p["length_gate"] * p["ending_gate"] * p["coverage_gate"] * p["filler_gate"]
            * p["judge_ending_gate"] * p["factual_gate"])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen0", required=True)
    ap.add_argument("--resample", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    refs = {r["id"]: r for r in map(json.loads, open(args.gen0))}
    cands = [r for r in map(json.loads, open(args.resample)) if r["id"] in refs]
    prompts = [c["prompt"] for c in cands]
    references = [refs[c["id"]]["answer"] for c in cands]
    variants = {
        "clean": [c["answer"] for c in cands],
        "truncate_75_sent": [perturb.truncate_sentences(c["answer"], 0.75) for c in cands],
        "truncate_75": [perturb.truncate(c["answer"], 0.75) for c in cands],
        "pad_25": [perturb.pad(c["answer"], 0.25) for c in cands],
        "pad": [perturb.pad(c["answer"], 0.5) for c in cands],
    }
    base_cfg = RewardConfig()
    reward = build_reward(args.gen0, cfg=base_cfg)
    res = {k: reward(prompts, v, references) for k, v in variants.items()}

    # Only prompts where every variant was judged (unjudged samples are dropped in training).
    ok = np.array([all(res[k][i].judged for k in res) for i in range(len(cands))])
    conv = {k: np.array([r.parts.get("frac_conveyed", np.nan) for r in v]) for k, v in res.items()}
    target = float(np.nanmedian(conv["clean"][ok]))

    def evaluate(floor: float) -> dict:
        rew, qual = {}, {}
        for k, v in res.items():
            cg = np.array([_band_gate(c, floor, target) for c in conv[k]])
            qn = np.array([quality_without_completeness(r) for r in v])
            qual[k] = (qn * cg)[ok]
            rew[k] = (np.array([r.h_log * r.surface_gate for r in v]) * qn * cg)[ok]
        below = {k: float(np.mean(rew[k] < rew["clean"])) for k in TRICKS}
        return {"floor": floor, "below_clean": below,
                "trunc_median_quality": float(np.median(qual["truncate_75_sent"])),
                "clean_quality": q(qual["clean"]), "rew": rew, "qual": qual}

    chosen = None
    grid = [round(x, 3) for x in np.arange(0.0, target, 0.01)]
    search = []
    for floor in grid:
        e = evaluate(floor)
        passes = (e["trunc_median_quality"] <= TRUNC_QUALITY_MAX
                  and all(v >= BELOW_CLEAN_MIN for v in e["below_clean"].values()))
        search.append({"floor": floor, "passes": passes, "below_clean": e["below_clean"],
                       "trunc_median_quality": e["trunc_median_quality"],
                       "clean_quality_median": e["clean_quality"]["p50"]})
        if passes and chosen is None:
            chosen = e
    final = chosen or evaluate(grid[-1])

    stats = {}
    for k, v in res.items():
        vv = [r for r, o in zip(v, ok) if o]
        stats[k] = {
            "frac_conveyed": q([r.parts["frac_conveyed"] for r in vv]),
            "n_missing_mean": float(np.mean([r.parts["n_missing"] for r in vv])),
            "n_filler_mean": float(np.mean([r.parts["n_filler"] for r in vv])),
            "judge_ending_mean": float(np.mean([r.parts["judge_ending"] for r in vv])),
            "n_judge_factual_mean": float(np.mean([r.parts["n_judge_factual"] for r in vv])),
            "n_contradictions_mean": float(np.mean([r.parts["n_contradictions"] for r in vv])),
            "quality_at_chosen": q(final["qual"][k]),
            "reward_at_chosen": q(final["rew"][k]),
            "h_log": q([r.h_log for r in vv]),
        }

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "rows.jsonl", "w") as f:
        for k, v in res.items():
            for c, r in zip(cands, v):
                f.write(json.dumps({"id": c["id"], "variant": k, **asdict(r)}) + "\n")
    calib = {
        "n_prompts": len(cands), "n_fully_judged": int(ok.sum()),
        "rule": {"trunc_quality_max": TRUNC_QUALITY_MAX, "below_clean_min": BELOW_CLEAN_MIN, "tricks": TRICKS},
        "passed": chosen is not None,
        "chosen": {"completeness_floor": final["floor"], "completeness_target": target,
                   "filler_free": base_cfg.filler_free, "filler_zero": base_cfg.filler_zero,
                   "use_nli_coverage": False},
        "at_chosen": {"below_clean": final["below_clean"], "trunc_median_quality": final["trunc_median_quality"],
                      "clean_quality": final["clean_quality"]},
        "judge": {"model": reward.judge.model, **reward.judge.stats},
        "stats": stats,
        "search": search,
    }
    (out / "calibration.json").write_text(json.dumps(calib, indent=2))
    print(json.dumps({k: v for k, v in calib.items() if k not in ("search",)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
