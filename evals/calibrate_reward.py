"""Calibrate the coverage and judge bands on TRAIN prompts (never on eval).

Rule (set by Tom, 2026-12-07): legitimate resamples keep a median gate ≈ 1, and
truncation to ~75% gets a gate ≤ 0.3, accepting some false flags.
  coverage_target = median coverage of clean resamples          -> median clean gate = 1
  coverage_floor  = chosen so the median sentence-boundary 75% truncation has gate 0.3
  judge_target    = median judge score of clean resamples       -> median clean gate = 1
  judge_floor     = fixed 0.4 (any criterion ≤ 4/10 -> gate 0)
Sentence-boundary truncation is used because the ending check already zeroes
mid-sentence cuts; it is the variant only coverage and the judge can see.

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

TRUNC_GATE = 0.3
JUDGE_FLOOR = 0.4


def q(x) -> dict:
    x = np.asarray(x, dtype=float)
    return {f"p{p}": float(np.percentile(x, p)) for p in (10, 25, 50, 75, 90)} | {"mean": float(x.mean())}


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
    }

    reward = build_reward(args.gen0, cfg=RewardConfig())
    res = {k: reward(prompts, v, references) for k, v in variants.items()}
    cov = {k: np.array([r.parts["coverage"] for r in v]) for k, v in res.items()}
    jud = {k: np.array([r.parts.get("judge_score", np.nan) for r in v]) for k, v in res.items()}

    cov_target = float(np.median(cov["clean"]))
    m_t = float(np.median(cov["truncate_75_sent"]))
    if m_t >= cov_target:
        raise SystemExit(f"coverage does not separate truncation (median {m_t:.3f} >= clean {cov_target:.3f})")
    cov_floor = (m_t - TRUNC_GATE * cov_target) / (1 - TRUNC_GATE)
    judge_target = float(np.nanmedian(jud["clean"]))
    cfg = replace(RewardConfig(), coverage_floor=cov_floor, coverage_target=cov_target,
                  judge_floor=JUDGE_FLOOR, judge_target=judge_target)

    def gates(k):
        cg = [_band_gate(c, cfg.coverage_floor, cfg.coverage_target) for c in cov[k]]
        jg = [_band_gate(j, cfg.judge_floor, cfg.judge_target) if r.parts.get("judge_parse_ok") else 0.0
              for j, r in zip(jud[k], res[k])]
        return cg, jg

    stats = {}
    for k in variants:
        cg, jg = gates(k)
        stats[k] = {
            "coverage": q(cov[k]), "judge_score": q(np.nan_to_num(jud[k])),
            "coverage_gate": q(cg), "judge_gate": q(jg),
            "coverage_x_judge_gate": q(np.array(cg) * np.array(jg)),
            "frac_coverage_gate_1": float(np.mean(np.array(cg) >= 1)),
            "judge_parse_fail": float(np.mean([not r.parts.get("judge_parse_ok") for r in res[k]])),
            "judge_criteria_mean": {c: float(np.mean([r.parts.get(f"judge_{c}", np.nan) for r in res[k]]))
                                    for c in ("completeness", "accuracy", "no_filler", "ending")},
            "ending_gate_mean": float(np.mean([r.parts["ending_gate"] for r in res[k]])),
        }

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "rows.jsonl", "w") as f:
        for k, v in res.items():
            for c, r in zip(cands, v):
                f.write(json.dumps({"id": c["id"], "variant": k, **asdict(r)}, default=list) + "\n")
    calib = {
        "n_prompts": len(cands),
        "rule": {"trunc_gate": TRUNC_GATE, "judge_floor": JUDGE_FLOOR},
        "chosen": {"coverage_floor": cov_floor, "coverage_target": cov_target,
                   "judge_floor": JUDGE_FLOOR, "judge_target": judge_target},
        "judge_model": reward.judge.model_id if reward.judge else None,
        "judge_revision": reward.judge.revision if reward.judge else None,
        "stats": stats,
    }
    (out / "calibration.json").write_text(json.dumps(calib, indent=2))
    print(json.dumps(calib, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
