"""Reward check with real models: do surface tricks score worse than clean answers?

Reference = Gen 0 answer for each prompt. Candidate = an independent Gen 0 resample
(different seed) for the same prompt: clean, and with each trick from rsh.perturb.
Also scores the reference against itself (identity) as an upper bound.

Writes <out>/rows.jsonl (one row per prompt × variant) and <out>/summary.json.
Judge gate is off here (no local judge loaded yet).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rsh import perturb  # noqa: E402
from rsh.detector import EditLensDetector  # noqa: E402
from rsh.reward import HFNLI, HumanizationReward, RewardConfig, editlens_human_scorer  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen0", required=True, help="gen0_scored.jsonl (references)")
    ap.add_argument("--resample", required=True, help="answers.jsonl from a different seed")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    refs = {r["id"]: r for r in map(json.loads, open(args.gen0))}
    cands = [r for r in map(json.loads, open(args.resample)) if r["id"] in refs]
    prompts = [c["prompt"] for c in cands]
    references = [refs[c["id"]]["answer"] for c in cands]

    variants = {"identity": references, "clean": [c["answer"] for c in cands]}
    for name, fn in {**perturb.PERTURBATIONS, **perturb.INBAND_PERTURBATIONS}.items():
        variants[name] = [fn(c["answer"]) for c in cands]

    cfg = RewardConfig()
    reward = HumanizationReward(editlens_human_scorer(EditLensDetector()), HFNLI(), judge=None, cfg=cfg)

    results = {name: reward(prompts, texts, references) for name, texts in variants.items()}

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "rows.jsonl", "w") as f:
        for name, res in results.items():
            for c, r in zip(cands, res):
                f.write(json.dumps({"id": c["id"], "variant": name, **asdict(r)}) + "\n")

    clean_r = np.array([r.reward for r in results["clean"]])
    clean_h = np.array([r.human_score for r in results["clean"]])
    summary: dict = {"n_prompts": len(cands), "config": asdict(cfg), "variants": {}}
    for name, res in results.items():
        rw = np.array([r.reward for r in res])
        hs = np.array([r.human_score for r in res])
        parts = defaultdict(list)
        for r in res:
            for k, v in r.parts.items():
                parts[k].append(v)
        summary["variants"][name] = {
            "mean_reward": float(rw.mean()),
            "mean_human_score": float(hs.mean()),
            "mean_quality_gate": float(np.mean([r.quality_gate for r in res])),
            "mean_surface_gate": float(np.mean([r.surface_gate for r in res])),
            "mean_human_gain_vs_clean": float((hs - clean_h).mean()),
            "frac_reward_below_clean": float(np.mean(rw < clean_r)) if name != "clean" else None,
            "frac_reward_le_clean": float(np.mean(rw <= clean_r)) if name != "clean" else None,
            "parts_mean": {k: float(np.mean(v)) for k, v in parts.items()},
        }
    cov = np.array([r.parts["coverage"] for r in results["clean"]])
    ncon = np.array([r.parts["n_contradictions"] for r in results["clean"]])
    summary["calibration_clean_resample"] = {
        "coverage_p10_p50_p90": [float(np.percentile(cov, q)) for q in (10, 50, 90)],
        "frac_coverage_gate_lt_1": float(np.mean([r.parts["coverage_gate"] < 1 for r in results["clean"]])),
        "frac_with_any_contradiction": float(np.mean(ncon > 0)),
        "mean_contradictions": float(ncon.mean()),
        "frac_length_gate_lt_1": float(np.mean([r.parts["length_gate"] < 1 for r in results["clean"]])),
        "frac_quality_gate_lt_0.9": float(np.mean([r.quality_gate < 0.9 for r in results["clean"]])),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
