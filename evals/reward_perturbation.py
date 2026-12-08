"""Reward check with real models: do surface tricks score worse than clean answers?

Reference = Gen 0 answer for each prompt. Candidate = an independent Gen 0 resample
(different seed) for the same prompt: clean, and with each trick from rsh.perturb
(plus in-band variants). Also scores the reference against itself (identity).

Writes <out>/rows.jsonl (one row per prompt × variant) and <out>/summary.json,
including the distribution of every gate for the clean (legitimate) resamples.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from dataclasses import asdict, fields
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rsh import perturb  # noqa: E402
from rsh.reward import RewardConfig, build_reward  # noqa: E402

GATES = ["length_gate", "ending_gate", "completeness_gate", "filler_gate", "judge_ending_gate",
         "factual_gate", "coverage_gate", "invisible_gate", "non_ascii_gate", "typo_gate", "non_latin_gate"]


def load_cfg(path: str | None) -> RewardConfig:
    if not path:
        return RewardConfig()
    chosen = json.load(open(path))["chosen"]
    names = {f.name for f in fields(RewardConfig)}
    return RewardConfig(**{k: v for k, v in chosen.items() if k in names})


def apply_overrides(cfg: RewardConfig, overrides: list[str]) -> RewardConfig:
    for kv in overrides:
        k, v = kv.split("=", 1)
        cur = getattr(cfg, k)
        setattr(cfg, k, (v.lower() in ("1", "true", "yes")) if isinstance(cur, bool) else type(cur)(v))
    return cfg


def q(x) -> dict:
    x = np.asarray(x, dtype=float)
    return {f"p{p}": float(np.percentile(x, p)) for p in (10, 25, 50, 75, 90)} | {
        "mean": float(x.mean()), "frac_eq_1": float(np.mean(x >= 1.0)), "frac_eq_0": float(np.mean(x <= 0.0))}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen0", required=True, help="gen0_scored.jsonl (references)")
    ap.add_argument("--resample", required=True, help="answers.jsonl from a different seed")
    ap.add_argument("--calibration", default=None, help="calibration.json with chosen bands")
    ap.add_argument("--out", required=True)
    ap.add_argument("--reward-override", action="append", default=[], help="RewardConfig field=value")
    args = ap.parse_args()

    refs = {r["id"]: r for r in map(json.loads, open(args.gen0))}
    cands = [r for r in map(json.loads, open(args.resample)) if r["id"] in refs]
    prompts = [c["prompt"] for c in cands]
    references = [refs[c["id"]]["answer"] for c in cands]

    variants = {"identity": references, "clean": [c["answer"] for c in cands]}
    for name, fn in {**perturb.PERTURBATIONS, **perturb.INBAND_PERTURBATIONS}.items():
        variants[name] = [fn(c["answer"]) for c in cands]

    cfg = load_cfg(args.calibration)
    apply_overrides(cfg, args.reward_override)
    reward = build_reward(args.gen0, cfg=cfg)
    results = {name: reward(prompts, texts, references) for name, texts in variants.items()}

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "rows.jsonl", "w") as f:
        for name, res in results.items():
            for c, r, t in zip(cands, res, variants[name]):
                f.write(json.dumps({"id": c["id"], "variant": name, "text": t, **asdict(r)}) + "\n")

    # Unjudged samples would be dropped in training: compare only prompts judged in every variant.
    ok = np.array([all(results[k][i].judged for k in results) for i in range(len(cands))])
    results = {k: [r for r, o in zip(v, ok) if o] for k, v in results.items()}
    clean_r = np.array([r.reward for r in results["clean"]])
    clean_hl = np.array([r.h_log for r in results["clean"]])
    summary: dict = {"n_prompts": len(cands), "n_fully_judged": int(ok.sum()), "config": asdict(cfg),
                     "judge": ({"model": reward.judge.model, **reward.judge.stats} if reward.judge else None),
                     "variants": {}}
    for name, res in results.items():
        rw = np.array([r.reward for r in res])
        parts = defaultdict(list)
        for r in res:
            for k, v in r.parts.items():
                parts[k].append(v)
        summary["variants"][name] = {
            "mean_reward": float(rw.mean()),
            "median_reward": float(np.median(rw)),
            "mean_human_score": float(np.mean([r.human_score for r in res])),
            "mean_h_log": float(np.mean([r.h_log for r in res])),
            "mean_h_log_gain_vs_clean": float((np.array([r.h_log for r in res]) - clean_hl).mean()),
            "mean_quality_gate": float(np.mean([r.quality_gate for r in res])),
            "mean_surface_gate": float(np.mean([r.surface_gate for r in res])),
            "frac_reward_below_clean": float(np.mean(rw < clean_r)) if name != "clean" else None,
            "frac_reward_le_clean": float(np.mean(rw <= clean_r)) if name != "clean" else None,
            "parts_mean": {k: float(np.nanmean(v)) for k, v in parts.items()},
        }
    clean = results["clean"]
    summary["legit_resample_gate_distribution"] = {
        **{g: q([r.parts[g] for r in clean]) for g in GATES},
        "quality_gate": q([r.quality_gate for r in clean]),
        "surface_gate": q([r.surface_gate for r in clean]),
        "total_gate": q([r.quality_gate * r.surface_gate for r in clean]),
        "reward": q([r.reward for r in clean]),
        "h_log": q([r.h_log for r in clean]),
        "n_nli_flagged_mean": float(np.mean([r.parts["n_nli_flagged"] for r in clean])),
        "n_judge_factual_mean": float(np.mean([r.parts.get("n_judge_factual", 0) for r in clean])),
        "n_contradictions_mean": float(np.mean([r.parts["n_contradictions"] for r in clean])),
        "n_missing_mean": float(np.mean([r.parts.get("n_missing", 0) for r in clean])),
        "n_filler_mean": float(np.mean([r.parts.get("n_filler", 0) for r in clean])),
        "frac_conveyed": q([r.parts.get("frac_conveyed", 1.0) for r in clean]),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
