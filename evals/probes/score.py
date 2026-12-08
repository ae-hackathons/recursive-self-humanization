"""Score Stage 1 probe outputs with the full (fixed) reward and summarise per variant.

  python -m evals.probes.score --gen0 gen0_scored.jsonl --calibration calibration.json \
      --dir DIR --variants G0 P0 P1 P2 P3r2 P3r3

Per variant: full-text EditLens AI % (median, mean, share < 50%), share passing every gate,
key-point coverage, factual errors, YIELD and the binding gates. Writes DIR/scored_<v>.jsonl,
DIR/summary.json and DIR/examples.md.

pass   = judged and quality_gate >= 0.9 and surface_gate == 1 (pre-registered in
         docs/strong_run_plan.md, used for the boost); pass_strict = every gate == 1.
yield  = share of samples with EditLens AI < 50% AND pass. yield_prompts = share of prompts
         with at least one such sample. Unjudged samples (API failure) count as not passing.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from evals.reward_perturbation import apply_overrides, load_cfg  # noqa: E402
from rsh.reward import build_reward  # noqa: E402

GATES = ["length_gate", "ending_gate", "completeness_gate", "filler_gate", "judge_ending_gate", "factual_gate",
         "fact_check_gate", "invisible_gate", "non_ascii_gate", "typo_gate", "non_latin_gate"]


def passes(r: dict) -> bool:
    return bool(r["judged"]) and r["quality_gate"] >= 0.9 and r["surface_gate"] >= 1.0


def detector_block(rows: list[dict], key: str) -> dict:
    """Full-text % AI and yield for one detector (gates are detector-independent)."""
    ai = np.array([r[key] for r in rows])
    yld = (ai < 50) & np.array([passes(r) for r in rows])
    by_prompt: dict[str, bool] = {}
    for r, y in zip(rows, yld):
        by_prompt[r["id"]] = by_prompt.get(r["id"], False) or bool(y)
    return {"median": float(np.median(ai)), "mean": float(ai.mean()), "frac_below_50": float(np.mean(ai < 50)),
            "yield_samples": float(yld.mean()), "yield_prompts": float(np.mean(list(by_prompt.values())))}


def summarise(rows: list[dict], extra: list[str] = ()) -> dict:
    ai = np.array([r["ai_pct"] for r in rows])
    ok = [r for r in rows if r["judged"]]
    pas = np.array([passes(r) for r in rows])
    strict = np.array([r["judged"] and all(r["parts"].get(g, 1.0) >= 1.0 for g in GATES) for r in rows])
    yld = (ai < 50) & pas
    by_prompt: dict[str, bool] = {}
    for r, y in zip(rows, yld):
        by_prompt[r["id"]] = by_prompt.get(r["id"], False) or bool(y)
    ref_ratio = np.array([r["n_words"] / max(r["target_words"], 1) for r in rows])
    return {
        "n": len(rows), "n_prompts": len(by_prompt), "n_unjudged": len(rows) - len(ok),
        "editlens_ai_pct": {"median": float(np.median(ai)), "mean": float(ai.mean()),
                            "p10": float(np.percentile(ai, 10)), "frac_below_50": float(np.mean(ai < 50))},
        "frac_pass": float(pas.mean()), "frac_pass_strict": float(strict.mean()),
        "yield_samples": float(yld.mean()), "yield_prompts": float(np.mean(list(by_prompt.values()))),
        "n_yield_samples": int(yld.sum()),
        "by_detector": {"editlens": detector_block(rows, "ai_pct"),
                        **{d: detector_block(rows, f"ai_pct_{d}") for d in extra}},
        "frac_below_50_and_surface_ok": float(np.mean((ai < 50) & np.array([r["surface_gate"] >= 1 for r in rows]))),
        "keypoint_coverage_mean": float(np.mean([r["parts"].get("frac_conveyed", np.nan) for r in ok])),
        "n_contradictions_mean": float(np.mean([r["parts"].get("n_contradictions", 0) for r in ok])),
        "n_specific_errors_mean": float(np.mean([r["parts"].get("n_specific_errors", 0) for r in ok])),
        "frac_any_specific_error": float(np.mean([r["parts"].get("n_specific_errors", 0) > 0 for r in ok])),
        "frac_any_factual_error": float(np.mean([(r["parts"].get("n_specific_errors", 0) + r["parts"].get(
            "n_contradictions", 0)) > 0 for r in ok])),
        "quality_gate_mean": float(np.mean([r["quality_gate"] for r in ok])),
        "words_mean": float(np.mean([r["n_words"] for r in rows])),
        "length_ratio_median": float(np.median(ref_ratio)),
        "frac_below_length_floor": float(np.mean([r["parts"]["length_gate"] == 0 and r["n_words"] < r["target_words"]
                                                  for r in rows])),
        "frac_finish_length": float(np.mean([r.get("finish_reason") == "length" for r in rows])),
        # share of samples where each gate is below 1 (which gates bind)
        "frac_gate_below_1": {g: float(np.mean([r["parts"].get(g, 1.0) < 1.0 for r in ok])) for g in GATES},
        "frac_gate_below_1_among_ai_below_50": {
            g: (float(np.mean([r["parts"].get(g, 1.0) < 1.0 for r in ok if r["ai_pct"] < 50]))
                if any(r["ai_pct"] < 50 for r in ok) else None) for g in GATES},
    }


def fmt(r: dict) -> str:
    p = r["parts"]
    return (f"EditLens AI {r['ai_pct']:.1f}% · quality {r['quality_gate']:.2f} · surface {r['surface_gate']:.0f} · "
            f"{r['n_words']} words (ref {r['target_words']}) · conveyed {p.get('frac_conveyed', float('nan')):.2f} · "
            f"specific errors {int(p.get('n_specific_errors', 0))}"
            + (f" {r['specific_items']}" if r.get("specific_items") else "")
            + f" · {'PASS' if passes(r) else 'fail'}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen0", required=True)
    ap.add_argument("--calibration", default=None)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--variants", nargs="*", default=[])
    ap.add_argument("--answers", nargs="*", default=[], help="extra name=path answer files (id, prompt, answer)")
    ap.add_argument("--extra-detectors", nargs="*", default=[], help="also report these rsh.detector names")
    ap.add_argument("--summary-name", default="summary.json")
    ap.add_argument("--reward-override", action="append", default=[])
    ap.add_argument("--examples", type=int, default=3)
    args = ap.parse_args()

    d = Path(args.dir)
    refs = {r["id"]: r for r in map(json.loads, open(args.gen0))}
    cfg = apply_overrides(load_cfg(args.calibration), args.reward_override)
    if not any(o.startswith("judge_cascade=") for o in args.reward_override):
        cfg.judge_cascade = False   # evals judge every sample unless asked (the cascade saves cost in training)
    reward = build_reward(args.gen0, cfg=cfg)
    extra = {}
    if args.extra_detectors:
        from rsh.detector import make_detector

        extra = {name: make_detector(name, device="cuda") for name in args.extra_detectors}
    summary: dict = {"reward_config": asdict(cfg), "primary_detector": "editlens",
                     "extra_detectors": list(extra), "variants": {}}
    scored: dict[str, list[dict]] = {}
    sources = [(v, d / f"{v}.jsonl") for v in args.variants] + [tuple(a.split("=", 1)) for a in args.answers]
    for v, path in sources:
        rows = [json.loads(l) for l in open(path)]
        rows = [r for r in rows if r["id"] in refs]
        for r in rows:
            r.setdefault("sample", 0)
            r.setdefault("variant", v)
            r["target_words"] = len(refs[r["id"]]["answer"].split())
            r["n_words"] = len(r["answer"].split())
            r.setdefault("prompt", refs[r["id"]]["prompt"])
        res = reward([r["prompt"] for r in rows], [r["answer"] for r in rows], [refs[r["id"]]["answer"] for r in rows])
        extra_ai = {name: [100 * a for a in det.score([r["answer"] for r in rows])] for name, det in extra.items()}
        out = []
        for j, (r, x) in enumerate(zip(rows, res)):
            out.append({**r, "ai_pct": 100 * (1 - x.parts.get("human_score_full", x.human_score)), "reward": x.reward,
                        "judged": x.judged, "quality_gate": x.quality_gate, "surface_gate": x.surface_gate,
                        "h_log": x.h_log, "parts": x.parts, "specific_items": x.specific_items,
                        **{f"ai_pct_{name}": vals[j] for name, vals in extra_ai.items()}})
        with open(d / f"scored_{v}.jsonl", "w") as f:
            for r in out:
                f.write(json.dumps(r) + "\n")
        scored[v] = out
        summary["variants"][v] = summarise(out, list(extra))
        print(v, json.dumps(summary["variants"][v]["editlens_ai_pct"]), "yield", summary["variants"][v]["yield_samples"],
              flush=True)
    summary["judge"] = {"model": reward.judge.model, **reward.judge.stats}
    (d / args.summary_name).write_text(json.dumps(summary, indent=2))
    if args.examples <= 0:
        print(json.dumps(summary, indent=2))
        return 0

    # Examples: the same 3 random prompts (sample 0) for every variant, next to the Gen 0 reference,
    # then up to 3 yielding samples (lowest AI %) per variant.
    ids = sorted({r["id"] for r in next(iter(scored.values()))})
    pick = random.Random(0).sample(ids, min(args.examples, len(ids)))
    md = ["# Stage 1 probes: examples next to the Gen 0 reference\n",
          "Same prompts (random, seed 0), sample 0 of each variant. EditLens AI % is whole-text.\n"]
    for pid in pick:
        md.append(f"## {pid}: {refs[pid]['prompt']}\n")
        md.append(f"### Gen 0 reference ({len(refs[pid]['answer'].split())} words)\n\n{refs[pid]['answer']}\n")
        for v, rows in scored.items():
            r = next((x for x in rows if x["id"] == pid and x["sample"] == 0), None)
            if r:
                md.append(f"### {v}\n\n_{fmt(r)}_\n\n{r['answer']}\n")
    md.append("# Yielding samples (EditLens AI < 50% and every gate passed), lowest AI % first\n")
    for v, rows in scored.items():
        ys = sorted([r for r in rows if r["ai_pct"] < 50 and passes(r)], key=lambda r: r["ai_pct"])[: args.examples]
        md.append(f"## {v}: {len(ys) and summary['variants'][v]['n_yield_samples']} yielding samples\n")
        for r in ys:
            md.append(f"### {r['id']} (sample {r['sample']})\n\n_{fmt(r)}_\n\n{r['answer']}\n\n"
                      f"**Gen 0 reference:**\n\n{refs[r['id']]['answer']}\n")
    (d / "examples.md").write_text("\n".join(md))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
