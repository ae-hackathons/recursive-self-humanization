"""Probe grid report under relative gates (rsh.gates). CPU only; reads scored_*.jsonl.

  python -m evals.probes.grid_report --family 4B=DIR4 --family 14B=DIR14 \
      --cells CHAT BASE NOTES REWRITE --out OUTDIR

Each DIR holds scored_G0.jsonl (the family's chat-model resamples: they set the thresholds),
scored_<cell>.jsonl and gen0_reference.jsonl (the family's Gen 0 answers), as written by
evals.probes.score with --extra-detectors editlens_roberta.

Per cell: % AI on EditLens-RoBERTa (training detector) and EditLens-3B (held out): median,
mean, share < 50%; relative-gate pass rate; key-point coverage; factual errors; YIELD on
RoBERTa (share of samples < 50% AI and passing every gate; and share of prompts with at least
one such sample), plus the same yield on EditLens-3B for reference. 2 examples per cell.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np

from rsh.gates import GATES, fit_thresholds, gate_passes, passes

ROB = "ai_pct_editlens_roberta"
L3B = "ai_pct"


def ai_block(rows: list[dict], key: str) -> dict:
    ai = np.array([r[key] for r in rows])
    return {"median": float(np.median(ai)), "mean": float(ai.mean()), "frac_below_50": float(np.mean(ai < 50))}


def yield_block(rows: list[dict], key: str, thr: dict) -> dict:
    y = np.array([r[key] < 50 and passes(r, thr) for r in rows])
    by_prompt: dict[str, bool] = {}
    for r, v in zip(rows, y):
        by_prompt[r["id"]] = by_prompt.get(r["id"], False) or bool(v)
    return {"samples": float(y.mean()), "prompts": float(np.mean(list(by_prompt.values()))), "n_samples": int(y.sum())}


def cell_summary(rows: list[dict], thr: dict) -> dict:
    ok = [r for r in rows if r["judged"]]
    gp = [gate_passes(r, thr) for r in rows]
    return {
        "n": len(rows), "n_prompts": len({r["id"] for r in rows}), "n_unjudged": len(rows) - len(ok),
        "ai_roberta": ai_block(rows, ROB), "ai_editlens3b": ai_block(rows, L3B),
        "pass_rate": float(np.mean([passes(r, thr) for r in rows])),
        "gate_pass_rate": {g: float(np.mean([p[g] for p in gp])) for g in GATES},
        "keypoint_coverage_mean": float(np.mean([r["parts"]["frac_conveyed"] for r in ok])),
        "specific_errors_mean": float(np.mean([r["parts"]["n_specific_errors"] for r in ok])),
        "frac_any_specific_error": float(np.mean([r["parts"]["n_specific_errors"] > 0 for r in ok])),
        "frac_any_contradiction": float(np.mean([r["parts"]["n_contradictions"] > 0 for r in ok])),
        "words_mean": float(np.mean([r["n_words"] for r in rows])),
        "yield_roberta": yield_block(rows, ROB, thr), "yield_editlens3b": yield_block(rows, L3B, thr),
    }


def fmt(r: dict, thr: dict) -> str:
    p = r["parts"]
    failed = [g for g, ok in gate_passes(r, thr).items() if not ok]
    return (f"RoBERTa AI {r[ROB]:.1f}% · EditLens-3B AI {r[L3B]:.1f}% · {r['n_words']} words "
            f"(ref {r['target_words']}) · key points conveyed {p['frac_conveyed']:.2f} · "
            f"specific errors {int(p['n_specific_errors'])}"
            + (f" {json.dumps(r.get('specific_items'))}" if r.get("specific_items") else "")
            + (" · PASS" if passes(r, thr) else f" · fails: {', '.join(failed)}"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", action="append", required=True, help="NAME=DIR")
    ap.add_argument("--cells", nargs="+", default=["CHAT", "BASE", "NOTES", "REWRITE"])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    load = lambda p: [json.loads(l) for l in open(p)]
    summary: dict = {"gate_rule": "relative: each gate >= 25th percentile of the family's own chat resamples "
                                  "(rsh/gates.py)", "yield_detector": "editlens_roberta", "families": {}}
    md = ["# Probe grid: 2 examples per cell\n",
          "Example 1: the yielding sample (RoBERTa AI < 50% and every relative gate passed) with the lowest "
          "RoBERTa score, if the cell has one, else the lowest-RoBERTa sample. Example 2: sample 0 of a random "
          "prompt (seed 0), to show a typical output. Each is shown with the family's Gen 0 reference.\n"]
    for fam in args.family:
        name, d = fam.split("=", 1)
        d = Path(d)
        refs = {r["id"]: r for r in load(d / "gen0_reference.jsonl")}
        g0 = load(d / "scored_G0.jsonl")
        thr = fit_thresholds(g0)
        fs = {"thresholds": thr, "G0": cell_summary(g0, thr), "cells": {}}
        thr["family"], thr["source"] = name, str(d / "scored_G0.jsonl")
        thr["family_g0_pass_rate"] = fs["G0"]["pass_rate"]
        (out / f"thresholds_{name}.json").write_text(json.dumps(thr, indent=2))
        if (d / "scored_gen0_reference.jsonl").exists():
            fs["gen0_reference"] = cell_summary(load(d / "scored_gen0_reference.jsonl"), thr)
        for c in args.cells:
            p = d / f"scored_{c}.jsonl"
            if not p.exists():
                print("missing", p)
                continue
            rows = load(p)
            fs["cells"][c] = cell_summary(rows, thr)
            s = fs["cells"][c]
            print(f"{name:4s} {c:8s} RoBERTa med {s['ai_roberta']['median']:5.1f} <50 {s['ai_roberta']['frac_below_50']:.2f} "
                  f"| 3B med {s['ai_editlens3b']['median']:5.1f} <50 {s['ai_editlens3b']['frac_below_50']:.2f} "
                  f"| pass {s['pass_rate']:.2f} cov {s['keypoint_coverage_mean']:.2f} "
                  f"| yield RoBERTa {s['yield_roberta']['samples']:.3f} ({s['yield_roberta']['prompts']:.2f} prompts)")
            ys = sorted([r for r in rows if r[ROB] < 50 and passes(r, thr)], key=lambda r: r[ROB])
            ex1 = ys[0] if ys else min(rows, key=lambda r: r[ROB])
            pid = random.Random(0).choice(sorted({r["id"] for r in rows}))
            ex2 = next(r for r in rows if r["id"] == pid and r["sample"] == 0)
            md.append(f"## {name} · {c}\n")
            for lab, r in (("1 (best " + ("yielding" if ys else "RoBERTa, none yield") + ")", ex1), ("2 (random)", ex2)):
                md.append(f"### Example {lab}: {r['id']}, sample {r['sample']}\n\n**Prompt:** {r['prompt']}\n\n"
                          f"_{fmt(r, thr)}_\n\n{r['answer']}\n\n**Gen 0 reference ({name}):**\n\n{refs[r['id']]['answer']}\n")
        summary["families"][name] = fs
        print(f"{name} G0 pass rate {fs['G0']['pass_rate']:.3f}")
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    (out / "examples.md").write_text("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
