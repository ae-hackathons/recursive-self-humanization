"""Thinking OFF vs ON, side by side (jobs/thinking_test.sbatch, part 1 and gates).

For each model, a thinking-OFF and a thinking-ON standalone-eval dir (results/standalone/<name>_<job>). Detectors
score the FINAL ANSWER only (the <think> block is stripped at generation; evals/thinking.py). Reports per condition:
RoBERTa and EditLens-3B % AI (median, mean, share < 50%) and the share < 50% on both, full length and length-matched
(vs the Gen 0 reference, evals.probes.length_matched); answer words, reasoning words, empty answers (cut off while
thinking), leaked think tags; gate pass vs 14B Gen 0 (relative gates, strict 90-115% and loose +-30% length bands),
key-point coverage and factual-error rate. Empty answers count as not human and not passing.

  python -m evals.thinking_compare --pair "14B Gen 0=OFF_DIR:ON_DIR" ... --out results/thinking/part1.json
"""
from __future__ import annotations

import argparse
import glob
import json
import re
from pathlib import Path

import numpy as np


def stats(x: np.ndarray) -> dict:
    return {"median": float(np.median(x)), "mean": float(np.mean(x)), "share_lt50": float(np.mean(x < 50))}


def cond(d: str) -> dict:
    sf = [f for f in glob.glob(f"{d}/scored_*.jsonl") if not re.search(r"scored_(G0|gen0_reference)\.jsonl$", f)][0]
    rows = [json.loads(l) for l in open(sf)]
    lm = {(r["id"], r["sample"]): r for r in map(json.loads, open(glob.glob(f"{d}/length_matched_*.jsonl")[0]))}
    empty = np.array([not r["answer"].strip() for r in rows])
    rob = np.array([100.0 if e else r["ai_pct_editlens_roberta"] for r, e in zip(rows, empty)])
    l3 = np.array([100.0 if e else r["ai_pct"] for r, e in zip(rows, empty)])
    rob_lm = np.array([100.0 if e else lm[(r["id"], r["sample"])]["roberta_lm"] for r, e in zip(rows, empty)])
    l3_lm = np.array([100.0 if e else lm[(r["id"], r["sample"])]["editlens3b_lm"] for r, e in zip(rows, empty)])
    v = next(iter(json.load(open(f"{d}/summary.json"))["variants"].values()))
    out = {
        "dir": d, "n": len(rows), "n_empty_answer": int(empty.sum()),
        "think_leak": int(sum(bool(r.get("think_leak")) for r in rows)),
        "cut_off_while_thinking": int(sum(r.get("think_closed") is False for r in rows)),
        "finish_length": int(sum(r.get("finish_reason") == "length" for r in rows)),
        "answer_words_mean": float(np.mean([r["n_words"] for r in rows])),
        "answer_words_median": float(np.median([r["n_words"] for r in rows])),
        "reasoning_words_mean": float(np.mean([r.get("n_reasoning_words", 0) for r in rows])),
        "reasoning_words_median": float(np.median([r.get("n_reasoning_words", 0) for r in rows])),
        "full": {"roberta": stats(rob), "editlens3b": stats(l3), "share_lt50_both": float(np.mean((rob < 50) & (l3 < 50)))},
        "length_matched": {"roberta": stats(rob_lm), "editlens3b": stats(l3_lm),
                           "share_lt50_both": float(np.mean((rob_lm < 50) & (l3_lm < 50)))},
        "keypoint_coverage": v["keypoint_coverage_mean"], "factual_error_rate": 100 * v["frac_any_factual_error"],
    }
    for k, f in (("gate_pass_strict", "extras.json"), ("gate_pass_loose", "extras_loose.json")):
        p = Path(d) / f
        if p.exists():
            out[k] = json.load(open(p))["pass_rate"]
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", action="append", required=True, help='"label=OFF_DIR:ON_DIR"')
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = {}
    for p in a.pair:
        label, dirs = p.split("=", 1)
        off, on = dirs.split(":")
        res[label] = {"off": cond(off), "on": cond(on)}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    pct = lambda x: f"{100 * x:.1f}%"
    lines = ["| Model | Thinking | Both < 50% (full / LM) | RoBERTa median / mean / < 50% | EditLens-3B median / mean / < 50% "
             "| RoBERTa < 50% LM | 3B < 50% LM | Answer words | Reasoning words | Empty / leaks | Gate pass strict / loose "
             "| Coverage | Factual err |", "|" + "---|" * 13]
    for label, r in res.items():
        for c in ("off", "on"):
            m = r[c]
            f, lm = m["full"], m["length_matched"]
            lines.append(
                f"| {label} | {c.upper()} | {pct(f['share_lt50_both'])} / {pct(lm['share_lt50_both'])} "
                f"| {f['roberta']['median']:.1f} / {f['roberta']['mean']:.1f} / {pct(f['roberta']['share_lt50'])} "
                f"| {f['editlens3b']['median']:.1f} / {f['editlens3b']['mean']:.1f} / {pct(f['editlens3b']['share_lt50'])} "
                f"| {pct(lm['roberta']['share_lt50'])} | {pct(lm['editlens3b']['share_lt50'])} "
                f"| {m['answer_words_mean']:.0f} | {m['reasoning_words_mean']:.0f} | {m['n_empty_answer']} / {m['think_leak']} "
                f"| {pct(m.get('gate_pass_strict', float('nan')))} / {pct(m.get('gate_pass_loose', float('nan')))} "
                f"| {m['keypoint_coverage']:.2f} | {m['factual_error_rate']:.1f}% |")
    Path(a.out).with_suffix(".md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
