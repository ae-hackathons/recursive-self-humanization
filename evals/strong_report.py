"""Curves and tables for a strong run: EditLens AI % (whole text, windowed), reward, gates,
KL, length, and boost counts, from <run>/pilot_log.jsonl and <run>/boost_log.jsonl.

  python evals/strong_report.py --run ~/retreat-2026/checkpoints/strong/<job> --out docs/figures/strong_<job>
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    run, out = Path(args.run).expanduser(), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    logs = [json.loads(l) for l in open(run / "pilot_log.jsonl")]
    boosts = [json.loads(l) for l in open(run / "boost_log.jsonl")] if (run / "boost_log.jsonl").exists() else []
    cols = ["step", "minutes", "reward", "h_log", "ai_pct_full_median", "ai_pct_full_mean", "ai_pct_win_median",
            "ai_pct_win_mean", "quality_gate", "surface_gate", "length_gate", "completeness_gate", "filler_gate",
            "factual_gate", "non_latin_gate", "words", "kl", "n_unjudged", "judge_cost_usd"]
    with open(out / "curves.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for l in logs:
            w.writerow([l.get(c) for c in cols])
    if boosts:
        with open(out / "boosts.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(boosts[0]))
            w.writeheader()
            w.writerows(boosts)
    s = [l["step"] for l in logs]
    fig, ax = plt.subplots(2, 3, figsize=(15, 8))
    panels = [
        ("EditLens AI % (median)", [("ai_pct_full_median", "whole text"), ("ai_pct_win_median", "64-word windows")]),
        ("reward / h_log", [("reward", "reward"), ("h_log", "h_log (windowed)")]),
        ("quality gates", [("quality_gate", "quality"), ("length_gate", "length"),
                           ("completeness_gate", "completeness"), ("surface_gate", "surface")]),
        ("KL to base (per token)", [("kl", "kl")]),
        ("mean words", [("words", "words")]),
        ("EditLens AI % (mean)", [("ai_pct_full_mean", "whole text"), ("ai_pct_win_mean", "windows")]),
    ]
    for a, (title, series) in zip(ax.flat, panels):
        for k, lab in series:
            a.plot(s, [l.get(k) for l in logs], marker="o", ms=3, label=lab)
        for b in boosts:
            a.axvline(b["step"], color="grey", ls=":", lw=0.8)
        a.set_title(title)
        a.set_xlabel("step")
        a.legend(fontsize=8)
    ax[0, 0].axhline(50, color="red", lw=0.8, ls="--")
    fig.suptitle(f"{run.name}: dotted lines = self-humanization boosts")
    fig.tight_layout()
    fig.savefig(out / "curves.png", dpi=110)
    for name in ("config.json", "abort.json", "done.json"):
        if (run / name).exists():
            shutil.copy(run / name, out / name)
    shutil.copy(run / "pilot_log.jsonl", out / "train_log.jsonl")
    if boosts:
        shutil.copy(run / "boost_log.jsonl", out / "boost_log.jsonl")
    print(f"{len(logs)} log windows, {len(boosts)} boosts -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
