"""Pilot report: curves from pilot_log.jsonl and samples at the first and last log.

  python evals/pilot_report.py --run ~/retreat-2026/checkpoints/pilot/<job> --out docs/figures/pilot_<job>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PANELS = [
    ("Reward and h_log", ["reward", "h_log"]),
    ("Quality and surface gates", ["quality_gate", "surface_gate"]),
    ("Judge-based gates", ["completeness_gate", "filler_gate", "judge_ending_gate", "factual_gate"]),
    ("Other gates", ["length_gate", "ending_gate", "typo_gate", "non_ascii_gate", "invisible_gate"]),
    ("Raw EditLens human score (mean, median)", ["human_score", "human_score_median"]),
    ("KL to base (per token)", ["kl"]),
    ("Length (words)", ["words"]),
    ("Judge counts", ["n_missing", "n_filler", "n_judge_factual", "n_contradictions"]),
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gen0-words", type=float, default=244.01)
    args = ap.parse_args()
    run, out = Path(args.run), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    logs = [json.loads(line) for line in open(run / "pilot_log.jsonl")]
    steps = [entry["step"] for entry in logs]

    fig, axes = plt.subplots(4, 2, figsize=(12, 13))
    for ax, (title, keys) in zip(axes.flat, PANELS):
        for k in keys:
            ax.plot(steps, [entry.get(k, float("nan")) for entry in logs], marker="o", label=k)
        if keys == ["words"]:
            ax.axhline(args.gen0_words, color="grey", ls="--", label="Gen 0 mean")
        ax.set_title(title)
        ax.set_xlabel("step")
        ax.legend(fontsize=7)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "curves.png", dpi=110)

    keep = ["step", "minutes", "reward", "h_log", "human_score", "human_score_median", "quality_gate",
            "surface_gate", "length_gate", "completeness_gate", "filler_gate", "factual_gate", "kl", "words",
            "n_missing", "n_filler", "n_judge_factual", "n_unjudged", "judge_cost_usd"]
    with open(out / "curves.csv", "w") as f:
        f.write(",".join(keep) + "\n")
        for entry in logs:
            f.write(",".join(f"{entry.get(k, '')}" for k in keep) + "\n")

    md = [f"# Pilot {run.name}: samples at the first and last log\n"]
    for label, entry in (("First log", logs[0]), ("Last log", logs[-1])):
        md.append(f"## {label} (step {entry['step']}): mean reward {entry['reward']:.3f}, h_log {entry['h_log']:.3f}, "
                  f"quality {entry['quality_gate']:.3f}, words {entry['words']:.0f}, KL {entry['kl']:.4f}\n")
        for s in entry["samples"]:
            md.append(f"**{s['id']}**, reward {s['reward']:.3f}, human_score {s['human_score']:.4f}, "
                      f"quality {s['quality_gate']:.2f}\n\n{s['completion']}\n")
    (out / "samples.md").write_text("\n".join(md))
    abort = run / "abort.json"
    summary = {"n_logs": len(logs), "first": {k: logs[0].get(k) for k in keep},
               "last": {k: logs[-1].get(k) for k in keep},
               "abort": json.loads(abort.read_text()) if abort.exists() else None,
               "judge_cost_usd_total": sum(entry.get("judge_cost_usd", 0.0) for entry in logs)}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
