"""Figure: share of held-out samples each detector judges human, per source (evals/pangram_check.py output).

RoBERTa and EditLens-3B: < 50% AI. Pangram 4: prediction_short == "Human". Same 25 samples per source.
  python -m evals.pangram_figure --check check.json --out pangram_check.png
"""
from __future__ import annotations

import argparse
import json

LABELS = {"gen0": "Gen 0\n(4B chat)", "gen1_sft_v1": "Gen 1-SFT v1", "control_sft_v1": "Control-SFT v1",
          "writer_abstract_step0": "Writer pipeline\n(abstract notes)", "runA_step50": "Writer RL on\nRoBERTa, step 50",
          "gen0_4B": "Gen 0\n(4B)", "gen1_sft_v2_R5": "Gen 1-SFT v2\n(4B, R5)", "gen1_sft_v2_hc": "Gen 1-SFT v2-hc\n(4B)",
          "human_4B": "Human-SFT\n(4B)", "self_4B": "Self-SFT\n(4B)", "gen0_14B": "Gen 0\n(14B)",
          "l3_gen1_14B": "Gen 1-SFT\n(14B, writer v2)", "l3_control_14B": "Control-SFT\n(14B, writer v2)"}
SERIES = [("roberta_lt50", "EditLens-RoBERTa (trained against)", "#257de0"),
          ("editlens3b_lt50", "EditLens-3B (held out)", "#f47230"),
          ("pct_label_human", "Pangram 4 (held out)", "#00b894")]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = json.load(open(a.check))
    srcs = [s for s in LABELS if s in d]
    fig, ax = plt.subplots(figsize=(max(10, 1.75 * len(srcs)), 4.6))
    w = 0.26
    for j, (k, lab, col) in enumerate(SERIES):
        xs = [i + (j - 1) * w for i in range(len(srcs))]
        vals = [d[s][k] or 0.0 for s in srcs]
        ax.bar(xs, vals, width=w - 0.02, color=col, label=lab, edgecolor="white", linewidth=1)
        for x, v in zip(xs, vals):
            ax.text(x, v + 1.5, f"{v:.0f}", ha="center", va="bottom", fontsize=8.5, color="#333333")
    ax.set_xticks(range(len(srcs)))
    ax.set_xticklabels([LABELS[s] + f"\n(n={d[s]['n']})" for s in srcs], fontsize=9, color="#333333")
    ax.set_ylim(0, 105)
    ax.set_ylabel("% of samples judged human", color="#333333")
    ax.set_title("Held-out check: same samples, three detectors", loc="left", fontsize=12, color="#111111")
    ax.yaxis.grid(True, color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color("#bbbbbb")
    ax.tick_params(axis="y", colors="#666666", length=0)
    ax.tick_params(axis="x", length=0)
    ax.legend(frameon=False, loc="upper left", fontsize=9)
    fig.text(0.01, 0.01, "RoBERTa / EditLens-3B: < 50% AI. Pangram 4: label 'Human'. Same eval-prompt samples for every "
             f"source. Source: {a.check}.", fontsize=7.5, color="#666666")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(a.out, dpi=170)
    print(a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
