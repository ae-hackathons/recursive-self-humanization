"""Figure for "Why humanness fell after step 50" (docs/summary_2026-12-10_morning.md), from drop_diagnosis.json.

  python evals/drop_figure.py docs/figures/grpo14/drop_diagnosis.json docs/figures/grpo14/drop_diagnosis.png
"""
import json
import math
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"


def h_log(h, floor=-6.0):
    lg = math.log10(max(h, 10 ** (floor - 1)))
    return (min(0.0, max(floor, lg)) - floor) / -floor


def style(ax, title):
    ax.set_title(title, loc="left", fontsize=10, color=TXT)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(TXT2)
    ax.tick_params(colors=TXT2, labelsize=8)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def main():
    d = json.load(open(sys.argv[1]))
    tl = d["training_log"]["humanization"]
    ho = d["heldout"]["humanization"]
    fig, axs = plt.subplots(1, 3, figsize=(13.5, 4.0), dpi=160)

    # A: training rollouts vs held out
    ax = axs[0]
    style(ax, "A. Training rollouts vs held-out answers")
    xs = [r["global_step"] for r in tl]
    ax.plot(xs, [r["human_score_mean"] for r in tl], color=BLUE, lw=2, marker="o", ms=4,
            label="training rollouts: mean human prob. (both detectors, T 1.1)")
    steps = {"start": 0, "step50": 50, "step100": 100}
    for key, col, lab, off in (("rob", ORANGE, "held out: share human, RoBERTa", -3),
                               ("l3", AQUA, "held out: share human, EditLens-3B", 0),
                               ("both", YELLOW, "held out: share human, both", 3)):
        xx, yy, lo, hi = [], [], [], []
        name = {"rob": "roberta_lt50", "l3": "editlens3b_lt50", "both": "both_lt50"}[key]
        for s, x in steps.items():
            if s not in ho:
                continue
            y = ho[s]["detectors"][name]
            xx.append(x + off); yy.append(y)
            p = ho[s].get("paired_vs_start", {}).get(key)
            lo.append(0); hi.append(0)
        ax.plot(xx, yy, color=col, lw=2, marker="s", ms=5, label=lab)
    ax.set_xlabel("global GRPO step", fontsize=8, color=TXT2)
    ax.set_ylim(0, 1.02)
    ax.axvline(50, color=TXT2, lw=0.8, ls=":")
    ax.text(51, 0.03, "relaunch", fontsize=7, color=TXT2)
    ax.legend(fontsize=6.5, frameon=False, loc="center right")

    # B: within-group spread, detector term vs reward
    ax = axs[1]
    style(ax, "B. Within-group spread (std): detector term vs reward")
    ax.plot(xs, [r["trl_reward_std_within_group"] for r in tl], color=BLUE, lw=2, marker="o", ms=4,
            label="training: reward std within group (TRL)")
    ax.plot(xs, [r["detector_term_std_upper_bound"] for r in tl], color=ORANGE, lw=2, marker="o", ms=4,
            label="training: upper bound on detector-term std")
    gx = [steps[s] for s in steps if s in ho]
    ax.plot(gx, [ho[s]["groups"]["gate_term_sd_mean"] for s in steps if s in ho], color=AQUA, lw=2, marker="s", ms=5,
            label="held out (8/prompt): gate-term std")
    ax.plot(gx, [ho[s]["groups"]["detector_term_sd_mean"] for s in steps if s in ho], color=YELLOW, lw=2, marker="s",
            ms=5, label="held out (8/prompt): detector-term std")
    ax.set_xlabel("global GRPO step", fontsize=8, color=TXT2)
    ax.set_ylim(0, 0.5)
    ax.legend(fontsize=6.5, frameon=False, loc="upper right")

    # C: reward's detector term when RoBERTa is already fooled
    ax = axs[2]
    style(ax, "C. Detector term h_log(mean human prob.)")
    e = [i / 100 for i in range(101)]
    for rob, col, lab in ((0.04, BLUE, "RoBERTa AI prob. 0.04 (step-100 median)"), (0.5, ORANGE, "RoBERTa AI prob. 0.5"),
                          (0.99, AQUA, "RoBERTa AI prob. 0.99")):
        ax.plot([100 * x for x in e], [h_log(1 - (rob + x) / 2) for x in e], color=col, lw=2, label=lab)
    ax.set_xlabel("EditLens-3B AI probability (%)", fontsize=8, color=TXT2)
    ax.set_ylim(0.5, 1.01)
    ax.legend(fontsize=6.5, frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(sys.argv[2], facecolor="white")


if __name__ == "__main__":
    main()
