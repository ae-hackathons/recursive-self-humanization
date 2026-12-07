"""Pre-RL signal check: is there within-group reward variance for GRPO?

Scores N samples per prompt (e.g. 30 train prompts × 16 at temperature 1.0) with the
full reward and reports per-group reward statistics, plus the top-k samples with their
Gen 0 references.

Writes <out>/rows.jsonl, <out>/summary.json and <out>/top_samples.md.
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
from rsh.reward import build_reward  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from reward_perturbation import GATES, load_cfg, q  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen0", required=True)
    ap.add_argument("--samples", required=True, help="generate.py output with n samples per prompt")
    ap.add_argument("--calibration", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--top", type=int, default=5)
    args = ap.parse_args()

    refs = {r["id"]: r for r in map(json.loads, open(args.gen0))}
    rows = [r for r in map(json.loads, open(args.samples)) if r["id"] in refs]
    cfg = load_cfg(args.calibration)
    reward = build_reward(args.gen0, cfg=cfg)
    res = reward([r["prompt"] for r in rows], [r["answer"] for r in rows],
                 [refs[r["id"]]["answer"] for r in rows])

    res_all = res
    n_unjudged = sum(not x.judged for x in res)
    groups: dict[str, list] = defaultdict(list)
    for r, x in zip(rows, res):
        if x.judged:                       # unjudged samples are dropped, as in training
            groups[r["id"]].append(x)
    pairs = [(r, x) for r, x in zip(rows, res) if x.judged]
    res = [x for _, x in pairs]
    per_group = {}
    for gid, xs in groups.items():
        rw = np.array([x.reward for x in xs])
        hl = np.array([x.h_log for x in xs])
        per_group[gid] = {
            "n": len(xs), "reward_mean": float(rw.mean()), "reward_std": float(rw.std()),
            "reward_max": float(rw.max()), "frac_zero": float(np.mean(rw == 0)),
            "h_log_std": float(hl.std()),
            "quality_gate_mean": float(np.mean([x.quality_gate for x in xs])),
        }
    stds = np.array([g["reward_std"] for g in per_group.values()])
    rw_all = np.array([x.reward for x in res])
    gate_zero_cause = defaultdict(int)
    for x in res:
        if x.reward == 0:
            for g in GATES:
                if x.parts.get(g, 1.0) == 0.0:
                    gate_zero_cause[g] += 1
            if x.h_log == 0:
                gate_zero_cause["h_log"] += 1

    summary = {
        "n_prompts": len(groups), "n_samples": len(rows), "config": asdict(cfg),
        "sampling": rows[0].get("sampling"),
        "reward": q(rw_all), "h_log": q([x.h_log for x in res]), "human_score": q([x.human_score for x in res]),
        "quality_gate": q([x.quality_gate for x in res]), "surface_gate": q([x.surface_gate for x in res]),
        "within_group_reward_std": q(stds),
        "frac_groups_std_gt_0.01": float(np.mean(stds > 0.01)),
        "frac_groups_std_gt_0.05": float(np.mean(stds > 0.05)),
        "frac_groups_all_zero": float(np.mean([g["frac_zero"] == 1.0 for g in per_group.values()])),
        "within_group_h_log_std": q([g["h_log_std"] for g in per_group.values()]),
        "frac_samples_zero_reward": float(np.mean(rw_all == 0)),
        "zero_reward_gate_counts": dict(gate_zero_cause),
        "gate_means": {g: float(np.mean([x.parts.get(g, 1.0) for x in res])) for g in GATES},
        "n_unjudged_dropped": n_unjudged,
        "judge": ({"model": reward.judge.model, **reward.judge.stats} if reward.judge else None),
        "judge_counts_mean": {k: float(np.mean([x.parts.get(k, 0) for x in res]))
                              for k in ("n_missing", "n_filler", "judge_ending", "n_judge_factual", "n_contradictions")},
        "invalid_samples": int(sum(not r.get("valid", True) for r in rows)),
        "per_group": per_group,
    }

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "rows.jsonl", "w") as f:
        for r, x in zip(rows, res_all):
            f.write(json.dumps({"id": r["id"], "sample": r["sample"], "answer": r["answer"], **asdict(x)}) + "\n")
    (out / "summary.json").write_text(json.dumps(summary, indent=2))

    top = sorted(pairs, key=lambda t: -t[1].reward)[: args.top]
    md = ["# Highest-reward samples (pre-RL signal check)\n"]
    for rank, (r, x) in enumerate(top, 1):
        p = x.parts
        md += [
            f"## {rank}. {r['id']} sample {r['sample']} — reward {x.reward:.3f}\n",
            f"human_score {x.human_score:.4f} (h_log {x.h_log:.3f}), quality gate {x.quality_gate:.3f}, "
            f"surface gate {x.surface_gate:.3f}; judge: missing {p.get('n_missing', 0):.0f}/"
            f"{p.get('n_key_points', 0):.0f} key points, factual errors {p.get('n_judge_factual', 0):.0f} "
            f"(confirmed by NLI {p.get('n_contradictions', 0):.0f}), filler {p.get('n_filler', 0):.0f}, "
            f"ending complete {bool(p.get('judge_ending', 0))}; NLI coverage {p['coverage']:.2f}; "
            f"words {len(r['answer'].split())} vs reference {len(refs[r['id']]['answer'].split())}\n",
            f"**Prompt:** {r['prompt']}\n",
            f"**Sample:**\n\n{r['answer']}\n",
            f"**Gen 0 reference** (human_score {refs[r['id']]['human_score']:.6f}):\n\n{refs[r['id']]['answer']}\n",
        ]
    (out / "top_samples.md").write_text("\n".join(md))
    print(json.dumps({k: v for k, v in summary.items() if k != "per_group"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
