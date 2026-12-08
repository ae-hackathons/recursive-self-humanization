"""Score answer files (Gen 0 resample, pilot checkpoints) on held-out prompts with the full reward.

Reports per file: h_log, raw human score, each gate, length, judge counts, and the share
of answers containing non-Latin-script letters (e.g. CJK code-switching), plus 5 samples.

  python evals/checkpoint_eval.py --gen0 gen0_scored.jsonl --answers name=path ... --out DIR
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import unicodedata
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evals.reward_perturbation import apply_overrides, load_cfg  # noqa: E402
from rsh.reward import build_reward  # noqa: E402

GATES = ["length_gate", "ending_gate", "completeness_gate", "filler_gate", "judge_ending_gate", "factual_gate",
         "invisible_gate", "non_ascii_gate", "typo_gate", "non_latin_gate"]


def non_latin_letters(text: str) -> int:
    n = 0
    for ch in text:
        if ch.isalpha() and ord(ch) > 127:
            name = unicodedata.name(ch, "")
            if "LATIN" not in name:
                n += 1
    return n


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen0", required=True)
    ap.add_argument("--answers", nargs="+", required=True, help="name=path pairs")
    ap.add_argument("--out", required=True)
    ap.add_argument("--calibration", default=None)
    ap.add_argument("--reward-override", action="append", default=[])
    args = ap.parse_args()
    refs = {r["id"]: r for r in map(json.loads, open(args.gen0))}
    cfg = apply_overrides(load_cfg(args.calibration), args.reward_override)
    cfg.judge_cascade = False   # evals judge every sample
    reward = build_reward(args.gen0, cfg=cfg)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    summary, md = {}, ["# Held-out eval prompts: answers by checkpoint\n"]
    for spec in args.answers:
        name, path = spec.split("=", 1)
        rows = [r for r in map(json.loads, open(path)) if r["id"] in refs]
        res = reward([r["prompt"] for r in rows], [r["answer"] for r in rows], [refs[r["id"]]["answer"] for r in rows])
        ok = [(r, x) for r, x in zip(rows, res) if x.judged]
        nl = [non_latin_letters(r["answer"]) for r in rows]
        ai_full = 100 * np.array([1 - x.parts.get("human_score_full", x.human_score) for x in res])
        ai_win = 100 * np.array([1 - x.human_score for x in res])
        summary[name] = {
            "n": len(rows), "n_unjudged": len(rows) - len(ok),
            "editlens_ai_pct_full": {"median": float(np.median(ai_full)), "mean": float(ai_full.mean()),
                                     "frac_below_50": float(np.mean(ai_full < 50))},
            "editlens_ai_pct_window": {"median": float(np.median(ai_win)), "mean": float(ai_win.mean()),
                                       "frac_below_50": float(np.mean(ai_win < 50))},
            "frac_pass_all_gates_q09": float(np.mean([x.quality_gate >= 0.9 and x.surface_gate >= 1 for _, x in ok])),
            "surface_gate_mean": float(np.mean([x.surface_gate for x in res])),
            "reward_mean": float(np.mean([x.reward for _, x in ok])),
            "h_log_mean": float(np.mean([x.h_log for x in res])),
            "human_score_mean": float(np.mean([x.human_score for x in res])),
            "human_score_median": float(np.median([x.human_score for x in res])),
            "frac_human_score_ge_0.1": float(np.mean([x.human_score >= 0.1 for x in res])),
            "quality_gate_mean": float(np.mean([x.quality_gate for _, x in ok])),
            "quality_gate_median": float(np.median([x.quality_gate for _, x in ok])),
            "gates_mean": {g: float(np.mean([x.parts[g] for _, x in ok if g in x.parts])) for g in GATES},
            "words_mean": float(np.mean([len(r["answer"].split()) for r in rows])),
            "n_missing_mean": float(np.mean([x.parts.get("n_missing", 0) for _, x in ok])),
            "n_filler_mean": float(np.mean([x.parts.get("n_filler", 0) for _, x in ok])),
            "n_judge_factual_mean": float(np.mean([x.parts.get("n_judge_factual", 0) for _, x in ok])),
            "frac_with_non_latin_letters": float(np.mean([n > 0 for n in nl])),
            "human_score_mean_with_non_latin": float(np.mean([x.human_score for x, n in zip(res, nl) if n > 0]))
            if any(nl) else None,
        }
        with open(out / f"{name}_rows.jsonl", "w") as f:
            for r, x, n in zip(rows, res, nl):
                f.write(json.dumps({"id": r["id"], "answer": r["answer"], "non_latin_letters": n,
                                    "reward": x.reward, "judged": x.judged, "h_log": x.h_log,
                                    "human_score": x.human_score, "quality_gate": x.quality_gate,
                                    "parts": x.parts}) + "\n")
        md.append(f"## {name}\n")
        for r, x in random.Random(0).sample(ok, min(5, len(ok))):
            md.append(f"**{r['id']}**: reward {x.reward:.3f}, EditLens AI "
                      f"{100 * (1 - x.parts.get('human_score_full', x.human_score)):.1f}% (whole text), quality "
                      f"{x.quality_gate:.2f}, words {len(r['answer'].split())}\n\n{r['answer']}\n")
    summary["judge"] = {"model": reward.judge.model, **reward.judge.stats}
    summary["reward_config"] = __import__("dataclasses").asdict(cfg)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    (out / "samples.md").write_text("\n".join(md))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
