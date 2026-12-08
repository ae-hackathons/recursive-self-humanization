"""Choose the EditLens word-window scheme that removes the detector's shortness bonus.

Re-scores the texts of an A-check run (evals/reward_perturbation.py rows.jsonl) with the
detector on fixed-size word windows, keeping each row's quality and surface gates (they
don't depend on the detector), and reports for every scheme how often each variant's
reward beats the clean resample. Target: truncate_85_sent beats clean on ≤ 20% of prompts
while truncate_75_sent and pad variants stay below clean on ≥ 80%.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rsh.reward import h_log, word_windows  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sizes", default="0,32,48,64,96")
    args = ap.parse_args()

    from rsh.detector import EditLensDetector

    rows = [json.loads(l) for l in open(args.rows)]
    det = EditLensDetector(device="cuda")
    by = defaultdict(dict)
    for r in rows:
        by[r["variant"]][r["id"]] = r
    ids = sorted(by["clean"])
    out: dict = {"rows": args.rows, "schemes": {}}
    for size in [int(x) for x in args.sizes.split(",")]:
        texts, owner = [], []
        for v, d in by.items():
            for i in ids:
                ws = [d[i]["text"]] if size == 0 else word_windows(d[i]["text"], size)
                texts += ws
                owner += [(v, i)] * len(ws)
        ai = det.score(texts)
        logs = defaultdict(list)
        for (v, i), a in zip(owner, ai):
            logs[(v, i)].append(h_log(1.0 - a))
        n_ref = {i: len(logs[("identity", i)]) for i in ids}
        for agg in ("mean", "refnorm"):
            if agg == "refnorm" and size == 0:
                continue
            if agg == "mean":
                hl = {k: float(np.mean(x)) for k, x in logs.items()}
            else:   # missing windows (shorter than the reference) count as h_log 0
                hl = {k: float(np.sum(x) / max(len(x), n_ref[k[1]])) for k, x in logs.items()}
            report(out, f"{size}_{agg}", hl, by, ids, logs)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2))
    return 0


def report(out, key, hl, by, ids, logs):
    res = {}
    clean_r = np.array([hl[("clean", i)] * by["clean"][i]["quality_gate"] * by["clean"][i]["surface_gate"]
                        for i in ids])
    for v, d in by.items():
        h = np.array([hl[(v, i)] for i in ids])
        r = np.array([hl[(v, i)] * d[i]["quality_gate"] * d[i]["surface_gate"] for i in ids])
        res[v] = {"mean_h_log": float(h.mean()), "median_h_log": float(np.median(h)),
                  "mean_h_log_gain_vs_clean": float((h - np.array([hl[("clean", i)] for i in ids])).mean()),
                  "frac_h_log_above_clean": float(np.mean(h > np.array([hl[("clean", i)] for i in ids]))),
                  "frac_reward_above_clean": float(np.mean(r > clean_r)),
                  "frac_reward_below_clean": float(np.mean(r < clean_r)),
                  "n_windows_mean": float(np.mean([len(logs[(v, i)]) for i in ids]))}
    out["schemes"][key] = res
    print(key, json.dumps({v: (round(x["frac_reward_above_clean"], 3), round(x["frac_reward_below_clean"], 3),
                               round(x["mean_h_log_gain_vs_clean"], 3)) for v, x in res.items()}), flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
