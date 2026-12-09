"""Benchmarks with 95% bootstrap CIs, and the paired difference vs Gen 0 (same items).

Reads lm-eval --log_samples output (jobs/bench_full.sbatch): GSM8K full test set (1,319; flexible-extract),
IFEval (500; prompt-level strict), MMLU-Pro (36 per subject x 14 = 504; custom-extract). Items are matched by
(task, doc_id); percentile bootstrap over items, 5,000 resamples, seed 0.
Gate readings for each benchmark:
  plain        failed if the drop vs Gen 0 > 2 points
  noise-aware  failed only if the drop > 2 points AND the 95% CI of the paired difference excludes zero

  python -m evals.capability.bench_ci --model DIR --gen0 GEN0_DIR --out ci.json   (DIR = results/bench_full/NAME)
"""
from __future__ import annotations

import argparse
import glob
import json

import numpy as np

SPEC = {"GSM8K": ("gsm8k", "flexible-extract", "exact_match"), "IFEval": ("ifeval", "none", "prompt_level_strict_acc"),
        "MMLU-Pro": ("mmlu_pro", "custom-extract", "exact_match")}


def items(d: str) -> dict[str, dict]:
    out = {k: {} for k in SPEC}
    for f in glob.glob(f"{d}/**/samples_*.jsonl", recursive=True):
        task = f.split("samples_", 1)[1].rsplit("_20", 1)[0]
        for bench, (prefix, filt, metric) in SPEC.items():
            if not task.startswith(prefix):
                continue
            for l in open(f):
                r = json.loads(l)
                if r.get("filter", filt) == filt and metric in r:
                    out[bench][(task, r["doc_id"])] = float(r[metric])
    return out


def boot(x: np.ndarray, rng, n=5000) -> list[float]:
    idx = rng.integers(0, len(x), (n, len(x)))
    m = x[idx].mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--gen0", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    m = items(a.model)
    g = items(a.gen0) if a.gen0 else None
    res = {"model": a.model, "gen0": a.gen0, "benchmarks": {}}
    for b in SPEC:
        x = np.array(list(m[b].values()))
        r = {"n": len(x), "acc": 100 * float(x.mean()) if len(x) else None,
             "ci95": [100 * v for v in boot(x, rng)] if len(x) else None}
        if g:
            keys = sorted(set(m[b]) & set(g[b]))
            d = np.array([m[b][k] - g[b][k] for k in keys])
            ci = [100 * v for v in boot(d, rng)]
            drop = -100 * float(d.mean())
            r.update(n_paired=len(keys), gen0_acc=100 * float(np.mean([g[b][k] for k in keys])),
                     diff_vs_gen0=100 * float(d.mean()), diff_ci95=ci, drop_pts=drop,
                     fail_plain=drop > 2, fail_noise_aware=drop > 2 and (ci[1] < 0 or ci[0] > 0))
        res["benchmarks"][b] = r
    if g:
        res["gate_plain_passes"] = not any(v["fail_plain"] for v in res["benchmarks"].values())
        res["gate_noise_aware_passes"] = not any(v["fail_noise_aware"] for v in res["benchmarks"].values())
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
