"""Quick benchmarks, thinking ON vs OFF on the same items (jobs/thinking_test.sbatch part 2).

ON = results/bench_full/<name>_think (GSM8K first 300, IFEval first 200, MMLU-Pro first 15 per subject = 210);
OFF = results/bench_full/<name> (full runs, restricted to the same (task, doc_id) items). Accuracy with 95% percentile
bootstrap CIs over items (5,000 resamples, seed 0) and the paired ON - OFF difference. Metrics as evals.capability.bench_ci.

  python -m evals.capability.think_compare --model "14B Gen 0=OFF_DIR:ON_DIR" ... --out results/thinking/bench.json
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from evals.capability.bench_ci import SPEC, boot, items


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    res = {}
    for spec in a.model:
        label, dirs = spec.split("=", 1)
        off_d, on_d = dirs.split(":")
        off, on = items(off_d), items(on_d)
        res[label] = {}
        for b in SPEC:
            keys = sorted(set(on[b]) & set(off[b]))
            x_on = np.array([on[b][k] for k in keys]); x_off = np.array([off[b][k] for k in keys])
            if not len(keys):
                res[label][b] = {"n": 0}
                continue
            res[label][b] = {"n": len(keys), "n_on_only": len(set(on[b]) - set(off[b])),
                             "off_acc": 100 * float(x_off.mean()), "off_ci95": [100 * v for v in boot(x_off, rng)],
                             "on_acc": 100 * float(x_on.mean()), "on_ci95": [100 * v for v in boot(x_on, rng)],
                             "diff_on_minus_off": 100 * float((x_on - x_off).mean()),
                             "diff_ci95": [100 * v for v in boot(x_on - x_off, rng)]}
    json.dump(res, open(a.out, "w"), indent=1)
    for label, r in res.items():
        for b, v in r.items():
            if v["n"]:
                print(f"{label:28s} {b:8s} n={v['n']:4d}  OFF {v['off_acc']:5.1f} [{v['off_ci95'][0]:.1f}, {v['off_ci95'][1]:.1f}]"
                      f"  ON {v['on_acc']:5.1f} [{v['on_ci95'][0]:.1f}, {v['on_ci95'][1]:.1f}]"
                      f"  ON-OFF {v['diff_on_minus_off']:+.1f} [{v['diff_ci95'][0]:+.1f}, {v['diff_ci95'][1]:+.1f}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
