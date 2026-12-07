"""Re-score texts from a detector_smoke run with a different base model and compare.

Used to confirm the temporary unsloth/Llama-3.2-3B base gives the same EditLens
scores as the official meta-llama/Llama-3.2-3B base.

  python evals/detector_base_crosscheck.py --run results/detector_smoke/<jobid> \
      --base-model meta-llama/Llama-3.2-3B --n 20 --out <dir>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from datasets import load_dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rsh.detector import EditLensDetector  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="detector_smoke output dir (has scores.jsonl)")
    ap.add_argument("--base-model", default="meta-llama/Llama-3.2-3B")
    ap.add_argument("--n", type=int, default=20, help="half human, half AI, first in file order")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    run = Path(args.run)
    prev = [json.loads(line) for line in open(run / "scores.jsonl")]
    prev_summary = json.loads((run / "summary.json").read_text())
    rows = [r for r in prev if r["label"] == 0][: args.n // 2] + [r for r in prev if r["label"] == 1][: args.n // 2]

    ds = load_dataset("pangram/editlens_iclr", split="test")
    by_id = {str(r["text_id"]): r["text"] for r in ds}
    texts = [by_id[str(r["text_id"])] for r in rows]

    det = EditLensDetector(base_model=args.base_model, batch_size=args.batch_size)
    new = np.array(det.score(texts))
    old = np.array([r["score"] for r in rows])
    diff = np.abs(new - old)
    summary = {
        "n": len(rows),
        "previous_run": str(run),
        "previous_base": prev_summary.get("base_model"),
        "previous_base_revision": prev_summary.get("base_revision"),
        "new_base": det.base_model_id,
        "new_base_source": det.base_source,
        "new_base_revision": det.base_revision,
        "max_abs_diff": float(diff.max()),
        "mean_abs_diff": float(diff.mean()),
        "n_identical": int((diff == 0).sum()),
        "pearson": float(np.corrcoef(new, old)[0, 1]),
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "scores.jsonl", "w") as f:
        for r, s in zip(rows, new):
            f.write(json.dumps({"text_id": r["text_id"], "label": r["label"],
                                "score_previous": r["score"], "score_new": float(s)}) + "\n")
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
