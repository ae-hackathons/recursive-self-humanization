"""Samples the cost cascade skipped (failed a cheap gate, so never judged) that would pass the cheap
gates under the loose length band: write them out for scoring, then merge the judged rows back.

  python -m evals.probes.rejudge pick  --scored S.jsonl --thresholds T.json --out DIR/RJ.jsonl
  python -m evals.probes.rejudge merge --scored S.jsonl --rejudged DIR/scored_RJ.jsonl --out S_loose.jsonl
"""

from __future__ import annotations

import argparse
import json

from rsh.gates import CHEAP_GATES, LENGTH_BAND_LOOSE, load_thresholds


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["pick", "merge"])
    ap.add_argument("--scored", required=True)
    ap.add_argument("--thresholds")
    ap.add_argument("--rejudged")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.scored)]
    if a.cmd == "pick":
        thr = load_thresholds(a.thresholds)
        lo, hi = LENGTH_BAND_LOOSE
        keep = []
        for r in rows:
            if not r["parts"].get("cascade_skipped"):
                continue
            if not lo <= r["n_words"] / r["target_words"] <= hi:
                continue
            ok = True
            for name in CHEAP_GATES:
                if name == "length":
                    continue
                g = thr["gates"][name]
                v = float(r["parts"][g["key"]])
                ok &= v >= g["threshold"] if g["direction"] == "higher" else v <= g["threshold"]
            if ok:
                keep.append({k: r[k] for k in ("id", "sample", "prompt", "answer", "finish_reason", "n_words",
                                               "target_words") if k in r} | {"variant": "RJ"})
        with open(a.out, "w") as f:
            for r in keep:
                f.write(json.dumps(r) + "\n")
        print(f"{len(keep)} cascade-skipped samples inside the loose length band to judge")
    else:
        new = {(r["id"], r["sample"]): r for r in map(json.loads, open(a.rejudged))}
        n = 0
        with open(a.out, "w") as f:
            for r in rows:
                k = (r["id"], r["sample"])
                if k in new:
                    r = {**new[k], "variant": r["variant"], "rejudged": True}
                    n += 1
                f.write(json.dumps(r) + "\n")
        print(f"merged {n} rejudged rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
