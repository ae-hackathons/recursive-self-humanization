"""OpenRouter spend from the on-disk caches (every call is cached with its cost and time).

  python -m evals.spend --since 2026-12-08T18:50 [--root ~/retreat-2026/cache]
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from collections import defaultdict
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--since", required=True, help="UTC, ISO format")
    ap.add_argument("--root", default=str(Path.home() / "retreat-2026/cache"))
    a = ap.parse_args()
    t0 = dt.datetime.fromisoformat(a.since).replace(tzinfo=dt.timezone.utc).timestamp()
    by = defaultdict(float)
    n = defaultdict(int)
    for p in Path(a.root).rglob("*.jsonl"):
        if p.stat().st_mtime < t0:
            continue
        for line in open(p):
            try:
                r = json.loads(line)
            except Exception:
                continue
            if r.get("t", 0) >= t0:
                k = str(p.parent.relative_to(a.root))
                by[k] += float(r.get("cost") or 0.0)
                n[k] += 1
    tot = sum(by.values())
    print(json.dumps({"since_utc": a.since, "total_usd": round(tot, 2),
                      "by_cache": {k: {"usd": round(v, 3), "calls": n[k]} for k, v in sorted(by.items())}}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
