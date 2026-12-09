"""Held-out monitor: Pangram 4 on a fixed answer set. EVAL ONLY, never in training.

  python evals/pangram_eval.py --answers gen0=path.jsonl ckpt100=path.jsonl --out DIR

Every result is cached on disk by sha256(model, text) in ~/retreat-2026/cache/pangram/,
so re-running costs nothing. Spend is tracked against a hard cap via the account balance:
the ledger (cache/pangram/ledger.json) stores the balance when this project first used
the key; no call is made once (baseline - current balance) + the next call's estimated
cost would exceed --cap-usd.

Reports per answer set: % of texts Pangram labels AI (prediction_short), mean fraction_ai /
fraction_ai_assisted / fraction_human, and the Pangram 4 humanizer fields (mean and max
window humanizer_score, share of texts with any window is_humanized).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from collections import Counter
from decimal import Decimal
from pathlib import Path

import numpy as np

CACHE = Path(os.path.expanduser("~/retreat-2026/cache/pangram"))
EST_COST = Decimal("0.15")   # observed price per ~250-word request (201 requests = $30.10, 2026-12-08)


def key(model: str, text: str) -> str:
    return hashlib.sha256(f"{model}\x00{text}".encode()).hexdigest()


def summarize(results: list[dict]) -> dict:
    labels = Counter(r["prediction_short"] for r in results)
    wins = [w for r in results for w in r.get("windows", [])]
    hum = [w["humanizer_score"] for w in wins if "humanizer_score" in w]
    per_text_max = [max((w.get("humanizer_score", 0.0) for w in r.get("windows", [])), default=0.0) for r in results]
    n = len(results)
    return {
        "n": n,
        "version": sorted({r.get("version") for r in results}),
        "prediction_short_counts": dict(labels),
        "pct_prediction_short": {k: 100 * v / n for k, v in labels.items()},
        "mean_fraction_ai": float(np.mean([r["fraction_ai"] for r in results])),
        "mean_fraction_ai_assisted": float(np.mean([r["fraction_ai_assisted"] for r in results])),
        "mean_fraction_human": float(np.mean([r["fraction_human"] for r in results])),
        "pct_fraction_ai_ge_0.5": 100 * float(np.mean([r["fraction_ai"] >= 0.5 for r in results])),
        "humanizer_score_mean_over_windows": float(np.mean(hum)) if hum else None,
        "humanizer_score_max_over_windows": float(np.max(hum)) if hum else None,
        "humanizer_score_mean_of_text_max": float(np.mean(per_text_max)) if results else None,
        "pct_texts_is_humanized": 100 * float(np.mean([any(w.get("is_humanized") for w in r.get("windows", []))
                                                        for r in results])) if results else None,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", nargs="+", required=True, help="name=path.jsonl (field --text-field)")
    ap.add_argument("--text-field", default="answer")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="pangram-4")
    ap.add_argument("--cap-usd", type=Decimal, default=Decimal("30"))
    ap.add_argument("--cap-new-usd", type=Decimal, default=None,
                    help="cap on NEW spend in this run (overrides --cap-usd: cap = spent so far + this)")
    ap.add_argument("--limit", type=int, default=100, help="max texts per answer set")
    args = ap.parse_args()

    from pangram import Pangram

    client = Pangram()   # PANGRAM_API_KEY from the environment; never printed
    CACHE.mkdir(parents=True, exist_ok=True)
    os.chmod(CACHE, 0o700)
    ledger_p = CACHE / "ledger.json"
    bal = Decimal(client.get_balance()["available_balance_usd"])
    ledger = json.loads(ledger_p.read_text()) if ledger_p.exists() else {"baseline_balance_usd": str(bal),
                                                                          "created": time.time()}
    ledger_p.write_text(json.dumps(ledger, indent=2))
    baseline = Decimal(ledger["baseline_balance_usd"])
    print(f"balance {bal} (baseline {baseline}, spent so far {baseline - bal})", flush=True)
    spent_before = baseline - bal
    if args.cap_new_usd is not None:
        args.cap_usd = spent_before + args.cap_new_usd

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    summary = {"model": args.model, "cap_usd": str(args.cap_usd), "spent_before_usd": str(spent_before),
               "cap_new_usd": str(args.cap_new_usd), "sets": {}}
    calls = 0
    calls_at_check = 0
    stopped = None
    for spec in args.answers:
        name, path = spec.split("=", 1)
        rows = [json.loads(l) for l in open(path)][: args.limit]
        results = []
        for r in rows:
            text = r[args.text_field]
            cp = CACHE / f"{key(args.model, text)}.json"
            if cp.exists():
                res = json.loads(cp.read_text())
            else:
                if calls % 10 == 0:
                    bal = Decimal(client.get_balance()["available_balance_usd"])
                    calls_at_check = calls
                # the balance can lag: count calls since the last read at the estimated price
                if (baseline - bal) + EST_COST * (calls - calls_at_check + 1) > args.cap_usd:
                    stopped = f"cap reached before {name}/{r['id']}: spent {baseline - bal}"
                    break
                for attempt in range(5):
                    try:
                        res = client.predict(text, model=args.model, timeout=180)
                        break
                    except Exception as e:  # noqa: BLE001
                        print(f"retry {attempt} {r['id']}: {type(e).__name__}", flush=True)
                        time.sleep(2 ** attempt)
                else:
                    continue
                cp.write_text(json.dumps(res))
                calls += 1
                time.sleep(0.25)   # account QPS limit is 5
            results.append({"id": r["id"], **res})
        with open(out / f"{name}.jsonl", "w") as f:
            for x in results:
                f.write(json.dumps(x) + "\n")
        summary["sets"][name] = {"path": path, **summarize(results)} if results else {"path": path, "n": 0}
        print(name, json.dumps({k: v for k, v in summary["sets"][name].items() if k != "path"}), flush=True)
        if stopped:
            break
    bal = Decimal(client.get_balance()["available_balance_usd"])
    summary.update(new_calls=calls, balance_usd=str(bal), project_spend_usd=str(baseline - bal),
                   run_spend_usd=str(baseline - bal - spent_before), stopped=stopped)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: summary[k] for k in ("new_calls", "balance_usd", "project_spend_usd", "run_spend_usd", "stopped")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
