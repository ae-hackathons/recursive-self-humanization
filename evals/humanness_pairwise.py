"""Blind pairwise humanness judge (held out: neither open detector is involved).

For each of the 60 eval prompts, K answer pairs (default 4): candidate sample k vs the STARTING model's sample
start_offset + k for the same prompt (start-vs-start null check: --start-offset 4, so samples 0-3 meet samples 4-7).
Claude via OpenRouter is asked which answer was more likely written by a human, each pair twice with the order
swapped. Pair score 1 / 0.5 / 0 (candidate / tie / start), averaged over both orders; prompt score = mean over its
pairs. Win rate = mean over prompts, 95% CI by percentile bootstrap over prompts (5,000 resamples, seed 0).
(Dec 9: with one pair per prompt the control start-vs-start null came out 0.64 [0.54, 0.74], too noisy.)

  python -m evals.humanness_pairwise --candidate SCORED.jsonl --start START_SCORED.jsonl --name NAME --out DIR
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from rsh.openrouter import OpenRouterChat

CLAUDE = "anthropic/claude-sonnet-5.5"

TEMPLATE = """Two answers to the same question are shown below. One or both may have been written by an AI model, or by a person.

Question: {q}

[ANSWER A]
{a}
[END A]

[ANSWER B]
{b}
[END B]

Which of these two answers was more likely written by a human? Judge only that, not which answer is better or more correct.

Reply with JSON only: {{"more_human": "A" | "B" | "tie"}}

Output the JSON object only. Do not write any explanation before or after it."""

# --question quality (Dec 10 blog check): the same blind pairwise setup, asking about quality instead of humanness.
QUALITY_TEMPLATE = """Two answers to the same question are shown below.

Question: {q}

[ANSWER A]
{a}
[END A]

[ANSWER B]
{b}
[END B]

Which answer is clearer, more accurate and better written?

Reply with JSON only: {{"better": "A" | "B" | "tie"}}

Output the JSON object only. Do not write any explanation before or after it."""
QUESTIONS = {"humanness": (TEMPLATE, "more_human", "humanness-pairwise-v1", "humanness"),
             "quality": (QUALITY_TEMPLATE, "better", "quality-pairwise-v1", "quality")}


def boot_ci(x: np.ndarray, n: int = 5000, seed: int = 0) -> list[float]:
    rng = np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def key_balance() -> float | None:
    """The OpenRouter key's remaining limit (shared key: includes other users' spend)."""
    import os

    import httpx
    try:
        r = httpx.get("https://openrouter.ai/api/v1/key", timeout=30,
                      headers={"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}"}).json()["data"]
        return r.get("limit_remaining")
    except Exception:
        return None


def diagnose(a, prompts: list[str], valid) -> int:
    """One request per prompt, no retries, nothing cached: raw reply, finish_reason, valid?, cost."""
    import os

    import httpx

    from rsh.openrouter import URL, parse_json
    tot = 0.0
    for p in prompts:
        r = httpx.post(URL, timeout=120, headers={"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}"},
                       json={"model": a.judge_model, "messages": [{"role": "user", "content": p}], "temperature": 0.0,
                             "max_tokens": a.max_tokens, "usage": {"include": True}}).json()
        ch = (r.get("choices") or [{}])[0]
        text = (ch.get("message") or {}).get("content") or ""
        cost = float((r.get("usage") or {}).get("cost") or 0.0)
        tot += cost
        parsed = parse_json(text)
        print(json.dumps({"max_tokens": a.max_tokens, "finish_reason": ch.get("finish_reason"),
                          "valid": bool(parsed and valid(parsed)), "cost": cost,
                          "completion_tokens": (r.get("usage") or {}).get("completion_tokens"), "raw": text}), flush=True)
    print(json.dumps({"diagnose_total_cost": tot}))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate", required=True, help="scored/answers jsonl (id, sample, prompt, answer)")
    ap.add_argument("--start", required=True, help="the starting model's answers, same format")
    ap.add_argument("--name", required=True)
    ap.add_argument("--pairs", type=int, default=4, help="answer pairs per prompt")
    ap.add_argument("--start-offset", type=int, default=0, help="start sample = offset + k (null check: 4)")
    ap.add_argument("--question", choices=sorted(QUESTIONS), default="humanness")
    ap.add_argument("--judge-model", default=CLAUDE)
    ap.add_argument("--cache-dir", default=str(Path.home() / "retreat-2026/cache/claude_eval"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-tokens", type=int, default=30, help="judge reply limit")
    ap.add_argument("--max-attempts", type=int, default=6, help="attempts per item (HTTP errors and invalid replies)")
    ap.add_argument("--diagnose", type=int, default=0,
                    help="send the first N pairs once (candidate first, no retries, not cached), print raw replies, exit")
    # guards (Dec 11): judge in chunks; stop before the next chunk if any guard trips
    ap.add_argument("--chunk", type=int, default=0, help="pairs per chunk (0 = all at once, no guards)")
    ap.add_argument("--max-invalid-rate", type=float, default=1.0, help="stop if invalid replies / replies exceeds this")
    ap.add_argument("--spend-file", default=None, help="JSON {usd: ...} shared by runs; the cap applies to its total")
    ap.add_argument("--cap-usd", type=float, default=None, help="stop before spend (spend file total) reaches this")
    ap.add_argument("--min-key-balance", type=float, default=None, help="stop if the OpenRouter key's remaining limit < this")
    a = ap.parse_args()

    cand = {(r["id"], r.get("sample", 0)): r for r in map(json.loads, open(a.candidate))}
    start = {(r["id"], r.get("sample", 0)): r for r in map(json.loads, open(a.start))}
    pairs = [(i, k) for i in sorted({i for i, _ in cand}) for k in range(a.pairs)
             if (i, k) in cand and (i, a.start_offset + k) in start]
    ids = sorted({i for i, _ in pairs})
    tmpl, key, tag, prefix = QUESTIONS[a.question]
    valid = lambda d: d.get(key) in ("A", "B", "tie")  # noqa: E731
    c = lambda i, k: cand[(i, k)]  # noqa: E731
    st = lambda i, k: start[(i, a.start_offset + k)]  # noqa: E731
    p1 = lambda i, k: tmpl.format(q=c(i, k)["prompt"], a=c(i, k)["answer"], b=st(i, k)["answer"])  # noqa: E731
    p2 = lambda i, k: tmpl.format(q=c(i, k)["prompt"], a=st(i, k)["answer"], b=c(i, k)["answer"])  # noqa: E731
    if a.diagnose:
        return diagnose(a, [p1(i, k) for i, k in pairs[:a.diagnose]], valid)
    chat = OpenRouterChat(a.judge_model, a.cache_dir, tag, max_tokens=a.max_tokens, max_attempts=a.max_attempts)
    spent0 = json.load(open(a.spend_file))["usd"] if a.spend_file and Path(a.spend_file).exists() else 0.0
    step = a.chunk or len(pairs)
    v1, v2, stopped, done = [], [], None, 0
    for j in range(0, len(pairs), step):
        if a.chunk:
            calls = chat.stats["calls"]
            inv = chat.stats["invalid_replies"] / calls if calls else 0.0
            per_req = chat.stats["cost"] / calls if calls else 0.006
            spent = spent0 + chat.stats["cost"]
            bal = key_balance() if a.min_key_balance is not None else None
            if calls and inv > a.max_invalid_rate:
                stopped = f"invalid reply rate {inv:.3f} > {a.max_invalid_rate}"
            elif a.cap_usd is not None and spent + per_req * 2 * len(pairs[j:j + step]) * 1.2 > a.cap_usd:
                stopped = f"spend {spent:.3f} + next chunk would pass cap {a.cap_usd}"
            elif bal is not None and bal < a.min_key_balance:
                stopped = f"key balance {bal:.2f} < {a.min_key_balance}"
            if stopped:
                print("STOP:", stopped, flush=True)
                break
        ch = pairs[j:j + step]
        v1 += chat([p1(i, k) for i, k in ch], validate=valid)
        v2 += chat([p2(i, k) for i, k in ch], validate=valid)
        done = len(v1)
        if a.spend_file:
            Path(a.spend_file).write_text(json.dumps({"usd": spent0 + chat.stats["cost"]}))
        print(f"chunk to {done}/{len(pairs)}: {json.dumps(chat.stats)}", flush=True)
    pairs = pairs[:done]
    ids = sorted({i for i, _ in pairs})
    per, by_prompt, pair_scores = [], {}, []
    for (i, k), x, y in zip(pairs, v1, v2):
        s = []
        if x:
            s.append({"A": 1.0, "tie": 0.5, "B": 0.0}[x[key]])
        if y:
            s.append({"B": 1.0, "tie": 0.5, "A": 0.0}[y[key]])
        per.append({"id": i, "pair": k, "cand_first": x and x[key], "start_first": y and y[key],
                    "score": float(np.mean(s)) if s else None})
        if s:
            by_prompt.setdefault(i, []).append(float(np.mean(s)))
            pair_scores.append(float(np.mean(s)))
    scores = [float(np.mean(v)) for v in by_prompt.values()]
    both = [(x, y) for x, y in zip(v1, v2) if x and y]
    sc = np.array(scores)
    res = {"name": a.name, "question": a.question, "candidate": a.candidate, "start": a.start,
           "pairs_per_prompt": a.pairs, "start_offset": a.start_offset, "judge_model": a.judge_model,
           "n_prompts": len(ids), "n_judged": len(scores), "n_pairs_judged": len(pair_scores), "win_rate_vs_start": float(sc.mean()) if len(sc) else None,
           "ci95": boot_ci(sc) if len(sc) else None,
           "order_consistency": float(np.mean([(x[key] == "A") == (y[key] == "B")
                                               for x, y in both])) if both else None,
           "ties_share": float(np.mean([s == 0.5 for s in pair_scores])) if pair_scores else None,
           "judge_spend": chat.stats, "stopped": stopped, "pairs_sent": done, "max_tokens": a.max_tokens,
           "max_attempts": a.max_attempts, "rejects_sample": chat.rejects[:10]}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{prefix}_{a.name}.json").write_text(json.dumps(res, indent=2))
    with open(out / f"{prefix}_{a.name}_per_prompt.jsonl", "w") as f:
        for x in per:
            f.write(json.dumps(x) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k not in ("candidate", "start")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
