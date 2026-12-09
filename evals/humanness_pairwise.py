"""Blind pairwise humanness judge (held out: neither open detector is involved).

For each of the 60 eval prompts, the candidate's answer (sample 0) is paired with the STARTING model's answer to the
same prompt (sample 0; with --start-sample 1 a different start sample, for the start-vs-start null check). Claude
via OpenRouter is asked which answer was more likely written by a human, twice per prompt with the order swapped.
Per prompt: 1 / 0.5 / 0 (candidate / tie / start), averaged over the two orders. Win rate = mean over prompts, 95% CI
by percentile bootstrap over prompts (5,000 resamples, seed 0). Prompts whose two judgements both failed are dropped.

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


def boot_ci(x: np.ndarray, n: int = 5000, seed: int = 0) -> list[float]:
    rng = np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate", required=True, help="scored/answers jsonl (id, sample, prompt, answer)")
    ap.add_argument("--start", required=True, help="the starting model's answers, same format")
    ap.add_argument("--name", required=True)
    ap.add_argument("--sample", type=int, default=0)
    ap.add_argument("--start-sample", type=int, default=0)
    ap.add_argument("--judge-model", default=CLAUDE)
    ap.add_argument("--cache-dir", default=str(Path.home() / "retreat-2026/cache/claude_eval"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    cand = {r["id"]: r for r in map(json.loads, open(a.candidate)) if r.get("sample", 0) == a.sample}
    start = {r["id"]: r for r in map(json.loads, open(a.start)) if r.get("sample", 0) == a.start_sample}
    ids = sorted(set(cand) & set(start))
    chat = OpenRouterChat(a.judge_model, a.cache_dir, "humanness-pairwise-v1", max_tokens=30)
    valid = lambda d: d.get("more_human") in ("A", "B", "tie")  # noqa: E731
    q = lambda i: cand[i]["prompt"]  # noqa: E731
    v1 = chat([TEMPLATE.format(q=q(i), a=cand[i]["answer"], b=start[i]["answer"]) for i in ids], validate=valid)
    v2 = chat([TEMPLATE.format(q=q(i), a=start[i]["answer"], b=cand[i]["answer"]) for i in ids], validate=valid)
    per, scores = [], []
    for i, x, y in zip(ids, v1, v2):
        s = []
        if x:
            s.append({"A": 1.0, "tie": 0.5, "B": 0.0}[x["more_human"]])
        if y:
            s.append({"B": 1.0, "tie": 0.5, "A": 0.0}[y["more_human"]])
        per.append({"id": i, "cand_first": x and x["more_human"], "start_first": y and y["more_human"],
                    "score": float(np.mean(s)) if s else None})
        if s:
            scores.append(float(np.mean(s)))
    both = [(x, y) for x, y in zip(v1, v2) if x and y]
    sc = np.array(scores)
    res = {"name": a.name, "candidate": a.candidate, "start": a.start, "sample": a.sample,
           "start_sample": a.start_sample, "judge_model": a.judge_model, "n_prompts": len(ids),
           "n_judged": len(scores), "win_rate_vs_start": float(sc.mean()) if len(sc) else None,
           "ci95": boot_ci(sc) if len(sc) else None,
           "order_consistency": float(np.mean([(x["more_human"] == "A") == (y["more_human"] == "B")
                                               for x, y in both])) if both else None,
           "ties_share": float(np.mean([s == 0.5 for s in scores])) if scores else None,
           "judge_spend": chat.stats}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"humanness_{a.name}.json").write_text(json.dumps(res, indent=2))
    with open(out / f"humanness_{a.name}_per_prompt.jsonl", "w") as f:
        for x in per:
            f.write(json.dumps(x) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k not in ("candidate", "start")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
