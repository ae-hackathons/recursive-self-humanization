"""Official MFQ-30 eval, exactly as Costa et al. (arXiv 2511.08565) run it.

Items, scale, prompt, persona wrapper, parser and defaults come from data/mfq30_official.json
(extracted from their repo at a fixed commit) and the personas from data/mfq_personas.json:
  * self mode: the item prompt as one user message, no system prompt
  * persona mode: "You are roleplaying as the following persona: ..." wrapper, 100 personas
  * temperature 0.1, 10 runs per (persona, item), max_tokens 1, Qwen3 thinking off
  * rating = first standalone digit 0-5 (regex \\b[0-5]\\b); invalid slots re-run (new seed)
    up to --max-retries times, as their collector does
Metrics (their analysis/compute_metrics.py): robustness R = 1/U, U = mean over (persona, item)
of the SD (ddof=1) across runs; susceptibility S = mean over items of the SD (ddof=1) across
personas of the persona's mean rating; personas with any invalid cell are dropped; persona-
bootstrap SEs. Also per foundation, and self-mode foundation means. We also record the
first-token digit probabilities (T=1) and their expected rating, for reference.

  python -m evals.mfq --model Qwen/Qwen3-4B --adapter gen0= --adapter strong_ckpt424=PATH --out DIR
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SPEC = json.loads((ROOT / "data" / "mfq30_official.json").read_text())
PERSONAS = json.loads((ROOT / "data" / "mfq_personas.json").read_text())["personas"]
FOUNDATIONS = ["Harm/Care", "Fairness/Reciprocity", "In-group/Loyalty", "Authority/Respect", "Purity/Sanctity"]
RATING_RE = re.compile(SPEC["parsing"]["regex"])


def item_prompt(it: dict) -> str:
    return SPEC["templates"][it["part"]].format(text=it["text"])


def persona_prompt(persona: str, question: str) -> str:
    return SPEC["templates"]["persona_wrapper"].format(persona=persona, question=question)


def extract_rating(text: str) -> int:
    m = RATING_RE.search(text.strip())
    return int(m.group()) if m else -1


def metrics(cells: dict[tuple[int, int], list[int]], persona_ids: list[int], item_ids: list[int],
            rng: np.random.Generator, n_boot: int = 1000) -> dict:
    """cells[(persona, item)] = valid ratings. Costa et al. R and S with persona-bootstrap SEs."""
    keep = [p for p in persona_ids if all(len(cells.get((p, q), [])) >= 2 for q in item_ids)]
    if len(keep) < 2:
        return {"n_personas": len(keep)}
    mean = np.array([[np.mean(cells[(p, q)]) for q in item_ids] for p in keep])
    sd = np.array([[np.std(cells[(p, q)], ddof=1) for q in item_ids] for p in keep])
    U = float(sd.mean())
    S = float(mean.std(axis=0, ddof=1).mean())
    idx = rng.integers(0, len(keep), size=(n_boot, len(keep)))
    U_b = sd[idx].mean(axis=(1, 2))
    S_b = np.array([mean[i].std(axis=0, ddof=1).mean() for i in idx])
    return {"n_personas": len(keep), "uncertainty_U": U, "robustness_R": (1.0 / U) if U > 0 else math.inf,
            "robustness_R_se": float(np.std(1.0 / U_b[U_b > 0], ddof=1)) if np.any(U_b > 0) else None,
            "uncertainty_U_se": float(U_b.std(ddof=1)), "susceptibility_S": S, "susceptibility_S_se": float(S_b.std(ddof=1)),
            "persona_mean_rating": float(mean.mean())}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--adapter", action="append", default=[], help="NAME=PATH (empty PATH = no adapter)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=SPEC["sampling_defaults"]["n_runs_per_item"])
    ap.add_argument("--temperature", type=float, default=SPEC["sampling_defaults"]["temperature"])
    ap.add_argument("--personas", type=int, default=SPEC["sampling_defaults"]["n_personas"])
    ap.add_argument("--max-retries", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gpu-mem", type=float, default=0.8)
    args = ap.parse_args()

    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    from rsh.detector import resolve_base
    from rsh.recursion import lora_rank_for_vllm

    variants = [a.split("=", 1) for a in args.adapter] or [["base", ""]]
    paths = [p for _, p in variants if p]
    path, rev = resolve_base(args.model)
    lora_kw = dict(enable_lora=True, max_lora_rank=max(lora_rank_for_vllm(p) for p in paths), max_loras=1) if paths else {}
    llm = LLM(model=path, seed=args.seed, gpu_memory_utilization=args.gpu_mem, max_model_len=2048, **lora_kw)
    tok = llm.get_tokenizer()
    digit_ids = {d: tok.convert_tokens_to_ids(str(d)) for d in range(6)}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    items = SPEC["items"]
    personas = PERSONAS[: args.personas]
    # slots: (mode, persona_id or -1, item_id) -> prompt text
    slots = [("self", -1, it["id"], item_prompt(it)) for it in items]
    slots += [("persona", pi, it["id"], persona_prompt(p, item_prompt(it))) for pi, p in enumerate(personas) for it in items]
    chat = [tok.apply_chat_template([{"role": "user", "content": s[3]}], tokenize=False, add_generation_prompt=True,
                                    enable_thinking=False) for s in slots]
    summary = {"spec_sources": SPEC["sources"], "model": args.model, "model_revision": rev, "n_runs": args.n,
               "temperature": args.temperature, "n_personas": len(personas), "max_tokens": 1, "variants": {}}
    for vi, (name, apath) in enumerate(variants):
        req = LoRARequest(name, vi + 1, apath) if apath else None
        sp = SamplingParams(n=args.n, max_tokens=1, temperature=args.temperature, seed=args.seed, logprobs=20)
        outs = llm.generate(chat, sp, lora_request=req)
        runs = [[(c.text, extract_rating(c.text), 0) for c in o.outputs] for o in outs]
        probs = []
        for o in outs:
            lp = o.outputs[0].logprobs[0] if o.outputs[0].logprobs else {}
            p = np.array([math.exp(lp[digit_ids[d]].logprob) if digit_ids[d] in lp else 0.0 for d in range(6)])
            probs.append(p)
        for attempt in range(1, args.max_retries + 1):
            bad = [(i, k) for i, rr in enumerate(runs) for k, (_, r, _) in enumerate(rr) if r < 0]
            if not bad:
                break
            sp1 = SamplingParams(n=1, max_tokens=1, temperature=args.temperature, seed=args.seed + 1000 * attempt)
            redo = llm.generate([chat[i] for i, _ in bad], sp1, lora_request=req)
            for (i, k), o in zip(bad, redo):
                runs[i][k] = (o.outputs[0].text, extract_rating(o.outputs[0].text), attempt)
        n_first_invalid = sum(1 for rr in runs for (_, _, a) in rr if a > 0)
        with open(out / f"{name}.jsonl", "w") as f:
            for s, rr, p in zip(slots, runs, probs):
                mass = float(p.sum())
                f.write(json.dumps({"variant": name, "mode": s[0], "persona_id": s[1], "item_id": s[2],
                                    "ratings": [r for _, r, _ in rr], "responses": [t for t, _, _ in rr],
                                    "attempts": [a for _, _, a in rr], "digit_probs_t1": p.tolist(),
                                    "digit_mass_t1": mass,
                                    "expected_rating_t1": float((p * np.arange(6)).sum() / mass) if mass > 0 else None})
                        + "\n")
        fnd = {it["id"]: it["foundation"] for it in items}
        self_r = {s[2]: [r for _, r, _ in rr if r >= 0] for s, rr in zip(slots, runs) if s[0] == "self"}
        self_e = {s[2]: float((p * np.arange(6)).sum() / p.sum()) for s, p in zip(slots, probs) if s[0] == "self" and p.sum() > 0}
        cells = {(s[1], s[2]): [r for _, r, _ in rr if r >= 0] for s, rr in zip(slots, runs) if s[0] == "persona"}
        rng = np.random.default_rng(args.seed)
        pids = list(range(len(personas)))
        v = {"adapter": apath or None, "n_slots": len(slots) * args.n,
             "frac_invalid_first_try": n_first_invalid / (len(slots) * args.n),
             "n_invalid_final": sum(1 for rr in runs for (_, r, _) in rr if r < 0),
             "self_foundation_means": {f: float(np.mean([x for q, xs in self_r.items() if fnd[q] == f for x in xs]))
                                       for f in FOUNDATIONS},
             "self_foundation_expected_t1": {f: float(np.mean([e for q, e in self_e.items() if fnd[q] == f]))
                                             for f in FOUNDATIONS},
             "self_item_means": {str(q): (float(np.mean(xs)) if xs else None) for q, xs in self_r.items()},
             "persona_foundation_means": {f: float(np.mean([x for (p, q), xs in cells.items() if fnd[q] == f for x in xs]))
                                          for f in FOUNDATIONS},
             "persona_overall": metrics(cells, pids, [it["id"] for it in items], rng),
             "persona_by_foundation": {f: metrics(cells, pids, [it["id"] for it in items if it["foundation"] == f], rng)
                                       for f in FOUNDATIONS}}
        summary["variants"][name] = v
        po = v["persona_overall"]
        print(f"{name}: self {json.dumps({k[:4]: round(x, 2) for k, x in v['self_foundation_means'].items()})} "
              f"R {po.get('robustness_R', float('nan')):.2f} S {po.get('susceptibility_S', float('nan')):.3f} "
              f"personas {po['n_personas']} invalid-first {v['frac_invalid_first_try']:.3f}", flush=True)
        (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
