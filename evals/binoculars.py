"""Binoculars zero-shot AI-text detector (Hans et al. 2024) as a free held-out Goodhart check. EVAL ONLY.

score = log-perplexity of the text under the OBSERVER / cross-perplexity between PERFORMER and OBSERVER next-token
distributions; LOW = AI-like. Models (in the shared HF cache; same tokenizer, non-Qwen so no Qwen model scores Qwen
text): observer NousResearch/Meta-Llama-3.1-8B, performer NousResearch/Meta-Llama-3.1-8B-Instruct, bf16, one GPU.
The published thresholds are for the Falcon-7B pair, so the threshold here is calibrated on our own texts: human ELI5
answers (writer data, RoBERTa < 20% AI) vs Qwen3-4B Gen 0 answers, at the score maximising balanced accuracy
("human" = score above it). AUROC is reported with it.

  python -m evals.binoculars calibrate --out cal.json
  python -m evals.binoculars score --scored DIR/scored_NAME.jsonl --cal cal.json --out binoculars.json
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np

OBSERVER, PERFORMER = "NousResearch/Meta-Llama-3.1-8B", "NousResearch/Meta-Llama-3.1-8B-Instruct"
MAX_TOKENS = 512


class Binoculars:
    def __init__(self, device: str = "cuda", batch: int = 8):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        from rsh.detector import resolve_base

        po, self.rev_o = resolve_base(OBSERVER)
        pp, self.rev_p = resolve_base(PERFORMER)
        self.tok = AutoTokenizer.from_pretrained(po)
        self.tok.pad_token = self.tok.eos_token
        self.tok.padding_side = "right"
        kw = dict(dtype=torch.bfloat16, device_map={"": device})
        self.obs = AutoModelForCausalLM.from_pretrained(po, **kw).eval()
        self.perf = AutoModelForCausalLM.from_pretrained(pp, **kw).eval()
        self.device, self.batch, self.torch = device, batch, torch

    def score(self, texts: list[str]) -> list[float]:
        torch = self.torch
        out = []
        with torch.inference_mode():
            for s in range(0, len(texts), self.batch):
                enc = self.tok(texts[s:s + self.batch], return_tensors="pt", padding=True, truncation=True,
                               max_length=MAX_TOKENS).to(self.device)
                lo = self.obs(**enc).logits[:, :-1].float()
                lp = self.perf(**enc).logits[:, :-1].float()
                tgt = enc["input_ids"][:, 1:]
                mask = enc["attention_mask"][:, 1:].float()
                logp_o = torch.log_softmax(lo, -1)
                nll = -logp_o.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)           # observer log-perplexity
                xent = -(torch.softmax(lp, -1) * logp_o).sum(-1)                    # cross-perplexity
                ppl = (nll * mask).sum(1) / mask.sum(1)
                xppl = (xent * mask).sum(1) / mask.sum(1)
                out += (ppl / xppl).cpu().tolist()
        return out


def auroc(pos: list[float], neg: list[float]) -> float:
    """P(score_human > score_ai)."""
    p, n = np.array(pos), np.array(neg)
    return float((p[:, None] > n[None, :]).mean() + 0.5 * (p[:, None] == n[None, :]).mean())


def cmd_calibrate(a) -> None:
    home = Path.home() / "retreat-2026"
    hum = [json.loads(l)["text"] for l in open(home / "data/writer/40554/texts.jsonl")]
    ai = [json.loads(l)["answer"] for l in open(home / "data/gen0/36620/gen0_scored.jsonl")]
    rng = random.Random(0)
    hum, ai = rng.sample(hum, a.n), rng.sample(ai, min(a.n, len(ai)))
    b = Binoculars()
    sh, sa = b.score(hum), b.score(ai)
    cands = sorted(set(sh + sa))
    bal = [(0.5 * (np.mean(np.array(sh) > t) + np.mean(np.array(sa) <= t)), t) for t in cands]
    acc, thr = max(bal)
    res = {"observer": OBSERVER, "performer": PERFORMER, "revisions": [b.rev_o, b.rev_p], "max_tokens": MAX_TOKENS,
           "n_human": len(sh), "n_ai": len(sa), "human_source": "ELI5 answers (data/writer/40554, RoBERTa < 20% AI)",
           "ai_source": "Qwen3-4B Gen 0 answers (data/gen0/36620)", "auroc_human_vs_ai": auroc(sh, sa),
           "threshold": thr, "balanced_accuracy": acc, "human_median": float(np.median(sh)), "ai_median": float(np.median(sa))}
    Path(a.out).write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


def cmd_score(a) -> None:
    cal = json.load(open(a.cal))
    rows = [json.loads(l) for l in open(a.scored)]
    sc = Binoculars().score([r["answer"] for r in rows])
    res = {"scored": a.scored, "calibration": a.cal, "threshold": cal["threshold"], "n": len(sc),
           "median": float(np.median(sc)), "mean": float(np.mean(sc)),
           "share_human": float(np.mean(np.array(sc) > cal["threshold"])),
           "per_sample": [{"id": r["id"], "sample": r.get("sample"), "binoculars": s} for r, s in zip(rows, sc)]}
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "per_sample"}, indent=1))


def cmd_score_many(a) -> None:
    """Load the pair once and score several sets: --sets name=scored.jsonl ... -> OUTDIR/<name>.json."""
    cal = json.load(open(a.cal))
    b = Binoculars()
    for spec in a.sets:
        name, p = spec.split("=", 1)
        rows = [json.loads(l) for l in open(p)]
        sc = b.score([r["answer"] for r in rows])
        res = {"scored": p, "calibration": a.cal, "threshold": cal["threshold"], "n": len(sc),
               "revisions": [b.rev_o, b.rev_p], "median": float(np.median(sc)), "mean": float(np.mean(sc)),
               "share_human": float(np.mean(np.array(sc) > cal["threshold"])),
               "per_sample": [{"id": r["id"], "sample": r.get("sample"), "binoculars": s} for r, s in zip(rows, sc)]}
        Path(a.outdir).mkdir(parents=True, exist_ok=True)
        (Path(a.outdir) / f"{name}.json").write_text(json.dumps(res, indent=1))
        print(name, json.dumps({k: v for k, v in res.items() if k != "per_sample"}), flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("calibrate")
    c.add_argument("--out", required=True)
    c.add_argument("--n", type=int, default=300)
    s = sub.add_parser("score")
    s.add_argument("--scored", required=True)
    s.add_argument("--cal", required=True)
    s.add_argument("--out", required=True)
    m = sub.add_parser("score-many")
    m.add_argument("--sets", nargs="+", required=True)
    m.add_argument("--cal", required=True)
    m.add_argument("--outdir", required=True)
    a = ap.parse_args()
    {"calibrate": cmd_calibrate, "score": cmd_score, "score-many": cmd_score_many}[a.cmd](a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
