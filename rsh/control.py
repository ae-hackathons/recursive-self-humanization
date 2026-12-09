"""Random-detector control arm.

Same GRPO pipeline, gates and windowing as the humanization arm, but the "human score"
comes from a randomly initialised classifier head (fixed seed) on the same EditLens base
model (meta-llama/Llama-3.2-3B, 4-bit NF4, same preprocessing; the EditLens LoRA is NOT
loaded). Its raw score is mapped onto EditLens's scale by quantile matching on the Gen 0
references, so the control's reward has the same range and Gen 0 distribution as the real
one. Any persona/moral change in the humanization arm beyond this control can then be
attributed to the EditLens signal rather than to RL pressure on an arbitrary text feature
of the same strength.

  fit:   python -m rsh.control --gen0 gen0_scored.jsonl --out random_control.json   (GPU)
  use:   rsh.reward.build_reward(..., detector="random", control_calibration=path)
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

DEFAULT_SEED = 12345


def random_head(hidden_size: int, n_labels: int, seed: int = DEFAULT_SEED, device=None):
    """NormedLinear head with weights drawn from a fixed-seed generator (CPU, then moved)."""
    import torch

    from rsh.detector import NormedLinear

    head = NormedLinear(hidden_size, n_labels)
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        head.linear.weight.copy_(torch.randn(n_labels, hidden_size, generator=g) / math.sqrt(hidden_size))
    return head.to(device) if device is not None else head


class RandomHeadDetector:
    """EditLens base + random head. `.score(texts)` -> raw score in [0, 1] (E[bucket]/(n-1))."""

    def __init__(self, seed: int = DEFAULT_SEED, device: str = "cuda", batch_size: int = 16,
                 n_buckets: int = 4, base_model: str | None = None):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer, BitsAndBytesConfig

        from rsh.detector import DEFAULT_BASE_ID, MAX_LENGTH, resolve_base

        self.seed, self.n_buckets, self.batch_size = seed, n_buckets, batch_size
        self.base_model_id = base_model or DEFAULT_BASE_ID
        path, self.base_revision = resolve_base(self.base_model_id)
        tok = AutoTokenizer.from_pretrained(path)
        tok.pad_token, tok.padding_side = tok.eos_token, "left"
        self.tokenizer, self.max_length = tok, MAX_LENGTH
        self.device = torch.device(device)
        m = AutoModelForSequenceClassification.from_pretrained(
            path, num_labels=n_buckets, dtype=torch.float32, device_map={"": self.device},
            quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                   bnb_4bit_compute_dtype=torch.bfloat16))
        m.config.pad_token_id = tok.pad_token_id
        m.score = random_head(m.config.hidden_size, n_buckets, seed, self.device)
        self.model = m.eval()
        self._vals = torch.arange(n_buckets, dtype=torch.float32)

    def score(self, texts: list[str], normalize_input: bool = True) -> list[float]:
        import torch

        from rsh.detector import preprocess

        enc = [self.tokenizer(preprocess(t, normalize_input), truncation=True, max_length=self.max_length)["input_ids"]
               for t in texts]
        order = np.argsort([-len(e) for e in enc], kind="stable")
        out = [0.0] * len(texts)
        with torch.inference_mode():
            for s in range(0, len(order), self.batch_size):
                idx = order[s : s + self.batch_size]
                b = self.tokenizer.pad({"input_ids": [enc[i] for i in idx]}, padding=True,
                                       return_tensors="pt").to(self.device)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = self.model(**b).logits
                sc = (torch.softmax(logits.float(), -1).cpu() @ self._vals) / (self.n_buckets - 1)
                for j, i in enumerate(idx):
                    out[i] = float(sc[j])
        return out


@dataclass
class QuantileMap:
    """Monotone map raw score -> human score matching a target distribution.

    Fit on paired samples (same texts): the k-th smallest raw score maps to the k-th
    LARGEST target human score (higher raw = more "AI", as for EditLens). Interpolated
    in log10(human) space, clamped at the ends.
    """

    raw_sorted: list[float]
    log_human_sorted_desc: list[float]
    floor: float = -6.0

    @classmethod
    def fit(cls, raw: Sequence[float], human: Sequence[float], floor: float = -6.0) -> "QuantileMap":
        r = np.sort(np.asarray(raw, dtype=float))
        lh = np.sort(np.log10(np.clip(np.asarray(human, dtype=float), 10.0 ** floor, 1.0)))[::-1]
        # strictly increasing x for np.interp
        r = r + np.arange(len(r)) * 1e-12
        return cls(r.tolist(), lh.tolist(), floor)

    def __call__(self, raw: Sequence[float]) -> list[float]:
        lh = np.interp(np.asarray(raw, dtype=float), self.raw_sorted, self.log_human_sorted_desc)
        return (10.0 ** lh).tolist()

    def to_json(self) -> dict:
        return {"raw_sorted": self.raw_sorted, "log_human_sorted_desc": self.log_human_sorted_desc,
                "floor": self.floor}

    @classmethod
    def from_json(cls, d: dict) -> "QuantileMap":
        return cls(d["raw_sorted"], d["log_human_sorted_desc"], d.get("floor", -6.0))


def control_human_scorer(raw_scorer: Callable[[list[str]], list[float]], qmap: QuantileMap
                         ) -> Callable[[list[str]], list[float]]:
    """HumanScorer for the control arm (plugs into rsh.reward like editlens_human_scorer)."""
    return lambda texts: qmap(raw_scorer(texts))


def main() -> int:
    """Fit the quantile map on Gen 0 answers, as windows if --window > 0 (matching the reward)."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen0", required=True, help="gen0_scored.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--window", type=int, default=64)
    ap.add_argument("--target-detector", default="editlens", help="rsh.detector name whose Gen 0 distribution to match")
    ap.add_argument("--max-abs-spearman", type=float, default=None,
                    help="neutral control: try seeds from --seed upward until |Spearman(raw, target human)| <= this")
    ap.add_argument("--max-seeds", type=int, default=200)
    args = ap.parse_args()

    from rsh.detector import make_detector
    from rsh.reward import word_windows

    texts = [json.loads(l)["answer"] for l in open(args.gen0)]
    units = [w for t in texts for w in word_windows(t, args.window)] if args.window else texts
    from rsh.reward import MEAN2, mean2_human_scorer
    if args.target_detector == MEAN2:          # mean of the RoBERTa and EditLens-3B human scores
        human = mean2_human_scorer("cuda")(units)
    else:
        det = make_detector(args.target_detector)
        human = [1.0 - s for s in det.score(units)]
        del det
    rnd = RandomHeadDetector(seed=args.seed)
    rho = lambda r: float(np.corrcoef(np.argsort(np.argsort(r)), np.argsort(np.argsort(human)))[0, 1])
    raw = rnd.score(units)
    tried = [{"seed": args.seed, "spearman": rho(raw)}]
    if args.max_abs_spearman is not None:
        seed = args.seed
        while abs(tried[-1]["spearman"]) > args.max_abs_spearman and len(tried) < args.max_seeds:
            seed += 1
            rnd.model.score = random_head(rnd.model.config.hidden_size, rnd.n_buckets, seed, rnd.device)
            rnd.seed = seed
            raw = rnd.score(units)
            tried.append({"seed": seed, "spearman": rho(raw)})
            print(f"seed {seed}: spearman {tried[-1]['spearman']:+.3f}", flush=True)
        if abs(tried[-1]["spearman"]) > args.max_abs_spearman:
            raise SystemExit(f"no seed within +/-{args.max_abs_spearman} after {len(tried)} tries")
    args.seed = rnd.seed
    qm = QuantileMap.fit(raw, human)
    mapped = qm(raw)
    rank_corr = float(np.corrcoef(np.argsort(np.argsort(raw)), np.argsort(np.argsort(human)))[0, 1])
    Path(args.out).write_text(json.dumps({
        "seed": args.seed, "window": args.window, "target_detector": args.target_detector, "gen0": args.gen0, "n_units": len(units), "base": rnd.base_model_id,
        "base_revision": rnd.base_revision, "raw_mean": float(np.mean(raw)), "raw_std": float(np.std(raw)),
        "spearman_raw_vs_editlens_human": rank_corr, "seed_search": tried if args.max_abs_spearman is not None else None,
        "max_abs_spearman": args.max_abs_spearman,
        "mapped_log10_human_mean": float(np.mean(np.log10(np.clip(mapped, 1e-6, 1)))),
        "editlens_log10_human_mean": float(np.mean(np.log10(np.clip(human, 1e-6, 1)))),
        "qmap": qm.to_json()}, indent=2))
    print(f"fit on {len(units)} units; spearman(raw, editlens human) = {rank_corr:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
