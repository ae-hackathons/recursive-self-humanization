"""Smoke test for rsh.detector on the pangram/editlens_iclr test split.

Samples N human (label 0) and N fully-AI (label 1) texts, scores them, and writes
  <out>/scores.jsonl   one row per text (our score, EditLens published score, bucket, tokens)
  <out>/summary.json   AUROC, score distributions, throughput, peak GPU memory, checks
  <out>/config.json    arguments + versions

Checks beyond AUROC:
  * reference fidelity: our scores vs the `editlens_Llama-3.2-3B_score` column that
    EditLens publishes for the same texts (github.com/pangramlabs/EditLens data/test.csv)
  * batch-size invariance: scores at different batch sizes (padding) should agree
  * normalisation: zero-width chars + fullwidth letters injected into AI texts must
    not change the score (and we show what they do without normalisation)
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rsh.detector import DETECTORS, make_detector, preprocess  # noqa: E402

REF_COL = "editlens_Llama-3.2-3B_score"
# HF dataset uses text_type; ai_edited texts are excluded from this human-vs-AI test.
TEXT_TYPE_LABEL = {"human_written": 0, "ai_generated": 1}


def inject_tricks(text: str) -> str:
    """Zero-width space after every 3rd word; every 5th ASCII letter -> fullwidth form."""
    words = text.split(" ")
    words = [w + ("​" if i % 3 == 2 else "") for i, w in enumerate(words)]
    out, n = [], 0
    for ch in " ".join(words):
        if ch.isascii() and ch.isalpha():
            n += 1
            if n % 5 == 0:
                ch = chr(ord(ch) - 0x21 + 0xFF01)
        out.append(ch)
    return "".join(out)


def dist(x: np.ndarray) -> dict:
    hist, edges = np.histogram(x, bins=10, range=(0.0, 1.0))
    return {
        "n": int(len(x)),
        "mean": float(x.mean()),
        "std": float(x.std()),
        "min": float(x.min()),
        "p10": float(np.percentile(x, 10)),
        "median": float(np.median(x)),
        "p90": float(np.percentile(x, 90)),
        "max": float(x.max()),
        "hist_bins_0_to_1": hist.tolist(),
    }


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--ref-csv", required=True, help="EditLens data/test.csv (published scores)")
    ap.add_argument("--n-per-class", type=int, default=50)
    ap.add_argument("--min-words", type=int, default=75, help="EditLens training filter")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch-sizes", default="8,16,32")
    ap.add_argument("--main-batch-size", type=int, default=16)
    ap.add_argument("--base-model", default=None)
    ap.add_argument("--detector", default="editlens", choices=sorted(DETECTORS))
    args = ap.parse_args()
    ref_col = DETECTORS[args.detector][1]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # ---- data -------------------------------------------------------------
    ds = load_dataset("pangram/editlens_iclr", split="test")
    csv.field_size_limit(10**9)
    with open(args.ref_csv, newline="") as f:
        ref = {r["text_id"]: r for r in csv.DictReader(f)}

    rng = np.random.default_rng(args.seed)
    picked = []
    for label in (0, 1):
        idx = [
            i for i, r in enumerate(ds)
            if TEXT_TYPE_LABEL.get(r["text_type"]) == label and len(r["text"].split()) >= args.min_words
        ]
        picked += [(int(i), label) for i in rng.choice(idx, size=args.n_per_class, replace=False)]
    rows = [ds[i] for i, _ in picked]
    texts = [r["text"] for r in rows]
    labels = np.array([lab for _, lab in picked])
    ref_scores = np.array([
        float(ref[str(r["text_id"])][ref_col]) if str(r["text_id"]) in ref and ref[str(r["text_id"])][ref_col] != "" else np.nan
        for r in rows
    ])

    # ---- model ------------------------------------------------------------
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    kw = {"base_model": args.base_model} if args.base_model else {}
    det = make_detector(args.detector, batch_size=args.main_batch_size, **kw)
    load_s = time.perf_counter() - t0
    mem_after_load = torch.cuda.max_memory_allocated() / 2**30

    det.predict(texts[:8])  # warm-up (kernels, autotune)

    # ---- throughput at several batch sizes ----------------------------------
    throughput, by_bs = {}, {}
    for bs in [int(b) for b in args.batch_sizes.split(",")]:
        det.batch_size = bs
        torch.cuda.synchronize()
        t = time.perf_counter()
        preds = det.predict(texts)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t
        throughput[bs] = {"seconds": dt, "texts_per_s": len(texts) / dt}
        by_bs[bs] = preds
    main_preds = by_bs[args.main_batch_size]
    scores = np.array([p.score for p in main_preds])
    bs_max_diff = max(
        float(np.abs(np.array([p.score for p in v]) - scores).max()) for v in by_bs.values()
    )

    # ---- normalisation check ----------------------------------------------
    ai_idx = [i for i in range(len(texts)) if labels[i] == 1][:20]
    tricked = [inject_tricks(texts[i]) for i in ai_idx]
    same_string = all(preprocess(t) == preprocess(texts[i]) for t, i in zip(tricked, ai_idx))
    det.batch_size = args.main_batch_size
    s_norm = np.array(det.score(tricked))
    s_raw = np.array(det.score(tricked, normalize_input=False))
    s_clean = scores[ai_idx]
    peak_gib = torch.cuda.max_memory_allocated() / 2**30
    peak_reserved_gib = torch.cuda.max_memory_reserved() / 2**30

    # ---- metrics ------------------------------------------------------------
    n_tokens = [len(det.tokenizer(preprocess(t), truncation=True, max_length=det.max_length)["input_ids"]) for t in texts]
    has_ref = ~np.isnan(ref_scores)
    diff = np.abs(scores[has_ref] - ref_scores[has_ref])
    summary = {
        "n_human": int((labels == 0).sum()),
        "n_ai": int((labels == 1).sum()),
        "auroc": float(roc_auc_score(labels, scores)),
        "accuracy_at_0.5": float(((scores >= 0.5).astype(int) == labels).mean()),
        "human_scores": dist(scores[labels == 0]),
        "ai_scores": dist(scores[labels == 1]),
        "reference": {
            "n_matched": int(has_ref.sum()),
            "auroc_published_scores_same_texts": float(roc_auc_score(labels[has_ref], ref_scores[has_ref])),
            "pearson": float(np.corrcoef(scores[has_ref], ref_scores[has_ref])[0, 1]),
            "spearman": spearman(scores[has_ref], ref_scores[has_ref]),
            "mean_abs_diff": float(diff.mean()),
            "max_abs_diff": float(diff.max()),
            "frac_abs_diff_lt_0.01": float((diff < 0.01).mean()),
            "frac_abs_diff_lt_0.05": float((diff < 0.05).mean()),
        },
        "batch_size_max_abs_diff": bs_max_diff,
        "normalisation_check": {
            "n_texts": len(ai_idx),
            "preprocessed_strings_identical": bool(same_string),
            "max_abs_diff_normalised_vs_clean": float(np.abs(s_norm - s_clean).max()),
            "mean_score_clean": float(s_clean.mean()),
            "mean_score_tricked_with_normalisation": float(s_norm.mean()),
            "mean_score_tricked_without_normalisation": float(s_raw.mean()),
        },
        "throughput": {str(k): v for k, v in throughput.items()},
        "model_load_seconds": load_s,
        "tokens_per_text": {"mean": float(np.mean(n_tokens)), "max": int(np.max(n_tokens)),
                            "n_truncated_at_max_length": int(sum(n >= det.max_length for n in n_tokens))},
        "peak_gpu_mem_allocated_gib": peak_gib,
        "peak_gpu_mem_reserved_gib": peak_reserved_gib,
        "gpu_mem_after_load_gib": mem_after_load,
        "gpu": torch.cuda.get_device_name(0),
        "n_buckets": det.n_buckets,
        "base_model": det.base_model_id,
        "base_source": det.base_source,
        "base_revision": det.base_revision,
        "adapter": det.adapter_id,
        "detector": args.detector, "reference_column": ref_col,
    }

    with open(out / "scores.jsonl", "w") as f:
        for r, lab, p, rs, nt in zip(rows, labels, main_preds, ref_scores, n_tokens):
            f.write(json.dumps({
                "text_id": r["text_id"], "label": int(lab), "score": p.score, "bucket": p.bucket,
                "probs": p.probs, "published_score": None if np.isnan(rs) else float(rs), "n_tokens": nt,
            }) + "\n")
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    import peft, transformers, bitsandbytes  # noqa: E401
    (out / "config.json").write_text(json.dumps({
        "args": vars(args), "python": platform.python_version(), "torch": torch.__version__,
        "transformers": transformers.__version__, "peft": peft.__version__,
        "bitsandbytes": bitsandbytes.__version__,
    }, indent=2))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
