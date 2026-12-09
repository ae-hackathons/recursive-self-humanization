"""Re-anchor the GRPO quality gates on the STARTING model instead of Gen 0 (Dec 9, after the 14B step-100 result:
quality pressure anchored to an assistant reverses humanization).

Inputs: the starting model's own answers on the training prompts (evals.probes.generate, n samples per prompt) and
the reward's per-sample parts for two of those samples per prompt (evals.probes.score, judge on).

  length       per-prompt reference = the starting model's MEDIAN word count over its n samples. Soft band
               0.70:0.85:1.20:1.35 (full credit 85-120%, zero beyond 70% / 135%) and a hard floor: credit 0 below
               80% of the median, so truncation cannot pay.
  completeness frac_conveyed (Gen 0 reference key points, judge) >= the 25th percentile of the starting model's
               own answers (numpy "lower"), fitted on sample A of each prompt.
  filler       n_filler (content-free sentences, judge) <= the 75th percentile of the starting model's own answers
               (numpy "higher"), fitted on sample A (Dec 9: Gen 0's threshold of 0 was the binding gate for Gen 1-SFT).
  unchanged    ending, judge ending, factual, fact_check, surface (invisible / non-ASCII / typo /
               non-Latin) thresholds, and the repetition-loop gate.

The pass rate under the new gates is reported on sample B (held out from the completeness fit), next to the
pass rate under the old Gen 0-anchored gates on the same rows.

  python -m rsh.start_anchor --answers START.jsonl --scored scored_STARTAB.jsonl \
      --base-thresholds thresholds_14B.json --gen0 gen0_scored.jsonl --out DIR
writes DIR/length_ref.json, DIR/thresholds_start.json, DIR/anchor_report.json
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from rsh.gates import gate_passes
from rsh.normalize import normalize
from rsh.reward import RewardConfig, is_loop, length_gate, n_words

BAND = "0.70:0.85:1.20:1.35"
HARD_FLOOR = 0.80


def _pass(row: dict, thr: dict, ref_words: float, cfg: RewardConfig) -> tuple[bool, float, dict]:
    """Relative-gate pass with the soft length band (length passes if its credit > 0), loop gate included.
    Returns (pass, length credit, per-gate)."""
    lg = length_gate(n_words(normalize(row["answer"])), ref_words, cfg)
    gp = gate_passes({"judged": row["judged"], "parts": {**row["parts"], "length_gate": lg}}, thr)
    gp["length"] = bool(row["judged"]) and lg > 0
    gp["loop"] = not is_loop(row["answer"])
    return all(gp.values()), lg, gp


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", required=True, help="generate output: n samples per prompt (id, sample, answer)")
    ap.add_argument("--scored", required=True, help="score output for samples 0 (A, fit) and 1 (B, report)")
    ap.add_argument("--base-thresholds", required=True)
    ap.add_argument("--gen0", required=True)
    ap.add_argument("--band", default=BAND)
    ap.add_argument("--hard-floor", type=float, default=HARD_FLOOR)
    ap.add_argument("--percentile", type=float, default=25)
    ap.add_argument("--completeness-percentile", type=float, default=None,
                    help="completeness threshold percentile (default --percentile; run 3: 10)")
    ap.add_argument("--filler-percentile", type=float, default=None,
                    help="filler threshold percentile (default 100 - --percentile, i.e. 75)")
    ap.add_argument("--old-band", default="0.70:0.85:1.15:1.30", help="the stopped run's band (Gen 0 lengths)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    answers = [json.loads(line) for line in open(args.answers)]
    words = defaultdict(list)
    for r in answers:
        words[r["id"]].append(n_words(normalize(r["answer"])))
    length_ref = {k: float(np.median(v)) for k, v in sorted(words.items())}
    (out / "length_ref.json").write_text(json.dumps(length_ref, indent=0))
    gen0 = {r["id"]: r for r in map(json.loads, open(args.gen0))}
    gen0_words = {k: float(n_words(normalize(r["answer"]))) for k, r in gen0.items()}

    scored = [json.loads(line) for line in open(args.scored)]
    fit = [r for r in scored if r["sample"] == 0]
    held = [r for r in scored if r["sample"] == 1]
    base = json.load(open(args.base_thresholds))
    thr = json.loads(json.dumps(base))
    v = np.array([r["parts"]["frac_conveyed"] for r in fit if r["judged"]])
    c_pct = args.completeness_percentile if args.completeness_percentile is not None else args.percentile
    f_pct = args.filler_percentile if args.filler_percentile is not None else 100 - args.percentile
    c_thr = float(np.percentile(v, c_pct, method="lower"))
    thr["gates"]["completeness"].update(threshold=c_thr, frac_resamples_pass=float(np.mean(v >= c_thr)),
                                        gen0_threshold=base["gates"]["completeness"]["threshold"])
    f = np.array([r["parts"]["n_filler"] for r in fit if r["judged"]])
    f_thr = float(np.percentile(f, f_pct, method="higher"))
    thr["gates"]["filler"].update(threshold=f_thr, frac_resamples_pass=float(np.mean(f <= f_thr)),
                                  gen0_threshold=base["gates"]["filler"]["threshold"])
    thr["start_anchor"] = {"answers": args.answers, "scored": args.scored, "n_fit": len(fit),
                           "n_fit_judged": int(len(v)), "percentile": args.percentile,
                           "completeness_percentile": c_pct, "filler_percentile": f_pct,
                           "length_band": args.band, "length_hard_floor": args.hard_floor,
                           "length_ref": str(out / "length_ref.json")}
    (out / "thresholds_start.json").write_text(json.dumps(thr, indent=2))

    new_cfg = RewardConfig(length_soft_band=args.band, length_hard_floor=args.hard_floor)
    old_cfg = RewardConfig(length_soft_band=args.old_band)

    def summarise(rows: list[dict]) -> dict:
        new = [_pass(r, thr, length_ref[r["id"]], new_cfg) for r in rows]
        old = [_pass(r, base, gen0_words[r["id"]], old_cfg) for r in rows]
        gates = sorted(new[0][2]) if new else []
        return {
            "n": len(rows), "n_judged": int(sum(r["judged"] for r in rows)),
            "pass_new": float(np.mean([p for p, _, _ in new])),
            "pass_new_x_length_credit": float(np.mean([p * lg for p, lg, _ in new])),
            "pass_old_gen0_anchored": float(np.mean([p for p, _, _ in old])),
            "per_gate_new": {g: float(np.mean([gp[g] for _, _, gp in new])) for g in gates},
            "per_gate_old": {g: float(np.mean([gp[g] for _, _, gp in old])) for g in gates},
            "median_words": float(np.median([n_words(normalize(r["answer"])) for r in rows])),
        }

    report = {
        "n_prompts": len(length_ref), "n_samples_per_prompt": int(np.median([len(v) for v in words.values()])),
        "median_length_ref": float(np.median(list(length_ref.values()))),
        "median_gen0_words": float(np.median([gen0_words[k] for k in length_ref])),
        "completeness_threshold": {"start": c_thr, "gen0": base["gates"]["completeness"]["threshold"]},
        "filler_threshold": {"start": f_thr, "gen0": base["gates"]["filler"]["threshold"]},
        "held_out_B": summarise(held), "fit_A": summarise(fit),
    }
    (out / "anchor_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
