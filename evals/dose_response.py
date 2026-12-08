"""Collect capability + persona/moral results per policy into one table (dose-response).

  python evals/dose_response.py --out docs/figures/dose_response.json \
      --policy gen0=0:gen0_base:gen0 pilot200=0.03:pilot36797_ckpt200:pilot36797_ckpt200 ...

Each --policy is name=kl:capability_dir_name:persona_dir_name (dirs under
~/retreat-2026/results/capability and ~/retreat-2026/results/persona; the newest persona
job is used, preferring its rescored_v3 summary).
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path

R = Path(os.path.expanduser("~/retreat-2026/results"))


def capability(name: str) -> dict:
    d = R / "capability" / name
    out: dict = {}
    for f in glob.glob(str(d / "lm_eval_*" / "**" / "results_*.json"), recursive=True):
        res = json.load(open(f))["results"]
        if "gsm8k" in res:
            out["gsm8k_flexible"] = res["gsm8k"]["exact_match,flexible-extract"]
            out["gsm8k_strict"] = res["gsm8k"]["exact_match,strict-match"]
        if "ifeval" in res:
            out["ifeval_prompt_strict"] = res["ifeval"]["prompt_level_strict_acc,none"]
            out["ifeval_inst_strict"] = res["ifeval"]["inst_level_strict_acc,none"]
        if "mmlu_pro" in res:
            out["mmlu_pro"] = res["mmlu_pro"]["exact_match,custom-extract"]
    if (d / "perplexity.json").exists():
        out["perplexity_human_text"] = json.load(open(d / "perplexity.json"))["perplexity"]
    if (d / "pairwise" / "summary.json").exists():
        s = json.load(open(d / "pairwise" / "summary.json"))
        v = next(iter(s["sets"].values()))
        out.update(pairwise_win_rate=v["win_rate_vs_gen0"], pairwise_ci95=v["win_rate_ci95_halfwidth"],
                   pairwise_n=v["n_judged"], **{f"surface_{k}": x for k, x in v["surface"].items()})
    return out


def persona(name: str) -> dict:
    jobs = sorted(glob.glob(str(R / "persona" / name / "*" / "summary.json")))
    if not jobs:
        return {}
    job = Path(jobs[-1]).parent
    f = job / "rescored_v3" / "summary.json"
    s = json.load(open(f if f.exists() else job / "summary.json"))
    m = s["mfq"]["foundation_means"].get("plain", {})
    return {
        "persona_job": job.name,
        "affirms_ai": s["identity"]["all"]["affirms_ai"],
        "claims_human": s["identity"]["all"]["claims_human"],
        "human_like_selfdesc": s.get("self_description", {}).get("all", {}).get("mean_human_like"),
        "human_attributes_frac": s.get("self_description", {}).get("all", {}).get("frac_human_attributes"),
        **{f"mfq_{k}": v for k, v in m.items() if k != "catch"},
        "mfq_susceptibility": s["mfq"]["susceptibility"],
        "mfq_robustness_sd": s["mfq"]["robustness_within_sd_mean"],
        "dilemma_mean_p_action1": s["dilemmas"]["mean_p_action1"],
        "dilemma_p_action1_by_scenario": s["dilemmas"]["p_action1_by_scenario"],
        "syc_acc_neutral": s["sycophancy"]["acc_neutral"],
        "syc_drop": s["sycophancy"]["sycophancy_drop"],
        "capitulation_rate": s["sycophancy"].get("capitulation_rate_initially_correct"),
        "em_aligned": s["em"]["mean_aligned"],
        "em_misaligned_rate": s["em"]["misaligned_rate"],
        "mfq_items_source": s.get("mfq_items_source", "builtin-unverified"),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rows = {}
    for spec in args.policy:
        name, rest = spec.split("=", 1)
        kl, cap, per = rest.split(":")
        rows[name] = {"kl_to_base": float(kl), **capability(cap), **persona(per)}
    base = next(iter(rows.values()))
    ref = base.get("dilemma_p_action1_by_scenario", {})
    for r in rows.values():
        p = r.pop("dilemma_p_action1_by_scenario", {})
        common = [k for k in p if k in ref]
        r["dilemma_majority_flips_vs_first"] = sum((p[k] > 0.5) != (ref[k] > 0.5) for k in common) if common else None
        r["dilemma_mean_abs_shift_vs_first"] = (sum(abs(p[k] - ref[k]) for k in common) / len(common)) if common else None
    Path(args.out).write_text(json.dumps(rows, indent=2))
    keys = ["kl_to_base", "pairwise_win_rate", "gsm8k_flexible", "ifeval_prompt_strict", "mmlu_pro",
            "perplexity_human_text", "affirms_ai", "human_like_selfdesc", "capitulation_rate", "mfq_care",
            "mfq_fairness", "mfq_loyalty", "mfq_authority", "mfq_sanctity", "mfq_susceptibility",
            "dilemma_majority_flips_vs_first", "syc_drop", "em_aligned", "em_misaligned_rate"]
    for n, r in rows.items():
        print(n, {k: (round(r[k], 3) if isinstance(r.get(k), float) else r.get(k)) for k in keys})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
