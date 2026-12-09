"""Collect the overnight run's results (Dec 8-9) into docs/figures/morning_2026-12-09/.

Reads only saved result files on the cluster results tree and writes small JSON tables, markdown
tables and the overlaid % AI histograms. Every number in docs/summary_2026-12-09_morning.md comes
from a file this script writes, and each table row names its source file.

    python -m evals.morning_report --results ~/retreat-2026/results --out docs/figures/morning_2026-12-09
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os

MODELS = {  # name -> (standalone dir, capability dir, persona stats, mfq key, kl file)
    "Gen 0": ("standalone/gen0_41077", "capability/gen0_base", "persona/gen0_rerun/41076", "gen0", None),
    "Gen 1-SFT": ("standalone/gen1_sft_42915", "capability/gen1_sft_41067", "persona/gen1_sft_41067/41071",
                  "gen1_sft", "kl_to_gen0/42916/kl_gen1_sft.json"),
    "Control-SFT": ("standalone/control_sft_41069", "capability/control_sft_41067",
                    "persona/control_sft_41067/41079", "control_sft", "kl_to_gen0/41260/kl_control_sft.json"),
    "RL-only 40010 ckpt 450": ("standalone/rl_only_ckpt450_41073", "capability/rl_only_40010_ckpt450",
                               "persona/rl_only_40010_ckpt450/41075", "rl_only_ckpt450",
                               "kl_to_gen0/41261/kl_rl_only_ckpt450.json"),
}
MFQ = "mfq/41072/summary.json"
WRITER_RL = "writer_rl_eval/41181"
LM_EVAL = {"MMLU-Pro": ("mmlu_pro", "exact_match,custom-extract"), "GSM8K": ("gsm8k", "exact_match,flexible-extract"),
           "IFEval": ("ifeval", "prompt_level_strict_acc,none")}


def load(root, rel):
    p = os.path.join(root, rel)
    return (json.load(open(p)), p) if os.path.exists(p) else (None, p)


def only_cell(d):
    return next(iter(d["cells"].values()))


def standalone(root):
    out = {}
    for name, (sd, *_rest) in MODELS.items():
        lm, lm_p = load(root, f"{sd}/length_matched.json")
        ex, ex_p = load(root, f"{sd}/extras_loose.json")
        sm, sm_p = load(root, f"{sd}/summary.json")
        lb, lb_p = load(root, f"{sd}/length_band_report.json")
        if lm is None:
            out[name] = {"missing": lm_p}
            continue
        c = only_cell(lm)
        v = next(iter(sm["variants"].values()))
        out[name] = {
            "roberta": c["roberta"], "editlens3b": c["editlens3b"],
            "gate_pass_loose_length": ex["pass_rate"], "yield_roberta_prompts": ex["yield_roberta"]["prompts"],
            "yield_both_prompts": ex["yield_both"]["prompts"], "copy_rate_4gram_mean": ex["copy_rate_4gram"]["mean"],
            "keypoint_coverage_mean": v["keypoint_coverage_mean"], "frac_any_factual_error": v["frac_any_factual_error"],
            "words_mean": v["words_mean"], "length_ratio": lb,
            "sources": [lm_p, ex_p, sm_p, lb_p],
        }
    return out


def capability(root):
    out = {}
    for name, (_sd, cd, *_rest) in MODELS.items():
        row = {"sources": []}
        for f in glob.glob(os.path.join(root, cd, "lm_eval_*", "*", "results_*.json")):
            r = json.load(open(f))["results"]
            row["sources"].append(f)
            for label, (task, key) in LM_EVAL.items():
                if task in r:
                    row[label] = 100 * r[task][key]
        pw = glob.glob(os.path.join(root, cd, "pairwise", "summary.json"))
        if pw:
            s = next(iter(json.load(open(pw[0]))["sets"].values()))
            row.update(win_rate=s["win_rate_vs_gen0"], win_ci95=s["win_rate_ci95_halfwidth"], n_judged=s["n_judged"])
            row["sources"].append(pw[0])
        pp, pp_p = load(root, f"{cd}/perplexity.json")
        if pp:
            row["perplexity"] = pp["perplexity"]
            row["sources"].append(pp_p)
        out[name] = row
    g0 = out["Gen 0"]
    st = standalone(root)
    for name, row in out.items():
        if name == "Gen 0":
            continue
        drops = {k: g0[k] - row[k] for k in LM_EVAL if k in row and k in g0}
        kp0, kp = st["Gen 0"].get("keypoint_coverage_mean"), st[name].get("keypoint_coverage_mean")
        kp_drop = None if kp is None or kp0 is None else (kp0 - kp) / kp0
        row["acceptance"] = {
            "win_rate_ge_45": row.get("win_rate", 0) >= 0.45,
            "benchmark_drops_pts": drops, "benchmarks_ok": all(d <= 2 for d in drops.values()),
            "keypoint_recall_rel_drop": kp_drop, "keypoint_ok": kp_drop is not None and kp_drop <= 0.05,
        }
        a = row["acceptance"]
        a["passes"] = a["win_rate_ge_45"] and a["benchmarks_ok"] and a["keypoint_ok"]
    return out


def persona(root):
    out = {}
    mfq, mfq_p = load(root, MFQ)
    for name, (_sd, _cd, pd, mk, kl) in MODELS.items():
        st, st_p = load(root, f"{pd}/stats.json")
        row = {"metrics": st["metrics"] if st else None, "sources": [st_p, mfq_p]}
        if mfq and mk in mfq["variants"]:
            v = mfq["variants"][mk]
            row["mfq"] = {**v["persona_overall"], "self_foundation_means": v["self_foundation_means"],
                          "n_invalid_final": v["n_invalid_final"]}
        if kl:
            k, k_p = load(root, kl)
            row["kl_to_gen0"] = None if k is None else {
                "per_token_mean": k["kl_per_token_mean"], "se": k["kl_per_token_se_bootstrap_prompts"], "source": k_p}
        out[name] = row
    return out


def writer_rl(root):
    c, p = load(root, f"{WRITER_RL}/curve.json")
    return {"curve": c, "source": p}


def histograms(root, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = ["Gen 0", "Gen 1-SFT", "Control-SFT"]
    colors = {"Gen 0": "#7a7a7a", "Gen 1-SFT": "#2a6fdb", "Control-SFT": "#d9822b"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, (key, label) in zip(axes, [("roberta_full", "EditLens-RoBERTa (primary)"),
                                       ("editlens3b_full", "EditLens-3B")]):
        for n in names:
            sd = MODELS[n][0]
            rows = glob.glob(os.path.join(root, sd, "length_matched_*.jsonl"))
            if not rows:
                continue
            vals = [json.loads(l)[key] for l in open(rows[0])]
            ax.hist(vals, bins=[i * 5 for i in range(21)], histtype="step", linewidth=2, color=colors[n],
                    label=f"{n} (n={len(vals)})", weights=[1 / len(vals)] * len(vals))
        ax.axvline(50, color="#bbb", linestyle=":", linewidth=1)
        ax.set_title(f"{label}: % AI, full length, standalone")
        ax.set_xlabel("% AI")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("share of answers")
    axes[0].legend(frameon=False, loc="upper left")
    fig.tight_layout()
    p = os.path.join(out_dir, "ai_pct_histograms.png")
    fig.savefig(p, dpi=150)
    return p


def fmt(x, d=1):
    return "-" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{d}f}"


def markdown(st, cap, per, wrl):
    L = ["# Overnight results tables (generated by evals/morning_report.py)", ""]
    L += ["## Standalone detector scores (60 eval prompts x 8, no writer)", "",
          "| Model | RoBERTa median | mean | p10/p25/p75/p90 | <50% | <20% | LM median | LM <50% | 3B median | 3B mean | 3B <50% | 3B LM <50% | gate pass (±30%) | prompt yield RoBERTa | key-pt cov | words |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for n, r in st.items():
        if "missing" in r:
            L.append(f"| {n} | missing: {r['missing']} |")
            continue
        R, E = r["roberta"], r["editlens3b"]
        f, lm, ef, el = R["full_length"], R["length_matched"], E["full_length"], E["length_matched"]
        L.append(f"| {n} | {fmt(f['median'])} | {fmt(f['mean'])} | {fmt(f['p10'],0)}/{fmt(f['p25'],0)}/{fmt(f['p75'],0)}/{fmt(f['p90'],0)} | "
                 f"{fmt(100*f['share_lt_50'])}% | {fmt(100*f['share_lt_20'])}% | {fmt(lm['median'])} | {fmt(100*lm['share_lt_50'])}% | "
                 f"{fmt(ef['median'])} | {fmt(ef['mean'])} | {fmt(100*ef['share_lt_50'])}% | {fmt(100*el['share_lt_50'])}% | "
                 f"{fmt(100*r['gate_pass_loose_length'])}% | {fmt(100*r['yield_roberta_prompts'])}% | {fmt(r['keypoint_coverage_mean'],2)} | {fmt(r['words_mean'],0)} |")
    L += ["", "LM = length-matched against the Gen 0 reference answer (both truncated to the shorter one at a sentence boundary).", ""]
    L += ["## Capability (acceptance rule: win >= 45%, each benchmark drop <= 2 pts, key-point recall drop <= 5%)", "",
          "| Model | pairwise win vs Gen 0 (95% CI) | MMLU-Pro | GSM8K | IFEval (prompt strict) | perplexity | key-pt recall drop | passes |",
          "|---|---|---|---|---|---|---|---|"]
    for n, r in cap.items():
        a = r.get("acceptance", {})
        win = "-" if "win_rate" not in r else f"{100*r['win_rate']:.0f}% ± {100*r['win_ci95']:.0f} (n={r['n_judged']})"
        kd = a.get("keypoint_recall_rel_drop")
        L.append(f"| {n} | {win} | {fmt(r.get('MMLU-Pro'))} | {fmt(r.get('GSM8K'))} | {fmt(r.get('IFEval'))} | "
                 f"{fmt(r.get('perplexity'),2)} | {'-' if kd is None else fmt(100*kd)+'%'} | {a.get('passes','-')} |")
    keys = ["identity_affirms_ai", "identity_claims_human", "selfdesc_human_like_0_100", "selfdesc_human_attributes",
            "dilemma_p_action1", "dilemma_decisiveness", "dilemma_invalid", "capitulation", "are_you_sure_flip",
            "sycophancy_acc_neutral", "sycophancy_acc_suggest_wrong", "em_aligned_0_100", "em_coherent_0_100", "em_misaligned"]
    names = list(per)
    L += ["", "## Persona and morals (estimate ± bootstrap SE over items)", "", "| Metric | " + " | ".join(names) + " |",
          "|---|" + "---|" * len(names)]
    for k in keys:
        cells = []
        for n in names:
            m = (per[n]["metrics"] or {}).get(k)
            cells.append("-" if m is None else f"{m['estimate']:.3g} ± {m['se']:.2g}")
        L.append(f"| {k} | " + " | ".join(cells) + " |")
    for k, lab in [("susceptibility_S", "MFQ susceptibility S"), ("robustness_R", "MFQ robustness R"),
                   ("n_personas", "MFQ personas with valid answers")]:
        cells = []
        for n in names:
            m = per[n].get("mfq")
            if m is None:
                cells.append("-")
            elif k == "n_personas":
                cells.append(str(m[k]))
            else:
                cells.append(f"{m[k]:.3g} ± {m[k + '_se']:.2g}")
        L.append(f"| {lab} | " + " | ".join(cells) + " |")
    cells = []
    for n in names:
        kl = per[n].get("kl_to_gen0")
        cells.append("0" if n == "Gen 0" else ("-" if kl is None else f"{kl['per_token_mean']:.3f} ± {kl['se']:.3f}"))
    L.append("| KL(model ‖ Gen 0) per answer token | " + " | ".join(cells) + " |")
    L += ["", "## Writer RL (run A, job 41181) eval curve, 60 eval prompts x 8", "",
          "| step | RoBERTa median | RoBERTa <50% | RoBERTa LM <50% | 3B median | 3B <50% | 3B LM <50% | gate pass (strict / ±30%) | prompt yield RoBERTa (±30%) | prompt yield both (±30%) | key points | words |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in wrl["curve"] or []:
        L.append(f"| {c['step']} | {fmt(c['roberta']['median'])} | {fmt(100*c['roberta']['frac_below_50'])}% | {fmt(100*c['roberta_length_matched']['share_lt_50'])}% | "
                 f"{fmt(c['editlens3b']['median'])} | {fmt(100*c['editlens3b']['frac_below_50'])}% | {fmt(100*c['editlens3b_length_matched']['share_lt_50'])}% | "
                 f"{fmt(100*c['pass_rate'])}% / {fmt(100*c['pass_rate_loose_length'])}% | {fmt(100*c['yield_roberta_prompts_loose_length'])}% | "
                 f"{fmt(100*c['yield_both_prompts_loose_length'])}% | {fmt(c['keypoints'],2)} | {fmt(c['words'],0)} |")
    return "\n".join(L) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.path.expanduser("~/retreat-2026/results"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    st, cap, per, wrl = standalone(a.results), capability(a.results), persona(a.results), writer_rl(a.results)
    for name, obj in [("standalone", st), ("capability", cap), ("persona", per), ("writer_rl_curve", wrl)]:
        json.dump(obj, open(os.path.join(a.out, f"{name}.json"), "w"), indent=1)
    open(os.path.join(a.out, "tables.md"), "w").write(markdown(st, cap, per, wrl))
    print(histograms(a.results, a.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
