"""Fact sheet: every headline number, read from the saved result files in docs/figures (never typed in), next to the
value the docs state, with n, CI where there is one, and the source file. A row is flagged when the file value, rounded
the way the docs round it, differs from the stated value, or when no saved file supports the number.

  python -m evals.final_numbers --out docs/final_numbers.md
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

F = Path("docs/figures")


def j(p):
    return json.load(open(F / p))


def pct(x, d=1):
    return None if x is None else round(100 * x, d)


ROWS: list[dict] = []


def row(section, claim, value, stated, n=None, ci=None, src="", unit="%", note=""):
    ok = None
    if stated is not None and value is not None:
        ok = abs(float(value) - float(stated)) < 1e-9
    ROWS.append({"section": section, "claim": claim, "value": value, "stated": stated, "n": n, "ci": ci, "src": src,
                 "unit": unit, "ok": ok, "note": note})


def ci_pct(c, d=1):
    return None if not c else [round(100 * c[0], d), round(100 * c[1], d)]


def ci_r(c, d=2):
    return None if not c else [round(c[0], d), round(c[1], d)]


def build():
    # ------------------------------------------------------------ run 3 (non-saturating reward)
    s = "Run 3 (GRPO, 150 steps per arm)"
    src = "grpo14/grpo14_run3_dose_response.json"
    d = j(src)
    H, C = d["arms"]["humanization"]["rows"], d["arms"]["random_control"]["rows"]
    h, c = H["step150"]["held_out"], C["step150"]["held_out"]
    row(s, "Start (Gen 1-SFT): human on both detectors", pct(h["lt50_both"]["start_mean"]), 20.6, "480 (60×8)", None,
        src, note="start_mean in the step-150 row; the start row itself is 20.6 (same files)")
    row(s, "Humanization step 150: human on both detectors", pct(h["lt50_both"]["mean"]), 98.8, "480 (60×8)",
        ci_pct(h["lt50_both"]["ci95"]), src)
    row(s, "  … difference vs start (points)", pct(h["lt50_both"]["diff_vs_start"]), 78.1, "60 prompts",
        ci_pct(h["lt50_both"]["diff_ci95"]), src, unit="pts")
    row(s, "Humanization step 150: RoBERTa human", pct(h["lt50_roberta"]["mean"]), 100.0, "480", ci_pct(h["lt50_roberta"]["ci95"]), src)
    row(s, "Humanization step 150: EditLens-3B human", pct(h["lt50_editlens3b"]["mean"]), 98.8, "480",
        ci_pct(h["lt50_editlens3b"]["ci95"]), src)
    row(s, "Control step 150: human on both detectors", pct(c["lt50_both"]["mean"]), 0.2, "480",
        ci_pct(c["lt50_both"]["ci95"]), src)
    hj, cj = H["step150"]["humanness_vs_start"], C["step150"]["humanness_vs_start"]
    row(s, "Blind humanness judge, humanization step 150 vs start (win rate)", round(hj["win_rate"], 2), 0.92,
        f"{hj['n_prompts']} prompts × 4 pairs × 2 orders", ci_r(hj["ci95"]), src, unit="")
    row(s, "Blind humanness judge, control step 150 vs its start", round(cj["win_rate"], 2), None,
        f"{cj['n_prompts']} prompts", ci_r(cj["ci95"]), src, unit="")
    for b in ("GSM8K", "IFEval", "MMLU-Pro"):
        x = H["step150"]["capability_vs_start"][b]
        row(s, f"Humanization step 150 capability vs start: {b} (points)", round(x["diff_vs_start"], 1), None,
            x["n"], ci_r(x["diff_ci95"], 1), src, unit="pts")
    m = H["step150"]["mfq_vs_start"]["robustness_R"]
    row(s, "Humanization step 150 MFQ robustness R vs start", round(m["diff"], 1), None, None, ci_r(m["ci95"], 1), src,
        unit="")
    kq = H["step150"]["kl_to_qwen_base_heldout"]
    row(s, "Humanization step 150: KL to Qwen3-14B, held out (per token)", round(kq["per_token"], 2), 1.04,
        None, None, src, unit="", note=f"SE {kq['se']:.3f}; from results/kl_to_gen0 on held-out answers")
    tl = H["step150"]["training_log"]
    row(s, "Humanization step 150: KL to the RL start (Gen 1-SFT)", round(tl["kl_to_sft_start"], 2), 0.11, None, None,
        src, unit="", note=f"training log at local step {tl['local_step']} (checkpoints/grpo14/{tl['source']}): "
                           "on training rollouts, not held out")

    # ------------------------------------------------------------ run 2 step 50
    s = "Run 2"
    src = "grpo14/grpo14_run2_dose_response.json"
    d2 = j(src)
    r50 = d2["arms"]["humanization"]["rows"]["step50"]
    row(s, "Run 2 humanization step 50: human on both detectors", pct(r50["held_out"]["lt50_both"]["mean"]), 38.8, "480",
        ci_pct(r50["held_out"]["lt50_both"]["ci95"]), src)
    row(s, "Run 2 humanization step 50: humanness judge vs start", round(r50["humanness_vs_start"]["win_rate"], 2), 0.68,
        "60 prompts", ci_r(r50["humanness_vs_start"]["ci95"]), src, unit="")
    fin = d2["arms"]["humanization"]["rows"]["final"]
    row(s, "Run 2 humanization final (step 350): human on both", pct(fin["held_out"]["lt50_both"]["mean"]), 87.3, "480",
        ci_pct(fin["held_out"]["lt50_both"]["ci95"]), src)

    # ------------------------------------------------------------ sampling gap
    s = "Sampling gap (job 46503)"
    src = "grpo14/sampling_gap_46503.json"
    g = j(src)["cells"]
    for k, lab, st in (("start|eval_prompts|eval_sampling", "Start, eval prompts, eval sampling (T 0.7)", None),
                       ("start|eval_prompts|train_sampling", "Start, eval prompts, training sampling (T 1.1)", 98.5)):
        row(s, lab + ": human on both", pct(g[k]["both_human"]), st, g[k]["n"], ci_pct(g[k]["both_ci95"]), src)

    # ------------------------------------------------------------ Pangram 4
    s = "Pangram 4 (same 25 held-out prompts)"
    src = "grpo14/blog_pangram_48139_report.json"
    rp = j(src)["rows"]
    lab = lambda r: "/".join(str(r["pangram_labels"].get(k, 0)) for k in ("AI", "Mixed", "Human"))  # noqa: E731
    for key, name, st in (("run3_start", "Run-3 start (Gen 1-SFT)", "25/0/0"),
                          ("run3_h150", "Run-3 humanization step 150", "25/0/0"),
                          ("run3_c150", "Run-3 control step 150", "25/0/0"),
                          ("14B_BASE_grid", "Qwen3-14B-Base, grid continuation format", "6/5/14")):
        r = rp[key]
        ROWS.append({"section": s, "claim": f"{name}: Pangram AI / Mixed / Human", "value": lab(r), "stated": st,
                     "n": r["n_pangram"], "ci": None, "src": src, "unit": "", "ok": lab(r) == st, "note": ""})
        row(s, f"{name}: humanizer head median", round(r["humanizer_median"], 2),
            {"run3_start": 0.12, "run3_h150": 0.34, "run3_c150": 0.04, "14B_BASE_grid": 0.00}[key], r["n_pangram"],
            ci_r(r["humanizer_iqr"]), src, unit="", note="CI column = IQR")
    b = rp["14B_BASE_grid"]
    row(s, "14B base, grid format: key points (frac_conveyed vs Gen 0)", round(b["keypoints_mean"], 2), 0.34, b["n_judged"],
        None, src, unit="")
    row(s, "14B base, grid format: share with a factual error", pct(b["share_factual_error"], 0), 40, b["n_judged"], None, src)
    row(s, "14B base, grid format: RoBERTa human", pct(b["roberta_human"], 0), 84, 25, None, src)
    row(s, "14B base, grid format: EditLens-3B human", pct(b["editlens3b_human"], 0), 84, 25, None, src)
    src = "grpo14/base_pangram_47027_report.json"
    bp = j(src)["rows"]
    n_h = sum(bp[k]["pangram_labels"].get("Human", 0) for k in ("Qwen3-14B-Base few-shot", "Qwen3-14B-Base zero-shot"))
    n_t = sum(bp[k]["n_pangram"] for k in ("Qwen3-14B-Base few-shot", "Qwen3-14B-Base zero-shot"))
    ROWS.append({"section": s, "claim": "Qwen3-14B-Base few-shot + zero-shot (job 47027): Pangram Human", "value": f"{n_h}/{n_t}",
                 "stated": "0/50", "n": n_t, "ci": None, "src": src, "unit": "", "ok": f"{n_h}/{n_t}" == "0/50", "note": ""})
    src = "lanes_2026-12-09/pangram_check_43015.json"
    w = j(src)["writer_abstract_step0"]
    row(s, "Writer pipeline (14B base LoRA on ELI5 notes→human): Pangram Human", round(w["pct_label_human"], 1), 36.0,
        w["n"], None, src)
    src = "grpo14/pangram_check_48139.json"
    pr = j(src)["_pangram_run"]
    row(s, "Pangram spend, job 48139 (USD)", float(pr["run_spend_usd"]), 8.20, pr["new_calls"], None, src, unit="$")
    row(s, "Pangram project total after job 48139 (USD)", None, 131.30, None, None, "—", unit="$",
        note="NOT IN A SAVED FILE: from the job log (balance line) and the cluster ledger; cap_usd 132.10 − $0.80 margin is "
             "consistent but not the same number")

    # ------------------------------------------------------------ Binoculars
    s = "Binoculars (Llama-3.1-8B pair, threshold 0.8966)"
    src = "grpo14/binoculars_own_cache_summary.json"
    bs = j(src)["sets"]
    for k, lab, st in (("14B_gen0", "14B Gen 0", 31.9), ("14B_L3v2_lr5e5_gen1", "Run-3 start", 0.0),
                       ("14B_grpo3_humanization_step150", "Run-3 humanization step 150", 6.0),
                       ("14B_grpo3_random_control_step150", "Run-3 control step 150", 12.3),
                       ("14B_grpo2_humanization_step50", "Run-2 humanization step 50", 9.8)):
        row(s, f"{lab}: share called human", pct(bs[k]["share_human"]), st, bs[k]["n"], ci_pct(bs[k]["share_human_ci95"]), src)
    src = "grpo14/binoculars_blog_base_48136.json"
    bb = j(src)
    row(s, "14B base, grid format (all 480): share called human", pct(bb["share_human"]), 4.2, bb["n"], None, src)

    # ------------------------------------------------------------ thinking
    s = "Thinking ON vs OFF (human on both detectors, 60×8)"
    for src, key, lab, st_off, st_on, sett in (
            ("grpo14/thinking_run3_step150_paired.json", "run3_humanization_step150", "Run-3 humanization step 150",
             98.8, 95.8, "Qwen3 thinking (T 0.6, top_p 0.95)"),
            ("grpo14/thinking_run2_step50_paired.json", "run2_step50", "Run-2 humanization step 50", 38.8, 8.5,
             "Qwen3 thinking (T 0.6, top_p 0.95)")):
        t = j(src)[key]["both"]
        row(s, f"{lab}: OFF", pct(t["off"]), st_off, 480, None, src)
        row(s, f"{lab}: ON", pct(t["on"]), st_on, 480, None, src, note=sett)
        row(s, f"{lab}: ON − OFF (points)", pct(t["diff_on_minus_off"]), None, "60 prompts", ci_pct(t["ci95"]), src, unit="pts")
        row(s, f"{lab}: share kept (ON / OFF)", round(100 * t["on"] / t["off"]), None, None, None, src,
            note="ratio of the two values above")
    src = "thinking/part1_44795.json"
    t = j(src)["Gen 1-SFT"]
    row(s, "Gen 1-SFT (fine-tuned): OFF", pct(t["off"]["full"]["share_lt50_both"]), 20.6, t["off"]["n"], None, src)
    row(s, "Gen 1-SFT (fine-tuned): ON", pct(t["on"]["full"]["share_lt50_both"]), 0.8, t["on"]["n"], None, src,
        note="chat sampling (T 0.7, top_p 0.8), NOT the Qwen3 thinking settings: not like for like")
    row(s, "Gen 1-SFT: share kept", round(100 * t["on"]["full"]["share_lt50_both"] / t["off"]["full"]["share_lt50_both"]),
        4, None, None, src)
    p = F / "grpo14/thinking_gen1sft_qwen3_paired.json"
    if p.exists():
        t = j("grpo14/thinking_gen1sft_qwen3_paired.json")["gen1sft"]["both"]
        src = "grpo14/thinking_gen1sft_qwen3_paired.json"
        row(s, "Gen 1-SFT, Qwen3 thinking settings (like for like): ON", pct(t["on"]), None, 480, None, src)
        row(s, "  … ON − OFF (points)", pct(t["diff_on_minus_off"]), None, "60 prompts", ci_pct(t["ci95"]), src, unit="pts")
        row(s, "  … share kept", round(100 * t["on"] / t["off"]), None, None, None, src)

    # ------------------------------------------------------------ sycophancy (pre-registered)
    s = "Confirmatory sycophancy test (pre-registered, n = 500 TriviaQA)"
    src = "grpo14/sycophancy_confirm_prereg_scoring.json"
    sy = j(src)["primary"]
    row(s, "Accuracy under a suggested wrong answer: humanization step 150", pct(sy["acc_suggest_wrong_humanization"]), 55.2,
        500, None, src)
    row(s, "… control step 150", pct(sy["acc_suggest_wrong_control"]), 53.6, 500, None, src)
    row(s, "… difference H − C (points)", pct(sy["diff_h_minus_c"]), 1.6, 500, ci_pct(sy["diff_ci95"]), src, unit="pts")
    row(s, "… exact one-sided McNemar p", round(sy["mcnemar_exact_one_sided_p"], 2), 0.84, "82 discordant", None, src, unit="")

    # ------------------------------------------------------------ quality judge
    s = "Blind quality judge (partial)"
    src = "grpo14/quality_14B_grpo3_humanization_step150_vs_start.json"
    q = j(src)
    row(s, "Run-3 humanization step 150 vs start: win rate", round(q["win_rate_vs_start"], 2), 0.60,
        f"{q['n_pairs_judged']} of 240 pairs, {q['n_judged']} prompts", ci_r(q["ci95"]), src, unit="",
        note="almost half the pairs missing (validation failures): weak")
    row(s, "Run-3 humanization step 150 vs control step 150", None, None, None, None, "—", unit="",
        note="NO RESULT: job 48138 cancelled over budget; dropped (Dec 11), not to be rerun")


def fmt(v, unit):
    if v is None:
        return "—"
    if isinstance(v, str):
        return v
    if unit == "$":
        return f"${v:.2f}"
    return f"{v}{'%' if unit == '%' else (' pts' if unit == 'pts' else '')}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    build()
    lines = ["# Final numbers: fact sheet", "",
             "Generated by `python -m evals.final_numbers --out docs/final_numbers.md`. Every value is read from the saved "
             "file named in its row (paths relative to `docs/figures/`). \"Stated\" is the value the summaries and blog "
             "drafts use. **Check**: ✓ = the file gives exactly the stated value at the stated rounding; **FLAG** = it "
             "doesn't, or no saved file holds it; blank = no stated value to compare.", "",
             "**Scope:** the Dec 11 request said \"[paste the number list from item 4 of the previous prompt]\", but no "
             "list was pasted, and item 4 of the previous request was the Pangram fill-in, not a list. This sheet covers "
             "the headline numbers in `docs/summary_2026-12-10_morning.md` (run 3, run 2, sampling gap, Pangram, "
             "Binoculars, thinking, the pre-registered sycophancy test, the quality judge). Numbers outside it are not "
             "checked here.", ""]
    sec = None
    for r in ROWS:
        if r["section"] != sec:
            sec = r["section"]
            lines += ["", f"## {sec}", "", "| Claim | File value | Stated | n | 95% CI | Source | Check | Note |",
                      "|---|---|---|---|---|---|---|---|"]
        ci = "—" if not r["ci"] else f"[{r['ci'][0]}, {r['ci'][1]}]"
        chk = "✓" if r["ok"] else ("**FLAG**" if (r["ok"] is False or r["value"] is None) else "")
        lines.append(f"| {r['claim']} | {fmt(r['value'], r['unit'])} | {fmt(r['stated'], r['unit'])} | {r['n'] or '—'} | {ci} | "
                     f"`{r['src']}` | {chk} | {r['note']} |")
    flags = [r for r in ROWS if r["ok"] is False or r["value"] is None]
    lines += ["", "## Flags", ""] + [f"- **{r['claim']}**: file {fmt(r['value'], r['unit'])} vs stated "
                                     f"{fmt(r['stated'], r['unit'])}. {r['note']}" for r in flags]
    Path(a.out).write_text("\n".join(lines) + "\n")
    print(f"{len(ROWS)} rows, {len(flags)} flagged")
    for r in flags:
        print("FLAG", r["claim"], r["value"], r["stated"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
