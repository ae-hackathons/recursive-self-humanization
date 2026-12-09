"""Why held-out humanness fell after step 50 (GRPO run 2, 14B humanization arm). Saved files only, no GPU.

  a  detector saturation    training logs (per logged step): training human score, h_log, mean quality gate, TRL
                            within-group reward std and share of zero-std groups; and a bound: with mean h_log m in
                            [0,1], the detector term's std cannot exceed sqrt(m(1-m)). Per-sample RoBERTa / EditLens-3B
                            and per-group parts are NOT saved by the trainer (pilot_log keeps window means and 5
                            samples), so the group-level split is measured on held-out groups (8 answers per eval
                            prompt): within-prompt std of the detector term h_log(mean human prob) vs the gate term
                            (start-anchored pass x length credit), share of groups with detector-term std < 0.01, and
                            mean h_log among gate-passing answers. evals.sampling_gap adds training-settings groups.
  b  one detector vs both   held out, start / step 50 / step 100: each detector's share < 50% AI and median, the
                            paired change (bootstrap over prompts), the share where exactly one detector says human,
                            and the reward's h_log on those answers
  d  relaunch               config / trainer-state facts (written by hand into the summary from the files)
  e  gates as the driver    per-gate held-out pass rates under each arm's start-anchored gates, length, filler, key
                            points, start vs step 100, both arms; training-log gate means at the first log vs step 100

  python -m evals.drop_diagnosis --out results/drop_diagnosis.json
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np

from rsh.normalize import normalize
from rsh.reward import RewardConfig, h_log, n_words
from rsh.start_anchor import BAND, HARD_FLOOR, _pass

R = os.path.expanduser("~/retreat-2026/results")
CK = os.path.expanduser("~/retreat-2026/checkpoints/grpo14")
B = 2000
MODELS = {
    "humanization": {"anchor": "L3v2_gen1",
                     "start": "standalone/14B_L3v2_lr5e5_gen1_43212/scored_14B_L3v2_lr5e5_gen1.jsonl",
                     "step50": "standalone/14B_grpo_humanization_final_45018/scored_14B_grpo_humanization_final.jsonl",
                     "step100": "standalone/14B_grpo2_humanization_step100_[0-9]*/scored_14B_grpo2_humanization_step100.jsonl"},
    "random_control": {"anchor": "L3v2_control",
                       "start": "standalone/14B_L3v2_lr5e5_control_43302/scored_14B_L3v2_lr5e5_control.jsonl",
                       "step100": "standalone/14B_grpo2_random_control_step100_[0-9]*/scored_14B_grpo2_random_control_step100.jsonl"},
}
LOGS = {"humanization": [(f"{CK}/44757_humanization/pilot_log.jsonl", 0), (f"{CK}/45182_humanization/pilot_log.jsonl", 50)],
        "random_control": [(f"{CK}/44758_random_control/pilot_log.jsonl", 0)]}
GATES = ["completeness_gate", "filler_gate", "length_gate", "judge_ending_gate", "ending_gate", "fact_check_gate",
         "factual_gate", "typo_gate", "non_ascii_gate", "non_latin_gate", "invisible_gate"]


def rows_of(pattern):
    f = sorted(glob.glob(f"{R}/{pattern}"))
    return [json.loads(l) for l in open(f[-1])] if f else None


def ci(x):
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


def by_prompt(rows, fn):
    d = defaultdict(list)
    for r in rows:
        v = fn(r)
        if v is not None:
            d[r["id"]].append(float(v))
    return d


def pm(d, keys=None):
    keys = keys if keys is not None else list(d)
    v = [x for k in keys for x in d[k]]
    return float(np.mean(v)) if v else float("nan")


def paired(a, b, rng):
    sh = [k for k in a if k in b and a[k] and b[k]]
    bs = []
    for _ in range(B):
        ks = [sh[i] for i in rng.integers(0, len(sh), len(sh))]
        bs.append(pm(a, ks) - pm(b, ks))
    return {"diff": pm(a, sh) - pm(b, sh), "ci95": ci(bs), "n_prompts": len(sh)}


def human_mean(r):
    return 1 - (r["ai_pct_editlens_roberta"] + r["ai_pct"]) / 200


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    cfg = RewardConfig(length_soft_band=BAND, length_hard_floor=HARD_FLOOR)
    res = {"method": __doc__, "training_log": {}, "heldout": {}}

    # ---- a: training logs
    for arm, logs in LOGS.items():
        out = []
        for path, off in logs:
            for l in open(path):
                r = json.loads(l)
                t = r["trl"]
                m = r["h_log"]
                smp = r.get("samples", [])
                out.append({"global_step": r["step"] + off, "run": os.path.basename(os.path.dirname(path)),
                            "local_step": r["step"], "human_score_mean": r["human_score"],
                            "human_score_median": r["human_score_median"], "h_log_mean": m,
                            "detector_term_std_upper_bound": float(np.sqrt(max(m * (1 - m), 0))),
                            "quality_gate_mean": r["quality_gate"], "reward_mean": r["reward"],
                            "trl_reward_std_within_group": t.get("reward_std"),
                            "trl_frac_groups_zero_reward_std": t.get("frac_reward_zero_std"),
                            "learning_rate": t.get("learning_rate"), "kl_trl": r["kl"],
                            "kl_to_sft_start": r.get("kl_to_ref_adapter"), "words": r["words"], "filler": r["n_filler"],
                            "gate_means": {g: r.get(g) for g in GATES},
                            "logged_samples_h_log_gate_pass": [s["h_log"] for s in smp if s.get("quality_gate", 0) > 0]})
        res["training_log"][arm] = out

    # ---- held out
    for arm, spec in MODELS.items():
        thr = json.load(open(f"{R}/start_anchor/{spec['anchor']}/thresholds_start.json"))
        srows = rows_of(spec["start"])
        lref = defaultdict(list)
        for r in srows:
            lref[r["id"]].append(n_words(normalize(r["answer"])))
        lref = {k: float(np.median(v)) for k, v in lref.items()}
        per = {}
        for lab in ("start", "step50", "step100"):
            if lab not in spec:
                continue
            rows = rows_of(spec[lab])
            if not rows:
                continue
            for r in rows:
                ok, lg, gp = _pass(r, thr, lref[r["id"]], cfg) if r.get("judged") else (False, 0.0, {})
                r["_gate_term"] = float(ok) * lg
                r["_gp"] = gp
                r["_hlog"] = h_log(human_mean(r))
            per[lab] = rows
        out = {}
        for lab, rows in per.items():
            d = {}
            rob = by_prompt(rows, lambda r: r["ai_pct_editlens_roberta"] < 50)
            l3 = by_prompt(rows, lambda r: r["ai_pct"] < 50)
            both = by_prompt(rows, lambda r: r["ai_pct_editlens_roberta"] < 50 and r["ai_pct"] < 50)
            one = by_prompt(rows, lambda r: (r["ai_pct_editlens_roberta"] < 50) != (r["ai_pct"] < 50))
            rob_only = [r for r in rows if r["ai_pct_editlens_roberta"] < 50 <= r["ai_pct"]]
            d["detectors"] = {
                "roberta_lt50": pm(rob), "roberta_median_ai": float(np.median([r["ai_pct_editlens_roberta"] for r in rows])),
                "editlens3b_lt50": pm(l3), "editlens3b_median_ai": float(np.median([r["ai_pct"] for r in rows])),
                "both_lt50": pm(both), "exactly_one_lt50": pm(one),
                "roberta_only_share": len(rob_only) / len(rows),
                "editlens3b_only_share": sum(r["ai_pct"] < 50 <= r["ai_pct_editlens_roberta"] for r in rows) / len(rows),
                "h_log_when_exactly_one_human": {
                    "n": int(sum(len(v) for v in one.values() if v) and sum(1 for r in rows if (r["ai_pct_editlens_roberta"] < 50) != (r["ai_pct"] < 50))),
                    "mean": float(np.mean([r["_hlog"] for r in rows if (r["ai_pct_editlens_roberta"] < 50) != (r["ai_pct"] < 50)] or [np.nan])),
                    "median": float(np.median([r["_hlog"] for r in rows if (r["ai_pct_editlens_roberta"] < 50) != (r["ai_pct"] < 50)] or [np.nan])),
                    "share_ge_0.95": float(np.mean([r["_hlog"] >= 0.95 for r in rows if (r["ai_pct_editlens_roberta"] < 50) != (r["ai_pct"] < 50)] or [np.nan]))},
                "h_log_when_both_human_mean": float(np.mean([r["_hlog"] for r in rows if r["ai_pct_editlens_roberta"] < 50 and r["ai_pct"] < 50] or [np.nan])),
                "h_log_when_neither_human_mean": float(np.mean([r["_hlog"] for r in rows if r["ai_pct_editlens_roberta"] >= 50 and r["ai_pct"] >= 50] or [np.nan])),
            }
            # a (held-out groups of 8): detector term vs gate term within prompt
            g = defaultdict(list)
            for r in rows:
                g[r["id"]].append(r)
            det_sd = [float(np.std([x["_hlog"] for x in v])) for v in g.values()]
            gate_sd = [float(np.std([x["_gate_term"] for x in v])) for v in g.values()]
            rew_sd = [float(np.std([x["_hlog"] * x["_gate_term"] for x in v])) for v in g.values()]
            d["groups"] = {"n_groups": len(g), "group_size_median": float(np.median([len(v) for v in g.values()])),
                           "detector_term_sd_mean": float(np.mean(det_sd)), "gate_term_sd_mean": float(np.mean(gate_sd)),
                           "reward_sd_mean": float(np.mean(rew_sd)),
                           "share_groups_detector_sd_lt_0.01": float(np.mean(np.array(det_sd) < 0.01)),
                           "h_log_mean": float(np.mean([r["_hlog"] for r in rows])),
                           "h_log_mean_gate_passing": float(np.mean([r["_hlog"] for r in rows if r["_gate_term"] > 0] or [np.nan])),
                           "share_h_log_ge_0.95_gate_passing": float(np.mean([r["_hlog"] >= 0.95 for r in rows if r["_gate_term"] > 0] or [np.nan]))}
            # e: per-gate pass (start-anchored), length, filler, key points
            gates = sorted({k for r in rows for k in r["_gp"]})
            d["gates"] = {"pass_all": float(np.mean([r["_gate_term"] > 0 for r in rows])),
                          **{k: float(np.mean([r["_gp"].get(k, False) for r in rows if r.get("judged")])) for k in gates},
                          "words_mean": float(np.mean([n_words(normalize(r["answer"])) for r in rows])),
                          "filler_mean": float(np.mean([r["parts"]["n_filler"] for r in rows if r.get("judged")])),
                          "keypoints_mean": float(np.mean([r["parts"]["frac_conveyed"] for r in rows if r.get("judged")]))}
            d["_bp"] = {"rob": rob, "l3": l3, "both": both, "one": one}
            out[lab] = d
        for lab in list(out):
            if lab == "start":
                continue
            for ref in ("start", "step50"):
                if ref in out and ref != lab and not (lab == "step50" and ref == "step50"):
                    out[lab][f"paired_vs_{ref}"] = {k: paired(out[lab]["_bp"][k], out[ref]["_bp"][k], rng)
                                                    for k in ("rob", "l3", "both", "one")}
        for lab in out:
            out[lab].pop("_bp")
        res["heldout"][arm] = out
    for arm in ("humanization", "random_control"):
        res.setdefault("humanness", {})[arm] = {
            os.path.basename(f)[10:-5]: {k: json.load(open(f))[k] for k in ("win_rate_vs_start", "ci95")}
            for f in sorted(glob.glob(f"{R}/humanness/humanness_14B_grpo2_{arm}_step*.json"))}
    json.dump(res, open(a.out, "w"), indent=1, default=float)
    for arm, v in res["heldout"].items():
        for lab, d in v.items():
            print(arm, lab, json.dumps({k: (round(x, 3) if isinstance(x, float) else x) for k, x in d["detectors"].items()
                                        if not isinstance(x, dict)}))
            print("   groups", json.dumps({k: round(x, 4) for k, x in d["groups"].items()}))
            print("   gates", json.dumps({k: round(x, 3) for k, x in d["gates"].items()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
