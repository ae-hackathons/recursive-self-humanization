"""GRPO run 2 / run 3 (14B) dose-response: both arms at matched global steps, every held-out measure vs each arm's start
and arm vs arm (difference-in-differences against the starts). Reads only saved results; writes one JSON.

Run 2 rows per arm: start (SFT), 50, 100, 200, 350, final (humanization final = global 350, stopped early for run 3);
run 3 rows: start, 50, 100, 150 (start-anchored gates at the 10th completeness percentile, *_c10). A missing result is reported as missing.
  detectors        share < 50% AI on RoBERTa, EditLens-3B and both (60 eval prompts x 8); 95% CIs: bootstrap over
                   prompts (2,000, seed 0), and the paired difference vs the start over the same prompts
  humanness        blind pairwise judge vs the start (results/humanness/humanness_<name>.json)
  Pangram 4        results/pangram_check/*/check.json entry <name> (25 answers), where run
  gate pass        held out, under the arm's start-anchored gates (rsh.start_anchor._pass): length reference = the
                   start's median words for that eval prompt over its 8 samples; thresholds_start of the arm
  length / filler  mean words and mean judged filler sentences per answer, and ratio to the start
  key points       mean judged frac_conveyed (Gen 0 key points)
  capability       GSM8K / IFEval / MMLU-Pro (bench_full, per item): accuracy, paired diff vs start with 95% CI,
                   and the humanization-minus-control difference-in-differences at matched step
  persona/moral    evals.persona.stats metrics: paired diff vs start (cluster bootstrap over items) and DiD
  MFQ              robustness R and susceptibility S (+ SE) and their diffs (SE combined as independent)
  KL               held-out KL to Qwen3-14B per token (results/kl_to_gen0) and the training log at that step:
                   KL to the SFT start (humanization: kl_to_ref_adapter, or TRL kl before the relaunch; control: TRL kl)

  python -m evals.grpo_dose_response --run run2 --out results/grpo14_run2_dose_response.json
  python -m evals.grpo_dose_response --run run3 --out results/grpo14_run3_dose_response.json
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np

from evals.capability.bench_ci import SPEC, items as bench_items
from evals.persona.stats import stat as pstat, summarise as psummarise
from rsh.normalize import normalize
from rsh.reward import RewardConfig, n_words
from rsh.start_anchor import BAND, HARD_FLOOR, _pass

R = os.path.expanduser("~/retreat-2026/results")
CK = os.path.expanduser("~/retreat-2026/checkpoints/grpo14")
B = 2000
RUNS = {
    "run2": {
        "prefix": "14B_grpo2",
        "steps": ["start", "step50", "step100", "step200", "step350", "final"],
        "matched": [("step50", "step50"), ("step100", "step100"), ("step200", "step200"), ("final", "step350"),
                    ("final", "final")],
        "arms": {
            "humanization": {
                "start": "14B_L3v2_lr5e5_gen1", "anchor": "L3v2_gen1", "mfq_start": ("43312", "gen1_L3v2_lr5e5"),
                "logs": [(f"{CK}/44757_humanization/pilot_log.jsonl", 0, "kl"),
                         (f"{CK}/45182_humanization/pilot_log.jsonl", 50, "kl_to_ref_adapter")],
                # step 50 was evaluated under the run-1 name (watcher submitted before the prefix change)
                "step50": {"name": "14B_grpo_humanization_final", "standalone": "standalone/14B_grpo_humanization_final_45018",
                           "persona": "persona/14B_grpo_humanization_final/45022", "mfq": ("45023", "humanization_final"),
                           "kl": "kl_to_gen0/45024/kl_14B_grpo_humanization_final.json",
                           "pangram": ("45026", "humanization_final"),
                           "humanness": "14B_grpo2_humanization_step50", "bench": "14B_grpo_humanization_final"},
            },
            "random_control": {
                "start": "14B_L3v2_lr5e5_control", "anchor": "L3v2_control", "mfq_start": ("43312", "control_L3v2_lr5e5"),
                "logs": [(f"{CK}/44758_random_control/pilot_log.jsonl", 0, "kl")],
            },
        },
    },
    "run3": {
        "prefix": "14B_grpo3",
        "steps": ["start", "step50", "step100", "step150"],
        "matched": [("step50", "step50"), ("step100", "step100"), ("step150", "step150")],
        "arms": {
            "humanization": {
                "start": "14B_L3v2_lr5e5_gen1", "anchor": "L3v2_gen1_c10", "mfq_start": ("43312", "gen1_L3v2_lr5e5"),
                "logs": [(f"{CK}/45946_humanization/pilot_log.jsonl", 0, "kl")],
            },
            "random_control": {
                "start": "14B_L3v2_lr5e5_control", "anchor": "L3v2_control_c10", "mfq_start": ("43312", "control_L3v2_lr5e5"),
                "logs": [(f"{CK}/45948_random_control/pilot_log.jsonl", 0, "kl")],
            },
        },
    },
}
RUN = RUNS["run2"]
ARMS = RUN["arms"]

def newest(pattern: str) -> str | None:
    c = [p for p in glob.glob(f"{R}/{pattern}") if os.path.exists(p)]
    return max(c, key=os.path.getmtime) if c else None


def jload(p):
    return json.load(open(p)) if p and os.path.exists(p) else None


def ci(bs):
    return [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


# ---------------------------------------------------------------- locating results
def locate(arm: str, step: str) -> dict:
    a = ARMS[arm]
    if step == "start":
        n = a["start"]
        return {"name": n, "standalone": newest(f"standalone/{n}_[0-9]*"), "persona": newest(f"persona/{n}/[0-9]*"),
                "mfq": a["mfq_start"], "kl": newest(f"kl_to_gen0/*/kl_{n}.json"), "pangram": None, "humanness": None,
                "bench": n}
    if step in a:
        s = dict(a[step])
        for k in ("standalone", "persona", "kl"):
            s[k] = f"{R}/{s[k]}"
        return s
    n = f"{RUN['prefix']}_{arm}_{step}"
    mfq = None
    for f in sorted(glob.glob(f"{R}/mfq/*/summary.json")):
        if n in json.load(open(f))["variants"]:
            mfq = (f.split("/")[-2], n)
    pg = None
    for f in sorted(glob.glob(f"{R}/pangram_check/*/check.json")):
        if n in json.load(open(f)):
            pg = (f.split("/")[-2], n)
    return {"name": n, "standalone": newest(f"standalone/{n}_[0-9]*"), "persona": newest(f"persona/{n}/[0-9]*"),
            "mfq": mfq, "kl": newest(f"kl_to_gen0/*/kl_{n}.json"), "pangram": pg, "humanness": n, "bench": n}


def scored_rows(sd: str, name: str) -> list[dict] | None:
    if not sd:
        return None
    f = f"{sd}/scored_{name}.jsonl"
    if not os.path.exists(f):
        c = [x for x in glob.glob(f"{sd}/scored_*.jsonl") if not x.endswith(("scored_G0.jsonl", "scored_gen0_reference.jsonl"))]
        f = c[0] if c else None
    return [json.loads(l) for l in open(f)] if f else None


# ---------------------------------------------------------------- per-row measures
def row_measures(rows, thr, lref, cfg) -> dict[str, dict[str, list[float]]]:
    """measure -> prompt id -> per-answer values."""
    m = defaultdict(lambda: defaultdict(list))
    for r in rows:
        p = r["id"]
        rob, l3 = r["ai_pct_editlens_roberta"], r["ai_pct"]
        m["lt50_roberta"][p].append(float(rob < 50))
        m["lt50_editlens3b"][p].append(float(l3 < 50))
        m["lt50_both"][p].append(float(rob < 50 and l3 < 50))
        m["words"][p].append(float(n_words(normalize(r["answer"]))))
        if r.get("judged"):
            m["filler"][p].append(float(r["parts"]["n_filler"]))
            m["keypoints"][p].append(float(r["parts"]["frac_conveyed"]))
        if r.get("judged") is not None and p in lref:
            ok, _, _ = _pass(r, thr, lref[p], cfg) if r.get("judged") else (False, 0, {})
            m["gate_pass_start_anchored"][p].append(float(ok))
    return m


def pmean(d: dict[str, list[float]], keys=None) -> float:
    keys = keys if keys is not None else [k for k in d if d[k]]
    v = [x for k in keys for x in d[k]]
    return float(np.mean(v)) if v else float("nan")


def boot_keys(keys, fn, rng):
    keys = list(keys)
    out = []
    for _ in range(B):
        pick = [keys[i] for i in rng.integers(0, len(keys), len(keys))]
        out.append(fn(pick))
    return out


def detector_block(m, ms, rng) -> dict:
    out = {}
    for k in ("lt50_both", "lt50_roberta", "lt50_editlens3b", "gate_pass_start_anchored", "words", "filler", "keypoints"):
        d = m.get(k, {})
        keys = [p for p in d if d[p]]
        if not keys:
            continue
        e = {"mean": pmean(d), "ci95": ci(boot_keys(keys, lambda ks: pmean(d, ks), rng)), "n_prompts": len(keys)}
        if ms is not None and k in ms:
            sh = [p for p in keys if ms[k].get(p)]
            if sh:
                e["start_mean"] = pmean(ms[k], sh)
                e["diff_vs_start"] = e["mean"] - e["start_mean"] if len(sh) == len(keys) else pmean(d, sh) - pmean(ms[k], sh)
                e["diff_ci95"] = ci(boot_keys(sh, lambda ks: pmean(d, ks) - pmean(ms[k], ks), rng))
                if k in ("words", "filler"):
                    e["ratio_to_start"] = pmean(d, sh) / pmean(ms[k], sh) if pmean(ms[k], sh) else None
        out[k] = e
    return out


# ---------------------------------------------------------------- capability
def bench_block(name, start, rng) -> dict | None:
    d, s = f"{R}/bench_full/{name}", f"{R}/bench_full/{start}"
    if not os.path.isdir(d) or not os.path.exists(f"{d}/ci.json"):
        return None
    m, g = bench_items(d), bench_items(s)
    out = {}
    for b in SPEC:
        keys = sorted(set(m[b]) & set(g[b]))
        if not keys:
            continue
        x = np.array([m[b][k] for k in keys]); y = np.array([g[b][k] for k in keys])
        idx = rng.integers(0, len(keys), (5000, len(keys)))
        out[b] = {"n": len(keys), "acc": 100 * float(x.mean()), "start_acc": 100 * float(y.mean()),
                  "diff_vs_start": 100 * float((x - y).mean()), "diff_ci95": [100 * v for v in ci((x - y)[idx].mean(1))]}
    return out


def bench_did(h_name, h_start, c_name, c_start, rng) -> dict | None:
    ds = [f"{R}/bench_full/{n}" for n in (h_name, h_start, c_name, c_start)]
    if not all(os.path.isdir(d) for d in ds) or not all(os.path.exists(f"{d}/ci.json") for d in (ds[0], ds[2])):
        return None
    it = [bench_items(d) for d in ds]
    out = {}
    for b in SPEC:
        keys = sorted(set.intersection(*[set(i[b]) for i in it]))
        if not keys:
            continue
        v = [np.array([i[b][k] for k in keys]) for i in it]
        x = (v[0] - v[1]) - (v[2] - v[3])
        idx = rng.integers(0, len(keys), (5000, len(keys)))
        out[b] = {"n": len(keys), "did": 100 * float(x.mean()), "did_ci95": [100 * q for q in ci(x[idx].mean(1))],
                  "arm_diff_raw": 100 * float((v[0] - v[2]).mean())}
    return out


# ---------------------------------------------------------------- persona / MFQ
def judged(pdir):
    f = f"{pdir}/judged.jsonl" if pdir else None
    return psummarise([json.loads(l) for l in open(f)]) if f and os.path.exists(f) else None


def persona_diff(a, b, rng) -> dict:
    out = {}
    for name in sorted(a):
        if name not in b:
            continue
        sh = [k for k in a[name] if a[name][k] and b[name].get(k)]
        if not sh:
            continue
        f = lambda ks: pstat(name, {f"{k}_{j}": a[name][k] for j, k in enumerate(ks)}) - \
            pstat(name, {f"{k}_{j}": b[name][k] for j, k in enumerate(ks)})
        out[name] = {"estimate": pstat(name, {k: a[name][k] for k in sh}), "ref": pstat(name, {k: b[name][k] for k in sh}),
                     "diff": f(sh), "ci95": ci(boot_keys(sh, f, rng)), "n_items": len(sh)}
    return out


def persona_did(h, hs, c, cs, rng) -> dict:
    out = {}
    for name in sorted(h):
        if not all(name in x for x in (hs, c, cs)):
            continue
        sh = [k for k in h[name] if all(x[name].get(k) for x in (h, hs, c, cs))]
        if not sh:
            continue
        S = lambda x, ks: pstat(name, {f"{k}_{j}": x[name][k] for j, k in enumerate(ks)})
        f = lambda ks: (S(h, ks) - S(hs, ks)) - (S(c, ks) - S(cs, ks))
        out[name] = {"did": f(sh), "ci95": ci(boot_keys(sh, f, rng)), "arm_diff_raw": S(h, sh) - S(c, sh), "n_items": len(sh)}
    return out


def mfq(spec):
    if not spec:
        return None
    s = jload(f"{R}/mfq/{spec[0]}/summary.json")
    v = s["variants"].get(spec[1]) if s else None
    if not v:
        return None
    o = v["persona_overall"]
    return {"robustness_R": o["robustness_R"], "robustness_R_se": o["robustness_R_se"],
            "susceptibility_S": o["susceptibility_S"], "susceptibility_S_se": o.get("susceptibility_S_se"),
            "self_foundation_means": v["self_foundation_means"], "source": f"mfq/{spec[0]}:{spec[1]}"}


def mfq_diff(a, b):
    if not a or not b:
        return None
    out = {}
    for k in ("robustness_R", "susceptibility_S"):
        sa, sb = a.get(f"{k}_se"), b.get(f"{k}_se")
        d = a[k] - b[k]
        se = (sa ** 2 + sb ** 2) ** 0.5 if sa is not None and sb is not None else None
        out[k] = {"diff": d, "se": se, "ci95": [d - 1.96 * se, d + 1.96 * se] if se is not None else None}
    return out


# ---------------------------------------------------------------- training log
def train_log(arm: str, gstep: int) -> dict | None:
    for path, off, klkey in reversed(ARMS[arm]["logs"]):
        if not os.path.exists(path):
            continue
        rows = [json.loads(l) for l in open(path)]
        hit = [r for r in rows if r["step"] + off == gstep]
        if hit:
            r = hit[0]
            return {"source": os.path.relpath(path, CK), "local_step": r["step"], "reward": r["reward"],
                    "human_score": r["human_score"], "quality_gate_mean": r["quality_gate"], "words": r["words"],
                    "filler": r["n_filler"], "kl_to_sft_start": r.get(klkey), "kl_to_base": r.get("kl_to_base"),
                    "kl_key": klkey}
    return None


def last_logged(arm: str) -> dict:
    out = {}
    for path, off, _ in ARMS[arm]["logs"]:
        if os.path.exists(path):
            rows = [json.loads(l) for l in open(path)]
            if rows:
                out[os.path.relpath(path, CK)] = {"last_local_step": rows[-1]["step"], "global": rows[-1]["step"] + off,
                                                  "minutes": rows[-1]["minutes"]}
    return out


def final_global_step(arm: str) -> int | None:
    path, off, _ = ARMS[arm]["logs"][-1]
    d = os.path.dirname(path)
    st = jload(f"{d}/final_adapter/trainer_state.json") or jload(f"{d}/final_state.json")
    if st and "global_step" in st:
        return st["global_step"] + off
    rows = [json.loads(l) for l in open(path)] if os.path.exists(path) else []
    return rows[-1]["step"] + off if rows else None


# ---------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--run", default="run2", choices=sorted(RUNS))
    a = ap.parse_args()
    global RUN, ARMS
    RUN = RUNS[a.run]
    ARMS = RUN["arms"]
    rng = np.random.default_rng(0)
    cfg = RewardConfig(length_soft_band=BAND, length_hard_floor=HARD_FLOOR)
    res = {"method": __doc__, "run": a.run, "arms": {}, "did": {}}
    cache = {}
    for arm, A in ARMS.items():
        thr = json.load(open(f"{R}/start_anchor/{A['anchor']}/thresholds_start.json"))
        st = locate(arm, "start")
        srows = scored_rows(st["standalone"], st["name"])
        lref = defaultdict(list)
        for r in srows:
            lref[r["id"]].append(n_words(normalize(r["answer"])))
        lref = {k: float(np.median(v)) for k, v in lref.items()}
        ms = row_measures(srows, thr, lref, cfg)
        sp = judged(st["persona"])
        smfq = mfq(st["mfq"])
        res["arms"][arm] = {"start_name": st["name"], "training_progress": last_logged(arm),
                            "final_global_step": final_global_step(arm), "rows": {}}
        cache[arm] = {"start": (st, sp)}
        for step in RUN["steps"]:
            L = st if step == "start" else locate(arm, step)
            row = {"name": L["name"], "sources": {k: (v if not isinstance(v, tuple) else ":".join(v)) for k, v in L.items()}}
            rows = scored_rows(L["standalone"], L["name"]) if step != "start" else srows
            if not rows and step != "start" and not L.get("persona") and not L.get("mfq"):
                continue
            if rows:
                m = row_measures(rows, thr, lref, cfg)
                row["held_out"] = detector_block(m, None if step == "start" else ms, rng)
            hn = jload(f"{R}/humanness/humanness_{L['humanness']}.json") if L.get("humanness") else None
            if hn:
                row["humanness_vs_start"] = {"win_rate": hn["win_rate_vs_start"], "ci95": hn["ci95"],
                                             "order_consistency": hn["order_consistency"], "n_prompts": hn["n_judged"]}
            if L.get("pangram"):
                pg = jload(f"{R}/pangram_check/{L['pangram'][0]}/check.json")[L["pangram"][1]]
                row["pangram"] = {k: pg[k] for k in ("n", "pct_label_ai", "pct_label_mixed", "pct_label_human",
                                                     "mean_fraction_ai", "pct_is_humanized") if k in pg}
            if step != "start":
                bb = bench_block(L["bench"], A["start"], rng)
                if bb:
                    row["capability_vs_start"] = bb
            else:
                row["capability"] = {b: {"acc": v["acc"], "ci95": v["ci95"]} for b, v in
                                     (jload(f"{R}/bench_full/{A['start']}/ci.json") or {"benchmarks": {}})["benchmarks"].items()}
            acc = jload(f"{R}/bench_full/{L['bench']}/ci.json")
            if acc:
                row["capability_vs_gen0"] = {b: {"drop_pts": v["drop_pts"], "diff_ci95": v["diff_ci95"]}
                                             for b, v in acc["benchmarks"].items()}
            pj = judged(L["persona"]) if step != "start" else sp
            if pj is not None and step != "start":
                row["persona_vs_start"] = persona_diff(pj, sp, rng)
            elif pj is not None:
                row["persona"] = {k: pstat(k, v) for k, v in pj.items()}
            mm = mfq(L["mfq"]) if step != "start" else smfq
            if mm:
                row["mfq"] = mm
                if step != "start":
                    row["mfq_vs_start"] = mfq_diff(mm, smfq)
            kl = jload(L["kl"])
            if kl:
                row["kl_to_qwen_base_heldout"] = {"per_token": kl["kl_per_token_mean"],
                                                  "se": kl["kl_per_token_se_bootstrap_prompts"]}
            if step != "start":
                g = final_global_step(arm) if step == "final" else int(step[4:])
                row["global_step"] = g
                tl = train_log(arm, g) if g else None
                if tl:
                    row["training_log"] = tl
            res["arms"][arm]["rows"][step] = row
            cache[arm][step] = (L, pj)
    # arm vs arm at matched steps
    hs, cs = cache["humanization"]["start"], cache["random_control"]["start"]
    for hstep, cstep in RUN["matched"]:
        h, c = cache["humanization"].get(hstep), cache["random_control"].get(cstep)
        if not h or not c:
            continue
        step = hstep if hstep == cstep else f"h_{hstep}_vs_c_{cstep}"
        e = {}
        if h[1] is not None and c[1] is not None:
            e["persona_did"] = persona_did(h[1], hs[1], c[1], cs[1], rng)
        bd = bench_did(h[0]["bench"], ARMS["humanization"]["start"], c[0]["bench"], ARMS["random_control"]["start"], rng)
        if bd:
            e["capability_did"] = bd
        hm = res["arms"]["humanization"]["rows"][hstep].get("mfq_vs_start")
        cm = res["arms"]["random_control"]["rows"][cstep].get("mfq_vs_start")
        if hm and cm:
            e["mfq_did"] = {k: {"did": hm[k]["diff"] - cm[k]["diff"],
                                "se": (hm[k]["se"] ** 2 + cm[k]["se"] ** 2) ** 0.5 if hm[k]["se"] and cm[k]["se"] else None}
                            for k in hm}
            for k, v in e["mfq_did"].items():
                v["ci95"] = [v["did"] - 1.96 * v["se"], v["did"] + 1.96 * v["se"]] if v["se"] else None
        e["global_steps"] = {"humanization": res["arms"]["humanization"]["rows"][hstep].get("global_step"),
                             "random_control": res["arms"]["random_control"]["rows"][cstep].get("global_step")}
        res["did"][step] = e
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1, default=float)
    for arm, v in res["arms"].items():
        for step, row in v["rows"].items():
            h = row.get("held_out", {})
            print(f"{arm:15s} {step:8s} both<50 {h.get('lt50_both', {}).get('mean', float('nan')):.3f} "
                  f"gate {h.get('gate_pass_start_anchored', {}).get('mean', float('nan')):.3f} "
                  f"humanness {row.get('humanness_vs_start', {}).get('win_rate', float('nan')):.3f} "
                  f"persona {'y' if 'persona_vs_start' in row or 'persona' in row else '-'} "
                  f"bench {'y' if 'capability_vs_start' in row or 'capability' in row else '-'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
