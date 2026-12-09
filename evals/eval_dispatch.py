"""Checkpoint-eval dispatcher for GRPO run 2 (14B), replacing the two serial watcher chains (Dec 9, ~23:30 UTC).

Every eval of every checkpoint is its own 1-GPU job, submitted only while a GPU is free under our 8-GPU cap, in
priority order, so jobs can backfill on the full cluster without starving GRPO training or the sandbox pilot:
  1. each arm's FINAL checkpoint, as soon as its training ends (final_adapter appears)
  2. then step 350, then step 200, then step 100 leftovers (the two arms interleaved at each rank)
  within a checkpoint: standalone first (KL, Binoculars, humanness and Pangram read its answers), then persona,
  full benchmarks, MFQ, KL, Binoculars, MMLU-Pro lenient, capability (perplexity).
GPU budget: in-flight eval jobs (running or pending) <= 8 - GPUs of our other jobs (running GRPO; sandbox jobs
running or pending and not held). CPU jobs (humanness judge; Pangram at step 200 and final) are not counted.
Extra 1-GPU jobs listed in extra.json (e.g. the sampling-gap diagnosis) get a GPU only when no checkpoint eval
waits. A job that ends without its output is resubmitted once, then reported as failed. State: results/eval_dispatch/.
Never touches training jobs or the sandbox's jobs; reads squeue only.

  python -m evals.eval_dispatch --state ~/retreat-2026/results/eval_dispatch/state.json
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import subprocess
import time

P = os.path.expanduser("~/retreat-2026")
R = f"{P}/results"
CK = f"{P}/checkpoints/grpo14"
M = "Qwen/Qwen3-14B"
G0 = f"{P}/data/gen0/39915/gen0_scored.jsonl"
CAP = 8
NICE = 100
ARMS = {
    "humanization": {"job": "45182", "init": f"{CK}/44757_humanization/init_start_plus_ck50/adapter", "offset": 50,
                     "steps": {"step100": 50, "step200": 150, "step350": 300},
                     "start_scored": f"{R}/standalone/14B_L3v2_lr5e5_gen1_43212/scored_14B_L3v2_lr5e5_gen1.jsonl"},
    "random_control": {"job": "44758", "init": f"{P}/checkpoints/sft_v2/14B/L3v2_lr5e5/control/adapter", "offset": 0,
                       "steps": {"step100": 100, "step200": 200, "step350": 350},
                       "start_scored": f"{R}/standalone/14B_L3v2_lr5e5_control_43302/scored_14B_L3v2_lr5e5_control.jsonl"},
}
RANK = {"final": 0, "step350": 1, "step200": 2, "step100": 3}
GPU_ORDER = ["standalone", "persona", "bench_full", "mfq", "kl", "binoculars", "mmlu_lenient", "capability"]
NEEDS_STANDALONE = {"kl", "binoculars", "humanness", "pangram"}
EVAL_NAMES = {"rsh_standalone", "rsh_kl_eval", "rsh_binoculars", "rsh_persona_eval", "rsh_mfq", "rsh_mmlu_lenient",
              "rsh_bench_full", "rsh_capability"}
EXTRA_NAMES = {"rsh_sampling_gap"}


def log(msg):
    print(f"{time.strftime('%H:%M:%S', time.gmtime())} {msg}", flush=True)


def name(arm, label):
    return f"14B_grpo2_{arm}_{label}"


def standalone_dir(n):
    c = [d for d in glob.glob(f"{R}/standalone/{n}_[0-9]*") if os.path.exists(f"{d}/length_band_report.json")]
    return max(c, key=os.path.getmtime) if c else None


def mfq_has(n):
    for f in glob.glob(f"{R}/mfq/*/summary.json"):
        try:
            if n in json.load(open(f))["variants"]:
                return True
        except Exception:
            pass
    return False


def pangram_has(n):
    for f in glob.glob(f"{R}/pangram_check/*/check.json"):
        try:
            if n in json.load(open(f)):
                return True
        except Exception:
            pass
    return False


def done(comp, n):
    return {
        "standalone": lambda: standalone_dir(n) is not None,
        "kl": lambda: bool(glob.glob(f"{R}/kl_to_gen0/*/kl_{n}.json")),
        "binoculars": lambda: os.path.exists(f"{R}/binoculars/{n}.json"),
        "persona": lambda: bool(glob.glob(f"{R}/persona/{n}/*/stats.json")),
        "mfq": lambda: mfq_has(n),
        "mmlu_lenient": lambda: os.path.exists(f"{R}/mmlu_lenient/{n}/lenient.json"),
        "bench_full": lambda: os.path.exists(f"{R}/bench_full/{n}/ci.json"),
        "capability": lambda: os.path.exists(f"{R}/capability/{n}_full/perplexity.json"),
        "humanness": lambda: os.path.exists(f"{R}/humanness/humanness_{n}.json"),
        "pangram": lambda: pangram_has(n),
    }[comp]()


def sbatch(args, env=None):
    e = dict(os.environ, **(env or {}))
    for k in ("SLURM_MEM_PER_NODE", "SLURM_MEM_PER_CPU", "SLURM_MEM_PER_GPU", "SLURM_CPUS_PER_TASK"):
        e.pop(k, None)
    out = subprocess.run(["sbatch", "--parsable", "--wckey=retreat-2026", *args], cwd=f"{P}/repo", env=e,
                         capture_output=True, text=True, check=True)
    return out.stdout.strip().split(";")[0]


def submit(comp, arm, label, adapter):
    n = name(arm, label)
    sd = standalone_dir(n)
    sf = f"{sd}/scored_{n}.jsonl" if sd else None
    nice = [f"--nice={NICE}"]
    if comp == "standalone":
        return sbatch([*nice, "jobs/standalone_eval.sbatch", n, adapter], {"FAMILY": "14B"})
    if comp == "kl":
        return sbatch([*nice, "jobs/kl_eval.sbatch", f"{n}={adapter}"], {"MODEL": M})
    if comp == "binoculars":
        return sbatch([*nice, "jobs/binoculars.sbatch", "score", sf, f"{R}/binoculars/{n}.json"])
    if comp == "persona":
        return sbatch([*nice, "jobs/persona_eval.sbatch", n, adapter], {"MODEL": M})
    if comp == "mfq":
        return sbatch([*nice, "jobs/mfq.sbatch", M, f"{n}={adapter}"])
    if comp == "mmlu_lenient":
        return sbatch([*nice, "jobs/mmlu_lenient.sbatch", n, adapter, M])
    if comp == "bench_full":
        return sbatch([*nice, "jobs/bench_full.sbatch", n, adapter, M])
    if comp == "capability":
        return sbatch([*nice, "jobs/capability.sbatch", f"{n}_full", adapter], {"MODEL": M, "GEN0": G0, "PAIRWISE_N": "0"})
    if comp == "humanness":
        return sbatch(["jobs/humanness.sbatch", n, sf, ARMS[arm]["start_scored"]])
    if comp == "pangram":
        return sbatch(["jobs/pangram_check.sbatch", "4", f"{n}={sf}"])
    raise ValueError(comp)


def squeue():
    out = subprocess.run(["squeue", "--me", "-h", "-O", "JobID:12,Name:40,State:14,Reason:30,tres-per-job:40,"
                          "tres-per-node:40,tres-alloc:120"], capture_output=True, text=True).stdout
    jobs = {}
    for line in out.splitlines():
        f = line.split()
        if len(f) < 4:
            continue
        g = re.findall(r"gpu(?::[a-z0-9_]+)?[:=](\d+)", line)
        jobs[f[0]] = {"name": f[1], "state": f[2], "reason": f[3], "gpus": max(map(int, g)) if g else 0}
    return jobs


def budget(jobs, ours):
    other = 0
    for j, v in jobs.items():
        if j in ours or v["name"] in EVAL_NAMES or v["name"] in EXTRA_NAMES:
            continue
        held = "Held" in v["reason"]
        if v["state"] == "RUNNING" or (v["state"] == "PENDING" and not held):
            other += v["gpus"] if v["gpus"] else (2 if v["name"].startswith("rsi_") else 0)
    return CAP - other


def adapter_for(arm, label):
    a = ARMS[arm]
    ev = f"{CK}/{a['job']}_{arm}_eval/{label}/adapter"
    if os.path.exists(f"{ev}/adapter_config.json"):
        return ev
    run = f"{CK}/{a['job']}_{arm}"
    src = f"{run}/final_adapter" if label == "final" else f"{run}/checkpoints/checkpoint-{a['steps'][label]}"
    if not os.path.exists(f"{src}/adapter_config.json"):
        return None
    time.sleep(60)   # let the trainer finish writing
    from rsh.recursion import stack_adapters

    stack_adapters([a["init"], src], ev)
    log(f"stacked {arm} {label}: {src} -> {ev}")
    return ev


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required=True)
    ap.add_argument("--poll", type=int, default=120)
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.state), exist_ok=True)
    st = json.load(open(a.state)) if os.path.exists(a.state) else {"inflight": {}, "tries": {}, "failed": [], "log": []}
    while True:
        jobs = squeue()
        # retire finished jobs
        for key, jid in list(st["inflight"].items()):
            if jid in jobs:
                continue
            comp, arm, label = key.split("|")
            del st["inflight"][key]
            if done(comp, name(arm, label)):
                log(f"done {key} ({jid})")
            elif st["tries"].get(key, 0) >= 2:
                st["failed"].append(key)
                log(f"FAILED twice {key} (last {jid}); giving up")
            else:
                log(f"{key} ({jid}) ended without output; will retry")
        # task list in priority order
        tasks, waiting = [], []
        for label in sorted(RANK, key=RANK.get):
            for arm in ARMS:
                n = name(arm, label)
                comps = GPU_ORDER + ["humanness"] + (["pangram"] if label in ("step200", "final") else [])
                todo = [c for c in comps if f"{c}|{arm}|{label}" not in st["inflight"]
                        and f"{c}|{arm}|{label}" not in st["failed"] and not done(c, n)]
                if not todo:
                    continue
                ad = adapter_for(arm, label)
                if ad is None:
                    waiting.append(f"{arm}:{label}")
                    continue
                for c in todo:
                    if c in NEEDS_STANDALONE and not done("standalone", n):
                        continue
                    tasks.append((c, arm, label, ad))
        free = budget(jobs, set(st["inflight"].values())) - sum(
            1 for k, j in st["inflight"].items() if k.split("|")[0] in GPU_ORDER) - sum(
            1 for j in st.get("extras", {}).values() if j in jobs)
        for c, arm, label, ad in tasks:
            key = f"{c}|{arm}|{label}"
            gpu = c in GPU_ORDER
            if gpu and free <= 0:
                continue
            try:
                jid = submit(c, arm, label, ad)
            except subprocess.CalledProcessError as e:
                log(f"submit failed {key}: {e.stderr.strip()[:200]}")
                continue
            st["inflight"][key] = jid
            st["tries"][key] = st["tries"].get(key, 0) + 1
            free -= gpu
            log(f"submitted {key} -> {jid}")
        # extra 1-GPU jobs (extra.json next to the state: [{"key", "args", "env"}]), only when no checkpoint eval waits
        extra_f = os.path.join(os.path.dirname(a.state), "extra.json")
        waiting_gpu = any(c in GPU_ORDER and f"{c}|{arm}|{label}" not in st["inflight"] for c, arm, label, _ in tasks)
        if os.path.exists(extra_f) and not waiting_gpu:
            st.setdefault("extras", {})
            for x in json.load(open(extra_f)):
                if x["key"] in st["extras"] or free <= 0:
                    continue
                try:
                    st["extras"][x["key"]] = sbatch([f"--nice={NICE}", *x["args"]], x.get("env"))
                    free -= 1
                    log(f"submitted extra {x['key']} -> {st['extras'][x['key']]}")
                except subprocess.CalledProcessError as e:
                    log(f"submit failed extra {x['key']}: {e.stderr.strip()[:200]}")
        json.dump(st, open(a.state, "w"), indent=1)
        training = [x for x in (ARMS[k]["job"] for k in ARMS) if x in jobs]
        if not st["inflight"] and not tasks and not training:
            log(f"all done; failed: {st['failed']}; never available: {waiting}")
            return 0
        time.sleep(a.poll)


if __name__ == "__main__":
    raise SystemExit(main())
