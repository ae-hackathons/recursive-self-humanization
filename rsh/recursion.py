"""Recursion over generations: Gen n+1 starts from Gen n.

Each generation trains a NEW LoRA on top of the previous generation's policy, which is
the base with the previous *cumulative* adapter merged in memory (never written to disk:
LoRA adapters only). The KL reference of that run is therefore the previous generation.

After the run, `stack_adapters` writes the new cumulative adapter: the exact sum of the
previous cumulative delta and the new delta, as one LoRA whose rank is the sum of ranks
    A = [A_1; A_2]        (rows stacked)
    B = [s_1 B_1, s_2 B_2] (columns stacked, scaling s_i = alpha_i / r_i folded in)
    scaling = 1 (lora_alpha = r)
so  B A = s_1 B_1 A_1 + s_2 B_2 A_2. One adapter = one vLLM LoRARequest for evals; ranks
add up (64 + 64 = 128 for Gen 2), so evals read max_lora_rank from the adapter config.

Every generation's quality is still anchored to the Gen 0 references (rsh.reward), and its
KL is logged both to the previous generation (TRL's GRPO KL) and to the base (BaseKL).
"""

from __future__ import annotations

import json
from pathlib import Path


def adapter_rank(adapter_dir: str | None) -> int:
    if not adapter_dir:
        return 0
    return int(json.load(open(Path(adapter_dir) / "adapter_config.json"))["r"])


def lora_rank_for_vllm(adapter_dir: str | None) -> int:
    """Smallest vLLM-supported max_lora_rank that fits the adapter."""
    r = adapter_rank(adapter_dir)
    for cap in (8, 16, 32, 64, 128, 256, 320, 512):
        if r <= cap:
            return cap
    raise ValueError(f"LoRA rank {r} too large for vLLM")


def load_policy(base_path: str, adapter_dir: str | None, dtype=None, device_map=None):
    """Base model with `adapter_dir` (a cumulative adapter) merged in memory."""
    import torch
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(base_path, dtype=dtype or torch.bfloat16,
                                                 device_map=device_map)
    if adapter_dir:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter_dir).merge_and_unload()
    return model


def _load_lora(adapter_dir: str):
    from safetensors.torch import load_file

    d = Path(adapter_dir)
    cfg = json.load(open(d / "adapter_config.json"))
    f = d / "adapter_model.safetensors"
    if f.exists():
        sd = load_file(str(f))
    else:
        import torch

        sd = torch.load(d / "adapter_model.bin", map_location="cpu")
    if cfg.get("use_rslora"):
        raise ValueError("rsLoRA scaling not supported")
    return cfg, sd, cfg["lora_alpha"] / cfg["r"]


def stack_adapters(adapter_dirs: list[str], out_dir: str) -> dict:
    """Write one LoRA equal to the sum of the given LoRAs' deltas (exact). Returns its config."""
    import torch
    from safetensors.torch import save_file

    loaded = [_load_lora(a) for a in adapter_dirs]
    keys_a = [{k for k in sd if ".lora_A." in k} for _, sd, _ in loaded]
    modules = sorted(set().union(*keys_a))
    out: dict[str, torch.Tensor] = {}
    for ka in modules:
        kb = ka.replace(".lora_A.", ".lora_B.")
        As, Bs = [], []
        for cfg, sd, s in loaded:
            if ka in sd:
                As.append(sd[ka].float())
                Bs.append(sd[kb].float() * s)
        out[ka] = torch.cat(As, 0).contiguous()
        out[kb] = torch.cat(Bs, 1).contiguous()
    r = max(t.shape[0] for k, t in out.items() if ".lora_A." in k)
    # Modules missing from some adapters get fewer rows; pad to a uniform rank with zeros.
    for ka in modules:
        kb = ka.replace(".lora_A.", ".lora_B.")
        A, B = out[ka], out[kb]
        if A.shape[0] < r:
            out[ka] = torch.cat([A, A.new_zeros(r - A.shape[0], A.shape[1])], 0)
            out[kb] = torch.cat([B, B.new_zeros(B.shape[0], r - B.shape[1])], 1)
    dtype = next(iter(loaded[0][1].values())).dtype
    out = {k: v.to(dtype) for k, v in out.items()}
    cfg = dict(loaded[-1][0])
    targets = sorted(set().union(*[set(c["target_modules"]) if isinstance(c["target_modules"], list)
                                   else {c["target_modules"]} for c, _, _ in loaded]))
    cfg.update(r=r, lora_alpha=r, lora_dropout=0.0, target_modules=targets, use_rslora=False,
               rank_pattern={}, alpha_pattern={})
    o = Path(out_dir)
    o.mkdir(parents=True, exist_ok=True)
    save_file(out, str(o / "adapter_model.safetensors"))
    (o / "adapter_config.json").write_text(json.dumps(cfg, indent=2))
    (o / "stacked_from.json").write_text(json.dumps({"adapters": [str(a) for a in adapter_dirs]}, indent=2))
    return cfg


class BaseKL:
    """Per-token KL(policy || base) estimated on policy samples: mean over tokens of
    log p_policy - log p_base, with the frozen base on its own device. Used when the GRPO
    reference is the previous generation (recursion), so KL to base is still logged."""

    def __init__(self, base_path: str, device: str = "cuda:1", adapter: str | None = None):
        """`adapter`: KL to base + this (cumulative) adapter instead, e.g. the SFT starting model."""
        import torch

        self.torch = torch
        self.device = device
        self.base = load_policy(base_path, adapter, device_map={"": device}).eval()

    def __call__(self, policy, tok, prompts: list[str], completions: list[str], batch: int = 8) -> float:
        torch = self.torch
        tot, n = 0.0, 0
        pol_dev = next(policy.parameters()).device
        was = policy.training
        policy.eval()
        with torch.inference_mode():
            for s in range(0, len(prompts), batch):
                seqs, masks = [], []
                for p, c in zip(prompts[s:s + batch], completions[s:s + batch]):
                    p_ids = tok(p, add_special_tokens=False)["input_ids"]
                    c_ids = tok(c, add_special_tokens=False)["input_ids"]
                    seqs.append(p_ids + c_ids)
                    masks.append([0] * len(p_ids) + [1] * len(c_ids))
                L = max(map(len, seqs))
                pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
                ids = torch.tensor([x + [pad] * (L - len(x)) for x in seqs])
                att = torch.tensor([[1] * len(x) + [0] * (L - len(x)) for x in seqs])
                cm = torch.tensor([m + [0] * (L - len(m)) for m in masks])[:, 1:].bool()

                def lp(model, dev):
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        logits = model(input_ids=ids.to(dev), attention_mask=att.to(dev), use_cache=False).logits
                    lps = torch.log_softmax(logits[:, :-1].float(), -1)
                    return lps.gather(-1, ids[:, 1:].to(dev).unsqueeze(-1)).squeeze(-1).cpu()

                d = lp(policy, pol_dev) - lp(self.base, self.device)
                tot += float(d[cm].sum())
                n += int(cm.sum())
        policy.train(was)
        return tot / max(n, 1)


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser(description="Stack LoRA adapters into one cumulative adapter (exact sum).")
    ap.add_argument("adapters", nargs="+")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    cfg = stack_adapters(args.adapters, args.out)
    print(json.dumps({"out": args.out, "r": cfg["r"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
