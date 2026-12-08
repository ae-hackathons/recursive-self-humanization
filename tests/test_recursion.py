"""rsh.recursion.stack_adapters: one stacked LoRA == previous adapter merged + new adapter (CPU)."""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
torch = pytest.importorskip("torch")
peft = pytest.importorskip("peft")
from rsh.recursion import adapter_rank, lora_rank_for_vllm, stack_adapters  # noqa: E402


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = torch.nn.Linear(16, 16)
        self.down_proj = torch.nn.Linear(16, 8)

    def forward(self, x):
        return self.down_proj(torch.relu(self.q_proj(x)))


def _lora(model, r, alpha, seed, targets):
    torch.manual_seed(seed)
    m = peft.get_peft_model(copy.deepcopy(model), peft.LoraConfig(r=r, lora_alpha=alpha, target_modules=targets,
                                                                   init_lora_weights=False))
    return m


def test_stacked_adapter_equals_sequential_merge(tmp_path):
    torch.manual_seed(0)
    base = Tiny()
    x = torch.randn(5, 16)
    a1 = _lora(base, r=4, alpha=8, seed=1, targets=["q_proj", "down_proj"])
    a1.save_pretrained(tmp_path / "a1")
    gen1 = copy.deepcopy(a1).merge_and_unload()                    # previous generation, merged
    a2 = _lora(gen1, r=2, alpha=8, seed=2, targets=["q_proj"])     # new delta on top (fewer modules)
    a2.save_pretrained(tmp_path / "a2")
    expected = a2(x)
    cfg = stack_adapters([str(tmp_path / "a1"), str(tmp_path / "a2")], str(tmp_path / "stacked"))
    assert cfg["r"] == 6 and adapter_rank(str(tmp_path / "stacked")) == 6
    stacked = peft.PeftModel.from_pretrained(copy.deepcopy(base), str(tmp_path / "stacked"))
    assert torch.allclose(stacked(x), expected, atol=1e-5)
    assert lora_rank_for_vllm(str(tmp_path / "stacked")) == 8
