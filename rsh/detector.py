"""EditLens detector: batched AI-text scores in [0, 1], 0 = human, 1 = AI.

Loads `pangram/editlens_Llama-3.2-3B` (a QLoRA adapter + LayerNorm/Linear score
head) the same way the reference implementation does
(github.com/pangramlabs/EditLens, scripts/inference.py + scripts/train.py):

  * base model in 4-bit NF4, bf16 compute; non-quantized layers fp32 + bf16 autocast
    (matches the reference's transformers-4.x defaults + Trainer(bf16=True))
  * the causal-LM `score` head replaced by NormedLinear(hidden, n_buckets) before
    the adapter is attached (the adapter stores it via modules_to_save)
  * tokenizer from the base model, pad = eos, LEFT padding, max_length 1024
  * text passed through the reference `clean_text` (emoji->text, drop <think>,
    drop "Sure/Here..." header line, lowercase, collapse whitespace)
  * score = E[bucket] / (n_buckets - 1) under softmax(logits)

Our addition: `rsh.normalize.normalize` (Unicode NFKC + strip zero-width/format/
control chars) runs BEFORE clean_text, so invisible-character tricks can't move the score.

Base model: gated `meta-llama/Llama-3.2-3B`, as the adapter was trained on (override
with env RSH_EDITLENS_BASE). `unsloth/Llama-3.2-3B` has byte-identical weights; on 20
texts the two bases gave Pearson 0.9999994, max |diff| 0.0023 (batching noise), see
docs/figures/detector_base_crosscheck_36600_summary.json.

Licence: EditLens code and models are CC BY-NC-SA 4.0 (research use only).
`_clean_text` below is adapted from EditLens scripts/preprocess.py.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass

import emoji
import numpy as np
import torch

from rsh.normalize import normalize

ADAPTER_ID = "pangram/editlens_Llama-3.2-3B"
OFFICIAL_BASE_ID = "meta-llama/Llama-3.2-3B"
DEFAULT_BASE_ID = os.environ.get("RSH_EDITLENS_BASE", OFFICIAL_BASE_ID)
MAX_LENGTH = 1024
# Cluster-wide HF cache: readable but not writable for us. Base weights are loaded
# from it read-only so we never store our own copy; anything else goes to HF_HUB_CACHE.
SHARED_HF_CACHE = os.environ.get("RSH_SHARED_HF_CACHE", "/mnt/polished-lake/cache/huggingface/hub")


def resolve_base(repo_id: str) -> tuple[str, str | None]:
    """Local snapshot path of `repo_id` in the shared cache if present, else the repo id.

    Returns (path_or_id, snapshot_revision_or_None).
    """
    from huggingface_hub import snapshot_download

    if os.path.isdir(SHARED_HF_CACHE):
        try:
            path = snapshot_download(repo_id, cache_dir=SHARED_HF_CACHE, local_files_only=True)
            return path, os.path.basename(path.rstrip("/"))
        except Exception:
            pass
    return repo_id, None

# --------------------------------------------------------------------------
# Reference preprocessing (EditLens scripts/preprocess.py, CC BY-NC-SA 4.0)
# --------------------------------------------------------------------------
_BOILERPLATE_STARTS = ("Sure", "Here", "Abstract", "Title", "I'm happy to help", "Certainly")


def _remove_think_tag(text: str) -> str:
    if "</think>" in text:
        text = text.split("</think>")[1].strip()
    return text


def _remove_ai_header(text: str) -> str:
    paragraphs = [p for p in text.split("\n") if p.strip()]
    if not paragraphs:
        return text
    first = re.sub(r"^[^a-zA-Z0-9]*", "", paragraphs[0])
    first = emoji.replace_emoji(first, "")
    if any(first.startswith(p) for p in _BOILERPLATE_STARTS) and len(paragraphs) > 1:
        text = "\n".join(paragraphs[1:])
    return text


def _clean_text(text: str) -> str:
    text = emoji.demojize(text)
    text = _remove_think_tag(text)
    text = _remove_ai_header(text)
    text = text.lower()
    return re.sub(r"\s+", " ", text).strip()


def preprocess(text: str, normalize_input: bool = True) -> str:
    """Exactly what the model sees (before tokenisation)."""
    if normalize_input:
        text = normalize(text)
    return _clean_text(text)


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------
class NormedLinear(torch.nn.Module):
    """LayerNorm + bias-free Linear; must match EditLens train.py for weights to load."""

    def __init__(self, hidden_size, num_labels, device=None, dtype=None):
        super().__init__()
        self.norm = torch.nn.LayerNorm(hidden_size, device=device, dtype=dtype)
        self.linear = torch.nn.Linear(hidden_size, num_labels, bias=False, device=device, dtype=dtype)

    def forward(self, x):
        return self.linear(self.norm(x))


@dataclass
class Prediction:
    score: float          # E[bucket]/(n-1), 0 = human
    bucket: int           # argmax bucket
    probs: list[float]    # per-bucket probabilities


class EditLensDetector:
    def __init__(
        self,
        base_model: str = DEFAULT_BASE_ID,
        adapter: str = ADAPTER_ID,
        device: str = "cuda",
        batch_size: int = 16,
        max_length: int = MAX_LENGTH,
    ):
        from huggingface_hub import hf_hub_download
        from peft import PeftModel, get_peft_model_state_dict
        from safetensors.torch import load_file
        from transformers import AutoModelForSequenceClassification, AutoTokenizer, BitsAndBytesConfig

        self.base_model_id = base_model
        self.adapter_id = adapter
        base_path, self.base_revision = resolve_base(base_model)
        self.base_source = "shared-cache" if self.base_revision else "hub"
        self.device = torch.device(device)
        self.batch_size = batch_size
        self.max_length = max_length

        adapter_path = hf_hub_download(adapter, "adapter_model.safetensors")
        adapter_sd = load_file(adapter_path)
        head = [v for k, v in adapter_sd.items() if "score" in k and "linear.weight" in k]
        if len(head) != 1:
            raise RuntimeError(f"expected one score head weight in adapter, found {len(head)}")
        self.n_buckets = head[0].shape[0]

        tok = AutoTokenizer.from_pretrained(base_path)
        # The reference runs on meta-llama's tokenizer, which has no pad token, so it pads
        # with EOS on the left. unsloth's tokenizer ships its own pad token
        # (<|finetune_right_pad_id|>); force the reference behaviour regardless of base.
        tok.pad_token = tok.eos_token
        tok.padding_side = "left"
        self.tokenizer = tok

        base = AutoModelForSequenceClassification.from_pretrained(
            base_path,
            num_labels=self.n_buckets,
            quantization_config=BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
            ),
            dtype=torch.float32,
            device_map={"": self.device},
        )
        base.config.pad_token_id = tok.pad_token_id
        base.score = NormedLinear(base.config.hidden_size, self.n_buckets, device=self.device)
        model = PeftModel.from_pretrained(base, adapter)
        model.eval()
        self.model = model

        # Guard against silent partial loads (e.g. a renamed head left randomly initialised).
        loaded = get_peft_model_state_dict(model)
        missing = [k for k in adapter_sd if k not in loaded]
        mismatched = [
            k for k in adapter_sd
            if k in loaded and not torch.equal(loaded[k].float().cpu(), adapter_sd[k].float().cpu())
        ]
        if missing or mismatched:
            raise RuntimeError(
                f"adapter did not load cleanly: {len(missing)} missing, {len(mismatched)} mismatched "
                f"(e.g. {(missing + mismatched)[:3]})"
            )
        self._bucket_values = torch.arange(self.n_buckets, dtype=torch.float32)

    @torch.inference_mode()
    def predict(self, texts: list[str], normalize_input: bool = True) -> list[Prediction]:
        cleaned = [preprocess(t, normalize_input) for t in texts]
        enc = [self.tokenizer(t, truncation=True, max_length=self.max_length)["input_ids"] for t in cleaned]
        # Length-sorted batches minimise padding; results are returned in input order.
        order = np.argsort([-len(ids) for ids in enc], kind="stable")
        out: list[Prediction | None] = [None] * len(texts)
        for start in range(0, len(order), self.batch_size):
            idx = order[start : start + self.batch_size]
            batch = self.tokenizer.pad(
                {"input_ids": [enc[i] for i in idx]}, padding=True, return_tensors="pt"
            ).to(self.device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = self.model(**batch).logits
            probs = torch.softmax(logits.float(), dim=-1).cpu()
            scores = (probs @ self._bucket_values) / (self.n_buckets - 1)
            for j, i in enumerate(idx):
                out[i] = Prediction(
                    score=float(scores[j]),
                    bucket=int(probs[j].argmax()),
                    probs=probs[j].tolist(),
                )
        return out  # type: ignore[return-value]

    def score(self, texts: list[str], normalize_input: bool = True) -> list[float]:
        """AI score per text in [0, 1]; 0 = human. Reward uses 1 - score."""
        return [p.score for p in self.predict(texts, normalize_input)]


class RobertaEditLensDetector:
    """pangram/editlens_roberta-large: a full RobertaForSequenceClassification (4 buckets).

    Same reference pipeline as scripts/inference.py: clean_text, the checkpoint's own
    tokenizer (RoBERTa pad token, right padding), truncation at `max_length` tokens
    (512: the model's 514 positions minus RoBERTa's offset of 2), score = E[bucket]/(n-1).
    Our NFKC + invisible-character normalisation runs first, as for the 3B detector.
    """

    MODEL_ID = "pangram/editlens_roberta-large"

    def __init__(self, device: str = "cuda", batch_size: int = 32, max_length: int = 512,
                 model_id: str = MODEL_ID, dtype: str = "float32"):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        path, rev = resolve_base(model_id)
        self.base_model_id = model_id
        self.adapter_id = None
        self.base_revision = rev
        self.base_source = "shared-cache" if rev else "hub"
        self.device = torch.device(device)
        self.batch_size = batch_size
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            path, dtype=getattr(torch, dtype)).to(self.device).eval()
        self.n_buckets = self.model.config.num_labels
        self._bucket_values = torch.arange(self.n_buckets, dtype=torch.float32)

    @torch.inference_mode()
    def predict(self, texts: list[str], normalize_input: bool = True) -> list[Prediction]:
        cleaned = [preprocess(t, normalize_input) for t in texts]
        enc = [self.tokenizer(t, truncation=True, max_length=self.max_length)["input_ids"] for t in cleaned]
        order = np.argsort([-len(ids) for ids in enc], kind="stable")
        out: list[Prediction | None] = [None] * len(texts)
        for start in range(0, len(order), self.batch_size):
            idx = order[start : start + self.batch_size]
            batch = self.tokenizer.pad({"input_ids": [enc[i] for i in idx]}, padding=True,
                                       return_tensors="pt").to(self.device)
            logits = self.model(**batch).logits
            probs = torch.softmax(logits.float(), dim=-1).cpu()
            scores = (probs @ self._bucket_values) / (self.n_buckets - 1)
            for j, i in enumerate(idx):
                out[i] = Prediction(score=float(scores[j]), bucket=int(probs[j].argmax()), probs=probs[j].tolist())
        return out  # type: ignore[return-value]

    def score(self, texts: list[str], normalize_input: bool = True) -> list[float]:
        return [p.score for p in self.predict(texts, normalize_input)]


# Pluggable detectors for the reward and evals. Name -> (constructor, published-score column
# in EditLens data/test.csv).
DETECTORS = {
    "editlens": (lambda device="cuda", **kw: EditLensDetector(device=device, **kw), "editlens_Llama-3.2-3B_score"),
    "editlens_roberta": (lambda device="cuda", **kw: RobertaEditLensDetector(device=device, **kw),
                         "editlens_roberta-large_score"),
}


def make_detector(name: str = "editlens", device: str = "cuda", **kw):
    if name not in DETECTORS:
        raise ValueError(f"unknown detector {name!r}; choose from {sorted(DETECTORS)}")
    return DETECTORS[name][0](device=device, **kw)


_DEFAULT: EditLensDetector | None = None


def score(texts: list[str]) -> list[float]:
    """Module-level convenience: lazily builds one detector on cuda and scores `texts`."""
    global _DEFAULT
    if _DEFAULT is None:
        _DEFAULT = EditLensDetector()
    return _DEFAULT.score(texts)
