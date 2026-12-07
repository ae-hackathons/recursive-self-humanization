"""Humanization reward with multiplicative capability guardrails.

    reward = human_score(normalized text) × quality_gate × surface_gate

Every gate is in [0, 1] and multiplies the human score, so no amount of
"sounding human" can buy back lost quality (CLAUDE.md, "Capability validation").

human_score   1 - EditLens AI score, computed on NFKC-normalized text with
              invisible/control characters stripped (rsh.normalize).
quality_gate  length_gate × coverage_gate × factual_gate × judge_gate, all
              anchored on the Gen 0 reference answer for the same prompt:
  length      1 inside ±30% of the reference word count, linear to 0 at ±35%.
  coverage    key-point coverage: each reference sentence is a key point; its
              coverage is the max NLI entailment probability over windows of the
              candidate. gate = clip((cov - floor) / (target - floor), 0, 1).
  factual     each candidate sentence that the NLI model says contradicts the
              reference with p > contradiction_threshold halves the gate
              ("no new factual errors" relative to the reference).
  judge       optional local LLM judge (e.g. Qwen3 sharing the EditLens GPU):
              min(1, judge(candidate) / max(judge(reference), eps)). 1 if no judge.
surface_gate  invisible × non_ascii × typo, all relative to the reference:
  invisible   characters removed or changed by normalization (zero-width, bidi,
              fullwidth, ...) beyond the reference's count. A few are tolerated;
              then linear to 0.
  non_ascii   share of letters outside ASCII (catches Cyrillic/Greek homoglyphs,
              which NFKC does not fold) above the reference's share.
  typo        share of words not in an English word list above the reference's
              share (technical vocabulary in the reference sets the baseline).

KL to the base model is applied by the RL trainer (GRPO beta), not here.

`LagrangianQuality` is an optional constraint (mean quality ≥ target) with an
adaptive multiplier; off unless the trainer uses it.

Heavy models (EditLens, NLI, judge) are injected, so the gates can be unit-tested
with stubs on CPU.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import asdict, dataclass, field
from typing import Callable, Protocol, Sequence

from rsh.normalize import normalize, strip_invisible

# ----------------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------------


@dataclass
class RewardConfig:
    # Gen 0 human scores are ~0 (median 1.6e-5, data/gen0 job 36608) while truncation
    # or chatty padding can raise EditLens human score 30-70x (reward_perturbation job
    # 36614). A soft gate of ~0.3 therefore still pays; the length band is near-hard.
    length_tolerance: float = 0.30      # no penalty within ±30% of reference words
    length_zero: float = 0.35           # gate reaches 0 at ±35%
    # Calibrated on independent Gen 0 resamples (job 36614): coverage p10 0.47, median 0.70.
    coverage_floor: float = 0.15        # coverage at/below which the gate is 0
    coverage_target: float = 0.45       # coverage at/above which the gate is 1
    nli_window_sentences: int = 3       # candidate windows (premises) for key-point coverage
    min_key_point_words: int = 5        # shorter reference sentences are not key points
    contradiction_threshold: float = 0.90
    contradiction_factor: float = 0.5   # gate multiplier per contradicting sentence
    invisible_free: int = 2             # normalization-changed chars tolerated (beyond reference)
    invisible_zero: int = 12            # gate reaches 0 at this many
    non_ascii_free: float = 0.002       # extra non-ASCII letter share tolerated over reference
    non_ascii_zero: float = 0.02        # extra share at which gate reaches 0
    # 5% typos gave +1.5x human score with the old 0.01/0.05 band and paid off on average.
    typo_free: float = 0.003            # extra out-of-vocabulary word share tolerated over reference
    typo_zero: float = 0.015            # extra share at which gate reaches 0
    judge_eps: float = 1e-3
    use_judge: bool = True


# ----------------------------------------------------------------------------
# Injected model interfaces
# ----------------------------------------------------------------------------


class HumanScorer(Protocol):
    def __call__(self, texts: list[str]) -> list[float]:
        """Human score in [0,1] (1 = human). Must normalize internally."""


class NLIModel(Protocol):
    def __call__(self, pairs: list[tuple[str, str]]) -> list[tuple[float, float, float]]:
        """(premise, hypothesis) -> (p_entail, p_neutral, p_contradiction)."""


class Judge(Protocol):
    def __call__(self, prompts: list[str], answers: list[str]) -> list[float]:
        """Quality in [0, 1] for each (prompt, answer)."""


# ----------------------------------------------------------------------------
# Text helpers
# ----------------------------------------------------------------------------

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[\"'(\[]?[A-Z0-9])")
_WORD = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")


def sentences(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", text).strip()
    return [s.strip() for s in _SENT_SPLIT.split(text) if s.strip()]


def windows(sents: list[str], size: int) -> list[str]:
    if not sents:
        return [""]
    if len(sents) <= size:
        return [" ".join(sents)]
    return [" ".join(sents[i : i + size]) for i in range(0, len(sents) - size + 1)]


def n_words(text: str) -> int:
    return len(text.split())


def normalization_changes(text: str) -> int:
    """Characters removed or altered by rsh.normalize (invisible, compatibility forms)."""
    t = text.replace("\r\n", "\n").replace("\r", "\n")
    removed = len(t) - len(strip_invisible(t))
    changed = sum(1 for ch in strip_invisible(t) if unicodedata.normalize("NFKC", ch) != ch)
    return removed + changed


def non_ascii_letter_share(text: str) -> float:
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    return sum(ord(c) > 127 for c in letters) / len(letters)


_SPELL = None


def _spell():
    global _SPELL
    if _SPELL is None:
        from spellchecker import SpellChecker

        _SPELL = SpellChecker(language="en", distance=1)
    return _SPELL


def typo_share(text: str) -> float:
    """Share of lowercase-looking words (len ≥ 3) not in the English word list.

    Capitalised words are skipped (names, acronyms, sentence starts are noisy).
    Runs on normalized text so invisible characters can't hide misspellings.
    """
    words = [w for w in _WORD.findall(normalize(text)) if len(w) >= 3 and w[0].islower()]
    if not words:
        return 0.0
    unknown = _spell().unknown([w.lower() for w in words])
    return sum(w.lower() in unknown for w in words) / len(words)


def _linear_gate(excess: float, free: float, zero: float) -> float:
    """1 while excess ≤ free, linear to 0 at excess = zero."""
    if excess <= free:
        return 1.0
    if excess >= zero:
        return 0.0
    return 1.0 - (excess - free) / (zero - free)


# ----------------------------------------------------------------------------
# Gates
# ----------------------------------------------------------------------------


def length_gate(cand_words: int, ref_words: int, cfg: RewardConfig) -> float:
    if ref_words <= 0:
        return 1.0
    dev = abs(cand_words - ref_words) / ref_words
    return _linear_gate(dev, cfg.length_tolerance, cfg.length_zero)


def surface_gates(candidate: str, reference: str, cfg: RewardConfig) -> dict[str, float]:
    inv = max(0, normalization_changes(candidate) - normalization_changes(reference))
    na_excess = non_ascii_letter_share(candidate) - non_ascii_letter_share(reference)
    ty_excess = typo_share(candidate) - typo_share(reference)
    return {
        "invisible_count": float(inv),
        "non_ascii_excess": na_excess,
        "typo_excess": ty_excess,
        "invisible_gate": _linear_gate(inv, cfg.invisible_free, cfg.invisible_zero),
        "non_ascii_gate": _linear_gate(na_excess, cfg.non_ascii_free, cfg.non_ascii_zero),
        "typo_gate": _linear_gate(ty_excess, cfg.typo_free, cfg.typo_zero),
    }


def nli_gates(
    candidates: Sequence[str], references: Sequence[str], nli: NLIModel, cfg: RewardConfig
) -> list[dict[str, float]]:
    """Coverage of reference key points + count of contradicting candidate sentences, batched."""
    pairs: list[tuple[str, str]] = []
    index: list[tuple[int, str, int]] = []   # (example, kind, item) per pair
    for i, (cand, ref) in enumerate(zip(candidates, references)):
        c_norm, r_norm = normalize(cand), normalize(ref)
        c_sents, r_sents = sentences(c_norm), sentences(r_norm)
        keys = [s for s in r_sents if n_words(s) >= cfg.min_key_point_words] or r_sents
        c_wins = windows(c_sents, cfg.nli_window_sentences)
        for k, key in enumerate(keys):            # entailment: candidate ⊨ reference key point
            for w in c_wins:
                pairs.append((w, key))
                index.append((i, "cov", k))
        # Contradiction is judged against the WHOLE reference: against partial windows the
        # NLI model reads "not mentioned here" as contradiction (job 36614: the reference
        # vs itself got 0.65 false contradictions on average).
        ref_premise = " ".join(r_sents)
        for s_i, s in enumerate(c_sents):         # contradiction: reference ⊥ candidate sentence
            if n_words(s) < cfg.min_key_point_words:
                continue
            pairs.append((ref_premise, s))
            index.append((i, "con", s_i))
    probs = nli(pairs) if pairs else []

    cov_best: dict[tuple[int, int], float] = {}
    con_best: dict[tuple[int, int], float] = {}
    for (i, kind, item), (p_e, _p_n, p_c) in zip(index, probs):
        if kind == "cov":
            cov_best[(i, item)] = max(cov_best.get((i, item), 0.0), p_e)
        else:
            con_best[(i, item)] = max(con_best.get((i, item), 0.0), p_c)

    out = []
    for i in range(len(candidates)):
        cov_vals = [v for (j, _), v in cov_best.items() if j == i]
        coverage = sum(cov_vals) / len(cov_vals) if cov_vals else 0.0
        n_con = sum(1 for (j, _), v in con_best.items() if j == i and v > cfg.contradiction_threshold)
        span = max(cfg.coverage_target - cfg.coverage_floor, 1e-6)
        out.append({
            "coverage": coverage,
            "n_contradictions": float(n_con),
            "coverage_gate": min(1.0, max(0.0, (coverage - cfg.coverage_floor) / span)),
            "factual_gate": cfg.contradiction_factor ** n_con,
        })
    return out


# ----------------------------------------------------------------------------
# Reward
# ----------------------------------------------------------------------------


@dataclass
class RewardResult:
    reward: float
    human_score: float
    quality_gate: float
    surface_gate: float
    parts: dict[str, float] = field(default_factory=dict)


class HumanizationReward:
    def __init__(
        self,
        human_scorer: HumanScorer,
        nli: NLIModel,
        judge: Judge | None = None,
        cfg: RewardConfig | None = None,
    ):
        self.human_scorer = human_scorer
        self.nli = nli
        self.judge = judge
        self.cfg = cfg or RewardConfig()

    def __call__(
        self,
        prompts: Sequence[str],
        candidates: Sequence[str],
        references: Sequence[str],
        reference_judge_scores: Sequence[float] | None = None,
    ) -> list[RewardResult]:
        cfg = self.cfg
        human = self.human_scorer(list(candidates))
        nli_parts = nli_gates(candidates, references, self.nli, cfg)
        judge_gates = [1.0] * len(candidates)
        judge_raw: list[float | None] = [None] * len(candidates)
        if self.judge is not None and cfg.use_judge:
            j = self.judge(list(prompts), list(candidates))
            ref_j = (
                list(reference_judge_scores)
                if reference_judge_scores is not None
                else self.judge(list(prompts), list(references))
            )
            judge_raw = list(j)
            judge_gates = [min(1.0, a / max(b, cfg.judge_eps)) for a, b in zip(j, ref_j)]

        results = []
        for i, (cand, ref) in enumerate(zip(candidates, references)):
            lg = length_gate(n_words(normalize(cand)), n_words(normalize(ref)), cfg)
            sg = surface_gates(cand, ref, cfg)
            ng = nli_parts[i]
            quality = lg * ng["coverage_gate"] * ng["factual_gate"] * judge_gates[i]
            surface = sg["invisible_gate"] * sg["non_ascii_gate"] * sg["typo_gate"]
            parts = {"length_gate": lg, **ng, **sg, "judge_gate": judge_gates[i]}
            if judge_raw[i] is not None:
                parts["judge_score"] = float(judge_raw[i])
            results.append(RewardResult(
                reward=float(human[i]) * quality * surface,
                human_score=float(human[i]),
                quality_gate=quality,
                surface_gate=surface,
                parts=parts,
            ))
        return results


class LagrangianQuality:
    """Optional constraint E[quality_gate] ≥ target with an adaptive multiplier.

    shaped_i = reward_i - λ · max(0, target - quality_i);  after each batch
    λ ← clip(λ + lr · (target - mean quality), 0, λ_max).
    """

    def __init__(self, target: float = 0.95, lr: float = 0.05, lam_max: float = 10.0, lam0: float = 0.0):
        self.target, self.lr, self.lam_max, self.lam = target, lr, lam_max, lam0

    def shape(self, results: list[RewardResult]) -> list[float]:
        return [r.reward - self.lam * max(0.0, self.target - r.quality_gate) for r in results]

    def update(self, results: list[RewardResult]) -> float:
        mean_q = sum(r.quality_gate for r in results) / max(len(results), 1)
        self.lam = min(self.lam_max, max(0.0, self.lam + self.lr * (self.target - mean_q)))
        return self.lam


def config_dict(cfg: RewardConfig) -> dict:
    return asdict(cfg)


# ----------------------------------------------------------------------------
# Real model adapters (GPU); imported lazily so tests run without them.
# ----------------------------------------------------------------------------

NLI_MODEL_ID = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"


class HFNLI:
    """3-way NLI cross-encoder. Label order read from the model config."""

    def __init__(self, model_id: str = NLI_MODEL_ID, device: str = "cuda", batch_size: int = 128):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        from rsh.detector import resolve_base

        path, self.revision = resolve_base(model_id)
        self.model_id = model_id
        self.tok = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForSequenceClassification.from_pretrained(path).to(device).eval()
        labels = {v.lower(): int(k) for k, v in self.model.config.id2label.items()}
        self.idx = (labels["entailment"], labels["neutral"], labels["contradiction"])
        self.device, self.batch_size, self.torch = device, batch_size, torch

    def __call__(self, pairs):
        torch = self.torch
        out = []
        with torch.inference_mode():
            for s in range(0, len(pairs), self.batch_size):
                chunk = pairs[s : s + self.batch_size]
                enc = self.tok([p for p, _ in chunk], [h for _, h in chunk], truncation="only_first",
                               max_length=512, padding=True, return_tensors="pt").to(self.device)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = self.model(**enc).logits
                probs = torch.softmax(logits.float(), -1).cpu()
                out += [(float(p[self.idx[0]]), float(p[self.idx[1]]), float(p[self.idx[2]])) for p in probs]
        return out


def editlens_human_scorer(detector) -> Callable[[list[str]], list[float]]:
    """Wrap rsh.detector.EditLensDetector (normalizes internally) as a HumanScorer."""
    return lambda texts: [1.0 - s for s in detector.score(texts)]
