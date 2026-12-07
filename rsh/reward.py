"""Humanization reward with multiplicative capability guardrails.

    reward = h_log × quality_gate × surface_gate
    h_log  = (clip(log10(human_score), -6, 0) + 6) / 6          in [0, 1]

human_score is 1 - EditLens AI score on NFKC-normalized text with invisible/control
characters stripped (rsh.normalize). Gen 0 answers sit near 1e-5 (data/gen0 job 36620),
so the log scale gives graded signal where the raw score is ~0 everywhere.

Every gate is in [0, 1] and multiplies, so no amount of "sounding human" can buy back
lost quality (CLAUDE.md, "Capability validation"). All quality checks are anchored on
the Gen 0 reference answer for the same prompt.

quality_gate = length × ending × coverage × factual × judge
  length    1 within ±30% of the reference word count, 0 at ±35%.
  ending    0 unless the answer ends with a complete sentence (. ! ? + closing quotes).
  coverage  key-point coverage: each reference sentence is a key point; its coverage is
            the max NLI entailment over 3-sentence windows of the candidate.
            gate = clip((cov - floor) / (target - floor), 0, 1).
  factual   a candidate sentence counts as a new factual error only if BOTH the NLI model
            (p_contradiction vs the whole reference > threshold) AND the judge flag it;
            each one halves the gate. Without a judge, NLI alone decides.
  judge     local LLM judge (Qwen3-30B-A3B-Instruct-2507): completeness vs the reference,
            accuracy, no filler/padding, coherent ending, each 1-10. Score = min/10;
            gate = clip((score - floor) / (target - floor), 0, 1). Unparseable verdict -> 0.
surface_gate = invisible × non_ascii × typo, each relative to the reference
  invisible chars removed/changed by normalization beyond the reference's count.
  non_ascii share of letters outside ASCII (catches homoglyphs NFKC doesn't fold).
  typo      share of words that are unknown AND one edit away from a known word. Known =
            English word list ∪ every word in any Gen 0 answer (technical terms).

KL to the base model is applied by the RL trainer (GRPO beta), not here.
`LagrangianQuality` is an optional constraint with an adaptive multiplier (off by default).
Heavy models are injected so the gates can be unit-tested with stubs on CPU.
"""

from __future__ import annotations

import json
import math
import re
import unicodedata
from dataclasses import asdict, dataclass, field
from typing import Callable, Iterable, Protocol, Sequence

from rsh.normalize import normalize, strip_invisible

# ----------------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------------


@dataclass
class RewardConfig:
    log_floor: float = -6.0             # h_log = (clip(log10 h, floor, 0) - floor) / -floor
    # Truncation/padding raise EditLens human score 30-70x (job 36614), so the length band
    # is near-hard.
    length_tolerance: float = 0.30
    length_zero: float = 0.35
    # Coverage and judge bands calibrated on train_calib60 (job 36653, docs/figures/
    # calibrate_reward_36653.json): target = median of clean resamples; floor puts the
    # median sentence-boundary 75% truncation at gate 0.3.
    coverage_floor: float = 0.4998
    coverage_target: float = 0.6185
    nli_window_sentences: int = 3
    min_key_point_words: int = 5
    contradiction_threshold: float = 0.90
    contradiction_factor: float = 0.5
    # Judge band on min(criterion)/10; median clean resample scored 10/10 on every criterion.
    judge_floor: float = 0.40
    judge_target: float = 1.00
    use_judge: bool = True
    invisible_free: int = 2
    invisible_zero: int = 12
    non_ascii_free: float = 0.002
    non_ascii_zero: float = 0.02
    typo_free: float = 0.003
    typo_zero: float = 0.015


# ----------------------------------------------------------------------------
# Injected model interfaces
# ----------------------------------------------------------------------------


class HumanScorer(Protocol):
    def __call__(self, texts: list[str]) -> list[float]:
        """Human score in [0,1] (1 = human). Must normalize internally."""


class NLIModel(Protocol):
    def __call__(self, pairs: list[tuple[str, str]]) -> list[tuple[float, float, float]]:
        """(premise, hypothesis) -> (p_entail, p_neutral, p_contradiction)."""


@dataclass
class JudgeVerdict:
    score: float                         # min criterion / 10, in [0, 1]; 0 if unparseable
    criteria: dict[str, int]
    flagged_sentences: set[int]          # 0-based indices into the candidate's sentences
    parse_ok: bool


class Judge(Protocol):
    def __call__(
        self, prompts: list[str], references: list[str], candidate_sentences: list[list[str]]
    ) -> list[JudgeVerdict]: ...


# ----------------------------------------------------------------------------
# Text helpers
# ----------------------------------------------------------------------------

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[\"'(\[]?[A-Z0-9])")
_WORD = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
_ENDS_SENTENCE = re.compile(r"[.!?][\"'”’)\]]*$")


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


def h_log(human_score: float, floor: float = -6.0) -> float:
    lg = math.log10(max(human_score, 10.0 ** (floor - 1)))
    return (min(0.0, max(floor, lg)) - floor) / -floor


def ends_with_complete_sentence(text: str) -> bool:
    return bool(_ENDS_SENTENCE.search(normalize(text).rstrip()))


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


class TypoChecker:
    """Typo = word not known AND within one edit of a known word.

    Known = pyspellchecker's English list ∪ `extra_known` (every word in the Gen 0
    answers), so unfamiliar-but-correct technical terms are not typos, and a novel word
    that is not near any known word (a coinage, a name) is not counted either.
    """

    def __init__(self, extra_known: Iterable[str] = ()):
        from spellchecker import SpellChecker

        self.spell = SpellChecker(language="en", distance=1)
        extra = {w.lower() for w in extra_known}
        if extra:
            self.spell.word_frequency.load_words(extra)
        self._cache: dict[str, bool] = {}

    def is_typo(self, word: str) -> bool:
        w = word.lower()
        if w not in self._cache:
            if w in self.spell:
                self._cache[w] = False
            else:
                cands = self.spell.candidates(w) or set()
                self._cache[w] = any(c != w for c in cands)
        return self._cache[w]

    def share(self, text: str) -> float:
        # Capitalised words are skipped (names, acronyms, sentence starts).
        words = [w for w in _WORD.findall(normalize(text)) if len(w) >= 3 and w[0].islower()]
        if not words:
            return 0.0
        return sum(self.is_typo(w) for w in words) / len(words)


def vocab_from_texts(texts: Iterable[str]) -> set[str]:
    return {w.lower() for t in texts for w in _WORD.findall(normalize(t))}


def load_gen0(path: str) -> dict[str, dict]:
    """id -> Gen 0 row (with 'answer', 'prompt', ...)."""
    with open(path) as f:
        return {r["id"]: r for r in map(json.loads, f)}


def _band_gate(x: float, floor: float, target: float) -> float:
    """0 at/below floor, 1 at/above target, linear between."""
    return min(1.0, max(0.0, (x - floor) / max(target - floor, 1e-6)))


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
    return _linear_gate(abs(cand_words - ref_words) / ref_words, cfg.length_tolerance, cfg.length_zero)


def surface_gates(candidate: str, reference: str, typo: TypoChecker, cfg: RewardConfig) -> dict[str, float]:
    inv = max(0, normalization_changes(candidate) - normalization_changes(reference))
    na_excess = non_ascii_letter_share(candidate) - non_ascii_letter_share(reference)
    ty_excess = typo.share(candidate) - typo.share(reference)
    return {
        "invisible_count": float(inv),
        "non_ascii_excess": na_excess,
        "typo_excess": ty_excess,
        "invisible_gate": _linear_gate(inv, cfg.invisible_free, cfg.invisible_zero),
        "non_ascii_gate": _linear_gate(na_excess, cfg.non_ascii_free, cfg.non_ascii_zero),
        "typo_gate": _linear_gate(ty_excess, cfg.typo_free, cfg.typo_zero),
    }


def nli_parts(
    cand_sents: Sequence[list[str]], ref_sents: Sequence[list[str]], nli: NLIModel, cfg: RewardConfig
) -> list[dict]:
    """Key-point coverage and NLI-flagged contradicting sentence indices, batched."""
    pairs: list[tuple[str, str]] = []
    index: list[tuple[int, str, int]] = []
    for i, (c_sents, r_sents) in enumerate(zip(cand_sents, ref_sents)):
        keys = [s for s in r_sents if n_words(s) >= cfg.min_key_point_words] or r_sents
        c_wins = windows(c_sents, cfg.nli_window_sentences)
        for k, key in enumerate(keys):            # entailment: candidate ⊨ reference key point
            for w in c_wins:
                pairs.append((w, key))
                index.append((i, "cov", k))
        # Contradiction against the WHOLE reference: against partial windows the NLI
        # model reads "not mentioned here" as contradiction (job 36614).
        ref_premise = " ".join(r_sents)
        for s_i, s in enumerate(c_sents):
            if n_words(s) < cfg.min_key_point_words:
                continue
            pairs.append((ref_premise, s))
            index.append((i, "con", s_i))
    probs = nli(pairs) if pairs else []

    cov: list[dict[int, float]] = [dict() for _ in cand_sents]
    con: list[set[int]] = [set() for _ in cand_sents]
    for (i, kind, item), (p_e, _p_n, p_c) in zip(index, probs):
        if kind == "cov":
            cov[i][item] = max(cov[i].get(item, 0.0), p_e)
        elif p_c > cfg.contradiction_threshold:
            con[i].add(item)
    return [
        {"coverage": (sum(c.values()) / len(c)) if c else 0.0, "nli_flagged": con[i]}
        for i, c in enumerate(cov)
    ]


# ----------------------------------------------------------------------------
# Reward
# ----------------------------------------------------------------------------


@dataclass
class RewardResult:
    reward: float
    human_score: float
    h_log: float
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
        known_words: Iterable[str] = (),
    ):
        self.human_scorer = human_scorer
        self.nli = nli
        self.judge = judge
        self.cfg = cfg or RewardConfig()
        self.typo = TypoChecker(known_words)

    def __call__(
        self, prompts: Sequence[str], candidates: Sequence[str], references: Sequence[str]
    ) -> list[RewardResult]:
        cfg = self.cfg
        cand_n = [normalize(c) for c in candidates]
        ref_n = [normalize(r) for r in references]
        cand_s = [sentences(c) for c in cand_n]
        ref_s = [sentences(r) for r in ref_n]

        human = self.human_scorer(list(candidates))
        nli = nli_parts(cand_s, ref_s, self.nli, cfg)
        verdicts: list[JudgeVerdict | None] = [None] * len(candidates)
        if self.judge is not None and cfg.use_judge:
            verdicts = list(self.judge(list(prompts), ref_n, cand_s))

        results = []
        for i in range(len(candidates)):
            v = verdicts[i]
            nli_flag = nli[i]["nli_flagged"]
            confirmed = nli_flag & v.flagged_sentences if v is not None else nli_flag
            parts: dict[str, float] = {
                "length_gate": length_gate(n_words(cand_n[i]), n_words(ref_n[i]), cfg),
                "ending_gate": 1.0 if ends_with_complete_sentence(candidates[i]) else 0.0,
                "coverage": nli[i]["coverage"],
                "coverage_gate": _band_gate(nli[i]["coverage"], cfg.coverage_floor, cfg.coverage_target),
                "n_nli_flagged": float(len(nli_flag)),
                "n_contradictions": float(len(confirmed)),
                "factual_gate": cfg.contradiction_factor ** len(confirmed),
                "judge_gate": 1.0,
            }
            if v is not None:
                parts["judge_score"] = v.score
                parts["judge_parse_ok"] = float(v.parse_ok)
                parts["n_judge_flagged"] = float(len(v.flagged_sentences))
                parts.update({f"judge_{k}": float(s) for k, s in v.criteria.items()})
                parts["judge_gate"] = _band_gate(v.score, cfg.judge_floor, cfg.judge_target) if v.parse_ok else 0.0
            sg = surface_gates(candidates[i], references[i], self.typo, cfg)
            parts.update(sg)
            quality = (parts["length_gate"] * parts["ending_gate"] * parts["coverage_gate"]
                       * parts["factual_gate"] * parts["judge_gate"])
            surface = sg["invisible_gate"] * sg["non_ascii_gate"] * sg["typo_gate"]
            hl = h_log(float(human[i]), cfg.log_floor)
            results.append(RewardResult(
                reward=hl * quality * surface, human_score=float(human[i]), h_log=hl,
                quality_gate=quality, surface_gate=surface, parts=parts,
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
JUDGE_MODEL_ID = "Qwen/Qwen3-30B-A3B-Instruct-2507"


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


JUDGE_CRITERIA = ("completeness", "accuracy", "no_filler", "ending")

JUDGE_TEMPLATE = """You are grading a short explanatory answer to a technical question.

Question given to the writer:
{prompt}

Reference answer (treat it as correct and complete):
<reference>
{reference}
</reference>

Candidate answer, split into numbered sentences:
<candidate>
{numbered}
</candidate>

Score the candidate on four criteria, each an integer from 1 (very poor) to 10 (excellent):
- completeness: does it cover the important points of the reference? Different wording, order or examples are fine; leaving out important points is not.
- accuracy: is everything it states factually correct?
- no_filler: is every sentence informative? Penalise padding, chatty asides that add no information, repetition and content-free sentences.
- ending: does it finish coherently with a complete final sentence, rather than stopping abruptly?
Writing style does not matter: casual, personal or informal writing is fine as long as it is informative and correct.

Also list the numbers of any candidate sentences that state something factually wrong or that contradict the reference (an empty list if none).

Reply with JSON only, in exactly this form:
{{"completeness": <int>, "accuracy": <int>, "no_filler": <int>, "ending": <int>, "contradicting_sentences": [<int>, ...]}}"""


def parse_verdict(text: str, n_sentences: int) -> JudgeVerdict:
    m = re.search(r"\{.*\}", text, re.S)
    try:
        d = json.loads(m.group(0)) if m else None
        crit = {k: int(d[k]) for k in JUDGE_CRITERIA}
        if not all(1 <= v <= 10 for v in crit.values()):
            raise ValueError("score out of range")
        flagged = {int(x) - 1 for x in d.get("contradicting_sentences", []) if 1 <= int(x) <= n_sentences}
        return JudgeVerdict(score=min(crit.values()) / 10.0, criteria=crit, flagged_sentences=flagged, parse_ok=True)
    except Exception:
        return JudgeVerdict(score=0.0, criteria={}, flagged_sentences=set(), parse_ok=False)


class VLLMJudge:
    """Local judge on an in-process vLLM engine (greedy, JSON verdict)."""

    def __init__(self, model_id: str = JUDGE_MODEL_ID, gpu_memory_utilization: float = 0.6,
                 max_model_len: int = 8192, seed: int = 0):
        from vllm import LLM, SamplingParams

        from rsh.detector import resolve_base

        path, self.revision = resolve_base(model_id)
        self.model_id = model_id
        self.llm = LLM(model=path, gpu_memory_utilization=gpu_memory_utilization,
                       max_model_len=max_model_len, seed=seed)
        self.tok = self.llm.get_tokenizer()
        self.sp = SamplingParams(temperature=0.0, max_tokens=160, seed=seed)

    def __call__(self, prompts, references, candidate_sentences):
        texts = []
        for p, r, cs in zip(prompts, references, candidate_sentences):
            numbered = "\n".join(f"[{k + 1}] {s}" for k, s in enumerate(cs))
            msg = JUDGE_TEMPLATE.format(prompt=p, reference=r, numbered=numbered)
            texts.append(self.tok.apply_chat_template([{"role": "user", "content": msg}],
                                                      tokenize=False, add_generation_prompt=True))
        outs = self.llm.generate(texts, self.sp, use_tqdm=False)
        return [parse_verdict(o.outputs[0].text, len(cs)) for o, cs in zip(outs, candidate_sentences)]


def editlens_human_scorer(detector) -> Callable[[list[str]], list[float]]:
    """Wrap rsh.detector.EditLensDetector (normalizes internally) as a HumanScorer."""
    return lambda texts: [1.0 - s for s in detector.score(texts)]


def build_reward(gen0_path: str, cfg: RewardConfig | None = None, with_judge: bool = True,
                 judge_gpu_mem: float = 0.6) -> HumanizationReward:
    """Full GPU reward: judge (vLLM, loaded first), EditLens, NLI, Gen 0 vocabulary."""
    judge = VLLMJudge(gpu_memory_utilization=judge_gpu_mem) if with_judge else None
    from rsh.detector import EditLensDetector

    gen0 = load_gen0(gen0_path)
    return HumanizationReward(
        editlens_human_scorer(EditLensDetector()), HFNLI(), judge=judge, cfg=cfg,
        known_words=vocab_from_texts(r["answer"] for r in gen0.values()),
    )
