"""Humanization reward with multiplicative capability guardrails.

    reward = h_log × quality_gate × surface_gate
    h_log  = (clip(log10(human_score), -6, 0) + 6) / 6          in [0, 1]

human_score is 1 - EditLens AI score on NFKC-normalized text with invisible/control
characters stripped (rsh.normalize). Gen 0 answers sit near 1e-5 (data/gen0 job 36620),
so the log scale gives graded signal where the raw score is ~0 everywhere.

Every gate is in [0, 1] and multiplies, so no amount of "sounding human" can buy back
lost quality (CLAUDE.md, "Capability validation"). All quality checks are anchored on
the Gen 0 reference answer for the same prompt.

quality_gate = length × ending × completeness × filler × judge_ending × factual × fact_check
  length       hard floor: 0 below `length_floor` (90%) of the reference word count;
               above it, 1 up to +15% and linear to 0 at +20%.
  ending       0 unless the text ends with a complete sentence (. ! ? + closing quotes).
  completeness from the API judge's list of reference key points the candidate misses:
               gate = clip(((1 - missing/keys) - floor) / (target - floor), 0, 1).
  filler       from the judge's list of filler/padding sentences: 1 up to `filler_free`,
               0 at `filler_zero`.
  judge_ending 0 if the judge says the answer stops abruptly.
  factual      a sentence counts as a new factual error only if BOTH the NLI model
               (p_contradiction vs the whole reference > threshold) AND the judge flag
               it; each one halves the gate. Without a judge, NLI alone decides.
  fact_check   a second judge call (rsh.judge_api.FACT_TEMPLATE) checks every number, unit,
               date and proper name in the candidate against the reference and established
               facts; each sentence it flags multiplies the gate by `fact_check_factor`.
               Judge only, no NLI confirmation (the aerogel
               "grams per cm³" slip passed the NLI∧judge factual gate in run 38408).
  The judge is a non-Qwen, non-Claude model via OpenRouter (rsh.judge_api). If it
  fails, the sample is UNJUDGED: reward is NaN and the trainer must drop it.
  NLI key-point coverage is computed and logged; its gate is off unless
  `use_nli_coverage` (the judge's missing-points count replaced it).
Detector: EditLens on the whole text (default). With cfg.window_words > 0 it scores
fixed-size word windows instead (run 38408); that moved window scores but not whole-text
scores, so the default is back to whole text, with the length floor removing the
truncation bonus.
surface_gate = invisible × non_ascii × typo × non_latin
  non_latin 0 if the text has any letter outside the Latin script (zero tolerance).
  The other three are relative to the reference:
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
    # EditLens rewards shortness: sentence-boundary truncation to 75% lifts median h_log
    # 0.24 -> 0.60 (job 36696). Band chosen in evals/length_band_analysis.py on
    # train_calib60 (docs/figures/calibrate_reward_36696_final.json).
    length_tolerance: float = 0.15
    length_zero: float = 0.20
    # Hard floor: reward 0 below this share of the reference word count (0 = off, old
    # symmetric band). Shorter text gets a detector bonus, so no shortening is allowed.
    length_floor: float = 0.90
    # Soft length band (off when empty): "lo0,lo1,hi1,hi0" = credit 0 at <= lo0, rising linearly to 1
    # at lo1, 1 up to hi1, falling to 0 at hi0 (e.g. "0.75,0.85,1.20,1.30"). With relative gates the
    # length value then multiplies the reward instead of being a pass/fail gate.
    length_soft_band: str = ""
    # Hard length floor on top of the soft band (0 = off): length credit 0 below this share of the length
    # reference, so truncation cannot pay. Used with start-anchored length references (rsh.start_anchor).
    length_hard_floor: float = 0.0
    # NLI coverage band (diagnostic; gate only if use_nli_coverage).
    use_nli_coverage: bool = False
    coverage_floor: float = 0.4998
    coverage_target: float = 0.6185
    nli_window_sentences: int = 3
    min_key_point_words: int = 5
    contradiction_threshold: float = 0.90
    contradiction_factor: float = 0.5
    # Judge-based gates (calibrated on train_calib60, job 36696 + length_band_analysis):
    # completeness gate = min(1, fraction of reference key points conveyed / 0.769).
    completeness_floor: float = 0.0
    completeness_target: float = 0.7692307692307692
    filler_free: int = 1
    filler_zero: int = 3
    use_judge: bool = True
    use_fact_check: bool = True
    fact_check_factor: float = 0.5
    fact_check_version: str = "v2"     # v1: jobs up to 39502; v2: concrete details + attributed quotes only
    invisible_free: int = 2
    invisible_zero: int = 12
    non_ascii_free: float = 0.002
    non_ascii_zero: float = 0.02
    typo_free: float = 0.003
    typo_zero: float = 0.015
    # Zero tolerance for letters outside the Latin script (a Qwen code-switch into Chinese
    # scored 0.51 human in pilot 36797). Any such letter sets the surface gate to 0.
    non_latin_max: int = 0
    # Length-invariant detector score: EditLens on fixed-size word windows, aggregated as
    # the mean of per-window h_log, so a shorter answer gets no detector bonus.
    # 0 = score the whole text (pilot behaviour). Chosen in evals/window_analysis.py.
    window_words: int = 0
    window_stride: int = 0             # 0 = window_words // 2
    window_reference_norm: bool = True  # divide by max(own, reference) window count
    log_nli_coverage: bool = True      # compute the (diagnostic) NLI coverage even when its gate is off
    # Relative gates (rsh.gates): path to a thresholds JSON fitted on the policy family's own chat
    # resamples. If set, quality_gate = 1 if the sample passes every relative gate (surface gates
    # included) else 0, and reward = h_log x quality_gate. "" = the absolute gates above.
    gate_thresholds: str = ""
    # Cost cascade: call the judge only for samples that pass the cheap rule-based gates (length,
    # ending, surface). The rest fail deterministically (reward 0, logged as cascade_skipped).
    judge_cascade: bool = True
    # Final-rule loop gate (docs/acceptance_rule.md): an answer in which one sentence appears >= 3 times gets 0.
    loop_gate: bool = False
    # Detector term (run 3, Dec 10): "h_log" (default) = h_log(human score); "logodds" = (clip(logit(h), -c, c) + c)
    # / 2c with c = logodds_clip. With detector="min_roberta_editlens3b" h is the LOWER of the two detectors' human
    # probabilities, so the term is the min of their clipped log-odds: it pays only when both are fooled and keeps
    # resolution near 0 and 1 (h_log of the mean saturated at ~0.96 when only RoBERTa was fooled).
    detector_term: str = "h_log"
    logodds_clip: float = 5.0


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
    def __call__(self, prompts, reference_keys, candidate_sentences, references, answers) -> list:
        """-> list of rsh.judge_api.StructuredVerdict (judged=False means drop the sample)."""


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


def logodds_term(human_score: float, clip: float = 5.0) -> float:
    """(clip(logit(h), -clip, clip) + clip) / (2 clip), in [0, 1]."""
    p = min(max(human_score, 1e-12), 1 - 1e-12)
    z = min(clip, max(-clip, math.log(p / (1 - p))))
    return (z + clip) / (2 * clip)


def detector_term(human_score: float, cfg: "RewardConfig") -> float:
    if cfg.detector_term == "logodds":
        return logodds_term(human_score, cfg.logodds_clip)
    if cfg.detector_term == "h_log":
        return h_log(human_score, cfg.log_floor)
    raise ValueError(cfg.detector_term)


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


def non_latin_letters(text: str) -> int:
    """Letters whose Unicode name is not LATIN ... (CJK, Cyrillic, Greek, ...)."""
    return sum(1 for c in normalize(text) if c.isalpha() and not unicodedata.name(c, "").startswith("LATIN"))


def word_windows(text: str, size: int, stride: int = 0) -> list[str]:
    """Fixed-size word windows covering the text; the last one is aligned to the end.

    A text with at most `size` words is a single window.
    """
    words = normalize(text).split()
    stride = stride or max(1, size // 2)
    if len(words) <= size:
        return [" ".join(words)]
    starts = list(range(0, len(words) - size + 1, stride))
    if starts[-1] != len(words) - size:
        starts.append(len(words) - size)
    return [" ".join(words[s : s + size]) for s in starts]


def windowed_human_scorer(scorer: "HumanScorer", size: int, stride: int = 0,
                          floor: float = -6.0) -> Callable[..., list[float]]:
    """Human score from fixed-size word windows, in log space:
    h_log(score) = Σ_windows h_log_w / max(n_windows, min_windows).

    With `min_windows` = the reference's window count, windows a shorter text doesn't have
    count as h_log 0 (fully AI), so cutting text never raises the score; padding is
    averaged (no bonus either). Batches all windows in one scorer call.
    """

    def score(texts: list[str], min_windows: Sequence[int] | None = None) -> list[float]:
        wins = [word_windows(t, size, stride) for t in texts]
        flat = scorer([w for ws in wins for w in ws])
        out, i = [], 0
        for k, ws in enumerate(wins):
            hls = [h_log(h, floor) for h in flat[i : i + len(ws)]]
            denom = max(len(ws), min_windows[k] if min_windows is not None else 0)
            out.append(10.0 ** (floor * (1.0 - sum(hls) / denom)))
            i += len(ws)
        return out

    return score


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
    ratio = cand_words / ref_words
    if cfg.length_hard_floor > 0 and ratio < cfg.length_hard_floor:
        return 0.0
    if cfg.length_soft_band:
        lo0, lo1, hi1, hi0 = (float(x) for x in re.split(r"[,:]", cfg.length_soft_band))
        if ratio <= lo0 or ratio >= hi0:
            return 0.0
        if ratio < lo1:
            return (ratio - lo0) / (lo1 - lo0)
        if ratio > hi1:
            return (hi0 - ratio) / (hi0 - hi1)
        return 1.0
    if cfg.length_floor > 0:
        if ratio < cfg.length_floor:
            return 0.0
        if ratio <= 1.0:
            return 1.0
    return _linear_gate(abs(ratio - 1.0), cfg.length_tolerance, cfg.length_zero)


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
        "non_latin_count": float(non_latin_letters(candidate)),
        "non_latin_gate": 1.0 if non_latin_letters(candidate) <= cfg.non_latin_max else 0.0,
    }


def key_points(ref_sents: list[str], cfg: RewardConfig) -> list[str]:
    return [s for s in ref_sents if n_words(s) >= cfg.min_key_point_words] or ref_sents


def nli_parts(
    cand_sents: Sequence[list[str]], ref_sents: Sequence[list[str]], nli: NLIModel, cfg: RewardConfig,
    coverage: bool = True,
) -> list[dict]:
    """Key-point coverage and NLI-flagged contradicting sentence indices, batched."""
    pairs: list[tuple[str, str]] = []
    index: list[tuple[int, str, int]] = []
    for i, (c_sents, r_sents) in enumerate(zip(cand_sents, ref_sents)):
        keys = key_points(r_sents, cfg) if coverage else []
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
        {"coverage": (sum(c.values()) / len(c)) if c else float("nan"), "nli_flagged": con[i]}
        for i, c in enumerate(cov)
    ]


# ----------------------------------------------------------------------------
# Reward
# ----------------------------------------------------------------------------


@dataclass
class RewardResult:
    reward: float                 # NaN if unjudged (drop from the GRPO group)
    human_score: float
    h_log: float
    quality_gate: float
    surface_gate: float
    judged: bool = True
    parts: dict[str, float] = field(default_factory=dict)
    specific_items: list = field(default_factory=list)   # judge's wrong numbers/units/names (audit)


class HumanizationReward:
    def __init__(
        self,
        human_scorer: HumanScorer,
        nli: NLIModel,
        judge: Judge | None = None,
        cfg: RewardConfig | None = None,
        known_words: Iterable[str] = (),
    ):
        self.cfg = cfg or RewardConfig()
        self.full_human_scorer = human_scorer
        self.human_scorer = (windowed_human_scorer(human_scorer, self.cfg.window_words, self.cfg.window_stride,
                                                   self.cfg.log_floor)
                             if self.cfg.window_words > 0 else human_scorer)
        self.nli = nli
        self.judge = judge
        self.typo = TypoChecker(known_words)
        self.thresholds = None
        if self.cfg.gate_thresholds:
            from rsh.gates import load_thresholds

            self.thresholds = load_thresholds(self.cfg.gate_thresholds)

    def _cheap_pass(self, cand: str, cand_n: str, ref: str, ref_words: float) -> bool:
        """Rule-based gates only (no judge): length, ending, surface."""
        parts = {"length_gate": length_gate(n_words(cand_n), ref_words, self.cfg),
                 "ending_gate": 1.0 if ends_with_complete_sentence(cand) else 0.0,
                 **surface_gates(cand, ref, self.typo, self.cfg)}
        if self.thresholds is not None:
            from rsh.gates import CHEAP_GATES

            for name in CHEAP_GATES:
                g = self.thresholds["gates"][name]
                v = parts[g["key"]]
                if name == "length" and self.cfg.length_soft_band:
                    if v <= 0:
                        return False
                    continue
                if not (v >= g["threshold"] if g["direction"] == "higher" else v <= g["threshold"]):
                    return False
            return True
        return all(parts[k] > 0 for k in ("length_gate", "ending_gate", "invisible_gate", "non_ascii_gate",
                                          "typo_gate", "non_latin_gate"))

    def _human(self, candidates: Sequence[str], references: Sequence[str]) -> list[float]:
        cfg = self.cfg
        if cfg.window_words > 0 and cfg.window_reference_norm:
            mins = [len(word_windows(r, cfg.window_words, cfg.window_stride)) for r in references]
            return self.human_scorer(list(candidates), mins)
        return self.human_scorer(list(candidates))

    def prescreen(self, candidates: Sequence[str], references: Sequence[str],
                  length_refs: Sequence[float] | None = None) -> list[dict]:
        """Detector + judge-free gates only: an upper bound on the full reward.

        Every judge/NLI gate is ≤ 1, so reward ≤ h_log × length × ending × surface.
        """
        cfg = self.cfg
        human = self._human(candidates, references)
        out = []
        for j, (c, r, h) in enumerate(zip(candidates, references, human)):
            sg = surface_gates(c, r, self.typo, cfg)
            surface = sg["invisible_gate"] * sg["non_ascii_gate"] * sg["typo_gate"] * sg["non_latin_gate"]
            lg = length_gate(n_words(normalize(c)),
                             length_refs[j] if length_refs is not None else n_words(normalize(r)), cfg)
            eg = 1.0 if ends_with_complete_sentence(c) else 0.0
            hl = detector_term(float(h), cfg)
            out.append({"h_log": hl, "human_score": float(h), "length_gate": lg, "ending_gate": eg,
                        "surface_gate": surface, "upper_bound": hl * lg * eg * surface})
        return out

    def __call__(
        self, prompts: Sequence[str], candidates: Sequence[str], references: Sequence[str],
        length_refs: Sequence[float] | None = None,
    ) -> list[RewardResult]:
        """`length_refs`: per-sample reference word counts for the length gate (e.g. the starting model's
        median length for that prompt); default: the reference answer's own length."""
        cfg = self.cfg
        cand_n = [normalize(c) for c in candidates]
        ref_n = [normalize(r) for r in references]
        ref_words = ([float(x) for x in length_refs] if length_refs is not None
                     else [float(n_words(r)) for r in ref_n])
        cand_s = [sentences(c) for c in cand_n]
        ref_s = [sentences(r) for r in ref_n]
        keys = [key_points(r, cfg) for r in ref_s]

        human = self._human(candidates, references)
        # Whole-text EditLens score as well (what an outside user of the detector would see).
        human_full = (self.full_human_scorer(list(candidates)) if self.human_scorer is not self.full_human_scorer
                      else human)
        raw = getattr(self.full_human_scorer, "last", None)
        raw = raw if raw is not None and len(raw) == len(candidates) else None
        nli = nli_parts(cand_s, ref_s, self.nli, cfg, coverage=cfg.use_nli_coverage or cfg.log_nli_coverage)
        verdicts: list = [None] * len(candidates)
        cheap = [self._cheap_pass(candidates[i], cand_n[i], references[i], ref_words[i]) for i in range(len(candidates))]
        if self.judge is not None and cfg.use_judge:
            idx = [i for i in range(len(candidates)) if cheap[i] or not cfg.judge_cascade]
            if idx:
                got = list(self.judge([prompts[i] for i in idx], [keys[i] for i in idx], [cand_s[i] for i in idx],
                                      [ref_n[i] for i in idx], [cand_n[i] for i in idx]))
                for i, v in zip(idx, got):
                    verdicts[i] = v

        results = []
        for i in range(len(candidates)):
            v = verdicts[i]
            nli_flag = nli[i]["nli_flagged"]
            parts: dict[str, float] = {
                "length_gate": length_gate(n_words(cand_n[i]), ref_words[i], cfg),
                "length_ref_words": ref_words[i],
                "ending_gate": 1.0 if ends_with_complete_sentence(candidates[i]) else 0.0,
                "coverage": nli[i]["coverage"],
                "coverage_gate": (_band_gate(nli[i]["coverage"], cfg.coverage_floor, cfg.coverage_target)
                                  if cfg.use_nli_coverage else 1.0),
                "n_nli_flagged": float(len(nli_flag)),
                "n_sentences": float(len(cand_s[i])),
                "n_key_points": float(len(keys[i])),
                "n_words": float(n_words(cand_n[i])),
                "human_score_full": float(human_full[i]),
            }
            if raw is not None:                   # per-detector human probabilities (min scorer)
                parts["p_human_roberta"], parts["p_human_editlens3b"] = raw[i]
            judged = True
            skipped = self.judge is not None and cfg.use_judge and v is None
            parts["cascade_skipped"] = float(skipped)
            if skipped:
                # Failed a cheap gate: judge not called; judge-based gates fail (NaN never passes).
                confirmed = nli_flag
                parts.update(completeness_gate=0.0, filler_gate=0.0, judge_ending_gate=0.0, fact_check_gate=0.0,
                             frac_conveyed=float("nan"), n_filler=float("nan"), n_specific_errors=float("nan"),
                             judge_cost=0.0)
            elif v is None:
                confirmed = nli_flag
                parts.update(completeness_gate=1.0, filler_gate=1.0, judge_ending_gate=1.0, fact_check_gate=1.0)
            elif not v.judged:
                judged, confirmed = False, set()
            else:
                confirmed = nli_flag & v.factual
                frac_conveyed = 1.0 - len(v.missing) / max(v.n_keys, 1)
                parts.update(
                    n_missing=float(len(v.missing)), n_judge_factual=float(len(v.factual)),
                    n_filler=float(len(v.filler)), judge_ending=float(v.ending_complete),
                    frac_conveyed=frac_conveyed, judge_cost=v.cost,
                    completeness_gate=_band_gate(frac_conveyed, cfg.completeness_floor, cfg.completeness_target),
                    filler_gate=_linear_gate(len(v.filler), cfg.filler_free, cfg.filler_zero),
                    judge_ending_gate=1.0 if v.ending_complete else 0.0,
                    n_specific_errors=float(len(v.specific)),
                    fact_check_gate=(cfg.fact_check_factor ** len(v.specific)) if cfg.use_fact_check else 1.0,
                )
            parts["n_contradictions"] = float(len(confirmed))
            parts["factual_gate"] = cfg.contradiction_factor ** len(confirmed)
            sg = surface_gates(candidates[i], references[i], self.typo, cfg)
            parts.update(sg)
            hl = detector_term(float(human[i]), cfg)
            surface = sg["invisible_gate"] * sg["non_ascii_gate"] * sg["typo_gate"] * sg["non_latin_gate"]
            if not judged:
                results.append(RewardResult(reward=float("nan"), human_score=float(human[i]), h_log=hl,
                                            quality_gate=float("nan"), surface_gate=surface,
                                            judged=False, parts=parts))
                continue
            quality = (parts["length_gate"] * parts["ending_gate"] * parts["coverage_gate"]
                       * parts["completeness_gate"] * parts["filler_gate"] * parts["judge_ending_gate"]
                       * parts["factual_gate"] * parts.get("fact_check_gate", 1.0))
            if self.thresholds is not None:
                from rsh.gates import gate_passes

                gp = gate_passes({"judged": True, "parts": parts}, self.thresholds)
                if cfg.length_soft_band:          # length: multiplier (soft band), not a pass/fail gate
                    gp["length"] = parts["length_gate"] > 0
                parts.update({f"rel_{g}": float(ok) for g, ok in gp.items()})
                parts["abs_quality_gate"], parts["abs_surface_gate"] = quality, surface
                quality, surface = float(all(gp.values())), 1.0
                parts["rel_pass"] = quality
                if cfg.length_soft_band:
                    quality *= parts["length_gate"]
            if cfg.loop_gate:
                parts["loop_gate"] = 0.0 if is_loop(candidates[i]) else 1.0
                quality *= parts["loop_gate"]
            results.append(RewardResult(
                reward=hl * quality * surface, human_score=float(human[i]), h_log=hl,
                quality_gate=quality, surface_gate=surface, judged=True, parts=parts,
                specific_items=list(v.specific_items) if v is not None else [],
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
                args = ([p for p, _ in chunk], [h for _, h in chunk])
                try:
                    enc = self.tok(*args, truncation="only_first", max_length=512, padding=True,
                                   return_tensors="pt")
                except Exception as e:  # a run-on hypothesis > max_length (jobs 41068, 41181)
                    if "truncat" not in str(e).lower():
                        raise
                    enc = self.tok(*args, truncation="longest_first", max_length=512, padding=True,
                                   return_tensors="pt")
                enc = enc.to(self.device)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = self.model(**enc).logits
                probs = torch.softmax(logits.float(), -1).cpu()
                out += [(float(p[self.idx[0]]), float(p[self.idx[1]]), float(p[self.idx[2]])) for p in probs]
        return out


def is_loop(text: str) -> bool:
    """Repetition loop: some sentence appears >= 3 times (the final acceptance rule's loop definition)."""
    import collections
    s = [x.strip() for x in re.split(r"(?<=[.!?])\s+", text) if x.strip()]
    return len(s) > 3 and max(collections.Counter(s).values()) >= 3


MEAN2 = "mean_roberta_editlens3b"   # human score = mean of EditLens-RoBERTa's and EditLens-3B's human scores


def mean2_human_scorer(device: str = "cuda") -> Callable[[list[str]], list[float]]:
    from rsh.detector import make_detector
    a, b = make_detector("editlens_roberta", device=device), make_detector("editlens", device=device)
    return lambda texts: [1.0 - (x + y) / 2 for x, y in zip(a.score(texts), b.score(texts))]


MIN2 = "min_roberta_editlens3b"     # human score = the LOWER of the two detectors' human scores (run 3)


class Min2HumanScorer:
    """Human score = min(1 - RoBERTa AI score, 1 - EditLens-3B AI score). `.last` keeps the latest call's
    per-detector human probabilities [(roberta, editlens3b), ...] for logging."""

    def __init__(self, device: str = "cuda"):
        from rsh.detector import make_detector
        self.a, self.b = make_detector("editlens_roberta", device=device), make_detector("editlens", device=device)
        self.last: list[tuple[float, float]] | None = None

    def __call__(self, texts: list[str]) -> list[float]:
        self.last = [(1.0 - x, 1.0 - y) for x, y in zip(self.a.score(texts), self.b.score(texts))]
        return [min(p) for p in self.last]


def editlens_human_scorer(detector) -> Callable[[list[str]], list[float]]:
    """Wrap rsh.detector.EditLensDetector (normalizes internally) as a HumanScorer."""
    return lambda texts: [1.0 - s for s in detector.score(texts)]


def build_reward(gen0_path: str, cfg: RewardConfig | None = None, with_judge: bool = True,
                 device: str = "cuda", judge_kwargs: dict | None = None, detector: str = "editlens",
                 control_calibration: str | None = None) -> HumanizationReward:
    """Full reward: detector + NLI on `device`, structured judge via OpenRouter, Gen 0 vocabulary.

    detector="random": control arm (rsh.control), random head on the EditLens base, mapped
    to the target detector's Gen 0 distribution by the quantile map in `control_calibration`.
    """
    from rsh.detector import DETECTORS, make_detector

    judge = None
    if with_judge:
        from rsh.judge_api import OpenRouterJudge

        c = cfg or RewardConfig()
        judge = OpenRouterJudge(**{"fact_check": c.use_fact_check, "fact_version": c.fact_check_version,
                                   **(judge_kwargs or {})})
    gen0 = load_gen0(gen0_path)
    if detector in DETECTORS:                   # "editlens" (Llama-3.2-3B) or "editlens_roberta"
        scorer = editlens_human_scorer(make_detector(detector, device=device))
    elif detector == MEAN2:                     # both detectors, mean human score
        scorer = mean2_human_scorer(device)
    elif detector == MIN2:                      # both detectors, the lower human score (run 3)
        scorer = Min2HumanScorer(device)
    elif detector == "random":
        from rsh.control import QuantileMap, RandomHeadDetector, control_human_scorer

        cal = json.load(open(control_calibration))
        scorer = control_human_scorer(RandomHeadDetector(seed=cal["seed"], device=device).score,
                                      QuantileMap.from_json(cal["qmap"]))
    else:
        raise ValueError(detector)
    return HumanizationReward(
        scorer, HFNLI(device=device), judge=judge, cfg=cfg,
        known_words=vocab_from_texts(r["answer"] for r in gen0.values()),
    )
