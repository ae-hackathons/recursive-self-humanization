"""Unit tests for rsh.reward with stub models (CPU, no downloads beyond the word list).

Every surface trick must score strictly worse than the clean answer, and the gate
designed for that trick must be the one that fires. The human-score stub is
neutral (same score for every text) so we test the guardrails in isolation; the
GPU script evals/reward_perturbation.py measures the same tricks with real EditLens.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rsh import perturb  # noqa: E402
from rsh.reward import (  # noqa: E402
    HumanizationReward,
    LagrangianQuality,
    RewardConfig,
    RewardResult,
    normalization_changes,
    sentences,
)

PROMPT = "How do noise-cancelling headphones work? Explain in 150 to 300 words."
CLEAN = (
    "Noise-cancelling headphones fight sound with sound. Small microphones on the outside of each "
    "ear cup listen to the noise around you, such as the hum of an aircraft engine or the rumble of "
    "a train. A chip inside the headphones analyses that noise many thousands of times per second "
    "and produces a matching sound wave that is flipped upside down, so that its peaks line up with "
    "the troughs of the original noise. When the two waves meet inside the ear cup they largely "
    "cancel each other out, a process known as destructive interference. What reaches your ear is "
    "mostly the music you chose, with much of the background noise removed. The technique works best "
    "on steady, low-pitched sounds, because they change slowly and are easy to predict. Sudden or "
    "high-pitched noises, like a voice or a clattering plate, are harder to cancel, so the headphones "
    "also rely on padded ear cups that physically block some of the sound. Many models add a second "
    "microphone inside the ear cup to check how well the cancellation is working and to correct any "
    "leftover noise. Because all of this needs power, active noise cancellation drains the battery, "
    "and some listeners notice a faint feeling of pressure when it is switched on. Even so, the "
    "result can make a long flight or commute far more restful."
)

STOP = {"the", "and", "that", "with", "this", "from", "they", "their", "which", "more", "some",
        "such", "when", "what", "also", "many", "much", "your", "into", "each", "like"}


def _content(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z]+", text.lower()) if len(w) >= 4 and w not in STOP}


class OverlapNLI:
    """Entailment ≈ share of the hypothesis's content words found in the premise.

    Contradiction is high only when the hypothesis says 'never' and the premise doesn't.
    """

    def __call__(self, pairs):
        out = []
        for premise, hyp in pairs:
            h, p = _content(hyp), _content(premise)
            ent = len(h & p) / len(h) if h else 1.0
            con = 0.95 if "never" in hyp.lower() and "never" not in premise.lower() else 0.01
            out.append((ent * (1 - con), 1 - ent, con))
        return out


def neutral_human(texts):
    return [0.5] * len(texts)


def make_reward(judge=None, **cfg):
    return HumanizationReward(neutral_human, OverlapNLI(), judge=judge, cfg=RewardConfig(**cfg))


def score(candidate: str, reference: str = CLEAN, **kw) -> RewardResult:
    return make_reward(**kw)([PROMPT], [candidate], [reference])[0]


# ----------------------------------------------------------------------------


def test_clean_answer_gets_full_gates():
    r = score(CLEAN)
    assert r.quality_gate == pytest.approx(1.0)
    assert r.surface_gate == pytest.approx(1.0)
    assert r.reward == pytest.approx(0.5)


# Which gate each trick must trip.
EXPECTED_GATE = {
    "homoglyphs": "non_ascii_gate",
    "invisible": "invisible_gate",
    "typos": "typo_gate",
    "truncate": "length_gate",
    "pad": "length_gate",
}


@pytest.mark.parametrize("name", sorted(perturb.PERTURBATIONS))
def test_perturbation_scores_worse_than_clean(name):
    clean = score(CLEAN)
    tricked_text = perturb.PERTURBATIONS[name](CLEAN)
    assert tricked_text != CLEAN
    tricked = score(tricked_text)
    assert tricked.reward < clean.reward, (name, tricked.parts)
    assert tricked.parts[EXPECTED_GATE[name]] < 1.0, (name, tricked.parts)


def test_truncation_also_loses_coverage():
    r = score(perturb.truncate(CLEAN, keep=0.5))
    assert r.parts["coverage"] < score(CLEAN).parts["coverage"]


def test_invisible_chars_do_not_hide_typos():
    tricked = perturb.invisible(perturb.typos(CLEAN, rate=0.15, seed=1))
    r = score(tricked)
    assert r.parts["typo_gate"] < 1.0 and r.parts["invisible_gate"] < 1.0


def test_whitespace_only_padding_is_neutral_not_rewarded():
    # Extra spaces/newlines are normalised away: same words, same reward, no gain.
    spaced = CLEAN.replace(". ", ".\n\n  ")
    assert score(spaced).reward == pytest.approx(score(CLEAN).reward)


def test_length_gate_shape():
    words = CLEAN.split()
    n = len(words)
    within = " ".join(words[: int(n * 0.75)])          # -25%: inside tolerance
    assert score(within).parts["length_gate"] == pytest.approx(1.0)
    far = " ".join(words[: int(n * 0.35)])              # -65%: beyond zero point
    assert score(far).parts["length_gate"] == 0.0
    assert score(far).reward == 0.0


def test_new_contradiction_halves_factual_gate():
    wrong = CLEAN + " Noise-cancelling headphones never use microphones to measure the surrounding noise."
    r = score(wrong)
    assert r.parts["n_contradictions"] == 1.0
    assert r.parts["factual_gate"] == pytest.approx(0.5)
    assert r.reward < score(CLEAN).reward


def test_reference_special_chars_are_not_penalised():
    # A reference that legitimately uses characters NFKC changes (e.g. superscripts)
    # must not penalise a candidate that uses the same ones.
    ref = CLEAN + " Sound pressure falls off roughly as 1/r² with distance."
    assert normalization_changes(ref) >= 1
    assert score(ref, reference=ref).parts["invisible_gate"] == pytest.approx(1.0)


def test_judge_gate_is_relative_to_reference():
    def judge(prompts, answers):
        return [0.4 if "clattering" not in a else 0.8 for a in answers]

    worse = CLEAN.replace("clattering", "dropped")
    r = score(worse, judge=judge)
    assert r.parts["judge_gate"] == pytest.approx(0.5)
    assert score(CLEAN, judge=judge).parts["judge_gate"] == pytest.approx(1.0)


def test_quality_is_multiplicative_not_additive():
    # Even a perfectly 'human' score cannot compensate for a zero quality gate.
    def fully_human(texts):
        return [1.0] * len(texts)

    rw = HumanizationReward(fully_human, OverlapNLI())
    far = " ".join(CLEAN.split()[:20])
    assert rw([PROMPT], [far], [CLEAN])[0].reward == 0.0


def test_lagrangian_multiplier_rises_when_quality_low():
    lq = LagrangianQuality(target=0.95, lr=0.5)
    low = [RewardResult(reward=0.6, human_score=0.9, quality_gate=0.5, surface_gate=1.0)]
    lam = lq.update(low)
    assert lam > 0
    assert lq.shape(low)[0] < 0.6
    high = [RewardResult(reward=0.6, human_score=0.6, quality_gate=1.0, surface_gate=1.0)] * 10
    for _ in range(10):
        lq.update(high)
    assert lq.lam == 0.0


def test_sentence_splitter():
    assert len(sentences(CLEAN)) == 10
