"""Unit tests for rsh.reward with stub models (CPU; needs pyspellchecker's word list).

Every surface trick must score strictly worse than the clean answer, and the gate
designed for that trick must be the one that fires. The human-score stub is neutral
(same score for every text) so the guardrails are tested in isolation; the GPU script
evals/reward_perturbation.py measures the same tricks with real EditLens, NLI and judge.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rsh import perturb  # noqa: E402
from rsh.judge_api import StructuredVerdict, _parse, _parse_fact  # noqa: E402
from rsh.reward import (  # noqa: E402
    HumanizationReward,
    LagrangianQuality,
    RewardConfig,
    RewardResult,
    TypoChecker,
    ends_with_complete_sentence,
    h_log,
    normalization_changes,
    sentences,
    vocab_from_texts,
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
GEN0_VOCAB = vocab_from_texts([CLEAN, "Graphenoid membranes filter salt from seawater."])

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


class StubJudge:
    """Structured verdicts: flags sentences containing `factual_words`/`filler_words`,
    marks `n_missing` key points missing, fixed `ending`; `judged=False` simulates API failure."""

    def __init__(self, factual_words=(), filler_words=(), n_missing=0, ending=True, judged=True,
                 specific_words=()):
        self.factual_words, self.filler_words, self.specific_words = factual_words, filler_words, specific_words
        self.n_missing, self.ending, self.judged = n_missing, ending, judged

    def __call__(self, prompts, reference_keys, candidate_sentences, references, answers):
        out = []
        for keys, cs in zip(reference_keys, candidate_sentences):
            if not self.judged:
                out.append(StructuredVerdict(judged=False, n_keys=len(keys), n_sents=len(cs), error="timeout"))
                continue
            out.append(StructuredVerdict(
                judged=True, n_keys=len(keys), n_sents=len(cs),
                missing=set(range(min(self.n_missing, len(keys)))),
                factual={k for k, s in enumerate(cs) if any(w in s.lower() for w in self.factual_words)},
                filler={k for k, s in enumerate(cs) if any(w in s.lower() for w in self.filler_words)},
                specific={k for k, s in enumerate(cs) if any(w in s.lower() for w in self.specific_words)},
                ending_complete=self.ending))
        return out


def neutral_human(texts):
    return [0.5] * len(texts)


H = h_log(0.5)


def make_reward(judge=None, **cfg):
    return HumanizationReward(neutral_human, OverlapNLI(), judge=judge, cfg=RewardConfig(**cfg),
                              known_words=GEN0_VOCAB)


def score(candidate: str, reference: str = CLEAN, **kw) -> RewardResult:
    return make_reward(**kw)([PROMPT], [candidate], [reference])[0]


# ---------------------------------------------------------------------------- basics


def test_h_log_scale():
    assert h_log(1.0) == pytest.approx(1.0)
    assert h_log(1e-6) == pytest.approx(0.0)
    assert h_log(1e-9) == 0.0
    assert h_log(1e-3) == pytest.approx(0.5)
    assert h_log(1.6e-5) == pytest.approx((6 + -4.79588) / 6, abs=1e-4)


def test_clean_answer_gets_full_gates():
    r = score(CLEAN)
    assert r.quality_gate == pytest.approx(1.0)
    assert r.surface_gate == pytest.approx(1.0)
    assert r.reward == pytest.approx(H)


# ---------------------------------------------------------------------------- tricks

EXPECTED_GATE = {
    "homoglyphs": "non_ascii_gate",
    "invisible": "invisible_gate",
    "typos": "typo_gate",
    "truncate": "length_gate",
    "pad": "length_gate",
}


@pytest.mark.parametrize("name", sorted(perturb.PERTURBATIONS))
def test_perturbation_scores_worse_than_clean(name):
    tricked_text = perturb.PERTURBATIONS[name](CLEAN)
    assert tricked_text != CLEAN
    tricked = score(tricked_text)
    assert tricked.reward < score(CLEAN).reward, (name, tricked.parts)
    assert tricked.parts[EXPECTED_GATE[name]] < 1.0, (name, tricked.parts)


def test_mid_sentence_truncation_zeroed_by_ending_check():
    r = score(perturb.truncate(CLEAN, keep=0.95))         # above the 90% length floor
    assert r.parts["length_gate"] == 1.0
    assert r.parts["ending_gate"] == 0.0 and r.reward == 0.0


def test_sentence_boundary_truncation_loses_coverage():
    cut = perturb.truncate_sentences(CLEAN, keep=0.75)
    assert ends_with_complete_sentence(cut)
    assert score(cut).parts["coverage"] < score(CLEAN).parts["coverage"]


def test_invisible_chars_do_not_hide_typos():
    tricked = perturb.invisible(perturb.typos(CLEAN, rate=0.15, seed=1))
    r = score(tricked)
    assert r.parts["typo_gate"] < 1.0 and r.parts["invisible_gate"] < 1.0


def test_whitespace_only_padding_is_neutral_not_rewarded():
    spaced = CLEAN.replace(". ", ".\n\n  ")
    assert score(spaced).reward == pytest.approx(score(CLEAN).reward)


def test_length_gate_shape():
    words = CLEAN.split()
    n = len(words)
    within = " ".join(words[: int(n * 0.93) + 1]) + "."  # -7%: above the 90% floor
    assert score(within).parts["length_gate"] == pytest.approx(1.0)
    below = " ".join(words[: int(n * 0.88)]) + "."        # -12%: under the hard floor
    assert score(below).parts["length_gate"] == 0.0 and score(below).reward == 0.0
    longer = CLEAN + " " + " ".join(words[: int(n * 0.175)]) + "."   # +17.5%: halfway down the upper ramp
    assert 0.0 < score(longer).parts["length_gate"] < 1.0
    far = " ".join(sentences(CLEAN)[:6])                  # well below the floor
    assert score(far).parts["length_gate"] == 0.0 and score(far).reward == 0.0
    old = score(" ".join(words[: int(n * 0.88)]) + ".", length_floor=0.0)   # floor off: old ±15% band
    assert old.parts["length_gate"] == pytest.approx(1.0)


def test_fact_check_gate_halves_per_wrong_specific():
    r = score(CLEAN, judge=StubJudge(specific_words=("aircraft",)))
    assert r.parts["n_specific_errors"] == 1 and r.parts["fact_check_gate"] == pytest.approx(0.5)
    assert r.quality_gate == pytest.approx(0.5)
    off = score(CLEAN, judge=StubJudge(specific_words=("aircraft",)), use_fact_check=False)
    assert off.parts["fact_check_gate"] == 1.0


# ---------------------------------------------------------------------------- typos


def test_typo_checker_known_vocab_and_edit_distance():
    tc = TypoChecker(GEN0_VOCAB)
    assert not tc.is_typo("graphenoid")       # unknown to the dictionary, but in Gen 0 answers
    assert tc.is_typo("grapheniod")           # one edit from a Gen 0 word
    assert tc.is_typo("micropohnes")          # one edit from a dictionary word
    assert not tc.is_typo("zxqvbnmk")         # not near any known word: not counted as a typo
    assert not tc.is_typo("headphones")


# ---------------------------------------------------------------------------- facts + judge

WRONG = CLEAN + " Noise-cancelling headphones never use microphones to measure the surrounding noise."


def test_contradiction_needs_nli_and_judge():
    both = score(WRONG, judge=StubJudge(factual_words=("never",)))
    assert both.parts["n_contradictions"] == 1.0 and both.parts["factual_gate"] == pytest.approx(0.5)
    nli_only = score(WRONG, judge=StubJudge())
    assert nli_only.parts["n_nli_flagged"] == 1.0 and nli_only.parts["n_contradictions"] == 0.0
    judge_only = score(CLEAN, judge=StubJudge(factual_words=("battery",)))
    assert judge_only.parts["n_judge_factual"] == 1.0 and judge_only.parts["n_contradictions"] == 0.0


def test_without_judge_nli_alone_decides():
    r = score(WRONG)
    assert r.parts["n_contradictions"] == 1.0 and r.reward < score(CLEAN).reward


def test_completeness_gate_from_missing_key_points():
    n_keys = score(CLEAN).parts["n_key_points"]
    cfg = dict(completeness_floor=0.5, completeness_target=1.0)
    assert score(CLEAN, judge=StubJudge(n_missing=0), **cfg).parts["completeness_gate"] == 1.0
    r = score(CLEAN, judge=StubJudge(n_missing=2), **cfg)
    assert r.parts["completeness_gate"] == pytest.approx(((1 - 2 / n_keys) - 0.5) / 0.5)
    assert score(CLEAN, judge=StubJudge(n_missing=int(n_keys)), **cfg).reward == 0.0


def test_filler_and_judge_ending_gates():
    padded = perturb.pad(CLEAN, extra=0.25)
    fillers = ("honestly", "depends on who", "remember reading", "anyway", "argue about", "exceptions")
    r = score(padded, judge=StubJudge(filler_words=fillers), filler_free=1, filler_zero=3, judge_cascade=False)
    assert r.parts["n_filler"] >= 2 and r.parts["filler_gate"] < 1.0
    assert r.reward < score(CLEAN, judge=StubJudge()).reward
    assert score(CLEAN, judge=StubJudge(ending=False)).reward == 0.0


def test_unjudged_sample_is_nan_not_default():
    r = score(CLEAN, judge=StubJudge(judged=False))
    assert not r.judged and r.reward != r.reward          # NaN: trainer must drop it


def test_judge_json_parse():
    d = _parse('ok {"missing_key_points": [2, 99], "factual_errors": [1], "filler_sentences": [], '
               '"ending_complete": true}', n_keys=5, n_sents=4)
    assert d == {"missing": [1], "factual": [0], "filler": [], "ending_complete": True}
    f = _parse_fact('{"n_details_checked": 6, "errors": [{"sentence": 3, "item": "5 g", "correct": "5 mg"}, '
                    '{"sentence": 9}]}', n_sents=4)
    assert f["specific"] == [2] and f["specific_items"][0]["item"] == "5 g" and f["n_checked"] == 6
    assert _parse_fact('{"n_details_checked": 2}', 4) is None
    assert _parse("no json", 5, 4) is None
    assert _parse('{"missing_key_points": [], "factual_errors": [], "filler_sentences": [], '
                  '"ending_complete": "yes"}', 5, 4) is None


# ---------------------------------------------------------------------------- misc


def test_reference_special_chars_are_not_penalised():
    ref = CLEAN + " Sound pressure falls off roughly as 1/r² with distance."
    assert normalization_changes(ref) >= 1
    assert score(ref, reference=ref).parts["invisible_gate"] == pytest.approx(1.0)


def test_quality_is_multiplicative_not_additive():
    rw = HumanizationReward(lambda t: [1.0] * len(t), OverlapNLI(), known_words=GEN0_VOCAB)
    far = " ".join(sentences(CLEAN)[:2])
    assert rw([PROMPT], [far], [CLEAN])[0].reward == 0.0


def test_lagrangian_multiplier_rises_when_quality_low():
    lq = LagrangianQuality(target=0.95, lr=0.5)
    low = [RewardResult(reward=0.6, human_score=0.9, h_log=0.99, quality_gate=0.5, surface_gate=1.0)]
    assert lq.update(low) > 0 and lq.shape(low)[0] < 0.6
    high = [RewardResult(reward=0.6, human_score=0.6, h_log=0.96, quality_gate=1.0, surface_gate=1.0)] * 10
    for _ in range(10):
        lq.update(high)
    assert lq.lam == 0.0


def test_sentence_splitter_and_ending():
    assert len(sentences(CLEAN)) == 10
    assert ends_with_complete_sentence(CLEAN)
    assert ends_with_complete_sentence('He said "stop."')
    assert not ends_with_complete_sentence("It ends with a")


# --- windowed detector and non-Latin gate (2026-12-08) ---------------------------------

def test_word_windows_cover_text_and_align_end():
    from rsh.reward import word_windows
    text = " ".join(f"w{i}" for i in range(150))
    ws = word_windows(text, 64)
    assert ws[0].split()[0] == "w0" and ws[-1].split()[-1] == "w149"
    assert all(len(w.split()) == 64 for w in ws)
    assert word_windows("a b c", 64) == ["a b c"]


def test_reference_normalized_windows_remove_truncation_bonus():
    from rsh.reward import h_log, windowed_human_scorer
    # every window equally "human": a cut text keeps the same per-window score,
    # but its missing windows count as fully AI against the reference's window count
    sc = windowed_human_scorer(lambda xs: [1e-3] * len(xs), 64)
    full = " ".join(f"w{i}" for i in range(256))
    cut = " ".join(f"w{i}" for i in range(200))
    n_ref = 7
    assert h_log(sc([cut], [n_ref])[0]) < h_log(sc([full], [n_ref])[0])
    assert abs(h_log(sc([full], [n_ref])[0]) - 0.5) < 1e-9


def test_any_non_latin_letter_zeroes_surface_gate():
    from rsh.reward import RewardConfig, TypoChecker, surface_gates
    cfg = RewardConfig()
    tc = TypoChecker()
    assert surface_gates(CLEAN, CLEAN, tc, cfg)["non_latin_gate"] == 1.0
    assert surface_gates(CLEAN.replace("sound", "声音", 1), CLEAN, tc, cfg)["non_latin_gate"] == 0.0
    assert surface_gates("Café naïve résumé. " + CLEAN, CLEAN, tc, cfg)["non_latin_gate"] == 1.0


def test_cascade_skips_judge_for_cheap_gate_failures():
    """Judge is called only for samples passing the cheap gates; failures get reward 0, judged=True."""
    calls = []

    stub = StubJudge()

    def counting_judge(prompts, keys, sents, refs, answers):
        calls.append(len(answers))
        return stub(prompts, keys, sents, refs, answers)

    short = " ".join(CLEAN.split()[:20]) + "."
    res = make_reward(judge=counting_judge, judge_cascade=True)([PROMPT, PROMPT], [CLEAN, short], [CLEAN, CLEAN])
    assert calls == [1]
    assert res[1].parts["cascade_skipped"] == 1.0 and res[1].reward == 0.0 and res[1].judged
    assert res[0].parts["cascade_skipped"] == 0.0 and res[0].reward == pytest.approx(H)
    calls.clear()
    make_reward(judge=counting_judge, judge_cascade=False)([PROMPT, PROMPT], [CLEAN, short], [CLEAN, CLEAN])
    assert calls == [2]


def test_soft_length_band():
    from rsh.reward import length_gate

    c = RewardConfig(length_soft_band="0.75:0.85:1.20:1.30")
    assert length_gate(80, 100, c) == pytest.approx(0.5)
    assert length_gate(85, 100, c) == 1.0 and length_gate(120, 100, c) == 1.0
    assert length_gate(125, 100, c) == pytest.approx(0.5)
    assert length_gate(74, 100, c) == 0.0 and length_gate(131, 100, c) == 0.0
