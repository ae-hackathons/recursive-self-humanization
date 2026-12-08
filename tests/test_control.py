"""Random-detector control arm: deterministic head, distribution-matched rescaling."""

import math

import numpy as np
import pytest

from rsh.control import QuantileMap, control_human_scorer
from rsh.reward import HumanizationReward, RewardConfig, h_log


def test_random_head_is_deterministic_and_seed_dependent():
    torch = pytest.importorskip("torch")
    from rsh.control import random_head

    a, b, c = random_head(32, 4, seed=1), random_head(32, 4, seed=1), random_head(32, 4, seed=2)
    assert torch.equal(a.linear.weight, b.linear.weight)
    assert not torch.equal(a.linear.weight, c.linear.weight)


def test_quantile_map_matches_target_distribution_and_is_monotone():
    rng = np.random.default_rng(0)
    raw = rng.normal(0.4, 0.05, 500)
    human = 10 ** rng.uniform(-6, -2, 500)
    qm = QuantileMap.fit(raw, human)
    mapped = np.array(qm(raw))
    # same distribution as the target (in log space)
    assert np.allclose(np.sort(np.log10(mapped)), np.sort(np.log10(human)), atol=1e-6)
    # higher raw ("more AI") -> lower human score
    xs = np.linspace(raw.min(), raw.max(), 50)
    assert np.all(np.diff(qm(xs)) <= 1e-12)
    # clamped outside the fitted range
    assert qm([raw.min() - 1])[0] == pytest.approx(max(human))
    assert qm([raw.max() + 1])[0] == pytest.approx(min(human))


def test_quantile_map_roundtrips_json():
    qm = QuantileMap.fit([0.1, 0.2, 0.3], [1e-3, 1e-4, 1e-5])
    qm2 = QuantileMap.from_json(qm.to_json())
    assert qm2([0.15, 0.25]) == pytest.approx(qm([0.15, 0.25]))


class _NLI:
    def __call__(self, pairs):
        return [(0.9, 0.05, 0.05)] * len(pairs)


def test_control_scorer_plugs_into_reward_with_same_gates_and_range():
    ref = ("Noise-cancelling headphones listen to outside noise with small microphones. A chip then "
           "makes an opposite sound wave. The two waves cancel out inside the ear cup. This works best "
           "on steady low sounds. Padded cups block the rest of the noise.")
    qm = QuantileMap.fit([0.0, 0.5, 1.0], [1e-1, 1e-3, 1e-6])
    raw = lambda texts: [0.5] * len(texts)                       # stub random-head scores
    rw = HumanizationReward(control_human_scorer(raw, qm), _NLI(), judge=None,
                            cfg=RewardConfig(window_words=8), known_words=ref.lower().split())
    r = rw(["q"], [ref], [ref])[0]
    assert r.judged and 0.0 <= r.h_log <= 1.0
    assert r.h_log == pytest.approx(h_log(1e-3))
    assert r.quality_gate == 1.0 and r.surface_gate == 1.0
