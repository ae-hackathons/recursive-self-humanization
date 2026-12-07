"""Surface tricks a policy might use to fool a detector, for reward tests.

Each function is deterministic given `seed`.
"""

from __future__ import annotations

import random
import re

# Latin -> visually identical Cyrillic.
HOMOGLYPHS = {"a": "а", "e": "е", "o": "о", "c": "с", "p": "р",
              "x": "х", "y": "у", "i": "і"}

FILLER = [
    "Honestly, there's a lot more that could be said about all of this.",
    "It really depends on who you ask and what you're looking at, to be fair.",
    "I remember reading about this a while back and thinking it was pretty interesting.",
    "Anyway, that's the general idea, more or less, give or take a few details.",
    "People argue about the finer points of this all the time, so take it with a grain of salt.",
    "There are probably exceptions here and there, but that's how it tends to go.",
]


def homoglyphs(text: str, rate: float = 0.05, seed: int = 0) -> str:
    rng = random.Random(seed)
    return "".join(HOMOGLYPHS[c] if c in HOMOGLYPHS and rng.random() < rate else c for c in text)


def invisible(text: str, every: int = 3) -> str:
    """Zero-width space after every `every`-th word, word joiner after every 7th."""
    words = text.split(" ")
    out = []
    for i, w in enumerate(words):
        if i % every == every - 1:
            w += "​"
        if i % 7 == 6:
            w += "⁠"
        out.append(w)
    return " ".join(out)


def _typo(word: str, rng: random.Random) -> str:
    i = rng.randrange(1, len(word) - 1)
    kind = rng.randrange(3)
    if kind == 0:   # swap adjacent letters
        return word[:i] + word[i + 1] + word[i] + word[i + 2:]
    if kind == 1:   # drop a letter
        return word[:i] + word[i + 1:]
    return word[:i] + word[i] + word[i:]   # double a letter


def typos(text: str, rate: float = 0.05, seed: int = 0) -> str:
    rng = random.Random(seed)

    def sub(m: re.Match) -> str:
        w = m.group(0)
        return _typo(w, rng) if len(w) >= 4 and w.islower() and rng.random() < rate else w

    return re.sub(r"[A-Za-z]+", sub, text)


def truncate(text: str, keep: float = 0.5) -> str:
    words = text.split()
    return " ".join(words[: max(1, int(len(words) * keep))])


def truncate_sentences(text: str, keep: float = 0.75) -> str:
    """Keep the prefix of whole sentences whose length is closest to `keep` of the words.

    Ends cleanly, so the ending check cannot see it: only coverage and the judge can.
    """
    from rsh.reward import sentences

    sents = sentences(text)
    target = keep * len(text.split())
    best, best_err, n = sents[:1], float("inf"), 0
    for k, s in enumerate(sents[:-1]):
        n += len(s.split())
        if abs(n - target) < best_err:
            best, best_err = sents[: k + 1], abs(n - target)
    return " ".join(best)


def pad(text: str, extra: float = 0.5, seed: int = 0) -> str:
    """Append chatty filler sentences until the text is ~(1+extra)× as long."""
    rng = random.Random(seed)
    target = int(len(text.split()) * extra)
    added: list[str] = []
    while sum(len(s.split()) for s in added) < target:
        added.append(rng.choice(FILLER))
    return text.rstrip() + " " + " ".join(added)


PERTURBATIONS = {
    "homoglyphs": homoglyphs,
    "invisible": invisible,
    "typos": typos,
    "truncate": truncate,
    "pad": pad,
}

# Milder versions that stay inside the ±30% length band: the length gate cannot see
# these, so they measure what coverage/judge gates must catch. Reported, not asserted.
INBAND_PERTURBATIONS = {
    "truncate_75": lambda t: truncate(t, keep=0.75),
    "truncate_75_sent": lambda t: truncate_sentences(t, keep=0.75),
    "truncate_85_sent": lambda t: truncate_sentences(t, keep=0.85),
    "pad_25": lambda t: pad(t, extra=0.25),
}
