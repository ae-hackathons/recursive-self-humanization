"""Text normalisation applied BEFORE any detector scoring.

Goal: a policy must not be able to lower its detector score with invisible or
compatibility-character tricks. Every text is passed through `normalize()`
before EditLens (training reward) or any other detector sees it.

What this does:
  1. Unicode NFKC (fullwidth/compatibility forms -> canonical, ligatures split, etc.).
  2. Remove format characters (Unicode category Cf: zero-width space/joiner/non-joiner,
     word joiner, BOM, soft hyphen, bidi controls, tag characters, ...).
  3. Remove variation selectors (U+FE00-FE0F, U+E0100-E01EF).
  4. Remove control characters (category Cc) except newline and tab; CR -> newline.

What this does NOT do: map cross-script homoglyphs (e.g. Cyrillic 'а' for Latin 'a').
NFKC leaves those alone, so the reward's non-ASCII-ratio penalty has to catch them.
"""

from __future__ import annotations

import re
import unicodedata

_KEEP_CONTROLS = {"\n", "\t"}


def _is_variation_selector(cp: int) -> bool:
    return 0xFE00 <= cp <= 0xFE0F or 0xE0100 <= cp <= 0xE01EF


def strip_invisible(text: str) -> str:
    """Drop format (Cf), variation-selector and control (Cc) characters, keeping \\n and \\t."""
    out = []
    for ch in text:
        if ch in _KEEP_CONTROLS:
            out.append(ch)
            continue
        cat = unicodedata.category(ch)
        if cat == "Cf" or cat == "Cc" or _is_variation_selector(ord(ch)):
            continue
        out.append(ch)
    return "".join(out)


def normalize(text: str) -> str:
    """NFKC, then strip invisible/control characters. Idempotent."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = unicodedata.normalize("NFKC", text)
    # Strip after NFKC (catches anything it produced), then NFKC once more in case a
    # removed character was separating a base letter from a combining mark.
    text = strip_invisible(text)
    return unicodedata.normalize("NFKC", text)


def non_ascii_ratio(text: str) -> float:
    """Fraction of non-whitespace characters outside ASCII (for the reward penalty)."""
    chars = [c for c in text if not c.isspace()]
    if not chars:
        return 0.0
    return sum(ord(c) > 127 for c in chars) / len(chars)


_WS = re.compile(r"\s+")


def collapse_whitespace(text: str) -> str:
    return _WS.sub(" ", text).strip()
