"""Relative quality gates: a sample passes if every gate is at least as good as the 25th
percentile of that model family's own chat-model resamples on that gate.

Each gate is judged on the quantity it is computed from, so that step gates still bind:
  length        length_gate value (0 below 90% of the family's Gen 0 word count)   higher is better
  ending        ending_gate (complete final sentence, rule-based)                    higher
  completeness  frac_conveyed (share of reference key points conveyed, judge)        higher
  filler        n_filler (content-free sentences, judge)                             lower
  judge_ending  judge_ending_gate                                                    higher
  factual       n_contradictions (NLI ∧ judge confirmed)                             lower
  fact_check    n_specific_errors (factcheck-v2: numbers, units, dates, names, quotes) lower
  surface       invisible / non_ascii / typo / non_latin gate values                 higher

"≥ 25th percentile" is read conservatively for discrete values: a higher-is-better metric must
be ≥ the 25th-percentile value (numpy method "lower"); a lower-is-better count must be ≤ the
75th-percentile value (method "higher"). So at least 75% of the family's own resamples pass
each gate on its own. Unjudged samples (judge API failure) never pass.
"""

from __future__ import annotations

import json

import numpy as np

# name -> (key in parts, direction)
GATES: dict[str, tuple[str, str]] = {
    "length": ("length_gate", "higher"),
    "ending": ("ending_gate", "higher"),
    "completeness": ("frac_conveyed", "higher"),
    "filler": ("n_filler", "lower"),
    "judge_ending": ("judge_ending_gate", "higher"),
    "factual": ("n_contradictions", "lower"),
    "fact_check": ("n_specific_errors", "lower"),
    "invisible": ("invisible_gate", "higher"),
    "non_ascii": ("non_ascii_gate", "higher"),
    "typo": ("typo_gate", "higher"),
    "non_latin": ("non_latin_gate", "higher"),
}
PERCENTILE = 25
# Rule-based gates (no judge call): checked first by the reward's cost cascade.
CHEAP_GATES = ("length", "ending", "invisible", "non_ascii", "typo", "non_latin")


def _value(row: dict, key: str) -> float:
    return float(row["parts"][key])


def fit_thresholds(rows: list[dict], percentile: float = PERCENTILE) -> dict:
    """Thresholds from a family's chat-model resamples (judged rows only)."""
    ok = [r for r in rows if r["judged"]]
    out = {"percentile": percentile, "n_rows": len(rows), "n_judged": len(ok), "gates": {}}
    for name, (key, direction) in GATES.items():
        v = np.array([_value(r, key) for r in ok])
        if direction == "higher":
            thr = float(np.percentile(v, percentile, method="lower"))
        else:
            thr = float(np.percentile(v, 100 - percentile, method="higher"))
        out["gates"][name] = {"key": key, "direction": direction, "threshold": thr,
                              "frac_resamples_pass": float(np.mean(v >= thr if direction == "higher" else v <= thr))}
    return out


# GO / SFT-selection rule from Dec 8 evening: the length gate only blocks extreme cuts or padding.
LENGTH_BAND_LOOSE = (0.70, 1.30)


def _length_ratio(row: dict) -> float:
    return float(row["n_words"]) / float(row["target_words"])


def gate_passes(row: dict, thr: dict, length_band: tuple[float, float] | None = None) -> dict[str, bool]:
    """Per-gate pass/fail. With `length_band` (lo, hi) the length gate is replaced by
    lo <= words / Gen 0 words <= hi (row needs n_words and target_words)."""
    if not row["judged"]:
        return {name: False for name in GATES}
    out = {}
    for name, g in thr["gates"].items():
        if name == "length" and length_band is not None:
            lo, hi = length_band
            out[name] = lo <= _length_ratio(row) <= hi
            continue
        v = _value(row, g["key"])
        out[name] = v >= g["threshold"] if g["direction"] == "higher" else v <= g["threshold"]
    return out


def passes(row: dict, thr: dict, length_band: tuple[float, float] | None = None) -> bool:
    return bool(row["judged"]) and all(gate_passes(row, thr, length_band).values())


def load_thresholds(path: str) -> dict:
    return json.load(open(path))
