"""Qwen3 thinking mode: split a generation into reasoning and final answer.

With enable_thinking=True the model writes "<think>\n...\n</think>\n\n<answer>". Detectors, gates and judges see
the final answer only. A generation with no closing </think> (cut off while reasoning) has an empty answer.
`leak` = a think tag still present in the final answer after the first block is removed.
"""
from __future__ import annotations

import re

OPEN, CLOSE = "<think>", "</think>"


def split_thinking(text: str) -> dict:
    t = text.strip()
    if CLOSE in t:
        reasoning, answer = t.split(CLOSE, 1)
        reasoning = reasoning.replace(OPEN, "", 1).strip()
        closed = True
    elif t.startswith(OPEN) or "<think" in t[:20]:
        reasoning, answer, closed = t.replace(OPEN, "", 1).strip(), "", False
    else:   # no think block at all
        reasoning, answer, closed = "", t, True
    answer = answer.strip()
    return {"answer": answer, "reasoning": reasoning, "think_closed": closed,
            "think_leak": bool(re.search(r"</?think>", answer)),
            "n_reasoning_words": len(reasoning.split())}
