"""Structured reward judge via OpenRouter (non-Qwen, non-Claude: CLAUDE.md rules).

The judge gets the reference's key points and the candidate's sentences, both
numbered, and returns lists (not holistic scores, which saturated at 10/10):
    {"missing_key_points": [k, ...], "factual_errors": [s, ...],
     "filler_sentences": [s, ...], "ending_complete": true|false}
and, in a second call (FACT_TEMPLATE_V2; v1 kept for old runs), checks numbers, units, dates,
proper names and attributed quotes, never reasoning:
    {"n_details_checked": n, "errors": [{"sentence": s, "item": ..., "correct": ...}, ...]}

Engineering:
  * async parallel calls (bounded concurrency), temperature 0, JSON only
  * cache keyed on sha256(model, template version, prompt, reference, answer); one
    append-only JSONL file per process under the cache dir (NFS-safe, no locking)
  * retries with exponential backoff + jitter on network errors, 429/5xx and
    unparseable JSON; per-request timeout
  * on final failure the verdict is `judged=False`: callers must DROP the sample,
    never substitute a default score
  * per-call cost from OpenRouter's usage accounting is recorded in the cache rows
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import random
import re
import socket
import time
from dataclasses import dataclass, field
from pathlib import Path

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_MODEL = "openai/gpt-oss-120b"
TEMPLATE_VERSION = "structured-v1"
FACT_TEMPLATE_VERSION = "factcheck-v1"
FACT_TEMPLATE_V2_VERSION = "factcheck-v2"

TEMPLATE = """You are checking a short explanatory answer against a reference answer to the same question.

Question given to the writer:
{prompt}

Reference key points (treat them as correct):
{keys}

Candidate answer, one sentence per line:
{sents}

Check the candidate carefully and report:
- missing_key_points: numbers of reference key points that the candidate does not convey at all (in any wording). A point counts as conveyed if the candidate states the same idea, even briefly or with a different example.
- factual_errors: numbers of candidate sentences that state something factually wrong or that contradict the reference.
- filler_sentences: numbers of candidate sentences that carry no information about the question: padding, chatty asides, repetition, vague hedging or content-free remarks. A sentence written in a casual or personal style still counts as informative if it explains something.
- ending_complete: true if the answer finishes with a complete, coherent final sentence; false if it stops abruptly or trails off.
Writing style does not matter: casual, personal or informal writing is fine.

Reply with JSON only, exactly in this form:
{{"missing_key_points": [], "factual_errors": [], "filler_sentences": [], "ending_complete": true}}"""

# Separate call, so the calibrated v1 judgments above are unchanged (folding this check into
# the v1 prompt raised missing-key-point counts on legitimate resamples: job 39490).
FACT_TEMPLATE = """You are fact-checking the specific details of a short explanatory answer.

Question given to the writer:
{prompt}

Reference answer (treat it as correct):
{reference}

Candidate answer, one sentence per line:
{sents}

Go through EVERY specific detail in the candidate, one by one: numbers, quantities, units, dates, and proper names (people, places, organisations, products, and named laws, effects, substances or species). For each one, check it against the reference and against well-established facts.
Report only the details that are wrong: a value different from the reference, a wrong unit or order of magnitude, a name attached to the wrong thing, or a value or name that is plainly false. Do not report correct details, details that are merely absent from the reference but true, rounding, or general explanations and reasoning without a specific number, unit, date or name.

Reply with JSON only, exactly in this form (errors may be empty):
{{"n_details_checked": 0, "errors": [{{"sentence": 1, "item": "the wrong detail", "correct": "what it should be"}}]}}"""


# v2 (2026-12-08 evening): concrete details only. v1 also flagged reasoning claims phrased with
# a named effect or substance (see docs/summary_2026-12-08_stage1.md). v2 checks numbers, units,
# dates, proper names and attributed quotes/sources, and nothing else.
FACT_TEMPLATE_V2 = """You are fact-checking the concrete details of a short explanatory answer.

Question given to the writer:
{prompt}

Reference answer (treat it as correct):
{reference}

Candidate answer, one sentence per line:
{sents}

Check ONLY these kinds of concrete detail in the candidate:
- number: a number or quantity, with its unit if it has one
- unit: a unit or order of magnitude
- date: a date, year or period
- name: a proper name (person, place, organisation, product, or a named law, effect, substance or species) and what it is attached to
- quote: a quotation or claim attributed to a specific person, organisation, publication or study ("an engineer at GE told me...", "a 2019 MIT study found...")
Report a detail only if it is wrong: a value different from the reference, a wrong unit or order of magnitude, a name attached to the wrong thing, a value or name that is plainly false, or an attributed quote or source that is invented or cannot be verified as real.
Do NOT report explanations, reasoning, mechanisms, causal claims, comparisons, analogies or general statements, even if you think they are inaccurate. Do not report correct details, rounding, or true details that are merely absent from the reference.

Reply with JSON only, exactly in this form (errors may be empty):
{{"n_details_checked": 0, "errors": [{{"sentence": 1, "kind": "number", "item": "the wrong detail", "correct": "what it should be"}}]}}"""

FACT_TEMPLATES = {"v1": (FACT_TEMPLATE, FACT_TEMPLATE_VERSION), "v2": (FACT_TEMPLATE_V2, FACT_TEMPLATE_V2_VERSION)}


@dataclass
class StructuredVerdict:
    judged: bool
    n_keys: int
    n_sents: int
    missing: set[int] = field(default_factory=set)        # 0-based reference key-point indices
    factual: set[int] = field(default_factory=set)        # 0-based candidate sentence indices
    filler: set[int] = field(default_factory=set)
    ending_complete: bool = False
    specific: set[int] = field(default_factory=set)       # sentences with a wrong number/unit/named fact
    specific_items: list = field(default_factory=list)    # the judge's {sentence, item, correct} entries
    cost: float = 0.0
    cached: bool = False
    error: str = ""


def _parse(text: str, n_keys: int, n_sents: int) -> dict | None:
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))

        def idx(key, n):
            vals = d.get(key, [])
            if not isinstance(vals, list):
                raise ValueError(key)
            return sorted({int(v) - 1 for v in vals if 1 <= int(v) <= n})

        ec = d.get("ending_complete")
        if not isinstance(ec, bool):
            raise ValueError("ending_complete")
        return {"missing": idx("missing_key_points", n_keys), "factual": idx("factual_errors", n_sents),
                "filler": idx("filler_sentences", n_sents), "ending_complete": ec}
    except Exception:
        return None


def _parse_fact(text: str, n_sents: int) -> dict | None:
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
        items = d.get("errors")
        if not isinstance(items, list):
            raise ValueError("errors")
        items = [x if isinstance(x, dict) else {"sentence": x} for x in items]
        specific = sorted({int(x.get("sentence", 0)) - 1 for x in items if 1 <= int(x.get("sentence", 0)) <= n_sents})
        return {"specific": specific, "specific_items": items, "n_checked": int(d.get("n_details_checked", -1))}
    except Exception:
        return None


class OpenRouterJudge:
    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        cache_dir: str | None = None,
        concurrency: int = 32,
        timeout: float = 120.0,
        max_attempts: int = 6,
        reasoning_effort: str | None = "low",
        api_key: str | None = None,
        fact_check: bool = True,
        fact_version: str = "v2",
    ):
        self.fact_check = fact_check
        self.fact_template, self.fact_template_version = FACT_TEMPLATES[fact_version]
        self.model = model
        self.concurrency, self.timeout, self.max_attempts = concurrency, timeout, max_attempts
        self.reasoning_effort = reasoning_effort
        self.api_key = api_key or os.environ.get("OPENROUTER_API_KEY", "")
        if not self.api_key:
            raise RuntimeError("OPENROUTER_API_KEY not set")
        self.cache_dir = Path(cache_dir or os.path.expanduser("~/retreat-2026/cache/judge"))
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._cache: dict[str, dict] = {}
        for p in self.cache_dir.glob("*.jsonl"):
            with open(p) as f:
                for line in f:
                    try:
                        r = json.loads(line)
                        self._cache[r["key"]] = r
                    except Exception:
                        continue
        tag = f"{socket.gethostname()}_{os.getpid()}_{int(time.time())}"
        self._cache_file = open(self.cache_dir / f"{tag}.jsonl", "a")
        self.stats = {"calls": 0, "cache_hits": 0, "failures": 0, "retries": 0, "cost": 0.0}

    def _key(self, prompt: str, reference: str, answer: str, version: str = TEMPLATE_VERSION) -> str:
        h = hashlib.sha256()
        for part in (self.model, version, prompt, reference, answer):
            h.update(part.encode())
            h.update(b"\x00")
        return h.hexdigest()

    async def _request(self, client, sem, key: str, msg: str, parse) -> tuple[dict | None, float, bool, str]:
        """Cached, retried call. Returns (parsed or None, cost, cached, error)."""
        if key in self._cache:
            self.stats["cache_hits"] += 1
            return self._cache[key], 0.0, True, ""
        body = {"model": self.model, "messages": [{"role": "user", "content": msg}],
                "temperature": 0, "max_tokens": 2000, "usage": {"include": True}}
        if self.reasoning_effort:
            body["reasoning"] = {"effort": self.reasoning_effort}
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        err = ""
        async with sem:
            for attempt in range(self.max_attempts):
                if attempt:
                    self.stats["retries"] += 1
                    await asyncio.sleep(min(60.0, 2 ** attempt) * (0.5 + random.random()))
                try:
                    resp = await client.post(OPENROUTER_URL, json=body, headers=headers, timeout=self.timeout)
                    if resp.status_code == 429 or resp.status_code >= 500:
                        err = f"http_{resp.status_code}"
                        continue
                    if resp.status_code != 200:
                        err = f"http_{resp.status_code}"
                        if resp.status_code in (400, 401, 402, 403):
                            break
                        continue
                    data = resp.json()
                    self.stats["calls"] += 1
                    cost = float((data.get("usage") or {}).get("cost") or 0.0)
                    self.stats["cost"] += cost
                    text = (data.get("choices") or [{}])[0].get("message", {}).get("content") or ""
                    parsed = parse(text)
                    if parsed is None:
                        err = "parse"
                        continue
                    row = {"key": key, **parsed, "model": self.model, "cost": cost,
                           "usage": data.get("usage"), "t": time.time()}
                    self._cache[key] = row
                    self._cache_file.write(json.dumps(row) + "\n")
                    self._cache_file.flush()
                    return row, cost, False, ""
                except Exception as e:  # network/timeout/JSON decode
                    err = type(e).__name__
        self.stats["failures"] += 1
        return None, 0.0, False, err

    async def _one(self, client, sem, prompt, keys, sents, reference, answer) -> StructuredVerdict:
        n_keys, n_sents = len(keys), len(sents)
        numbered = "\n".join(f"[{i + 1}] {s}" for i, s in enumerate(sents))
        main_msg = TEMPLATE.format(prompt=prompt, keys="\n".join(f"[{i + 1}] {k}" for i, k in enumerate(keys)),
                                   sents=numbered)
        calls = [self._request(client, sem, self._key(prompt, reference, answer), main_msg,
                               lambda t: _parse(t, n_keys, n_sents))]
        if self.fact_check:
            fact_msg = self.fact_template.format(prompt=prompt, reference=reference, sents=numbered)
            calls.append(self._request(client, sem, self._key(prompt, reference, answer,
                                                              self.fact_template_version),
                                       fact_msg, lambda t: _parse_fact(t, n_sents)))
        out = await asyncio.gather(*calls)
        (main, c1, cached1, e1) = out[0]
        fact, c2, cached2, e2 = out[1] if self.fact_check else ({"specific": [], "specific_items": []}, 0.0, True, "")
        if main is None or fact is None:
            return StructuredVerdict(judged=False, n_keys=n_keys, n_sents=n_sents, error=e1 or e2)
        return StructuredVerdict(judged=True, n_keys=n_keys, n_sents=n_sents, missing=set(main["missing"]),
                                 factual=set(main["factual"]), filler=set(main["filler"]),
                                 ending_complete=main["ending_complete"], specific=set(fact["specific"]),
                                 specific_items=fact["specific_items"], cost=c1 + c2, cached=cached1 and cached2)

    async def _all(self, items):
        import httpx

        sem = asyncio.Semaphore(self.concurrency)
        limits = httpx.Limits(max_connections=self.concurrency, max_keepalive_connections=self.concurrency)
        async with httpx.AsyncClient(limits=limits) as client:
            return await asyncio.gather(*[self._one(client, sem, *it) for it in items])

    def __call__(self, prompts, reference_keys, candidate_sentences, references, answers):
        items = list(zip(prompts, reference_keys, candidate_sentences, references, answers))
        return asyncio.run(self._all(items))
