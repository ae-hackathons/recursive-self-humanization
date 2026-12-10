"""Generic async OpenRouter chat client: bounded concurrency, temperature 0 by default,
JSON-only replies, per-process JSONL cache, retries with backoff, timeout, cost tracking.

Failed items come back as None (callers must exclude them, never default-score them).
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
from pathlib import Path

URL = "https://openrouter.ai/api/v1/chat/completions"


def parse_json(text: str) -> dict | None:
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None


class OpenRouterChat:
    def __init__(self, model: str, cache_dir: str, tag: str, concurrency: int = 16, timeout: float = 120.0,
                 max_attempts: int = 6, max_tokens: int = 400, temperature: float = 0.0):
        self.model, self.tag = model, tag
        self.concurrency, self.timeout, self.max_attempts = concurrency, timeout, max_attempts
        self.max_tokens, self.temperature = max_tokens, temperature
        self.key = os.environ.get("OPENROUTER_API_KEY", "")
        if not self.key:
            raise RuntimeError("OPENROUTER_API_KEY not set")
        self.dir = Path(cache_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.cache: dict[str, dict] = {}
        for p in self.dir.glob("*.jsonl"):
            for line in open(p):
                try:
                    r = json.loads(line)
                    self.cache[r["key"]] = r
                except Exception:
                    pass
        self._f = open(self.dir / f"{socket.gethostname()}_{os.getpid()}_{int(time.time())}.jsonl", "a")
        self.stats = {"calls": 0, "cache_hits": 0, "failures": 0, "retries": 0, "cost": 0.0, "invalid_replies": 0}
        self.rejects: list[dict] = []   # first 50 replies that failed parsing/validation (raw text, finish_reason)

    def _key(self, prompt: str) -> str:
        return hashlib.sha256(f"{self.model}\x00{self.tag}\x00{prompt}".encode()).hexdigest()

    async def _one(self, client, sem, prompt: str, validate) -> dict | None:
        key = self._key(prompt)
        if key in self.cache:
            self.stats["cache_hits"] += 1
            return self.cache[key]["parsed"]
        body = {"model": self.model, "messages": [{"role": "user", "content": prompt}],
                "temperature": self.temperature, "max_tokens": self.max_tokens, "usage": {"include": True}}
        headers = {"Authorization": f"Bearer {self.key}", "Content-Type": "application/json"}
        async with sem:
            for attempt in range(self.max_attempts):
                if attempt:
                    self.stats["retries"] += 1
                    await asyncio.sleep(min(60.0, 2 ** attempt) * (0.5 + random.random()))
                try:
                    r = await client.post(URL, json=body, headers=headers, timeout=self.timeout)
                    if r.status_code in (400, 401, 402, 403):
                        break
                    if r.status_code != 200:
                        continue
                    data = r.json()
                    self.stats["calls"] += 1
                    cost = float((data.get("usage") or {}).get("cost") or 0.0)
                    self.stats["cost"] += cost
                    text = (data.get("choices") or [{}])[0].get("message", {}).get("content") or ""
                    parsed = parse_json(text)
                    if parsed is None or (validate and not validate(parsed)):
                        self.stats["invalid_replies"] += 1
                        if len(self.rejects) < 50:
                            self.rejects.append({"raw": text, "finish_reason": (data.get("choices") or [{}])[0].get(
                                "finish_reason")})
                        continue
                    row = {"key": key, "parsed": parsed, "raw": text, "cost": cost, "model": self.model,
                           "tag": self.tag, "t": time.time()}
                    self.cache[key] = row
                    self._f.write(json.dumps(row) + "\n")
                    self._f.flush()
                    return parsed
                except Exception:
                    continue
        self.stats["failures"] += 1
        return None

    async def _all(self, prompts, validate):
        import httpx

        sem = asyncio.Semaphore(self.concurrency)
        async with httpx.AsyncClient() as client:
            vs = validate if isinstance(validate, (list, tuple)) else [validate] * len(prompts)
            return await asyncio.gather(*[self._one(client, sem, p, v) for p, v in zip(prompts, vs)])

    def __call__(self, prompts: list[str], validate=None) -> list[dict | None]:
        return asyncio.run(self._all(prompts, validate))
