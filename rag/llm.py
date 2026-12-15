import json
import os
import re
import threading
import time

import requests
from dotenv import load_dotenv

from rag.config import ROOT

LLM_URL = "https://claude.gigaparsers.ru/v1/messages"
LLM_MODEL = "deepseek-flash"


class RateLimiter:
    def __init__(self, max_calls, period=60.0):
        self.max_calls = max_calls
        self.period = period
        self.calls = []
        self.lock = threading.Lock()

    def _prune(self, now):
        self.calls = [t for t in self.calls if now - t < self.period]

    def wait_until_free(self, n=1):
        while True:
            with self.lock:
                now = time.monotonic()
                self._prune(now)
                if len(self.calls) + n <= self.max_calls:
                    return
                delay = self.calls[len(self.calls) + n - self.max_calls - 1] + self.period - now
            time.sleep(max(delay, 0.05))

    def acquire(self):
        while True:
            with self.lock:
                now = time.monotonic()
                self._prune(now)
                if len(self.calls) < self.max_calls:
                    self.calls.append(now)
                    return
                delay = self.calls[0] + self.period - now
            time.sleep(max(delay, 0.05))


PROXY_LIMITER = RateLimiter(max_calls=9, period=60.0)


class LLMClient:
    def __init__(self, model=LLM_MODEL, max_retries=6):
        load_dotenv(ROOT / ".env")
        self.model = model
        self.max_retries = max_retries
        self.tokens_in = 0
        self.tokens_out = 0
        self.session = requests.Session()
        self.session.headers.update({
            "x-api-key": os.environ["LLM_API_KEY"],
            "anthropic-version": "2023-06-01",
        })

    def complete(self, system, user, max_tokens=1500):
        payload = {
            "model": self.model,
            "max_tokens": max_tokens,
            "temperature": 0,
            "thinking": {"type": "disabled"},
            "system": system,
            "messages": [{"role": "user", "content": user}],
        }
        for attempt in range(self.max_retries):
            PROXY_LIMITER.acquire()
            try:
                r = self.session.post(LLM_URL, json=payload, timeout=180)
            except requests.RequestException:
                time.sleep(2 ** attempt)
                continue
            if r.status_code == 429 or r.status_code >= 500:
                retry_after = float(r.headers.get("Retry-After") or 10 * (attempt + 1))
                if retry_after > 120:
                    raise RuntimeError(f"LLM quota exhausted, the service asks to wait {retry_after / 3600:.1f} h: {r.text[:300]}")
                time.sleep(retry_after)
                continue
            r.raise_for_status()
            data = r.json()
            usage = data.get("usage", {})
            self.tokens_in += (
                usage.get("input_tokens", 0)
                + usage.get("cache_read_input_tokens", 0)
                + usage.get("cache_creation_input_tokens", 0)
            )
            self.tokens_out += usage.get("output_tokens", 0)
            return "".join(b["text"] for b in data["content"] if b["type"] == "text").strip()
        raise RuntimeError(f"LLM did not respond after {self.max_retries} attempts")


def parse_json(text):
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1].rsplit("```", 1)[0]
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.S)
        if match:
            return json.loads(match.group(0))
        raise
