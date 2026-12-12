import json
import os
import threading
import time
from collections import deque

import numpy as np
import requests
from dotenv import load_dotenv

from .corpus import ROOT

load_dotenv(ROOT / ".env")
_local = threading.local()
_gate = threading.Lock()
_next_embedding = 0.0


_llm_calls = deque()


def llm_slot(reserve=1, record=True):
    now = time.monotonic()
    while _llm_calls and _llm_calls[0] + 61 <= now:
        _llm_calls.popleft()
    if len(_llm_calls) + reserve > 10:
        time.sleep(max(0, _llm_calls[len(_llm_calls)+reserve-11] + 61 - now))
    if record:
        _llm_calls.append(time.monotonic())


def post(url, headers, payload, tries=7):
    if not hasattr(_local, "session"):
        _local.session = requests.Session()
    for attempt in range(tries):
        try:
            if url.endswith("/v1/messages"):
                llm_slot()
            response = _local.session.post(url, headers=headers, json=payload, timeout=(10, 100))
            if response.status_code not in (408, 429, 500, 502, 503, 504):
                response.raise_for_status()
                return response.json()
            if response.status_code == 429 and any(w in response.text.lower() for w in ("daily", "дневн", "суточ", "budget exceeded", "quota exhausted")):
                raise RuntimeError("Исчерпан лимит сервиса: " + response.text[:250])
            if attempt == tries - 1:
                response.raise_for_status()
            delay = max(float(response.headers.get("Retry-After") or 0), min(2**attempt, 30))
        except (requests.Timeout, requests.ConnectionError):
            if attempt == tries - 1:
                raise
            delay = min(2**attempt, 30)
        time.sleep(delay)
    raise RuntimeError("Сервис недоступен")


def embed(text):
    global _next_embedding
    with _gate:
        now = time.monotonic()
        start = max(now, _next_embedding)
        _next_embedding = start + 1.04
    time.sleep(max(0.0, start - now))
    data = post("https://embeddings.parsers360.ru:10443/embed",
                {"Authorization": "Bearer " + os.environ["EMB_KEY"]}, {"text": text[:20000]})
    vector = np.asarray(data["embedding"], dtype=np.float32)
    if vector.shape != (1024,) or not np.isfinite(vector).all():
        raise ValueError("Невалидный вектор от сервиса эмбеддингов")
    return vector / max(np.linalg.norm(vector), 1e-12)


def generate(system, message):
    response = post("https://claude.gigaparsers.ru/v1/messages",
                    {"x-api-key": os.environ["LLM_API_KEY"], "anthropic-version": "2023-06-01"},
                    {"model": "deepseek-flash", "temperature": 0, "max_tokens": 1000,
                     "thinking": {"type": "disabled"}, "system": system,
                     "messages": [{"role": "user", "content": message}]})
    text = "".join(b["text"] for b in response["content"] if b["type"] == "text").strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    return json.loads(text)
