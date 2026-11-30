"""Клиент LLM (Anthropic-совместимый API claude.gigaparsers.ru, модель deepseek-flash).

У ключа лимит 10 запросов в минуту, поэтому все вызовы LLM в процессе (генерация RAG и
LLM-судья) идут через общий PACER: старты запросов разнесены минимум на LLM_MIN_INTERVAL секунд.
Eval вызывает PACER.ready() до запуска таймера, чтобы ожидание лимита не попадало во время ответа RAG.
"""

import os
import threading
import time

import requests

from rag.config import LLM_MODEL, LLM_URL
from rag.tracing import add_run_metadata, traceable

# Расход токенов LLM в этом процессе (для оценки бюджета: у ключа 2M токенов в сутки).
TOKENS = {"input": 0, "output": 0, "calls": 0}
_TOKENS_LOCK = threading.Lock()


def _record_usage(usage):
    usage = usage or {}
    with _TOKENS_LOCK:
        TOKENS["input"] += usage.get("input_tokens", 0)
        TOKENS["output"] += usage.get("output_tokens", 0)
        TOKENS["calls"] += 1
    add_run_metadata({"input_tokens": usage.get("input_tokens"), "output_tokens": usage.get("output_tokens")})


class Pacer:
    def __init__(self, interval):
        self.interval = interval
        self.lock = threading.Lock()
        self.last_start = 0.0

    def ready(self):
        """Дождаться, пока можно отправить запрос, не занимая слот."""
        with self.lock:
            delay = self.last_start + self.interval - time.monotonic()
        if delay > 0:
            time.sleep(delay)

    def wait(self):
        """Дождаться своей очереди и занять слот."""
        while True:
            with self.lock:
                now = time.monotonic()
                delay = self.last_start + self.interval - now
                if delay <= 0:
                    self.last_start = now
                    return
            time.sleep(delay)


PACER = Pacer(float(os.environ.get("LLM_MIN_INTERVAL", "6.5")))


class DailyLimitExceeded(RuntimeError):
    """Исчерпан дневной лимит токенов ключа: повторять запросы бессмысленно до сброса лимита."""


def _check_daily_limit(response):
    if response is not None and response.status_code == 429 and "daily" in response.text:
        raise DailyLimitExceeded(f"Дневной лимит LLM API исчерпан: {response.text[:300]}")


def _is_rate_limited(error):
    response = getattr(error, "response", None)
    return response is not None and response.status_code == 429


@traceable(name="deepseek-flash", run_type="llm", metadata={"ls_provider": "deepseek", "ls_model_name": LLM_MODEL})
def chat(system, user, max_tokens=1500, temperature=0.0, max_retries=8):
    """Текст ответа модели. Повторяет запрос при 429/5xx и сетевых ошибках."""
    delay = PACER.interval
    last_error = None
    for _ in range(max_retries):
        PACER.wait()
        try:
            response = requests.post(
                LLM_URL,
                headers={"x-api-key": os.environ["LLM_API_KEY"], "anthropic-version": "2023-06-01"},
                json={
                    "model": LLM_MODEL,
                    "max_tokens": max_tokens,
                    "temperature": temperature,
                    "thinking": {"type": "disabled"},
                    "system": system,
                    "messages": [{"role": "user", "content": user}],
                },
                timeout=180,
            )
            _check_daily_limit(response)
            if response.status_code == 429 or response.status_code >= 500:
                last_error = f"HTTP {response.status_code}: {response.text[:200]}"
                time.sleep(delay)
                delay = min(delay * 2, 60)
                continue
            response.raise_for_status()
            data = response.json()
            _record_usage(data.get("usage"))
            return "".join(block["text"] for block in data["content"] if block["type"] == "text").strip()
        except requests.RequestException as error:
            last_error = repr(error)
            time.sleep(delay)
            delay = min(delay * 2, 60)
    raise RuntimeError(f"LLM недоступна: {last_error}")


def paced(function, *args, max_retries=8):
    """Вызвать функцию, делающую один запрос к LLM (например, score_answer), с учётом лимита и повторами при 429."""
    delay = PACER.interval
    for attempt in range(max_retries):
        PACER.wait()
        try:
            return function(*args)
        except requests.RequestException as error:
            _check_daily_limit(getattr(error, "response", None))
            if attempt == max_retries - 1 or not (_is_rate_limited(error) or getattr(error, "response", None) is None
                                                  or error.response.status_code >= 500):
                raise
            time.sleep(delay)
            delay = min(delay * 2, 60)
