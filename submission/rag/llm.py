import json
import os
import re

import requests
from langsmith import traceable
from tenacity import retry, retry_if_exception_type, stop_after_attempt

from rag.config import Settings
from rag.rate_limit import retry_delay, wait_for_api


class TemporaryAPIError(RuntimeError):
    def __init__(self, message, retry_after=0):
        super().__init__(message)
        self.retry_after = retry_after


def retry_wait(state):
    return max(getattr(state.outcome.exception(), "retry_after", 0), min(60, 5 * 2 ** (state.attempt_number - 1)))


def parse_json(text):
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        raise ValueError("Модель не вернула JSON.")
    result = json.loads(text[start:end + 1])
    if not isinstance(result, dict):
        raise ValueError("Ожидается JSON-объект.")
    return result


class LLM:
    def __init__(self, settings=None):
        self.settings = settings or Settings()
        if not os.getenv("LLM_API_KEY"):
            raise ValueError("Добавьте ключ преподавателя в LLM_API_KEY в файле .env.")
        self.session = requests.Session()

    @traceable(name="deepseek_flash", run_type="llm")
    @retry(retry=retry_if_exception_type((TemporaryAPIError, requests.Timeout, requests.ConnectionError)), stop=stop_after_attempt(6), wait=retry_wait, reraise=True)
    def complete(self, system, messages, max_tokens=2300):
        wait_for_api(self.settings.api_min_interval_s)
        response = self.session.post(
            self.settings.api_url,
            headers={"x-api-key": os.environ["LLM_API_KEY"], "anthropic-version": "2023-06-01"},
            json={
                "model": self.settings.llm_model, "temperature": 0,
                "thinking": {"type": "disabled"}, "max_tokens": max_tokens,
                "system": system, "messages": messages,
            },
            timeout=(20, 180),
        )
        if response.status_code == 429 or response.status_code >= 500:
            raise TemporaryAPIError(f"Временная ошибка модели: HTTP {response.status_code}", retry_delay(response))
        if response.status_code != 200:
            raise RuntimeError(f"API модели: HTTP {response.status_code}. Проверьте ключ и доступ к deepseek-flash.")
        payload = response.json()
        if payload.get("stop_reason") == "max_tokens":
            raise TemporaryAPIError("Ответ модели оборвался по лимиту токенов.")
        text = "".join(block.get("text", "") for block in payload.get("content", []) if block.get("type") == "text")
        if not text.strip():
            raise TemporaryAPIError("Модель вернула пустой ответ.")
        return text

    def json(self, system, prompt, max_tokens=2300):
        messages = [{"role": "user", "content": prompt}]
        for attempt in range(2):
            text = self.complete(system, messages, max_tokens)
            try:
                return parse_json(text)
            except (ValueError, json.JSONDecodeError):
                if attempt:
                    raise
                messages.extend([
                    {"role": "assistant", "content": text},
                    {"role": "user", "content": "Верни тот же результат как корректный JSON-объект без Markdown."},
                ])
