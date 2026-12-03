import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import requests

from rag.config import ROOT
from rag.llm import LLM


def main():
    if not os.getenv("LLM_API_KEY"):
        print("LLM_API_KEY: отсутствует. Заполните .env в папке проекта.")
        return 1
    try:
        reply = LLM().complete("Ответь одним словом: готово.", [{"role": "user", "content": "Проверка подключения."}], max_tokens=20)
        print("Модель: подключение работает." if reply.strip() else "Модель: пустой ответ.")
    except Exception as error:
        print(f"Модель: не удалось подключиться ({type(error).__name__}).")
        return 1
    if os.getenv("LANGSMITH_API_KEY"):
        endpoint = os.getenv("LANGSMITH_ENDPOINT", "https://api.smith.langchain.com")
        headers = {"x-api-key": os.environ["LANGSMITH_API_KEY"]}
        if os.getenv("LANGSMITH_WORKSPACE_ID"):
            headers["X-Tenant-Id"] = os.environ["LANGSMITH_WORKSPACE_ID"]
        try:
            response = requests.get(endpoint.rstrip("/") + "/datasets", params={"limit": 1}, headers=headers, timeout=30)
            print(f"LangSmith: HTTP {response.status_code}.")
        except requests.RequestException as error:
            print(f"LangSmith: ошибка соединения ({type(error).__name__}).")
    else:
        print("LangSmith: ключ пока не добавлен.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
