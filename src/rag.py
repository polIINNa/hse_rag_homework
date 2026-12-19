import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import json
from pathlib import Path

import numpy as np
import requests
from dotenv import load_dotenv
from langsmith import traceable
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"

load_dotenv(ROOT / ".env")

MODEL_NAME = "intfloat/multilingual-e5-small"
API_URL = "https://claude.gigaparsers.ru/v1/messages"


class RAG:

    def __init__(self):
        print("Загрузка модели...")

        self.model = SentenceTransformer(
            MODEL_NAME,
            device="cpu"
        )

        self.model.encode(
            ["query: тест"],
            normalize_embeddings=True
        )

        import faiss

        self.index = faiss.read_index(
            str(ARTIFACTS / "index.faiss")
        )

        with open(
            ARTIFACTS / "chunks.jsonl",
            encoding="utf-8"
        ) as f:
            self.chunks = [
                json.loads(line)
                for line in f
                if line.strip()
            ]

        assert self.index.ntotal == len(self.chunks)

        self.api_key = os.environ["LLM_API_KEY"]

        print("RAG готов.")

    @traceable(name="Vector Search")
    def search(self, question, top_k=8):
        vector = self.model.encode(
            ["query: " + question],
            normalize_embeddings=True,
            convert_to_numpy=True
        )

        vector = np.ascontiguousarray(
            vector,
            dtype=np.float32
        )

        scores, indices = self.index.search(
            vector, top_k * 4
        )

        results = []
        seen = set()

        for idx in indices[0]:
            if idx < 0:
                continue

            chunk = self.chunks[idx]

            key = (
                chunk["doc_id"],
                chunk["page"]
            )

            if key in seen:
                continue

            seen.add(key)

            results.append({
                "doc_id": chunk["doc_id"],
                "page": chunk["page"],
                "text": chunk["text"]
            })

            if len(results) >= top_k:
                break

        return results

    @traceable(name="LLM Generation")
    def generate(self, question, documents, final=False):
        context = "\n\n".join(
            f"[{i}] {doc['doc_id']}, "
            f"страница {doc['page']}\n"
            f"{doc['text']}"
            for i, doc in enumerate(documents, start=1)
        )

        system_prompt = """
Ты аналитик финансовой отчетности банков.
Отвечай на русском языке строго по предоставленным
фрагментам финансовой отчетности.

Проверяй организацию, отчетный период, единицы
измерения и соответствие показателей вопросу.

Если вопрос состоит из нескольких частей,
ответь на каждую из них.

Не придумывай факты и числовые значения.
Указывай только источники, подтверждающие ответ.

Верни исключительно JSON следующего формата:
{
    "answer": "Ответ на вопрос",
    "sources": [1, 2],
    "search_query": ""
}

В sources укажи номера использованных фрагментов
в квадратных скобках из предоставленного контекста.
Не включай нерелевантные источники.
"""

        if final:
            system_prompt += """
Дополнительный поиск уже выполнен.
Сформируй окончательный ответ.
Если информации недостаточно, прямо укажи это.
Поле search_query оставь пустым.
"""
        else:
            system_prompt += """
Самостоятельно оцени достаточность информации.
Если данных недостаточно, сформулируй новый
поисковый запрос в поле search_query.
Включи в него банк, отчетный период и необходимый
финансовый показатель.
Если информации достаточно, оставь search_query пустым.
"""

        response = requests.post(
            API_URL,
            headers={
                "x-api-key": self.api_key,
                "anthropic-version": "2023-06-01"
            },
            json={
                "model": "deepseek-flash",
                "max_tokens": 1024,
                "temperature": 0,
                "thinking": {"type": "disabled"},
                "system": system_prompt,
                "messages": [
                    {
                        "role": "user",
                        "content": (
                            f"Вопрос: {question}\n\n"
                            f"Контекст:\n{context}"
                        )
                    }
                ]
            },
            timeout=90
        )

        response.raise_for_status()

        text = "".join(
            block["text"]
            for block in response.json()["content"]
            if block["type"] == "text"
        ).strip()

        if text.startswith("```"):
            text = text.split("\n", 1)[1]
            text = text.rsplit("```", 1)[0].strip()

        return json.loads(text)

    @traceable(name="Agentic RAG")
    def rag(self, question):
        documents = self.search(question)

        decision = self.generate(
            question,
            documents
        )

        new_query = decision.get("search_query", "")

        if new_query and new_query.strip():
            print("Дополнительный поиск:", new_query)

            additional = self.search(new_query)

            seen = {
                (d["doc_id"], d["page"])
                for d in documents
            }

            for doc in additional:
                key = (doc["doc_id"], doc["page"])

                if key not in seen:
                    documents.append(doc)
                    seen.add(key)

            decision = self.generate(
                question,
                documents,
                final=True
            )

        sources = decision.get("sources", [])
        selected = {}

        for source in sources:
            try:
                idx = int(source) - 1
            except (ValueError, TypeError):
                continue

            if 0 <= idx < len(documents):
                doc = documents[idx]

                selected.setdefault(
                    doc["doc_id"], set()
                ).add(doc["page"])

        context = [
            {
                "doc_id": doc_id,
                "pages": sorted(pages)
            }
            for doc_id, pages in selected.items()
        ]

        return {
            "answer": decision["answer"],
            "context": context
        }


if __name__ == "__main__":
    system = RAG()

    question = (
        "Какие макроэкономические факторы используются "
        "ВТБ в качестве базового набора для учёта "
        "макроэкономических ожиданий при расчёте PD "
        "в течение 12 месяцев согласно отчётности "
        "за 2025 год?"
    )

    result = system.rag(question)

    print("\nРЕЗУЛЬТАТ:")
    print(json.dumps(
        result,
        ensure_ascii=False,
        indent=2
    ))