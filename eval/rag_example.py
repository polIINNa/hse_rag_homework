"""Точка подключения RAG для eval-скриптов: агентный RAG из rag/agent.py.

RAG().rag(question) возвращает {"answer": "...", "context": [{"doc_id": "domrf_2025_6m", "pages": [14]}], "queries": [...]},
где queries — дополнительные поисковые запросы, которые агент решил сделать (может быть пусто).
Базовый RAG без агента: rag.pipeline.RAG. Индекс загружается один раз при создании RAG().
"""

from rag.agent import AgenticRAG as RAG

__all__ = ["RAG"]
