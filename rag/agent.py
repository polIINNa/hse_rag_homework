"""Agentic RAG: модель сама решает, хватает ли найденных страниц или нужен дополнительный поиск.

Раунд 0 — обычный гибридный поиск по вопросу. В каждом раунде LLM возвращает JSON:
  {"action": "answer", "answer": ..., "sources": [...]}            — ответ готов;
  {"action": "search", "queries": [...], "useful": [...]}           — нужен поиск по своим запросам.
Для следующего раунда остаются полезные страницы (useful, не больше max_kept) плюс новые, найденные
по запросам агента (уже показанные страницы не повторяются; всего не больше max_pages). Модель видит
уже сделанные запросы и сколько раундов осталось. Когда раунды кончились, поиск ничего нового не дал
или модель вернула ни ответа, ни запросов, следует последний раунд с промптом базового RAG — только ответ.
"""

import json
import re

from rag.llm import chat
from rag.pipeline import ANSWER_RULES, ROLE, SYSTEM_PROMPT, format_context, group_context, parse_response
from rag.retriever import Retriever, SearchConfig
from rag.tracing import traceable

AGENT_PROMPT = f"""{ROLE}

Работа идёт раундами. В каждом раунде тебе даны фрагменты страниц, найденные поиском, и ты решаешь, хватает ли их для полного ответа.
- Если хватает (есть все нужные показатели для всех частей вопроса), верни:
  {{"action": "answer", "answer": "ответ на русском", "sources": [номера фрагментов, на которых основан ответ]}}
- Если чего-то не хватает (например, итога для расчёта доли, данных другого банка, другой отчётной даты или периода, нужного раздела примечаний), верни:
  {{"action": "search", "queries": ["запрос 1", "..."], "useful": [номера фрагментов, которые уже пригодятся для ответа]}}
  queries — от 1 до 3 коротких поисковых запросов только о недостающих данных; в каждом укажи организацию, показатель и отчётную дату или период.
Не запрашивай поиск, если ответ уже есть во фрагментах, и не повторяй уже выполненные запросы.

Правила ответа:
{ANSWER_RULES}

Верни только JSON без Markdown."""


def _numbers(values):
    result = []
    for value in values if isinstance(values, list) else []:
        if isinstance(value, int) or (isinstance(value, str) and value.strip().isdigit()):
            result.append(int(value))
    return result


def _load_json(text):
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
    match = re.search(r"\{.*\}", cleaned, re.S)
    for candidate in (cleaned, match.group(0) if match else None):
        if candidate:
            try:
                data = json.loads(candidate, strict=False)  # strict=False: переводы строк внутри ответа
            except json.JSONDecodeError:
                continue
            if isinstance(data, dict):
                return data
    return None


def parse_action(text):
    """JSON ответа модели -> {action, answer, sources, queries, useful}.

    action: "search" (есть запросы), "answer" (есть ответ или ответ не в JSON) или
    "invalid" (JSON без ответа и без запросов — тогда агент переходит к последнему раунду).
    """
    data = _load_json(text)
    if data is None:
        return {"action": "answer", "answer": text.strip(), "sources": [], "queries": [], "useful": []}
    raw_queries = data.get("queries", [])
    if isinstance(raw_queries, str):
        raw_queries = [raw_queries]
    queries = [str(q).strip() for q in raw_queries if str(q).strip()] if isinstance(raw_queries, list) else []
    answer = str(data.get("answer", "") or "").strip()
    if queries and data.get("action") != "answer":
        action = "search"
    elif answer:
        action = "answer"
    else:
        action = "invalid"
    return {
        "action": action,
        "answer": answer,
        "sources": _numbers(data.get("sources", [])),
        "queries": queries,
        "useful": _numbers(data.get("useful", [])),
    }


def _pick(pages, numbers):
    picked = []
    for number in numbers:
        if 1 <= number <= len(pages) and pages[number - 1] not in picked:
            picked.append(pages[number - 1])
    return picked


def _base_message(pages, question):
    return f"Фрагменты отчётов:\n\n{format_context(pages)}\n\nВопрос: {question}"


class AgenticRAG:
    def __init__(self, search_config=None, max_rounds=2, per_query=3, max_queries=3, max_kept=4, max_pages=12,
                 retriever=None, chat_fn=None, fallback_pages=1):
        self.retriever = retriever or Retriever(search_config or SearchConfig())
        self.chat = chat_fn or chat
        self.max_rounds = max_rounds  # сколько раз агент может запросить дополнительный поиск
        self.per_query = per_query  # новых страниц на один запрос агента
        self.max_queries = max_queries
        self.max_kept = max_kept  # сколько полезных страниц переносится в следующий раунд
        self.max_pages = max_pages  # предел страниц в одном раунде (бюджет токенов)
        self.fallback_pages = fallback_pages

    @traceable(name="agent_search", run_type="retriever")
    def _search_more(self, question, queries, seen):
        new_pages = []
        for query in queries:
            for found in self.retriever.search(query, top_k=self.per_query, exclude=seen, context=question):
                key = (found["doc_id"], found["page"])
                if key not in seen:
                    seen.add(key)
                    new_pages.append(found)
        return new_pages

    @traceable(name="agentic_rag", run_type="chain")
    def rag(self, question: str) -> dict:
        pages = self.retriever.search(question)
        seen = {(p["doc_id"], p["page"]) for p in pages}
        all_queries = []
        rounds_left = self.max_rounds
        while rounds_left > 0:
            message = _base_message(pages, question)
            if all_queries:
                message += "\n\nУже выполненные поисковые запросы: " + "; ".join(all_queries) + "."
            message += f"\nОсталось дополнительных раундов поиска: {rounds_left}."
            raw = self.chat(AGENT_PROMPT, message)
            action = parse_action(raw)
            if action["action"] == "answer":
                return self._finish(action["answer"], action["sources"], pages, all_queries)
            if action["action"] == "invalid":
                break  # ни ответа, ни запросов — сразу последний раунд

            queries = action["queries"][: self.max_queries]
            all_queries.extend(queries)
            new_pages = self._search_more(question, queries, seen)
            if not new_pages:
                break  # поиск ничего нового не дал — отвечаем по тому, что есть
            kept = (_pick(pages, action["useful"]) or pages[:2])[: self.max_kept]
            pages = (kept + new_pages)[: self.max_pages]
            rounds_left -= 1

        # Последний раунд: протокол базового RAG — только ответ, без возможности искать.
        raw = self.chat(SYSTEM_PROMPT, _base_message(pages, question))
        answer, sources = parse_response(raw)
        return self._finish(answer or raw.strip(), sources, pages, all_queries)

    def _finish(self, answer, sources, pages, queries):
        used = _pick(pages, sources) or pages[: self.fallback_pages]
        return {"answer": answer, "context": group_context(used), "queries": queries}
