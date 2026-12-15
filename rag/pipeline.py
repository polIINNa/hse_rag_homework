import json
import re
from collections import Counter

from rag.embeddings import clean_markdown, describe_document
from rag.llm import LLMClient, parse_json
from rag.retriever import Retriever

SYSTEM_PROMPT = """Ты — аналитик финансовой отчётности банков. Отвечай на вопрос только по пронумерованным фрагментам отчётов ниже.

Как работать:
1. Найди фрагменты, где есть ответ. Проверь организацию, отчётную дату или период, тип отчёта (годовой или за 6 месяцев) и нужный столбец таблицы. В таблицах столбцы часто означают разные даты или периоды — бери значение из столбца, который соответствует вопросу.
2. Смотри, в каких единицах приведена таблица («в миллионах российских рублей», «в тысячах белорусских рублей» и т. п.), и указывай в ответе единицы и валюту. Если на странице единицы не указаны, используй «основные единицы отчёта» из заголовка фрагмента. Не подставляй единицы наугад.
3. Если нужно вычисление (разница, сумма, доля, отношение, изменение в процентах), выпиши исходные значения с единицами, а затем результат. Проценты и отношения округляй до двух знаков после запятой.
4. Числа пиши в русской записи: пробел между разрядами, запятая перед дробной частью (например, 1 151 или 12,86%).
5. Начинай ответ с прямого ответа на вопрос (значение с единицами, «да»/«нет», название), затем кратко поясни. Всего 1–3 предложения, но включай все факты, о которых спрашивают. Не добавляй сведений, о которых не спрашивали.
6. Если прямого ответа нет, дай наиболее обоснованный ответ по имеющимся фрагментам.

Верни только JSON без Markdown:
{"answer": "ответ на русском", "sources": [номера фрагментов, из которых взяты использованные числа и факты]}
В sources укажи только фрагменты, без которых ответ невозможен (обычно 1–2), а не все просмотренные."""


UNITS_PATTERN = re.compile(r"в\s+(миллиардах|миллионах|тысячах)\s+(российских|белорусских)?\s*рубл", re.I)


def detect_units(texts):
    counts = Counter()
    for (doc_id, _), text in texts.items():
        for m in UNITS_PATTERN.finditer(text):
            currency = (m.group(2) or "российских").lower()
            counts[doc_id, f"в {m.group(1).lower()} {currency} рублей"] += 1
    best = {}
    for (doc_id, units), n in counts.items():
        if n > best.get(doc_id, ("", 0))[1]:
            best[doc_id] = (units, n)
    return {doc_id: units for doc_id, (units, _) in best.items()}


def format_fragment(number, hit, units=None):
    title = f"{hit['organization']}, {describe_document(hit['doc_id'])}, doc_id={hit['doc_id']}, страница {hit['page']}"
    if units:
        title += f", основные единицы отчёта: {units}"
    return f"=== Фрагмент [{number}] — {title} ===\n{clean_markdown(hit['text'])}"


class RAG:
    def __init__(self, top_k=7, use_query_cache=False):
        self.retriever = Retriever(use_query_cache=use_query_cache)
        self.llm = LLMClient()
        self.top_k = top_k
        self.units = detect_units(self.retriever.texts)

    def rag(self, question):
        hits = self.retriever.search(question, k=self.top_k)
        fragments = "\n\n".join(
            format_fragment(i, hit, self.units.get(hit["doc_id"])) for i, hit in enumerate(hits, 1)
        )
        user = f"{fragments}\n\nВопрос: {question}"
        raw = self.llm.complete(SYSTEM_PROMPT, user)
        try:
            result = parse_json(raw)
            answer = str(result.get("answer", "")).strip()
            sources = [int(s) for s in result.get("sources", []) if 1 <= int(s) <= len(hits)]
        except (json.JSONDecodeError, TypeError, ValueError, AttributeError):
            answer, sources = raw, []
        if not sources and hits:
            sources = [1]
        context = {}
        for s in sources:
            hit = hits[s - 1]
            context.setdefault(hit["doc_id"], set()).add(hit["page"])
        return {
            "answer": answer,
            "context": [{"doc_id": d, "pages": sorted(p)} for d, p in context.items()],
        }
