"""RAG по финансовой отчётности: поиск страниц + генерация ответа с указанием использованных страниц."""

import json
import re

from rag.documents import page_header
from rag.llm import chat
from rag.retriever import Retriever, SearchConfig
from rag.tracing import traceable

ROLE = "Ты аналитик финансовой отчётности банков. Отвечай на вопрос строго по приведённым фрагментам страниц отчётов."

# Правила ответа, общие для базового RAG и агента (rag/agent.py).
ANSWER_RULES = """1. Используй только факты из фрагментов. Сверяй организацию, вид отчёта (годовой или за шесть месяцев), отчётную дату или период и нужный столбец таблицы.
2. Всегда указывай единицы измерения (например, «млн руб.», «млрд руб.», «тыс. руб.», «тыс. белорусских рублей», «%»). Бери их из заголовка таблицы или текста («в миллионах российских рублей» и т. п.); если на странице их нет, определи по другим фрагментам того же отчёта (в шапке основных форм отчётности). Не пиши оговорок вроде «судя по масштабу». Числа переписывай точно, в той же точности, что в отчёте; отрицательные значения в скобках означают минус.
3. Записывай числа в русской нотации: разряды разделяй пробелами, дробную часть — запятой (например, 1 670 156 и 46,3%). Если в отчёте разряды разделены запятыми (1,670,156) или дробь отделена точкой (46.3%), переведи в русскую запись.
4. Если вопрос составной, ответь на каждую часть. Если нужно вычисление (разница, отношение, доля, изменение), приведи исходные значения и результат.
5. Отвечай кратко и по существу: 1–4 предложения, без рассуждений о ходе поиска.
6. В sources перечисли номера фрагментов, на которых действительно основан ответ (обычно 1–3). Не включай фрагменты, которые не использовал."""

SYSTEM_PROMPT = f"""{ROLE}

Правила:
{ANSWER_RULES}
7. Внимательно ищи нужные показатели во всех фрагментах: итоги («Итого активов», «Итого средств клиентов», прибыль за период) обычно есть в основных формах отчётности (отчёт о финансовом положении, о прибылях и убытках). Не отвечай, что данных нет, если можешь найти или вычислить ответ; если точного ответа нет, дай наиболее обоснованный ответ по имеющимся данным.

Верни только JSON без Markdown: {{"answer": "ответ на русском", "sources": [номера фрагментов]}}"""


def format_context(pages):
    blocks = []
    for number, page in enumerate(pages, 1):
        header = page_header(page["doc_id"], page["page"])
        blocks.append(f"### Фрагмент {number} (doc_id={page['doc_id']}, стр. {page['page']}). {header}\n{page['text']}")
    return "\n\n".join(blocks)


def parse_response(text):
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
    try:
        data = json.loads(text, strict=False)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.S)
        if not match:
            return text, []
        try:
            data = json.loads(match.group(0), strict=False)
        except json.JSONDecodeError:
            return text, []
    answer = str(data.get("answer", "")).strip()
    sources = [int(s) for s in data.get("sources", []) if str(s).strip().isdigit()]
    return answer, sources


def group_context(pages):
    """[{doc_id, page}, ...] -> [{doc_id, pages: [...]}, ...] в формате eval."""
    grouped = {}
    for page in pages:
        grouped.setdefault(page["doc_id"], [])
        if page["page"] not in grouped[page["doc_id"]]:
            grouped[page["doc_id"]].append(page["page"])
    return [{"doc_id": doc_id, "pages": sorted(page_numbers)} for doc_id, page_numbers in grouped.items()]


class RAG:
    def __init__(self, search_config=None, fallback_pages=1):
        self.retriever = Retriever(search_config or SearchConfig())
        self.fallback_pages = fallback_pages

    @traceable(name="basic_rag", run_type="chain")
    def rag(self, question: str) -> dict:
        pages = self.retriever.search(question)
        raw = chat(SYSTEM_PROMPT, f"Фрагменты отчётов:\n\n{format_context(pages)}\n\nВопрос: {question}")
        answer, sources = parse_response(raw)
        used = [pages[i - 1] for i in sources if 1 <= i <= len(pages)]
        if not used:
            used = pages[: self.fallback_pages]
        return {"answer": answer or raw, "context": group_context(used)}
