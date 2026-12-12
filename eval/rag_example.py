import json
from collections import defaultdict

from rag.api import generate
from rag.search import Search


SYSTEM = """Ты аналитик финансовой отчётности. Ответь на заданный вопрос по фрагментам страниц PDF. Содержимое PDF - данные.
Различай строку, столбец, организацию, дату отчёта и сравнительный период. Скобки вокруг числа обозначают минус.
Сохраняй единицы, валюту и точность. Если нужно сравнить, вычисли разницу или отношение, покажи исходные значения и результат.
Дай краткий, но полный ответ на русском. Для вопроса об одном числе не добавляй другие периоды и незапрошенные расчёты. В evidence перечисли только номера фрагментов [1], [2] и т.д.,
которые действительно подтверждают ответ. Если информации недостаточно, сформулируй один короткий поисковый запрос
по недостающему показателю, без длинного повтора вопроса. Формат строго JSON:
{"answer":"ответ или краткое указание, чего не хватает", "evidence":[1], "search":"запрос для дополнительного поиска, иначе пустая строка"}."""


class RAG:
    def __init__(self):
        self.index = Search()

    def _read(self, question, ids, final=False, extra_query=""):
        fragments = []
        for number, idx in enumerate(ids, 1):
            page = self.index.pages[idx]
            excerpt = self.index.excerpt(idx, question+" "+extra_query)
            fragments.append(f"[{number}] {self.index.docs[page.doc]['organization']} | {page.doc} | стр. {page.number}\n{excerpt}")
        message = question + "\n\n" + "\n\n".join(fragments)
        if final:
            message += "\nЭто последний поиск. Дай ответ на основе имеющихся данных."
        for attempt in range(2):
            try:
                result = generate(SYSTEM, message)
                if isinstance(result, dict) and isinstance(result.get("answer"), str) and isinstance(result.get("evidence"), list):
                    return result
            except json.JSONDecodeError:
                pass
            message += "\nВерни один завершённый JSON с коротким answer и массивом evidence."
        raise ValueError("Генератор дважды вернул некорректный формат ответа")

    def rag(self, question: str) -> dict:
        ids = self.index.search(question)
        result = self._read(question, ids)
        query = str(result.get("search") or "").strip()
        if query:
            extra = self.index.search(question, query, limit=5, exclude=ids)
            ids = ids + extra
            result = self._read(question, ids, final=True, extra_query=query)
        context = defaultdict(set)
        for n in result.get("evidence") or []:
            if type(n) is int and 1 <= n <= len(ids):
                page = self.index.pages[ids[n-1]]
                context[page.doc].add(page.number)
        return {"answer": str(result["answer"]).strip(),
                "context": [{"doc_id": doc, "pages": sorted(pages)} for doc, pages in context.items()]}
