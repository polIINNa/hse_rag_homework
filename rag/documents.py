"""Метаданные документов корпуса: организация, год и тип отчёта."""

import json
from functools import lru_cache

from rag.config import DOCUMENTS_PATH

PERIOD_NAMES = {
    "annual": "годовая финансовая отчётность за год, закончившийся 31 декабря",
    "6m": "промежуточная финансовая отчётность за шесть месяцев, закончившихся 30 июня",
}


@lru_cache(maxsize=1)
def load_documents():
    """doc_id -> метаданные (path, organization, pages, org, year, period)."""
    documents = {}
    with DOCUMENTS_PATH.open(encoding="utf-8") as source:
        for line in source:
            if not line.strip():
                continue
            item = json.loads(line)
            org, year, period = item["doc_id"].split("_")
            item.update(org=org, year=int(year), period=period)
            documents[item["doc_id"]] = item
    return documents


def page_header(doc_id, page):
    """Короткий заголовок страницы с метаданными — добавляется к тексту для эмбеддинга и LLM."""
    doc = load_documents()[doc_id]
    return f"{doc['organization']}. {PERIOD_NAMES[doc['period']]} {doc['year']} года. Страница {page}."
