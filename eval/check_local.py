"""Offline checks for document routing, corpus alignment and context computation."""
import json
from unittest.mock import patch

from eval.search import Search, documents, ROOT
from eval.eval_functions import score_context
from eval.rag_example import RAG


def check():
    docs = [json.loads(row) for row in (ROOT / "data/documents.jsonl").read_text(
        encoding="utf-8").splitlines()]
    names = [doc["doc_id"] for doc in docs]
    assert documents("Отчётность Совкомбанка за шесть месяцев 2024 года", names) == ["sovkom_2024_6m"]
    assert documents("Данные ЗАО Альфа-Банк за 2024 год", names) == ["alfa_2024_annual"]
    assert documents("РСХБ по состоянию на 31 декабря 2023 года", names) == ["rshb_2023_annual"]
    assert set(documents("Чьи активы выше за 2024 год, у ВТБ или Сбера?", names)) == {
        "sber_2024_annual", "vtb_2024_annual"}
    system = RAG()
    assert len(system.search.pages) == len(system.search.vectors) == sum(d["pages"] for d in docs)
    assert all(len(system.search.by_doc[d["doc_id"]]) == d["pages"] for d in docs)
    question = "Назови чистые процентные доходы Совкомбанка за 2024 год"
    with patch.object(system, "_ask", side_effect=["ПОИСК: процентные доходы", "Проверка"]) as fake:
        result = system.rag(question)
        assert fake.call_count == 2 and result["answer"] == "Проверка"
        assert len(result["context"]) == 1 and len(result["context"][0]["pages"]) == 4
    with patch.object(system, "_ask", return_value="Проверка") as fake:
        result = system.rag(question)
        assert fake.call_count == 1 and len(result["context"][0]["pages"]) == 2
    assert score_context(result["context"], result["context"]) == {
        "context_recall": 1.0, "context_precision": 1.0}
    print("OK: routing, index, single search, additional search, context metrics")


if __name__ == "__main__":
    check()
