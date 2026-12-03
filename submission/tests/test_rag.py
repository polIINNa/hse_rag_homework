from pathlib import Path

import pytest

from eval.eval_functions import score_context
from rag.config import Settings
from rag.llm import parse_json
from rag.pipeline import RAG, merge_pages, validated_context
from rag.prepare import read_jsonl, split_text
from rag.retrieval import Retriever, tokenize
from rag.rate_limit import retry_delay


def test_context_scoring_deduplicates_pages():
    result = score_context(
        [{"doc_id": "a", "pages": [1, 2]}],
        [{"doc_id": "a", "pages": [1, 1, 3]}, {"doc_id": "a", "pages": [1]}],
    )
    assert result == {"context_recall": 0.5, "context_precision": 0.5}


@pytest.mark.parametrize("page", [0, -1, 1.0, True, "1"])
def test_invalid_pdf_number_is_rejected(page):
    with pytest.raises(ValueError):
        score_context([{"doc_id": "a", "pages": [1]}], [{"doc_id": "a", "pages": [page]}])


def test_chunks_cover_text_and_terminate():
    text = "\n".join(f"Строка {i:04d}: значение {i}." for i in range(120))
    chunks = list(split_text(text, size=300, overlap=60))
    assert all(0 < len(chunk) <= 300 for chunk in chunks)
    assert text[:40] in chunks[0]
    assert text[-40:] in chunks[-1]
    for line in text.splitlines():
        assert any(line in chunk for chunk in chunks)
    assert list(split_text("")) == []


def test_only_seen_pages_are_returned():
    visible = [{"doc_id": "a", "page": 2}]
    result = validated_context([
        {"doc_id": "a", "pages": [2, 2, 3, True]},
        {"doc_id": "invented", "pages": [1]},
    ], visible)
    assert result == [{"doc_id": "a", "pages": [2]}]


def test_bank_and_period_filters():
    retriever = object.__new__(Retriever)
    retriever.documents = read_jsonl(Path(__file__).resolve().parents[1] / "data/documents.jsonl")
    assert retriever.infer_documents("Прибыль ВТБ согласно годовой отчетности за 2024 год") == ["vtb_2024_annual"]
    assert retriever.infer_documents("Прибыль Банка ДОМ.РФ за первое полугодие 2025") == ["domrf_2025_6m"]
    comparison = retriever.infer_documents("Сравни Сбербанк и ВТБ за 2024 год")
    assert {"sber_2024_annual", "vtb_2024_annual"}.issubset(comparison)
    assert "vtb_2025_annual" in retriever.infer_documents("Средства ВТБ на 31.12.2024, скорректировано")
    assert all(doc.startswith("alfa_") for doc in retriever.infer_documents("Альфа-Банк Беларусь за 2024 год"))


def test_financial_tokens_and_json():
    assert tokenize("Кредитные риски") == tokenize("кредитный риск")
    assert "2025" in tokenize("за 2025 год")
    assert parse_json('```json\n{"action": "answer"}\n```') == {"action": "answer"}
    with pytest.raises(ValueError):
        parse_json("нет JSON")


@pytest.mark.parametrize("header, expected", [("45", 45), ("-1", 0), ("", 0), ("invalid", 0)])
def test_server_retry_interval(header, expected):
    response = type("Response", (), {"headers": {"Retry-After": header}})()
    assert retry_delay(response) == expected


class FakeRetriever:
    documents = [{"doc_id": "a", "organization": "Банк", "pages": 3}]

    def __init__(self):
        self.searches = []

    def search(self, question, top_k=12, **kwargs):
        self.searches.append(question)
        page = 1 if len(self.searches) == 1 else 2
        return [{"doc_id": "a", "page": page, "organization": "Банк", "text": f"Факт со страницы {page}"}]

    def read_pages(self, requests):
        return []


class FakeLLM:
    def __init__(self, replies):
        self.replies = iter(replies)
        self.prompts = []

    def json(self, system, prompt):
        self.prompts.append(prompt)
        return next(self.replies)


def fake_rag(replies, mode="agent"):
    rag = object.__new__(RAG)
    rag.settings = Settings()
    rag.retriever = FakeRetriever()
    rag.llm = FakeLLM(replies)
    rag.mode = mode
    return rag


def test_agent_decides_to_search_again():
    rag = fake_rag([
        {"action": "search", "queries": [{"query": "недостающий показатель", "doc_ids": ["a"]}]},
        {"action": "answer", "answer": "42 млн руб.", "context": [{"doc_id": "a", "pages": [2, 99]}]},
    ])
    prediction = rag.rag("Каков показатель?")
    assert len(rag.retriever.searches) == 2
    assert prediction == {"answer": "42 млн руб.", "context": [{"doc_id": "a", "pages": [2]}]}
    assert all("gold_answer" not in prompt and "gold_context" not in prompt for prompt in rag.llm.prompts)


def test_agent_stops_when_evidence_is_enough():
    rag = fake_rag([{"action": "answer", "answer": "42", "context": [{"doc_id": "a", "pages": [1]}]}])
    assert rag.rag("Показатель?")["answer"] == "42"
    assert len(rag.retriever.searches) == 1


def test_comparison_is_checked_against_same_evidence():
    rag = fake_rag([
        {"action": "answer", "answer": "Больше у первого банка", "context": [{"doc_id": "a", "pages": [1]}]},
        {"action": "answer", "answer": "Больше у второго банка: 42 > 24", "context": [{"doc_id": "a", "pages": [1]}]},
    ])
    result = rag.rag("У какого банка показатель больше?")
    assert result["answer"] == "Больше у второго банка: 42 > 24"
    assert len(rag.llm.prompts) == 2
    assert "Факт со страницы 1" in rag.llm.prompts[1]
    assert len(rag.retriever.searches) == 1


def test_context_budget_and_duplicate_pages():
    first = {"doc_id": "a", "page": 1, "organization": "Банк", "text": "x" * 110000}
    second = {"doc_id": "a", "page": 2, "organization": "Банк", "text": "42"}
    rag = fake_rag([])
    _, visible = rag.render_context([first, second])
    assert visible == [second]
    assert merge_pages([second], [second], 3) == [second]
    third = {**second, "page": 3}
    assert merge_pages([first, second], [third], 2) == [third, first]


def test_vector_mode_has_no_search_rounds():
    rag = fake_rag([{"action": "search", "queries": []}], mode="vector")
    with pytest.raises(ValueError):
        rag.rag("Вопрос")
    assert len(rag.retriever.searches) == 1
