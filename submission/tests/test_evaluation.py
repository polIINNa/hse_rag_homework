import json
from contextlib import nullcontext

import pytest
from openpyxl import load_workbook

from eval import evaluator_excel as evaluator
from eval.report import COLUMNS, METRICS, save_report, update_readme
from rag.config import Settings


def sample_row():
    return {
        "question_id": "q1", "question": "Вопрос?",
        "gold_context": [{"doc_id": "d", "pages": [1, 2]}], "gold_answer": "42",
        "context": [{"doc_id": "d", "pages": [1]}], "answer": "=42",
        "context_recall": 0.5, "context_precision": 1.0, "answer_correctness": 1, "time": 2.25,
    }


def test_excel_contains_required_columns_and_literal_answers(tmp_path):
    path = tmp_path / "report.xlsx"
    row = sample_row()
    averages = save_report([row], path)
    book = load_workbook(path, data_only=False)
    details = book["По вопросам"]
    assert tuple(cell.value for cell in details[1]) == COLUMNS
    assert details["F2"].value == "=42"
    assert details["F2"].data_type == "s"
    assert details.max_row == 2
    assert averages == {key: row[key] for key in METRICS}
    assert book["Итоги"]["B6"].value == 1
    book.close()


def test_readme_update_keeps_other_sections(tmp_path):
    path = tmp_path / "README.md"
    path.write_text("before\n<!-- TEST_RESULTS_START -->old<!-- TEST_RESULTS_END -->\nafter")
    update_readme(path, {key: 0.5 for key in METRICS}, 141)
    text = path.read_text()
    assert text.startswith("before\n") and text.endswith("\nafter")
    assert "141" in text and "old" not in text


def test_eval_passes_only_question_and_resume_does_not_repeat(tmp_path, monkeypatch):
    row = sample_row()
    dataset = tmp_path / "train.jsonl"
    dataset.write_text(json.dumps({key: row[key] for key in ("question_id", "question", "gold_answer", "gold_context")}))
    calls = []

    class FakeRAG:
        settings = Settings()
        retriever = type("Retriever", (), {"model": type("Model", (), {"device": "cpu"})()})()

        def __init__(self, **kwargs):
            pass

        def rag(self, question):
            calls.append(question)
            return {"answer": "42", "context": row["context"]}

    monkeypatch.setattr(evaluator, "RAG", FakeRAG)
    monkeypatch.setattr(evaluator, "run_signature", lambda *args: {"version": 1})
    monkeypatch.setattr(evaluator, "judge", lambda *args: {"answer_correctness": 1, "reason": "Совпадает"})
    monkeypatch.setattr(evaluator, "tracing_context", lambda **kwargs: nullcontext())
    output = tmp_path / "out.xlsx"
    evaluator.evaluate(dataset, output)
    evaluator.evaluate(dataset, output, resume=True)
    assert calls == [row["question"]]
    summary = json.loads(output.with_suffix(".summary.json").read_text())
    assert summary["questions"] == 1
    assert summary["metrics"]["context_recall"] == 0.5
    monkeypatch.setattr(evaluator, "run_signature", lambda *args: {"version": 2})
    with pytest.raises(ValueError, match="изменились"):
        evaluator.evaluate(dataset, output, resume=True)


def test_partial_dataset_cannot_update_test_metrics(tmp_path):
    path = tmp_path / "train.jsonl"
    row = sample_row()
    path.write_text(json.dumps(row))
    with pytest.raises(ValueError, match="141"):
        evaluator.evaluate(path, tmp_path / "out.xlsx", write_readme=True)
