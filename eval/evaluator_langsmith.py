"""Оценка в LangSmith с Excel из того же эксперимента."""

import argparse
import os
from pathlib import Path

from dotenv import load_dotenv
from langsmith import Client, tracing_context

from eval.evaluator_excel import METRICS, grade, predict, read_items, result_row, write_report
from eval.rag_example import RAG


def upload_or_validate(client, name, items):
    if not client.has_dataset(dataset_name=name):
        dataset = client.create_dataset(name, description="Вопросы по финансовой отчётности.")
        client.create_examples(dataset_id=dataset.id, examples=[
            {
                "inputs": {key: item[key] for key in ("question_id", "question")},
                "outputs": {key: item[key] for key in ("gold_context", "gold_answer")},
            }
            for item in items
        ])
        return

    previous = list(client.list_examples(dataset_name=name))
    expected = {item["question_id"]: {key: item[key] for key in (
        "question", "gold_context", "gold_answer",
    )} for item in items}
    observed = {
        example.inputs["question_id"]: {"question": example.inputs["question"], **example.outputs}
        for example in previous
    }
    if observed != expected or len(previous) != len(expected):
        raise ValueError("Датасет LangSmith отличается от локального. Укажите новое имя.")


def evaluate(dataset_name, dataset_path, output_path, share=False):
    load_dotenv()
    if not os.getenv("LANGSMITH_API_KEY"):
        raise ValueError("Укажите LANGSMITH_API_KEY в .env.")
    if dataset_path.resolve() == output_path.resolve():
        raise ValueError("Выберите для отчёта отдельный файл.")
    items = list(read_items(dataset_path))
    if not items:
        raise ValueError("В датасете нет вопросов.")
    system = RAG()
    client = Client()
    upload_or_validate(client, dataset_name, items)

    def answer_question(inputs):
        return predict(system, inputs["question"])

    def metrics(inputs, outputs, reference_outputs):
        scores = grade({**inputs, **reference_outputs}, outputs, system.limiter)
        return {"results": [
            {"key": key, "score": scores[key], **(
                {"comment": scores["reason"]} if key == "answer_correctness" else {}
            )}
            for key in METRICS
        ]}

    with tracing_context(enabled=True, client=client):
        experiment = client.evaluate(
            answer_question, data=dataset_name, evaluators=[metrics],
            experiment_prefix="financial-rag", max_concurrency=0,
        )
        rows = {}
        for entry in experiment:
            example = entry["example"]
            item = {**example.inputs, **example.outputs}
            if entry["run"].error:
                raise RuntimeError(f"Ошибка RAG для {item['question_id']}: {entry['run'].error}")
            scores = {metric.key: metric.score for metric in entry["evaluation_results"]["results"]}
            if any(scores.get(key) is None for key in METRICS):
                raise RuntimeError(f"Не получены все метрики для {item['question_id']}")
            row = result_row(item, entry["run"].outputs, scores)
            rows[row["question_id"]] = row

    write_report([rows[item["question_id"]] for item in items], output_path)
    if share:
        print(client.share_dataset(dataset_name=dataset_name)["url"])
    return output_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_name")
    parser.add_argument("--dataset-path", type=Path, default=Path("data/test.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("test_results.xlsx"))
    parser.add_argument("--share", action="store_true", help="Опубликовать ссылку на эксперимент")
    args = parser.parse_args()
    print(evaluate(args.dataset_name, args.dataset_path, args.output, args.share))
