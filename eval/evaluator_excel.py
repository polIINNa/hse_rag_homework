"""Из корня репозитория: python -m eval.evaluator_excel data/test.jsonl --output test_results.xlsx"""

import argparse
import json
from pathlib import Path
from statistics import mean
from time import perf_counter, sleep

import requests

from openpyxl import Workbook, load_workbook

from eval.eval_functions import score_answer, score_context
from eval.rag_example import RAG


def read_items(dataset_path):
    if dataset_path.suffix.lower() == ".jsonl":
        with dataset_path.open(encoding="utf-8") as source:
            for line in source:
                if line.strip():
                    yield json.loads(line)
        return

    source = load_workbook(dataset_path, read_only=True, data_only=True)
    try:
        rows = source.worksheets[0].values
        headers = next(rows, ())
        required = {"question_id", "question", "gold_context", "gold_answer"}
        if not required.issubset(headers):
            raise ValueError(f"В первом листе не хватает колонок: {required.difference(headers)}")
        for values in rows:
            if all(value is None for value in values):
                continue
            item = dict(zip(headers, values))
            item["gold_context"] = json.loads(item["gold_context"])
            yield item
    finally:
        source.close()


def retry(action):
    for attempt in range(5):
        try:
            return action()
        except (requests.RequestException, ValueError, KeyError) as error:
            status = getattr(getattr(error, "response", None), "status_code", None)
            if status in {400, 401, 403, 404} or attempt == 4:
                raise
            print(f"Повтор после {type(error).__name__} ({status})", flush=True)
            sleep(62 if status == 429 else 2 ** (attempt + 1))


def evaluate(dataset_path, output_path=None, resume=False):
    dataset_path = Path(dataset_path)
    system = RAG()
    results = []
    folder = Path("outputs")
    folder.mkdir(exist_ok=True)
    checkpoint = folder / (dataset_path.stem + "_progress.jsonl")
    previous = {}
    if resume and checkpoint.exists():
        for line in checkpoint.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)["result"]
            previous[row["question_id"]] = row
        # The previous process might have used up this minute's allowance.
        sleep(61)
    elif checkpoint.exists():
        checkpoint.write_text("", encoding="utf-8")

    def predict(question):
        system.window.wait(slots=2)
        start = perf_counter()
        prediction = system.rag(question)
        return prediction, perf_counter() - start

    def judge(reference, answer):
        system.window.take()
        return score_answer(reference, answer)

    for i, item in enumerate(read_items(dataset_path), 1):
        qid = item["question_id"]
        if qid in previous:
            if previous[qid]["question"] != item["question"]:
                raise ValueError(f"Данные изменились для {qid}. Начните новый запуск.")
            results.append(previous[qid])
            continue
        prediction, elapsed = retry(lambda: predict(item["question"]))
        context_scores = score_context(item["gold_context"], prediction["context"])
        answer_score = retry(lambda: judge(item["gold_answer"], prediction["answer"]))
        results.append({
            "question_id": qid,
            "question": item["question"],
            "gold_context": json.dumps(item["gold_context"], ensure_ascii=False),
            "gold_answer": item["gold_answer"],
            "context": json.dumps(prediction["context"], ensure_ascii=False),
            "answer": prediction["answer"],
            **context_scores,
            "answer_correctness": answer_score["answer_correctness"],
            "time": elapsed,
        })
        with checkpoint.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"result": results[-1], "reason": answer_score["reason"]},
                               ensure_ascii=False) + "\n")
        print(f"{i} {qid} {elapsed:.2f} с, всего токенов генератора "
              f"{system.input_tokens + system.output_tokens}", flush=True)
    if not results:
        raise ValueError("В датасете нет вопросов.")

    report = Workbook()
    summary = report.active
    summary.title = "Итоги"
    metrics = ("context_recall", "context_precision", "answer_correctness", "time")
    summary.append(metrics)
    summary.append([mean(row[key] for row in results) for key in metrics])
    details = report.create_sheet("По вопросам")
    columns = list(results[0])
    details.append(columns)
    for row in results:
        details.append([row[key] for key in columns])
        for cell in details[details.max_row]:
            if isinstance(cell.value, str):
                cell.data_type = "s"  # Сохранить как текст, даже если ответ начинается с "=".

    if output_path is None:
        output_path = dataset_path.with_name(dataset_path.stem + "_results.xlsx")
    if Path(output_path).resolve() == dataset_path.resolve():
        raise ValueError("Выберите для отчёта отдельный файл.")
    report.save(output_path)
    return output_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_path")
    parser.add_argument("--output", type=Path, help="Путь для сохранения Excel-отчёта")
    parser.add_argument("--resume", action="store_true", help="Продолжить прерванный прогон без изменения данных и кода")
    args = parser.parse_args()
    print(evaluate(args.dataset_path, args.output, args.resume))
