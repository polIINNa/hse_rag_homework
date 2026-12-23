"""Из корня репозитория: python -m eval.evaluator_excel data/test.jsonl --output test_results.xlsx"""

import argparse
import json
import os
from pathlib import Path
from statistics import mean
from tempfile import NamedTemporaryFile
from time import perf_counter

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill

from eval.eval_functions import score_answer, score_context
from eval.rag_example import RAG
from financial_rag.agent import retry_request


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


METRICS = ("context_recall", "context_precision", "answer_correctness", "time")


def predict(system, question):
    start = perf_counter()
    prediction = system.rag(question)
    return {**prediction, "time": perf_counter() - start}


def grade(item, prediction, limiter):
    return {
        **score_context(item["gold_context"], prediction["context"]),
        **retry_request(lambda: score_answer(item["gold_answer"], prediction["answer"]), limiter),
        "time": prediction["time"],
    }


def result_row(item, prediction, scores):
    return {
        "question_id": item["question_id"],
        "question": item["question"],
        "gold_context": json.dumps(item["gold_context"], ensure_ascii=False),
        "gold_answer": item["gold_answer"],
        "context": json.dumps(prediction["context"], ensure_ascii=False),
        "answer": prediction["answer"],
        **{key: scores[key] for key in METRICS},
    }


def checkpoint_identity(dataset_path):
    from financial_rag.corpus import INDEX_DIR, file_hash

    source_files = [
        dataset_path, INDEX_DIR / "pages.npz", Path("financial_rag/agent.py"),
        Path("financial_rag/retrieval.py"), Path("eval/eval_functions.py"),
    ]
    return [file_hash(path) for path in source_files]


def evaluate(dataset_path, output_path=None, checkpoint=None):
    dataset_path = Path(dataset_path)
    if output_path is None:
        output_path = dataset_path.with_name(dataset_path.stem + "_results.xlsx")
    output_path = Path(output_path)
    paths = [dataset_path.resolve(), output_path.resolve()]
    if checkpoint is not None:
        paths.append(checkpoint.resolve())
    if len(set(paths)) != len(paths):
        raise ValueError("Выберите отдельные пути для датасета, отчёта и checkpoint.")

    items = list(read_items(dataset_path))
    results = []
    if checkpoint is not None:
        identity = checkpoint_identity(dataset_path)
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        if checkpoint.exists():
            with checkpoint.open(encoding="utf-8") as saved:
                if json.loads(saved.readline()) != identity:
                    raise ValueError("Checkpoint создан для другого датасета, индекса или кода.")
                results = [json.loads(line) for line in saved if line.strip()]
            expected = [item["question_id"] for item in items[:len(results)]]
            if [row["question_id"] for row in results] != expected:
                raise ValueError("Порядок вопросов в checkpoint повреждён.")
        else:
            checkpoint.write_text(json.dumps(identity) + "\n", encoding="utf-8")

    if len(results) < len(items):
        system = RAG()
        for item in items[len(results):]:
            prediction = predict(system, item["question"])
            scores = grade(item, prediction, system.limiter)
            row = result_row(item, prediction, scores)
            if checkpoint is not None:
                with checkpoint.open("a", encoding="utf-8") as saved:
                    saved.write(json.dumps(row, ensure_ascii=False) + "\n")
            results.append(row)
            print(f"{len(results)}/{len(items)} {item['question_id']}", flush=True)
    write_report(results, output_path)
    return output_path


def write_report(results, output_path):
    if not results:
        raise ValueError("В датасете нет вопросов.")

    report = Workbook()
    summary = report.active
    summary.title = "Итоги"
    summary.append(METRICS)
    summary.append([mean(row[key] for row in results) for key in METRICS])
    details = report.create_sheet("По вопросам")
    columns = list(results[0])
    details.append(columns)
    for row in results:
        details.append([row[key] for key in columns])
        for cell in details[details.max_row]:
            if isinstance(cell.value, str):
                cell.data_type = "s"  # Сохранить как текст, даже если ответ начинается с "=".

    for sheet in (summary, details):
        sheet.freeze_panes = "A2"
        for cell in sheet[1]:
            cell.fill = PatternFill("solid", fgColor="20344A")
            cell.font = Font(bold=True, color="FFFFFF")
    for cell in summary[2]:
        cell.number_format = "0.0000"
        summary.column_dimensions[cell.column_letter].width = 23

    details.auto_filter.ref = details.dimensions
    for letter, width in zip("ABCDEFGHIJ", (23, 62, 34, 55, 34, 55, 20, 20, 22, 14)):
        details.column_dimensions[letter].width = width
    for row in details.iter_rows(min_row=2):
        for cell in row[1:6]:
            cell.alignment = Alignment(vertical="top", wrap_text=True)
        for cell in (row[6], row[7], row[9]):
            cell.number_format = "0.0000"

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output_path.parent, suffix=".xlsx", delete=False) as target:
        temporary = Path(target.name)
    try:
        report.save(temporary)
        os.replace(temporary, output_path)
    finally:
        temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_path")
    parser.add_argument("--output", type=Path, help="Путь для сохранения Excel-отчёта")
    parser.add_argument("--checkpoint", type=Path, help="Путь для возобновления оценки")
    args = parser.parse_args()
    print(evaluate(args.dataset_path, args.output, args.checkpoint))
