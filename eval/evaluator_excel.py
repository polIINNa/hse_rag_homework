"""Из корня репозитория: python -m eval.evaluator_excel data/test.jsonl --output test_results.xlsx"""

import argparse
import hashlib
import os
import time

import requests
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

from openpyxl import Workbook, load_workbook

from eval.eval_functions import score_answer, score_context
from eval.rag_example import RAG
from rag.api import llm_slot
from rag.corpus import ROOT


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


def judge(gold, answer):
    for attempt in range(7):
        llm_slot()
        try:
            return score_answer(gold, answer)
        except requests.HTTPError as exc:
            response = exc.response
            if response.status_code not in (408, 429, 500, 502, 503, 504) or attempt == 6:
                raise
            if any(x in response.text.lower() for x in ("daily", "суточ", "дневн", "quota exhausted")):
                raise
            time.sleep(max(float(response.headers.get("Retry-After") or 0), min(2**attempt, 30)))
        except (requests.Timeout, requests.ConnectionError, json.JSONDecodeError):
            if attempt == 6:
                raise
            time.sleep(min(2**attempt, 30))


def evaluate(dataset_path, output_path=None, checkpoint=None):
    dataset_path = Path(dataset_path)
    items = list(read_items(dataset_path))
    system = RAG()
    results = []
    if checkpoint:
        checkpoint = Path(checkpoint)
        digest = hashlib.sha256(dataset_path.read_bytes())
        sources = sorted((ROOT/"rag").glob("*.py")) + sorted((ROOT/"eval").glob("*.py"))
        for path in sources + sorted((ROOT/"index/vectors").glob("*.npz")):
            digest.update(path.read_bytes())
        run_id = digest.hexdigest()
        if checkpoint.exists():
            saved = json.loads(checkpoint.read_text())
            if saved["run_id"] != run_id:
                raise ValueError("Для нового набора или версии решения укажите другой checkpoint.")
            results = saved["results"]
            if [r["question_id"] for r in results] != [i["question_id"] for i in items[:len(results)]]:
                raise ValueError("Нарушен порядок вопросов в checkpoint.")
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
    for item in items[len(results):]:
        llm_slot(reserve=3, record=False)
        start = perf_counter()
        prediction = system.rag(item["question"])
        elapsed = perf_counter() - start
        context_scores = score_context(item["gold_context"], prediction["context"])
        answer_score = judge(item["gold_answer"], prediction["answer"])
        results.append({
            "question_id": item["question_id"],
            "question": item["question"],
            "gold_context": json.dumps(item["gold_context"], ensure_ascii=False),
            "gold_answer": item["gold_answer"],
            "context": json.dumps(prediction["context"], ensure_ascii=False),
            "answer": prediction["answer"],
            **context_scores,
            "answer_correctness": answer_score["answer_correctness"],
            "time": elapsed,
        })
        if checkpoint:
            tmp = checkpoint.with_suffix(checkpoint.suffix+".tmp")
            tmp.write_text(json.dumps({"run_id":run_id, "results":results}, ensure_ascii=False))
            os.replace(tmp, checkpoint)
        print(f"{len(results)}/{len(items)} {item['question_id']} {elapsed:.2f} с", flush=True)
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
    parser.add_argument("--checkpoint", type=Path, help="Локальное сохранение завершённых вопросов для продолжения прерванного прогона")
    args = parser.parse_args()
    print(evaluate(args.dataset_path, args.output, args.checkpoint))
