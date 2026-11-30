"""Из корня репозитория: python -m eval.evaluator_excel data/test.jsonl --output test_results.xlsx [--langsmith hse-rag-test]"""

import argparse
import json
from contextlib import nullcontext
from pathlib import Path
from statistics import mean
from time import perf_counter

from openpyxl import Workbook, load_workbook

from eval.eval_functions import score_answer, score_context
from eval.rag_example import RAG
from rag.llm import PACER, paced
from rag.tracing import ExperimentLogger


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


def load_checkpoint(checkpoint):
    """Готовые строки {question_id: row} и ответы RAG без оценки {question_id: (prediction, time, run_id)}."""
    done, pending = {}, {}
    if not checkpoint.exists():
        return done, pending
    with checkpoint.open(encoding="utf-8") as source:
        for line in source:
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue  # недописанная строка при аварийной остановке
            if record.get("kind") == "prediction":
                pending[record["question_id"]] = (record["prediction"], record["time"], record.get("run_id"))
            else:
                row = record["row"] if record.get("kind") == "result" else record
                done[row["question_id"]] = row
    for question_id in done:
        pending.pop(question_id, None)
    return done, pending


def judge(gold_answer, answer, attempts=3):
    """LLM-судья (модель и промпт не меняются) с повтором, если он вернул не тот формат."""
    for attempt in range(attempts):
        try:
            return paced(score_answer, gold_answer, answer)
        except (ValueError, KeyError) as error:  # JSONDecodeError — подкласс ValueError
            if attempt == attempts - 1:
                raise
            print(f"Внимание: судья вернул некорректный ответ ({error!r}), повторяю", flush=True)


def evaluate(dataset_path, output_path=None, langsmith_dataset=None):
    """Прогнать RAG по датасету и записать Excel. С langsmith_dataset тот же прогон пишет эксперимент
    LangSmith: трасса каждого ответа RAG и 4 метрики (см. rag/tracing.py)."""
    dataset_path = Path(dataset_path)
    if output_path is None:
        output_path = dataset_path.with_name(dataset_path.stem + "_results.xlsx")
    if Path(output_path).resolve() == dataset_path.resolve():
        raise ValueError("Выберите для отчёта отдельный файл.")

    # Чекпоинт <output>.partial.jsonl: сначала пишется ответ RAG (prediction), затем строка с оценкой (result).
    # Если прогон прервался (дневной лимит токенов, сбой судьи или сети), повторный запуск продолжит с того же
    # места и не будет заново тратить токены на уже полученные ответы RAG.
    checkpoint = Path(output_path).with_suffix(".partial.jsonl")
    done, pending = load_checkpoint(checkpoint)
    if done or pending:
        print(f"Продолжаю прерванный прогон: оценено {len(done)}, ждут оценки {len(pending)}", flush=True)

    items = list(read_items(dataset_path))
    experiment = None
    if langsmith_dataset:
        experiment = ExperimentLogger(langsmith_dataset, items, Path(output_path).with_suffix(".experiment.json"),
                                      resume=bool(done or pending))

    system = RAG()
    results = []
    with checkpoint.open("a", encoding="utf-8") as saved:
        def save(record):
            saved.write(json.dumps(record, ensure_ascii=False) + "\n")
            saved.flush()

        for item in items:
            question_id = item["question_id"]
            if question_id in done:
                results.append(done[question_id])
                continue
            if question_id in pending:
                prediction, elapsed, run_id = pending[question_id]
            else:
                PACER.ready()  # ожидание лимита LLM API (10 запросов/мин) не входит в time
                with experiment.trace(item) if experiment else nullcontext() as run:
                    start = perf_counter()
                    prediction = system.rag(item["question"])
                    elapsed = perf_counter() - start
                    if experiment:
                        experiment.end(run, prediction)
                run_id = str(run.id) if experiment else None
                save({"kind": "prediction", "question_id": question_id, "prediction": prediction,
                      "time": elapsed, "run_id": run_id})
            context_scores = score_context(item["gold_context"], prediction["context"])
            answer_score = judge(item["gold_answer"], prediction["answer"])
            row = {
                "question_id": question_id,
                "question": item["question"],
                "gold_context": json.dumps(item["gold_context"], ensure_ascii=False),
                "gold_answer": item["gold_answer"],
                "context": json.dumps(prediction["context"], ensure_ascii=False),
                "answer": prediction["answer"],
                **context_scores,
                "answer_correctness": answer_score["answer_correctness"],
                "time": elapsed,
            }
            results.append(row)
            save({"kind": "result", "row": row})
            if experiment and run_id:
                try:
                    experiment.feedback(run_id, {
                        **context_scores, "answer_correctness": answer_score["answer_correctness"], "time": elapsed,
                    }, comment=answer_score["reason"])
                except Exception as error:  # LangSmith недоступен — строка уже сохранена, прогон продолжается
                    print(f"Внимание: не удалось записать метрики в LangSmith для {question_id}: {error!r}", flush=True)
            print(f"[{len(results)}] {question_id} recall={context_scores['context_recall']:.2f} "
                  f"precision={context_scores['context_precision']:.2f} "
                  f"correct={answer_score['answer_correctness']} time={elapsed:.1f}s", flush=True)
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

    report.save(output_path)
    if experiment:
        try:
            url = experiment.finish()
        except Exception as error:  # чекпоинт остаётся: повторный запуск только допишет эксперимент и ссылку
            print(f"Внимание: эксперимент LangSmith не завершён ({error!r}). Excel сохранён; "
                  f"запустите ту же команду ещё раз, чтобы получить ссылку.", flush=True)
            return output_path
        print(f"LangSmith: эксперимент {getattr(experiment, 'name', '')}, публичная ссылка: {url}", flush=True)
    checkpoint.unlink()
    return output_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_path")
    parser.add_argument("--output", type=Path, help="Путь для сохранения Excel-отчёта")
    parser.add_argument("--langsmith", metavar="DATASET", help="Также записать эксперимент в LangSmith на этом датасете")
    args = parser.parse_args()
    print(evaluate(args.dataset_path, args.output, langsmith_dataset=args.langsmith))
