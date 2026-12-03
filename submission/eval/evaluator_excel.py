import argparse
import hashlib
import json
import platform
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter, sleep

import requests
from langsmith import tracing_context
from openpyxl import load_workbook

from eval.eval_functions import score_answer, score_context
from eval.report import METRICS, save_report, update_readme
from eval.tracing import Experiment
from rag.config import ROOT, Settings
from rag.pipeline import RAG
from rag.prepare import file_hash, read_jsonl
from rag.rate_limit import retry_delay, wait_for_api


def read_items(dataset_path):
    dataset_path = Path(dataset_path)
    if dataset_path.suffix.lower() == ".jsonl":
        yield from read_jsonl(dataset_path)
        return
    book = load_workbook(dataset_path, read_only=True, data_only=True)
    try:
        rows = book.worksheets[0].values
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
        book.close()


def judge(gold_answer, answer):
    for attempt in range(6):
        pause = min(60, 5 * 2 ** attempt)
        try:
            wait_for_api(Settings().api_min_interval_s)
            return score_answer(gold_answer, answer)
        except requests.HTTPError as error:
            code = error.response.status_code
            if code != 429 and code < 500:
                raise RuntimeError(f"LLM-судья: HTTP {code}. Проверьте доступ.") from None
            pause = max(pause, retry_delay(error.response))
        except (requests.Timeout, requests.ConnectionError, ValueError, KeyError):
            pass
        if attempt < 5:
            sleep(pause)
    raise RuntimeError("LLM-судья не ответил после шести попыток. Прогресс сохранён; продолжите с --resume.")


def run_signature(dataset_path, items, mode, use_langsmith):
    code_files = sorted((ROOT / "rag").glob("*.py")) + sorted((ROOT / "eval").glob("*.py"))
    return {
        "dataset_sha256": file_hash(dataset_path),
        "question_ids": [item["question_id"] for item in items],
        "settings": Settings().to_dict(), "mode": mode, "langsmith": use_langsmith,
        "index_sha256": file_hash(ROOT / "index/manifest.json"),
        "code_sha256": hashlib.sha256("".join(file_hash(path) for path in code_files).encode()).hexdigest(),
        "requirements_sha256": file_hash(ROOT / "requirements.txt"),
        "requirements_lock_sha256": file_hash(ROOT / "requirements-lock.txt"),
    }


def append_checkpoint(path, record):
    with Path(path).open("a", encoding="utf-8") as target:
        target.write(json.dumps(record, ensure_ascii=False) + "\n")
        target.flush()


def evaluate(dataset_path, output_path=None, limit=None, mode="agent", resume=False, use_langsmith=False, write_readme=False):
    dataset_path = Path(dataset_path)
    output_path = Path(output_path) if output_path else ROOT / "results" / f"{dataset_path.stem}_results.xlsx"
    if output_path.resolve() == dataset_path.resolve():
        raise ValueError("Для отчёта нужен отдельный файл.")
    all_items = list(read_items(dataset_path))
    if limit is not None and limit < 1:
        raise ValueError("limit должен быть положительным.")
    items = all_items if limit is None else all_items[:limit]
    if not items or len({item["question_id"] for item in items}) != len(items):
        raise ValueError("Датасет пуст или question_id повторяются.")
    if write_readme and (dataset_path.resolve() != (ROOT / "data/test.jsonl").resolve() or len(items) != 141):
        raise ValueError("README обновляется только после полного test из 141 вопроса.")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = output_path.with_suffix(".checkpoint.jsonl")
    meta_path = output_path.with_suffix(".checkpoint.meta.json")
    signature = run_signature(dataset_path, items, mode, use_langsmith)
    previous = {}
    meta = {"signature": signature}
    if resume:
        if not checkpoint.exists() or not meta_path.exists():
            raise ValueError("Нет сохранённого прогона для --resume.")
        meta = json.loads(meta_path.read_text())
        if meta["signature"] != signature:
            raise ValueError("Код, индекс, датасет или настройки изменились. Начните новый прогон без --resume.")
        previous = {row["question_id"]: row for row in read_jsonl(checkpoint)}
    else:
        if checkpoint.exists():
            checkpoint.replace(checkpoint.with_suffix(".previous.jsonl"))
        checkpoint.touch()
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    system = RAG(mode=mode)
    experiment = None
    metadata = {"dataset": dataset_path.name, "mode": mode, "model": system.settings.llm_model, "embedding_model": system.settings.embedding_model, "python": platform.python_version(), "device": str(system.retriever.model.device)}
    if use_langsmith:
        name = f"hse-{dataset_path.stem}-{signature['dataset_sha256'][:10]}"
        experiment = Experiment(items, name, metadata, meta.get("experiment"))
        meta["experiment"] = experiment.state
        metadata["experiment_url"] = experiment.state["experiment_url"]
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    results = []
    for number, item in enumerate(items, 1):
        record = previous.get(item["question_id"])
        if record is None:
            with tracing_context(enabled=bool(experiment)):
                with experiment.question(item) if experiment else nullcontext() as run:
                    start = perf_counter()
                    prediction = system.rag(item["question"])
                    elapsed = perf_counter() - start
                    if run:
                        run.end(outputs={**prediction, "time": elapsed})
            record = {**item, "context": prediction["context"], "answer": prediction["answer"], "time": elapsed, "run_id": str(run.id) if run else None}
            append_checkpoint(checkpoint, record)
        if "answer_correctness" not in record:
            context = score_context(item["gold_context"], record["context"])
            answer = judge(item["gold_answer"], record["answer"])
            record.update(context, **answer)
            append_checkpoint(checkpoint, record)
        if experiment and not record.get("feedback_uploaded"):
            experiment.feedback(record["run_id"], {key: record[key] for key in METRICS}, record["reason"])
            record["feedback_uploaded"] = True
            append_checkpoint(checkpoint, record)
        results.append(record)
        print(f"{number}/{len(items)}  {item['question_id']}  recall={record['context_recall']:.2f}  precision={record['context_precision']:.2f}  answer={record['answer_correctness']}  {record['time']:.1f}s", flush=True)
    averages = save_report(results, output_path, metadata)
    if experiment:
        experiment.finish(averages)
    summary = {"questions": len(items), "metrics": averages, "metadata": metadata, "signature": signature}
    output_path.with_suffix(".summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    if write_readme:
        update_readme(ROOT / "README.md", averages, len(items), metadata.get("experiment_url"))
    print(json.dumps(averages, ensure_ascii=False, indent=2), flush=True)
    return output_path


def main(force_langsmith=False):
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset_path")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--mode", choices=["agent", "vector"], default="agent")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--langsmith", action="store_true")
    parser.add_argument("--update-readme", action="store_true")
    args = parser.parse_args()
    print(evaluate(args.dataset_path, args.output, args.limit, args.mode, args.resume, args.langsmith or force_langsmith, args.update_readme))


if __name__ == "__main__":
    main()
