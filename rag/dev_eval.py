"""Параллельный прогон RAG на train для отладки (не замена eval/evaluator_excel.py).

Из корня репозитория:
    python -m rag.dev_eval data/train.jsonl --limit 40 --workers 2 --system agent --output outputs/train_dev.jsonl

Печатает средние context_recall, context_precision, answer_correctness, time, долю вопросов
с дополнительным поиском агента и расход токенов; построчные результаты пишутся в JSONL по мере
готовности. Ошибка на одном вопросе (лимит, сбой судьи) не теряет остальные: такая строка
получает поле error. time здесь включает ожидание лимита LLM (вопросы идут параллельно).
"""

import argparse
import json
import random
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean
from time import perf_counter

from eval.eval_functions import score_answer, score_context
from rag.agent import AgenticRAG
from rag.llm import TOKENS, paced
from rag.pipeline import RAG


def run_items(system, items, workers, judge, output):
    """Прогнать вопросы; judge(gold, answer) -> {answer_correctness, reason} или None (без судьи)."""
    output.parent.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()

    def run(item):
        row = {"question_id": item["question_id"], "question": item["question"],
               "gold_context": item["gold_context"], "gold_answer": item["gold_answer"]}
        try:
            start = perf_counter()
            prediction = system.rag(item["question"])
            row.update(context=prediction["context"], answer=prediction["answer"],
                       queries=prediction.get("queries", []), time=perf_counter() - start,
                       **score_context(item["gold_context"], prediction["context"]))
            if judge:
                judged = judge(item["gold_answer"], prediction["answer"])
                row.update(answer_correctness=judged["answer_correctness"], judge_reason=judged["reason"])
        except Exception as error:  # noqa: BLE001 — отладочный прогон не должен терять готовые строки
            row["error"] = repr(error)
        with lock, output.open("a", encoding="utf-8") as out:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
        return row

    output.write_text("", encoding="utf-8")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(run, items))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset_path")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--system", choices=["agent", "base"], default="agent", help="Агентный RAG или базовый")
    parser.add_argument("--no-judge", action="store_true", help="Не вызывать LLM-судью")
    parser.add_argument("--output", type=Path, default=Path("outputs/dev_eval.jsonl"))
    args = parser.parse_args()

    with open(args.dataset_path, encoding="utf-8") as source:
        items = [json.loads(line) for line in source if line.strip()]
    if args.limit:
        random.Random(args.seed).shuffle(items)
        items = items[: args.limit]

    system = AgenticRAG() if args.system == "agent" else RAG()
    judge = None if args.no_judge else (lambda gold, answer: paced(score_answer, gold, answer))
    rows = run_items(system, items, args.workers, judge, args.output)

    ok = [row for row in rows if "error" not in row]
    metrics = ["context_recall", "context_precision", "time"] + ([] if args.no_judge else ["answer_correctness"])
    print({key: round(mean(row[key] for row in ok), 4) for key in metrics} if ok else {}, f"n={len(ok)}",
          f"ошибок: {len(rows) - len(ok)}")
    searched = sum(1 for row in ok if row["queries"])
    print(f"Доп. поиск у {searched}/{len(ok)} вопросов; токены RAG (без судьи): {TOKENS}, "
          f"~{TOKENS['input'] / max(1, len(rows)):.0f} входных токенов на вопрос")


if __name__ == "__main__":
    main()
