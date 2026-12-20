import argparse
import json
import time
from pathlib import Path
from statistics import mean
from time import perf_counter

import requests
from openpyxl import Workbook

from eval.eval_functions import score_answer, score_context
from eval.rag_example import RAG


# Паузы для снижения нагрузки на API
QUESTION_DELAY = 15
JUDGE_DELAY = 5


def retry_request(func, *args):
    for attempt in range(8):
        try:
            return func(*args)

        except requests.HTTPError as error:
            status = error.response.status_code

            if status not in (429, 500, 502, 503, 504):
                raise

            if attempt == 7:
                raise

            delay = min(15 * 2 ** attempt, 120)

            retry_after = error.response.headers.get(
                "Retry-After"
            )

            if retry_after and retry_after.isdigit():
                delay = max(delay, int(retry_after))

            print(
                f"Ошибка API {status}. "
                f"Ожидание {delay} секунд..."
            )

            time.sleep(delay)

        except (requests.Timeout, requests.ConnectionError):
            if attempt == 7:
                raise

            print(
                "Ошибка соединения. "
                "Повтор через 15 секунд."
            )

            time.sleep(15)


def save_excel(results, output_path):
    report = Workbook()

    summary = report.active
    summary.title = "Итоги"

    metrics = (
        "context_recall",
        "context_precision",
        "answer_correctness",
        "time",
    )

    summary.append(metrics)

    summary.append([
        mean(row[metric] for row in results)
        for metric in metrics
    ])

    details = report.create_sheet("По вопросам")

    columns = list(results[0])

    details.append(columns)

    for row in results:
        details.append([
            row[key] for key in columns
        ])

        for cell in details[details.max_row]:
            if isinstance(cell.value, str):
                cell.data_type = "s"

    temp_path = output_path.with_suffix(".tmp.xlsx")

    report.save(temp_path)
    temp_path.replace(output_path)


def evaluate(dataset_path, output_path):
    dataset_path = Path(dataset_path)
    output_path = Path(output_path)

    with dataset_path.open(encoding="utf-8") as f:
        items = [
            json.loads(line)
            for line in f
            if line.strip()
        ]

    if not items:
        raise ValueError("Датасет пуст.")

    system = RAG()
    results = []

    for i, item in enumerate(items, start=1):
        print(f"\nВопрос {i}/{len(items)}")

        # Измеряем время работы RAG
        start = perf_counter()

        prediction = retry_request(
            system.rag,
            item["question"]
        )

        elapsed = perf_counter() - start

        # Оценка качества найденных страниц
        context_scores = score_context(
            item["gold_context"],
            prediction["context"]
        )

        # Пауза перед обращением к LLM-судье
        time.sleep(JUDGE_DELAY)

        # Оценка правильности ответа
        answer_score = retry_request(
            score_answer,
            item["gold_answer"],
            prediction["answer"]
        )

        row = {
            "question_id": item["question_id"],
            "question": item["question"],
            "gold_context": json.dumps(
                item["gold_context"],
                ensure_ascii=False
            ),
            "gold_answer": item["gold_answer"],
            "context": json.dumps(
                prediction["context"],
                ensure_ascii=False
            ),
            "answer": prediction["answer"],
            "context_recall": context_scores[
                "context_recall"
            ],
            "context_precision": context_scores[
                "context_precision"
            ],
            "answer_correctness": answer_score[
                "answer_correctness"
            ],
            "time": elapsed,
        }

        results.append(row)

        # Сохранение после каждого вопроса
        save_excel(results, output_path)

        print(
            f"Recall: {row['context_recall']:.3f} | "
            f"Precision: {row['context_precision']:.3f} | "
            f"Correctness: {row['answer_correctness']} | "
            f"Time: {elapsed:.2f} сек."
        )

        # Пауза между вопросами
        if i < len(items):
            time.sleep(QUESTION_DELAY)

    print("\n" + "=" * 50)
    print("ИТОГОВЫЕ РЕЗУЛЬТАТЫ")
    print("=" * 50)

    for metric in (
        "context_recall",
        "context_precision",
        "answer_correctness",
        "time"
    ):
        value = mean(
            row[metric] for row in results
        )

        print(f"{metric}: {value:.4f}")

    print("Сохранено:", output_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("dataset_path")

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("test_results.xlsx")
    )

    args = parser.parse_args()

    evaluate(args.dataset_path, args.output)