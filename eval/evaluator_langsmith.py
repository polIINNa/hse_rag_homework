"""Из корня репозитория: python -m eval.evaluator_langsmith data/test.jsonl --dataset hse-rag-test --output test_results.xlsx

Один прогон RAG по вопросам даёт сразу:
- эксперимент LangSmith на датасете DATASET (датасет создаётся из jsonl, если его нет): трасса каждого
  ответа (поиск, решения агента, вызовы LLM с расходом токенов) и метрики context_recall,
  context_precision, answer_correctness, time;
- Excel-отчёт того же формата, что у eval/evaluator_excel.py.
В конце датасет с экспериментами открывается по публичной ссылке (печатается в консоль).
Нужен LANGSMITH_API_KEY в .env или окружении.
"""

import argparse
from pathlib import Path

from eval.evaluator_excel import evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset_path", help="Вопросы в формате data/test.jsonl")
    parser.add_argument("--dataset", default="hse-rag-test", help="Имя датасета в LangSmith")
    parser.add_argument("--output", type=Path, help="Путь для сохранения Excel-отчёта")
    args = parser.parse_args()
    print(evaluate(args.dataset_path, args.output, langsmith_dataset=args.dataset))


if __name__ == "__main__":
    main()
