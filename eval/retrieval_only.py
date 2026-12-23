"""Оценка кандидатов первого поиска без LLM и без ключа API."""

import argparse
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

from eval.eval_functions import score_context
from eval.evaluator_excel import read_items
from financial_rag.agent import context_for
from financial_rag.retrieval import INITIAL_LIMIT, Retrieval


def evaluate(dataset_path, limit):
    retrieval = Retrieval()
    scores = []
    durations = []
    for item in read_items(dataset_path):
        start = perf_counter()
        context = context_for(retrieval.search([item["question"]], item["question"], limit=limit))
        durations.append(perf_counter() - start)
        scores.append(score_context(item["gold_context"], context))
    if not scores:
        raise ValueError("В датасете нет вопросов.")
    return {
        "questions": len(scores),
        "k": limit,
        "candidate_recall": mean(score["context_recall"] for score in scores),
        "candidate_precision": mean(score["context_precision"] for score in scores),
        "retrieval_seconds": mean(durations),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_path", type=Path)
    parser.add_argument("-k", type=int, default=INITIAL_LIMIT)
    args = parser.parse_args()
    if args.k < 1:
        parser.error("k должно быть положительным")
    print(json.dumps(evaluate(args.dataset_path, args.k), indent=2))
