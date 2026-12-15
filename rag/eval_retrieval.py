import argparse
import json
from collections import Counter

import numpy as np

from eval.eval_functions import score_context
from rag.config import DATA_DIR
from rag.query import doc_bank, doc_year, parse_question

KS = (1, 3, 5, 10, 20, 30)


def load_questions(split):
    with open(DATA_DIR / f"{split}.jsonl", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def candidate_mask(meta, info, use_bank, use_year):
    mask = np.ones(len(meta), dtype=bool)
    if use_bank and info.banks:
        mask &= np.array([doc_bank(m["doc_id"]) in info.banks for m in meta])
    if use_year and info.years:
        allowed = set(info.years) | {y + 1 for y in info.years}
        mask &= np.array([doc_year(m["doc_id"]) in allowed for m in meta])
    return mask


def top_pages(scores, meta, k):
    order = np.argsort(-scores)[:k]
    grouped = {}
    for i in order:
        if np.isfinite(scores[i]):
            grouped.setdefault(meta[i]["doc_id"], []).append(meta[i]["page"])
    return [{"doc_id": d, "pages": sorted(p)} for d, p in grouped.items()]


def evaluate(questions, score_fn, meta, use_bank, use_year):
    sums = {k: np.zeros(2) for k in KS}
    filter_ok = 0
    for q in questions:
        info = parse_question(q["question"])
        mask = candidate_mask(meta, info, use_bank, use_year)
        gold_docs = {c["doc_id"] for c in q["gold_context"]}
        allowed_docs = {meta[i]["doc_id"] for i in np.flatnonzero(mask)}
        filter_ok += gold_docs <= allowed_docs
        scores = np.where(mask, score_fn(q["question"]), -np.inf)
        for k in KS:
            s = score_context(q["gold_context"], top_pages(scores, meta, k))
            sums[k] += (s["context_recall"], s["context_precision"])
    n = len(questions)
    return {k: v / n for k, v in sums.items()}, filter_ok / n


def year_stats(questions):
    diffs = Counter()
    for q in questions:
        years = parse_question(q["question"]).years
        for c in q["gold_context"]:
            diffs[doc_year(c["doc_id"]) - max(years) if years else "no year"] += 1
    return dict(sorted(diffs.items(), key=str))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="train")
    parser.add_argument("--method", default="bm25", choices=["bm25", "vector", "hybrid", "hybrid_linear"])
    parser.add_argument("--alpha", type=float, default=0.5, help="BM25 weight for hybrid_linear")
    args = parser.parse_args()

    questions = load_questions(args.split)
    if args.method == "bm25":
        from rag.bm25 import BM25Search
        search = BM25Search()
        meta, score_fn = search.meta, search.scores
    else:
        from rag.retriever import Retriever
        retriever = Retriever(alpha=args.alpha)
        retriever.warm_up([q["question"] for q in questions])
        meta = retriever.meta
        score_fn = retriever.bm25_vector_scorer(args.method)

    detected = sum(
        {doc_bank(c["doc_id"]) for c in q["gold_context"]} <= set(parse_question(q["question"]).banks)
        for q in questions
    )
    print(f"{args.split}: {len(questions)} questions, bank detected correctly in {detected}")
    print("report year minus question year:", year_stats(questions))
    print(f"\nmethod: {args.method}")
    header = "filter".ljust(14) + "right report" + "".join(f"   R@{k:<3} P@{k:<3}" for k in KS)
    print(header)
    for name, use_bank, use_year in [("no filter", False, False), ("bank", True, False), ("bank + year", True, True)]:
        res, ok = evaluate(questions, score_fn, meta, use_bank, use_year)
        row = "".join(f"   {r:.2f}  {p:.2f} " for r, p in (res[k] for k in KS))
        print(f"{name:14}{ok:11.0%} {row}")


if __name__ == "__main__":
    main()
