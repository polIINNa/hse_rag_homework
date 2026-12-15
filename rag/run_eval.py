import argparse
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from statistics import mean

from openpyxl import Workbook

from eval.eval_functions import score_answer, score_context
from rag.config import ROOT
from rag.eval_retrieval import load_questions
from rag.llm import PROXY_LIMITER
from rag.pipeline import RAG

METRICS = ("context_recall", "context_precision", "answer_correctness", "time")
COLUMNS = ("question_id", "question", "gold_context", "gold_answer", "context", "answer", *METRICS)


def run_one(system, item):
    PROXY_LIMITER.wait_until_free(2)
    start = time.perf_counter()
    prediction = system.rag(item["question"])
    elapsed = time.perf_counter() - start
    judge = None
    for attempt in range(6):
        PROXY_LIMITER.acquire()
        try:
            judge = score_answer(item["gold_answer"], prediction["answer"])
            break
        except Exception:
            if attempt == 5:
                raise
            time.sleep(15)
    return {
        "question_id": item["question_id"],
        "question": item["question"],
        "gold_context": json.dumps(item["gold_context"], ensure_ascii=False),
        "gold_answer": item["gold_answer"],
        "context": json.dumps(prediction["context"], ensure_ascii=False),
        "answer": prediction["answer"],
        **score_context(item["gold_context"], prediction["context"]),
        "answer_correctness": judge["answer_correctness"],
        "time": elapsed,
        "judge_reason": judge["reason"],
    }


def save_excel(results, path):
    report = Workbook()
    summary = report.active
    summary.title = "Summary"
    summary.append(METRICS)
    summary.append([mean(r[m] for r in results) for m in METRICS])
    details = report.create_sheet("Per question")
    details.append(COLUMNS)
    for r in results:
        details.append([r[c] for c in COLUMNS])
        for cell in details[details.max_row]:
            if isinstance(cell.value, str):
                cell.data_type = "s"
    report.save(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="test")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume", action="store_true", help="skip questions already answered in the previous run")
    parser.add_argument(
        "--cached-queries",
        action="store_true",
        help="for debugging: take question embeddings from cache (time then excludes them)",
    )
    args = parser.parse_args()

    items = load_questions(args.split)[: args.limit]
    output = args.output or ROOT / "outputs" / f"{args.split}_results.xlsx"
    output.parent.mkdir(parents=True, exist_ok=True)
    progress_file = output.with_suffix(".jsonl")

    done = {}
    if args.resume and progress_file.exists():
        for line in open(progress_file, encoding="utf-8"):
            r = json.loads(line)
            done[r["question_id"]] = r
    elif progress_file.exists():
        progress_file.unlink()
    todo = [it for it in items if it["question_id"] not in done]

    system = RAG(use_query_cache=args.cached_queries)
    if args.cached_queries:
        system.retriever.warm_up([it["question"] for it in todo])
    print(f"{args.split}: questions {len(items)}, to run {len(todo)}, workers {args.workers}", flush=True)

    lock = threading.Lock()
    with open(progress_file, "a", encoding="utf-8") as log, ThreadPoolExecutor(args.workers) as pool:
        futures = [pool.submit(run_one, system, it) for it in todo]
        for n, future in enumerate(as_completed(futures), 1):
            r = future.result()
            with lock:
                done[r["question_id"]] = r
                log.write(json.dumps(r, ensure_ascii=False) + "\n")
                log.flush()
            if n % 10 == 0 or n == len(todo):
                rs = list(done.values())
                avg = "  ".join(f"{m}={mean(x[m] for x in rs):.3f}" for m in METRICS)
                print(f"[{n}/{len(todo)}] {avg}  generation tokens: {system.llm.tokens_in + system.llm.tokens_out}", flush=True)

    results = [done[it["question_id"]] for it in items]
    save_excel(results, output)
    print("\nTOTAL:", "  ".join(f"{m}={mean(r[m] for r in results):.3f}" for m in METRICS))
    print(f"Excel: {output}")


if __name__ == "__main__":
    main()
