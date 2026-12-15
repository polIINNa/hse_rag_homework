import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

from rag.config import DOCUMENTS_FILE, OCR_LANGUAGE, PAGES_DIR, REPORTS_DIR, setup_tesseract


def load_documents():
    with open(DOCUMENTS_FILE, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def parse_document(document):
    setup_tesseract()
    import pymupdf
    import pymupdf4llm

    pymupdf.TOOLS.mupdf_display_errors(False)
    started = time.perf_counter()
    pdf = pymupdf.open(REPORTS_DIR / document["path"])
    plain = [page.get_text().strip() for page in pdf]

    try:
        chunks = pymupdf4llm.to_markdown(
            pdf, page_chunks=True, show_progress=False, ocr_language=OCR_LANGUAGE
        )
        markdown = {chunk["metadata"]["page_number"]: chunk["text"].strip() for chunk in chunks}
        error = None
    except Exception as exc:  # if pymupdf4llm fails on a report, fall back instead of losing it
        markdown, error = {}, f"{type(exc).__name__}: {exc}"

    rows = []
    for number in range(1, len(pdf) + 1):
        text, source = markdown.get(number, ""), "markdown"
        if not text and plain[number - 1]:
            text, source = plain[number - 1], "plain"
        rows.append({
            "doc_id": document["doc_id"],
            "organization": document["organization"],
            "page": number,
            "text": text,
            "source": source,
        })

    out = PAGES_DIR / f"{document['doc_id']}.jsonl"
    tmp = out.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(out)

    return {
        "doc_id": document["doc_id"],
        "pages": len(rows),
        "empty": sum(1 for row in rows if len(row["text"]) < 100),
        "plain": sum(1 for row in rows if row["source"] == "plain"),
        "seconds": time.perf_counter() - started,
        "error": error,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=4, help="number of parallel processes")
    parser.add_argument("--only", nargs="*", help="parse only these doc_ids")
    parser.add_argument("--force", action="store_true", help="re-parse reports that are already parsed")
    args = parser.parse_args()

    setup_tesseract()
    PAGES_DIR.mkdir(parents=True, exist_ok=True)
    documents = load_documents()
    if args.only:
        documents = [d for d in documents if d["doc_id"] in set(args.only)]
    todo = [d for d in documents if args.force or not (PAGES_DIR / f"{d['doc_id']}.jsonl").exists()]
    # Largest reports first so the processes finish at about the same time.
    todo.sort(key=lambda d: d["pages"], reverse=True)
    print(f"Reports: {len(documents)}, to parse: {len(todo)}, processes: {args.workers}", flush=True)

    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(parse_document, d) for d in todo]
        for done, future in enumerate(as_completed(futures), 1):
            r = future.result()
            note = f"  pymupdf4llm ERROR, used get_text: {r['error']}" if r["error"] else ""
            print(
                f"[{done}/{len(todo)}] {r['doc_id']:22} {r['pages']:4} pages, "
                f"almost empty {r['empty']:3}, fallback text {r['plain']:3}, "
                f"{r['seconds']:6.1f} s{note}",
                flush=True,
            )
    print(f"Done in {(time.perf_counter() - started) / 60:.1f} min. Output: {PAGES_DIR}")


if __name__ == "__main__":
    main()
