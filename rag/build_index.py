"""Сборка индекса: текст страниц (текстовый слой + OCR) и их эмбеддинги.

Из корня репозитория: python -m rag.build_index [--text-only]

Результат: artifacts/pages.jsonl (doc_id, page, text, source) и artifacts/embeddings.npy.
Страницы без текстового слоя берутся из artifacts/pages_ocr.jsonl (см. rag/ocr_pages.py).
"""

import argparse
import json

import numpy as np

from rag.config import (
    EMBEDDINGS_PATH, LOW_TEXT_CHARS, PAGES_OCR_PATH, PAGES_PATH, PAGES_TEXT_PATH,
)
from rag.documents import page_header
from rag.embeddings import embed_texts


def read_jsonl(path):
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def merge_pages(text_only=False):
    pages = read_jsonl(PAGES_TEXT_PATH)
    ocr = {}
    if not text_only and PAGES_OCR_PATH.exists():
        ocr = {(item["doc_id"], item["page"]): item["text"] for item in read_jsonl(PAGES_OCR_PATH)}
    merged = []
    for item in pages:
        key = (item["doc_id"], item["page"])
        text, source = item["text"], "text_layer"
        if key in ocr and len(ocr[key].strip()) > len(text.strip()):
            text, source = ocr[key].strip(), "ocr"
        merged.append({"doc_id": item["doc_id"], "page": item["page"], "text": text, "source": source})
    return merged


def embedding_text(page):
    return f"{page_header(page['doc_id'], page['page'])}\n{page['text']}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text-only", action="store_true", help="Не подмешивать OCR (для предварительного прогона)")
    args = parser.parse_args()

    pages = merge_pages(text_only=args.text_only)
    if args.text_only:
        # Предварительный индекс без страниц-сканов: их текст появится после OCR.
        pages = [page for page in pages if len(page["text"]) >= LOW_TEXT_CHARS]
    vectors = embed_texts([embedding_text(page) for page in pages])
    PAGES_PATH.parent.mkdir(parents=True, exist_ok=True)
    with PAGES_PATH.open("w", encoding="utf-8") as out:
        for page in pages:
            out.write(json.dumps(page, ensure_ascii=False) + "\n")
    np.save(EMBEDDINGS_PATH, vectors.astype(np.float32))
    low = sum(1 for page in pages if len(page["text"]) < LOW_TEXT_CHARS)
    print(f"Индекс: {len(pages)} страниц, почти пустых: {low}, OCR: {sum(p['source'] == 'ocr' for p in pages)}")


if __name__ == "__main__":
    main()
