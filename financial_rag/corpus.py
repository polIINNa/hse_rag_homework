"""Извлечение PDF и построение индекса страниц."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from hashlib import file_digest
import json
import os
from pathlib import Path
import re
import subprocess
from tempfile import NamedTemporaryFile

from fastembed import TextEmbedding
import numpy as np
import pymupdf


MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
VERSION = 1
INDEX_DIR = Path("index")
DIGITS = re.compile(r"\b\d+(?:[,.]\d+)?\b")


@dataclass(frozen=True)
class Page:
    doc_id: str
    organization: str
    number: int
    text: str

    @property
    def source(self):
        return f"{self.doc_id}:{self.number}"


def text_from_page(page):
    text = page.get_text("text", sort=True).strip()
    if sum(letter.isalpha() for letter in text) >= 100 or not page.get_images():
        return text

    # preserve_interword_spaces оставляет промежутки между колонками таблицы.
    bitmap = page.get_pixmap(dpi=240, colorspace=pymupdf.csGRAY)
    ocr = subprocess.run(
        ["tesseract", "stdin", "stdout", "-l", "rus+eng",
         "--psm", "6", "-c", "preserve_interword_spaces=1"],
        input=bitmap.tobytes("png"), capture_output=True, check=False, timeout=120,
        env={**os.environ, "OMP_THREAD_LIMIT": "1"},
    )
    if ocr.returncode:
        raise RuntimeError(f"Tesseract: {ocr.stderr.decode(errors='replace').strip()}")
    recognized = ocr.stdout.decode().strip()
    return recognized if len(recognized) > len(text) else text


def extract_range(job):
    item, path, first, last = job
    with pymupdf.open(path) as document:
        if len(document) != item["pages"]:
            raise ValueError(f"Число страниц не совпадает для {item['doc_id']}")
        return [
            Page(item["doc_id"], item["organization"], index + 1, text_from_page(document[index]))
            for index in range(first, last)
        ]


def extract_pages(manifest, reports, workers):
    metadata = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line]
    jobs = [
        (item, reports / item["path"], first, min(first + 12, item["pages"]))
        for item in metadata
        for first in range(0, item["pages"], 12)
    ]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for pages in pool.map(extract_range, jobs):
            yield from pages


def semantic_chunks(page):
    """Разбиваем длинную страницу, сохраняя заголовок на каждом фрагменте."""
    lines = [line.strip() for line in page.text.splitlines() if line.strip()]
    cleaned = [DIGITS.sub(" ", line) for line in lines]
    cleaned = [line for line in cleaned if len(line.strip()) > 5]
    header = " ".join(cleaned[:3])[:150]
    body = " ".join(cleaned)
    if not body:
        return
    words = body.split()
    for start in range(0, len(words), 100):
        chunk = " ".join(words[start:start + 120])
        yield f"{header} {chunk}" if start else chunk
        if start + 120 >= len(words):
            break


def embedder(directory):
    return TextEmbedding(MODEL, cache_dir=str(directory / "models"))


def file_hash(path):
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def build(manifest, reports, directory, workers):
    directory.mkdir(parents=True, exist_ok=True)
    pages = list(extract_pages(manifest, reports, workers))
    print(f"Извлечено {len(pages)} страниц. Строится векторный индекс.", flush=True)
    chunks = []
    owners = []
    for index, page in enumerate(pages):
        for chunk in semantic_chunks(page):
            chunks.append(chunk)
            owners.append(index)

    vectors = np.asarray(list(embedder(directory).embed(chunks, batch_size=64)), dtype=np.float32)
    # Один файл публикуется атомарно только после PDF, OCR и эмбеддингов.
    with NamedTemporaryFile(dir=directory, suffix=".npz", delete=False) as target:
        temporary = Path(target.name)
    try:
        np.savez_compressed(
            temporary,
            version=VERSION,
            manifest_hash=file_hash(manifest),
            model=MODEL,
            pages=json.dumps([page.__dict__ for page in pages], ensure_ascii=False),
            vectors=vectors,
            owners=np.asarray(owners, dtype=np.int32),
        )
        os.replace(temporary, directory / "pages.npz")
    finally:
        temporary.unlink(missing_ok=True)
    return len(pages), len(chunks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("data/documents.jsonl"))
    parser.add_argument("--reports", type=Path, default=Path("data/reports"))
    parser.add_argument("--index", type=Path, default=INDEX_DIR)
    parser.add_argument("--ocr-workers", type=int, default=4)
    args = parser.parse_args()
    pages, chunks = build(args.manifest, args.reports, args.index, args.ocr_workers)
    print(f"В индексе {pages} страниц и {chunks} фрагментов.")


if __name__ == "__main__":
    main()
