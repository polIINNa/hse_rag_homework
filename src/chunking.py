import json
import re
from pathlib import Path
from statistics import mean

from tqdm import tqdm


ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"

CHUNK_SIZE = 1800
OVERLAP = 250


def split_text(text):
    text = text.strip()

    if not text:
        return []

    chunks = []
    start = 0

    while start < len(text):
        end = min(start + CHUNK_SIZE, len(text))

        if end < len(text):
            min_end = start + int(CHUNK_SIZE * 0.6)

            boundary = text.rfind("\n", min_end, end)

            if boundary == -1:
                boundary = text.rfind(" ", min_end, end)

            if boundary != -1:
                end = boundary

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end >= len(text):
            break

        start = end - OVERLAP

    return chunks


def main():
    final_pages = ARTIFACTS / "pages.jsonl"
    raw_pages = ARTIFACTS / "pages_raw.jsonl"

    input_path = (
        final_pages if final_pages.exists() else raw_pages
    )

    output_path = ARTIFACTS / "chunks.jsonl"

    print("Источник:", input_path.name)

    with input_path.open(encoding="utf-8") as f:
        pages = [json.loads(line) for line in f]

    total_chunks = 0
    processed_pages = 0
    skipped_pages = 0
    lengths = []

    with output_path.open("w", encoding="utf-8") as out:
        for page in tqdm(pages, desc="Chunking"):
            text = page["text"]

            if len(text.strip()) < 50:
                skipped_pages += 1
                continue

            chunks = split_text(text)

            processed_pages += 1

            for idx, chunk in enumerate(chunks):
                record = {
                    "chunk_id": (
                        f"{page['doc_id']}_"
                        f"p{page['page']}_c{idx}"
                    ),
                    "doc_id": page["doc_id"],
                    "organization": page["organization"],
                    "year": page["year"],
                    "page": page["page"],
                    "chunk_index": idx,
                    "text": chunk,
                    "char_count": len(chunk),
                }

                out.write(
                    json.dumps(
                        record,
                        ensure_ascii=False
                    ) + "\n"
                )

                total_chunks += 1
                lengths.append(len(chunk))

    print("\nРЕЗУЛЬТАТЫ CHUNKING")
    print("Всего страниц:", len(pages))
    print("Обработано страниц:", processed_pages)
    print("Пропущено страниц:", skipped_pages)
    print("Всего фрагментов:", total_chunks)

    if lengths:
        print("Средняя длина:", round(mean(lengths)))
        print("Максимальная длина:", max(lengths))
        print("Минимальная длина:", min(lengths))

    print(
        "Размер файла:",
        round(output_path.stat().st_size / 1024**2, 2),
        "MB"
    )

    print("Сохранено:", output_path)


if __name__ == "__main__":
    main()