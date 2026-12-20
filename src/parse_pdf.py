import json
import re
import unicodedata
from pathlib import Path

import pymupdf
from tqdm import tqdm


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
REPORTS = DATA / "reports"
ARTIFACTS = ROOT / "artifacts"

ARTIFACTS.mkdir(parents=True, exist_ok=True)


def clean_text(text):
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\xa0", " ")
    text = text.replace("\u00ad", "")
    text = text.replace("\x00", "")
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def main():
    with open(
        DATA / "documents.jsonl",
        encoding="utf-8"
    ) as f:
        documents = [
            json.loads(line)
            for line in f
            if line.strip()
        ]

    output = ARTIFACTS / "pages_raw.jsonl"

    total_pages = 0
    total_chars = 0
    short_pages = 0
    empty_pages = 0

    with output.open("w", encoding="utf-8") as out:
        for doc in tqdm(documents, desc="Parsing PDF"):
            path = REPORTS / doc["path"]

            with pymupdf.open(path) as pdf:
                for page_num, page in enumerate(pdf, start=1):
                    text = clean_text(
                        page.get_text("text", sort=True)
                    )

                    record = {
                        "doc_id": doc["doc_id"],
                        "organization": doc["organization"],
                        "path": doc["path"],
                        "page": page_num,
                        "year": int(doc["doc_id"].split("_")[1]),
                        "text": text,
                        "method": "pymupdf",
                        "char_count": len(text),
                    }

                    out.write(
                        json.dumps(
                            record,
                            ensure_ascii=False
                        ) + "\n"
                    )

                    total_pages += 1
                    total_chars += len(text)

                    if len(text) < 100:
                        short_pages += 1

                    if not text:
                        empty_pages += 1

    print("\nРЕЗУЛЬТАТЫ ПАРСИНГА")
    print("Всего страниц:", total_pages)
    print("Всего символов:", total_chars)
    print("Пустых страниц:", empty_pages)
    print("Коротких страниц:", short_pages)
    print(
        "Размер файла:",
        round(output.stat().st_size / 1024**2, 2),
        "MB"
    )
    print("Сохранено:", output)


if __name__ == "__main__":
    main()