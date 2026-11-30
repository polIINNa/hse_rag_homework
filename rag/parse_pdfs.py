"""Извлечение текстового слоя PDF постранично с сохранением строк таблиц.

Из корня репозитория: python -m rag.parse_pdfs

PyMuPDF отдаёт слова с координатами; слова группируются в визуальные строки
по вертикали, а большие горизонтальные разрывы внутри строки заменяются на « | ».
Так строка таблицы «Чистые комиссионные доходы | 5 592 | 1 742» остаётся одной
строкой, а не рассыпается по ячейкам.
"""

import json
import re

import pymupdf

from rag.config import ARTIFACTS_DIR, LOW_TEXT_CHARS, PAGES_TEXT_PATH, REPORTS_DIR
from rag.documents import load_documents

CELL_GAP = 12.0  # пт: разрыв между словами, начиная с которого считаем, что это новая ячейка


def _is_horizontal(direction):
    return abs(direction[0]) >= abs(direction[1])


def page_to_rows(page):
    """Текст страницы, собранный в визуальные строки."""
    data = page.get_text("dict", flags=pymupdf.TEXTFLAGS_TEXT)
    horizontal_chars, vertical_chars = 0, 0
    for block in data["blocks"]:
        for line in block.get("lines", []):
            chars = sum(len(span["text"].strip()) for span in line["spans"])
            if _is_horizontal(line["dir"]):
                horizontal_chars += chars
            else:
                vertical_chars += chars
    if vertical_chars > horizontal_chars:
        # Страница с повёрнутым текстом: координатная сборка строк не работает, берём порядок PyMuPDF.
        return page.get_text("text", sort=True)

    words = [(x0, y0, x1, y1, word) for x0, y0, x1, y1, word, *_ in page.get_text("words")]
    if not words:
        return ""

    words.sort(key=lambda w: ((w[1] + w[3]) / 2, w[0]))
    lines = []  # [y_center, height, [words]]
    for w in words:
        y_center, height = (w[1] + w[3]) / 2, w[3] - w[1]
        if lines and abs(lines[-1][0] - y_center) <= max(2.0, 0.35 * min(height, lines[-1][1])):
            lines[-1][2].append(w)
        else:
            lines.append([y_center, height, [w]])

    rows = []
    for _, _, line_words in lines:
        line_words.sort(key=lambda w: w[0])
        text, right = line_words[0][4], line_words[0][2]
        for x0, _, x1, _, word in line_words[1:]:
            text += (" | " if x0 - right > CELL_GAP else " ") + word
            right = x1
        rows.append(text)
    return "\n".join(rows)


def clean_text(text):
    text = text.replace(" ", " ").replace(" ", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n", text)
    return text.strip()


def main():
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    total, low = 0, 0
    with PAGES_TEXT_PATH.open("w", encoding="utf-8") as out:
        for doc_id, meta in load_documents().items():
            pdf = pymupdf.open(REPORTS_DIR / meta["path"])
            assert len(pdf) == meta["pages"], (doc_id, len(pdf), meta["pages"])
            for index, page in enumerate(pdf):
                text = clean_text(page_to_rows(page))
                is_low = len(text) < LOW_TEXT_CHARS
                low += is_low
                total += 1
                out.write(json.dumps(
                    {"doc_id": doc_id, "page": index + 1, "text": text, "low_text": is_low},
                    ensure_ascii=False,
                ) + "\n")
            print(f"{doc_id}: {len(pdf)} стр.")
    print(f"Готово: {total} страниц, без текстового слоя: {low}. -> {PAGES_TEXT_PATH}")


if __name__ == "__main__":
    main()
