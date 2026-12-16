"""OCR missing text layers with MuPDF's bundled Tesseract."""
import json
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from urllib.request import urlretrieve

import pymupdf
from eval.parse_reports import PAGES, ROOT, clean

TESS = PAGES.parent / "tessdata"
LANG = TESS / "rus.traineddata"


def recognize(job):
    filename, i = job
    with pymupdf.open(ROOT / "data/reports" / filename) as pdf:
        page = pdf[i-1]
        layer = page.get_textpage_ocr(language="rus", dpi=205, full=True, tessdata=str(TESS))
        return clean(page.get_text("text", sort=True, textpage=layer))


def main():
    TESS.mkdir(exist_ok=True, parents=True)
    if not LANG.exists():
        urlretrieve("https://raw.githubusercontent.com/tesseract-ocr/tessdata_fast/main/rus.traineddata",
                    LANG)
    docs = {d["doc_id"]:d["path"] for d in map(json.loads, (ROOT/"data/documents.jsonl").read_text(
        encoding="utf-8").splitlines())}
    pages = list(map(json.loads, PAGES.read_text(encoding="utf-8").splitlines()))
    todo = [p for p in pages if len(re.findall("[а-яёА-ЯЁ]", p["text"])) < 85 and not p.get("ocr")]
    jobs = [(docs[p["doc_id"]], p["page"]) for p in todo]
    with ProcessPoolExecutor(max_workers=3) as pool:
        for i, (p, text) in enumerate(zip(todo, pool.map(recognize, jobs)), 1):
            if len(text) > len(p["text"]):
                p.update(text=text, ocr=True)
            if i % 20 == 0:
                print(i, "/", len(todo), flush=True)
    temp = PAGES.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8") as f:
        for p in pages:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    temp.replace(PAGES)


if __name__ == "__main__":
    main()
