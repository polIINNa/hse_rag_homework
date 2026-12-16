"""Extract numbered PDF pages, keeping table columns in reading order."""
import json
import re
from pathlib import Path
import pymupdf

ROOT = Path(__file__).resolve().parents[1]
PAGES = ROOT / "index" / "pages.jsonl"


def clean(text):
    text = text.replace("\xa0", " ").replace("\u00ad", "")
    text = re.sub(r"(?<=[а-яё])-\n\s*(?=[а-яё])", "", text)
    return "\n".join(re.sub(" {3,}", "  |  ", line.strip())
                     for line in text.splitlines() if line.strip())


def parse():
    PAGES.parent.mkdir(exist_ok=True)
    temp = PAGES.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8") as out:
        for record in (ROOT / "data/documents.jsonl").read_text(encoding="utf-8").splitlines():
            doc = json.loads(record)
            with pymupdf.open(ROOT / "data/reports" / doc["path"]) as pdf:
                if len(pdf) != doc["pages"]:
                    raise ValueError(doc["doc_id"])
                sparse = 0
                for num, page in enumerate(pdf, 1):
                    text = clean(page.get_text("text", sort=True))
                    if len(re.findall("[а-яёА-ЯЁ]", text)) < 100:
                        sparse += 1
                    out.write(json.dumps({"doc_id": doc["doc_id"], "page": num,
                                          "text": text}, ensure_ascii=False) + "\n")
                print(doc["doc_id"], len(pdf), sparse, flush=True)
    temp.replace(PAGES)


if __name__ == "__main__":
    parse()
