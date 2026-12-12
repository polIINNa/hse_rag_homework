import hashlib
import json
import os
import re
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INDEX = ROOT / "index"
DATA = ROOT / "data"


def documents():
    return [json.loads(line) for line in (DATA / "documents.jsonl").read_text().splitlines() if line]


def normalize_layout(text):
    return "\n".join(re.sub(r"[ \t]{3,}", " | ", line.strip()) for line in text.splitlines() if line.strip())


def extract(doc):
    pdf = DATA / "reports" / doc["path"]
    digest = hashlib.sha256(pdf.read_bytes()).hexdigest()
    target = INDEX / "pages" / (doc["doc_id"] + ".json")
    version = 2
    if target.exists():
        previous = json.loads(target.read_text())
        if previous["sha256"] == digest and (previous["version"] == version or not any(p["ocr"] for p in previous["pages"])):
            return
    text = subprocess.check_output(["pdftotext", "-layout", "-enc", "UTF-8", pdf, "-"]).decode()
    pages = text.split("\f")
    if not pages[-1].strip():
        pages.pop()
    if len(pages) != doc["pages"]:
        raise ValueError(f"Несовпадение числа страниц {pdf}: {len(pages)} / {doc['pages']}")
    extracted = []
    with tempfile.TemporaryDirectory() as tmp:
        prefix = Path(tmp) / "page"
        for i, raw in enumerate(pages, 1):
            ocr = len(re.findall(r"[А-Яа-яЁёA-Za-z0-9]", raw)) < 65
            if ocr:
                subprocess.run(["pdftoppm", "-f", str(i), "-l", str(i), "-singlefile",
                                "-scale-to", "3400", "-gray", "-png", pdf, prefix], check=True,
                               stderr=subprocess.DEVNULL)
                env = dict(os.environ, OMP_THREAD_LIMIT="1")
                local = INDEX / "tessdata"
                if (local / "rus.traineddata").is_file():
                    env["TESSDATA_PREFIX"] = str(local)
                for mode in ("4", "6"):
                    candidate = subprocess.check_output(
                        ["tesseract", str(prefix)+".png", "stdout", "-l", "rus",
                         "--psm", mode, "-c", "preserve_interword_spaces=1"],
                        env=env, stderr=subprocess.DEVNULL).decode()
                    if mode == "4" or len(candidate.strip()) > len(raw.strip()):
                        raw = candidate
                    if len(raw.strip()) >= 65:
                        break
            extracted.append({"page": i, "text": normalize_layout(raw), "ocr": ocr})
    data = dict(version=version, sha256=digest, doc_id=doc["doc_id"], pages=extracted)
    with tempfile.NamedTemporaryFile(dir=target.parent, mode="w", delete=False, encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
    os.replace(f.name, target)
    print(doc["doc_id"], len(pages), "страниц;", sum(p["ocr"] for p in extracted), "OCR", flush=True)


if __name__ == "__main__":
    (INDEX / "pages").mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(extract, documents()))
