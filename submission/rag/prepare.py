import argparse
import hashlib
import io
import json
import os
import re
import zipfile
from pathlib import Path

import pymupdf
import requests
from PIL import Image
from tqdm import tqdm

from rag.config import ROOT, Settings

REPORTS_URL = "https://media.githubusercontent.com/media/polIINNa/hse_rag_homework/main/data/reports.zip"
REPORTS_SHA256 = "2aaa2b146d21548bcea513f0be1564cf17dac47e819b1561d75cf7831bc1ef72"
PARSER_VERSION = 2
UNITS = re.compile(r"миллион|миллиард|тысяч|млн|млрд|тыс\.?", re.I)


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def download(url, destination):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".part")
    with requests.get(url, stream=True, timeout=(30, 120)) as response:
        response.raise_for_status()
        with temporary.open("wb") as target:
            for block in response.iter_content(1024 * 1024):
                target.write(block)
    temporary.replace(destination)


def ensure_reports(root=ROOT):
    root = Path(root)
    documents = read_jsonl(root / "data/documents.jsonl")
    report_dir = root / "data/reports"
    if all((report_dir / doc["path"]).is_file() for doc in documents):
        return documents
    archive = root / "data/reports.zip"
    if not archive.exists() or not zipfile.is_zipfile(archive):
        download(REPORTS_URL, archive)
    if file_hash(archive) != REPORTS_SHA256:
        raise ValueError("Контрольная сумма reports.zip не совпала с исходным архивом.")
    report_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as source:
        for document in documents:
            name = document["path"]
            target = report_dir / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(source.read(name))
    return documents


def ensure_tessdata(index_dir):
    target = Path(index_dir) / "tessdata"
    target.mkdir(parents=True, exist_ok=True)
    for language in ("rus", "eng"):
        destination = target / f"{language}.traineddata"
        if not destination.exists():
            download(f"https://raw.githubusercontent.com/tesseract-ocr/tessdata_fast/4.1.0/{language}.traineddata", destination)
    return str(target)


def clean_text(text):
    text = text.replace("\u00a0", " ").replace("\u00ad", "")
    text = re.sub(r"([а-яА-ЯёЁ])-\n\s*([а-яА-ЯёЁ])", r"\1\2", text)
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def enhance_ocr_header(page, text, index_dir):
    if UNITS.search(text) or sum(character.isdigit() for character in text) <= 80:
        return text
    clip = pymupdf.Rect(0, 0, page.rect.width, page.rect.height * 0.10)
    pixmap = page.get_pixmap(dpi=300, colorspace=pymupdf.csGRAY, clip=clip)
    image = Image.frombytes("L", (pixmap.width, pixmap.height), pixmap.samples)
    image = image.point(lambda value: 255 if value > 210 else 0)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    pixmap = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.Pixmap(buffer.getvalue()))
    data = pixmap.pdfocr_tobytes(language="rus+eng", tessdata=ensure_tessdata(index_dir))
    with pymupdf.open("pdf", data) as header_pdf:
        header = clean_text(header_pdf[0].get_text("text", sort=True))
    return f"{header}\n\n{text}" if UNITS.search(header) else text


def extract_page(page, index_dir):
    text = page.get_text("text", sort=True)
    letters = sum(character.isalpha() for character in text)
    ocr = letters < 80 and bool(page.get_images())
    if ocr:
        textpage = page.get_textpage_ocr(language="rus+eng", dpi=220, full=True, tessdata=ensure_tessdata(index_dir))
        text = page.get_text("text", textpage=textpage, sort=True)
        text = enhance_ocr_header(page, text, index_dir)
    return clean_text(text), ocr


def parse_reports(root=ROOT, force=False):
    root = Path(root)
    documents = ensure_reports(root)
    index_dir = root / "index"
    index_dir.mkdir(exist_ok=True)
    pages_path = index_dir / "pages.jsonl"
    manifest_path = index_dir / "pages_manifest.json"
    signature = {
        "parser_version": PARSER_VERSION,
        "documents_sha256": file_hash(root / "data/documents.jsonl"),
        "pdf_sha256": {doc["doc_id"]: file_hash(root / "data/reports" / doc["path"]) for doc in documents},
        "pymupdf_version": pymupdf.VersionBind,
    }
    reusable = {}
    if not force and pages_path.exists() and manifest_path.exists():
        previous = json.loads(manifest_path.read_text())
        if all(previous.get(key) == value for key, value in signature.items()) and previous.get("pages_sha256") == file_hash(pages_path):
            return read_jsonl(pages_path)
        unchanged = all(previous.get(key) == value for key, value in signature.items() if key != "parser_version")
        if unchanged and previous.get("parser_version") == 1 and previous.get("pages_sha256") == file_hash(pages_path):
            reusable = {(page["doc_id"], page["page"]): page for page in read_jsonl(pages_path)}
    pages = []
    for document in tqdm(documents, desc="PDF"):
        with pymupdf.open(root / "data/reports" / document["path"]) as pdf:
            if len(pdf) != document["pages"]:
                raise ValueError(f"Не совпало число страниц: {document['doc_id']}")
            for page_number, page in enumerate(pdf, 1):
                cached = reusable.get((document["doc_id"], page_number))
                if cached:
                    ocr = cached["ocr"]
                    text = enhance_ocr_header(page, cached["text"], index_dir) if ocr else cached["text"]
                else:
                    text, ocr = extract_page(page, index_dir)
                pages.append({
                    "doc_id": document["doc_id"], "page": page_number,
                    "organization": document["organization"], "text": text, "ocr": ocr,
                })
    temporary = pages_path.with_suffix(".tmp")
    temporary.write_text("".join(json.dumps(page, ensure_ascii=False) + "\n" for page in pages), encoding="utf-8")
    temporary.replace(pages_path)
    signature.update(pages=len(pages), ocr_pages=sum(page["ocr"] for page in pages), pages_sha256=file_hash(pages_path))
    manifest_path.write_text(json.dumps(signature, ensure_ascii=False, indent=2), encoding="utf-8")
    return pages


def split_text(text, size=1400, overlap=180):
    if not 0 <= overlap < size:
        raise ValueError("Перекрытие должно быть меньше размера фрагмента.")
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            boundary = text.rfind("\n", start + size // 2, end)
            if boundary != -1:
                end = boundary
        fragment = text[start:end].strip()
        if fragment:
            yield fragment
        if end == len(text):
            break
        start = max(start + 1, end - overlap)


def build_index(root=ROOT, force=False):
    import numpy as np

    from rag.retrieval import load_embedding_model

    root = Path(root)
    settings = Settings()
    pages = parse_reports(root, force=force)
    index_dir = root / "index"
    signature = {
        "pages_sha256": file_hash(index_dir / "pages.jsonl"),
        "embedding_model": settings.embedding_model,
        "embedding_revision": settings.embedding_revision,
        "chunk_size": settings.chunk_size,
        "chunk_overlap": settings.chunk_overlap,
    }
    manifest_path = index_dir / "manifest.json"
    vectors_path = index_dir / "embeddings.npy"
    chunks_path = index_dir / "chunks.jsonl"
    if not force and all(path.exists() for path in (manifest_path, vectors_path, chunks_path)):
        previous = json.loads(manifest_path.read_text())
        if all(previous.get(key) == value for key, value in signature.items()):
            if previous.get("embeddings_sha256") == file_hash(vectors_path) and previous.get("chunks_sha256") == file_hash(chunks_path):
                print(f"Индекс готов: {len(pages)} страниц, {previous['chunks']} фрагментов.")
                return
    chunks = []
    for page_index, page in enumerate(pages):
        header = f"{page['organization']}. {page['doc_id']}. Страница PDF {page['page']}."
        for fragment in split_text(page["text"], settings.chunk_size, settings.chunk_overlap):
            chunks.append({"page_index": page_index, "text": f"{header}\n{fragment}"})
    model = load_embedding_model(settings, root)
    embeddings = model.encode(
        ["passage: " + chunk["text"] for chunk in chunks],
        batch_size=32, normalize_embeddings=True, show_progress_bar=True,
        convert_to_numpy=True,
    ).astype("float32")
    with vectors_path.with_suffix(".tmp").open("wb") as destination:
        np.save(destination, embeddings)
    vectors_path.with_suffix(".tmp").replace(vectors_path)
    chunks_path.write_text("".join(json.dumps(chunk, ensure_ascii=False) + "\n" for chunk in chunks), encoding="utf-8")
    signature.update(chunks=len(chunks), pages=len(pages), embeddings_sha256=file_hash(vectors_path), chunks_sha256=file_hash(chunks_path))
    manifest_path.write_text(json.dumps(signature, indent=2), encoding="utf-8")
    print(f"Индекс готов: {len(pages)} страниц, {len(chunks)} фрагментов.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--parse-only", action="store_true")
    args = parser.parse_args()
    if args.parse_only:
        parse_reports(force=args.force)
    else:
        build_index(force=args.force)
