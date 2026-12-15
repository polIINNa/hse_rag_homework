import hashlib
import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import requests
from dotenv import load_dotenv

from rag.config import INDEX_DIR, PAGES_DIR, ROOT

EMB_URL = "https://embeddings.parsers360.ru:10443/embed"
CACHE_FILE = INDEX_DIR / "emb_cache.jsonl"
VECTORS_FILE = INDEX_DIR / "vectors.npy"
META_FILE = INDEX_DIR / "vectors_meta.jsonl"
MAX_CHARS = 20000


class EmbeddingClient:
    def __init__(self, requests_per_minute=55, max_retries=8):
        load_dotenv(ROOT / ".env")
        self.session = requests.Session()
        self.session.headers["Authorization"] = f"Bearer {os.environ['EMB_KEY']}"
        self.interval = 60.0 / requests_per_minute
        self.max_retries = max_retries
        self._lock = threading.Lock()
        self._next_slot = 0.0

    def _wait_for_slot(self):
        with self._lock:
            now = time.monotonic()
            slot = max(now, self._next_slot)
            self._next_slot = slot + self.interval
        time.sleep(max(0.0, slot - now))

    def embed(self, text):
        text = text[:MAX_CHARS] or " "
        for attempt in range(self.max_retries):
            self._wait_for_slot()
            try:
                r = self.session.post(EMB_URL, json={"text": text}, timeout=60)
            except requests.RequestException:
                time.sleep(2 ** attempt)
                continue
            if r.status_code == 429 or r.status_code >= 500:
                retry_after = r.headers.get("Retry-After")
                time.sleep(float(retry_after) if retry_after else 2 ** attempt)
                continue
            r.raise_for_status()
            return r.json()["embedding"]
        raise RuntimeError(f"Embedding service did not respond after {self.max_retries} attempts")


def describe_document(doc_id):
    _, year, period = doc_id.rsplit("_", 2)
    if period == "annual":
        return f"годовая финансовая отчётность за {year} год"
    return f"промежуточная финансовая отчётность за 6 месяцев {year} года"


def clean_markdown(text):
    text = text.replace("<br>", " ")
    text = re.sub(r"[*_]{1,3}", "", text)
    text = re.sub(r"\|-{3,}(\|-{3,})*\|", "", text)
    text = re.sub(r"[ \t]+", " ", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def page_passage(row):
    header = f"{row['organization']}. {describe_document(row['doc_id'])}. Страница {row['page']}."
    return f"{header}\n{clean_markdown(row['text'])}"


def load_pages():
    rows = []
    for path in sorted(PAGES_DIR.glob("*.jsonl")):
        with open(path, encoding="utf-8") as f:
            rows.extend(json.loads(line) for line in f if line.strip())
    return rows


def text_hash(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_cache():
    cache = {}
    if CACHE_FILE.exists():
        with open(CACHE_FILE, encoding="utf-8") as f:
            for line in f:
                try:
                    item = json.loads(line)
                except json.JSONDecodeError:  # truncated line after an interrupted run
                    continue
                cache[item["hash"]] = item["embedding"]
    return cache


def build_index(workers=4):
    pages = load_pages()
    if not pages:
        raise SystemExit("No parsed pages. Run first: python -m rag.parse")
    passages = [page_passage(row) for row in pages]
    hashes = [text_hash(p) for p in passages]
    cache = load_cache()
    todo = {h: p for h, p in zip(hashes, passages) if h not in cache}
    print(f"Pages: {len(pages)}, cached: {len(pages) - len(todo)}, to embed: {len(todo)}", flush=True)

    if todo:
        client = EmbeddingClient()
        write_lock = threading.Lock()
        started = time.perf_counter()
        with open(CACHE_FILE, "a", encoding="utf-8") as out, ThreadPoolExecutor(workers) as pool:
            futures = {pool.submit(client.embed, p): h for h, p in todo.items()}
            for done, future in enumerate(as_completed(futures), 1):
                h = futures[future]
                cache[h] = future.result()
                with write_lock:
                    out.write(json.dumps({"hash": h, "embedding": cache[h]}) + "\n")
                    out.flush()
                if done % 100 == 0 or done == len(todo):
                    spent = time.perf_counter() - started
                    left = spent / done * (len(todo) - done)
                    print(f"  {done}/{len(todo)}, elapsed {spent / 60:.1f} min, ~{left / 60:.0f} min left", flush=True)

    vectors = np.array([cache[h] for h in hashes], dtype=np.float32)
    np.save(VECTORS_FILE, vectors)
    with open(META_FILE, "w", encoding="utf-8") as f:
        for row in pages:
            meta = {k: row[k] for k in ("doc_id", "organization", "page")}
            f.write(json.dumps(meta, ensure_ascii=False) + "\n")
    print(f"Index ready: {vectors.shape[0]} vectors x {vectors.shape[1]} -> {VECTORS_FILE}")


if __name__ == "__main__":
    build_index()
