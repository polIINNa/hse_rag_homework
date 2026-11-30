"""Клиент сервиса эмбеддингов с учётом лимитов (60 запросов/мин, до 4 одновременно)."""

import base64
import hashlib
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import requests

from rag.config import EMB_CACHE_PATH, EMB_DIM, EMB_MAX_CHARS, EMB_URL


class RateLimiter:
    """Не чаще одного старта запроса в `interval` секунд на весь процесс."""

    def __init__(self, interval):
        self.interval = interval
        self.lock = threading.Lock()
        self.next_time = 0.0

    def wait(self):
        with self.lock:
            now = time.monotonic()
            start = max(now, self.next_time)
            self.next_time = start + self.interval
        if start > now:
            time.sleep(start - now)


class EmbeddingClient:
    def __init__(self, api_key=None, requests_per_minute=58, max_retries=10):
        self.api_key = api_key or os.environ["EMB_KEY"]
        self.limiter = RateLimiter(60.0 / requests_per_minute)
        self.max_retries = max_retries
        self.local = threading.local()

    def _session(self):
        if not hasattr(self.local, "session"):
            self.local.session = requests.Session()
        return self.local.session

    def embed(self, text, rate_limited=True):
        """Вектор (np.float32, нормирован) для одного текста."""
        text = text[:EMB_MAX_CHARS].strip() or "пусто"
        delay = 1.0
        for attempt in range(self.max_retries):
            if rate_limited:
                self.limiter.wait()
            try:
                response = self._session().post(
                    EMB_URL,
                    headers={"Authorization": f"Bearer {self.api_key}"},
                    json={"text": text},
                    timeout=60,
                )
            except requests.RequestException:
                time.sleep(delay)
                delay = min(delay * 2, 30)
                continue
            if response.status_code == 429 or response.status_code >= 500:
                retry_after = response.headers.get("Retry-After")
                time.sleep(float(retry_after) if retry_after else delay)
                delay = min(delay * 2, 30)
                continue
            response.raise_for_status()
            vector = np.asarray(response.json()["embedding"], dtype=np.float32)
            assert vector.shape == (EMB_DIM,), vector.shape
            return vector
        raise RuntimeError(f"Сервис эмбеддингов не ответил за {self.max_retries} попыток")


def text_key(text):
    return hashlib.sha1(text[:EMB_MAX_CHARS].encode("utf-8")).hexdigest()


class EmbeddingCache:
    """Кэш эмбеддингов на диске: sha1(текст) -> вектор. Позволяет дособирать индекс без повторных запросов."""

    def __init__(self, path=EMB_CACHE_PATH):
        self.path = path
        self.vectors = {}
        self.lock = threading.Lock()
        if path.exists():
            with path.open(encoding="utf-8") as source:
                for line in source:
                    if line.strip():
                        item = json.loads(line)
                        self.vectors[item["key"]] = np.frombuffer(
                            base64.b64decode(item["emb"]), dtype=np.float32
                        )

    def get(self, text):
        return self.vectors.get(text_key(text))

    def put(self, text, vector):
        key = text_key(text)
        with self.lock:
            self.vectors[key] = vector
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as out:
                out.write(json.dumps({"key": key, "emb": base64.b64encode(vector.tobytes()).decode()}) + "\n")


def embed_texts(texts, client=None, cache=None, workers=3, log_every=50):
    """Эмбеддинги для списка текстов с кэшем и параллельными запросами в пределах лимита."""
    client = client or EmbeddingClient()
    cache = cache or EmbeddingCache()
    result = [cache.get(text) for text in texts]
    missing = [i for i, vector in enumerate(result) if vector is None]
    print(f"Эмбеддинги: в кэше {len(texts) - len(missing)}, нужно запросить {len(missing)}", flush=True)
    done = 0
    started = time.time()

    def work(index):
        vector = client.embed(texts[index])
        cache.put(texts[index], vector)
        return index, vector

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for index, vector in pool.map(work, missing):
            result[index] = vector
            done += 1
            if done % log_every == 0 or done == len(missing):
                elapsed = time.time() - started
                eta = elapsed / done * (len(missing) - done)
                print(f"  {done}/{len(missing)} за {elapsed:.0f} c, осталось ~{eta / 60:.1f} мин", flush=True)
    return np.stack(result) if result else np.zeros((0, EMB_DIM), dtype=np.float32)
