import json
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from rag.bm25 import BM25Search
from rag.config import INDEX_DIR
from rag.embeddings import META_FILE, VECTORS_FILE, EmbeddingClient, load_pages, text_hash
from rag.query import doc_bank, doc_year, parse_question

QUERY_CACHE_FILE = INDEX_DIR / "query_cache.jsonl"
RRF_K = 60


def ranks(scores):
    order = np.argsort(-scores)
    result = np.empty(len(scores), dtype=np.float32)
    result[order] = np.arange(1, len(scores) + 1)
    return result


def minmax(scores):
    lo, hi = scores.min(), scores.max()
    return (scores - lo) / (hi - lo) if hi > lo else np.zeros_like(scores)


class Retriever:
    def __init__(self, alpha=0.4, year_boost=0.1, period_boost=0.1, use_query_cache=True):
        self.use_query_cache = use_query_cache
        self.vectors = np.load(VECTORS_FILE)
        with open(META_FILE, encoding="utf-8") as f:
            self.meta = [json.loads(line) for line in f]
        self.bm25 = BM25Search()
        if self.bm25.meta != self.meta:
            raise RuntimeError("Page order in the BM25 and vector indexes differs, rebuild the indexes.")
        self.texts = {(r["doc_id"], r["page"]): r["text"] for r in load_pages()}
        self.alpha = alpha
        self.year_boost = year_boost
        self.period_boost = period_boost
        self.doc_years = np.array([doc_year(m["doc_id"]) for m in self.meta])
        self.doc_is_half = np.array([m["doc_id"].endswith("_6m") for m in self.meta])
        self.client = None
        self._write_lock = threading.Lock()
        self.query_cache = self._load_query_cache()

    def _load_query_cache(self):
        cache = {}
        if QUERY_CACHE_FILE.exists():
            with open(QUERY_CACHE_FILE, encoding="utf-8") as f:
                for line in f:
                    try:
                        item = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    cache[item["hash"]] = np.asarray(item["embedding"], dtype=np.float32)
        return cache

    def embed_query(self, question):
        key = text_hash(question)
        if not self.use_query_cache or key not in self.query_cache:
            if self.client is None:
                self.client = EmbeddingClient()
            vector = self.client.embed(question)
            if not self.use_query_cache:
                return np.asarray(vector, dtype=np.float32)
            with self._write_lock, open(QUERY_CACHE_FILE, "a", encoding="utf-8") as f:
                f.write(json.dumps({"hash": key, "embedding": vector}) + "\n")
            self.query_cache[key] = np.asarray(vector, dtype=np.float32)
        return self.query_cache[key]

    def warm_up(self, questions, workers=4):
        todo = [q for q in dict.fromkeys(questions) if text_hash(q) not in self.query_cache]
        if todo:
            print(f"Embedding {len(todo)} questions (~{len(todo) / 55:.0f} min)...", flush=True)
            with ThreadPoolExecutor(workers) as pool:
                list(pool.map(self.embed_query, todo))

    def vector_scores(self, question):
        return self.vectors @ self.embed_query(question)

    def hybrid_scores(self, question, method="rrf"):
        bm25 = self.bm25.scores(question)
        vector = self.vector_scores(question)
        if method == "rrf":
            return 1 / (RRF_K + ranks(bm25)) + 1 / (RRF_K + ranks(vector))
        return self.alpha * minmax(bm25) + (1 - self.alpha) * minmax(vector)

    def prior(self, question):
        info = parse_question(question)
        bonus = np.zeros(len(self.meta), dtype=np.float32)
        if info.years and self.year_boost:
            bonus += self.year_boost * (self.doc_years == max(info.years))
        if self.period_boost:
            bonus += self.period_boost * (self.doc_is_half == info.half_year)
        return bonus

    def bm25_vector_scorer(self, method):
        if method == "vector":
            return self.vector_scores
        if method == "bm25":
            return self.bm25.scores
        if method == "hybrid":
            return lambda question: self.hybrid_scores(question, "rrf")
        return lambda question: self.hybrid_scores(question, "linear") + self.prior(question)

    def candidate_mask(self, info):
        mask = np.ones(len(self.meta), dtype=bool)
        if info.banks:
            mask &= np.array([doc_bank(m["doc_id"]) in info.banks for m in self.meta])
        if info.years:
            allowed = set(info.years) | {y + 1 for y in info.years}
            mask &= np.array([doc_year(m["doc_id"]) in allowed for m in self.meta])
        return mask

    def search(self, question, k=20, method="hybrid_linear"):
        info = parse_question(question)
        scores = np.where(self.candidate_mask(info), self.bm25_vector_scorer(method)(question), -np.inf)
        hits = []
        for i in np.argsort(-scores)[:k]:
            if not np.isfinite(scores[i]):
                break
            m = self.meta[i]
            hits.append({**m, "score": float(scores[i]), "text": self.texts[(m["doc_id"], m["page"])]})
        return hits
