"""Гибридный поиск страниц: эмбеддинги + BM25 + метаданные документа (организация, год, период)."""

import json
import math
import re
import threading
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import snowballstemmer
from rank_bm25 import BM25Okapi

from rag.config import EMBEDDINGS_PATH, PAGES_PATH
from rag.documents import load_documents, page_header
from rag.embeddings import EmbeddingClient
from rag.query_analysis import analyze
from rag.tracing import traceable

_stemmer = snowballstemmer.stemmer("russian")
_stemmer_lock = threading.Lock()  # pure-Python стеммер хранит состояние: не потокобезопасен


@lru_cache(maxsize=200_000)
def _stem(word):
    with _stemmer_lock:
        return _stemmer.stemWord(word)


def tokenize(text):
    text = text.lower().replace("ё", "е")
    return [_stem(word) for word in re.findall(r"[a-zа-я]+|\d+", text) if len(word) > 1 or word.isdigit()]


def _minmax(values):
    low, high = float(values.min()), float(values.max())
    if high - low < 1e-9:
        return np.zeros_like(values)
    return (values - low) / (high - low)


def _trace_search_inputs(inputs):
    return {
        "question": inputs.get("question"),
        "context": inputs.get("context"),
        "top_k": inputs.get("top_k"),
        "exclude": sorted([doc_id, page] for doc_id, page in (inputs.get("exclude") or ())),
    }


def _trace_search_outputs(outputs):
    pages = outputs.get("output", []) if isinstance(outputs, dict) else outputs
    return {"documents": [{
        "page_content": page["text"][:1500],
        "metadata": {"doc_id": page["doc_id"], "page": page["page"], "score": round(page["score"], 4)},
    } for page in pages]}


@dataclass
class SearchConfig:
    top_k: int = 8  # ~7–8k входных токенов на вопрос: прогон test укладывается в дневной лимит ключа (2M токенов)
    dense_weight: float = 1.0
    bm25_weight: float = 0.5
    doc_weight: float = 0.5


class Retriever:
    def __init__(self, config=None, embedding_client=None):
        self.config = config or SearchConfig()
        self.documents = load_documents()
        with PAGES_PATH.open(encoding="utf-8") as source:
            self.pages = [json.loads(line) for line in source if line.strip()]
        self.embeddings = np.load(EMBEDDINGS_PATH)
        assert len(self.pages) == len(self.embeddings)
        self.page_doc = [page["doc_id"] for page in self.pages]
        self.page_org = np.array([self.documents[d]["org"] for d in self.page_doc])
        self.bm25 = BM25Okapi([
            tokenize(page_header(page["doc_id"], page["page"]) + "\n" + page["text"]) for page in self.pages
        ])
        self.embedding_client = embedding_client or EmbeddingClient()

    def _doc_bonus(self, targets):
        bonus = {}
        for doc_id, doc in self.documents.items():
            bonus[doc_id] = targets.get((doc["year"], doc["period"]), 0.0)
        return np.array([bonus[d] for d in self.page_doc], dtype=np.float32)

    @traceable(name="hybrid_search", run_type="retriever",
               process_inputs=_trace_search_inputs, process_outputs=_trace_search_outputs)
    def search(self, question, top_k=None, exclude=None, context=None):
        """Список страниц [{doc_id, page, text, score}] по убыванию релевантности.

        exclude — множество (doc_id, page), которые не возвращать (уже показаны агенту);
        context — исходный вопрос, если question — поисковый запрос агента (см. query_analysis.analyze).
        """
        top_k = top_k or self.config.top_k
        info = analyze(question, context=context)
        query_vector = self.embedding_client.embed(question, rate_limited=False)
        dense = self.embeddings @ query_vector
        sparse = self.bm25.get_scores(tokenize(question))
        doc_bonus = self._doc_bonus(info.targets)
        allowed = np.ones(len(self.pages), dtype=bool)
        if exclude:
            allowed = np.array([(p["doc_id"], p["page"]) not in exclude for p in self.pages])

        orgs = info.orgs or [None]
        per_org = math.ceil(top_k / len(orgs))
        results = []
        for org in orgs:
            in_scope = allowed if org is None else allowed & (self.page_org == org)
            candidates = np.flatnonzero(in_scope)
            if len(candidates) == 0:
                continue
            score = (
                self.config.dense_weight * _minmax(dense[candidates])
                + self.config.bm25_weight * _minmax(sparse[candidates])
                + self.config.doc_weight * doc_bonus[candidates]
            )
            for position in np.argsort(-score)[:per_org]:
                index = candidates[position]
                results.append({**self.pages[index], "score": float(score[position])})
        results.sort(key=lambda item: -item["score"])
        return results[:top_k] if len(orgs) == 1 else results
