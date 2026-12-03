import json
import os
import re
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
from langsmith import traceable
from nltk.stem.snowball import RussianStemmer
from rank_bm25 import BM25Okapi

from rag.config import ROOT, Settings, embedding_device
from rag.prepare import file_hash, read_jsonl

ALIASES = {
    "alfa": r"альфа",
    "domrf": r"дом[.\s-]*рф",
    "gpb": r"газпромбанк|газфонд",
    "mkb": r"\bмкб\b|московск\w*\s+кредитн",
    "rshb": r"россельхоз|\bрсхб\b",
    "sber": r"сбер",
    "sovkom": r"совком",
    "tbank": r"тинькофф|т[\s‐‑–—-]*банк|т[\s‐‑–—-]*технолог",
    "vtb": r"\bвтб\b",
}
STOP_WORDS = set("в во на и а но о об от до за по с со из к у не как какой какие каков какова каковы сколько согласно отчетность отчет год года группу группа банк пао ао млн руб тыс рублей декабрь июнь конец начало состояние составить составлять".split())
STEMMER = RussianStemmer()


@lru_cache(maxsize=50000)
def stem(word):
    return STEMMER.stem(word)


def tokenize(text):
    words = re.findall(r"[а-яa-z]+|\d+(?:[.,]\d+)?", text.lower().replace("ё", "е"))
    return [stem(word) for word in words if len(word) > 1 and word not in STOP_WORDS]


def load_embedding_model(settings, root=ROOT):
    from sentence_transformers import SentenceTransformer
    import torch

    torch.manual_seed(0)
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    cache = Path(root) / "index/models"
    snapshot = cache / ("models--" + settings.embedding_model.replace("/", "--")) / "snapshots" / settings.embedding_revision
    local = all((snapshot / name).exists() for name in ("model.safetensors", "tokenizer.json", "modules.json"))
    model = SentenceTransformer(
        settings.embedding_model, revision=settings.embedding_revision,
        cache_folder=str(cache), device=embedding_device(), local_files_only=local,
    )
    model.max_seq_length = 512
    model.eval()
    return model


class Retriever:
    def __init__(self, root=ROOT, settings=None):
        self.root = Path(root)
        self.settings = settings or Settings()
        index_dir = self.root / "index"
        if not (index_dir / "manifest.json").exists():
            raise FileNotFoundError("Сначала создайте индекс: python -m rag.prepare")
        self.manifest = json.loads((index_dir / "manifest.json").read_text())
        for key in ("embedding_model", "embedding_revision", "chunk_size", "chunk_overlap"):
            if self.manifest[key] != getattr(self.settings, key):
                raise ValueError(f"Изменилась настройка {key}. Пересоберите индекс.")
        for filename, key in (("pages.jsonl", "pages_sha256"), ("chunks.jsonl", "chunks_sha256"), ("embeddings.npy", "embeddings_sha256")):
            if file_hash(index_dir / filename) != self.manifest[key]:
                raise ValueError(f"Повреждён индекс: {filename}. Пересоберите его.")
        self.pages = read_jsonl(index_dir / "pages.jsonl")
        self.chunks = read_jsonl(index_dir / "chunks.jsonl")
        self.embeddings = np.load(index_dir / "embeddings.npy", allow_pickle=False)
        self.chunk_pages = np.array([chunk["page_index"] for chunk in self.chunks])
        self.lookup = {(page["doc_id"], page["page"]): i for i, page in enumerate(self.pages)}
        self.documents = read_jsonl(self.root / "data/documents.jsonl")
        self.bm25 = BM25Okapi([tokenize(page["text"]) or ["empty"] for page in self.pages])
        self.model = load_embedding_model(self.settings, self.root)
        self.model.encode(["query: проверка"], normalize_embeddings=True)

    def infer_documents(self, question):
        text = question.lower().replace("ё", "е")
        banks = [bank for bank, pattern in ALIASES.items() if re.search(pattern, text)]
        years = set(re.findall(r"\b20\d{2}\b", text))
        report_years = set(re.findall(r"отчет(?:ност)?[а-я]*[^.;?]{0,55}?\bза\s+(20\d{2})", text))
        candidates = [doc["doc_id"] for doc in self.documents if not banks or doc["doc_id"].split("_")[0] in banks]
        available_years = report_years or years | {str(int(year) + 1) for year in years}
        dated = [doc_id for doc_id in candidates if doc_id.split("_")[1] in available_years]
        if dated:
            candidates = dated
        interim = bool(re.search(r"полугод|шесть месяцев|6 месяцев|30 июня|промежуточ", text))
        annual = bool(re.search(r"годов[а-я]* отчет|за 20\d\d год|31 декабря", text))
        if interim and not annual:
            preferred = [doc_id for doc_id in candidates if doc_id.endswith("6m")]
            covered = {doc_id.split("_")[0] for doc_id in preferred}
            candidates = preferred + [doc_id for doc_id in candidates if doc_id.split("_")[0] not in covered]
        elif report_years and annual and not interim:
            candidates = [doc_id for doc_id in candidates if doc_id.endswith("annual")] or candidates
        return candidates

    @traceable(name="hybrid_search", run_type="retriever")
    def search(self, question, top_k=12, doc_ids=None, mode="hybrid"):
        if mode not in {"hybrid", "vector"}:
            raise ValueError("mode должен быть hybrid или vector")
        allowed = set(doc_ids) if doc_ids else set(self.infer_documents(question))
        indices = np.array([i for i, page in enumerate(self.pages) if page["doc_id"] in allowed], dtype=int)
        if not len(indices):
            return []
        query = self.model.encode(["query: " + question], normalize_embeddings=True, convert_to_numpy=True)[0]
        chunk_scores = self.embeddings @ query
        dense = np.full(len(self.pages), -np.inf, dtype=np.float32)
        np.maximum.at(dense, self.chunk_pages, chunk_scores)
        dense_order = indices[np.argsort(-dense[indices], kind="stable")]
        if mode == "vector":
            chosen = dense_order[:top_k]
            scores = {int(i): float(dense[i]) for i in chosen}
        else:
            lexical = np.asarray(self.bm25.get_scores(tokenize(question)))
            sparse_order = indices[np.argsort(-lexical[indices], kind="stable")]
            scores = defaultdict(float)
            for rank, idx in enumerate(dense_order[:80]):
                scores[int(idx)] += 1 / (30 + rank + 1)
            for rank, idx in enumerate(sparse_order[:80]):
                if lexical[idx] > 0:
                    scores[int(idx)] += 1.3 / (30 + rank + 1)
            order = sorted(scores, key=lambda idx: (-scores[idx], idx))
            preferred = allowed
            if not doc_ids:
                text = question.lower().replace("ё", "е")
                years = set(re.findall(r"\b20\d{2}\b", text))
                exact = {doc_id for doc_id in allowed if doc_id.split("_")[1] in years}
                interim = bool(re.search(r"полугод|шесть месяцев|6 месяцев|30 июня|промежуточ", text))
                annual = bool(re.search(r"годов[а-я]* отчет|за 20\d\d год|31 декабря", text))
                if annual and not interim:
                    exact = {doc_id for doc_id in exact if doc_id.endswith("annual")} or exact
                preferred = exact or allowed
            primary = [idx for idx in order if self.pages[idx]["doc_id"] in preferred]
            secondary = [idx for idx in order if self.pages[idx]["doc_id"] not in preferred]
            budget = max(1, top_k - 4) if secondary else top_k
            banks = {doc_id.split("_")[0] for doc_id in allowed}
            chosen = []
            if len(banks) > 1:
                for bank in sorted(banks):
                    own = [idx for idx in primary if self.pages[idx]["doc_id"].startswith(bank + "_")]
                    chosen.extend(own[:max(1, min(3, budget // len(banks)))])
            chosen.extend(idx for idx in primary if idx not in chosen)
            chosen = chosen[:budget]
            chosen.extend(secondary[:top_k - len(chosen)])
            chosen.extend(idx for idx in order if idx not in chosen)
            chosen = chosen[:top_k]
        return [{**self.pages[int(idx)], "score": scores[int(idx)]} for idx in chosen]

    @traceable(name="read_pdf_pages", run_type="retriever")
    def read_pages(self, requests):
        result = []
        for request in requests:
            for number in request.get("pages", []):
                key = (request.get("doc_id"), number)
                if type(number) is int and key in self.lookup:
                    result.append({**self.pages[self.lookup[key]], "score": 0.0})
        return result
