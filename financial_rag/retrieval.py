"""Гибридный поиск на уровне страниц с учётом банка и периода."""

from collections import defaultdict
import json
from pathlib import Path
import re
from functools import lru_cache

from langsmith import traceable
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from snowballstemmer import stemmer

from financial_rag.corpus import INDEX_DIR, MODEL, VERSION, Page, embedder, file_hash


INITIAL_LIMIT = 24
BANKS = {
    "alfa": r"альфа[\s-]*банк\w*|alfa[\s-]*bank",
    "domrf": r"дом\s*[. ]?\s*рф|dom\.?rf",
    "gpb": r"газпромбанк\w*|нпф\b|gpb",
    "mkb": r"мкб\b|московск\w*\s+кредитн\w*\s+банк\w*",
    "rshb": r"россельхозбанк\w*|рсхб\b",
    "sber": r"сбер\w*|sber\w*",
    "sovkom": r"совкомбанк\w*|совком\b|sovcom\w*",
    "tbank": r"\b[тt][\s\-–‑]*банк\w*|тинькофф\w*|tbank",
    "vtb": r"втб\b|vtb",
}
YEAR = re.compile(r"\b20\d\d\b")
PERIODS = {
    "3m": r"\b(?:3|три)\s+месяц|перв\w* квартал|31 марта",
    "6m": r"\b(?:6|шесть)\s+месяц|полугоди\w*|30 июня",
    "9m": r"\b(?:9|девять)\s+месяц|30 сентября",
    "annual": r"годов\w*|31 декабря|\bза 20\d\d год\b",
}
REPORT_TERMS = re.compile(
    r"\b(?:обобщенн\w*|промежуточн\w*|консолидированн\w*|финансов\w*)\s+"
    r"(?=(?:(?:обобщенн|промежуточн|консолидированн|финансов)\w*\s+)*отчетност)"
    r"|\bотчетност\w*\b|\bмсфо\b"
)
DATE = re.compile(r"\b\d{1,2}\s+(?:декабря|июня|марта|сентября)\b")
STEMMER = stemmer("russian")
WORD = re.compile(r"(?u)\b[а-яa-z][а-яa-z0-9]+\b")
STOP_WORDS = frozenset(
    "по в во и на за к ко у из с со для о об то ли это как какой какая какие "
    "какую сколько чему каков какова каковы составил составляет указано "
    "согласно году год лет который которая где если при".split()
)


@lru_cache(maxsize=50000)
def stem(word):
    return STEMMER.stemWord(word)


def normalized(text):
    return text.lower().replace("ё", "е")


def tokens(text):
    return [stem(word) for word in WORD.findall(normalized(text)) if word not in STOP_WORDS]


def search_terms(query):
    focus = normalized(query)
    for pattern in BANKS.values():
        focus = re.sub(pattern, " ", focus)
    focus = REPORT_TERMS.sub(" ", focus)
    focus = DATE.sub(" ", YEAR.sub(" ", focus))
    focus = " ".join(focus.split())
    return focus if len(tokens(focus)) >= 3 else query


def ranked(values):
    order = np.argsort(-values, kind="stable")
    ranks = np.empty_like(order)
    ranks[order] = np.arange(1, len(values) + 1)
    return ranks


class Retrieval:
    def __init__(self, directory=INDEX_DIR, manifest=Path("data/documents.jsonl")):
        with np.load(directory / "pages.npz") as saved:
            if (saved["version"].item() != VERSION or saved["model"].item() != MODEL
                    or saved["manifest_hash"].item() != file_hash(manifest)):
                raise ValueError("Пересоздайте индекс командой python -m financial_rag.corpus")
            self.pages = [Page(**page) for page in json.loads(saved["pages"].item())]
            self.vectors = saved["vectors"]
            self.owners = saved["owners"]

        self.encoder = embedder(directory)
        self.word = TfidfVectorizer(tokenizer=tokens, token_pattern=None, ngram_range=(1, 2),
                                    min_df=2, sublinear_tf=True, dtype=np.float32)
        self.char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5),
                                    min_df=3, max_features=90000, sublinear_tf=True,
                                    dtype=np.float32)
        texts = [page.text for page in self.pages]
        self.word_matrix = self.word.fit_transform(texts)
        self.char_matrix = self.char.fit_transform(texts)
        self.metadata = [tuple(page.doc_id.rsplit("_", 2)) for page in self.pages]
        self.banks = {bank for bank, _, _ in self.metadata}

    def _rank(self, query, scope):
        scope = normalized(scope)
        selected_banks = {bank for bank, pattern in BANKS.items()
                          if bank in self.banks and re.search(pattern, scope)}
        years = set(YEAR.findall(scope))
        periods = {period for period, pattern in PERIODS.items() if re.search(pattern, scope)}
        focus = search_terms(query)
        word = (self.word_matrix @ self.word.transform([focus]).T).toarray().ravel()
        char = (self.char_matrix @ self.char.transform([focus]).T).toarray().ravel()
        query_vector = next(self.encoder.query_embed(focus))
        dense = np.full(len(self.pages), -1.0, dtype=np.float32)
        np.maximum.at(dense, self.owners, self.vectors @ query_vector)
        eligible = np.asarray([
            index for index, (bank, _, _) in enumerate(self.metadata)
            if self.pages[index].text and (not selected_banks or bank in selected_banks)
        ])
        if not eligible.size:
            return [], selected_banks
        # Номера рангов сопоставимы между лексическим и векторным поиском.
        score = (0.44 / (28 + ranked(word[eligible]))
                 + 0.23 / (28 + ranked(char[eligible]))
                 + 0.33 / (28 + ranked(dense[eligible])))
        # Годы и периоды сравнительной колонки могут отличаться от названия отчёта.
        scale = np.asarray([
            (1 if not years or year in years else 0.72)
            * (1 if not periods or period in periods else 0.82)
            for _, year, period in (self.metadata[index] for index in eligible)
        ])
        order = eligible[np.argsort(-score * scale, kind="stable")]
        return list(order), selected_banks

    @traceable(name="Поиск страниц", run_type="retriever")
    def search(self, queries, question, limit=INITIAL_LIMIT, exclude=()):
        votes = defaultdict(float)
        groups = set()
        for query in dict.fromkeys(queries):
            order, banks = self._rank(query, question)
            for index, page_index in enumerate(order):
                votes[page_index] += 1 / (12 + index)
            groups.update(banks)
        ordered = sorted(votes, key=votes.get, reverse=True)
        available = [idx for idx in ordered if self.pages[idx].source not in exclude]
        chosen = []
        if len(groups) > 1:
            for bank in sorted(groups):
                chosen.extend([idx for idx in available if self.metadata[idx][0] == bank][:2])

        chosen = list(dict.fromkeys(chosen + available))[:limit]
        return [self.pages[index] for index in chosen]
