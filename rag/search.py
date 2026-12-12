import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from itertools import product

import numpy as np

from .api import embed
from .corpus import INDEX, documents

BANKS = {
    "alfa": r"альфа",
    "gpb": r"газпромбанк",
    "vtb": r"втб",
    "sber": r"сбер",
    "domrf": r"дом\s*[.\- ]?\s*рф",
    "sovkom": r"совком",
    "tbank": r"\bт[ -]?банк|тинькофф",
    "rshb": r"россельхоз|рсхб",
    "mkb": r"московск\w*\s+кредитн|\bмкб\b",
}
STOP = set("""
    какой какая какие каков какова каковы каково какое как сколько который согласно
    какому к чему по за на от до год года году банка банк группы группа пао ао отчет
    отчетности отчетность консолидированной указан указано чем этот или для при что
    под над это его она есть рублей руб рублях тыс млн млрд составляет составил
    размер величина сумма каковому каких банком
""".split())
ENDINGS = re.compile(
    r"(иями|ями|ами|ого|его|ому|ему|ыми|ими|ая|ое|ые|ий|ый|ой|ым|им|ом|ем|ах|ях|"
    r"ам|ям|ов|ев|их|ых|ию|ии|ей|у|ю|а|я|ы|и|е|о)$"
)


@lru_cache(maxsize=48000)
def word_key(word):
    if len(word) < 5:
        return word
    base = ENDINGS.sub("", word)
    return (base if len(base) >= 3 else word)[:7]


def tokens(text):
    words = re.findall(r"[a-zа-я]{2,}|[0-9]{4}", text.lower().replace("ё", "е"))
    return [word_key(word) for word in words if word not in STOP]


def features(words):
    return words + [a + ":" + b for a, b in zip(words, words[1:])]


@dataclass
class Page:
    doc: str
    number: int
    text: str
    window: int


def scope(question):
    text = question.lower().replace("ё", "е")
    banks = [bank for bank, pattern in BANKS.items() if re.search(pattern, text)]
    years = sorted(set(re.findall(r"\b20[012]\d\b", text)))
    half = re.search(r"полугод|(?:шест[ьи]?|6)\s+месяц|30\s+июн|перв\w*\s+половин|30\.06", text)
    return banks, years, bool(half)


def build_bm25(pages):
    postings = defaultdict(list)
    lengths = []
    for idx, page in enumerate(pages):
        words = tokens(page.text)
        lengths.append(len(words))
        for term, count in Counter(features(words)).items():
            postings[term].append((idx, count))

    relative_length = np.asarray(lengths) / max(1, np.mean(lengths))
    weights = {}
    for term, entries in postings.items():
        ids, counts = np.asarray(entries).T
        idf = math.log1p((len(pages) - len(ids) + 0.5) / (len(ids) + 0.5))
        penalty = 1.2 * (0.45 + 0.55 * relative_length[ids])
        weights[term] = ids, idf * counts * 2.2 / (counts + penalty)
    return weights


class Search:
    def __init__(self, *, lexical_only=False):
        self.docs = {doc["doc_id"]: doc for doc in documents()}
        self.pages = []
        self.doc_pages = {}
        self._load_pages(lexical_only)
        self.postings = build_bm25(self.pages)
        self._mark_tables()

    def _load_pages(self, lexical_only):
        vectors = []
        for name in self.docs:
            raw = (INDEX / "pages" / f"{name}.json").read_bytes()
            pages = json.loads(raw)["pages"]
            first = len(self.pages)
            self.doc_pages[name] = slice(first, first + len(pages))
            offset = len(vectors)
            starts = [1]
            if not lexical_only:
                with np.load(INDEX / "vectors" / f"{name}.npz", allow_pickle=False) as data:
                    if str(data["sha256"]) != hashlib.sha256(raw).hexdigest():
                        raise ValueError("Обновите индекс для " + name)
                    starts = data["starts"]
                    vectors.extend(data["vectors"])

            numbers = [page["page"] for page in pages]
            windows = np.searchsorted(starts, numbers, side="right") - 1
            for page, window in zip(pages, windows):
                self.pages.append(Page(name, page["page"], page["text"], offset + int(window)))

        self.vectors = np.stack(vectors) if vectors else None
        self.window_ids = np.array([page.window for page in self.pages])

    def _mark_tables(self):
        self.balance, self.profit, self.cashflow, self.prelim = [], [], [], []
        for idx, page in enumerate(self.pages):
            text = page.text.lower()
            if "обязательства" in text and re.search(r"отч[её]т.{0,18}о финансовом положени", text[:400], re.S):
                self.balance.append(idx)
            if re.search(r"отч[её]т.{0,18}о (прибылях|совокупном доходе)", text[:400], re.S):
                self.profit.append(idx)
            if "о движении денежных средств" in text[:550]:
                self.cashflow.append(idx)
            if re.search(r"аудиторское заключение|независимого аудитора|аудиторского заключения|содержание", text[:700]):
                self.prelim.append(idx)

    def _text_scores(self, query):
        scores = np.zeros(len(self.pages))
        for term in sorted(set(features(tokens(query)))):
            if term in self.postings:
                ids, weights = self.postings[term]
                scores[ids] += weights
        highest = scores.max(initial=0)
        return scores / highest if highest else scores

    def _boost_reports(self, scores, banks, years, half):
        period = "6m" if half else "annual"
        for doc, pages in self.doc_pages.items():
            bank, year, kind = doc.split("_")
            boost = -2.0 if banks and bank not in banks else 0.0
            if year in years:
                boost += 0.50
            elif str(int(year) - 1) in years:
                boost += 0.07
            if years and kind == period:
                boost += 0.24
            scores[pages] += boost

    def _boost_tables(self, scores, query):
        if not re.search(r"сколько|сумм|отношен|дол[яю]|размер|объ[её]м|величин|каков|итог", query):
            return
        scores[self.prelim] -= 0.22
        if re.search(r"актив|обязательств|средств.*клиент|собственн.*средств|кредит.*клиент", query):
            scores[self.balance] += 0.24
        if re.search(r"прибыл|доход|расход|убыт", query):
            scores[self.profit] += 0.22
        if re.search(r"денежн.*поток|денежн.*эквивалент|движени.*денежн", query):
            scores[self.cashflow] += 0.18

    def _select(self, order, banks, years, limit):
        if len(banks) <= 1 and len(years) <= 1:
            return order[:limit]

        groups = defaultdict(list)
        for idx in order:
            bank, year, _ = self.pages[idx].doc.split("_")
            key = (bank if banks else None, year if years else None)
            groups[key].append(idx)
        selected = []
        for key in product(banks or [None], years or [None]):
            selected.extend(groups[key][:2])
        return list(dict.fromkeys(selected + order))[:limit]

    def search(self, question, query=None, limit=7, exclude=()):
        query = query or question
        banks, years, half = scope(question)
        scores = 0.60 * self._text_scores(query)
        if self.vectors is not None:
            similarity = self.vectors @ embed(query)
            scores += 0.40 * similarity[self.window_ids]
        self._boost_reports(scores, banks, years, half)
        self._boost_tables(scores, query.lower())

        excluded = set(exclude)
        order = np.argsort(-scores, kind="stable").tolist()
        available = [idx for idx in order if idx not in excluded]
        return self._select(available, banks, years, limit)

    def excerpt(self, idx, question, budget=2100):
        text = self.pages[idx].text
        if len(text) <= budget:
            return text

        lines = text.splitlines()
        header = "\n".join(lines[:7])[:450]
        blocks = ["\n".join(lines[i:i + 8]) for i in range(0, len(lines), 7)]
        weights = {}
        for term in sorted(set(tokens(question))):
            if term in self.postings:
                ids, _ = self.postings[term]
                weights[term] = math.log1p(len(self.pages) / (1 + len(ids)))

        def relevance(i):
            matches = set(tokens(blocks[i])) & weights.keys()
            return sum(weights[term] for term in sorted(matches))

        chosen = {}
        remaining = budget - len(header)
        for i in sorted(range(len(blocks)), key=relevance, reverse=True):
            block = blocks[i][:remaining]
            if block:
                chosen[i] = block
                remaining -= len(block) + 2
            if remaining < 180:
                break
        return "\n…\n".join([header] + [chosen[i] for i in sorted(chosen)])
