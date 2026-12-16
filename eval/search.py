"""Hybrid page retrieval with document routing and a train-only reranker."""
import json
import re
from collections import Counter, defaultdict
from functools import lru_cache

import numpy as np
from pymorphy3 import MorphAnalyzer
from sklearn.feature_extraction.text import TfidfVectorizer

from eval.embed import Encoder, CACHE, fingerprint, build
from eval.parse_reports import ROOT, PAGES

BANKS = {
    "alfa": r"альф[аы]|alfa|белорус|зaо.*минск",
    "gpb": r"газпромбанк|нпф|пенсионн\w* фонд|гпб",
    "domrf": r"дом\s*\.?\s*рф",
    "sber": r"сбербанк|сбера?\b|сбербанка",
    "tbank": r"\bт[\s\-–—]*банк|тинькофф|т[\s\-–—]*технолог",
    "mkb": r"\bмкб\b|московск\w+\s+кредитн",
    "rshb": r"россельхоз|рсхб|российск\w+ сельскохозяйствен",
    "sovkom": r"совком|совкомбанк",
    "vtb": r"\bвтб\b",
}
STOP = set("""а в во и для их на от за до из как каков какой который это такой по его к что чем весь где
больше сколько составлять составить составила составил составил бы составлять ли между или равный быть
конец начало год дата период месяц шесть полугодие декабрь июнь квартал согласно данные состояние такой
отчетность отчётность консолидировать консолидированный обобщенный обобщить промежуточный
привести указать отражать отразить рассчитать сумма рубль миллион миллиард тысяча группа банк
российский мсфо пао ао зао примечание завершиться закончиться результатам отдельный свой
санкт годовой размер один два если тот какой вопрос основа денежный_ед это этом отчетный""".replace("ё","е").split())
WORD = re.compile(r"[а-яёa-z]{2,}|(?<!\d)\d{1,3}(?!\d)")
morph = MorphAnalyzer()


@lru_cache(maxsize=60000)
def lemma(token):
    if not re.match("[а-я]", token) or len(token) < 3:
        return token
    return morph.parse(token)[0].normal_form.replace("ё", "е")


def terms(text):
    text = text.lower().replace("ё", "е")
    for pattern in BANKS.values():
        text = re.sub(pattern + r"[а-я]*", " ", text)
    return [word for word in map(lemma, WORD.findall(text)) if word not in STOP and not word.isdigit()]


def documents(question, available):
    """Choose reports by organisation and period, including comparisons."""
    q = question.lower().replace("ё", "е")
    orgs = [k for k, v in BANKS.items() if re.search(v, q)]
    years = sorted(set(map(int, re.findall(r"\b20(?:1\d|2\d)\b", q))))
    refs = re.findall(r"(?:отчетност\w*|отчет[ауе]?|отчета группы|отчете группы)[^?!;]{0,70}?(?:за |на |в )(?:\d+ \w+ )?(202[2-5])", q)
    if refs and len(set(refs)) == 1 and len(years) > 1:
        year = int(refs[-1])
    else:
        year = max(years, default=2025)
    half = bool(re.search(r"июн|полугод|промежуточн|шесть месяц|6 месяц|6м\b", q))
    if re.search(r"годов\w* [^?]{0,30}отчет", q) and "промежуточн" not in q:
        half = False
    if years and re.search(r"декабря " + str(max(years)), q) and "промежуточн" not in q:
        half = False
    periods = [(year, half)]
    if len(years) > 1 and max(years) - min(years) > 1 and not refs:
        periods.append((min(years), "июня " + str(min(years)) in q))
    if ("июня " + str(year) in q and "декабря " + str(year) in q and
            re.search("сравн|измен|разниц|вырос|сниз|между", q)):
        periods.append((year, True))
    found = []
    for org in orgs or list(BANKS):
        for y, h in periods:
            pool = [d for d in available if d.startswith(org + "_")]
            if pool:
                def distance(d):
                    _, yr, kind = d.split("_")
                    return abs(int(yr) - y) * 2 + (h != (kind == "6m"))
                found.append(min(pool, key=distance))
    return list(dict.fromkeys(found))


def normalize(a):
    return (a - a.mean()) / (a.std() + 1e-6)


def pairs(tokens):
    return set(zip(tokens, tokens[1:]))


class Search:
    def __init__(self):
        build()
        self.pages = list(map(json.loads, PAGES.read_text(encoding="utf-8").splitlines()))
        self.by_doc = defaultdict(list)
        for i, p in enumerate(self.pages):
            self.by_doc[p["doc_id"]].append(i)
        self.encoder = Encoder()
        self.vectors = np.load(CACHE / ("vectors-" + fingerprint() + ".npy"))
        tokenfile = CACHE / ("tokens-" + fingerprint() + ".json")
        if not tokenfile.exists():
            words = [terms(p["text"]) for p in self.pages]
            tokenfile.write_text(json.dumps(words, ensure_ascii=False), encoding="utf-8")
        self.words = json.loads(tokenfile.read_text(encoding="utf-8"))
        self.vectorizer = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=2,
                                          dtype=np.float32, max_features=95000)
        self.matrix = self.vectorizer.fit_transform(" ".join(w) for w in self.words)
        self.idf = dict(zip(self.vectorizer.get_feature_names_out(), self.vectorizer.idf_))
        self.ranker = None

    def features(self, question):
        candidates = [i for d in documents(question, self.by_doc) for i in self.by_doc[d]]
        ids = np.asarray(candidates)
        q = terms(question)
        qset, q2 = set(q), pairs(q)
        text = " ".join(q)
        # Compare vocabulary and semantics independently within the selected reports.
        lexical = (self.matrix[ids] @ self.vectorizer.transform([text]).T).toarray()[:, 0]
        vector = self.encoder.encode(["query: " + question])[0]
        semantic = self.vectors[ids] @ vector
        weights = {t: self.idf.get(t, 3.5) for t in qset}
        total = sum(weights.values()) or 1
        rows = []
        lower = question.lower().replace("ё", "е")
        sections = ["финансовом положении", "прибыл", "движении денежных", "изменениях в капитал",
                    "содержани", "сегмент", "управлени", "справедлив", "примечани"]
        toc = bool(re.search("оглавлени|номер страниц|содержании", lower))
        for i in candidates:
            entry = self.pages[i]
            w = self.words[i]
            head = entry["text"][:560].lower().replace("ё", "е")
            count = Counter(w)
            hit = qset.intersection(count)
            cover = sum(weights[t] for t in hit) / total
            bm = sum(weights[t] * count[t] / (count[t] + 0.4 + len(w)/225)
                     for t in hit) / total
            head_hits = len(qset.intersection(w[:30])) / max(len(qset), 1)
            bigrams = len(q2.intersection(pairs(w))) / max(1, len(q2))
            window = max((sum(weights[t] for t in qset.intersection(w[k:k+26])) / total
                          for k in range(0, len(w), 12)), default=0)
            title = sum(s in head and s in lower for s in sections)
            headings = bool(re.search("оглавлени|содержани|содержание|стр\\.", head))
            digits = sum(c.isdigit() for c in entry["text"]) / (1 + len(entry["text"]))
            rows.append([cover, bm, head_hits, bigrams, window, title, len(w), digits,
                         entry["page"], toc, headings, toc and headings, len(qset),
                         bool(re.search("правил|услов|критери|каки[ем]|какой", lower)),
                         bool(re.search("актив|обязательств|капитал|остаток|средств", lower)),
                         "финансовом положении" in head, "прибыл" in head, "движении денежных" in head])
        f = np.array(rows, dtype=float)
        signals = np.column_stack([lexical, semantic, f[:, :5]])
        rel = np.column_stack([normalize(a) for a in signals.T])
        ranks = np.column_stack([(-a).argsort().argsort() for a in signals.T])
        return ids, np.column_stack([signals, rel, ranks, f[:, 5:]])

    def retrieve(self, question, limit=3):
        ids, features = self.features(question)
        if self.ranker is None:
            scores = features[:, 7:14] @ np.array([1., 1., 0.5, 1., 0.45, 0.6, 0.85])
        else:
            scores = self.ranker.predict_proba(features)[:, 1]
        return self.select(ids, scores, question, limit)

    def select(self, ids, scores, question, limit):
        by_rank = ids[np.argsort(-scores)]
        docs = documents(question, self.by_doc)
        selected = []
        if 2 <= len(docs) <= limit:
            for doc in docs:
                selected.append(next(i for i in by_rank if self.pages[i]["doc_id"] == doc))
        for i in by_rank:
            if len(selected) >= limit:
                break
            if i not in selected:
                selected.append(i)
        return [self.pages[i] for i in selected]
