import pickle
import re
from functools import lru_cache

import numpy as np
import snowballstemmer
from rank_bm25 import BM25Okapi

from rag.config import INDEX_DIR
from rag.embeddings import clean_markdown, describe_document, load_pages

BM25_FILE = INDEX_DIR / "bm25.pkl"
_stemmer = snowballstemmer.stemmer("russian")

STOPWORDS = set(
    "и в во не что он на я с со как а то все она так его но да ты к у же вы за бы по только ее мне было вот от "
    "меня еще нет о из ему теперь когда даже ну вдруг ли если уже или ни быть был него до вас нибудь опять уж "
    "вам ведь там потом себя ничего ей может они тут где есть надо ней для мы тебя их чем была сам чтоб без будто "
    "чего раз тоже себе под будет ж тогда кто этот того потому этого какой совсем ним здесь этом один почти мой "
    "тем чтобы нее сейчас были куда зачем всех никогда можно при наконец два об другой хоть после над больше тот "
    "через эти нас про всего них какая много разве три эту моя впрочем хорошо свою этой перед иногда лучше чуть "
    "том нельзя такой им более всегда конечно всю между каков какова каково каковы какую какие согласно данным "
    "году года год руб млн тыс млрд".split()
)


@lru_cache(maxsize=200_000)
def _stem(word):
    return _stemmer.stemWord(word)


def normalize_numbers(text):
    previous = None
    while previous != text:
        previous = text
        text = re.sub(r"(?<=\d)[\s  ,.](?=\d{3}(?!\d))", "", text)
    return text


def tokenize(text):
    text = normalize_numbers(text.lower().replace("ё", "е"))
    tokens = re.findall(r"[a-zа-я]+|\d+(?:,\d+)?", text)
    return [_stem(t) for t in tokens if t not in STOPWORDS and (len(t) > 1 or t.isdigit())]


def page_text_for_search(row):
    header = f"{row['organization']}. {describe_document(row['doc_id'])}."
    return f"{header}\n{clean_markdown(row['text'])}"


class BM25Search:
    def __init__(self, pages=None):
        if pages is None and BM25_FILE.exists():
            with open(BM25_FILE, "rb") as f:
                self.meta, corpus = pickle.load(f)
        else:
            pages = pages or load_pages()
            self.meta = [{k: r[k] for k in ("doc_id", "organization", "page")} for r in pages]
            corpus = [tokenize(page_text_for_search(r)) for r in pages]
            INDEX_DIR.mkdir(exist_ok=True)
            with open(BM25_FILE, "wb") as f:
                pickle.dump((self.meta, corpus), f)
        self.bm25 = BM25Okapi(corpus)

    def scores(self, question):
        return np.asarray(self.bm25.get_scores(tokenize(question)), dtype=np.float32)
