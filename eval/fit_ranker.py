"""Train only on train.jsonl. Diagnostics hold out whole questions."""
import json
from pathlib import Path
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from eval.search import Search
from eval.parse_reports import ROOT
from eval.embed import CACHE


def training_rows(engine):
    rows = []
    items = (ROOT / "data/train.jsonl").read_text(encoding="utf-8").splitlines()
    for i, line in enumerate(items):
        item = json.loads(line)
        gold = {(doc["doc_id"], n) for doc in item["gold_context"] for n in doc["pages"]}
        ids, x = engine.features(item["question"])
        labels = [(engine.pages[n]["doc_id"], engine.pages[n]["page"]) in gold for n in ids]
        rows.append((x, np.asarray(labels, dtype=int), len(gold)))
        if i % 50 == 0:
            print("train", i, "/", len(items), flush=True)
    return rows


def fit(rows):
    x = np.concatenate([r[0] for r in rows])
    y = np.concatenate([r[1] for r in rows])
    ranker = HistGradientBoostingClassifier(
        max_iter=85, learning_rate=0.075, max_leaf_nodes=9, min_samples_leaf=20,
        l2_regularization=1.5, random_state=42, early_stopping=False,
    )
    with threadpool_limits(limits=1):
        ranker.fit(x, y)
    return ranker


def run():
    engine = Search()
    rows = training_rows(engine)
    train = [r for i, r in enumerate(rows) if i % 4 != 0]
    valid = [r for i, r in enumerate(rows) if i % 4 == 0]
    ranker = fit(train)
    with threadpool_limits(limits=1):
        for k in (1, 2, 3, 4):
            scores = []
            for x, y, count in valid:
                p = ranker.predict_proba(x)[:, 1]
                correct = y[np.argsort(-p)[:k]].sum()
                scores.append((correct/count, correct/k))
            print("validation k, recall, precision:", k, np.mean(scores, axis=0), flush=True)
    np.savez_compressed(CACHE/"train_features.npz",
                        x=np.concatenate([r[0] for r in rows]),
                        y=np.concatenate([r[1] for r in rows]))


def attach(engine):
    src = CACHE / "train_features.npz"
    if not src.is_file():
        raise FileNotFoundError("Run python -m eval.fit_ranker first.")
    with np.load(src) as data:
        engine.ranker = fit([(data["x"], data["y"])])


if __name__ == "__main__":
    run()
