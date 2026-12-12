import hashlib
import json
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .api import embed
from .corpus import INDEX, documents, extract


def index_document(doc):
    extract(doc)
    raw = (INDEX / "pages" / (doc["doc_id"] + ".json")).read_bytes()
    source = json.loads(raw)
    pages = source["pages"]
    period = "полугодие" if "_6m" in doc["doc_id"] else "годовой отчёт"
    header = f"{doc['organization']} {doc['doc_id'].split('_')[1]} {period}"
    embeddings, starts = [], []
    for i in range(0, len(pages), 3):
        window = [p["text"][:6100] for p in pages[i:i+3]]
        text = header + "\n" + "\n\n".join(window)
        path = INDEX / "embedding_cache" / (hashlib.sha256(text.encode()).hexdigest() + ".npy")
        if not path.exists():
            vector = embed(text)
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
                np.save(f, vector, allow_pickle=False)
            os.replace(f.name, path)
        embeddings.append(np.load(path, allow_pickle=False))
        starts.append(i + 1)
    target = INDEX / "vectors" / (doc["doc_id"] + ".npz")
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as f:
        np.savez(f, starts=starts, vectors=np.stack(embeddings), sha256=hashlib.sha256(raw).hexdigest())
    os.replace(f.name, target)
    print(doc["doc_id"], len(embeddings), "векторов", flush=True)


def main():
    for part in ("pages", "vectors", "embedding_cache"):
        (INDEX / part).mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(index_document, documents()))


if __name__ == "__main__":
    main()
