import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import json
import hashlib
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from tqdm import tqdm


ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"

MODEL_NAME = "intfloat/multilingual-e5-small"
BATCH_SIZE = 4
SAVE_EVERY = 100

torch.set_num_threads(1)
torch.set_num_interop_threads(1)


def load_model():
    print("Загрузка модели...")
    print("Устройство: CPU")

    model = SentenceTransformer(
        MODEL_NAME,
        device="cpu"
    )

    model.eval()

    return model


def main():
    chunks_path = ARTIFACTS / "chunks.jsonl"

    print("Загрузка фрагментов...")

    with chunks_path.open(encoding="utf-8") as f:
        chunks = [
            json.loads(line)
            for line in f
            if line.strip()
        ]

    print("Количество фрагментов:", len(chunks))

    texts = [
        f"passage: {chunk['organization']} "
        f"{chunk['year']} "
        f"{chunk['text']}"
        for chunk in chunks
    ]

    # Определяем версию входных данных
    fingerprint = hashlib.sha256(
        chunks_path.read_bytes()
    ).hexdigest()[:16]

    cache_dir = ARTIFACTS / "embeddings_cache" / fingerprint
    cache_dir.mkdir(parents=True, exist_ok=True)

    model = load_model()

    all_embeddings = []

    print("Создание эмбеддингов...")

    for start in tqdm(
        range(0, len(texts), SAVE_EVERY),
        desc="Embeddings"
    ):
        end = min(start + SAVE_EVERY, len(texts))

        cache_path = cache_dir / f"part_{start}.npy"

        if cache_path.exists():
            embeddings = np.load(cache_path)

        else:
            with torch.inference_mode():
                embeddings = model.encode(
                    texts[start:end],
                    batch_size=BATCH_SIZE,
                    show_progress_bar=False,
                    normalize_embeddings=True,
                    convert_to_numpy=True
                )

            embeddings = np.ascontiguousarray(
                embeddings,
                dtype=np.float32
            )

            temp_path = cache_path.with_suffix(".tmp")

            with temp_path.open("wb") as f:
                np.save(f, embeddings)

            temp_path.replace(cache_path)

        all_embeddings.append(embeddings)

    embeddings = np.ascontiguousarray(
        np.vstack(all_embeddings),
        dtype=np.float32
    )

    print("\nЭмбеддинги рассчитаны.")
    print("Размерность:", embeddings.shape)

    assert len(embeddings) == len(chunks)
    assert np.isfinite(embeddings).all()

    np.save(
        ARTIFACTS / "embeddings.npy",
        embeddings
    )

    print("Создание индекса FAISS...")

    import faiss

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    faiss.write_index(
        index,
        str(ARTIFACTS / "index.faiss")
    )

    print("\nРЕЗУЛЬТАТЫ")
    print("Векторов в индексе:", index.ntotal)
    print("Размерность вектора:", index.d)
    print("Индекс успешно сохранен.")


if __name__ == "__main__":
    main()