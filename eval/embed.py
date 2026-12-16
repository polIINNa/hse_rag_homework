"""Mean-pooled multilingual E5 vectors for pages and questions."""
from pathlib import Path
import hashlib
import json
import re
from urllib.request import urlretrieve

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer
from eval.parse_reports import PAGES

CACHE = PAGES.parent
META = CACHE / "e5"
REV = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
BASE = f"https://huggingface.co/intfloat/multilingual-e5-small/resolve/{REV}/onnx/"
WEIGHTS = "model_qint8_avx512_vnni.onnx"


def get_asset(name):
    META.mkdir(parents=True, exist_ok=True)
    file = META / name
    if not file.exists() or file.stat().st_size < 1_000_000:
        temp = file.with_suffix(".part")
        urlretrieve(BASE + name, temp)
        temp.replace(file)
    return str(file)


class Encoder:
    def __init__(self):
        self.tokenizer = Tokenizer.from_file(get_asset("tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=320)
        self.tokenizer.enable_padding(pad_id=1, pad_token="<pad>")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 3
        options.inter_op_num_threads = 1
        self.model = ort.InferenceSession(get_asset(WEIGHTS), sess_options=options,
                                          providers=["CPUExecutionProvider"])
        self.fields = [inp.name for inp in self.model.get_inputs()]

    def encode(self, texts):
        batch = self.tokenizer.encode_batch(texts)
        arrays = {
            "input_ids": np.asarray([t.ids for t in batch], dtype=np.int64),
            "attention_mask": np.asarray([t.attention_mask for t in batch], dtype=np.int64),
            "token_type_ids": np.asarray([t.type_ids for t in batch], dtype=np.int64),
        }
        out = self.model.run(None, {key: arrays[key] for key in self.fields})[0]
        if out.ndim == 3:
            mask = arrays["attention_mask"][:, :, None].astype(np.float32)
            out = (out * mask).sum(axis=1) / mask.sum(axis=1)
        return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-8)


def passage(text):
    # Repeated figures from numeric columns would crowd out the row labels.
    return "passage: " + re.sub(r"[\d\s|$(),.—–%]+", " ", text)[:3000]


def fingerprint():
    return hashlib.sha256(PAGES.read_bytes()).hexdigest()[:16]


def build():
    if not PAGES.exists():
        from eval.parse_reports import parse
        from eval.ocr import main as ocr
        parse()
        ocr()
    data = list(map(json.loads, PAGES.read_text(encoding="utf-8").splitlines()))
    path = CACHE / ("vectors-" + fingerprint() + ".npy")
    if path.exists():
        return
    encoder = Encoder()
    chunks = []
    for i in range(0, len(data), 8):
        chunks.append(encoder.encode([passage(p["text"]) for p in data[i:i+8]]))
        if i % 200 == 0:
            print(i, "/", len(data), flush=True)
    np.save(path, np.vstack(chunks))


if __name__ == "__main__":
    build()
