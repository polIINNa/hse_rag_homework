"""Fetch the original PDF corpus if needed, verify the LFS object and build the index."""
import argparse
import hashlib
import shutil
from pathlib import Path
from urllib.request import urlretrieve
import zipfile

from eval.parse_reports import ROOT, PAGES, parse
from eval.ocr import main as ocr
from eval.embed import build
from eval.fit_ranker import run

ARCHIVE = "https://media.githubusercontent.com/media/polIINNa/hse_rag_homework/main/data/reports.zip"
SHA256 = "2aaa2b146d21548bcea513f0be1564cf17dac47e819b1561d75cf7831bc1ef72"


TRAIN_SHA = "492b76604e2526ed2317f778e2086bdc74cbd1cfd9ac4d8420892a9cdb1eb44f"
SNAPSHOT_SHA = "23af000d325055574fb1b3bd5ec0d9e93545fb4ed15b110c6360e86c97dbba9c"


def prepare(rebuild_train=False):
    if not PAGES.exists():
        target = ROOT / "data/reports"
        if len(list(target.glob("*/*/*.pdf"))) != 55:
            source = ROOT / "data/reports.zip"
            if not source.is_file() or source.stat().st_size < 1000:
                source = ROOT / "index/reports.zip"
                source.parent.mkdir(parents=True, exist_ok=True)
                urlretrieve(ARCHIVE, source)
            with source.open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != SHA256:
                    raise ValueError("Контрольная сумма reports.zip отличается от версии курса")
            with zipfile.ZipFile(source) as archive:
                archive.extractall(target)
        parse()
        ocr()
    build()
    # Use the exact train-only features of the submitted run. Float ties
    # in lexical rankings may otherwise change between Python processes.
    snapshot = ROOT / "artifacts/train_features.npz"
    raw = (ROOT / "data/train.jsonl").read_bytes().replace(b"\r\n", b"\n")
    if rebuild_train or not snapshot.exists() or hashlib.sha256(raw).hexdigest() != TRAIN_SHA:
        run()
    else:
        if hashlib.sha256(snapshot.read_bytes()).hexdigest() != SNAPSHOT_SHA:
            raise ValueError("Повреждён файл признаков. Пересчитайте с --rebuild-train.")
        shutil.copyfile(snapshot, PAGES.parent / "train_features.npz")
        print("Loaded train features from", snapshot)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebuild-train", action="store_true", help="Пересчитать признаки train из документов")
    prepare(rebuild_train=parser.parse_args().rebuild_train)
