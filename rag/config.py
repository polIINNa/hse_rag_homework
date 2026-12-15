import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
REPORTS_DIR = DATA_DIR / "reports"
DOCUMENTS_FILE = DATA_DIR / "documents.jsonl"
INDEX_DIR = ROOT / "index"
PAGES_DIR = INDEX_DIR / "pages"
TESSDATA_DIR = ROOT / "tessdata"

OCR_LANGUAGE = "rus+eng"


def setup_tesseract():
    if (TESSDATA_DIR / "rus.traineddata").exists():
        os.environ["TESSDATA_PREFIX"] = str(TESSDATA_DIR)
    else:
        raise FileNotFoundError(
            f"{TESSDATA_DIR / 'rus.traineddata'} not found. "
            "Download it as described in README, otherwise scans are recognized without Russian."
        )
