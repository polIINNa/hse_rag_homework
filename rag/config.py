"""Пути, константы и загрузка переменных окружения из .env."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
REPORTS_DIR = DATA_DIR / "reports"
DOCUMENTS_PATH = DATA_DIR / "documents.jsonl"

ARTIFACTS_DIR = ROOT / "artifacts"
PAGES_TEXT_PATH = ARTIFACTS_DIR / "pages_text.jsonl"  # текстовый слой PDF
PAGES_OCR_PATH = ARTIFACTS_DIR / "pages_ocr.jsonl"  # OCR страниц без текстового слоя
PAGES_PATH = ARTIFACTS_DIR / "pages.jsonl"  # итоговый корпус страниц (индекс)
EMBEDDINGS_PATH = ARTIFACTS_DIR / "embeddings.npy"  # эмбеддинги страниц, выровнены с pages.jsonl
EMB_CACHE_PATH = ARTIFACTS_DIR / "cache" / "emb_cache.jsonl"

EMB_URL = "https://embeddings.parsers360.ru:10443/embed"
EMB_DIM = 1024
EMB_MAX_CHARS = 20000

LLM_URL = "https://claude.gigaparsers.ru/v1/messages"
LLM_MODEL = "deepseek-flash"

# Страница считается «без текстового слоя», если в ней меньше стольких символов.
LOW_TEXT_CHARS = 200


def load_env():
    """Подхватить ключи из .env в корне репозитория (не перетирая уже заданные)."""
    env_path = ROOT / ".env"
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


load_env()
