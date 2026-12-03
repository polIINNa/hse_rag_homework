import os
from dataclasses import asdict, dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")


@dataclass(frozen=True)
class Settings:
    embedding_model: str = "intfloat/multilingual-e5-small"
    embedding_revision: str = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
    chunk_size: int = 1400
    chunk_overlap: int = 180
    initial_pages: int = 16
    max_pages: int = 24
    max_context_chars: int = 100000
    max_search_rounds: int = 2
    api_min_interval_s: float = 6.0
    llm_model: str = "deepseek-flash"
    api_url: str = "https://claude.gigaparsers.ru/v1/messages"

    def to_dict(self):
        return asdict(self)


def embedding_device():
    import torch

    requested = os.getenv("RAG_DEVICE")
    if requested:
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"
