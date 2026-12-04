"""Settings, read from environment variables (or a .env file) with sensible defaults."""

import os
from pathlib import Path

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # python-dotenv is optional
    pass

ROOT = Path(__file__).resolve().parent.parent


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except ValueError:
        return default


DATA_DIR = Path(os.getenv("DATA_DIR", ROOT / "sample_data"))
DB_DIR = Path(os.getenv("DB_DIR", ROOT / "vector_db"))
TABLE_NAME = os.getenv("TABLE_NAME", "documents")

ORG_NAME = os.getenv("ORG_NAME", "Northbridge Children's Hospital")

# all-MiniLM-L6-v2 is ~90 MB and runs comfortably on a CPU-only laptop with 8 GB RAM
EMBED_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
LLM_MODEL = os.getenv("LLM_MODEL", "phi4-mini")
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")

CHUNK_SIZE = _int("CHUNK_SIZE", 800)
CHUNK_OVERLAP = _int("CHUNK_OVERLAP", 120)
TOP_K = _int("TOP_K", 4)
CANDIDATES = _int("CANDIDATES", 20)  # how many hits each retriever returns before fusion
HISTORY_CHARS = _int("HISTORY_CHARS", 4000)  # earlier conversation sent to the model, newest first

MAX_UPLOAD_MB = _int("MAX_UPLOAD_MB", 25)
# Empty by default: the chat page is served from the same origin and needs no CORS. Only list origins
# you trust (e.g. an internal dashboard), because any listed site can read answers from the documents.
CORS_ORIGINS = [o.strip() for o in os.getenv("CORS_ORIGINS", "").split(",") if o.strip()]

SUPPORTED_EXTENSIONS = (".docx", ".pdf", ".pptx", ".txt", ".md")
