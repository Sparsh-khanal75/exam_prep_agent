import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.getenv("EXAM_PREP_DATA", ROOT / "data"))
INDEX_DIR = DATA_DIR / "index"
UPLOAD_DIR = DATA_DIR / "uploads"
PROGRESS_DB = DATA_DIR / "progress.db"

EMBED_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3")

CHUNK_SIZE = 800
CHUNK_OVERLAP = 120
TOP_K = 4

for d in (INDEX_DIR, UPLOAD_DIR):
    d.mkdir(parents=True, exist_ok=True)
