"""Embeddings + FAISS index over the uploaded notes.

The index is saved to data/index/ so notes don't need re-uploading after a restart.
Vectors are normalised, so inner product = cosine similarity.
"""
import json
import threading
from dataclasses import asdict

import faiss
import numpy as np

from backend.config import EMBED_MODEL, INDEX_DIR, TOP_K
from backend.services.pdf_loader import Chunk

INDEX_FILE = INDEX_DIR / "notes.faiss"
CHUNKS_FILE = INDEX_DIR / "chunks.json"


class Embedder:
    def __init__(self, model_name: str = EMBED_MODEL):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name)

    def encode(self, texts: list[str]) -> np.ndarray:
        vecs = self.model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
        return vecs.astype("float32")


class VectorStore:
    def __init__(self, embedder=None):
        self._embedder = embedder
        self._lock = threading.Lock()
        self.index = None
        self.chunks: list[dict] = []
        self._load()

    @property
    def embedder(self):
        # loading the model is slow, so only do it when it's first needed
        if self._embedder is None:
            self._embedder = Embedder()
        return self._embedder

    def _load(self):
        if INDEX_FILE.exists() and CHUNKS_FILE.exists():
            self.index = faiss.read_index(str(INDEX_FILE))
            self.chunks = json.loads(CHUNKS_FILE.read_text())

    def _save(self):
        faiss.write_index(self.index, str(INDEX_FILE))
        CHUNKS_FILE.write_text(json.dumps(self.chunks))

    def add(self, chunks: list[Chunk]) -> int:
        if not chunks:
            return 0
        vecs = self.embedder.encode([c.text for c in chunks])
        with self._lock:
            if self.index is None:
                self.index = faiss.IndexFlatIP(vecs.shape[1])
            self.index.add(vecs)
            self.chunks.extend(asdict(c) for c in chunks)
            self._save()
        return len(chunks)

    def search(self, query: str, k: int = TOP_K, source: str | None = None) -> list[dict]:
        if self.index is None or self.index.ntotal == 0:
            return []
        q = self.embedder.encode([query])
        # search wider when filtering by document, then cut down to k
        n = self.index.ntotal if source else min(k, self.index.ntotal)
        scores, ids = self.index.search(q, n)
        results = []
        for score, i in zip(scores[0], ids[0]):
            if i == -1:
                continue
            chunk = self.chunks[i]
            if source and chunk["source"] != source:
                continue
            results.append({**chunk, "score": round(float(score), 3)})
            if len(results) == k:
                break
        return results

    def documents(self) -> list[dict]:
        counts: dict[str, int] = {}
        for c in self.chunks:
            counts[c["source"]] = counts.get(c["source"], 0) + 1
        return [{"name": n, "chunks": c} for n, c in counts.items()]

    def remove(self, source: str) -> bool:
        """IndexFlat can't delete in place, so rebuild it from the remaining chunks."""
        keep = [c for c in self.chunks if c["source"] != source]
        if len(keep) == len(self.chunks):
            return False
        with self._lock:
            self.chunks = keep
            if keep:
                vecs = self.embedder.encode([c["text"] for c in keep])
                self.index = faiss.IndexFlatIP(vecs.shape[1])
                self.index.add(vecs)
                self._save()
            else:
                self.index = None
                INDEX_FILE.unlink(missing_ok=True)
                CHUNKS_FILE.unlink(missing_ok=True)
        return True


_store: VectorStore | None = None


def get_store() -> VectorStore:
    global _store
    if _store is None:
        _store = VectorStore()
    return _store
