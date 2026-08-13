"""
===============================================================================
Document-Aware AI Chatbot using RAG
===============================================================================
File        : app/vectorstore/store.py
Developer   : Tarun Shekhawat
Status      : Initial Draft

Description :
    Provides persistent FAISS vector storage, cosine-similarity retrieval, document metadata management, and index cleanup.

Project Flow:
    Document Upload -> Text Extraction/OCR -> Chunking -> Embeddings ->
    FAISS Vector Store -> Top-K Retrieval -> Grounded LLM Response ->
    Source Citations

Notes:
    This module is part of the initial reference implementation of the
    Document-Aware AI Chatbot. The solution is designed to answer questions
    using retrieved evidence from uploaded documents rather than relying on
    unsupported external knowledge.
===============================================================================
"""

from dataclasses import asdict, dataclass
import json
from threading import RLock
import faiss
import numpy as np
from app.core.config import get_settings


@dataclass
class Chunk:
    document_id: str
    filename: str
    page: int | None
    chunk_id: str
    text: str


@dataclass
class Hit:
    chunk: Chunk
    score: float


class Store:
    def __init__(self):
        self.s = get_settings()
        self.lock = RLock()
        self.records: list[Chunk] = []
        self.index = None
        self._load()

    def _load(self):
        if self.s.chunks_path.exists():
            raw = json.loads(self.s.chunks_path.read_text(encoding="utf-8"))
            self.records = [Chunk(**x) for x in raw]
        if self.s.faiss_path.exists():
            self.index = faiss.read_index(str(self.s.faiss_path))

    @property
    def size(self):
        return len(self.records)

    def _save(self):
        self.s.chunks_path.write_text(
            json.dumps([asdict(x) for x in self.records], indent=2),
            encoding="utf-8",
        )
        if self.index is not None:
            faiss.write_index(self.index, str(self.s.faiss_path))

    def add(self, vectors: np.ndarray, chunks: list[Chunk]):
        if not chunks:
            return
        vectors = np.asarray(vectors, dtype="float32")
        with self.lock:
            if self.index is None:
                self.index = faiss.IndexFlatIP(vectors.shape[1])
            self.index.add(vectors)
            self.records.extend(chunks)
            self._save()

    def search(self, q: np.ndarray, k: int) -> list[Hit]:
        if self.index is None or self.index.ntotal == 0:
            return []
        k = min(k, self.index.ntotal)
        scores, ids = self.index.search(np.asarray(q, dtype="float32"), k)
        return [
            Hit(self.records[int(i)], float(score))
            for score, i in zip(scores[0], ids[0])
            if i >= 0
        ]

    def documents(self):
        out = {}
        for x in self.records:
            out.setdefault(
                x.document_id,
                {"document_id": x.document_id, "filename": x.filename, "chunk_count": 0},
            )
            out[x.document_id]["chunk_count"] += 1
        return list(out.values())

    def clear(self):
        with self.lock:
            self.index = None
            self.records = []
            self.s.faiss_path.unlink(missing_ok=True)
            self.s.chunks_path.unlink(missing_ok=True)


_store = None


def store() -> Store:
    global _store
    if _store is None:
        _store = Store()
    return _store
