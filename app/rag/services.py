"""
===============================================================================
Document-Aware AI Chatbot using RAG
===============================================================================
File        : app/rag/services.py
Developer   : Tarun Shekhawat
Status      : Initial Draft

Description :
    Loads the SentenceTransformer embedding model and generates normalized
    document and query embeddings. Logs model initialization, vector counts,
    embedding dimensions, and processing latency while never logging vectors
    or sensitive text.

Project Flow:
    Document Chunks / Query -> all-MiniLM-L6-v2 -> Normalized Embeddings ->
    FAISS Similarity Search
===============================================================================
"""
from functools import lru_cache
import time

import numpy as np
from sentence_transformers import SentenceTransformer

from app.core.config import get_settings
from app.core.logging import get_logger


logger = get_logger(__name__)


class Embeddings:
    def __init__(self):
        self.settings = get_settings()

        started = time.perf_counter()
        logger.info(
            "Embedding model loading started | model=%s",
            self.settings.embedding_model,
        )

        self.model = SentenceTransformer(self.settings.embedding_model)

        logger.info(
            "Embedding model loaded | model=%s | duration_ms=%.2f",
            self.settings.embedding_model,
            (time.perf_counter() - started) * 1000,
        )

    def documents(self, texts: list[str]) -> np.ndarray:
        started = time.perf_counter()

        logger.info(
            "Document embedding started | chunks=%s | model=%s",
            len(texts),
            self.settings.embedding_model,
        )

        vectors = np.asarray(
            self.model.encode(
                texts,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            ),
            dtype="float32",
        )

        dimensions = vectors.shape[1] if vectors.ndim == 2 and vectors.size else 0

        logger.info(
            "Document embedding completed | vectors=%s | dimensions=%s | duration_ms=%.2f",
            vectors.shape[0] if vectors.ndim == 2 else 0,
            dimensions,
            (time.perf_counter() - started) * 1000,
        )
        return vectors

    def query(self, text: str) -> np.ndarray:
        started = time.perf_counter()

        logger.info(
            "Query embedding started | query_chars=%s | model=%s",
            len(text),
            self.settings.embedding_model,
        )

        vector = np.asarray(
            self.model.encode(
                [text],
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            ),
            dtype="float32",
        )

        logger.info(
            "Query embedding completed | dimensions=%s | duration_ms=%.2f",
            vector.shape[1] if vector.ndim == 2 and vector.size else 0,
            (time.perf_counter() - started) * 1000,
        )
        return vector


@lru_cache
def embeddings() -> Embeddings:
    return Embeddings()
