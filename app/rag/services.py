"""
===============================================================================
Document-Aware AI Chatbot using RAG
===============================================================================
File        : app/rag/services.py
Developer   : Tarun Shekhawat
Status      : Initial Draft

Description :
    Loads the SentenceTransformer embedding model and generates normalized document and query embeddings.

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

from functools import lru_cache
import numpy as np
from sentence_transformers import SentenceTransformer
from app.core.config import get_settings


class Embeddings:
    def __init__(self):
        self.settings = get_settings()
        self.model = SentenceTransformer(self.settings.embedding_model)

    def documents(self, texts: list[str]) -> np.ndarray:
        return np.asarray(
            self.model.encode(
                texts,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            ),
            dtype="float32",
        )

    def query(self, text: str) -> np.ndarray:
        return np.asarray(
            self.model.encode(
                [text],
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            ),
            dtype="float32",
        )


@lru_cache
def embeddings() -> Embeddings:
    return Embeddings()
