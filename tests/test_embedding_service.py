"""
===============================================================================
Document-Aware AI Chatbot using RAG
===============================================================================
File        : tests/test_embedding_service.py
Developer   : Tarun Shekhawat
Status      : Initial Draft

Description :
    Tests embedding service behavior using a mocked SentenceTransformer model
    to avoid downloading a real embedding model during unit testing.
===============================================================================
"""
from unittest.mock import patch
import numpy as np


class FakeSentenceTransformer:
    def __init__(self, *_args, **_kwargs):
        pass

    def encode(self, texts, **_kwargs):
        return np.array(
            [[1.0, 0.0] for _ in texts],
            dtype="float32",
        )


def test_embedding_service_documents(monkeypatch):
    from app.rag import services

    services.embeddings.cache_clear()

    with patch(
        "app.rag.services.SentenceTransformer",
        FakeSentenceTransformer,
    ):
        service = services.Embeddings()
        vectors = service.documents(["a", "b"])

    assert vectors.shape == (2, 2)


def test_embedding_service_query(monkeypatch):
    from app.rag import services

    services.embeddings.cache_clear()

    with patch(
        "app.rag.services.SentenceTransformer",
        FakeSentenceTransformer,
    ):
        service = services.Embeddings()
        vector = service.query("question")

    assert vector.shape == (1, 2)
